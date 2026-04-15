import copy
import random
from collections import deque
from typing import Dict, List, Optional
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F


def split_ultralytics_batch(batch: Dict) -> List[Dict]:
    """
    将 Ultralytics 风格 batch 拆成逐样本列表
    batch keys:
        img: [B, C, H, W]
        cls: [N, 1] or [N]
        bboxes: [N, 4]
        batch_idx: [N]
        text: list[str] (optional)
    """
    imgs = batch["img"]
    bs = imgs.shape[0]
    samples = []

    for i in range(bs):
        sample = {"img": imgs[i].detach().cpu()}

        mask = batch["batch_idx"] == i
        sample["cls"] = batch["cls"][mask].detach().cpu()
        sample["bboxes"] = batch["bboxes"][mask].detach().cpu()

        if "text" in batch and batch["text"] is not None:
            if isinstance(batch["text"], (list, tuple)):
                sample["text"] = batch["text"][i]
            else:
                sample["text"] = batch["text"]

        samples.append(sample)

    return samples


def merge_ultralytics_samples(samples: List[Dict], device: torch.device) -> Dict:
    """
    将逐样本列表重新拼成 Ultralytics 风格 batch
    """
    imgs = torch.stack([s["img"] for s in samples], dim=0).to(device=device, dtype=torch.float32)

    cls_list, box_list, batch_idx_list = [], [], []
    text_list = []

    for i, s in enumerate(samples):
        n = len(s["cls"])
        if n > 0:
            cls_list.append(s["cls"])
            box_list.append(s["bboxes"])
            batch_idx_list.append(torch.full((n,), i, dtype=torch.long, device=device))

        if "text" in s:
            text_list.append(s["text"])

    if len(cls_list) > 0:
        cls = torch.cat(cls_list, dim=0).to(device=device, dtype=torch.float32)
        bboxes = torch.cat(box_list, dim=0).to(device=device, dtype=torch.float32)
        batch_idx = torch.cat(batch_idx_list, dim=0).to(device=device, dtype=torch.long)
    else:
        cls = torch.zeros((0, 1), dtype=torch.float32, device=device)
        bboxes = torch.zeros((0, 4), dtype=torch.float32, device=device)
        batch_idx = torch.zeros((0,), dtype=torch.long, device=device)

    out = {
        "img": imgs,
        "cls": cls,
        "bboxes": bboxes,
        "batch_idx": batch_idx,
    }

    if len(text_list) > 0:
        out["text"] = text_list

    return out


class ReplayBuffer:
    """
    真正的经验回放记忆库
    """
    def __init__(self, capacity: int = 256):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def add_batch(self, batch: Dict):
        samples = split_ultralytics_batch(batch)
        for s in samples:
            self.buffer.append(s)

    def sample(self, k: int) -> Optional[List[Dict]]:
        if len(self.buffer) == 0 or k <= 0:
            return None
        k = min(k, len(self.buffer))
        if k == 0:
            return None
        return random.sample(self.buffer, k)

    def __len__(self):
        return len(self.buffer)


class FeatureHookBank:
    """
    用 forward hook 提取特征做蒸馏
    """
    def __init__(self, model: nn.Module, layer_ids: List[int]):
        self.features = {}
        self.handles = []
        self.layer_ids = layer_ids

        seq = model.model if hasattr(model, "model") else model
        for lid in layer_ids:
            layer = seq[lid]
            handle = layer.register_forward_hook(self._make_hook(lid))
            self.handles.append(handle)

    def _make_hook(self, lid: int):
        def fn(module, inp, out):
            if isinstance(out, torch.Tensor):
                self.features[lid] = out
        return fn

    def clear(self):
        self.features = {}

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class FeatureDistillLoss(nn.Module):
    """
    跨任务特征蒸馏损失
    """
    def __init__(self):
        super().__init__()

    def forward(self, student_feats: Dict[int, torch.Tensor], teacher_feats: Dict[int, torch.Tensor]) -> torch.Tensor:
        loss = 0.0
        cnt = 0
        for k in teacher_feats.keys():
            if k in student_feats:
                s = student_feats[k]
                t = teacher_feats[k].detach()
                if s.shape != t.shape:
                    continue
                loss = loss + F.mse_loss(s, t)
                cnt += 1

        if cnt == 0:
            device = next(iter(student_feats.values())).device if len(student_feats) > 0 else "cpu"
            return torch.tensor(0.0, device=device)
        return loss / cnt


class EWCRegularizer:
    """
    EWC: Elastic Weight Consolidation
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.params_star = {}
        self.fisher = {}

    def estimate_fisher(self, data_loader, device, max_batches: int = 50):
        fisher = {}
        model = self.model
        model.eval()

        for n, p in model.named_parameters():
            if p.requires_grad:
                fisher[n] = torch.zeros_like(p, device=device)

        num_batches = 0
        for batch in data_loader:
            if num_batches >= max_batches:
                break

            batch = self._move_batch(batch, device)
            model.zero_grad(set_to_none=True)

            loss, _ = model.loss(batch)
            loss.backward()

            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.detach() ** 2

            num_batches += 1

        if num_batches > 0:
            for n in fisher:
                fisher[n] /= num_batches

        self.fisher = {n: f.detach().clone() for n, f in fisher.items()}
        self.params_star = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if p.requires_grad
        }

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if len(self.fisher) == 0:
            return torch.tensor(0.0, device=next(model.parameters()).device)

        loss = 0.0
        for n, p in model.named_parameters():
            if n in self.fisher and n in self.params_star:
                loss = loss + (self.fisher[n] * (p - self.params_star[n]) ** 2).sum()
        return loss

    @staticmethod
    def _move_batch(batch, device):
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if k == "img":
                    out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True)
                elif k == "cls":
                    out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True)
                elif k == "bboxes":
                    out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True)
                elif k == "batch_idx":
                    out[k] = v.to(device=device, dtype=torch.long, non_blocking=True)
                else:
                    out[k] = v.to(device, non_blocking=True)
            else:
                out[k] = v
        return out


class ContinualDetectionLearner:
    """
    真正的持续学习训练器：
    1) Task sequence
    2) Replay
    3) Distillation
    4) EWC
    """
    def __init__(
        self,
        yolo_wrapper,
        replay_capacity=256,
        distill_layers=None,
        lambda_replay=0.5,
        lambda_distill=1.0,
        lambda_ewc=1000.0,
    ):
        self.yolo = yolo_wrapper
        self.model = yolo_wrapper.model
        self.device = next(self.model.parameters()).device

        self.replay = ReplayBuffer(capacity=replay_capacity)
        self.distill_layers = distill_layers or [12, 13, 16, 22]
        self.distill_criterion = FeatureDistillLoss()
        self.ewc = EWCRegularizer(self.model)

        self.lambda_replay = lambda_replay
        self.lambda_distill = lambda_distill
        self.lambda_ewc = lambda_ewc

        self.teacher = None

    def build_teacher(self):
        # 先清掉模型上可能残留的运行时缓存
        for attr in ["latest_align_loss", "_align_loss_for_backward", "latest_visual_embed"]:
            if hasattr(self.model, attr):
                setattr(self.model, attr, None)
    
        # criterion 是运行时懒加载出来的，先删掉，避免 deepcopy 里面的非叶子张量
        if hasattr(self.model, "criterion"):
            delattr(self.model, "criterion")
    
        self.teacher = copy.deepcopy(self.model).eval().to(self.device)
    
        # teacher 自身也清一次
        for attr in ["latest_align_loss", "_align_loss_for_backward", "latest_visual_embed"]:
            if hasattr(self.teacher, attr):
                setattr(self.teacher, attr, None)
    
        # teacher 不需要提前带 criterion，用到时会自己 init
        if hasattr(self.teacher, "criterion"):
            delattr(self.teacher, "criterion")
    
        for p in self.teacher.parameters():
            p.requires_grad = False

    def train_task(
        self,
        task_loader,
        optimizer,
        epochs,
        replay_bs=4,
        use_distill=True,
        use_ewc=True,
    ):
        self.model.train()

        teacher_hooks = None
        student_hooks = None

        if use_distill and self.teacher is not None:
            teacher_hooks = FeatureHookBank(self.teacher, self.distill_layers)
            student_hooks = FeatureHookBank(self.model, self.distill_layers)

        for epoch in range(epochs):
            pbar = tqdm(
                task_loader,
                desc=f"Epoch [{epoch + 1}/{epochs}]",
                leave=True,
                dynamic_ncols=True
            )
            for batch in pbar:
                self.device = next(self.model.parameters()).device
                batch = self._move_batch(batch, self.device)
        
                optimizer.zero_grad(set_to_none=True)
        
                total_loss = 0.0
        
                # 当前任务损失前，强制检查
                batch["img"] = batch["img"].to(device=self.device, dtype=torch.float32, non_blocking=True)
                batch["cls"] = batch["cls"].to(device=self.device, dtype=torch.float32, non_blocking=True)
                batch["bboxes"] = batch["bboxes"].to(device=self.device, dtype=torch.float32, non_blocking=True)
                batch["batch_idx"] = batch["batch_idx"].to(device=self.device, dtype=torch.long, non_blocking=True)
        
                det_loss, _ = self.model.loss(batch)
                total_loss = total_loss + det_loss
        
                # 回放损失
                replay_samples = self.replay.sample(replay_bs)
                if replay_samples is not None and len(replay_samples) > 0:
                    replay_batch = merge_ultralytics_samples(replay_samples, self.device)
        
                    replay_batch["img"] = replay_batch["img"].to(device=self.device, dtype=torch.float32, non_blocking=True)
                    replay_batch["cls"] = replay_batch["cls"].to(device=self.device, dtype=torch.float32, non_blocking=True)
                    replay_batch["bboxes"] = replay_batch["bboxes"].to(device=self.device, dtype=torch.float32, non_blocking=True)
                    replay_batch["batch_idx"] = replay_batch["batch_idx"].to(device=self.device, dtype=torch.long, non_blocking=True)
        
                    replay_loss, _ = self.model.loss(replay_batch)
                    total_loss = total_loss + self.lambda_replay * replay_loss

                # 蒸馏损失
                if use_distill and self.teacher is not None:
                    teacher_hooks.clear()
                    student_hooks.clear()

                    with torch.no_grad():
                        _ = self.teacher.predict(batch["img"], texts=batch.get("text", None))
                    _ = self.model.predict(batch["img"], texts=batch.get("text", None))

                    distill_loss = self.distill_criterion(student_hooks.features, teacher_hooks.features)
                    total_loss = total_loss + self.lambda_distill * distill_loss

                # EWC
                if use_ewc and len(self.ewc.fisher) > 0:
                    ewc_loss = self.ewc.penalty(self.model)
                    total_loss = total_loss + self.lambda_ewc * ewc_loss

                total_loss.backward()
                optimizer.step()
                pbar.set_postfix({
                    "loss": f"{total_loss.item():.4f}"
                })

                # 加入记忆库
                self.replay.add_batch(batch)

        if teacher_hooks is not None:
            teacher_hooks.close()
        if student_hooks is not None:
            student_hooks.close()

    def after_task(self, fisher_loader=None):
        self.model.eval()
        self.build_teacher()
        if fisher_loader is not None:
            self.ewc.estimate_fisher(fisher_loader, self.device)

    @staticmethod
    def _move_batch(batch, device):
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if k == "img":
                    out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True)
                elif k == "cls":
                    out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True)
                elif k == "bboxes":
                    out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True)
                elif k == "batch_idx":
                    out[k] = v.to(device=device, dtype=torch.long, non_blocking=True)
                else:
                    out[k] = v.to(device, non_blocking=True)
            else:
                out[k] = v
        return out