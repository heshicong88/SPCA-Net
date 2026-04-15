import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from ultralytics import YOLOv10
from ultralytics.nn.Extrammodule.continual_learning import ContinualDetectionLearner


IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


def list_images(img_dir):
    files = []
    if not os.path.exists(img_dir):
        return files
    for name in sorted(os.listdir(img_dir)):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMG_EXTS:
            files.append(os.path.join(img_dir, name))
    return files


def load_yolo_labels(label_path):
    """
    返回:
        cls: Tensor [N,1]
        bboxes: Tensor [N,4] (YOLO normalized xywh)
    """
    if not os.path.exists(label_path):
        return (
            torch.zeros((0, 1), dtype=torch.float32),
            torch.zeros((0, 4), dtype=torch.float32),
        )

    cls_list = []
    box_list = []

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue

        cls_id = float(parts[0])
        xc = float(parts[1])
        yc = float(parts[2])
        bw = float(parts[3])
        bh = float(parts[4])

        cls_list.append([cls_id])
        box_list.append([xc, yc, bw, bh])

    if len(cls_list) == 0:
        return (
            torch.zeros((0, 1), dtype=torch.float32),
            torch.zeros((0, 4), dtype=torch.float32),
        )

    return (
        torch.tensor(cls_list, dtype=torch.float32),
        torch.tensor(box_list, dtype=torch.float32),
    )


class ContinualTaskDataset(Dataset):
    def __init__(self, root_dir, imgsz=1024):
        """
        root_dir 例如:
        /root/yolov11/datasets/continual_tasks/task1_late_easy/train
        """
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, "images")
        self.lbl_dir = os.path.join(root_dir, "labels")
        self.text_json = os.path.join(root_dir, "texts.json")
        self.imgsz = imgsz

        self.im_files = list_images(self.img_dir)

        if os.path.exists(self.text_json):
            with open(self.text_json, "r", encoding="utf-8") as f:
                self.text_map = json.load(f)
        else:
            self.text_map = {}

    def __len__(self):
        return len(self.im_files)

    def __getitem__(self, idx):
        img_path = self.im_files[idx]
        img_name = os.path.basename(img_path)
        stem = Path(img_path).stem
        label_path = os.path.join(self.lbl_dir, stem + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.imgsz, self.imgsz))
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        cls, bboxes = load_yolo_labels(label_path)
        text = self.text_map.get(img_name, "")

        return {
            "img": img,
            "cls": cls,
            "bboxes": bboxes,
            "text": text,
        }


def continual_collate_fn(batch):
    imgs = torch.stack([b["img"] for b in batch], dim=0)

    cls_list = []
    box_list = []
    batch_idx_list = []
    text_list = []

    for i, b in enumerate(batch):
        n = len(b["cls"])
        if n > 0:
            cls_list.append(b["cls"])
            box_list.append(b["bboxes"])
            batch_idx_list.append(torch.full((n,), i, dtype=torch.long))
        text_list.append(b["text"])

    if len(cls_list) > 0:
        cls = torch.cat(cls_list, dim=0)
        bboxes = torch.cat(box_list, dim=0)
        batch_idx = torch.cat(batch_idx_list, dim=0)
    else:
        cls = torch.zeros((0, 1), dtype=torch.float32)
        bboxes = torch.zeros((0, 4), dtype=torch.float32)
        batch_idx = torch.zeros((0,), dtype=torch.long)

    return {
        "img": imgs,
        "cls": cls,
        "bboxes": bboxes,
        "batch_idx": batch_idx,
        "text": text_list,
    }


def build_task_loaders(root="/root/yolov11/datasets/continual_tasks", imgsz=1024, batch_size=16):
    # Task 1
    task1_train_set = ContinualTaskDataset(os.path.join(root, "task1_late_easy", "train"), imgsz=imgsz)
    task1_val_set = ContinualTaskDataset(os.path.join(root, "task1_late_easy", "val"), imgsz=imgsz)

    # Task 2
    task2_train_set = ContinualTaskDataset(os.path.join(root, "task2_mid_transition", "train"), imgsz=imgsz)
    task2_val_set = ContinualTaskDataset(os.path.join(root, "task2_mid_transition", "val"), imgsz=imgsz)

    # Task 3
    task3_train_set = ContinualTaskDataset(os.path.join(root, "task3_early_hard", "train"), imgsz=imgsz)
    task3_val_set = ContinualTaskDataset(os.path.join(root, "task3_early_hard", "val"), imgsz=imgsz)

    loaders = {
        "task1_loader": DataLoader(task1_train_set, batch_size=batch_size, shuffle=True, num_workers=0,
                           collate_fn=continual_collate_fn),
        "task2_loader": DataLoader(task2_train_set, batch_size=batch_size, shuffle=True, num_workers=0,
                                   collate_fn=continual_collate_fn),
        "task3_loader": DataLoader(task3_train_set, batch_size=batch_size, shuffle=True, num_workers=0,
                                   collate_fn=continual_collate_fn),
        
        "task1_fisher_loader": DataLoader(task1_train_set, batch_size=2, shuffle=True, num_workers=0,
                                          collate_fn=continual_collate_fn),
        "task2_fisher_loader": DataLoader(task2_train_set, batch_size=2, shuffle=True, num_workers=0,
                                          collate_fn=continual_collate_fn),
        
        "task1_val_loader": DataLoader(task1_val_set, batch_size=2, shuffle=False, num_workers=0,
                                       collate_fn=continual_collate_fn),
        "task2_val_loader": DataLoader(task2_val_set, batch_size=2, shuffle=False, num_workers=0,
                                       collate_fn=continual_collate_fn),
        "task3_val_loader": DataLoader(task3_val_set, batch_size=2, shuffle=False, num_workers=0,
                                       collate_fn=continual_collate_fn),
    }
    return loaders


def freeze_for_continual(model, mode="full"):
    """
    第三个创新点建立在前两个创新点基础上：
    - AlignSpatialChannelBlock 不冻死
    - HeteroGraphCausalBlock 不冻死
    """
    for name, p in model.model.named_parameters():
        p.requires_grad = True

    if mode == "high_level_only":
        for name, p in model.model.named_parameters():
            p.requires_grad = False
            if (
                "AlignSpatialChannelBlock" in name
                or "HeteroGraphCausalBlock" in name
                or "text_fusion" in name
                or "align_proj" in name
                or "model.18" in name
                or "model.19" in name
                or "model.20" in name
                or "model.21" in name
                or "model.22" in name
                or "model.23" in name
                or "model.24" in name
                or "model.25" in name
                or "model.26" in name
            ):
                p.requires_grad = True


@torch.no_grad()
def evaluate_on_loader(yolo_wrapper, loader, name="task"):
    """
    简单验证：用 model.loss 看平均损失
    真正论文里你还应补 mAP 评估
    """
    model = yolo_wrapper.model
    device = next(model.parameters()).device
    model.eval()

    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        moved = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                moved[k] = v.to(device)
            else:
                moved[k] = v

        loss, _ = model.loss(moved)
        total_loss += float(loss.detach().cpu())
        num_batches += 1

    avg_loss = total_loss / max(1, num_batches)
    print(f"[VAL] {name} avg_loss = {avg_loss:.6f}")
    return avg_loss


if __name__ == "__main__":
    # =========================
    # 1. 构建任务数据
    # =========================
    loaders = build_task_loaders(
        root="/root/yolov11/datasets/continual_tasks",
        imgsz=640,
        batch_size=2
    )

    task1_loader = loaders["task1_loader"]
    task2_loader = loaders["task2_loader"]
    task3_loader = loaders["task3_loader"]
    task1_fisher_loader = loaders["task1_fisher_loader"]
    task2_fisher_loader = loaders["task2_fisher_loader"]
    task1_val_loader = loaders["task1_val_loader"]
    task2_val_loader = loaders["task2_val_loader"]
    task3_val_loader = loaders["task3_val_loader"]

    # =========================
    # 2. 加载前两个创新点训练好的底座模型
    # =========================
    base_ckpt = "/root/yolov10/runs/detect/PWD_stage3_refine/weights/best.pt"
    yolo = YOLOv10(base_ckpt)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    yolo.model = yolo.model.to(device)
    model = yolo.model
    
    print("model device =", next(model.parameters()).device)

    # 可选:
    # "full" / "high_level_only"
    freeze_for_continual(yolo, mode="full")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=1e-4
    )

    learner = ContinualDetectionLearner(
        yolo_wrapper=yolo,
        replay_capacity=256,
        distill_layers=[12, 13, 16, 22],  # 按你最终 YAML 层号再调整
        lambda_replay=0.5,
        lambda_distill=1.0,
        lambda_ewc=1000.0,
    )

    # =========================
    # Task 1: 晚期显著病树
    # =========================
    print("\n===== Task 1: late/easy =====")
    learner.train_task(
        task_loader=task1_loader,
        optimizer=optimizer,
        epochs=20,
        replay_bs=0,
        use_distill=False,
        use_ewc=False
    )
    learner.after_task(fisher_loader=task1_fisher_loader)

    evaluate_on_loader(yolo, task1_val_loader, "task1_after_task1")

    # =========================
    # Task 2: 中期混合表型病树
    # =========================
    print("\n===== Task 2: mid/transition =====")
    learner.train_task(
        task_loader=task2_loader,
        optimizer=optimizer,
        epochs=20,
        replay_bs=1,
        use_distill=True,
        use_ewc=True
    )
    learner.after_task(fisher_loader=task2_fisher_loader)

    evaluate_on_loader(yolo, task1_val_loader, "task1_after_task2")
    evaluate_on_loader(yolo, task2_val_loader, "task2_after_task2")

    # =========================
    # Task 3: 早期弱表型病树
    # =========================
    print("\n===== Task 3: early/hard =====")
    learner.train_task(
        task_loader=task3_loader,
        optimizer=optimizer,
        epochs=20,
        replay_bs=1,
        use_distill=True,
        use_ewc=True
    )

    evaluate_on_loader(yolo, task1_val_loader, "task1_after_task3")
    evaluate_on_loader(yolo, task2_val_loader, "task2_after_task3")
    evaluate_on_loader(yolo, task3_val_loader, "task3_after_task3")

    save_path = "/root/yolov10/runs/detect/PWD_continual_final.pt"
    torch.save({"model": yolo.model}, save_path)
    print(f"\nSaved continual learning model to: {save_path}")