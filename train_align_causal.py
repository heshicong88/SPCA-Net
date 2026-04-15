from ultralytics import YOLOv10
import yaml
import os
import torch

model_yaml_path = "yolov10n-SE.yaml"
data_yaml_path = "/root/yolov11/datasets/data/data.yaml"


def freeze_stage1(model):
    """
    阶段1：冻结大部分 backbone/neck，只训练对齐模块、文本融合、align投影、检测头
    """
    for name, p in model.model.named_parameters():
        p.requires_grad = False

        # 只开放这些模块
        if (
            "AlignSpatialChannelBlock" in name
            or "text_fusion" in name
            or "align_proj" in name
            or "model.25" in name   # Detect head，按你当前层号 25
            or "model.24" in name   # 最后一层大特征 head 前一层
            or "model.21" in name   # 中层 head
            or "model.18" in name   # 小目标 head
        ):
            p.requires_grad = True


def unfreeze_stage2(model):
    """
    阶段2：联合训练，解冻高层 backbone + neck + 对齐模块 + detect head
    """
    for name, p in model.model.named_parameters():
        p.requires_grad = False

        # 解冻高层 backbone / neck / head / 对齐模块
        if (
            "model.8" in name
            or "model.9" in name
            or "model.10" in name
            or "model.11" in name
            or "model.12" in name   # AlignSpatialChannelBlock
            or "model.13" in name
            or "model.14" in name
            or "model.15" in name
            or "model.16" in name
            or "model.17" in name
            or "model.18" in name
            or "model.19" in name
            or "model.20" in name
            or "model.21" in name
            or "model.22" in name
            or "model.23" in name
            or "model.24" in name
            or "model.25" in name
            or "text_fusion" in name
            or "align_proj" in name
        ):
            p.requires_grad = True


def freeze_stage3(model):
    """
    阶段3：检测精炼，只训练最后检测相关层
    """
    for name, p in model.model.named_parameters():
        p.requires_grad = False

        if (
            "model.21" in name
            or "model.24" in name
            or "model.25" in name
        ):
            p.requires_grad = True


if __name__ == "__main__":
    # =========================
    # Stage 1: 预对齐阶段
    # =========================
    model = YOLOv10(model_yaml_path)

    # 设置更强的对齐约束
    model.model.align_loss_weight = 0.2

    freeze_stage1(model)

    model.train(
        data=data_yaml_path,
        epochs=15,
        batch=16,
        imgsz=1024,
        lr0=0.008,
        cos_lr=True,
        warmup_epochs=2,
        workers=8,
        name="PWD_stage1_align",
        exist_ok=True
    )

    # =========================
    # Stage 2: 联合对齐阶段
    # =========================
    stage1_best = "/root/yolov10/runs/detect/PWD_stage1_align/weights/best.pt"
    model = YOLOv10(stage1_best)

    model.model.align_loss_weight = 0.1

    unfreeze_stage2(model)

    model.train(
        data=data_yaml_path,
        epochs=120,
        batch=16,
        imgsz=1024,
        lr0=0.015,
        cos_lr=True,
        warmup_epochs=3,
        workers=8,
        name="PWD_stage2_joint",
        exist_ok=True
    )

    # =========================
    # Stage 3: 检测精炼阶段
    # =========================
    stage2_best = "/root/yolov10/runs/detect/PWD_stage2_joint/weights/best.pt"
    model = YOLOv10(stage2_best)

    model.model.align_loss_weight = 0.05

    freeze_stage3(model)

    model.train(
        data=data_yaml_path,
        epochs=15,
        batch=16,
        imgsz=1024,
        lr0=0.003,
        cos_lr=True,
        warmup_epochs=1,
        workers=8,
        name="PWD_stage3_refine",
        exist_ok=True
    )

    # =========================
    # 可视化 best
    # =========================
    best_model = YOLOv10("/root/yolov10/runs/detect/PWD_stage3_refine/weights/best.pt")
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    val_img_dir = data_cfg["val"]

    best_model.predict(
        source=val_img_dir,
        save=True,
        conf=0.25,
        project="/root/yolov10/runs/detect/PWD_stage3_refine/val_vis",
        name="PWD",
        exist_ok=True
    )