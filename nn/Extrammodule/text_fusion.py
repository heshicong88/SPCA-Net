import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


class BERTTextEncoder(nn.Module):
    """
    本地 BERT 文本编码器
    """
    def __init__(
        self,
        model_name="/root/autodl-tmp/bert-base-chinese",
        out_dim=256,
        max_len=64,
        freeze_bert=True,
    ):
        super().__init__()
        self.model_name = model_name
        self.max_len = max_len

        if not os.path.exists(model_name):
            raise FileNotFoundError(f"BERT 本地路径不存在: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.bert = AutoModel.from_pretrained(model_name, local_files_only=True)

        hidden_size = self.bert.config.hidden_size
        self.proj = nn.Linear(hidden_size, out_dim)

        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(self, texts, device):
        texts = [str(t) for t in texts]

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        outputs = self.bert(**encoded)

        # 优先使用 pooler_output；若为空则退回 CLS
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            text_feat = outputs.pooler_output  # [B, 768]
        else:
            text_feat = outputs.last_hidden_state[:, 0, :]  # [B, 768]

        text_feat = self.proj(text_feat)  # [B, out_dim]
        return text_feat


class TextGateFusion(nn.Module):
    """
    文本 + 视觉联合通道注意力融合模块
    """
    def __init__(self, text_dim=256, hidden_dim=256):
        super().__init__()
        self.text_mlp = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def _match_channels(self, feat, c):
        b, d = feat.shape
        if d == c:
            return feat
        elif d > c:
            return feat[:, :c]
        else:
            repeat_times = (c + d - 1) // d
            feat = feat.repeat(1, repeat_times)
            return feat[:, :c]

    def forward(self, img_feat, text_feat):
        """
        img_feat: [B, C, H, W]
        text_feat: [B, D]
        """
        b, c, h, w = img_feat.shape

        # 图像全局上下文
        img_pool = img_feat.mean(dim=(2, 3))  # [B, C]

        # 文本特征增强
        text_feat = self.text_mlp(text_feat)  # [B, hidden_dim]

        # 通道对齐
        text_feat = self._match_channels(text_feat, c)  # [B, C]
        img_pool = self._match_channels(img_pool, c)    # [B, C]

        # 联合通道注意力
        joint = img_pool + text_feat
        attn = torch.sigmoid(joint).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]

        # 残差增强
        fused = img_feat + img_feat * attn
        return fused