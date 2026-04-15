import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        attn = self.sigmoid(avg_out)
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(attn))
        return x * attn


class LocalEnhance(nn.Module):
    """
    局部显著区域增强：突出高响应区域
    """
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        # 生成局部显著图
        score = torch.mean(x, dim=1, keepdim=True)  # [B,1,H,W]
        score = torch.sigmoid(score)
        local_feat = self.conv(x * score)
        return local_feat


class AlignSpatialChannelBlock(nn.Module):
    """
    增强版对齐模块：
    1) shared_align: 建模跨平台共享病害语义
    2) offset_align: 建模平台差异补偿信息
    3) channel + spatial 并联注意
    4) local enhance: 局部显著表型增强
    5) gated residual: 稳定训练
    """
    def __init__(self, c1, c2, reduction=16, kernel_size=7, bottleneck_ratio=4):
        super().__init__()
        assert c1 == c2, f"AlignSpatialChannelBlock requires c1 == c2, got {c1}, {c2}"

        hidden = max(c2 // bottleneck_ratio, 32)

        # 共享语义路径：更偏全局语义对齐
        self.shared_align = nn.Sequential(
            nn.Conv2d(c1, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2)
        )

        # 差异补偿路径：更偏平台差异建模
        self.offset_align = nn.Sequential(
            nn.Conv2d(c1, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2)
        )

        # 并联注意力
        self.channel_attn = ChannelAttention(c2, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=kernel_size)

        # 局部显著增强
        self.local_enhance = LocalEnhance(c2)

        # 多分支融合
        self.fuse = nn.Sequential(
            nn.Conv2d(c2 * 3, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )

        # 门控残差，初始小一点更稳
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        identity = x

        # 双路径对齐
        shared_feat = self.shared_align(x)
        offset_feat = self.offset_align(x)
        aligned = shared_feat + offset_feat

        # 并联注意力
        ca_feat = self.channel_attn(aligned)
        sa_feat = self.spatial_attn(aligned)

        # 局部显著区域增强
        local_feat = self.local_enhance(aligned)

        # 融合
        fused = self.fuse(torch.cat([ca_feat, sa_feat, local_feat], dim=1))

        # 门控残差输出
        out = identity + self.alpha * fused
        return out