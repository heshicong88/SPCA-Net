import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NodeProjector(nn.Module):
    """
    将特征图投影为 target/context 两类节点特征图
    """
    def __init__(self, in_channels, hidden_dim):
        super().__init__()
        self.target_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True)
        )
        self.context_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        target_map = self.target_proj(x)    # [B, D, H, W]
        context_map = self.context_proj(x)  # [B, D, H, W]
        return target_map, context_map


class NodeSampler(nn.Module):
    """
    从特征图中采样 target/context 节点
    """
    def __init__(self, hidden_dim, num_target=16, num_context=16):
        super().__init__()
        self.num_target = num_target
        self.num_context = num_context

        self.target_score = nn.Conv2d(hidden_dim, 1, 1, bias=False)
        self.context_score = nn.Conv2d(hidden_dim, 1, 1, bias=False)

    def _topk_nodes(self, feat_map, score_map, k):
        b, d, h, w = feat_map.shape
        feat_flat = feat_map.flatten(2).transpose(1, 2)   # [B, HW, D]
        score_flat = score_map.flatten(2).squeeze(1)      # [B, HW]

        k = min(k, h * w)
        idx = torch.topk(score_flat, k=k, dim=1).indices  # [B, k]
        idx_expand = idx.unsqueeze(-1).expand(-1, -1, d)
        nodes = torch.gather(feat_flat, 1, idx_expand)    # [B, k, D]
        return nodes

    def forward(self, target_map, context_map):
        target_score = self.target_score(target_map)
        context_score = self.context_score(context_map)

        target_nodes = self._topk_nodes(target_map, target_score, self.num_target)
        context_nodes = self._topk_nodes(context_map, context_score, self.num_context)

        return target_nodes, context_nodes


class HeteroRelationLayer(nn.Module):
    """
    真正的异构图消息传递层：
    为不同关系类型分别参数化
    - tt: target -> target
    - tc: context -> target
    - ct: target -> context
    - cc: context -> context
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.q_tt = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_tt = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_tt = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.q_tc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_tc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_tc = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.q_ct = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_ct = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_ct = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.q_cc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_cc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_cc = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.out_t = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_c = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.norm_t = nn.LayerNorm(hidden_dim)
        self.norm_c = nn.LayerNorm(hidden_dim)

    def _attn(self, q, k, v):
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        return out

    def forward(self, target_nodes, context_nodes):
        # target <- target
        msg_tt = self._attn(
            self.q_tt(target_nodes),
            self.k_tt(target_nodes),
            self.v_tt(target_nodes),
        )

        # target <- context
        msg_tc = self._attn(
            self.q_tc(target_nodes),
            self.k_tc(context_nodes),
            self.v_tc(context_nodes),
        )

        # context <- target
        msg_ct = self._attn(
            self.q_ct(context_nodes),
            self.k_ct(target_nodes),
            self.v_ct(target_nodes),
        )

        # context <- context
        msg_cc = self._attn(
            self.q_cc(context_nodes),
            self.k_cc(context_nodes),
            self.v_cc(context_nodes),
        )

        target_nodes = self.norm_t(target_nodes + self.out_t(msg_tt + msg_tc))
        context_nodes = self.norm_c(context_nodes + self.out_c(msg_ct + msg_cc))

        return target_nodes, context_nodes


class InterventionCausalReasoner(nn.Module):
    """
    干预式因果推断：
    1) 观测分支 y_obs = f(target, context)
    2) 混杂估计 z = g(context)
    3) 干预分支 y_do = f(target - phi(z))
    4) 因果效应 effect = y_obs - y_do
    """
    def __init__(self, hidden_dim):
        super().__init__()

        self.confounder_estimator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.obs_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.do_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.intervention_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.effect_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, target_nodes, context_nodes):
        # 全局聚合
        t_global = target_nodes.mean(dim=1)   # [B, D]
        c_global = context_nodes.mean(dim=1)  # [B, D]

        # 1) 混杂因素估计 z
        z = self.confounder_estimator(c_global)  # [B, D]

        # 2) 观测分支 y_obs = f(target, context)
        y_obs = self.obs_head(torch.cat([t_global, c_global], dim=-1))  # [B, D]

        # 3) 干预分支：近似 do(context = null)
        # 用 context 估计的混杂项对 target 做干预校正
        z_proj = self.intervention_proj(z)       # [B, D]
        t_do = t_global - z_proj                 # [B, D]
        y_do = self.do_head(t_do)                # [B, D]

        # 4) 因果效应
        effect = y_obs - y_do                    # [B, D]

        # 5) 融合干预后的因果表示
        causal_feat = self.effect_fuse(torch.cat([y_do, effect], dim=-1))  # [B, D]

        return causal_feat, y_obs, y_do, effect, z


class CausalMapFusion(nn.Module):
    """
    将因果推断结果重新注入回特征图
    """
    def __init__(self, in_channels, hidden_dim):
        super().__init__()
        self.channel_proj = nn.Sequential(
            nn.Linear(hidden_dim, in_channels),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels, in_channels)
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True)
        )

        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, causal_feat):
        # causal_feat: [B, D]
        channel_bias = self.channel_proj(causal_feat).unsqueeze(-1).unsqueeze(-1)  # [B,C,1,1]
        spatial_mask = self.spatial_gate(x)                                         # [B,C,H,W]
        out = x + self.alpha * spatial_mask * channel_bias
        out = self.out_proj(out)
        return out


class HeteroGraphCausalBlock(nn.Module):
    """
    异构图神经网络 + 干预式因果推断
    """
    def __init__(
        self,
        c1,
        c2,
        hidden_dim=128,
        num_target=16,
        num_context=16,
        mp_steps=2
    ):
        super().__init__()
        assert c1 == c2, f"HeteroGraphCausalBlock requires c1 == c2, got {c1}, {c2}"

        self.projector = NodeProjector(c1, hidden_dim)
        self.sampler = NodeSampler(hidden_dim, num_target=num_target, num_context=num_context)
        self.hetero_layers = nn.ModuleList([HeteroRelationLayer(hidden_dim) for _ in range(mp_steps)])
        self.causal = InterventionCausalReasoner(hidden_dim)
        self.fusion = CausalMapFusion(c1, hidden_dim)

        self.final = nn.Sequential(
            nn.Conv2d(c1, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        identity = x

        target_map, context_map = self.projector(x)
        target_nodes, context_nodes = self.sampler(target_map, context_map)

        for layer in self.hetero_layers:
            target_nodes, context_nodes = layer(target_nodes, context_nodes)

        causal_feat, y_obs, y_do, effect, z = self.causal(target_nodes, context_nodes)

        out = self.fusion(x, causal_feat)
        out = self.final(out)

        return out + identity