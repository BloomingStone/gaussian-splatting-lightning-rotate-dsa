"""hash-grid 形变场（motion + 可选 flow）。

结构（``t_phase_combined=False``）：
- ``combine_mlp``       : [hashgrid(x), enc(t)]      → h_flow（造影剂流动，依赖时间）
- ``combine_phase_mlp`` : [hashgrid(x), enc(phase)]  → h_mov（心脏运动，依赖相位）
- h_mov → d_xyz / d_scaling / d_rotation(轴角→四元数)
- h_flow → d_density（加法：Scale(1e-3)；乘法：FlowGate=sigmoid(·+b)）

``enable_flow=False`` 时 d_density 恒为 0（加法）或 1（乘法）。

注：已删除旧实现中未使用的 ``coronary_props_warp`` 与一处孤立线性层。
因此从零训练时 tcnn 初始化 seed 顺序与旧实现有差异（收敛结果不受影响）；
加载旧 ckpt 时用 ``load_state_dict(..., strict=False)`` 忽略被删除的层。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..config import DeformConfig
from .encodings import PhaseEncoding, VectorPositionalEncoding
from .network import MLP, NetworkFactory


D_DENSITY_SCALE = 0.001   # 加法 flow 的 d_density 幅度（旧实现常量）
FLOW_PARAM_PREFIXES = ("embed_t_fn.", "combine_mlp.", "density_warp.")


@dataclass
class Deforms:
    d_xyz: torch.Tensor        # (N, 3)
    d_rotation: torch.Tensor   # (N, 4) 四元数
    d_scaling: torch.Tensor    # (N, 3)
    d_density: torch.Tensor    # (N, 1)


class Scale(nn.Module):
    def __init__(self, s: float):
        super().__init__()
        self.s = s

    def forward(self, x):
        return x * self.s


class ScaleShift(nn.Module):
    """y = a*x + b：把 tanh 输出 [-1,1] 映射到 [b-a, b+a]。"""

    def __init__(self, a: float, b: float):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x):
        return self.a * x + self.b


class FlowGate(nn.Module):
    """乘法 flow gate：m = sigmoid(x + b_init) ∈ (0,1)，初始 m≈1（满填充）。"""

    def __init__(self, init_bias: float = 4.0, learnable_bias: bool = False):
        super().__init__()
        if learnable_bias:
            self.bias = nn.Parameter(torch.tensor(float(init_bias)))
        else:
            self.register_buffer("bias", torch.tensor(float(init_bias)))

    def forward(self, x):
        return torch.sigmoid(x + self.bias)


def quat_multiply(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """q1 * q0（Hamilton 乘积，wxyz），与旧实现一致。"""
    w0, x0, y0, z0 = torch.split(q0, 1, dim=-1)
    w1, x1, y1, z1 = torch.split(q1, 1, dim=-1)
    return torch.concatenate((
        -x1 * x0 - y1 * y0 - z1 * z0 + w1 * w0,
        x1 * w0 + y1 * z0 - z1 * y0 + w1 * x0,
        -x1 * z0 + y1 * w0 + z1 * x0 + w1 * y0,
        x1 * y0 - y1 * x0 + z1 * w0 + w1 * z0,
    ), dim=-1)


def apply_deform(xyz, scaling, rotation, density, deforms: Deforms,
                 flow_multiplicative: bool):
    """把形变作用到高斯参数上，返回新参数。"""
    new_xyz = xyz + deforms.d_xyz
    new_scaling = scaling * (1 + deforms.d_scaling)
    new_rotation = quat_multiply(rotation, deforms.d_rotation)
    if flow_multiplicative:
        new_density = density * deforms.d_density
    else:
        new_density = density + deforms.d_density
    return new_xyz, new_scaling, new_rotation, new_density


DEFORM_CH = 8   # d_xyz(3) + d_scaling(3) + d_angle(1) + d_density(1)


def _cat_deforms(d: Deforms) -> torch.Tensor:
    """拼接为 8 通道向量（顺序与旧实现一致，d_density 在最后）。"""
    q = F.normalize(d.d_rotation, dim=-1).clamp(-1 + 1e-6, 1 - 1e-6)
    angle = 2 * torch.acos(q[:, 0]).unsqueeze(-1)
    return torch.cat([d.d_xyz, d.d_scaling, angle, d.d_density], dim=-1)


class DeformsMARecorder:
    """形变 EMA 记录（densify/prune 需要 d_density 均值作为「有效密度」）。"""

    def __init__(self, ema_lambda: float = 0.95):
        self.ema_lambda = ema_lambda
        self.mean: torch.Tensor | None = None
        self.mean2: torch.Tensor | None = None

    def setup(self, n_gaussians: int, device) -> None:
        self.mean = torch.zeros(n_gaussians, DEFORM_CH, device=device)
        self.mean2 = torch.zeros(n_gaussians, DEFORM_CH, device=device)

    def update(self, deforms: Deforms) -> None:
        x = _cat_deforms(deforms)
        k = self.ema_lambda
        self.mean = (k * self.mean + (1 - k) * x).detach()
        self.mean2 = (k * self.mean2 + (1 - k) * x * x).detach()

    def get_deforms_mean(self) -> dict[str, torch.Tensor]:
        if self.mean is None:
            return {}
        return {"d_density": self.mean[:, DEFORM_CH - 1: DEFORM_CH]}

    def get_deforms_var(self) -> dict[str, torch.Tensor]:
        if self.mean is None:
            return {}
        var = (self.mean2 - self.mean ** 2).detach()
        return {"d_density": var[:, DEFORM_CH - 1: DEFORM_CH]}

    def clone_deforms_by_mask(self, mask: torch.Tensor, repeats: int) -> None:
        self.mean = torch.cat([self.mean, self.mean[mask].repeat(repeats, 1)], dim=0).detach()
        self.mean2 = torch.cat([self.mean2, self.mean2[mask].repeat(repeats, 1)], dim=0).detach()

    def filter_deforms_by_mask(self, keep: torch.Tensor) -> None:
        self.mean = self.mean[keep].detach()
        self.mean2 = self.mean2[keep].detach()


class HashGridDeform(nn.Module):
    def __init__(self, cfg: DeformConfig):
        super().__init__()
        self.cfg = cfg
        self.network_factory = NetworkFactory(tcnn=True)

        # --- hash-grid 空间编码 ---
        self.embed_fn = self.network_factory.get_hashgrid_encoding(
            n_levels=cfg.x_multires,
            n_features_per_level=cfg.n_features_per_level,
            log2_hashmap_size=cfg.log2_hashmap_size,
            base_resolution=cfg.base_resolution,
            max_resolution=cfg.max_resolution,
        )
        emb_x_ch = self.embed_fn.get_output_n_channels()

        # --- 时间编码 ---
        self.embed_t_fn = VectorPositionalEncoding(1, cfg.t_multires)
        emb_t_ch = self.embed_t_fn.get_output_n_channels()

        # --- 相位编码 ---
        if cfg.phase_multires is not None:
            if cfg.phase_periodic:
                self.embed_phase_fn = PhaseEncoding(1, T=1.0, n_frequencies=cfg.phase_multires)
            else:
                self.embed_phase_fn = VectorPositionalEncoding(1, cfg.phase_multires)
            emb_phase_ch = self.embed_phase_fn.get_output_n_channels()
        else:
            self.embed_phase_fn = None
            emb_phase_ch = 0

        def _mlp(input_ch: int) -> MLP:
            return MLP(D=cfg.D, W=cfg.combine_W, layers=cfg.combine_layers,
                       input_ch=input_ch, output_ch=cfg.combine_W,
                       net_factory=self.network_factory)

        if cfg.t_phase_combined:
            self.combine_mlp = _mlp(emb_x_ch + emb_t_ch + emb_phase_ch)
            self.combine_phase_mlp = None
        else:
            assert self.embed_phase_fn is not None, \
                "phase_multires 必须设置以启用相位编码分支"
            self.combine_mlp = _mlp(emb_t_ch + emb_x_ch)
            self.combine_phase_mlp = _mlp(emb_phase_ch + emb_x_ch)

        _linear = self.network_factory.get_linear

        self.xyz_warp = _linear(cfg.combine_W, 3)

        dmin = cfg.d_scaling_min
        self.scaling_warp = nn.Sequential(
            _linear(cfg.combine_W, 3),
            nn.Tanh(),
            ScaleShift((1.0 - dmin) / 2.0, (1.0 + dmin) / 2.0),
        )

        self.axial_angle_warp = nn.Sequential(
            _linear(cfg.combine_W, 3),
            nn.Tanh(),
        )

        if cfg.flow_multiplicative:
            self.density_warp = nn.Sequential(
                _linear(cfg.combine_W, 1),
                FlowGate(cfg.flow_init_bias, cfg.flow_learnable_bias),
            )
        else:
            self.density_warp = nn.Sequential(
                _linear(cfg.combine_W, 1),
                Scale(D_DENSITY_SCALE),
            )

        self._last_regularization: dict[str, torch.Tensor] | None = None

    # ------------------------------------------------------------------
    def _encode(self, xyz: torch.Tensor, t: torch.Tensor,
                phase: torch.Tensor | None):
        """返回 (h_mov, h_flow)。"""
        x_emb = self.embed_fn(xyz)
        if t is not None and t.shape[-1] == 1:
            t_in = t
        else:
            t_in = t
        t_emb = self.embed_t_fn(t_in)

        if phase is None:
            h = self.combine_mlp(torch.cat([x_emb, t_emb], dim=-1))
            return h, h

        phase_emb = self.embed_phase_fn(phase)
        if self.combine_phase_mlp is not None:
            h_flow = self.combine_mlp(torch.cat([x_emb, t_emb], dim=-1))
            h_mov = self.combine_phase_mlp(torch.cat([x_emb, phase_emb], dim=-1))
        else:
            h = self.combine_mlp(torch.cat([x_emb, t_emb, phase_emb], dim=-1))
            h_mov = h_flow = h
        return h_mov, h_flow

    def _d_density_at(self, xyz: torch.Tensor, t: torch.Tensor,
                      phase: torch.Tensor | None) -> torch.Tensor:
        _, h_flow = self._encode(xyz, t, phase)
        return self.density_warp(h_flow)

    # ------------------------------------------------------------------
    def forward(self, xyz: torch.Tensor, t: torch.Tensor,
                phase: torch.Tensor | None = None,
                density: torch.Tensor | None = None) -> Deforms:
        cfg = self.cfg
        h_mov, h_flow = self._encode(xyz, t, phase)

        d_xyz = self.xyz_warp(h_mov)
        d_scaling = self.scaling_warp(h_mov)

        # 旋转：轴角 ω → 四元数，支持 max_rotation 软钳制
        axial_angle = self.axial_angle_warp(h_mov).float()
        omega = torch.sqrt((axial_angle ** 2).sum(dim=-1, keepdim=True) + 1e-10)
        if cfg.max_rotation is not None:
            clamped = torch.tanh(omega / cfg.max_rotation) * cfg.max_rotation
            axial_angle = axial_angle * (clamped / (omega + 1e-10))
            omega = clamped
        q_w = torch.cos(omega / 2.0)
        q_v = axial_angle / 2.0 * torch.sinc(omega / (2.0 * torch.pi))
        d_rotation = F.normalize(torch.cat([q_w, q_v], dim=-1).to(xyz), dim=-1)

        reg: dict[str, torch.Tensor] = {}

        if cfg.enable_flow:
            d_density = self.density_warp(h_flow)
            if cfg.flow_temporal_smooth and self.training:
                dt = cfg.flow_temporal_eps
                t_p = (t.detach() + dt).clamp(0.0, 1.0)
                phase_p = phase.detach() if phase is not None else None
                d_density_p = self._d_density_at(xyz.detach(), t_p, phase_p)
                reg["flow_temporal"] = ((d_density - d_density_p) / dt).pow(2).mean()
        else:
            # stage1：密度不变（乘法 m=1，加法 d_density=0）
            fill = 1.0 if cfg.flow_multiplicative else 0.0
            d_density = torch.full((xyz.shape[0], 1), fill,
                                   device=xyz.device, dtype=xyz.dtype)

        self._last_regularization = reg if reg else None
        return Deforms(d_xyz=d_xyz, d_scaling=d_scaling,
                       d_rotation=d_rotation, d_density=d_density)

    def get_last_regularization(self) -> dict[str, torch.Tensor] | None:
        return self._last_regularization

    # ------------------------------------------------------------------
    def freeze_by_names(self, freeze_prefixes: set[str]) -> None:
        """按前缀集合冻结参数（如 {"deform.motion"} → 冻结 motion 分支）。

        motion 分支 = 除 flow 前缀外的所有参数。
        """
        frozen_motion = any(p == "deform.motion" or p.startswith("deform.motion.")
                            for p in freeze_prefixes)
        frozen_flow = any(p == "deform.flow" or p.startswith("deform.flow.")
                          for p in freeze_prefixes)
        if not frozen_motion and not frozen_flow:
            return
        for name, p in self.named_parameters():
            is_flow = name.startswith(FLOW_PARAM_PREFIXES)
            if (is_flow and frozen_flow) or (not is_flow and frozen_motion):
                p.requires_grad = False
