"""X 射线高斯参数：means / scales / rotations / density（无 SH、无 opacity）。

激活方式与旧实现一致：
- scales: Softplus(threshold=10)
- rotations: L2 normalize
- density: MU_WATER * Softplus(threshold=10)   (MU_WATER = 0.002 mm^-1)
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MU_WATER = 0.002  # mm^-1

MEAN = "means"
DENSITY = "density"
SCALE = "scales"
ROTATION = "rotations"
PROPERTY_KEYS = (MEAN, DENSITY, SCALE, ROTATION)


# ---------------------------------------------------------------------------
# 数学工具
# ---------------------------------------------------------------------------
def inverse_softplus(beta: float = 1.0, epsilon: float = 1e-6):
    """数值稳定的 softplus 逆（fp16 安全）。"""
    def _fwd(x: torch.Tensor) -> torch.Tensor:
        stable = torch.log(torch.expm1(beta * x) + epsilon) / beta
        is_large = (beta * x) > 9.0
        return torch.where(is_large, x, stable)
    return _fwd


def knn_distances(x: torch.Tensor, k: int = 4) -> torch.Tensor:
    """返回每个点到最近 k 个点（含自身，距离 0）的距离，形状 (N, k)。"""
    with torch.no_grad():
        d = torch.cdist(x.float(), x.float())
        d, _ = torch.sort(d, dim=-1)
    return d[:, :k]


def build_rotation(q: torch.Tensor) -> torch.Tensor:
    """四元数 (w,x,y,z) → 旋转矩阵 (N,3,3)。"""
    q = q / torch.sqrt((q ** 2).sum(dim=-1, keepdim=True))
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.zeros((q.size(0), 3, 3), device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_scaling_rotation(s: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """L = R @ diag(s)，返回 (N,3,3)。"""
    L = torch.zeros((s.shape[0], 3, 3), dtype=s.dtype, device=s.device)
    R = build_rotation(q)
    L[:, 0, 0] = s[:, 0]
    L[:, 1, 1] = s[:, 1]
    L[:, 2, 2] = s[:, 2]
    return R @ L


def strip_lowerdiag(L: torch.Tensor) -> torch.Tensor:
    """对称 3x3 → 6 维（xx, xy, xz, yy, yz, zz）。"""
    return torch.stack(
        [L[:, 0, 0], L[:, 0, 1], L[:, 0, 2], L[:, 1, 1], L[:, 1, 2], L[:, 2, 2]],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# 高斯参数容器
# ---------------------------------------------------------------------------
class XrayGaussians(nn.Module):
    """X 射线高斯（ParameterDict 与旧 ckpt 参数名兼容）。"""

    def __init__(self):
        super().__init__()
        self.gaussians = nn.ParameterDict()
        self.scale_activation = nn.Softplus(threshold=10.0)
        self._density_softplus = nn.Softplus(threshold=10.0)
        self.scale_inverse_activation = inverse_softplus()
        # 形变 EMA 记录（densify/prune 的「有效密度」用）
        from .deform import DeformsMARecorder
        self.deforms_recorder = DeformsMARecorder()

    # ---- 尺寸 / 访问 ----
    @property
    def n_gaussians(self) -> int:
        return self.gaussians[MEAN].shape[0]

    @property
    def device(self) -> torch.device:
        return self.gaussians[MEAN].device

    def get_means(self) -> torch.Tensor:
        return self.gaussians[MEAN]

    def get_scales(self) -> torch.Tensor:
        return self.scale_activation(self.gaussians[SCALE])

    def get_rotations(self) -> torch.Tensor:
        return F.normalize(self.gaussians[ROTATION], dim=-1)

    def get_density(self) -> torch.Tensor:
        return MU_WATER * self._density_softplus(self.gaussians[DENSITY])

    def get_covariance(self, scaling_modifier: float = 1.0) -> torch.Tensor:
        L = build_scaling_rotation(scaling_modifier * self.get_scales(), self.get_rotations())
        return strip_lowerdiag(L @ L.transpose(1, 2))

    # ---- 初始化 ----
    def _identity_rotations(self, n: int, device) -> torch.Tensor:
        q = torch.zeros((n, 4), device=device)
        q[:, 0] = 1.0
        return q

    def setup_from_number(self, n: int, device: str | torch.device = "cuda") -> None:
        self.set_properties({
            MEAN: torch.zeros(n, 3, device=device),
            DENSITY: torch.ones(n, 1, device=device),
            SCALE: torch.zeros(n, 3, device=device),
            ROTATION: self._identity_rotations(n, device),
        })
        self.deforms_recorder.setup(n, device)

    def setup_from_pcd(self, xyz: np.ndarray | torch.Tensor,
                       init_scale: float = 1.0) -> None:
        """从点云初始化；scale = kNN 平均距离 × init_scale。"""
        pts = torch.as_tensor(xyz, dtype=torch.float32)
        n = pts.shape[0]
        dist_avg = torch.sqrt((knn_distances(pts, 4)[:, 1:] ** 2).mean(dim=-1))
        raw_scale = self.scale_inverse_activation(dist_avg * init_scale)
        scales = raw_scale.unsqueeze(-1).repeat(1, 3)
        self.set_properties({
            MEAN: pts,
            DENSITY: torch.ones(n, 1),
            SCALE: scales,
            ROTATION: self._identity_rotations(n, pts.device),
        })
        self.deforms_recorder.setup(n, pts.device)

    def set_properties(self, props: dict[str, torch.Tensor]) -> None:
        for key in PROPERTY_KEYS:
            if key in props:
                self.gaussians[key] = nn.Parameter(props[key].float())

    # ---- densify / prune 支持 ----
    def replace_tensor(self, name: str, tensor: torch.Tensor) -> None:
        with torch.no_grad():
            self.gaussians[name].data = tensor.detach()
