"""密度控制：densify（clone/split）/ prune / density reset。

与旧 ``RotateXrayDensityController`` 语义一致：
- ``percent_dense`` 相对场景尺度判断大/小高斯；
- 梯度阈值用最近若干次分位数阈值的历史最大值；
- prune 用「有效密度」= 静态 density + flow 的 d_density EMA 均值；
- density reset: ``new = reset_density_scale * min(density, reset_density_min)``。

不同于旧实现：所有 optimizer 的每个 param group 都必须是单参数（name 与高斯属性名
一致），densify/prune 时同步替换 param 对象与 Adam 状态。
"""

from __future__ import annotations

from collections import deque

import torch
from torch import nn
from torch.optim import Optimizer

from ..config import DensifyConfig
from .gaussians import DENSITY, MEAN, ROTATION, SCALE, XrayGaussians


_GAUSS_KEYS = (MEAN, DENSITY, SCALE, ROTATION)


# ---------------------------------------------------------------------------
# optimizer <-> 参数同步工具
# ---------------------------------------------------------------------------
def _rebuild_param(optimizer: Optimizer, group: dict, new_data: torch.Tensor,
                   keep: torch.Tensor | None = None) -> None:
    """用 new_data 替换 group 的单参数，并同步 Adam 状态。

    ``keep`` 在**删行**时必须传入：参数是用 ``data[keep]`` 选的，
    Adam 矩也必须用同一个 mask 选，否则剪枝后动量与高斯完全错位
    （旧实现走 ``_resize_state`` 的 ``state[:n_new]`` 分支，只是截断）。
    """
    old_p = group["params"][0]
    new_p = nn.Parameter(new_data.detach().clone().requires_grad_(True))
    state = optimizer.state.pop(old_p, None)
    if state is not None:
        # exp_avg / exp_avg_sq 与参数同形
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state and torch.is_tensor(state[key]):
                if keep is not None:
                    state[key] = state[key][keep]
                else:
                    state[key] = _resize_state(state[key], new_data)
        optimizer.state[new_p] = state
    group["params"][0] = new_p


def _resize_state(state_tensor: torch.Tensor, new_data: torch.Tensor) -> torch.Tensor:
    """把 Adam 状态调整到 new_data 形状（缺的补零，多的截断）。"""
    n_old = state_tensor.shape[0]
    n_new = new_data.shape[0]
    if n_old == n_new:
        return state_tensor
    if n_new > n_old:
        pad = torch.zeros((n_new - n_old, *state_tensor.shape[1:]),
                          device=state_tensor.device, dtype=state_tensor.dtype)
        return torch.cat([state_tensor, pad], dim=0)
    return state_tensor[:n_new]


class DensifyController:
    def __init__(self, cfg: DensifyConfig):
        self.cfg = cfg
        self.cameras_extent = 1.0
        self.prune_extent = 1.0
        self._grad_threshold: float | None = None
        self._recent_percentiles: deque[float] = deque(maxlen=5)
        self.max_radii2D = None
        self.xyz_gradient_accum = None
        self.denom = None

    # ------------------------------------------------------------------
    def setup(self, n_gaussians: int, device, cameras_extent: float,
              prune_extent: float | None = None) -> None:
        self.cameras_extent = float(cameras_extent)
        self.prune_extent = float(prune_extent if prune_extent is not None else cameras_extent)
        self.max_radii2D = torch.zeros(n_gaussians, device=device)
        self.xyz_gradient_accum = torch.zeros((n_gaussians, 1), device=device)
        self.denom = torch.zeros((n_gaussians, 1), device=device)

    def _reset_states(self, n: int, device) -> None:
        self.max_radii2D = torch.zeros(n, device=device)
        self.xyz_gradient_accum = torch.zeros((n, 1), device=device)
        self.denom = torch.zeros((n, 1), device=device)

    # ------------------------------------------------------------------
    def before_backward(self, means2D: torch.Tensor) -> None:
        if self.cfg.enable:
            means2D.retain_grad()

    def after_backward(self, means2D: torch.Tensor, radii: torch.Tensor,
                       visibility_filter: torch.Tensor,
                       gaussians: XrayGaussians,
                       optimizers: list[Optimizer], step: int,
                       max_steps: int) -> dict[str, float]:
        """返回本步的密度统计（用于日志）。"""
        info: dict[str, float] = {}
        if not self.cfg.enable:
            return info
        if step >= self.cfg.densify_until_frac * max_steps:
            return info

        with torch.no_grad():
            self._update_states(means2D, radii, visibility_filter)

            if (step > self.cfg.densify_from_iter
                    and step % self.cfg.interval == 0
                    and step % self.cfg.reset_interval >= self.cfg.interval
                    and gaussians.n_gaussians < self.cfg.max_n_gaussians):
                max_screen = 20 if step > self.cfg.reset_interval else None
                info = self._densify_and_prune(max_screen, gaussians, optimizers)

            if step % self.cfg.reset_interval == 0 and self.cfg.enable_reset:
                self._reset_density(gaussians, optimizers)
                info["density_reset"] = 1.0
        return info

    # ------------------------------------------------------------------
    def _update_states(self, means2D, radii, visibility_filter) -> None:
        self.max_radii2D[visibility_filter] = torch.max(
            self.max_radii2D[visibility_filter], radii[visibility_filter]
        )
        grad = means2D.grad
        if grad is None:
            return
        g = grad.squeeze()[visibility_filter, :2]
        norm = torch.norm(g, dim=-1, keepdim=True)
        self.xyz_gradient_accum[visibility_filter] += norm
        self.denom[visibility_filter] += 1

    # ------------------------------------------------------------------
    def _densify_and_prune(self, max_screen_size, gaussians: XrayGaussians,
                           optimizers) -> dict[str, float]:
        cfg = self.cfg
        grads = self.xyz_gradient_accum / self.denom.clamp_min(1e-8)
        grads[grads.isnan()] = 0.0

        grad_norm = grads.norm(dim=-1)
        valid = grad_norm[torch.isfinite(grad_norm)]
        if valid.numel() > 0:
            pct = float(torch.quantile(valid, cfg.grad_percentile).item())
            self._recent_percentiles.append(pct)
            self._grad_threshold = max(self._recent_percentiles)

        n_before = gaussians.n_gaussians
        self._densify_and_clone(grads, gaussians, optimizers)
        self._densify_and_split(grads, gaussians, optimizers)

        # prune：有效密度 = density + d_density EMA
        density_for_prune = gaussians.get_density()
        rec = getattr(gaussians, "deforms_recorder", None)
        d_density_mean = None
        if rec is not None:
            try:
                d_mean = rec.get_deforms_mean()
                d_density_mean = d_mean.get("d_density")
                if d_density_mean is not None:
                    density_for_prune = density_for_prune + d_density_mean.to(density_for_prune.device)
            except Exception:
                pass

        prune_mask = (density_for_prune < cfg.cull_density_threshold).squeeze()
        if max_screen_size:
            big_vs = self.max_radii2D > max_screen_size
            big_ws = gaussians.get_scales().max(dim=1).values > 0.1 * self.prune_extent
            prune_mask = prune_mask | big_vs | big_ws

        self._prune_points(prune_mask, gaussians, optimizers)
        torch.cuda.empty_cache()

        return {
            "n_before": float(n_before),
            "n_after": float(gaussians.n_gaussians),
            "grad_threshold": float(self._grad_threshold) if self._grad_threshold else 0.0,
        }

    # ------------------------------------------------------------------
    def _densify_and_clone(self, grads, gaussians: XrayGaussians, optimizers) -> None:
        threshold = self._grad_threshold
        if threshold is None:
            return
        grad_norm = grads.norm(dim=-1)
        mask = grad_norm >= threshold
        mask = mask & (gaussians.get_scales().max(dim=1).values
                       <= self.cfg.percent_dense * self.cameras_extent)

        if not mask.any():
            return
        ext = {k: gaussians.gaussians[k].data[mask] for k in
               (MEAN, DENSITY, SCALE, ROTATION)}
        _cat_and_sync(ext, gaussians, optimizers)
        self._reset_states(gaussians.n_gaussians, gaussians.device)
        rec = getattr(gaussians, "deforms_recorder", None)
        if rec is not None:
            rec.clone_deforms_by_mask(mask, repeats=1)

    def _densify_and_split(self, grads, gaussians: XrayGaussians, optimizers,
                           N: int = 2) -> None:
        threshold = self._grad_threshold
        if threshold is None:
            return
        n_init = gaussians.n_gaussians
        scales = gaussians.get_scales()
        padded = torch.zeros(n_init, device=scales.device)
        padded[: grads.shape[0]] = grads.squeeze()[: n_init]

        mask = padded >= threshold
        mask = mask & (scales.max(dim=1).values > self.cfg.percent_dense * self.cameras_extent)
        props = torch.cat([gaussians.gaussians[k].data for k in
                           (MEAN, DENSITY, SCALE, ROTATION)], dim=-1)
        mask = mask & ~torch.any(torch.isnan(props), dim=-1)
        if not mask.any():
            return

        new_means, new_scales = _split_means_scales(gaussians, mask, N)
        ext = {
            MEAN: new_means,
            SCALE: new_scales,
            DENSITY: gaussians.gaussians[DENSITY].data[mask].repeat(N, 1),
            ROTATION: gaussians.gaussians[ROTATION].data[mask].repeat(N, 1),
        }
        _cat_and_sync(ext, gaussians, optimizers)
        self._reset_states(gaussians.n_gaussians, gaussians.device)
        rec = getattr(gaussians, "deforms_recorder", None)
        if rec is not None:
            rec.clone_deforms_by_mask(mask, repeats=N)

        # 移除被分裂的原点
        n_sel = int(mask.sum().item())
        prune_filter = torch.cat([
            mask,
            torch.zeros(N * n_sel, device=mask.device, dtype=torch.bool),
        ])
        self._prune_points(prune_filter, gaussians, optimizers)

    def _prune_points(self, mask, gaussians: XrayGaussians, optimizers) -> None:
        keep = ~mask
        for opt in optimizers:
            for group in opt.param_groups:
                if group["name"] not in _GAUSS_KEYS:
                    continue
                new_data = group["params"][0].data[keep]
                _rebuild_param(opt, group, new_data, keep=keep)
        _sync_gaussians(gaussians, optimizers)
        rec = getattr(gaussians, "deforms_recorder", None)
        if rec is not None:
            rec.filter_deforms_by_mask(keep)
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]
        self.max_radii2D = self.max_radii2D[keep]

    # ------------------------------------------------------------------
    def _reset_density(self, gaussians: XrayGaussians, optimizers) -> None:
        density = gaussians.get_density()
        target = torch.full_like(density, self.cfg.reset_density_min)
        new_activated = self.cfg.reset_density_scale * torch.min(density, target)
        from .gaussians import MU_WATER, inverse_softplus
        new_raw = inverse_softplus()(new_activated / MU_WATER)
        for opt in optimizers:
            for group in opt.param_groups:
                if group["name"] == DENSITY:
                    _rebuild_param(opt, group, new_raw)
        _sync_gaussians(gaussians, optimizers)


# ---------------------------------------------------------------------------
def _split_means_scales(gaussians: XrayGaussians, mask, N: int):
    from .gaussians import build_rotation, inverse_softplus

    scales = gaussians.get_scales()
    device = scales.device
    stds = scales[mask].repeat(N, 1)
    samples = torch.normal(mean=torch.zeros((stds.size(0), 3), device=device), std=stds)
    rots = build_rotation(gaussians.get_rotations()[mask]).repeat(N, 1, 1)
    new_means = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + \
        gaussians.get_means()[mask].repeat(N, 1)
    raw_scale = inverse_softplus()(scales[mask].repeat(N, 1) / (0.8 * N))
    return new_means, raw_scale


def _cat_and_sync(ext: dict[str, torch.Tensor], gaussians: XrayGaussians,
                  optimizers) -> None:
    for opt in optimizers:
        for group in opt.param_groups:
            name = group["name"]
            if name not in _GAUSS_KEYS or name not in ext:
                continue
            new_data = torch.cat([group["params"][0].data, ext[name]], dim=0)
            _rebuild_param(opt, group, new_data)
    _sync_gaussians(gaussians, optimizers)


def _sync_gaussians(gaussians: XrayGaussians, optimizers) -> None:
    """把 optimizer 里的单参数对象回写到 ParameterDict（保持同一对象）。"""
    for opt in optimizers:
        for group in opt.param_groups:
            if group["name"] not in _GAUSS_KEYS:
                continue
            gaussians.gaussians[group["name"]] = group["params"][0]
