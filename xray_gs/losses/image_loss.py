"""训练损失：图像重建（L1 + SSIM）+ flow 正则 + 沿射线深度正则。

精简自旧 ``RotateXrayMetricsWithFlow``，只保留两阶段实验实际使用的项：
gray / ssim / d_density 幅值 / flow gate / flow 空间&时间平滑 / depth_conc / depth_scale。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from ..config import LossConfig
from ..core.deform import Deforms
from ..core.gaussians import XrayGaussians, build_rotation
from .ssim import l1_loss, l2_loss, ssim


def _ensure_nchw(x: torch.Tensor) -> torch.Tensor:
    """统一为 (1, 1, H, W) 灰度（与旧实现一致：多余通道取第一通道）。"""
    if x.dim() == 2:
        x = x[None, None]
    elif x.dim() == 3:
        x = x[None]
    elif x.dim() != 4:
        while x.dim() > 4:
            x = x[0]
        if x.dim() == 3:
            x = x[None]
        elif x.dim() != 4:
            raise ValueError(f"unsupported image dim {x.dim()}")
    if x.shape[1] != 1:
        x = x[:, :1]
    return x


def compute_loss(
    pred_gray: torch.Tensor,
    gt_image: torch.Tensor,
    gaussians: XrayGaussians,
    deforms: Deforms,
    deforms_mean: dict[str, torch.Tensor],
    deforms_var: dict[str, torch.Tensor],
    camera,
    step: int,
    cfg: LossConfig,
    flow_multiplicative: bool,
    deform_reg: Optional[dict[str, torch.Tensor]] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred = _ensure_nchw(pred_gray)
    gt = _ensure_nchw(gt_image)
    device = pred.device

    # ---- 图像重建 ----
    if cfg.rgb_diff_loss == "l2":
        gray_loss = l2_loss(pred, gt)
    else:
        gray_loss = l1_loss(pred, gt)

    # SSIM 在 fp32 + 关闭 autocast 下计算（16-mixed 下标准 SSIM 会溢出）
    with torch.autocast(device_type=device.type, enabled=False):
        ssim_metric = ssim(pred.float(), gt.float())
    ssim_loss = 1.0 - ssim_metric

    # ---- d_density 幅值 ----
    d_density = deforms.d_density
    d_density_mean = deforms_mean["d_density"].abs()
    d_density_std = deforms_var["d_density"].sqrt()
    if flow_multiplicative:
        d_density_upper = (1.0 - d_density_mean).mean()
    else:
        d_density_upper = (d_density_mean + 2 * d_density_std).mean()

    # ---- flow gate（把 flow 限制在高密度区）----
    flow_gate_loss = torch.zeros((), device=device)
    if cfg.w_flow_gate > 0:
        base_density = gaussians.get_density()
        threshold = torch.quantile(base_density.detach(), cfg.flow_gate_quantile)
        gate = torch.sigmoid(-cfg.flow_gate_sharpness * (base_density.detach() - threshold))
        flow_gate_loss = (d_density.abs() * gate).mean()

    # ---- flow 空间平滑（3D kNN）----
    flow_spatial_loss = torch.zeros((), device=device)
    if cfg.w_flow_spatial_smooth > 0:
        flow_spatial_loss = _spatial_smooth(
            gaussians.get_means(), d_density, cfg.flow_smooth_sample,
            cfg.flow_smooth_k, device,
        )

    # ---- flow 时间平滑（由 deform 的有限差分探针提供）----
    flow_temporal_loss = torch.zeros((), device=device)
    if deform_reg is not None and "flow_temporal" in deform_reg:
        flow_temporal_loss = deform_reg["flow_temporal"]

    # ---- 沿射线深度正则 ----
    depth_conc_loss = torch.zeros((), device=device)
    depth_scale_loss = torch.zeros((), device=device)
    if cfg.w_depth_conc > 0 or cfg.w_depth_scale > 0:
        depth_conc_loss, depth_scale_loss = _depth_regularizers(
            gaussians, camera, step, cfg, device
        )

    loss = (
        cfg.w_gray * gray_loss
        + cfg.w_ssim * ssim_loss
        + cfg.w_d_density * d_density_upper
        + cfg.w_flow_gate * flow_gate_loss
        + cfg.w_flow_spatial_smooth * flow_spatial_loss
        + cfg.w_flow_temporal_smooth * flow_temporal_loss
        + cfg.w_depth_conc * depth_conc_loss
        + cfg.w_depth_scale * depth_scale_loss
    )

    metrics = {
        "loss": loss,
        "gray_loss": gray_loss,
        "ssim_loss": ssim_loss,
        "psnr": -10.0 * torch.log10(gray_loss.clamp_min(1e-12)),
        "d_density_upper": d_density_upper,
        "flow_gate_loss": flow_gate_loss,
        "flow_spatial_smooth": flow_spatial_loss,
        "flow_temporal_smooth": flow_temporal_loss,
        "depth_conc_loss": depth_conc_loss,
        "depth_scale_loss": depth_scale_loss,
    }
    return loss, metrics


# ---------------------------------------------------------------------------
def _spatial_smooth(means: torch.Tensor, d_density: torch.Tensor, sample: int,
                    k: int, device) -> torch.Tensor:
    n = means.shape[0]
    m = min(sample, n)
    perm = torch.randperm(n, device=device)[:m]
    m_means = means[perm]
    k = min(k, n - 1)

    chunk = 4096
    best_d2 = torch.full((m, k), float("inf"), device=device)
    best_idx = torch.zeros((m, k), dtype=torch.long, device=device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d2 = ((m_means[:, None, :] - means[s:e][None, :, :]) ** 2).sum(-1).detach()
        cand_idx = torch.cat(
            [best_idx, torch.arange(s, e, device=device).expand(m, -1)], dim=1)
        cand_d2 = torch.cat([best_d2, d2], dim=1)
        vals, idx = cand_d2.topk(k, dim=1, largest=False)
        best_d2, best_idx = vals, cand_idx.gather(1, idx)

    dd = d_density.squeeze(-1)
    dd_i = dd[perm][:, None]
    dd_j = dd[best_idx]
    return ((dd_i - dd_j) ** 2).mean()


def _depth_regularizers(gaussians: XrayGaussians, camera, step: int,
                        cfg: LossConfig, device):
    means = gaussians.get_means()
    density = gaussians.get_density().squeeze(-1)
    w2c = camera.world_to_camera
    campos = camera.camera_center

    # w2c 存的是转置形式：[[R^T,0],[T,1]]
    R_view = w2c[:3, :3].T
    T_view = w2c[3, :3]
    p_cam = means @ R_view.T + T_view

    depth_scale_loss = torch.zeros((), device=device)
    if cfg.w_depth_scale > 0:
        v = means - campos
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        Rg = build_rotation(gaussians.get_rotations())
        Rtv = torch.einsum("nd,nde->ne", v, Rg)
        sigma_depth = (gaussians.get_scales() * Rtv).norm(dim=-1)
        depth_scale_loss = (density * F.relu(sigma_depth - cfg.depth_scale_tau)).mean()

    depth_conc_loss = torch.zeros((), device=device)
    if cfg.w_depth_conc > 0:
        n = means.shape[0]
        m = min(cfg.depth_conc_sample, n)
        perm = torch.randperm(n, device=device)[:m]
        xy = p_cam[:, :2] / p_cam[:, 2:3].clamp_min(1e-6)
        z = p_cam[:, 2]
        d2_2d = ((xy[perm][:, None, :] - xy[None, :, :]) ** 2).sum(-1).detach()
        d2_2d.scatter_(1, perm[:, None], float("inf"))
        k = min(cfg.depth_conc_k, n - 1)
        _, nn_idx = d2_2d.topk(k, dim=1, largest=False)

        z_i = z[perm][:, None]
        z_j = z[nn_idx]
        if cfg.depth_conc_detach_target:
            z_j = z_j.detach()
        dz = z_i - z_j
        if cfg.depth_conc_clamp > 0:
            adz = dz.abs()
            c = cfg.depth_conc_clamp
            dz_pen = torch.where(adz < c, dz ** 2, 2 * c * adz - c ** 2)
        else:
            dz_pen = dz ** 2

        w_ij = density[perm][:, None] * density[nn_idx]
        if cfg.depth_conc_detach_weight:
            w_ij = w_ij.detach()
        raw = (w_ij * dz_pen).mean()

        scale = 1.0
        if cfg.depth_conc_ramp_steps > 0:
            scale = min(1.0, step / cfg.depth_conc_ramp_steps)
        depth_conc_loss = scale * raw

    return depth_conc_loss, depth_scale_loss
