"""评估：3D 分割/形状/拓扑指标 + 2D grid 指标。"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from .metrics3d import (
    SegmentationMetricsComputer,
    average_symmetric_surface_distance,
    compute_aabb_mask,
    normalized_surface_dice,
    skeleton_graph_stats,
    wasserstein1,
)
from .losses.image_loss import _ensure_nchw
from .losses.ssim import ssim as ssim_fn


def evaluate_3d(pred_volume: np.ndarray, gt_label: np.ndarray, spacing,
                threshold: float = 0.0344, tau=(1.0, 2.0)) -> dict[str, float]:
    """对预测密度体计算 3D 分割 + 形状 + 拓扑指标。"""
    gt = (gt_label > 0).astype(np.uint8)
    aabb = compute_aabb_mask(gt)
    pred = ((pred_volume > threshold) & aabb).astype(np.uint8)

    computer = SegmentationMetricsComputer(gt, aabb, tuple(spacing))
    seg = computer.compute(torch.from_numpy(pred.astype(bool)))
    dens = computer.compute_density(torch.from_numpy(pred_volume.astype(np.float32)))

    out: dict[str, float] = {}
    out.update({f"seg/{k}": float(v) for k, v in seg.items()})
    out.update({f"density/{k}": float(v) for k, v in dens.items()})

    # 形状
    for t in tau:
        out[f"shape/NSD{t:g}"] = normalized_surface_dice(pred, gt, spacing, t)
    out["shape/assd"] = average_symmetric_surface_distance(pred, gt, spacing)

    # 拓扑
    from skimage.morphology import skeletonize
    gt_stats = skeleton_graph_stats(skeletonize(gt, method="lee"), spacing)
    pred_stats = skeleton_graph_stats(skeletonize(pred, method="lee"), spacing)
    out["topo/gt_n_branches"] = float(gt_stats["n_branches"])
    out["topo/n_branches"] = float(pred_stats["n_branches"])
    out["topo/branch_len_mean"] = float(pred_stats["branch_len_mean"])
    out["topo/w1_len"] = wasserstein1(pred_stats["branch_lens"], gt_stats["branch_lens"])
    return out


@torch.no_grad()
def evaluate_2d(trainer, max_batches: int = 0) -> dict[str, float]:
    """在 grid 验证集上计算 2D 指标（psnr / ssim），可扩展 lpips。"""
    from .core.deform import apply_deform
    from .core.renderer import render

    psnrs, ssims = [], []
    n_total = len(trainer.val_loader)
    limit = n_total if max_batches <= 0 else min(max_batches, n_total)
    for i, item in enumerate(trainer.val_loader):
        if i >= limit:
            break
        camera, image, _ = item
        camera = camera.to(trainer.device)
        gt = image.gt_image.to(trainer.device)
        n = trainer.gaussians.n_gaussians
        t = camera.time.unsqueeze(0).expand(n, -1)
        ph = camera.phase.unsqueeze(0).expand(n, -1)
        xyz = trainer.gaussians.get_means()
        d = trainer.deform(xyz.detach(), t.detach(), ph.detach())
        nx, ns, nr, nd = apply_deform(
            xyz, trainer.gaussians.get_scales(), trainer.gaussians.get_rotations(),
            trainer.gaussians.get_density(), d, trainer.cfg.deform.flow_multiplicative)
        out = render(nx, ns, nr, nd, camera)

        pred = _ensure_nchw(out["gray_image"].clamp(0, 1))
        g = _ensure_nchw(gt)
        mse = ((pred - g) ** 2).mean().item()
        psnrs.append(-10 * math.log10(max(mse, 1e-12)))
        ssims.append(ssim_fn(pred.float(), g.float()).item())

    return {
        "2d/psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "2d/ssim": float(np.mean(ssims)) if ssims else 0.0,
        "2d/n_images": float(len(psnrs)),
    }
