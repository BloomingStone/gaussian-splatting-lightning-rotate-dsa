"""评估：3D 分割/形状/拓扑指标 + 2D grid 指标（含血管区域与伪影指标）。

3D（``evaluate_3d``）对应旧 ``scripts/eval/compute_shape_metrics.py`` 的全部输出：

* 分割/密度（``metrics3d.SegmentationMetricsComputer``）：
  dice / precision / recall / hd95 / cldice / dist_avg_cl / hd95_cl
  soft_dice / roc_auc / pr_auc
* 形状：NSD（τ mm 容差表面 Dice）、ASSD（平均对称表面距离）
* 中心线拓扑：n_endpoints / n_junctions / n_branches / branch_len_mean / w1_len

2D（``evaluate_2d``）对应旧 ``scripts/eval/compute_artifact_metrics.py``：
整图 psnr/ssim + 血管区域 v_psnr/v_ssim/v_l1 + 伪影 edge_sharpness/spike_score/
ghost_score/edge_contrast。
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

from .artifact_metrics import compute_artifact_metrics
from .metrics3d import (
    SegmentationMetricsComputer,
    average_symmetric_surface_distance,
    compute_aabb_mask,
    normalized_surface_dice,
    skeleton_graph_stats,
    wasserstein1,
)

# ---------------------------------------------------------------------------
# 3D
# ---------------------------------------------------------------------------
_SEG_KEYS = ("dice", "precision", "recall", "hd95", "cldice",
             "dist_avg_cl", "hd95_cl")


def _bbox_slice(gt: np.ndarray) -> tuple[slice, slice, slice]:
    """label 的包围盒切片。

    label 外全是零背景，裁剪不改变任何指标，但能把骨架化 / KDTree 的规模降低
    一个量级（旧 ``compute_shape_metrics.py`` 同样做法）。
    """
    coords = np.argwhere(gt > 0)
    if len(coords) == 0:
        return tuple(slice(0, s) for s in gt.shape)  # type: ignore[return-value]
    mn, mx = coords.min(0), coords.max(0)
    return tuple(slice(int(mn[i]), int(mx[i]) + 1) for i in range(3))  # type: ignore[return-value]


def evaluate_3d(pred_volume: np.ndarray, gt_label: np.ndarray, spacing,
                threshold: float | Sequence[float] = 0.0344,
                tau: Sequence[float] = (1.0, 2.0),
                crop: bool = True) -> dict[str, float]:
    """对预测密度体计算 3D 分割 + 形状 + 拓扑指标。

    Args:
        pred_volume: 预测密度体 ``(D, H, W)``。
        gt_label: GT 标签（>0 为血管）。
        spacing: 体素间距 ``(sz, sy, sx)``（mm）。
        threshold: 单一阈值，或多阈值序列。多阈值时各项指标加 ``thd-{t}/`` 前缀。
        tau: NSD 容差（mm）。
        crop: 裁剪到 label 包围盒以加速（指标不变）。
    """
    from skimage.morphology import skeletonize

    multi = not isinstance(threshold, (int, float, np.floating, np.integer))
    thresholds = list(threshold) if multi else [float(threshold)]  # type: ignore[arg-type]
    prefix = (lambda t: f"thd-{float(t):g}/") if multi else (lambda t: "")

    gt_full = (gt_label > 0).astype(np.uint8)
    aabb_full = compute_aabb_mask(gt_full)
    vol = np.asarray(pred_volume)

    # 骨架统计始终在 label 包围盒内做：bbox 外没有前景，结果与全图完全等价，
    # 但骨架化 / 邻域遍历的规模降低一个量级。
    bbox = _bbox_slice(gt_full)

    if crop:
        gt = gt_full[bbox]
        pv = vol[bbox]
        roi = np.ones_like(gt, dtype=bool)
    else:
        gt = gt_full
        pv = vol
        roi = aabb_full

    computer = SegmentationMetricsComputer(gt, roi, tuple(float(s) for s in spacing))
    dens = computer.compute_density(torch.from_numpy(pv.astype(np.float32)))

    gt_stats = skeleton_graph_stats(
        skeletonize(gt_full[bbox], method="lee"), spacing)

    out: dict[str, float] = {
        "density/soft_dice": float(dens["soft_dice"]),
        "density/roc_auc": float(dens["roc_auc"]),
        "density/pr_auc": float(dens["pr_auc"]),
        "gt/n_endpoints": float(gt_stats["n_endpoints"]),
        "gt/n_junctions": float(gt_stats["n_junctions"]),
        "gt/n_branches": float(gt_stats["n_branches"]),
        "gt/branch_len_mean": float(gt_stats["branch_len_mean"]),
    }

    for t in thresholds:
        tag = prefix(t)
        pred_full = ((vol > float(t)) & aabb_full).astype(np.uint8)
        # crop=True → 在包围盒内算（与旧独立评估脚本一致）
        # crop=False → 在全图上算（与旧训练期日志一致）
        pred = pred_full[bbox] if crop else pred_full

        seg = computer.compute(torch.from_numpy(pred.astype(bool)))
        for k in _SEG_KEYS:
            out[f"{tag}seg/{k}"] = float(seg[k])

        for tt in tau:
            out[f"{tag}shape/NSD{float(tt):g}"] = normalized_surface_dice(
                pred, gt, spacing, float(tt))
        out[f"{tag}shape/assd"] = average_symmetric_surface_distance(pred, gt, spacing)

        p_stats = skeleton_graph_stats(
            skeletonize(pred_full[bbox], method="lee"), spacing)
        out[f"{tag}topo/n_endpoints"] = float(p_stats["n_endpoints"])
        out[f"{tag}topo/n_junctions"] = float(p_stats["n_junctions"])
        out[f"{tag}topo/n_branches"] = float(p_stats["n_branches"])
        out[f"{tag}topo/branch_len_mean"] = float(p_stats["branch_len_mean"])
        out[f"{tag}topo/w1_len"] = wasserstein1(
            p_stats["branch_lens"], gt_stats["branch_lens"])

    return out


# ---------------------------------------------------------------------------
# 2D
# ---------------------------------------------------------------------------
_ARTIFACT_KEYS = ("psnr", "ssim", "v_psnr", "v_ssim", "v_l1",
                  "edge_sharpness", "spike_score", "ghost_score", "edge_contrast")


@torch.no_grad()
def evaluate_2d(trainer, max_batches: int = 0) -> dict[str, float]:
    """在 grid 验证集上计算 2D 指标（整体 + 血管区域 + 伪影）。"""
    from .core.deform import apply_deform
    from .core.renderer import render

    n_total = len(trainer.val_loader)
    limit = n_total if max_batches <= 0 else min(max_batches, n_total)

    collected: dict[str, list[float]] = {k: [] for k in _ARTIFACT_KEYS}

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

        # (1, H, W) 与 (3, H, W) → (H, W) 灰度；三通道内容一致
        pred_np = out["gray_image"].detach().clamp(0.0, 1.0)[0].cpu().numpy()
        gt_np = gt[0].detach().cpu().numpy()
        mask_np = None
        if getattr(image, "mask", None) is not None:
            mask_np = image.mask[0].detach().cpu().numpy()

        m = compute_artifact_metrics(gt_np, pred_np, mask_np)
        for k in _ARTIFACT_KEYS:
            v = m.get(k, float("nan"))
            if v is not None and math.isfinite(float(v)):
                collected[k].append(float(v))

    res: dict[str, float] = {
        f"2d/{k}": (float(np.mean(v)) if v else float("nan"))
        for k, v in collected.items()
    }
    res["2d/n_images"] = float(max(len(collected["psnr"]), 0))
    return res
