"""3D segmentation metric utilities (MONAI / PyTorch).

Uses MONAI metrics for GPU-accelerated computation.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from monai.losses.cldice import soft_skel
from scipy.spatial import KDTree
from skimage.morphology import skeletonize
from monai.metrics import (
    compute_average_precision,          # type: ignore[import]
    compute_confusion_matrix_metric,    # type: ignore[import]
    compute_dice,                       # type: ignore[import]
    compute_hausdorff_distance,         # type: ignore[import]
    compute_roc_auc,                    # type: ignore[import]
    get_confusion_matrix,               # type: ignore[import]
)


def _soft_cl_dice(
    gt_fg: torch.Tensor,
    pred_fg: torch.Tensor,
    iter_: int = 3,
    smooth: float = 1.0,
) -> torch.Tensor:
    """clDice on the *foreground* channel only, ``(B, 1, D, H, W)``.

    Mathematically identical to MONAI's ``SoftclDiceLoss`` (which one-hot
    encodes to ``(B, 2, D, H, W)`` and then reduces only over the foreground
    channel via ``[:, 1:, ...]``), but it never materialises the background
    channel nor the 2-channel one-hot tensors.  The two skeletonisations are
    computed sequentially and the first one is freed before the second, which
    roughly halves peak GPU memory on large 3D volumes.

    Returns clDice in ``[0, 1]`` (higher is better).
    """
    skel_pred = soft_skel(pred_fg, iter_)
    tprec = (torch.sum(skel_pred * gt_fg) + smooth) / (torch.sum(skel_pred) + smooth)
    del skel_pred

    skel_true = soft_skel(gt_fg, iter_)
    tsens = (torch.sum(skel_true * pred_fg) + smooth) / (torch.sum(skel_true) + smooth)
    del skel_true

    return 2.0 * tprec * tsens / (tprec + tsens)


def _skeleton_coords(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
) -> np.ndarray | None:
    """Skeletonize *mask* and return point coordinates scaled by *spacing*.

    Args:
        mask: (D, H, W) bool array.
        spacing: Voxel spacing ``(sz, sy, sx)``.

    Returns:
        (N, 3) float64 array of skeleton point coordinates in mm,
        or ``None`` if the skeleton is empty.
    """
    sk = skeletonize(mask, method="lee")
    if sk.sum() == 0:
        return None
    coords = np.argwhere(sk).astype(np.float64)
    coords *= np.array(spacing, dtype=np.float64)
    return coords


# ---------------------------------------------------------------------------
# SegmentationMetricsComputer (cached class interface)
# ---------------------------------------------------------------------------


class SegmentationMetricsComputer:
    """Cached 3D segmentation metric computer.

    Initialised *once* with ground-truth data; reuse across multiple prediction
    volumes and binarisation thresholds to avoid redundant GT device transfers,
    skeletonisations, and KD-tree constructions.

    Usage::

        computer = SegmentationMetricsComputer(gt_np, aabb_roi_np, spacing)
        for pred_mask in [...]:
            seg_metrics = computer.compute(pred_mask)

        density_metrics = computer.compute_density(density_vol)
    """

    def __init__(
        self,
        gt: np.ndarray,
        aabb_roi: np.ndarray,
        spacing: tuple[float, float, float],
    ) -> None:
        """
        Args:
            gt: (D, H, W) bool numpy array — ground-truth label.
            aabb_roi: (D, H, W) bool numpy array — AABB region of interest.
            spacing: Voxel spacing ``(sz, sy, sx)`` in mm.
        """
        self._gt_np = gt
        self._aabb_roi_np = aabb_roi
        self._spacing = spacing

        self._gt_sum = int(gt.sum())

        # ---- Pre-compute GT skeleton + KD-tree (one-off) ----
        gt_skel = skeletonize(gt, method="lee")
        if gt_skel.sum() > 0:
            gt_coords = np.argwhere(gt_skel).astype(np.float64)
            gt_coords *= np.array(spacing, dtype=np.float64)
            self._gt_skel_coords = gt_coords
            self._gt_skel_tree = KDTree(gt_coords)
        else:
            self._gt_skel_coords = None
            self._gt_skel_tree = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(self, pred: torch.Tensor) -> dict[str, float]:
        """Compute threshold-based segmentation metrics for a binary prediction.

        Args:
            pred: (D, H, W) bool tensor on any device.

        Returns:
            dict with keys ``dice``, ``precision``, ``recall``, ``hd95``,
            ``cldice``, ``dist_avg_cl``, ``hd95_cl``.
        """
        pred = pred.to(dtype=torch.bool)
        pred_sum = int(pred.sum().item())

        both_empty = (pred_sum == 0) and (self._gt_sum == 0)
        one_empty = (pred_sum == 0) != (self._gt_sum == 0)

        if both_empty:
            return {
                "dice": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "hd95": 0.0,
                "cldice": 1.0,
                "dist_avg_cl": 0.0,
                "hd95_cl": 0.0,
            }

        # --- MONAI expects (1, 1, D, H, W) float ---
        pred_bc = pred.unsqueeze(0).unsqueeze(0).float()
        gt_t = torch.from_numpy(self._gt_np).to(
            device=pred.device, dtype=torch.float32
        )
        gt_bc = gt_t.unsqueeze(0).unsqueeze(0)

        # ── Dice ──
        dice = float(compute_dice(pred_bc, gt_bc, include_background=False).item())

        # ── Precision / Recall ──
        cm = get_confusion_matrix(y_pred=pred_bc, y=gt_bc, include_background=False)
        precision = float(compute_confusion_matrix_metric("precision", cm).item())
        recall = float(compute_confusion_matrix_metric("recall", cm).item())
        if math.isnan(precision):
            precision = 1.0 if self._gt_sum == 0 else 0.0
        if math.isnan(recall):
            recall = 1.0 if pred_sum == 0 else 0.0

        # ── HD95 (CPU distance transform: faster and lighter than GPU) ──
        if one_empty:
            hd95 = float("inf")
        else:
            pred_bc_cpu = pred.unsqueeze(0).unsqueeze(0).cpu().float()
            gt_bc_cpu = torch.from_numpy(self._gt_np).unsqueeze(0).unsqueeze(0).float()
            hd95 = float(
                compute_hausdorff_distance(
                    pred_bc_cpu, gt_bc_cpu, percentile=95, spacing=self._spacing,
                ).item()
            )

        # ── Soft clDice (foreground-only, ~halves peak GPU memory) ──
        cldice = float(_soft_cl_dice(gt_bc, pred_bc).item())

        # ── Centerline distances (CPU, using cached GT skeleton) ──
        if one_empty:
            dist_avg_cl = float("inf")
            hd95_cl = float("inf")
        else:
            pred_np = pred.cpu().numpy()
            pred_skel_coords = _skeleton_coords(pred_np, self._spacing)

            if pred_skel_coords is None:
                dist_avg_cl = float("inf")
                hd95_cl = float("inf")
            else:
                tree_pred = KDTree(pred_skel_coords)

                # pred skeleton → GT skeleton
                d_p2g, _ = self._gt_skel_tree.query(pred_skel_coords, k=1)  # type: ignore[union-attr]
                # GT skeleton → pred skeleton
                d_g2p, _ = tree_pred.query(self._gt_skel_coords, k=1)       # type: ignore[union-attr]

                all_dists = np.concatenate([d_p2g, d_g2p])
                dist_avg_cl = float(all_dists.mean())
                hd95_cl = float(np.percentile(all_dists, 95))

        return {
            "dice": dice,
            "precision": precision,
            "recall": recall,
            "hd95": hd95,
            "cldice": cldice,
            "dist_avg_cl": dist_avg_cl,
            "hd95_cl": hd95_cl,
        }

    def compute_density(self, density: torch.Tensor) -> dict[str, float]:
        """Compute threshold-free density-based metrics.

        Args:
            density: (D, H, W) float tensor of predicted density values.

        Returns:
            dict with keys ``soft_dice``, ``roc_auc``, ``pr_auc``.
        """
        roi = torch.from_numpy(self._aabb_roi_np).to(
            device=density.device, dtype=torch.bool,
        )
        gt_t = torch.from_numpy(self._gt_np).to(
            device=density.device, dtype=torch.bool,
        )

        d_flat = density[roi].float()
        g_flat = gt_t[roi].float()

        # ── Soft Dice ──
        d_min = d_flat.min()
        d_max = d_flat.max()
        denom_range = d_max - d_min
        if denom_range > 1e-8:
            I = (d_flat - d_min) / denom_range
        else:
            I = torch.zeros_like(d_flat)

        numerator = 2.0 * (I * g_flat).sum()
        denominator = (I * I).sum() + (g_flat * g_flat).sum() + 1e-8
        soft_dice = float((numerator / denominator).item())

        # ── ROC-AUC ──
        try:
            roc_auc = float(compute_roc_auc(d_flat, g_flat))   # type: ignore
        except Exception:
            roc_auc = float("nan")

        # ── PR-AUC ──
        try:
            pr_auc = float(compute_average_precision(d_flat, g_flat))  # type: ignore
        except Exception:
            pr_auc = float("nan")

        return {"soft_dice": soft_dice, "roc_auc": roc_auc, "pr_auc": pr_auc}





# ===========================================================================
# 形状 / 拓扑指标（NSD / ASSD / 骨架拓扑 / 分支长度 Wasserstein）
# ===========================================================================
from scipy.ndimage import binary_dilation, binary_erosion  # noqa: E402


def compute_aabb_mask(label: np.ndarray) -> np.ndarray:
    """3D label 的轴对齐包围盒（bool mask）。"""
    mask = label > 0
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    coords = np.argwhere(mask)
    mn, mx = coords.min(axis=0), coords.max(axis=0)
    aabb = np.zeros_like(mask, dtype=bool)
    aabb[mn[0]:mx[0] + 1, mn[1]:mx[1] + 1, mn[2]:mx[2] + 1] = True
    return aabb


def surface_voxels(mask: np.ndarray) -> np.ndarray:
    return mask & ~binary_erosion(mask)


def normalized_surface_dice(pred: np.ndarray, gt: np.ndarray,
                            spacing, tau_mm: float) -> float:
    """NSD: 边界体素在 tau 内即算命中的表面 Dice。"""
    sp, sg = surface_voxels(pred), surface_voxels(gt)
    n_sp, n_sg = int(sp.sum()), int(sg.sum())
    if n_sp == 0 or n_sg == 0:
        return 0.0
    tau_vox = np.ceil(tau_mm / np.abs(np.asarray(spacing))).astype(int)
    fp = np.ones((2 * tau_vox[0] + 1, 2 * tau_vox[1] + 1, 2 * tau_vox[2] + 1), dtype=bool)
    bg = binary_dilation(sg, structure=fp)
    bp = binary_dilation(sp, structure=fp)
    return float((int((sp & bg).sum()) + int((sg & bp).sum())) / (n_sp + n_sg))


def average_symmetric_surface_distance(pred: np.ndarray, gt: np.ndarray,
                                       spacing) -> float:
    """ASSD（mm）。"""
    sp = np.argwhere(surface_voxels(pred)).astype(np.float64) * np.asarray(spacing)
    sg = np.argwhere(surface_voxels(gt)).astype(np.float64) * np.asarray(spacing)
    if len(sp) == 0 or len(sg) == 0:
        return float("inf")
    d_p2g = KDTree(sg).query(sp, k=1)[0]
    d_g2p = KDTree(sp).query(sg, k=1)[0]
    return float((d_p2g.mean() + d_g2p.mean()) / 2.0)


def skeleton_graph_stats(skel: np.ndarray, spacing) -> dict:
    """骨架的分支/分叉/端点统计（26 邻域）。"""
    idx = np.argwhere(skel)
    if len(idx) == 0:
        return {"n_endpoints": 0, "n_junctions": 0, "n_branches": 0,
                "branch_len_mean": 0.0, "branch_lens": np.array([])}

    coord_set = {tuple(c) for c in idx}
    offsets = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1)
                        for c in (-1, 0, 1) if not (a == 0 and b == 0 and c == 0)])
    neigh = {}
    for c in coord_set:
        cnt = 0
        for o in offsets:
            if (c[0] + o[0], c[1] + o[1], c[2] + o[2]) in coord_set:
                cnt += 1
        neigh[c] = cnt

    endpoints = {c for c, k in neigh.items() if k == 1}
    junctions = {c for c, k in neigh.items() if k >= 3}

    branch_lens = []
    visited = set()
    for s in endpoints | junctions:
        for o in offsets:
            nb = (s[0] + o[0], s[1] + o[1], s[2] + o[2])
            if nb not in coord_set or nb in endpoints or nb in junctions:
                continue
            cur, prev, steps = nb, s, 1
            while True:
                nxt = None
                for oo in offsets:
                    nn = (cur[0] + oo[0], cur[1] + oo[1], cur[2] + oo[2])
                    if nn in coord_set and nn != prev:
                        nxt = nn
                        break
                if nxt is None:
                    break
                prev, cur = cur, nxt
                steps += 1
                if cur in endpoints or cur in junctions:
                    break
            branch_lens.append(steps)
            visited.add(cur)

    lens_mm = np.array(branch_lens, dtype=np.float64) * float(
        np.abs(np.asarray(spacing, dtype=np.float64)).mean())
    return {
        "n_endpoints": len(endpoints),
        "n_junctions": len(junctions),
        "n_branches": len(branch_lens),
        "branch_len_mean": float(lens_mm.mean()) if len(lens_mm) else 0.0,
        "branch_lens": lens_mm,
    }


def wasserstein1(a: np.ndarray, b: np.ndarray) -> float:
    """两个 1D 分布的 Wasserstein-1（等分位采样后 L1 均值）。"""
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    n = max(len(a), len(b))
    q = np.linspace(0, 1, n)
    return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean())
