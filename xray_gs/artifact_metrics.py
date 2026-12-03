"""2D 图像质量 / 伪影指标（移植自旧 ``scripts/eval/compute_artifact_metrics.py``）。

所有输入均为 J 域灰度图 ``(H, W)``、值域 ``[0, 1]``；``mask`` 是血管 bool 掩码。

指标分三组：

1. **整体**：``psnr`` / ``ssim``
2. **血管区域（label 加权）**：``v_mse`` / ``v_psnr`` / ``v_l1`` / ``v_ssim``
   —— 冠脉在整图中占比极小，整图 PSNR 几乎反映背景，``v_*`` 才是真正衡量
   血管重建质量的指标。
3. **伪影**：
   * ``edge_sharpness``：GT 强边缘处 |grad| 比，偏低 = 错位 / 重影 / 模糊；
   * ``spike_score``：背景高频能量比，偏高 = 针状尖刺伪影；
   * ``ghost_score``：GT 边缘法向剖面的暗谷计数，出现双边缘 = 重影；
   * ``edge_contrast``：边缘法向最大最小差之比，<1 = 欠重建模糊。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, sobel
from skimage.metrics import structural_similarity

EPS = 1e-8


# ---------------------------------------------------------------------------
# 基础
# ---------------------------------------------------------------------------
def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    return float("inf") if mse <= 1e-12 else float(10 * np.log10(1.0 / mse))


def count_profile_peaks(profile: np.ndarray, min_peak_frac: float = 0.4) -> float:
    """1D 剖面中显著的局部极大值个数。"""
    p = np.asarray(profile, dtype=np.float64)
    if p.size < 3:
        return 1.0
    pmax = p.max()
    if pmax <= EPS:
        return 1.0
    thr = pmax * min_peak_frac
    peaks = sum(
        1 for i in range(1, p.size - 1)
        if p[i] > p[i - 1] and p[i] >= p[i + 1] and p[i] >= thr
    )
    return float(max(peaks, 1))


def _edge_samples(gt: np.ndarray, vessel: np.ndarray, edge_quantile: float,
                  max_samples: int):
    """GT 强边缘且落在血管内的像素（下采样后）。"""
    gx = sobel(gt, axis=1)
    gy = sobel(gt, axis=0)
    gmag = np.hypot(gx, gy)
    thr = np.quantile(gmag, edge_quantile)
    edge = (gmag > thr) & vessel
    ys, xs = np.nonzero(edge)
    if len(xs) == 0:
        return None
    step = max(1, len(xs) // max_samples)
    return ys, xs, step, gx, gy


# ---------------------------------------------------------------------------
# 伪影指标
# ---------------------------------------------------------------------------
def ghost_score(gt: np.ndarray, pred: np.ndarray, vessel: np.ndarray,
                radius: int = 8, edge_quantile: float = 0.90,
                max_samples: int = 800, sigma: float = 0.5) -> float:
    """重影 / 双边缘分数：GT 边缘法向剖面的暗谷比例（0=无重影）。"""
    samp = _edge_samples(gt, vessel, edge_quantile, max_samples)
    if samp is None:
        return float("nan")
    ys, xs, step, gx, gy = samp
    H, W = gt.shape
    dbl = tot = 0
    for k in range(0, len(xs), step):
        y, x = int(ys[k]), int(xs[k])
        nm = np.hypot(gx[y, x], gy[y, x]) + EPS
        nx, ny = gx[y, x] / nm, gy[y, x] / nm
        prof = []
        for r in range(-radius, radius + 1):
            xx = int(round(x + nx * r))
            yy = int(round(y + ny * r))
            prof.append(pred[yy, xx] if 0 <= yy < H and 0 <= xx < W else 0.0)
        prof = gaussian_filter1d(np.asarray(prof), sigma)
        m, s = prof.mean(), prof.std() + EPS
        valleys = sum(
            1 for j in range(1, len(prof) - 1)
            if prof[j] < prof[j - 1] and prof[j] <= prof[j + 1]
            and prof[j] < m - 0.5 * s
        )
        if valleys >= 2:
            dbl += 1
        tot += 1
    return float(dbl / tot) if tot else float("nan")


def edge_contrast(gt: np.ndarray, pred: np.ndarray, vessel: np.ndarray,
                  radius: int = 6, edge_quantile: float = 0.90,
                  max_samples: int = 800) -> float:
    """边缘对比度比：pred 与 gt 在边缘法向的 (max-min) 之比，<1 = 欠重建模糊。"""
    samp = _edge_samples(gt, vessel, edge_quantile, max_samples)
    if samp is None:
        return float("nan")
    ys, xs, step, gx, gy = samp
    H, W = gt.shape

    def mean_range(img: np.ndarray) -> float:
        ranges = []
        for k in range(0, len(xs), step):
            y, x = int(ys[k]), int(xs[k])
            nm = np.hypot(gx[y, x], gy[y, x]) + EPS
            nx, ny = gx[y, x] / nm, gy[y, x] / nm
            prof = []
            for r in range(-radius, radius + 1):
                xx = int(round(x + nx * r))
                yy = int(round(y + ny * r))
                prof.append(img[yy, xx] if 0 <= yy < H and 0 <= xx < W else 0.0)
            ranges.append(float(np.max(prof) - np.min(prof)))
        return float(np.mean(ranges)) if ranges else 1.0

    return float(mean_range(pred) / (mean_range(gt) + EPS))


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def compute_artifact_metrics(gt: np.ndarray, pred: np.ndarray,
                            mask: np.ndarray | None = None) -> dict[str, float]:
    """一套 2D 指标；``mask`` 为 None 时血管区域指标返回 NaN。"""
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    out: dict[str, float] = {"psnr": psnr(pred, gt)}
    out["ssim"] = float(structural_similarity(gt, pred, data_range=1.0))

    vessel = mask.astype(bool) if mask is not None else np.zeros(gt.shape, dtype=bool)
    if mask is not None:
        bg = ~vessel
        if vessel.any():
            diff = pred - gt
            out["v_mse"] = float((diff ** 2)[vessel].mean())
            out["v_psnr"] = float(10 * np.log10(1.0 / (out["v_mse"] + EPS)))
            out["v_l1"] = float(np.abs(diff)[vessel].mean())
            # 局部 SSIM 图在血管像素上的均值
            _, ssim_map = structural_similarity(gt, pred, data_range=1.0, full=True)
            out["v_ssim"] = float(ssim_map[vessel].mean())
        else:
            out["v_mse"] = out["v_psnr"] = out["v_l1"] = out["v_ssim"] = float("nan")

        # --- 边缘锐度 ---
        g_gt = np.hypot(sobel(gt, axis=0), sobel(gt, axis=1))
        g_pred = np.hypot(sobel(pred, axis=0), sobel(pred, axis=1))
        thr = np.quantile(g_gt, 0.90)
        edge = (g_gt > thr) & vessel
        out["edge_sharpness"] = (
            float(g_pred[edge].mean() / (g_gt[edge].mean() + EPS))
            if edge.sum() > 0 else float("nan"))

        # --- 背景高频能量（针状尖刺）---
        hp_gt = gt - gaussian_filter(gt, sigma=1.0)
        hp_pred = pred - gaussian_filter(pred, sigma=1.0)
        e_gt = float((hp_gt[bg] ** 2).mean()) if bg.any() else 0.0
        e_pred = float((hp_pred[bg] ** 2).mean()) if bg.any() else 0.0
        out["spike_score"] = float(e_pred / (e_gt + EPS))

        out["ghost_score"] = ghost_score(gt, pred, vessel)
        out["edge_contrast"] = edge_contrast(gt, pred, vessel)

    return out
