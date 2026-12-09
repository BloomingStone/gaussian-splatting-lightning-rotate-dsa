"""初始点云：在 volume AABB 内均匀随机采样（与旧 RandomCloudParser 一致）。"""

from __future__ import annotations

import numpy as np

from .meta import XRayMeta


def aabb_corners(volume_size: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """volume 的 8 个角点（世界坐标），与旧 ``get_AABB_corners`` 一致。"""
    unit = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.float64) * np.asarray(volume_size, dtype=np.float64)
    hom = np.hstack([unit, np.ones((8, 1))])
    return (affine @ hom.T).T[:, :3]


def random_point_cloud(meta: XRayMeta, num_points: int, seed: int = 0) -> np.ndarray:
    """在 AABB 内均匀采样 num_points 个点，返回 (N, 3) float64。"""
    rng = np.random.default_rng(seed)
    bounds = aabb_corners(meta.volume_size, meta.centering_affine)
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    return rng.random((num_points, 3)) * (hi - lo) + lo
