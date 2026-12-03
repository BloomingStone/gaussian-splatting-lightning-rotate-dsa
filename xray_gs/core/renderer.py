"""X 射线渲染（Beer-Lambert 透射）与 3D 体素化。

- ``render()``：把高斯投影为 log(I0/I) 积分图，再转回 DSA 灰度 ``exp(-clamp(I))``。
- ``voxelize()``：把高斯栅格化为 3D 密度体（用于 3D 指标 / 导出）。

底层 CUDA 光栅器来自 ``xray_gaussian_rasterization_voxelization``（与旧实现相同）。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    GaussianVoxelizationSettings,
    GaussianVoxelizer,
)

from ..data.cameras import Camera


def render(
    means3D: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    densities: torch.Tensor,
    camera: Camera,
) -> dict[str, torch.Tensor]:
    """渲染单张 DSA 图像。

    Returns:
        dict: ``gray_image`` (3,H,W) in [0,1]、``radii``、``means2D``、``visibility_filter``。
    """
    settings = GaussianRasterizationSettings(
        image_height=int(camera.height.item()),
        image_width=int(camera.width.item()),
        tanfovx=torch.tan(camera.fov_x * 0.5).item(),
        tanfovy=torch.tan(camera.fov_y * 0.5).item(),
        scale_modifier=1.0,
        viewmatrix=camera.world_to_camera,
        projmatrix=camera.full_projection,
        campos=camera.camera_center,
        prefiltered=False,
        mode=1,          # cone beam
        debug=False,
    )
    rasterizer = GaussianRasterizer(settings)

    means2D = torch.zeros_like(means3D, dtype=means3D.dtype,
                               requires_grad=True, device=means3D.device)
    means2D = means2D + 0

    log_i, radii = rasterizer(
        means3D=means3D,
        means2D=means2D,
        opacities=densities,
        scales=scales,
        rotations=rotations,
    )
    # log(I0/I) → 原始光强
    gray_image = torch.exp(-torch.clamp(log_i, min=1e-3, max=14.0))

    return {
        "gray_image": gray_image,
        "radii": radii,
        "means2D": means2D,
        "visibility_filter": radii > 0,
    }


@torch.no_grad()
def voxelize(
    means3D: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    densities: torch.Tensor,
    shape: tuple[int, int, int],
    affine: np.ndarray,
    to_cpu: bool = True,
):
    """把高斯栅格化为密度体，并按 affine 排列/翻转轴。

    Args:
        shape: (D, H, W) 体素尺寸。
        affine: (4,4) 体素→世界仿射（``centering_affine``）。
    """
    affine = np.asarray(affine)
    A = affine[:3, :3]
    spacing = np.linalg.norm(A, axis=0)
    s_voxel = spacing * np.array(shape)
    center = affine[:3, 3] + 0.5 * A @ np.array(shape)

    settings = GaussianVoxelizationSettings(
        scale_modifier=1,
        nVoxel_x=int(shape[0]),
        nVoxel_y=int(shape[1]),
        nVoxel_z=int(shape[2]),
        sVoxel_x=float(s_voxel[0]),
        sVoxel_y=float(s_voxel[1]),
        sVoxel_z=float(s_voxel[2]),
        center_x=float(center[0]),
        center_y=float(center[1]),
        center_z=float(center[2]),
        prefiltered=False,
        debug=False,
    )
    voxelizer = GaussianVoxelizer(settings)
    vol, _ = voxelizer(means3D, densities, scales, rotations)

    D = A / spacing
    perm = np.argmax(np.abs(D), axis=0)
    if len(np.unique(perm)) != 3:
        raise ValueError("affine 含斜向旋转/剪切，无法仅靠转置+翻转对齐")
    signs = np.sign(D[perm, np.arange(3)])

    if to_cpu:
        vol_np = vol.cpu().squeeze().numpy()
        vol_np = np.transpose(vol_np, axes=tuple(perm))
        flip_axes = tuple(np.where(signs < 0)[0].tolist())
        if flip_axes:
            vol_np = np.flip(vol_np, axis=flip_axes)
        return vol_np

    v = vol.squeeze().permute(tuple(perm))
    flip_dims = tuple(torch.where(torch.from_numpy(signs) < 0)[0].tolist())
    if flip_dims:
        v = torch.flip(v, dims=flip_dims)
    return v
