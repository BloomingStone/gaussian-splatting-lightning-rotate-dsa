"""相机数据结构与构建。

从 ``rotate_dsa.json`` 的 alpha/beta（欧拉角）与 time/phase 生成 world-to-camera
矩阵、内参与 NDC 投影矩阵。与旧 ``internal/cameras.py`` +
``RotateXRayCamerasBuilder`` 数值一致。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# 单相机（批量 Cameras 的一项）
# ---------------------------------------------------------------------------
@dataclass
class Camera:
    idx: Tensor            # []
    R: Tensor              # [3, 3]  world->camera 旋转
    T: Tensor              # [3]     world->camera 平移
    fx: Tensor             # []
    fy: Tensor             # []
    fov_x: Tensor          # []
    fov_y: Tensor          # []
    cx: Tensor             # []
    cy: Tensor             # []
    width: Tensor          # []
    height: Tensor         # []
    time: Tensor           # []
    phase: Tensor          # []
    world_to_camera: Tensor   # [4, 4] 转置后（列主序 w2c）
    projection: Tensor        # [4, 4] NDC 投影
    full_projection: Tensor   # [4, 4] world_to_camera @ projection
    camera_center: Tensor     # [3]
    znear: Tensor             # []
    zfar: Tensor              # []

    def to(self, device) -> "Camera":
        for name in Camera.__dataclass_fields__:
            val = getattr(self, name)
            if isinstance(val, Tensor):
                setattr(self, name, val.to(device))
        return self

    @property
    def device(self):
        return self.R.device


# ---------------------------------------------------------------------------
# 批量相机
# ---------------------------------------------------------------------------
@dataclass
class Cameras:
    R: Tensor                # [N, 3, 3]
    T: Tensor                # [N, 3]
    fx: Tensor               # [N]
    fy: Tensor               # [N]
    fov_x: Tensor            # [N]
    fov_y: Tensor            # [N]
    cx: Tensor               # [N]
    cy: Tensor               # [N]
    width: Tensor            # [N]
    height: Tensor           # [N]
    world_to_camera: Tensor  # [N, 4, 4] 转置后
    projection: Tensor       # [N, 4, 4]
    full_projection: Tensor  # [N, 4, 4]
    camera_center: Tensor    # [N, 3]
    time: Tensor             # [N]
    phase: Tensor            # [N]
    idx: Tensor              # [N]
    znear: Tensor            # [N]
    zfar: Tensor             # [N]

    @staticmethod
    def build(
        idx: Tensor,
        R: Tensor,
        T: Tensor,
        fx: Tensor | float,
        fy: Tensor | float,
        cx: Tensor | float,
        cy: Tensor | float,
        width: Tensor | float,
        height: Tensor | float,
        zfar: Tensor | float,
        znear: Tensor | float,
        time: Tensor | None = None,
        phase: Tensor | None = None,
    ) -> "Cameras":
        n = R.shape[0]

        def _full(v):
            return v if isinstance(v, Tensor) else torch.full((n,), float(v))

        fx, fy, cx, cy = _full(fx), _full(fy), _full(cx), _full(cy)
        width, height = _full(width), _full(height)
        zfar, znear = _full(zfar), _full(znear)
        time = torch.zeros((n,)) if time is None else time
        phase = torch.zeros((n,)) if phase is None else phase

        # world-to-camera（存转置形式，与光栅器约定一致）
        w2c = torch.zeros((n, 4, 4), device=R.device, dtype=R.dtype)
        w2c[:, :3, :3] = R
        w2c[:, :3, 3] = T
        w2c[:, 3, 3] = 1.0
        w2c = torch.transpose(w2c, 1, 2)
        camera_center = torch.linalg.inv(w2c)[:, 3, :3]

        fov_x = 2 * torch.atan((width / 2) / fx)
        fov_y = 2 * torch.atan((height / 2) / fy)

        # NDC 投影（OpenGL 约定，z_sign=+1）
        tan_half_y = torch.tan(fov_y / 2)
        tan_half_x = torch.tan(fov_x / 2)
        top = tan_half_y * 0.01
        right = tan_half_x * 0.01
        P = torch.zeros((n, 4, 4), device=R.device, dtype=R.dtype)
        P[:, 0, 0] = 2.0 * 0.01 / (2 * right)          # = 1 / tan_half_x
        P[:, 1, 1] = 2.0 * 0.01 / (2 * top)            # = 1 / tan_half_y
        P[:, 3, 2] = 1.0
        P[:, 2, 2] = zfar / (zfar - znear)
        P[:, 2, 3] = -(zfar * znear) / (zfar - znear)
        projection = torch.transpose(P, 1, 2)
        full_projection = w2c.bmm(projection)

        return Cameras(
            R=R, T=T, fx=fx, fy=fy, fov_x=fov_x, fov_y=fov_y,
            cx=cx, cy=cy, width=width, height=height,
            world_to_camera=w2c, projection=projection,
            full_projection=full_projection, camera_center=camera_center,
            time=time, phase=phase, idx=idx, znear=znear, zfar=zfar,
        )

    def __len__(self):
        return self.R.shape[0]

    def get_from_indices(self, indices: list[int]) -> "Cameras":
        idx = torch.as_tensor(indices, dtype=torch.long)
        return Cameras(**{f: getattr(self, f)[idx]
                          for f in Cameras.__dataclass_fields__})

    def __getitem__(self, i) -> Camera:
        return Camera(
            idx=self.idx[i], R=self.R[i], T=self.T[i],
            fx=self.fx[i], fy=self.fy[i], fov_x=self.fov_x[i], fov_y=self.fov_y[i],
            cx=self.cx[i], cy=self.cy[i], width=self.width[i], height=self.height[i],
            time=self.time[i], phase=self.phase[i],
            world_to_camera=self.world_to_camera[i], projection=self.projection[i],
            full_projection=self.full_projection[i], camera_center=self.camera_center[i],
            znear=self.znear[i], zfar=self.zfar[i],
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def to(self, device) -> "Cameras":
        for name in Cameras.__dataclass_fields__:
            val = getattr(self, name)
            if isinstance(val, Tensor):
                setattr(self, name, val.to(device))
        return self


# ---------------------------------------------------------------------------
# 欧拉角 -> 旋转矩阵（内部旋转，ZXY 等）
# ---------------------------------------------------------------------------
def _axis_angle_rotation(axis: str, angle: Tensor) -> Tensor:
    cos, sin = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    if axis == "X":
        flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError("axis must be X/Y/Z")
    return torch.stack(flat, -1).reshape(angle.shape + (3, 3))


def euler_angles_to_matrix(euler_angles: Tensor, convention: str) -> Tensor:
    """euler_angles: (..., 3) 弧度；convention: 如 "ZXY"。"""
    mats = [_axis_angle_rotation(c, e)
            for c, e in zip(convention, torch.unbind(euler_angles, -1))]
    return torch.matmul(torch.matmul(mats[0], mats[1]), mats[2])


# ---------------------------------------------------------------------------
# 由角度序列构建相机（train/val 与 grid val 共用）
# ---------------------------------------------------------------------------
def _orientation_matrix(orientation_type: str) -> Tensor:
    if orientation_type == "AP":
        R = euler_angles_to_matrix(torch.tensor((torch.pi / 2, torch.pi, 0.0)), "XZY")
    elif orientation_type == "PA":
        R = euler_angles_to_matrix(torch.tensor((-torch.pi / 2, 0.0, 0.0)), "XZY")
    else:
        raise ValueError(f"Invalid orientation_type {orientation_type}")
    M = torch.eye(4)
    M[:3, :3] = R
    return M


def build_cameras_from_angles(
    geom,
    convention: str,
    orientation_type: str,
    alpha_deg: list[float],
    beta_deg: list[float],
    time_norm: list[float],
    phase: list[float],
    idx: list[int],
) -> Cameras:
    """按 (alpha, beta, time, phase) 构建相机（grid val 用）。"""
    n = len(alpha_deg)
    M_orient = _orientation_matrix(orientation_type)

    # 与旧实现一致：角度在 float64 下做 /180*pi，再转 float32
    alpha = (torch.tensor(alpha_deg, dtype=torch.float64) / 180.0 * torch.pi).to(torch.float32)
    beta = (torch.tensor(beta_deg, dtype=torch.float64) / 180.0 * torch.pi).to(torch.float32)
    angles = torch.stack([alpha, beta, torch.zeros_like(alpha)], dim=-1)
    M_rot = torch.eye(4)[None].repeat(n, 1, 1)
    M_rot[:, :3, :3] = euler_angles_to_matrix(angles, convention)

    M_trans = torch.eye(4)
    sign = 1.0 if orientation_type == "AP" else -1.0
    M_trans[:3, 3] = torch.tensor([0, sign * float(geom.sod), 0])

    M_c2w = M_rot @ M_trans @ M_orient
    M_w2c = torch.linalg.inv(M_c2w)

    return Cameras.build(
        idx=torch.tensor(idx, dtype=torch.long),
        R=M_w2c[:, :3, :3],
        T=M_w2c[:, :3, 3],
        cx=geom.x0 + geom.width / 2,
        cy=geom.y0 + geom.height / 2,
        fx=geom.sdd / geom.delx,
        fy=geom.sdd / geom.dely,
        height=geom.height,
        width=geom.width,
        time=torch.tensor(time_norm, dtype=torch.float32),
        phase=torch.tensor(phase, dtype=torch.float32),
        znear=0.01,
        zfar=1e5,
    )


def build_cameras(meta) -> Cameras:
    """由 XRayMeta 构建全部训练帧相机（time 归一化到 [0,1]，phase 原样）。"""
    import numpy as np

    # 照搬旧实现：在 float32 上做 time 归一化
    t = torch.from_numpy(np.asarray(meta.time_array)).float()
    t = t - t.min()
    denom = float(t.max())
    if denom > 0:
        t = t / denom
    return build_cameras_from_angles(
        geom=meta.c_arm_geometry,
        convention=meta.rotated_parameters.convention,
        orientation_type=meta.c_arm_geometry.orientation_type,
        alpha_deg=[float(f.alpha_degree) for f in meta.frames],
        beta_deg=[float(f.beta_degree) for f in meta.frames],
        time_norm=[float(x) for x in t],
        phase=[float(p) for p in meta.phase_array],
        idx=[int(f.frame) for f in meta.frames],
    )
