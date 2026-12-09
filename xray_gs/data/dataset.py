"""数据集：训练/验证帧与 grid 多视角验证集。

- ``RotateDSADataset``：读 ``rotate_dsa`` 下的 PNG 或单帧 DICOM（可选 PNG mask）。
- ``GridValDataset``：读 ``grid/frame_XXX_phase_Y/dsa/*.png``（9 phase × 10 视角 = 90 张），
  与训练帧同一套相机几何（time 归一化口径一致）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Optional

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .cameras import Camera, Cameras, build_cameras_from_angles
from .meta import XRayMeta

if TYPE_CHECKING:
    from .dicom import XACine, XARaw

IMAGE_SUFFIX = "*.png"
DICOM_SUFFIXES = {".dcm", ".dicom"}


def _image_paths(directory: Path) -> list[Path]:
    pngs = sorted(directory.glob(IMAGE_SUFFIX))
    if pngs or not directory.is_dir():
        return pngs
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in DICOM_SUFFIXES)


def _orient_image(image: Tensor) -> Tensor:
    # XA C-arm 成像与重建使用的透视相机几何约定不同，需沿图像竖直轴镜像。
    if os.getenv("XA_IMAGE_MODE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return image
    return image.flip(-1)


def _load_dicom(path: Path) -> Tensor:
    try:
        from pydicom import dcmread
    except ImportError as exc:
        raise ImportError("DICOM loading requires pydicom (pip install 'xray-gs[dicom]')") from exc

    ds = dcmread(path)
    if int(ds.get("NumberOfFrames", 1)) != 1 or int(ds.SamplesPerPixel) != 1:
        raise ValueError(f"expected a single-frame grayscale DICOM: {path}")

    # 使用存储位深归一化，保留跨帧的相对强度和高位深精度。
    bits = int(ds.BitsStored)
    lo = -(1 << (bits - 1)) if ds.PixelRepresentation else 0
    hi = lo + (1 << bits) - 1
    pixels = (ds.pixel_array.astype(np.float32) - lo) / (hi - lo)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        pixels = 1.0 - pixels
    return torch.from_numpy(pixels).unsqueeze(0).expand(3, -1, -1)


class ImageItemT(NamedTuple):
    image_name: str
    gt_image: Tensor            # (3, H, W) float in [0, 1]
    mask: Optional[Tensor]      # (3, H, W) bool，或 None


class ItemT(NamedTuple):
    camera: Camera
    image: ImageItemT
    extra_data: Optional[dict[str, Tensor]] = None


def load_image(path: str | Path) -> Tensor:
    """读灰度/彩色图像或单帧灰度 DICOM → (3, H, W) float [0,1]。"""
    path = Path(path)
    if path.suffix.lower() in DICOM_SUFFIXES:
        return _orient_image(_load_dicom(path))
    with Image.open(path) as image:
        arr = np.array(image, dtype=np.uint8)
    img = torch.from_numpy(arr)
    if img.ndim == 2:
        img = img.unsqueeze(-1).expand(-1, -1, 3)
    elif img.ndim == 3 and img.shape[-1] == 1:
        img = img.expand(-1, -1, 3)
    elif img.ndim == 3 and img.shape[-1] == 3:
        pass
    else:
        raise ValueError(f"unsupported image shape {tuple(img.shape)}: {path}")
    return _orient_image(img.permute(2, 0, 1).float() / 255.0)


def load_mask(path: Path) -> Tensor:
    """读 mask png → (3, H, W) bool。"""
    with Image.open(path) as image:
        arr = np.array(image, dtype=np.uint8)
    m = torch.from_numpy(arr)
    if m.ndim == 3:
        m = m[..., 0]
    m = m > 0
    return _orient_image(m.unsqueeze(0).expand(3, -1, -1))


class RotateDSADataset(Dataset):
    """按帧索引取 ``rotate_dsa`` 图像与对应相机。"""

    def __init__(self, data_dir: str | Path, cameras: Cameras,
                 indices: list[int], image_dir: str = "rotate_dsa",
                 mask_dir: str = "label", *, xa_cine: XACine | XARaw | None = None):
        self.data_dir = Path(data_dir)
        self.indices = indices
        self.xa_cine = xa_cine
        if xa_cine is None:
            all_images = _image_paths(self.data_dir / image_dir)
            if not all_images:
                raise FileNotFoundError(f"{self.data_dir / image_dir} 下没有 PNG 或 DICOM 图像")
            self.image_paths = [all_images[i] for i in indices]
        else:
            self.image_paths = [xa_cine.path] * len(indices)

        self.mask_paths: Optional[list[Path]] = None
        mask_dir_p = self.data_dir / mask_dir
        if mask_dir_p.exists():
            masks = sorted(mask_dir_p.glob(IMAGE_SUFFIX))
            if masks:
                self.mask_paths = [masks[i] for i in indices]

        self.cameras = cameras.to(torch.device("cpu"))

    def __len__(self):
        return len(self.image_paths)

    @property
    def image_names(self) -> list[str]:
        if self.xa_cine is not None:
            return [f"{i:03d}{self.xa_cine.path.suffix}" for i in self.indices]
        return [p.name for p in self.image_paths]

    def __getitem__(self, i: int) -> ItemT:
        mask = load_mask(self.mask_paths[i]) if self.mask_paths is not None else None
        if self.xa_cine is None:
            name = self.image_paths[i].name
            image = load_image(self.image_paths[i])
        else:
            index = self.indices[i]
            name = f"{index:03d}{self.xa_cine.path.suffix}"
            pixels = self.xa_cine.read_frame(index)
            image = _orient_image(torch.from_numpy(pixels).unsqueeze(0)).expand(3, -1, -1)
        return ItemT(
            camera=self.cameras[i],
            image=ImageItemT(
                image_name=name,
                gt_image=image,
                mask=mask,
            ),
            extra_data=None,
        )


class GridValDataset(Dataset):
    """grid 多视角验证集（每 phase 目录的多个视角）。"""

    def __init__(self, data_dir: str | Path, meta: XRayMeta,
                 phase_stride: int = 20, grid_dir: str = "grid",
                 views_subdir: str = "dsa"):
        self.data_dir = Path(data_dir)
        grid = self.data_dir / grid_dir
        if not grid.is_dir():
            raise FileNotFoundError(f"grid dir not found: {grid}")

        phase_dirs = sorted(d for d in grid.iterdir() if d.is_dir())[::phase_stride]

        t = np.asarray(meta.time_array, dtype=np.float64)
        t_min, t_max = float(t.min()), float(t.max())
        t_span = (t_max - t_min) if t_max > t_min else 1.0

        alpha, beta, time_norm, phase, idx = [], [], [], [], []
        self.image_paths: list[Path] = []
        self.mask_paths: list[Path] = []

        has_label = all((pd / "label").is_dir() for pd in phase_dirs)

        for pd in phase_dirs:
            with open(pd / "meta.json") as f:
                m = json.load(f)
            ph = float(m["phase"])
            src_frame = int(m["source_frame"])
            tn = (float(meta.frames[src_frame].time_s) - t_min) / t_span

            views = _image_paths(pd / views_subdir)
            n = min(len(m["frames"]), len(views))
            for i in range(n):
                frm = m["frames"][i]
                alpha.append(float(frm["alpha_degree"]))
                beta.append(float(frm["beta_degree"]))
                time_norm.append(tn)
                phase.append(ph)
                idx.append(len(idx))
                self.image_paths.append(views[i])
                if has_label:
                    self.mask_paths.append(pd / "label" / views[i].with_suffix(".png").name)

        self.cameras = build_cameras_from_angles(
            geom=meta.c_arm_geometry,
            convention=meta.rotated_parameters.convention,
            orientation_type=meta.c_arm_geometry.orientation_type,
            alpha_deg=alpha, beta_deg=beta,
            time_norm=time_norm, phase=phase, idx=idx,
        )

    def __len__(self):
        return len(self.image_paths)

    @property
    def image_names(self) -> list[str]:
        return [p.name for p in self.image_paths]

    def __getitem__(self, i: int) -> ItemT:
        mask = load_mask(self.mask_paths[i]) if self.mask_paths else None
        return ItemT(
            camera=self.cameras[i],
            image=ImageItemT(
                image_name=self.image_paths[i].name,
                gt_image=load_image(self.image_paths[i]),
                mask=mask,
            ),
            extra_data=None,
        )
