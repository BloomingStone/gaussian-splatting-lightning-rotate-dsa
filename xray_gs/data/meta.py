"""数据元信息：解析 ``rotate_dsa.json`` 与 3D 标签。

精简自 ``internal/dataparsers/xray_dataparser/meta.py``，只保留两阶段重建用到的
字段（相机几何、旋转参数、逐帧时间/相位、3D label 与 AABB）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np

if TYPE_CHECKING:
    from .dicom import XACine, XARaw

CorType = Literal["LCA", "RCA"]

META_JSON_NAME = "rotate_dsa.json"
LABEL_3D_NAME = "coronary_label.nii.gz"


@dataclass
class CArmGeometry:
    sdd: float          # source-detector distance
    sod: float          # source-object distance
    height: int
    width: int
    delx: float         # pixel size x
    dely: float         # pixel size y
    x0: float = 0.0
    y0: float = 0.0
    orientation_type: Literal["AP", "PA"] = "AP"


@dataclass
class RotatedParameters:
    total_frame: int
    alpha_start: float
    beta_start: float
    angular_velocity: float
    fps: float
    coordinate_system: str = "RAS"
    parameterization: str = "euler_angles"
    convention: str = "ZXY"


@dataclass
class FrameInfo:
    frame: int
    time_s: float
    phase: float
    alpha_degree: float
    beta_degree: float


@dataclass
class Label3DInfo:
    data: np.ndarray      # (D, H, W) uint8
    affine: np.ndarray    # (4, 4)
    aabb: np.ndarray      # (D, H, W) bool
    filename: str


@dataclass
class XRayMeta:
    raw_data: dict[str, Any]
    coronary_type: CorType
    num_frames: int
    volume_size: np.ndarray
    centering_affine_dict: dict[str, np.ndarray]
    c_arm_geometry: CArmGeometry
    rotated_parameters: RotatedParameters
    frames: list[FrameInfo]
    label_3d_info: Optional[Label3DInfo] = None
    xa_cine: XACine | XARaw | None = None

    @property
    def centering_affine(self) -> np.ndarray:
        """当前 coronary_type 对应的 volume→world 仿射。"""
        return self.centering_affine_dict[self.coronary_type]

    @property
    def phase_array(self) -> np.ndarray:
        return np.array([f.phase for f in self.frames], dtype=np.float64)

    @property
    def time_array(self) -> np.ndarray:
        return np.array([f.time_s for f in self.frames], dtype=np.float64)

    @property
    def frame_indices(self) -> np.ndarray:
        return np.array([f.frame for f in self.frames], dtype=np.int64)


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


def load_meta(data_dir: str | Path,
              meta_json_name: str = META_JSON_NAME,
              label_3d_name: str | None = LABEL_3D_NAME,
              *, xa_intensity_alpha: float | str = 0.4,
              raw_path: str | Path | None = None) -> XRayMeta:
    """从 JSON 或 XA DICOM 读取相机与帧信息。"""
    data_dir = Path(data_dir)
    meta_path = data_dir / meta_json_name
    if raw_path is not None or not meta_path.exists():
        dicom_path = data_dir / "rotate_dsa.dcm"
        if dicom_path.is_file():
            from .dicom import load_xa_meta
            return load_xa_meta(dicom_path, intensity_alpha=xa_intensity_alpha,
                                raw_path=Path(raw_path) if raw_path is not None else None)
        missing_path = dicom_path if raw_path is not None else meta_path
        raise FileNotFoundError(f"meta file not found: {missing_path}")
    with open(meta_path) as f:
        meta_dict = json.load(f)

    # 兼容旧键名
    rot = dict(meta_dict.get("rotated_parameters", meta_dict.get("rotate_parameters", {})))
    if "orientation_type" in meta_dict.get("additional_info", {}):
        rot["orientation_type"] = meta_dict["additional_info"]["orientation_type"]
    if "total_frame" not in rot and "total_frames" in rot:
        rot["total_frame"] = rot["total_frames"]
    rot.pop("total_frames", None)
    # orientation_type 属于 c_arm_geometry
    orientation = rot.pop("orientation_type", None)

    frames = [FrameInfo(**fi) for fi in meta_dict["frames"]]

    cad = meta_dict.get("centering_affine_dict")
    if cad is None:
        centering_affine_dict = {
            "LCA": np.array(meta_dict["lca_centering_affine"], dtype=np.float64),
            "RCA": np.array(meta_dict["rca_centering_affine"], dtype=np.float64),
        }
    else:
        centering_affine_dict = {k: np.array(v, dtype=np.float64) for k, v in cad.items()}

    geom_kwargs = dict(meta_dict["c_arm_geometry"])
    if orientation is not None:
        geom_kwargs["orientation_type"] = orientation
    # 兼容旧键名
    if "sdd" not in geom_kwargs:
        for old, new in (("SDD", "sdd"), ("SOD", "sod")):
            if old in geom_kwargs:
                geom_kwargs[new] = geom_kwargs.pop(old)
    if "width" not in geom_kwargs:
        geom_kwargs["width"] = geom_kwargs["height"]
    if "dely" not in geom_kwargs:
        geom_kwargs["dely"] = geom_kwargs["delx"]

    label_3d_info = None
    label_path = data_dir / label_3d_name if label_3d_name else None
    if label_path is not None and label_path.exists():
        import nibabel as nib
        img = nib.load(str(label_path))
        data = img.get_fdata()
        label_3d_info = Label3DInfo(
            data=data.astype(np.uint8),
            affine=np.asarray(img.affine),
            aabb=compute_aabb_mask(data),
            filename=label_3d_name,
        )

    return XRayMeta(
        raw_data=meta_dict,
        coronary_type=meta_dict["coronary_type"],
        num_frames=meta_dict.get("num_frames", len(frames)),
        volume_size=np.array(meta_dict["volume_size"], dtype=np.float64),
        centering_affine_dict=centering_affine_dict,
        c_arm_geometry=CArmGeometry(**geom_kwargs),
        rotated_parameters=RotatedParameters(**rot),
        frames=frames,
        label_3d_info=label_3d_info,
    )
