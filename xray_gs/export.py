"""导出：密度体（NIfTI）/ 预测标签 / checkpoint。"""

from __future__ import annotations

import os

import nibabel as nib
import numpy as np
from nibabel.nifti1 import Nifti1Image

from .trainer import Trainer


def export_volume(trainer: Trainer, out_dir: str, time_s: float = 0.5,
                  phase: float = 0.0, threshold: float = 0.0344) -> dict[str, str]:
    """把模型形变到 (time, phase) 并导出 density NIfTI + 二值 label。"""
    os.makedirs(out_dir, exist_ok=True)
    vol = trainer.extract_volume(time_s, phase).astype(np.float32)
    affine = trainer.meta.centering_affine

    tag = f"t{time_s:.3f}_p{phase:.3f}"
    vol_path = os.path.join(out_dir, f"density_{tag}.nii.gz")
    nib.save(Nifti1Image(vol, affine=affine), vol_path)

    label = (vol > threshold).astype(np.uint8)
    label_path = os.path.join(out_dir, f"label_{tag}.nii.gz")
    nib.save(Nifti1Image(label, affine=affine), label_path)

    return {"volume": vol_path, "label": label_path}
