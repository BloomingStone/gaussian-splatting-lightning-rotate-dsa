"""数据加载入口：按 DataConfig 构建 train/val 数据集与 DataLoader。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset

from ..config import DataConfig
from .cameras import Cameras, build_cameras
from .dataset import GridValDataset, ItemT, RotateDSADataset
from .meta import XRayMeta, load_meta


def _collate_one(batch: list[ItemT]) -> ItemT:
    """batch_size 必须为 1（每帧一张图 + 一个相机）。"""
    if len(batch) != 1:
        raise ValueError(f"only batch_size=1 supported, got {len(batch)}")
    return batch[0]


def select_train_indices(meta: XRayMeta, cfg: DataConfig) -> list[int]:
    """训练帧索引：[start_frame, end_frame)。use_grid_val 时不做 val 切分。"""
    n = meta.num_frames
    end = n if cfg.end_frame is None else min(int(cfg.end_frame), n)
    start = max(0, int(cfg.start_frame))
    return list(range(start, end))


def select_val_indices(meta: XRayMeta, cfg: DataConfig,
                       train_indices: list[int]) -> list[int]:
    """不用 grid val 时的验证帧索引。"""
    n = meta.num_frames
    if cfg.val_end_frame is not None:
        return list(range(int(cfg.val_start_frame), min(int(cfg.val_end_frame), n)))
    n_val = max(1, round(len(train_indices) * cfg.val_ratio))
    return train_indices[-n_val:]


def build_datasets(cfg: DataConfig) -> tuple[Dataset, Dataset, XRayMeta]:
    """构建 (train_set, val_set, meta)。"""
    raw_path = (cfg.raw_path or Path(cfg.data_dir) / "rotate_dsa.raw") if cfg.read_raw else None
    meta = load_meta(cfg.data_dir, xa_intensity_alpha=cfg.xa_intensity_alpha, raw_path=raw_path)
    cameras = build_cameras(meta)

    train_idx = select_train_indices(meta, cfg)
    if not train_idx:
        raise ValueError(f"训练帧为空：start_frame={cfg.start_frame}, end_frame={cfg.end_frame}")

    use_grid_val = cfg.use_grid_val and (meta.xa_cine is None or (Path(cfg.data_dir) / "grid").is_dir())
    if use_grid_val:
        val_set: Dataset = GridValDataset(cfg.data_dir, meta, cfg.grid_phase_stride)
    else:
        val_idx = select_val_indices(meta, cfg, train_idx)
        train_idx = [i for i in train_idx if i not in set(val_idx)]
        val_set = RotateDSADataset(cfg.data_dir, cameras.get_from_indices(val_idx), val_idx,
                                   xa_cine=meta.xa_cine)

    train_set = RotateDSADataset(cfg.data_dir, cameras.get_from_indices(train_idx), train_idx,
                                 xa_cine=meta.xa_cine)
    return train_set, val_set, meta


def build_dataloaders(cfg: DataConfig, shuffle_seed: int = 42,
                      num_workers: int = 0) -> tuple[DataLoader, DataLoader, XRayMeta]:
    """构建 (train_loader, val_loader, meta)。batch_size 固定为 1。"""
    train_set, val_set, meta = build_datasets(cfg)
    g = torch.Generator()
    g.manual_seed(shuffle_seed)
    train_loader = DataLoader(
        train_set, batch_size=1, shuffle=True, collate_fn=_collate_one,
        num_workers=num_workers, generator=g,
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False, collate_fn=_collate_one,
        num_workers=num_workers,
    )
    return train_loader, val_loader, meta
