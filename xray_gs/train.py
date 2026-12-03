"""训练入口：``train(cfg)`` 唯一入口，stage1/stage2/joint 共用。"""

from __future__ import annotations

from .config import TrainConfig, load_config
from .trainer import Trainer


def train(cfg: TrainConfig) -> dict:
    """按配置训练一个模型。"""
    trainer = Trainer(cfg)
    return trainer.fit()


def train_from_file(path: str) -> dict:
    return train(load_config(path))
