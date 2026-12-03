"""xray_gs —— 精简的 X 射线高斯重建包（无 PyTorch Lightning）。

stage1 / stage2 / joint 共用同一套代码，差异只由配置表达。
"""

from .config import (
    DataConfig,
    DeformConfig,
    DensifyConfig,
    DeformOptConfig,
    GaussianOptConfig,
    LossConfig,
    TrainConfig,
    dump_config,
    load_config,
)

__all__ = [
    "TrainConfig",
    "DataConfig",
    "DeformConfig",
    "LossConfig",
    "DensifyConfig",
    "GaussianOptConfig",
    "DeformOptConfig",
    "load_config",
    "dump_config",
]
