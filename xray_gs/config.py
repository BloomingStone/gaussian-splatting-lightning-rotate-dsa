"""xray_gs 统一配置：纯 dataclass，yaml 直接映射字段（无 class_path / init_args）。

设计原则
--------
1. **stage1 / stage2 / joint 共用同一个 `TrainConfig`**，不存在 Stage1Config /
   Stage2Config。三者差异只由三个字段表达：
     - `deform.enable_flow`：False=只有运动形变（stage1），True=带造影剂 flow
       （stage2 / joint）
     - `init_from`         ：None=随机初始化（stage1 / joint），path=加载已有 ckpt
       （stage2，通常指向 stage1 输出目录或 .ckpt）
     - `freeze`            ：要冻结的参数前缀列表（stage2 用
       `["gaussians", "deform.motion"]`；stage1/joint 用 `[]`）
2. 字段即所见：yaml 中的键与 dataclass 字段一一对应，未知键直接报错（避免静默丢配置）。
3. 只保留两阶段实验实际使用到的项；实验性/历史选项已删除。

示例 yaml
--------
.. code-block:: yaml

    out_dir: outputs/run/normal01_lca_stage1
    max_steps: 20000
    init_from: null
    freeze: []
    data:
      data_dir: /media/data4/sj/Data/rot_dsa_data/flow/asoca-normal__Normal_01__LCA
      start_frame: 40
      val_start_frame: 0
      val_end_frame: 40
    deform:
      enable_flow: false
      max_resolution: 128
      max_rotation: 0.3
      phase_periodic: true
      phase_multires: 4
    loss:
      w_depth_conc: 0.212
      w_depth_scale: 1.851
      depth_scale_tau: 1.054
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    data_dir: str = ""
    """数据目录（含 rotate_dsa.json / rotate_dsa/ / coronary_label.nii.gz / grid/）。"""

    start_frame: int = 0
    end_frame: Optional[int] = None
    """训练帧范围 [start_frame, end_frame)；None 表示到最后一帧。"""

    val_start_frame: int = 0
    val_end_frame: Optional[int] = None
    """验证帧范围 [val_start_frame, val_end_frame)；None 表示不使用帧验证。"""

    val_ratio: float = 0.2
    """当 val_end_frame 为 None 时，从训练范围内按比例切出的验证帧数（仅无 grid val 时生效）。"""

    use_grid_val: bool = True
    """是否用 grid/ 多视角目录作为验证集（与两阶段实验口径一致）。"""

    grid_phase_stride: int = 20
    """grid 验证集每隔多少个 phase 目录取一个（180 个中取 9 个）。"""

    num_points: int = 10_000
    """随机点云初始化的高斯数量。"""

    xa_intensity_alpha: float | str = 0.4
    """多帧 XA 的光学厚度缩放因子，或 "auto"（用序列灰度峰估计）。"""

    read_raw: bool = False
    """使用 XA DICOM 元数据和按 PNG 方式预处理的 RAW 图像。"""

    raw_path: str | None = None
    """RAW 文件路径。默认使用 data_dir 下的 rotate_dsa.raw。"""


# ---------------------------------------------------------------------------
# 形变场（hash-grid + 时间/相位编码；motion + 可选 flow）
# ---------------------------------------------------------------------------
@dataclass
class DeformConfig:
    # --- hash-grid 编码结构 ---
    x_multires: int = 13
    log2_hashmap_size: int = 19
    base_resolution: int = 16
    n_features_per_level: int = 4
    max_resolution: int = 128
    """hash-grid 最高分辨率；128 = 平滑约束版本（限制高频自由度）。"""

    D: int = 2
    combine_layers: int = 4
    combine_W: int = 128

    # --- 相位/时间编码 ---
    t_phase_combined: bool = False
    """True 时 t 与 phase 合并到同一 MLP（不区分 motion/flow 分支）。两阶段实验用 False。"""

    t_multires: int = 6
    """时间 t 的位置编码频率数（VectorPositionalEncoding）。"""

    phase_multires: Optional[int] = 4
    phase_periodic: bool = True
    """周期相位编码 sin(2πk·phase)，保证 phase=0 与 phase=1 编码一致。"""

    # --- 形变幅度约束 ---
    d_scaling_min: float = -0.5
    """尺度形变下界：new_scale = scale * (1 + d_scaling)。"""

    max_rotation: Optional[float] = 0.3
    """旋转软钳制上限（rad）；None 表示不钳制。"""

    # --- flow（造影剂）---
    enable_flow: bool = False
    """False=motion-only（stage1）；True=带 flow 分支（stage2/joint）。"""

    flow_multiplicative: bool = False
    """True: rho(x,t)=rho_static·m(x,t), m=sigmoid(·)；False: rho=rho_static+d_density。"""

    flow_init_bias: float = 4.0
    """乘法 flow gate 初始偏置，使 m 初始≈1（与 stage1 满填充一致）。"""

    flow_learnable_bias: bool = False
    """乘法 flow gate 偏置是否可学；默认冻结以稳定 LCA 的填充基线。"""

    flow_temporal_smooth: bool = False
    """是否用有限差分探针惩罚 flow 沿时间轴的变化。"""

    flow_temporal_eps: float = 0.05
    """时间差分步长。"""


# ---------------------------------------------------------------------------
# 损失 / 正则
# ---------------------------------------------------------------------------
@dataclass
class LossConfig:
    # --- 图像重建 ---
    w_gray: float = 1.0
    w_ssim: float = 1.0
    rgb_diff_loss: str = "l1"
    """L1 或 L2。"""

    # --- d_density 幅值 ---
    w_d_density: float = 0.0
    """惩罚 |d_density|+2σ（加法 flow 用；乘法 flow 设 0）。"""

    # --- flow gate（把 flow 限制在高密度区）---
    w_flow_gate: float = 0.0
    flow_gate_quantile: float = 0.5
    flow_gate_sharpness: float = 10.0

    # --- flow 空间/时间平滑 ---
    w_flow_spatial_smooth: float = 0.0
    flow_smooth_k: int = 4
    flow_smooth_sample: int = 1024
    w_flow_temporal_smooth: float = 0.0

    # --- 沿射线深度正则：depth_conc（高斯对）---
    w_depth_conc: float = 0.0
    depth_conc_k: int = 4
    depth_conc_sample: int = 1024
    depth_conc_detach_target: bool = True
    depth_conc_detach_weight: bool = True
    depth_conc_clamp: float = 5.0
    depth_conc_ramp_steps: int = 2000

    # --- 沿射线深度正则：depth_scale（单高斯椭球）---
    w_depth_scale: float = 0.0
    depth_scale_tau: float = 2.0


# ---------------------------------------------------------------------------
# 密度控制（densify / prune / reset）
# ---------------------------------------------------------------------------
@dataclass
class DensifyConfig:
    enable: bool = True
    """False 时跳过 densify/prune/reset（stage2 冻结高斯时自动关闭）。"""

    interval: int = 300
    densify_from_iter: int = 500
    densify_until_frac: float = 0.8
    grad_percentile: float = 0.98
    cull_density_threshold: float = 5e-5
    percent_dense: float = 0.0005
    max_n_gaussians: float = 1e6

    enable_reset: bool = True
    reset_interval: int = 2000
    reset_density_min: float = 0.002627
    reset_density_scale: float = 2.0


# ---------------------------------------------------------------------------
# 优化器超参
# ---------------------------------------------------------------------------
@dataclass
class GaussianOptConfig:
    means_lr_init: float = 1e-5
    means_lr_final: float = 1.6e-6
    density_lr: float = 0.02
    scales_lr: float = 0.005
    rotations_lr: float = 0.001
    spatial_lr_scale: float = -1.0
    """<=0 时自动用 camera_extent。"""


@dataclass
class DeformOptConfig:
    lr: float = 1e-3
    flow_lr: Optional[float] = None
    """flow 分支单独学习率；None=与 lr 相同。"""
    lr_final_factor: float = 0.002
    eps: float = 1e-8
    warm_up: int = -1
    enable_ast: bool = True
    """自适应时间抖动。"""


# ---------------------------------------------------------------------------
# 顶层统一配置
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    out_dir: str = "outputs/run"

    # ★ 统一流程的三个开关（stage1 / stage2 / joint 的唯一区别）
    init_from: Optional[str] = None
    """None=随机初始化；path=加载已有 ckpt 或含 checkpoints/ 的目录。"""

    freeze: list[str] = field(default_factory=list)
    """冻结的参数前缀列表，如 ["gaussians", "deform.motion"]。空=全训。"""

    # 训练流程
    max_steps: int = 20_000
    seed: int = 42
    log_every: int = 500
    val_every: int = 5_000
    """每多少步验证一次。"""
    val_batches: int = 10
    """每次验证跑的 batch 数（grid val 90 张中取前 N）。"""
    save_iterations: list[int] = field(default_factory=lambda: [20_000])

    # 子配置
    data: DataConfig = field(default_factory=DataConfig)
    deform: DeformConfig = field(default_factory=DeformConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    densify: DensifyConfig = field(default_factory=DensifyConfig)
    gaussian_opt: GaussianOptConfig = field(default_factory=GaussianOptConfig)
    deform_opt: DeformOptConfig = field(default_factory=DeformOptConfig)

    # 便捷派生（不入 yaml）
    def resolve_freeze(self) -> set[str]:
        """把 freeze 前缀规范化（去空、去重）。"""
        return {p.strip() for p in self.freeze if p and p.strip()}


# ---------------------------------------------------------------------------
# yaml 加载
# ---------------------------------------------------------------------------
_SUBCONFIGS: dict[str, type] = {
    "data": DataConfig,
    "deform": DeformConfig,
    "loss": LossConfig,
    "densify": DensifyConfig,
    "gaussian_opt": GaussianOptConfig,
    "deform_opt": DeformOptConfig,
}


def _fill(cls: type, values: dict[str, Any]) -> Any:
    """把 dict 填充到扁平 dataclass；未知键报错。"""
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(
            f"{cls.__name__} 未知字段 {sorted(unknown)}；可用字段 {sorted(known)}"
        )
    return cls(**values)


def from_dict(raw: dict[str, Any]) -> TrainConfig:
    """dict → TrainConfig（子配置递归填充，未知键报错）。"""
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"TrainConfig 未知字段 {sorted(unknown)}；可用字段 {sorted(known)}"
        )
    kwargs: dict[str, Any] = {}
    for key, val in raw.items():
        if key in _SUBCONFIGS and isinstance(val, dict):
            kwargs[key] = _fill(_SUBCONFIGS[key], val)
        else:
            kwargs[key] = val
    return TrainConfig(**kwargs)


def load_config(path: str | Path) -> TrainConfig:
    """读取 yaml → TrainConfig。"""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} 顶层必须是映射（dict），实际为 {type(raw).__name__}")
    return from_dict(raw)


def dump_config(cfg: TrainConfig) -> dict[str, Any]:
    """TrainConfig → 可 yaml.dump 的纯 dict（用于把实际生效配置写盘）。"""
    from dataclasses import asdict

    return asdict(cfg)
