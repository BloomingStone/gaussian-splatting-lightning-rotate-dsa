"""xray_gs 配置加载自测（Phase 0 验收）。

验证：
1. stage1 / stage2 两份 yaml 都能加载；
2. 二者是**同一个 TrainConfig 类型**，差异只在 init_from/freeze/enable_flow；
3. 未知字段会报错（避免静默丢配置）。
"""

from pathlib import Path

import pytest

from xray_gs.config import TrainConfig, from_dict, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_stage1():
    cfg = load_config(ROOT / "configs/xray_gs/stage1.yaml")
    assert isinstance(cfg, TrainConfig)
    assert cfg.deform.enable_flow is False
    assert cfg.init_from is None
    assert cfg.freeze == []
    assert cfg.deform.max_resolution == 128
    assert cfg.deform.phase_periodic is True
    assert cfg.loss.w_depth_scale == 1.851
    assert cfg.loss.w_depth_conc == 0.212
    assert cfg.data.num_points == 10000
    # stage1 有 densify
    assert cfg.densify.enable is True


def test_load_stage2_mult():
    cfg = load_config(ROOT / "configs/xray_gs/stage2_mult.yaml")
    assert isinstance(cfg, TrainConfig)
    assert cfg.deform.enable_flow is True
    assert cfg.deform.flow_multiplicative is True
    assert cfg.init_from is not None
    assert cfg.resolve_freeze() == {"gaussians", "deform.motion"}
    assert cfg.densify.enable is False
    assert cfg.deform_opt.lr == 0.0005
    # stage2 无 depth 正则（默认 0）
    assert cfg.loss.w_depth_scale == 0.0
    assert cfg.loss.w_depth_conc == 0.0


def test_same_config_class():
    """stage1 与 stage2 必须是同一个类型（无 Stage1Config/Stage2Config）。"""
    c1 = load_config(ROOT / "configs/xray_gs/stage1.yaml")
    c2 = load_config(ROOT / "configs/xray_gs/stage2_mult.yaml")
    assert type(c1) is type(c2) is TrainConfig


def test_unknown_top_level_field_rejected():
    with pytest.raises(ValueError, match="未知字段"):
        from_dict({"nonexistent": 1})


def test_unknown_sub_field_rejected():
    with pytest.raises(ValueError, match="未知字段"):
        from_dict({"deform": {"nonexistent_option": 1}})


def test_defaults():
    cfg = from_dict({})
    assert cfg.max_steps == 20_000
    assert cfg.precision == "16-mixed"
    assert cfg.seed == 42
    assert cfg.deform.enable_flow is False
    assert cfg.deform.flow_init_bias == 4.0
    assert cfg.loss.w_gray == 1.0
    assert cfg.densify.percent_dense == 0.0005
    assert cfg.gaussian_opt.means_lr_init == 1e-5
    assert cfg.deform_opt.lr == 1e-3
