"""Phase 3/5 集成测试：训练 → 导出 volume → 3D 指标链路。

用很小的 step 数快速验证整条管线（不追求指标质量），需要 CUDA。
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from xray_gs.config import load_config
from xray_gs.evaluate import evaluate_2d, evaluate_3d
from xray_gs.export import export_volume
from xray_gs.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/xray_gs/stage1.yaml"

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


@requires_cuda
def test_train_export_metrics(tmp_path):
    cfg = load_config(CFG)
    cfg.max_steps = 30
    cfg.log_every = 1000
    cfg.val_every = 0
    cfg.save_iterations = []
    cfg.out_dir = str(tmp_path)
    cfg.data.num_points = 500

    trainer = Trainer(cfg)
    result = trainer.fit()
    assert result["global_step"] == 30
    assert trainer.gaussians.n_gaussians == 500

    # 导出 volume
    paths = export_volume(trainer, str(tmp_path / "export"), time_s=0.5, phase=0.0)
    assert Path(paths["volume"]).exists()
    assert Path(paths["label"]).exists()

    # 3D 指标
    vol = trainer.extract_volume(0.5, 0.0)
    assert vol.shape == tuple(int(x) for x in trainer.meta.volume_size)
    spacing = np.abs(np.diag(trainer.meta.centering_affine)[:3])
    res = evaluate_3d(vol, trainer.meta.label_3d_info.data, spacing)
    for key in (
        # 分割 / 密度
        "seg/dice", "seg/cldice", "seg/hd95", "seg/dist_avg_cl", "seg/hd95_cl",
        "density/soft_dice", "density/roc_auc", "density/pr_auc",
        # 形状
        "shape/NSD1", "shape/NSD2", "shape/assd",
        # 拓扑
        "topo/n_endpoints", "topo/n_junctions", "topo/n_branches",
        "topo/branch_len_mean", "topo/w1_len",
        # GT 参考
        "gt/n_endpoints", "gt/n_junctions", "gt/n_branches", "gt/branch_len_mean",
    ):
        assert key in res, f"缺少指标 {key}"
    assert 0.0 <= res["seg/dice"] <= 1.0
    assert 0.0 <= res["shape/NSD1"] <= 1.0

    # 多阈值时自动加 thd- 前缀
    res2 = evaluate_3d(vol, trainer.meta.label_3d_info.data, spacing,
                       threshold=[0.02, 0.05])
    assert "thd-0.02/seg/dice" in res2 and "thd-0.05/seg/dice" in res2
    assert "density/pr_auc" in res2       # 密度指标不随阈值变化

    # 2D 指标（grid 验证集，取 2 张够快）
    res2d = evaluate_2d(trainer, max_batches=2)
    for key in ("2d/psnr", "2d/ssim", "2d/v_psnr", "2d/v_ssim", "2d/v_l1",
                "2d/edge_sharpness", "2d/spike_score", "2d/ghost_score",
                "2d/edge_contrast", "2d/n_images"):
        assert key in res2d, f"缺少 2D 指标 {key}"
    assert res2d["2d/n_images"] == 2.0
    assert 0.0 <= res2d["2d/ssim"] <= 1.0


@requires_cuda
def test_save_and_reload_checkpoint(tmp_path):
    cfg = load_config(CFG)
    cfg.max_steps = 10
    cfg.val_every = 0
    cfg.save_iterations = []
    cfg.out_dir = str(tmp_path / "run1")
    cfg.data.num_points = 300

    tr1 = Trainer(cfg)
    tr1.fit()
    ckpt = str(tmp_path / "ckpt.pt")
    tr1.save_checkpoint(ckpt)

    cfg2 = load_config(CFG)
    cfg2.out_dir = str(tmp_path / "run2")
    cfg2.init_from = ckpt
    tr2 = Trainer(cfg2)
    assert tr2.gaussians.n_gaussians == 300
    assert torch.allclose(
        tr1.gaussians.get_means(), tr2.gaussians.get_means(), atol=1e-5)
