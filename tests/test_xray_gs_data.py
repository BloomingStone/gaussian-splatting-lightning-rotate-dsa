"""Phase 1 验收：数据加载与相机矩阵回归（golden 基准）。

``tests/golden/cameras.npz`` 由 ``scripts/make_golden.py`` 用旧
``RotateXRayCamerasBuilder`` 生成（相机计算无随机性，可直接逐元素对比）。
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from xray_gs.config import DataConfig
from xray_gs.data import build_cameras, build_dataloaders, load_meta

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "data/example_grids"
GOLDEN = ROOT / "tests/golden"

pytestmark = pytest.mark.skipif(not EXAMPLE.exists(), reason="example_grids 不存在")


def test_cameras_match_golden():
    """新 Cameras 与 legacy 生成的基准数值一致。"""
    path = GOLDEN / "cameras.npz"
    if not path.exists():
        pytest.skip(f"{path} 未生成")
    ref = np.load(path)

    meta = load_meta(EXAMPLE)
    cams = build_cameras(meta)
    assert len(cams) == ref["R"].shape[0] == meta.num_frames

    # 严格一致的量（纯几何，无累积误差）
    for name in ("R", "T", "fx", "fy", "cx", "cy", "time", "phase", "idx"):
        a = getattr(cams, name).float()
        b = torch.from_numpy(ref[name]).float()
        assert torch.allclose(a, b, atol=1e-6, rtol=0), \
            f"{name} 不一致: max diff {(a - b).abs().max().item():.2e}"

    # 由几何推导出的量（求逆/矩阵乘，放宽到 1e-5）
    for name in ("world_to_camera", "full_projection", "camera_center"):
        a = getattr(cams, name).float()
        b = torch.from_numpy(ref[name]).float()
        assert torch.allclose(a, b, atol=1e-5, rtol=0), \
            f"{name} 不一致: max diff {(a - b).abs().max().item():.2e}"


def test_datasets_and_grid_val():
    cfg = DataConfig(
        data_dir=str(EXAMPLE),
        start_frame=40,
        end_frame=None,
        use_grid_val=True,
        grid_phase_stride=20,
    )
    train_loader, val_loader, meta = build_dataloaders(cfg)

    # 训练帧 = [40, 180)
    assert len(train_loader.dataset) == meta.num_frames - 40
    # grid val = 9 phase × 10 视角
    assert len(val_loader.dataset) == 90

    item = next(iter(train_loader))
    cam, img, extra = item
    assert img.gt_image.shape[0] == 3
    assert float(img.gt_image.min()) >= 0.0
    assert float(img.gt_image.max()) <= 1.0
    assert cam.time.dim() == 0

    v_item = val_loader.dataset[0]
    assert v_item.image.mask is not None
    assert v_item.image.mask.shape[0] == 3


def test_no_grid_val_split():
    """不用 grid val 时按 val_ratio 从 train 尾部切验证集。"""
    cfg = DataConfig(
        data_dir=str(EXAMPLE),
        start_frame=0,
        end_frame=180,
        use_grid_val=False,
        val_ratio=0.2,
    )
    train_loader, val_loader, meta = build_dataloaders(cfg)
    assert len(train_loader.dataset) + len(val_loader.dataset) == 180
    assert len(val_loader.dataset) == round(180 * 0.2)
