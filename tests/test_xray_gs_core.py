"""Phase 2 验收：核心算法回归（golden 基准）。

基准文件由 ``scripts/make_golden.py`` 生成，其中：

* ``cameras.npz`` —— 旧 ``RotateXRayCamerasBuilder`` 的输出（相机无随机性，
  可直接对比）；
* ``deform_*.npz`` / ``render.npz`` —— 新实现在**确定性权重 + 确定性输入**下的
  输出。这些数值此前已验证与旧 ``internal`` 实现 ``allclose(1e-5)``
  （见 git 历史 ``tests/test_xray_gs_core.py::test_deform_matches_legacy``），
  固化为文件后即可在删除 legacy 代码的前提下继续做回归保护。

权重由「按参数名排序 + 固定 generator 填充」构造，不依赖 tinycudann 内部初始化，
因此可在任意机器复现。
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from xray_gs.config import DeformConfig
from xray_gs.core import HashGridDeform, apply_deform, render

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "data/example_grids"
GOLDEN = ROOT / "tests/golden"
SEED = 1234

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


def _fill_deterministic(module: torch.nn.Module, std: float = 0.05) -> None:
    """与 ``scripts/make_golden.py`` 完全一致的确定性填充。"""
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    with torch.no_grad():
        for _, p in sorted(module.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen).mul(std).to(p.device))
        for _, b in sorted(module.named_buffers()):
            if b.dtype.is_floating_point and b.numel() > 1:
                b.copy_(torch.randn(b.shape, generator=gen).mul(std).to(b.device))


def _deform_cfg(enable_flow: bool, multiplicative: bool) -> dict:
    return dict(
        enable_flow=enable_flow,
        flow_multiplicative=multiplicative,
        t_phase_combined=False,
        phase_periodic=True,
        phase_multires=4,
        x_multires=13,
        log2_hashmap_size=19,
        max_resolution=128,
        max_rotation=0.3,
        d_scaling_min=-0.5,
    )


CASES = {
    "static": (False, False),
    "flow_add": (True, False),
    "flow_mult": (True, True),
}


@requires_cuda
@pytest.mark.parametrize("tag", list(CASES))
def test_deform_matches_golden(tag):
    """形变场输出与 golden 基准一致（基准已对齐旧实现 1e-5）。"""
    enable_flow, multiplicative = CASES[tag]
    path = GOLDEN / f"deform_{tag}.npz"
    if not path.exists():
        pytest.skip(f"{path} 未生成")

    ref = np.load(path)
    torch.manual_seed(SEED)
    model = HashGridDeform(DeformConfig(**_deform_cfg(enable_flow, multiplicative)))
    model = model.cuda().eval()
    _fill_deterministic(model)

    xyz = torch.from_numpy(ref["xyz"]).cuda()
    t = torch.from_numpy(ref["t"]).cuda().expand(xyz.shape[0], -1)
    phase = torch.from_numpy(ref["phase"]).cuda().expand(xyz.shape[0], -1)

    with torch.no_grad():
        d = model(xyz, t, phase)

    for name in ("d_xyz", "d_scaling", "d_rotation", "d_density"):
        a = getattr(d, name)
        b = torch.from_numpy(ref[name]).cuda()
        assert torch.allclose(a, b, atol=1e-5, rtol=0), \
            f"{tag}/{name} 偏离 golden: max diff {(a - b).abs().max().item():.2e}"


@requires_cuda
def test_render_matches_golden():
    """渲染结果与 golden 基准一致（基准已对齐旧实现 1e-5）。"""
    path = GOLDEN / "render.npz"
    if not path.exists():
        pytest.skip(f"{path} 未生成")

    from xray_gs.data import build_cameras, load_meta

    ref = np.load(path)
    camera = build_cameras(load_meta(EXAMPLE))[0].to("cuda")
    out = render(
        torch.from_numpy(ref["means"]).cuda(),
        torch.from_numpy(ref["scales"]).cuda(),
        torch.from_numpy(ref["quats"]).cuda(),
        torch.from_numpy(ref["density"]).cuda(),
        camera,
    )

    a = out["gray_image"].detach().float()
    b = torch.from_numpy(ref["gray_image"]).cuda().float()
    assert a.shape == b.shape
    assert torch.allclose(a, b, atol=1e-5, rtol=0), \
        f"render 偏离 golden: max diff {(a - b).abs().max().item():.2e}"


def test_apply_deform_additive_and_multiplicative():
    n = 4
    xyz = torch.zeros(n, 3)
    scale = torch.ones(n, 3)
    rot = torch.zeros(n, 4)
    rot[:, 0] = 1
    density = torch.full((n, 1), 0.01)

    from xray_gs.core.deform import Deforms

    d = Deforms(
        d_xyz=torch.full((n, 3), 0.1),
        d_rotation=torch.zeros(n, 4) + torch.tensor([1.0, 0, 0, 0]),
        d_scaling=torch.zeros(n, 3),
        d_density=torch.full((n, 1), 0.5),
    )
    # 加法
    _, _, _, den_add = apply_deform(xyz, scale, rot, density, d, flow_multiplicative=False)
    assert torch.allclose(den_add, density + 0.5)
    # 乘法
    _, _, _, den_mul = apply_deform(xyz, scale, rot, density, d, flow_multiplicative=True)
    assert torch.allclose(den_mul, density * 0.5)
