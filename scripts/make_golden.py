"""生成回归基准（golden）数据。

删除 legacy ``internal/`` 之前，把「新实现与旧实现数值一致」的结论固化成文件：

* ``tests/golden/cameras.npz``：旧 ``RotateXRayCamerasBuilder`` 算出的相机矩阵；
* ``tests/golden/deform_{mode}.npz``：新实现的形变场在**确定性权重**下的输出
  （该实现的输出此前已验证与旧实现 allclose 1e-5）；
* ``tests/golden/render.npz``：新实现渲染的灰度图（同上）。

权重采用「按参数名排序后依次用固定 generator 填充」的方式，完全确定，
不依赖 tinycudann 内部初始化，因此可在任意机器复现。

用法::

    python scripts/make_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GOLDEN = ROOT / "tests/golden"
EXAMPLE = ROOT / "data/example_grids"
SEED = 1234


def _fill_deterministic(module: torch.nn.Module, std: float = 0.05) -> None:
    """按参数名排序，用固定 generator 依次填充，保证跨机器可复现。"""
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    with torch.no_grad():
        for _, p in sorted(module.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen).mul(std).to(p.device))
        for _, b in sorted(module.named_buffers()):
            if b.dtype.is_floating_point and b.numel() > 1:
                b.copy_(torch.randn(b.shape, generator=gen).mul(std).to(b.device))


def make_cameras() -> None:
    """用旧实现生成相机基准。"""
    from internal.dataparsers.xray_dataparser.cameras_builder import (
        RotateXRayCamerasBuilder,
    )
    from internal.dataparsers.xray_dataparser.meta import XRayMetaLoader

    meta = XRayMetaLoader().load(EXAMPLE)
    cams = RotateXRayCamerasBuilder().build_cameras(meta)

    out = {}
    for name in ("R", "T", "fx", "fy", "cx", "cy", "time", "phase", "idx",
                 "world_to_camera", "full_projection", "camera_center"):
        out[name] = getattr(cams, name).detach().cpu().numpy()
    np.savez_compressed(GOLDEN / "cameras.npz", **out)
    print(f"[cameras] {len(cams)} cams -> {GOLDEN / 'cameras.npz'}", flush=True)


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


def make_deform() -> None:
    from xray_gs.config import DeformConfig
    from xray_gs.core import HashGridDeform

    for tag, (enable_flow, multiplicative) in CASES.items():
        torch.manual_seed(SEED)
        model = HashGridDeform(DeformConfig(**_deform_cfg(enable_flow, multiplicative)))
        model = model.cuda().eval()
        _fill_deterministic(model)

        g = torch.Generator(device="cpu").manual_seed(SEED + 1)
        xyz = (torch.rand(2000, 3, generator=g) * 160 - 80).cuda()
        t = torch.full((2000, 1), 0.37, device="cuda")
        phase = torch.full((2000, 1), 0.21, device="cuda")

        with torch.no_grad():
            d = model(xyz, t, phase)

        np.savez_compressed(
            GOLDEN / f"deform_{tag}.npz",
            xyz=xyz.cpu().numpy(),
            t=t[:1].cpu().numpy(),
            phase=phase[:1].cpu().numpy(),
            d_xyz=d.d_xyz.cpu().numpy(),
            d_scaling=d.d_scaling.cpu().numpy(),
            d_rotation=d.d_rotation.cpu().numpy(),
            d_density=d.d_density.cpu().numpy(),
        )
        print(f"[deform:{tag}] -> {GOLDEN / f'deform_{tag}.npz'}", flush=True)


def make_render() -> None:
    from xray_gs.core import render
    from xray_gs.data import build_cameras, load_meta

    cams = build_cameras(load_meta(EXAMPLE))
    camera = cams[0].to("cuda")

    n = 5000
    g = torch.Generator(device="cpu").manual_seed(SEED + 2)
    means = (torch.rand(n, 3, generator=g) * 100 - 50)
    scales = torch.rand(n, 3, generator=g) * 0.05 + 1e-4
    quats = torch.randn(n, 4, generator=g)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    density = torch.rand(n, 1, generator=g) * 0.01

    means, scales = means.cuda(), scales.cuda()
    quats, density = quats.cuda(), density.cuda()
    out = render(means, scales, quats, density, camera)

    np.savez_compressed(
        GOLDEN / "render.npz",
        means=means.cpu().numpy(),
        scales=scales.cpu().numpy(),
        quats=quats.cpu().numpy(),
        density=density.cpu().numpy(),
        gray_image=out["gray_image"].detach().cpu().numpy(),
    )
    print(f"[render] -> {GOLDEN / 'render.npz'}", flush=True)


if __name__ == "__main__":
    GOLDEN.mkdir(parents=True, exist_ok=True)
    make_cameras()
    make_deform()
    make_render()
    print("[done]", flush=True)
