#!/usr/bin/env python3
"""3D 体积提取 / 2D 渲染的耗时基准（和 C++ `xgs export` 对标）。

Python 侧的等价物是 `xray_gs.export.export_volume` 与 `trainer` 的渲染路径。
默认从 stage1 checkpoint 初始化，保证和 `xgs --export /tmp/cpp_export`（同一个
ckpt 导出的包，n_gauss 相同）可以直接比。

用法：

    python cpp/tools/bench_export.py --what volume --repeat 1
    python cpp/tools/bench_export.py --what render --repeat 3 --n-cam 20
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from xray_gs.config import load_config  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/xray_gs/stage1.yaml")
    ap.add_argument("--ckpt", default="/tmp/xray_gs_stage1_full/checkpoints/step=20000.ckpt")
    ap.add_argument("--what", choices=["volume", "render"], default="volume")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--n-cam", type=int, default=1, help="render 时测多少个相机")
    ap.add_argument("--time", type=float, default=0.5)
    ap.add_argument("--phase", type=float, default=0.0)
    ap.add_argument("--out", default="/tmp/bench_py_export")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.init_from = args.ckpt
    cfg.val_every = 0
    cfg.log_every = 10 ** 9
    cfg.save_iterations = []
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    t0 = time.perf_counter()
    tr = Trainer(cfg)
    torch.cuda.synchronize()
    print(f"n_gauss={tr.gaussians.n_gaussians}  setup {time.perf_counter() - t0:.2f} s")

    if args.what == "volume":
        from xray_gs.export import export_volume

        ts = []
        for i in range(args.repeat):
            torch.cuda.synchronize()
            t = time.perf_counter()
            export_volume(tr, args.out, args.time, args.phase)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
            print(f"  run {i}: {ts[-1]:.2f} s")
        print(f"体积提取: 中位 {np.median(ts):.2f} s / 次  （n_gauss="
              f"{tr.gaussians.n_gaussians}）")
        return 0

    # render：完全复刻 trainer._train_step 的前向（相机用它自己的 time/phase）
    from xray_gs.core.renderer import render as render_fn
    from xray_gs.core.deform import apply_deform

    if hasattr(tr, "eval_loader") and getattr(tr, "eval_loader", None):
        cams = list(tr.eval_loader.dataset.cameras)
    else:
        cams = list(tr.train_loader.dataset.cameras)
    cams = cams[:args.n_cam]

    ts = []
    for i in range(args.repeat):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            for cam in cams:
                cam = cam.to(tr.device)
                xyz = tr.gaussians.get_means()
                nb = xyz.shape[0]
                time_ = cam.time.unsqueeze(0).expand(nb, -1)
                phase = cam.phase.unsqueeze(0).expand(nb, -1)
                deforms = tr.deform(xyz.detach(), time_, phase)
                nx, ns, nr, nd = apply_deform(
                    xyz, tr.gaussians.get_scales(), tr.gaussians.get_rotations(),
                    tr.gaussians.get_density(), deforms,
                    cfg.deform.flow_multiplicative)
                render_fn(nx, ns, nr, nd, cam)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    per_cam = np.median(ts) / len(cams)
    print(f"2D 渲染: {np.median(ts):.2f} s / {len(cams)} 相机 = "
          f"{1000 * per_cam:.1f} ms/相机")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
