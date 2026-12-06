#!/usr/bin/env python3
"""和 C++ `xgs train` 对标的训练速度基准。

口径与 C++ 侧一致：

- **setup**：构建 Trainer（读数据、建模型、上传权重）
- **前 10 步**：含各种惰性初始化
- **稳态**：剩余步数的平均值

用法：

    python cpp/tools/bench_python.py --config configs/xray_gs/stage1.yaml --steps 60

注意 ``--steps`` 是一次「遍历」的步数上限：Trainer 的 train_loader 按 180 帧
循环，所以步数可以比数据集长度大。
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
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--init-from", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.init_from:
        cfg.init_from = args.init_from
    # 关掉会额外落盘的东西，保证和 C++ 的 --steps 同口径
    cfg.val_every = 0
    cfg.log_every = 10 ** 9
    cfg.save_iterations = []
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    dev = next(torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count()))
    print(f"device={dev}  config={args.config}")

    t0 = time.perf_counter()
    tr = Trainer(cfg)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t0
    print(f"n_gauss={tr.gaussians.n_gaussians}  max_steps={cfg.max_steps}  "
          f"flow={cfg.deform.enable_flow} mult={cfg.deform.flow_multiplicative}")

    ramp_steps = 2000
    warm_up = cfg.deform_opt.warm_up

    # ---- 循环：和 py_step10_train_pkg.py 一样的方式取 item ----
    step = 0
    warm_s = 0.0
    t_loop0 = time.perf_counter()
    stop = False
    while not stop:
        for item in tr.train_loader:
            step += 1
            tr.global_step = step
            tr._train_step(step, item, cfg.deform_opt.enable_ast, ramp_steps,
                           warm_up)
            if step == args.warm:
                torch.cuda.synchronize()
                warm_s = time.perf_counter() - t_loop0
            if step >= args.steps:
                stop = True
                break
    torch.cuda.synchronize()
    loop_s = time.perf_counter() - t_loop0

    n_steady = args.steps - args.warm
    print(f"耗时: setup {setup_s:.2f} s | 训练 {loop_s:.2f} s = "
          f"{1000 * loop_s / args.steps:.2f} ms/step (steps={args.steps})")
    if n_steady > 0:
        print(f"      前 {args.warm} 步 {1000 * warm_s / args.warm:.2f} ms/step | "
              f"稳态 {n_steady} 步 "
              f"{1000 * (loop_s - warm_s) / n_steady:.2f} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
