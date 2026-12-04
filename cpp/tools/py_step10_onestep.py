#!/usr/bin/env python3
"""Step 10 单步对拍：跑 1 步后落盘高斯参数 / Adam 矩 / 梯度。"""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from xray_gs.config import load_config  # noqa: E402
import xray_gs.trainer as trainer_mod  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402
from xray_gs.core.gaussians import DENSITY, MEAN, ROTATION, SCALE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/xray_gs/stage1.yaml")
    ap.add_argument("--steps", type=int, default=800,
                    help="max_steps（影响 lr 调度，必须与导出训练包时一致）")
    ap.add_argument("--run", type=int, default=1, help="实际跑多少步")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--out", default="/tmp/cpp_train")
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg.max_steps = a.steps
    cfg.loss.w_depth_conc = 0.0
    cfg.loss.w_depth_scale = 0.0
    cfg.deform_opt.enable_ast = False
    cfg.val_every = 0
    cfg.log_every = 10 ** 9
    cfg.save_iterations = []
    if a.init_from:
        cfg.init_from = a.init_from

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tr = Trainer(cfg)

    holder = {}
    orig = trainer_mod.compute_loss

    def patched(pred, gt_img, *args, **kw):
        loss, metrics = orig(pred, gt_img, *args, **kw)
        holder["loss"] = float(loss.detach())
        holder["gray"] = float(metrics["gray_loss"].detach())
        holder["ssim"] = float(metrics["ssim_loss"].detach())
        return loss, metrics

    trainer_mod.compute_loss = patched

    ramp_steps, warm_up = 2000, cfg.deform_opt.warm_up
    step = 0
    while step < a.run:
        for item in tr.train_loader:
            if step >= a.run:
                break
            step += 1
            tr.global_step = step
            tr._train_step(step, item, False, ramp_steps, warm_up)
            print(f"[{step}] loss={holder['loss']:.6f} gray={holder['gray']:.6f} "
                  f"ssim_loss={holder['ssim']:.6f}")

    g = tr.gaussians.gaussians
    for key, nm in ((MEAN, "means"), (SCALE, "scales"),
                    (ROTATION, "rotations"), (DENSITY, "density")):
        g[key].detach().cpu().numpy().astype(np.float32).tofile(
            os.path.join(a.out, f"out_{nm}.bin"))

    # Adam 矩
    for opt in tr.optimizers:
        for grp in opt.param_groups:
            p = grp["params"][0]
            st = opt.state.get(p)
            if not st:
                continue
            for k in ("exp_avg", "exp_avg_sq"):
                t = st.get(k)
                if torch.is_tensor(t):
                    t.detach().cpu().numpy().astype(np.float32).tofile(
                        os.path.join(a.out, f"out_{'m' if k=='exp_avg' else 'v'}_"
                                     f"{grp['name']}.bin"))
    # 梯度
    for grp in [x for opt in tr.optimizers for x in opt.param_groups]:
        p = grp["params"][0]
        if p.grad is not None:
            p.grad.detach().cpu().numpy().astype(np.float32).tofile(
                os.path.join(a.out, f"out_g_{grp['name']}.bin"))

    # 形变场参数
    d = {}
    for name, p in tr.deform.named_parameters():
        d[name] = p.detach().cpu().numpy().astype(np.float32)
    np.savez(os.path.join(a.out, "py_deform_params.npz"), **d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
