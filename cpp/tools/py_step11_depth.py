#!/usr/bin/env python3
"""Step 11 golden：沿射线深度正则（depth_scale / depth_conc）的损失与梯度。

导出到 /tmp/py11_*：
  in_means/scales/rotations/density.bin  当前高斯（scales/rotations/density 为激活后）
  in_R.bin / in_T.bin                    相机（3x3 行主序 / 3）
  in_perm.bin                            depth_conc 的采样下标
  out_loss.bin                           [depth_scale, depth_conc]
  out_g_means/scales/rotations/density.bin
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from xray_gs.config import load_config  # noqa: E402
import xray_gs.losses.image_loss as il  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402

OUT = "/tmp"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/xray_gs/stage1.yaml")
    ap.add_argument("--init-from",
                    default="/tmp/xray_gs_stage1_full/checkpoints/step=20000.ckpt")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--step", type=int, default=1000, help="用于 depth_conc ramp")
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg.max_steps = 800
    cfg.init_from = a.init_from
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tr = Trainer(cfg)

    n = tr.gaussians.n_gaussians
    cam = tr.train_loader.dataset.cameras[a.cam]

    # 固定 depth_conc 的采样下标，便于逐位对拍
    rng = np.random.default_rng(2024)
    m = min(cfg.loss.depth_conc_sample, n)
    perm_np = rng.permutation(n)[:m].astype(np.int32)
    perm_t = torch.from_numpy(perm_np.astype(np.int64)).to(tr.device)
    orig_randperm = il.torch.randperm
    il.torch.randperm = lambda nn, **kw: perm_t if int(nn) == n else orig_randperm(nn, **kw)

    means = tr.gaussians.get_means().detach().clone().requires_grad_(True)
    scales = tr.gaussians.get_scales().detach().clone().requires_grad_(True)
    rots = tr.gaussians.get_rotations().detach().clone().requires_grad_(True)
    dens = tr.gaussians.get_density().detach().clone().requires_grad_(True)

    class Shim:
        def get_means(self_): return means
        def get_scales(self_): return scales
        def get_rotations(self_): return rots
        def get_density(self_): return dens

    # 注意返回顺序是 (depth_conc_loss, depth_scale_loss)
    lc, ls = il._depth_regularizers(Shim(), cam.to(tr.device), a.step, cfg.loss,
                                    tr.device)
    total = cfg.loss.w_depth_scale * ls + cfg.loss.w_depth_conc * lc
    total.backward()

    # ---- depth_scale 的中间量（逐项对拍用）----
    with torch.no_grad():
        from xray_gs.core.gaussians import build_rotation
        import torch.nn.functional as F
        campos = cam.to(tr.device).camera_center
        v = means.detach() - campos
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        Rg = build_rotation(rots.detach())
        Rtv = torch.einsum("nd,nde->ne", v, Rg)
        sigma = (scales.detach() * Rtv).norm(dim=-1)
        act = (sigma > cfg.loss.depth_scale_tau).float()
        print(f"  sigma: mean={sigma.mean():.6f} max={sigma.max():.6f} "
              f"active={int(act.sum())}/{len(act)}")
        manual = (dens.detach().squeeze(-1) *
                  torch.relu(sigma - cfg.loss.depth_scale_tau)).mean()
        print(f"  manual mean(density*relu) = {float(manual):.8f}   "
              f"_depth_regularizers 给的是 {float(ls):.8f}   "
              f"density: mean={float(dens.mean()):.6f} shape={tuple(dens.shape)}")
        np.ascontiguousarray(v.cpu().numpy(), dtype=np.float32).tofile(
            f"{OUT}/py11_mid_v.bin")
        np.ascontiguousarray(Rtv.cpu().numpy(), dtype=np.float32).tofile(
            f"{OUT}/py11_mid_Rtv.bin")
        np.ascontiguousarray(sigma.cpu().numpy(), dtype=np.float32).tofile(
            f"{OUT}/py11_mid_sigma.bin")
        np.ascontiguousarray(act.cpu().numpy(), dtype=np.float32).tofile(
            f"{OUT}/py11_mid_act.bin")

    print(f"n={n} m={m}  depth_scale={float(ls):.8f}  depth_conc={float(lc):.8f}")

    def dump(nm, arr):
        np.ascontiguousarray(arr, dtype=np.float32).tofile(f"{OUT}/py11_{nm}.bin")

    dump("in_means", means.detach().cpu().numpy().ravel())
    dump("in_scales", scales.detach().cpu().numpy().ravel())
    dump("in_rotations", rots.detach().cpu().numpy().ravel())
    dump("in_density", dens.detach().cpu().numpy().ravel())
    dump("in_R", cam.R.detach().cpu().numpy().astype(np.float32).ravel())
    dump("in_T", cam.T.detach().cpu().numpy().astype(np.float32).ravel())
    # 注意：dump() 会转成 float32，下标必须单独按 int32 写
    perm_np.astype(np.int32).tofile(f"{OUT}/py11_in_perm.bin")
    dump("in_campos", np.asarray(cam.camera_center.detach().cpu().numpy(), dtype=np.float32).ravel())

    dump("out_loss", np.array([float(ls), float(lc)], dtype=np.float32))
    dump("out_g_means", means.grad.detach().cpu().numpy().ravel())
    dump("out_g_scales", scales.grad.detach().cpu().numpy().ravel())
    dump("out_g_rotations", rots.grad.detach().cpu().numpy().ravel())
    dump("out_g_density", dens.grad.detach().cpu().numpy().ravel())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
