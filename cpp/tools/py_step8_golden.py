#!/usr/bin/env python3
"""Step 8 golden：densify / prune / 参数与 Adam 状态迁移。

做法：直接实例化**真实的** `DensifyController` + 真实优化器，喂入合成的
统计量，然后调用 `_densify_and_prune`。之所以不用真训练，是因为
我们需要「确定的」clone/split/prune 触发组合，才能逐项比对。

导出：
  输入  /tmp/py8_in_<name>.bin    accum / denom / maxr / dden
        /tmp/py8_adam_<name>.bin  Adam 一阶/二阶矩的预置值
        /tmp/py8_noise.bin        split 用的单位正态噪声（(2n,3)）
        /tmp/py8_meta.json        配置、camera_extent、阈值
  输出  /tmp/py8_out_<name>.bin   最终参数
        /tmp/py8_nadam_<name>.bin 最终 Adam 矩
        /tmp/py8_plan.json        clone/split/keep 下标

用法：
    python cpp/tools/py_step8_golden.py [export_dir] [--skip-prune]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from xray_gs.config import DensifyConfig  # noqa: E402
from xray_gs.core import densify as densify_mod  # noqa: E402
from xray_gs.core.densify import DensifyController  # noqa: E402
from xray_gs.core.gaussians import (  # noqa: E402
    DENSITY, MEAN, ROTATION, SCALE, XrayGaussians,
)

OUT = "/tmp"


def load_export(d: str):
    """按 model.json 的偏移表读 tensors.bin 里的高斯张量。"""
    J = json.load(open(os.path.join(d, "model.json")))
    meta = J["tensors_bin"]["tensors"]
    raw = np.fromfile(os.path.join(d, "tensors.bin"), dtype=np.float32)
    out = {}
    for key in ("gaussians.means", "gaussians.density",
                "gaussians.scales", "gaussians.rotations"):
        info = meta[key]
        off = info["offset"] // 4
        cnt = int(np.prod(info["shape"]))
        out[key.split(".")[-1]] = raw[off:off + cnt].reshape(info["shape"]).copy()
    return J, out


def camera_extent(J) -> float:
    """与 trainer.py 一致：max(|center - mean|) * 1.1。"""
    cc = torch.tensor([c["camera_center"] for c in J["cameras"]], dtype=torch.float32)
    return float((cc - cc.mean(dim=0)).norm(dim=-1).max()) * 1.1


class FakeRecorder:
    """模拟 DeformsMARecorder 的增删，保证 d_density 与高斯行同步。"""

    def __init__(self, dd: torch.Tensor):
        self.dd = dd

    def setup(self, n, device):
        self.dd = torch.zeros(n, 1, device=device)

    def get_deforms_mean(self):
        return {"d_density": self.dd}

    def clone_deforms_by_mask(self, mask, repeats: int = 1):
        self.dd = torch.cat([self.dd, self.dd[mask].repeat(repeats, 1)], dim=0)

    def filter_deforms_by_mask(self, keep):
        self.dd = self.dd[keep]


def build_optimizers(gaussians: XrayGaussians, extent: float, max_steps: int):
    """与 trainer._build_optimizers 的高斯部分完全一致。"""
    import math
    from torch.optim import Adam
    from torch.optim.lr_scheduler import LambdaLR

    means_lr, means_final = 1e-5, 1.6e-6 * extent
    opt_means = Adam([{"params": [gaussians.gaussians[MEAN]], "name": MEAN}],
                     lr=means_lr, eps=1e-15)
    sch = LambdaLR(opt_means, lr_lambda=lambda s: math.exp(
        math.log(means_lr) * (1 - min(s / max_steps, 1))
        + math.log(means_final) * min(s / max_steps, 1)) / means_lr)
    rest = [
        {"params": [gaussians.gaussians[DENSITY]], "name": DENSITY, "lr": 0.02},
        {"params": [gaussians.gaussians[SCALE]], "name": SCALE, "lr": 0.005},
        {"params": [gaussians.gaussians[ROTATION]], "name": ROTATION, "lr": 0.001},
    ]
    opt_rest = Adam(rest, lr=0.0, eps=1e-15)
    return [opt_means, opt_rest], [sch]


def dump(path: str, arr) -> None:
    np.ascontiguousarray(arr, dtype=np.float32).tofile(path)


def main() -> int:
    export = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") \
        else "/tmp/cpp_export"
    skip_prune = "--skip-prune" in sys.argv

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda"

    J, g = load_export(export)
    n = g["means"].shape[0]
    extent = camera_extent(J)
    print(f"n={n}  camera_extent={extent:.4f}")

    # ---- 合成统计量（必须让 clone/split/prune 三者都触发）----
    rng = np.random.default_rng(12345)
    # 梯度累积：大部分很小，少数接近 1
    accum = (rng.random((n, 1)).astype(np.float32) ** 8) * 0.5
    denom = np.ones((n, 1), dtype=np.float32)
    # 制造一些 denom=0 的行（会走 clamp_min(1e-8) 分支）
    denom[rng.random(n) < 0.05] = 0.0
    # 部分行多计几次
    denom[rng.random(n) < 0.1] = 3.0
    maxr = (rng.random(n).astype(np.float32) * 30.0)
    # 有效密度里的 d_density 项（stage2 才会有非零，这里给小的正值）
    dden = (rng.random((n, 1)).astype(np.float32) * 2e-4)

    # ---- 高斯 ----
    gauss = XrayGaussians().to(device)
    gauss.set_properties({
        MEAN: torch.tensor(g["means"], device=device),
        DENSITY: torch.tensor(g["density"], device=device),
        SCALE: torch.tensor(g["scales"], device=device),
        ROTATION: torch.tensor(g["rotations"], device=device),
    })
    gauss.deforms_recorder = FakeRecorder(torch.tensor(dden, device=device))

    opts, _scheds = build_optimizers(gauss, extent, 20000)

    # ---- 预置 Adam 矩（保证"非零状态迁移"被真正验证）----
    adam_in = {}
    for opt in opts:
        for grp in opt.param_groups:
            name = grp["name"]
            p = grp["params"][0]
            m = (rng.random(tuple(p.shape)).astype(np.float32) * 1e-3)
            v = (rng.random(tuple(p.shape)).astype(np.float32) * 1e-6 + 1e-9)
            st = opt.state[p]
            st["step"] = torch.tensor(100.0)
            st["exp_avg"] = torch.tensor(m, device=device)
            st["exp_avg_sq"] = torch.tensor(v, device=device)
            adam_in[name] = (m.ravel(), v.ravel())

    # ---- 噪声：split 用固定噪声，保证可逐位比对 ----
    noise_full = rng.standard_normal((2 * n, 3)).astype(np.float32)
    calls = {"i": 0}

    def fake_normal(mean=None, std=None, **kw):
        std_t = std
        rows = std_t.shape[0]
        blk = torch.tensor(noise_full[calls["i"]:calls["i"] + rows], device=device)
        calls["i"] += rows
        return std_t * blk

    densify_mod.torch.normal = fake_normal

    # ---- 钩子：记录 clone/split/prune 的实际决策 ----
    orig_cat = densify_mod._cat_and_sync
    orig_prune = DensifyController._prune_points
    cat_log, prune_log = [], []

    def patched_cat(ext, gaussians, optimizers):
        cat_log.append({k: int(v.shape[0]) for k, v in ext.items()})
        return orig_cat(ext, gaussians, optimizers)

    def patched_prune(self, mask, gaussians, optimizers):
        prune_log.append(mask.detach().cpu().numpy().ravel())
        return orig_prune(self, mask, gaussians, optimizers)

    densify_mod._cat_and_sync = patched_cat
    DensifyController._prune_points = patched_prune

    # ---- 配置 ----
    # 激活后的 max-scale 中位数 ≈ 4.4mm，camera_extent ≈ 1049mm；
    # 取 percent_dense 使阈值落在中位数上，clone/split 才能各占一半。
    # density 集中在 1.386e-3~1.446e-3，cull 阈值取 1.40e-3 产生约 15% 的 prune。
    cfg = DensifyConfig()
    cfg.grad_percentile = 0.90
    cfg.percent_dense = 4.0 / extent
    cfg.cull_density_threshold = 1.40e-3
    cfg.enable_reset = False

    ctrl = DensifyController(cfg)
    ctrl.setup(n, device, extent)
    ctrl.xyz_gradient_accum = torch.tensor(accum, device=device)
    ctrl.denom = torch.tensor(denom, device=device)
    ctrl.max_radii2D = torch.tensor(maxr, device=device)

    n_before = gauss.n_gaussians
    info = ctrl._densify_and_prune(None if skip_prune else 25, gauss, opts)
    n_after = gauss.n_gaussians
    print(f"densify: {n_before} -> {n_after}  info={info}")

    # ---- 导出 plan ----
    n_clone = int(cat_log[0]["means"]) if cat_log else 0
    n_split_new = int(cat_log[1]["means"]) if len(cat_log) > 1 else 0
    n_split = n_split_new // 2
    # 密度 prune 去掉的行数 = （clone+split 后） - n_after
    n_prune = int(n_before + n_clone + n_split_new - n_split - n_after)

    # 独立复算 clone/split 下标（用于日志与调试；裁决靠最终数组比对）
    grads_np = (accum / np.maximum(denom, 1e-8))[:, 0]
    grads_np[~np.isfinite(grads_np)] = np.nan
    gn = np.abs(grads_np)
    thr = float(info.get("grad_threshold", 0.0))
    raw_s = torch.tensor(g["scales"], dtype=torch.float64)
    act_s = torch.nn.functional.softplus(raw_s, threshold=10.0)
    max_s = act_s.max(dim=1).values.numpy()
    scale_thr = cfg.percent_dense * extent
    sel = gn >= thr
    clone_idx = np.where(sel & (max_s <= scale_thr))[0]
    split_idx = np.where(sel & (max_s > scale_thr))[0]

    plan = {
        "n_before": int(n_before),
        "n_after": int(n_after),
        "grad_threshold": thr,
        "n_noise_used": int(calls["i"]),
        "camera_extent": float(extent),
        "cat_sizes": cat_log,
        "n_clone": n_clone,
        "n_split": n_split,
        "n_split_new": n_split_new,
        "n_prune": n_prune,
        "clone_idx": clone_idx.astype(np.int64).tolist(),
        "split_idx": split_idx.astype(np.int64).tolist(),
        "cfg": {
            "grad_percentile": cfg.grad_percentile,
            "percent_dense": cfg.percent_dense,
            "cull_density_threshold": cfg.cull_density_threshold,
            "max_screen": 0 if skip_prune else 25,
        },
    }
    json.dump(plan, open(f"{OUT}/py8_plan.json", "w"))
    print(f"clone={n_clone}  split={n_split}  prune={n_prune}")
    assert n_clone > 0, "clone 没有触发，测试无效"
    assert n_split > 0, "split 没有触发，测试无效"
    assert n_prune > 0, "prune 没有触发，测试无效"

    # ---- 输入 ----
    dump(f"{OUT}/py8_in_accum.bin", accum)
    dump(f"{OUT}/py8_in_denom.bin", denom)
    dump(f"{OUT}/py8_in_maxr.bin", maxr)
    dump(f"{OUT}/py8_in_dden.bin", dden)
    dump(f"{OUT}/py8_noise.bin", noise_full)
    for name, (m, v) in adam_in.items():
        dump(f"{OUT}/py8_adam_m_{name}.bin", m)
        dump(f"{OUT}/py8_adam_v_{name}.bin", v)

    # ---- 输出：参数 + Adam 矩 ----
    for key in (MEAN, DENSITY, SCALE, ROTATION):
        dump(f"{OUT}/py8_out_{key}.bin", gauss.gaussians[key].detach().cpu().numpy())
    for opt in opts:
        for grp in opt.param_groups:
            name = grp["name"]
            p = grp["params"][0]
            st = opt.state[p]
            dump(f"{OUT}/py8_nadam_m_{name}.bin", st["exp_avg"].detach().cpu().numpy())
            dump(f"{OUT}/py8_nadam_v_{name}.bin",
                 st["exp_avg_sq"].detach().cpu().numpy())

    print(f"已写出 /tmp/py8_*  （n_after={n_after}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
