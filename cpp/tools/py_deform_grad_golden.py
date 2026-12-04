"""生成 verify_deform_bwd 的梯度 golden（PyTorch autograd）。

用法（工程根目录）:
    ./.pixi/envs/default/bin/python cpp/tools/py_deform_grad_golden.py
    然后在 cpp/ 下跑 ./build/verify_deform_bwd /tmp/cpp_export

先跑一次 verify_deform_bwd 以生成 /tmp/cpp_hx.bin 与 /tmp/cpp_hw.bin
（两端使用完全相同的输入点与损失权重）。

为什么不用有限差分：hashgrid 的 max_resolution=2048（最细体素 0.15mm），
再加 tanh 饱和区，中心差分在 h=0.02~2.0 都会产生 >50% 误差，不可靠。
"""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from xray_gs.config import load_config  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402

CONFIG = "configs/xray_gs/stage1.yaml"
CKPT = "/tmp/xray_gs_stage1_full/checkpoints/step=20000.ckpt"
TIME = 0.5


def main() -> None:
    cfg = load_config(CONFIG)
    cfg.init_from = CKPT
    tr = Trainer(cfg)
    dev = tr.device

    hx = np.fromfile("/tmp/cpp_hx.bin", dtype=np.float32)
    hw = np.fromfile("/tmp/cpp_hw.bin", dtype=np.float32)
    n = hx.size // 3

    xyz = torch.from_numpy(hx.reshape(n, 3).copy()).to(dev).requires_grad_(True)
    t = torch.full((n, 1), TIME, device=dev)
    ph = torch.zeros((n, 1), device=dev)
    W = torch.from_numpy(hw.reshape(n, 3)).to(dev)

    for name, ch in (("d_xyz", 3), ("d_scaling", 3), ("d_rotation", 4),
                     ("d_density", 1)):
        xyz.grad = None
        d = tr.deform(xyz, t, ph)
        v = getattr(d, name)
        if not v.requires_grad:      # enable_flow=False 时 d_density 是常量
            np.zeros((n, 3), dtype=np.float32).tofile(f"/tmp/py_g_{name}.bin")
            print(f"{name:10s} 常量输出 -> 梯度 0")
            continue
        wo = W[:, torch.arange(ch) % 3]
        (v * wo).sum().backward()
        np.ascontiguousarray(xyz.grad.cpu().numpy(),
                             dtype=np.float32).tofile(f"/tmp/py_g_{name}.bin")
        print(f"{name:10s} golden 写出")


if __name__ == "__main__":
    main()
