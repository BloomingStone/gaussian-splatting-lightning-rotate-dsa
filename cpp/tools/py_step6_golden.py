"""生成 verify_step6 的端到端梯度 golden（PyTorch autograd）。

用法（工程根目录）:
    ./.pixi/envs/default/bin/python cpp/tools/py_step6_golden.py add|mult

注意 xray_gs 的 renderer 用 xray_gaussian_rasterization_voxelization（无源码），
本工程 C++ 用 fact-gs（MIT，已验证渲染 PSNR 66 dB / 体素 relL2 1.7e-5 等价）。
两端损失都取 L = Σ w·log_i（未过 exp/clamp），因此梯度可直接对比。
"""
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from xray_gs.config import load_config  # noqa: E402
from xray_gs.core.deform import apply_deform  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402
from xray_gaussian_rasterization_voxelization import (  # noqa: E402
    GaussianRasterizationSettings, GaussianRasterizer)

TAG = sys.argv[1] if len(sys.argv) > 1 else "add"
MULT = TAG == "mult"
D = "/tmp/cpp_export"


def load_pkg():
    j = json.load(open(f"{D}/model.json"))
    buf = np.fromfile(f"{D}/tensors.bin", dtype=np.float32)
    def get(name):
        m = j["tensors_bin"]["tensors"][name]
        n = int(np.prod(m["shape"])) if m["shape"] else 1
        off = m["offset"] // 4
        return torch.from_numpy(buf[off:off + n].reshape(m["shape"]).copy())
    return j, get


def main() -> None:
    j, get = load_pkg()
    n = j["gaussians"]["n"]
    gt = j["gaussians"]["tensors"]

    cfg = load_config("configs/xray_gs/stage1.yaml")
    cfg.init_from = "/tmp/xray_gs_stage1_full/checkpoints/step=20000.ckpt"
    tr = Trainer(cfg)
    dev = tr.device
    t_val = float(j["eval"]["time"])
    ph_val = float(j["eval"]["phase"])

    means = get(gt["means"]).to(dev).requires_grad_(True)
    scales = get(gt["scales"]).to(dev).requires_grad_(True)
    rots = get(gt["rotations"]).to(dev).requires_grad_(True)
    dens = get(gt["density"]).to(dev).requires_grad_(True)

    xyz = means.detach().clone().requires_grad_(True)
    tv = torch.full((n, 1), t_val, device=dev)
    pv = torch.full((n, 1), ph_val, device=dev)
    # 单趟反传：means/scales/rots/dens 与 d_* 全部作为叶子，保证 golden 自洽
    d = tr.deform(xyz, tv, pv)
    dz = d.d_xyz.detach().clone().requires_grad_(True)
    dsc = d.d_scaling.detach().clone().requires_grad_(True)
    drot = d.d_rotation.detach().clone().requires_grad_(True)
    if MULT:
        # 与 C++ 一致：stage1 的 d_density 恒为 0，乘法分支需显式置 1
        dden = torch.ones_like(d.d_density).requires_grad_(True)
    else:
        dden = d.d_density.detach().clone().requires_grad_(True)

    class _D:
        pass
    fake = _D(); fake.d_xyz = dz; fake.d_scaling = dsc
    fake.d_rotation = drot; fake.d_density = dden
    nx, ns, nr, nd = apply_deform(means, scales, rots, dens, fake, MULT)

    cam = j["cameras"][0]
    st = GaussianRasterizationSettings(
        image_height=int(cam["height"]), image_width=int(cam["width"]),
        tanfovx=math.tan(2 * math.atan(cam["width"] * 0.5 / cam["fx"]) * 0.5),
        tanfovy=math.tan(2 * math.atan(cam["height"] * 0.5 / cam["fy"]) * 0.5),
        scale_modifier=1.0,
        viewmatrix=torch.tensor(cam["world_to_camera"], dtype=torch.float32, device=dev),
        projmatrix=torch.tensor(cam["full_projection"], dtype=torch.float32, device=dev),
        campos=torch.tensor(cam["camera_center"], dtype=torch.float32, device=dev),
        prefiltered=False, mode=1, debug=False)
    m2d = torch.zeros_like(nx, dtype=nx.dtype, requires_grad=True, device=dev) + 0
    log_i, _ = GaussianRasterizer(st)(means3D=nx, means2D=m2d, opacities=nd,
                                      scales=ns, rotations=nr)

    dL = np.fromfile("/tmp/py6_dL.bin", dtype=np.float32).reshape(log_i.shape)
    (log_i * torch.from_numpy(dL).to(dev)).sum().backward()

    pairs = (("d_means", means.grad), ("d_scales", scales.grad),
             ("d_rot", rots.grad), ("d_density", dens.grad),
             ("d_dxyz", dz.grad), ("d_dscaling", dsc.grad),
             ("d_drot", drot.grad), ("d_ddensity", dden.grad),
             ("d_xyz", xyz.grad))
    for k, v in pairs:
        if v is not None:
            np.ascontiguousarray(v.cpu().numpy(), dtype=np.float32).tofile(
                f"/tmp/py6_{TAG}_{k}.bin")
    print(f"[{TAG}] golden 写出完成")


if __name__ == "__main__":
    main()
