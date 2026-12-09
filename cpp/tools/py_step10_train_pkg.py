#!/usr/bin/env python3
"""Step 10：导出「可训练包」并用 PyTorch 跑同样步数，产出对齐基准。

导出到 <out>：
  train.json    相机全量字段 + 配置快照 + 调度参数
  gt.bin        N 张 GT 投影（单通道 float32，按训练顺序）
  order.bin     N 个相机下标（训练顺序，直接回放，避免复现 torch 的 shuffle）
  init_gauss.bin 初始高斯 raw 参数（means/scales/rotations/density）
  py_loss.bin   PyTorch 每步的 total / gray / ssim（N×3 float32）

可通过 --no-depth 关闭深度正则，通过 --keep-ast 保留自适应时间抖动。

用法：
    python cpp/tools/py_step10_train_pkg.py \
        --config configs/xray_gs/stage1.yaml --steps 800 --out /tmp/cpp_train
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from xray_gs.config import load_config  # noqa: E402
from xray_gs.data.cloud import random_point_cloud  # noqa: E402
from xray_gs.data.meta import load_meta  # noqa: E402
import xray_gs.trainer as trainer_mod  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402


def cam_to_json(c) -> dict:
    return {
        "idx": int(getattr(c, "idx", c.idx)) if hasattr(c, "idx") else None,
        "R": [float(x) for x in c.R.reshape(-1)],
        "T": [float(x) for x in c.T.reshape(-1)],
        "fx": float(c.fx),
        "fy": float(c.fy),
        "cx": float(c.cx),
        "cy": float(c.cy),
        "width": float(c.width),
        "height": float(c.height),
        "znear": float(getattr(c, "znear", 0.01)),
        "zfar": float(getattr(c, "zfar", 1e5)),
        "time": float(c.time.item() if hasattr(c.time, "item") else c.time),
        "phase": float(c.phase.item() if hasattr(c.phase, "item") else c.phase),
        "world_to_camera": [float(x) for x in c.world_to_camera.reshape(-1)],
        "full_projection": [float(x) for x in c.full_projection.reshape(-1)],
        "camera_center": [float(x) for x in c.camera_center.reshape(-1)],
    }


def _inv_softplus(y: np.ndarray) -> np.ndarray:
    """Softplus(threshold=10) 的反函数。"""
    return np.log(np.expm1(y.astype(np.float64))).astype(np.float32)


def load_gaussians_from_pkg(dirpath: str) -> dict:
    """从模型包读高斯并转成 raw 参数（与 GaussianStore 的激活约定互逆）。

    包里存的是**激活后**的值：``scales=Softplus(raw)``、
    ``density=MU_WATER*Softplus(raw)``、``rotations=normalize(raw)``。
    normalize 是幂等的，所以旋转直接用归一化后的四元数当 raw 即可。
    """
    from xray_gs.core.gaussians import MU_WATER

    with open(os.path.join(dirpath, "model.json")) as f:
        J = json.load(f)
    tb = J["tensors_bin"]["tensors"]
    bin_ = np.fromfile(os.path.join(dirpath, J["tensors_bin"]["file"]),
                       dtype=np.float32)

    def get(name: str) -> np.ndarray:
        meta = tb[name]
        off = meta["offset"] // 4
        cnt = meta["nbytes"] // 4
        return bin_[off:off + cnt].reshape(meta["shape"])

    out = {
        "means": get("gaussians.means").astype(np.float32),
        "scales": _inv_softplus(get("gaussians.scales")),
        "rotations": get("gaussians.rotations").astype(np.float32),
        "density": _inv_softplus(get("gaussians.density") / MU_WATER).reshape(-1, 1),
    }
    return out


def merge_tensor_values(src_dir: str, dst_dir: str) -> int:
    """把 src 包里同名张量的**数值**搬进 dst 包（保留 dst 的 model.json）。

    只处理两边都有且 ``nbytes`` 一致的名字；返回迁移个数。
    """
    def load(d):
        with open(os.path.join(d, "model.json")) as f:
            J = json.load(f)
        b = np.fromfile(os.path.join(d, J["tensors_bin"]["file"]), dtype=np.float32)
        return J, J["tensors_bin"]["tensors"], b

    _, s_tb, s_bin = load(src_dir)
    d_json, d_tb, d_bin = load(dst_dir)

    n = 0
    for name, dm in d_tb.items():
        sm = s_tb.get(name)
        if sm is None or sm["nbytes"] != dm["nbytes"]:
            continue
        do, dc = dm["offset"] // 4, dm["nbytes"] // 4
        so = sm["offset"] // 4
        d_bin[do:do + dc] = s_bin[so:so + dc]
        n += 1
    d_bin.tofile(os.path.join(dst_dir, d_json["tensors_bin"]["file"]))
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/xray_gs/stage1.yaml")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--out", default="/tmp/cpp_train")
    ap.add_argument("--no-depth", action="store_true", help="关掉 depth 正则")
    ap.add_argument("--no-train", action="store_true",
                    help="只导出训练包，不跑 python 训练（C++ 侧会自行生成 "
                         "depth_conc 采样与 AST 噪声）")
    ap.add_argument("--keep-ast", action="store_true", help="保留 AST 抖动")
    ap.add_argument("--reference-volume", metavar="DATA_DIR",
                    help="从指定数据目录取初始高斯采样范围及体素导出网格")
    ap.add_argument("--init-from", default=None,
                    help="从 pytorch checkpoint 续训（推荐：这样两边从同一个非平凡状态"
                         "出发，densify 也能真实触发）")
    ap.add_argument("--weights-dir", default=None,
                    help="提供 model.json + tensors.bin（初始形变场权重）的目录。"
                         "给了就直接用这俩文件，否则 --no-train 时导出现场随机初始化的"
                         "形变场")
    ap.add_argument("--gaussians-from", default=None, metavar="DIR",
                    help="从模型包取初始高斯（means/density/scales/rotations），"
                         "自动反激活成 raw 参数。stage2 用它接 stage1 的结果")
    ap.add_argument("--deform-init", default=None, metavar="DIR",
                    help="model.json 按**当前配置**生成（这样才能带上 stage2 的 "
                         "enable_flow / flow_gate.bias），只把同名张量的**数值**"
                         "从 DIR 里的 tensors.bin 拷过来")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.config)
    cfg.max_steps = args.steps
    if args.no_depth:
        cfg.loss.w_depth_conc = 0.0
        cfg.loss.w_depth_scale = 0.0
    if not args.keep_ast:
        cfg.deform_opt.enable_ast = False
    cfg.val_every = 0
    cfg.log_every = 10 ** 9
    cfg.save_iterations = []
    if args.init_from:
        cfg.init_from = args.init_from

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    reference = None
    initial_points = None
    if args.reference_volume:
        if cfg.init_from or args.gaussians_from:
            ap.error("--reference-volume requires fresh Gaussian initialization")
        reference = load_meta(args.reference_volume, label_3d_name=None)
        initial_points = random_point_cloud(reference, cfg.data.num_points, seed=0)
    tr = Trainer(cfg, initial_points=initial_points)
    if reference is not None:
        tr.meta.volume_size = reference.volume_size
        tr.meta.centering_affine_dict[tr.meta.coronary_type] = reference.centering_affine
    n = tr.gaussians.n_gaussians
    print(f"n_gauss={n}  max_steps={cfg.max_steps}  "
          f"flow={cfg.deform.enable_flow}  mult={cfg.deform.flow_multiplicative}")

    # ---- 初始高斯（训练前）----
    if args.gaussians_from:
        init = load_gaussians_from_pkg(args.gaussians_from)
        n = int(init["means"].shape[0])
        print(f"初始高斯取自 {args.gaussians_from}  n={n}")
    else:
        init = {}
        for k in ("means", "density", "scales", "rotations"):
            init[k] = tr.gaussians.gaussians[k].detach().cpu().numpy().astype(np.float32)
    for k, v in init.items():
        v.tofile(os.path.join(args.out, f"init_{k}.bin"))

    # ---- 形变场初始权重（C++ Deform 需要 model.json + tensors.bin）----
    if args.weights_dir:
        import shutil
        for fn in ("model.json", "tensors.bin"):
            src = os.path.join(args.weights_dir, fn)
            if not os.path.exists(src):
                raise SystemExit(f"缺 {src}（用 --weights-dir 指定）")
            shutil.copyfile(src, os.path.join(args.out, fn))
        print(f"形变场权重取自 {args.weights_dir}")
    elif args.deform_init:
        # json 必须是**当前配置**生成的：stage1 的包里 enable_flow=false、
        # 也没有 flow_gate.bias，直接拷过去 C++ 建不出 flow 分支。
        from xray_gs.export_model import export_model
        export_model(tr, args.out, with_golden=False)
        cnt = merge_tensor_values(args.deform_init, args.out)
        print(f"model.json 按当前配置生成；{cnt} 个形变张量数值取自 "
              f"{args.deform_init}")
    elif args.no_train:
        # 直接从当前 Trainer（未训练 = 随机初始化的形变场）导出
        from xray_gs.export_model import export_model
        export_model(tr, args.out, with_golden=False)
        print("已从随机初始化的 deform 导出 model.json / tensors.bin")
    else:
        raise SystemExit("要么给 --no-train（随机初始化），要么给 --weights-dir")

    # ---- 训练集相机 + 名称→下标 ----
    train_set = tr.train_loader.dataset
    names = train_set.image_names
    name2idx = {nm: i for i, nm in enumerate(names)}
    cams = [cam_to_json(c) for c in train_set.cameras]
    H = int(cams[0]["height"])
    W = int(cams[0]["width"])

    # ---- depth_conc 采样下标：**记录** python 实际使用的下标（C++ 回放）----
    # 不能用「预生成再投喂」的方式：prune 后 n 会变小，python 每步用当前的 n
    # 重新 randperm，所以必须在运行时把真正用到的下标记下来。
    import xray_gs.losses.image_loss as _il
    _orig_randperm = _il.torch.randperm
    _rec_perms: list[np.ndarray] = []

    def _perm_record(nn, **kw):
        out = _orig_randperm(nn, **kw)
        if kw.get("device") is not None:
            _rec_perms.append(
                out[:cfg.loss.depth_conc_sample].detach().cpu().numpy().astype(np.int32))
        return out

    _il.torch.randperm = _perm_record

    # ---- AST 的时间抖动标量：记录 python 实际用的 randn（C++ 回放）----
    _rec_ast: list[float] = []
    if cfg.deform_opt.enable_ast:
        _orig_randn = trainer_mod.torch.randn

        def _randn_record(*aa, **kk):
            out = _orig_randn(*aa, **kk)
            _rec_ast.append(float(out.reshape(-1)[0]))
            return out

        trainer_mod.torch.randn = _randn_record

    # ---- 逐步骤训练并记录 ----
    losses = np.zeros((cfg.max_steps, 3), dtype=np.float32)
    order = np.zeros(cfg.max_steps, dtype=np.int32)
    # GT 按**相机**存（每个训练相机一张图），避免 max_steps 张图撑爆内存/磁盘
    gt_cams = np.empty((len(cams), H, W), dtype=np.float32)
    for i in range(len(cams)):
        gt_cams[i] = train_set[i].image.gt_image[0].numpy()
    if args.no_train:
        # 保留 DataLoader 的随机顺序，只遍历索引。训练监督沿用共享加载器的灰度。
        batches = torch.utils.data.DataLoader(range(len(cams)), batch_size=None,
                                             shuffle=True, generator=tr.train_loader.generator)
    else:
        batches = tr.train_loader

    orig_compute = trainer_mod.compute_loss

    def patched(pred, gt_img, *a, **kw):
        loss, metrics = orig_compute(pred, gt_img, *a, **kw)
        cur = {
            "loss": float(loss.detach()),
            "gray": float(metrics["gray_loss"].detach()),
            "ssim": float(metrics["ssim_loss"].detach()),
        }
        holder["cur"] = cur
        return loss, metrics

    holder: dict = {"cur": None}
    trainer_mod.compute_loss = patched

    ramp_steps = 2000
    warm_up = cfg.deform_opt.warm_up
    step = 0
    while step < cfg.max_steps:
        for item in batches:
            if step >= cfg.max_steps:
                break
            step += 1
            i = int(item) if args.no_train else name2idx[item.image.image_name]
            order[step - 1] = i
            tr.global_step = step
            if not args.no_train:
                tr._train_step(step, item, cfg.deform_opt.enable_ast, ramp_steps,
                               warm_up)
            c = holder["cur"] or {"loss": 0.0, "gray": 0.0, "ssim": 0.0}
            losses[step - 1] = (c["loss"], c["gray"], c["ssim"])
            if not args.no_train and (step % 100 == 0 or step == 1):
                print(f"  [{step}] loss={c['loss']:.6f} gray={c['gray']:.6f} "
                      f"ssim={c['ssim']:.6f} n_gauss={tr.gaussians.n_gaussians}",
                      flush=True)

    trainer_mod.compute_loss = orig_compute

    gt_cams.tofile(os.path.join(args.out, "gt_cams.bin"))
    _il.torch.randperm = _orig_randperm
    if cfg.deform_opt.enable_ast:
        trainer_mod.torch.randn = _orig_randn
    ast_np = np.zeros(cfg.max_steps, dtype=np.float32)
    ast_np[:len(_rec_ast)] = np.asarray(_rec_ast[:cfg.max_steps], dtype=np.float32)
    ast_path = Path(args.out) / "ast_noise.bin"
    if _rec_ast:
        ast_np.tofile(ast_path)
    else:
        ast_path.unlink(missing_ok=True)
    print(f"AST 抖动记录: {len(_rec_ast)} 步")
    dm_ = min(cfg.loss.depth_conc_sample, n)
    perms_np = np.zeros((cfg.max_steps, dm_), dtype=np.int32)
    for k, pm in enumerate(_rec_perms[:cfg.max_steps]):
        perms_np[k, :min(dm_, len(pm))] = pm[:dm_]
    print(f"depth_conc 采样记录: {len(_rec_perms)} 步 x {dm_}")
    perms_path = Path(args.out) / "depth_perms.bin"
    if not args.no_train and _rec_perms:
        perms_np.tofile(perms_path)
    else:
        perms_path.unlink(missing_ok=True)
    order.tofile(os.path.join(args.out, "order.bin"))
    losses.tofile(os.path.join(args.out, "py_loss.bin"))

    # ---- train.json ----
    J = {
        "format": "xray-gs-train/1",
        "n_steps": int(cfg.max_steps),
        "n_gauss_init": int(n),
        "train_set_length": len(tr.train_loader.dataset),
        "width": W,
        "height": H,
        "n_train_cams": len(cams),
        "flow_multiplicative": bool(cfg.deform.flow_multiplicative),
        "enable_flow": bool(cfg.deform.enable_flow),
        "camera_extent": float(tr.camera_extent),
        "prune_extent": float(tr.prune_extent),
        "smooth_term_max_steps": float(tr.smooth_term_max_steps),
        "ramp_steps": 2000,
        "warm_up": int(warm_up),
        "use_ast": bool(cfg.deform_opt.enable_ast),
        "freeze": sorted(cfg.resolve_freeze()),
        "loss": {
            "w_gray": cfg.loss.w_gray,
            "w_ssim": cfg.loss.w_ssim,
            "rgb_diff_loss": cfg.loss.rgb_diff_loss,
            "w_d_density": cfg.loss.w_d_density,
            "w_flow_gate": cfg.loss.w_flow_gate,
            "w_flow_spatial_smooth": cfg.loss.w_flow_spatial_smooth,
            "w_flow_temporal_smooth": cfg.loss.w_flow_temporal_smooth,
            "w_depth_conc": cfg.loss.w_depth_conc,
            "w_depth_scale": cfg.loss.w_depth_scale,
        },
        "depth": {
            "w_conc": cfg.loss.w_depth_conc,
            "w_scale": cfg.loss.w_depth_scale,
            "scale_tau": cfg.loss.depth_scale_tau,
            "conc_sample": cfg.loss.depth_conc_sample,
            "conc_k": cfg.loss.depth_conc_k,
            "conc_clamp": cfg.loss.depth_conc_clamp,
            "conc_ramp_steps": cfg.loss.depth_conc_ramp_steps,
        },
        "gaussian_opt": {
            "means_lr_init": cfg.gaussian_opt.means_lr_init,
            "means_lr_final": cfg.gaussian_opt.means_lr_final,
            "density_lr": cfg.gaussian_opt.density_lr,
            "scales_lr": cfg.gaussian_opt.scales_lr,
            "rotations_lr": cfg.gaussian_opt.rotations_lr,
            "spatial_lr_scale": cfg.gaussian_opt.spatial_lr_scale,
        },
        "deform_opt": {
            "lr": cfg.deform_opt.lr,
            "flow_lr": cfg.deform_opt.flow_lr,
            "lr_final_factor": cfg.deform_opt.lr_final_factor,
            "eps": cfg.deform_opt.eps,
            "warm_up": cfg.deform_opt.warm_up,
        },
        "densify": {
            "enable": cfg.densify.enable,
            "interval": cfg.densify.interval,
            "densify_from_iter": cfg.densify.densify_from_iter,
            "densify_until_frac": cfg.densify.densify_until_frac,
            "grad_percentile": cfg.densify.grad_percentile,
            "cull_density_threshold": cfg.densify.cull_density_threshold,
            "percent_dense": cfg.densify.percent_dense,
            "max_n_gaussians": cfg.densify.max_n_gaussians,
            "enable_reset": cfg.densify.enable_reset,
            "reset_interval": cfg.densify.reset_interval,
            "reset_density_min": cfg.densify.reset_density_min,
            "reset_density_scale": cfg.densify.reset_density_scale,
        },
        "cameras": cams,
    }
    with open(os.path.join(args.out, "train.json"), "w") as f:
        json.dump(J, f)

    print(f"已写出 {args.out}/  steps={cfg.max_steps}  final_loss={losses[-1,0]:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
