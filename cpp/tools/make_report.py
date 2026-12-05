#!/usr/bin/env python3
"""把 C++ 的输出整理成一眼能看的 PNG 报告。

生成三样东西（都写到 ``--out``）：

1. ``grid_render_vs_gt.png``  —— 渲染 vs GT 的对照拼图（可选，需要 ``--gt-bin``）
2. ``grid_render.png``        —— 只看渲染的拼图
3. ``mip_axial.png`` / ``mip_coronal.png`` / ``mip_sagittal.png`` —— 3D 体积的 MIP

用法：

    python tools/make_report.py \
        --render-dir outputs/cpp_xray_gs_stage1/render \
        --volume     outputs/cpp_xray_gs_stage1/volume/density_t0.500_p0.000.nii.gz \
        --gt-bin     /tmp/cpp_full/gt_cams.bin --cam-offset 40 \
        --out        outputs/cpp_xray_gs_stage1

``--cam-offset`` 是 ``train_idx = model_idx - offset`` 的偏移。``model.json`` 的
``cameras`` 是全部相机（含 eval），``train.json`` 只有训练相机且顺序不同，
实测 offset = 40 —— 不给 offset 时会自动按 ``camera_center`` 最近邻推算。
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np

PATCH = re.compile(r"render_cam(\d+)_t([\d.]+)_p([\d.]+)\.pgm$")


def read_pgm(path: str) -> np.ndarray:
    """读 P5 PGM（跳过可能存在的 # 注释行）。"""
    with open(path, "rb") as f:
        if f.readline().strip() != b"P5":
            raise ValueError(f"{path} 不是 P5 PGM")
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        f.readline()  # maxval
        off = f.tell()
        data = f.read()
    return np.frombuffer(data, dtype=np.uint8).reshape(h, w)


def norm8(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=np.uint8)
    return (255.0 * (x - lo) / (hi - lo)).astype(np.uint8)


def mip(vol: np.ndarray, axis: int) -> np.ndarray:
    """沿 axis 做最大密度投影；vol 形状 (i, j, k)。"""
    return vol.max(axis=axis)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-dir", required=True)
    ap.add_argument("--volume", default="")
    ap.add_argument("--volume-strip", nargs="*", default=[],
                    help="多个时刻的体积（按顺序）；会额外生成\n"
                         "volume/mip_strip.png（行=三向 MIP，列=时刻）")
    ap.add_argument("--gt-bin", default="", help="训练包的 gt_cams.bin（float32, [N,H,W]）")
    ap.add_argument("--cam-offset", type=int, default=None,
                    help="train_idx = model_idx - offset；不给则按 GT 数量猜")
    ap.add_argument("--n-col", type=int, default=6)
    ap.add_argument("--n-row", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import imageio.v3 as iio

    files = {}
    for p in sorted(glob.glob(os.path.join(args.render_dir, "*.pgm"))):
        m = PATCH.search(os.path.basename(p))
        if m:
            files[int(m.group(1))] = p
    if not files:
        raise SystemExit(f"{args.render_dir} 里没有 render_cam*.pgm")
    ids = sorted(files)
    print(f"找到 {len(ids)} 张渲染图")

    need = args.n_col * args.n_row
    picks = [ids[int(round(i * (len(ids) - 1) / max(need - 1, 1)))] for i in range(need)]

    # ---- 渲染 vs GT 对照 ----
    if args.gt_bin and os.path.exists(args.gt_bin):
        gt = np.fromfile(args.gt_bin, dtype=np.float32)
        first = read_pgm(files[picks[0]])
        h, w = first.shape
        gt = gt.reshape(-1, h, w)
        offset = args.cam_offset
        if offset is None:
            offset = len(picks) and (picks[0] - 0)
            # model.json 相机 = 全部；GT 只有训练相机 → offset = 总数 - GT 数
            offset = (max(ids) + 1) - gt.shape[0]
        top, bot = [], []
        for cid in picks:
            ti = cid - offset
            r = read_pgm(files[cid]).astype(np.float64) / 255.0
            if 0 <= ti < gt.shape[0]:
                g = norm8(gt[ti]).astype(np.float64) / 255.0
                l1 = np.abs(r - g).mean()
                psnr = 10 * np.log10(1.0 / max(((r - g) ** 2).mean(), 1e-12))
                print(f"  cam {cid:3d} (train {ti:3d})  L1={l1:.5f}  PSNR(norm)={psnr:.2f} dB")
                top.append(norm8(gt[ti]))
            else:
                top.append(np.zeros((h, w), np.uint8))
            bot.append(read_pgm(files[cid]))
        cmp_img = np.vstack([np.hstack(top), np.hstack(bot)])
        path = os.path.join(args.out, "render", "grid_render_vs_gt.png")
        iio.imwrite(path, cmp_img)
        print(f"写出 {path}  （上=GT，下=渲染）")

    # ---- 只看渲染 ----
    rows = [np.hstack([read_pgm(files[c]) for c in picks[r * args.n_col:(r + 1) * args.n_col]])
            for r in range(args.n_row)]
    path = os.path.join(args.out, "render", "grid_render.png")
    iio.imwrite(path, np.vstack(rows))
    print(f"写出 {path}")

    # ---- 逐张 PGM -> PNG（PGM 这种格式大部分看图软件不认）----
    png_dir = os.path.join(args.render_dir, "png")
    os.makedirs(png_dir, exist_ok=True)
    for cid in ids:
        stem = os.path.splitext(os.path.basename(files[cid]))[0]
        iio.imwrite(os.path.join(png_dir, stem + ".png"), read_pgm(files[cid]))
    print(f"写出 {png_dir}/  ({len(ids)} 张 PNG)")

    # ---- 多时刻体积拼图（看 flow / 运动）----
    if args.volume_strip:
        import nibabel as nib

        vols = [np.asarray(nib.load(p).dataobj, dtype=np.float32)
                for p in args.volume_strip]
        rows = []
        for name, ax in (("axial", 2), ("coronal", 1), ("sagittal", 0)):
            rows.append(np.hstack([norm8(mip(v, ax)) for v in vols]))
        # 三个方向的 MIP 宽高不一样（512x512 / 512x224 / 512x224），右侧补黑
        wmax = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1])), constant_values=0)
                for r in rows]
        p = os.path.join(args.out, "volume", "mip_strip.png")
        iio.imwrite(p, np.vstack(rows))
        print(f"写出 {p}  （行=axial/coronal/sagittal，列={len(vols)} 个时刻）")
        for i in range(len(vols)):
            for j in range(i + 1, len(vols)):
                a, b = vols[i].ravel(), vols[j].ravel()
                print(f"  t#{i} vs t#{j}: relL2={np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-9):.4f} "
                      f"corr={np.corrcoef(a, b)[0,1]:.4f}")

    # ---- 3D MIP ----
    if not args.volume:
        return
    import nibabel as nib

    img = nib.load(args.volume)
    vol = np.asarray(img.dataobj, dtype=np.float32)  # (i, j, k)
    fg = vol > 0
    print(f"体积 {vol.shape}  min={vol.min():.4f} max={vol.max():.4f} "
          f"mean={vol.mean():.6f}  非零={fg.mean()*100:.2f}%")
    for name, ax in (("axial", 2), ("coronal", 1), ("sagittal", 0)):
        p = os.path.join(args.out, "volume", f"mip_{name}.png")
        iio.imwrite(p, norm8(mip(vol, ax)))
        print(f"写出 {p}")


if __name__ == "__main__":
    main()
