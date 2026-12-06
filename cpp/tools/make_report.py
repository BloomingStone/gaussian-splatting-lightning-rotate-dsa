#!/usr/bin/env python3
"""把 `xgs export` 的输出整理成一眼能看的 PNG 报告。

`xgs export` 已经直接写 PNG 了，所以这里只做「拼图」和「MIP」：

1. ``render/grid_render.png``        —— 渲染拼图
   - 每个相机只渲自己时刻 → 一行多列，不同相机
   - 有多个时刻           → 一行一个时刻，列是同一批相机
2. ``render/grid_render_vs_gt.png``  —— 上排 GT / 下排渲染
   （只在「每个相机各自时刻」时才有意义，因为 GT 是各相机自己时刻的图）
3. ``volume/mip_*.png``              —— 三个方向的最大密度投影
4. ``volume/mip_strip.png``          —— 行=三向 MIP，列=多个时刻（看 flow / 运动）

用法：

    python tools/make_report.py --out outputs/cpp_xray_gs_stage1 \
        [--render-dir <out>/render] [--volume <out>/volume/density_*.nii.gz] \
        [--gt-bin /tmp/cpp_full/gt_cams.bin]

`--volume` / `--volume-strip` 不给时会自动扫 ``<out>/volume/density_*.nii.gz``。
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

PATCH = re.compile(r"render_cam(\d+)_t([\d.]+)_p([\d.]+)\.png$")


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
    ap.add_argument("--out", required=True)
    ap.add_argument("--render-dir", default="", help="默认 <out>/render")
    ap.add_argument("--volume", default="", help="单张 MIP 用的体积（默认自动挑中间一个）")
    ap.add_argument("--volume-strip", nargs="*", default=[], help="多时刻体积")
    ap.add_argument("--gt-bin", default="", help="训练包的 gt_cams.bin（float32 [N,H,W]）")
    ap.add_argument("--cam-offset", type=int, default=None,
                    help="train_idx = model_idx - offset；默认按 GT 数推算")
    ap.add_argument("--n-col", type=int, default=6)
    args = ap.parse_args()

    import imageio.v3 as iio

    rdir = args.render_dir or os.path.join(args.out, "render")
    vdir = os.path.join(args.out, "volume")

    # ---------- 2D ----------
    groups: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(rdir, "*.png"))):
        m = PATCH.search(os.path.basename(p))
        if m:
            groups[(m.group(2), m.group(3))][int(m.group(1))] = p

    if groups:
        n_cams = max(max(g) for g in groups.values()) + 1
        tags = sorted(groups, key=lambda t: (float(t[0]), float(t[1])))
        per_cam = len(tags) >= n_cams
        print(f"2D: {sum(len(g) for g in groups.values())} 张 / "
              f"{len(tags)} 个时刻标签 / {n_cams} 个相机"
              f"  -> {'每相机各自时刻' if per_cam else '固定时刻'}")

        if per_cam:
            cams = sorted({c for g in groups.values() for c in g})
            picks = [groups[next(t for t in tags if c in groups[t])][c]
                     for c in cams]
        else:
            cams = sorted(set.intersection(*[set(g) for g in groups.values()]))
            picks = [groups[tags[0]][c] for c in cams]
        idx = [int(round(i * (len(picks) - 1) / max(args.n_col - 1, 1)))
               for i in range(args.n_col)]

        if per_cam:
            iio.imwrite(os.path.join(rdir, "grid_render.png"),
                        np.hstack([iio.imread(picks[i]) for i in idx]))
            print("写出 render/grid_render.png（一行多列，不同相机）")
        else:
            sub = [cams[i] for i in idx]
            rows = [np.hstack([iio.imread(groups[t][c]) for c in sub]) for t in tags]
            iio.imwrite(os.path.join(rdir, "grid_render.png"), np.vstack(rows))
            print(f"写出 render/grid_render.png（{len(tags)} 行=时刻 x "
                  f"{len(sub)} 列=相机）")

        if args.gt_bin and os.path.exists(args.gt_bin) and per_cam:
            first = iio.imread(picks[0])
            gt = np.fromfile(args.gt_bin, dtype=np.float32).reshape(-1, *first.shape)
            offset = args.cam_offset if args.cam_offset is not None else n_cams - gt.shape[0]
            top, bot = [], []
            for i in idx:
                cid = int(PATCH.search(os.path.basename(picks[i])).group(1))
                ti = cid - offset
                if 0 <= ti < gt.shape[0]:
                    r = iio.imread(picks[i]).astype(np.float64) / 255.0
                    g = norm8(gt[ti]).astype(np.float64) / 255.0
                    top.append(norm8(gt[ti]))
                    print(f"  cam {cid:3d}(train {ti:3d}) L1={np.abs(r-g).mean():.5f}"
                          f"  PSNR(norm)={10*np.log10(1/max(((r-g)**2).mean(),1e-12)):.2f} dB")
                else:
                    top.append(np.zeros(first.shape, np.uint8))
                bot.append(iio.imread(picks[i]))
            iio.imwrite(os.path.join(rdir, "grid_render_vs_gt.png"),
                        np.vstack([np.hstack(top), np.hstack(bot)]))
            print("写出 render/grid_render_vs_gt.png（上=GT，下=渲染）")
        elif args.gt_bin:
            print("跳过 GT 对照：多时刻导出时渲染时刻与 GT 不一致")

    # ---------- 3D ----------
    if not args.volume_strip:
        args.volume_strip = sorted(glob.glob(os.path.join(vdir, "density_*.nii.gz")))
    if not args.volume and args.volume_strip:
        args.volume = args.volume_strip[len(args.volume_strip) // 2]
    if not args.volume:
        return

    import nibabel as nib

    vol = np.asarray(nib.load(args.volume).dataobj, dtype=np.float32)
    print(f"体积 {vol.shape}  min={vol.min():.4f} max={vol.max():.4f} "
          f"mean={vol.mean():.6f}  非零={(vol > 0).mean()*100:.2f}%")
    for name, ax in (("axial", 2), ("coronal", 1), ("sagittal", 0)):
        iio.imwrite(os.path.join(vdir, f"mip_{name}.png"), norm8(mip(vol, ax)))
        print(f"写出 volume/mip_{name}.png")

    if len(args.volume_strip) > 1:
        vols = [np.asarray(nib.load(p).dataobj, dtype=np.float32)
                for p in args.volume_strip]
        rows = [np.hstack([norm8(mip(v, ax)) for v in vols])
                for ax in (2, 1, 0)]
        # 三向 MIP 宽高不同（512x512 / 512x224 / 512x224），右侧补黑
        wmax = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1])), constant_values=0)
                for r in rows]
        iio.imwrite(os.path.join(vdir, "mip_strip.png"), np.vstack(rows))
        print(f"写出 volume/mip_strip.png（行=axial/coronal/sagittal，"
              f"列={len(vols)} 个时刻）")
        for i in range(len(vols)):
            for j in range(i + 1, len(vols)):
                a, b = vols[i].ravel(), vols[j].ravel()
                print(f"  t#{i} vs t#{j}: "
                      f"relL2={np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-9):.4f}"
                      f"  corr={np.corrcoef(a, b)[0,1]:.4f}")


if __name__ == "__main__":
    main()
