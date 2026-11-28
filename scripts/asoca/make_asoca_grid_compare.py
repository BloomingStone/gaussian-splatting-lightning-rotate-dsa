"""ASOCA stage2 grid 对比图：指定 case 的指定 frame，多视角 GT vs 各变体并排。

grid 验证集按 phase_stride=20 采样 180 个 phase 目录，每 phase 10 个 C-arm 视角。
frame -> idx_start 映射：idx_start = (frame // 20) * 10（frame 必须是 20 的倍数）。

用法：
    pixi run python scripts/asoca/make_asoca_grid_compare.py \
        --case asoca-normal__Normal_15__LCA \
        --frames 0 20 100 \
        --variants base base-gate joint \
        --out-dir dev_grid_views/asoca_grid
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("/media/F/sj/Code/GS-contrast-flow")
DATA_ROOT = Path("/media/F/sj/Data/dalitang_data/rot_dsa_data/flow")
OUT_ROOT = ROOT / "outputs/asoca"


def load_gray(p: Path) -> np.ndarray:
    return np.array(Image.open(p).convert("L"), dtype=np.float64) / 255.0


def grid_eval_dir(case: str, variant: str) -> Path:
    """变体 -> grid_eval 目录。base-gate 复用 L1 stage2。"""
    if variant == "base-gate":
        return OUT_ROOT / "l1" / f"{case}_stage2" / "grid_eval"
    return OUT_ROOT / "l2" / f"{case}_{variant}" / "grid_eval"


def find_phase_dir(case: str, frame: int) -> Path:
    grid = DATA_ROOT / case / "grid"
    for d in sorted(grid.iterdir()):
        if d.is_dir() and d.name.startswith(f"frame_{frame:03d}_"):
            return d
    raise FileNotFoundError(f"no grid phase dir for frame {frame} in {case}")


def make_figure(case: str, frame: int, variants: list[str], out_dir: Path):
    phase_dir = find_phase_dir(case, frame)
    meta = json.load(open(phase_dir / "meta.json"))
    alphas = [f["alpha_degree"] for f in meta["frames"]]
    n_views = len(alphas)
    idx_start = (frame // 20) * 10

    # 各变体 pred + psnr + v_psnr（GT 取第一个变体的 gt 目录）
    preds, psnrs, vpsnrs = [], [], []
    gt_imgs = None
    for v in variants:
        ge = grid_eval_dir(case, v)
        m = json.load(open(ge / "metrics.json"))
        p_by_idx = {r["idx"]: r.get("psnr", float("nan")) for r in m["per_image"]}
        vp_by_idx = {r["idx"]: r.get("v_psnr", float("nan")) for r in m["per_image"]}
        pred_imgs = [load_gray(ge / "renders" / f"val_{idx_start + i:03d}.png")
                     for i in range(n_views)]
        preds.append(pred_imgs)
        psnrs.append([p_by_idx.get(idx_start + i, float("nan")) for i in range(n_views)])
        vpsnrs.append([vp_by_idx.get(idx_start + i, float("nan")) for i in range(n_views)])
        if gt_imgs is None:
            gt_imgs = [load_gray(ge / "gt" / f"val_{idx_start + i:03d}.png")
                       for i in range(n_views)]

    n_cols = 1 + len(variants)
    fig, axes = plt.subplots(n_views, n_cols, figsize=(2.9 * n_cols, 2.8 * n_views),
                             squeeze=False)
    for i in range(n_views):
        axes[i, 0].imshow(gt_imgs[i], cmap="gray", vmin=0, vmax=1)
        axes[i, 0].axis("off")
        axes[i, 0].set_title(f"α={alphas[i]:+.1f}°", fontsize=9, pad=4)
        for j, v in enumerate(variants):
            ax = axes[i, 1 + j]
            ax.imshow(preds[j][i], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            ax.set_title(f"P={psnrs[j][i]:.2f}\nvP={vpsnrs[j][i]:.2f}", fontsize=8, pad=4)

    col_names = ["GT"] + variants
    for j, name in enumerate(col_names):
        fig.text((j + 0.5) / n_cols, 0.985, name, ha="center", va="top",
                 fontsize=11, fontweight="bold")
    fig.suptitle(f"{case}  grid frame {frame} (phase {meta['phase']:.3f})",
                 fontsize=12, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = out_dir / f"{case}_frame{frame}_grid_compare.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {out}")


def main():
    import argparse
    global DATA_ROOT, OUT_ROOT
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=str, required=True)
    p.add_argument("--frames", type=int, nargs="+", default=[0, 20, 100])
    p.add_argument("--variants", type=str, nargs="+",
                   default=["base", "base-gate", "joint"])
    p.add_argument("--out-dir", type=Path, default=ROOT / "dev_grid_views/asoca_grid")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = p.parse_args()

    DATA_ROOT = args.data_root
    OUT_ROOT = args.out_root

    for f in args.frames:
        make_figure(args.case, f, args.variants, args.out_dir)


if __name__ == "__main__":
    main()
