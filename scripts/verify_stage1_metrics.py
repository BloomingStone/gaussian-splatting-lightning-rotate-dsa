"""stage1 精度复核：新实现 vs 旧实现参考值。

说明：旧实现用 ``np.diag(affine)[:3]``（**含负号**）作为 spacing 传给
``monai.compute_hausdorff_distance``，负 spacing 会让距离变换错乱，得到 hd95≈25mm
这种伪值。本脚本用 ``np.abs(spacing)``（正确口径），因此 **hd95 与旧参考值不可比**，
其余指标（dice / cldice / dist_avg_cl / roc_auc / pr_auc / NSD / 拓扑）可直接对比。

用法::

    python scripts/verify_stage1_metrics.py \
        --ckpt outputs/xray_gs/stage1/checkpoints/step=20000.ckpt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xray_gs.config import load_config  # noqa: E402
from xray_gs.evaluate import evaluate_3d  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402


# 旧实现参考值：outputs/dev_grid_views/stage1-hashgrid_regular_and_depth_regular/pper4-regress
# 注意：旧 hd95 因负 spacing bug 为伪值，不参与对比。
LEGACY = {
    "seg/dice": 0.7028470635414124,
    "seg/precision": 0.6543013453483582,
    "seg/recall": 0.7592175602912903,
    "seg/cldice": 0.7819844484329224,
    "seg/dist_avg_cl": 1.0525709390640259,
    "seg/hd95_cl": 3.8506016731262207,
    "density/soft_dice": 0.4361661970615387,
    "density/roc_auc": 0.9777441024780273,
    "density/pr_auc": 0.7584717869758606,
}
LEGACY["seg/hd95"] = 25.40056800842285   # 仅为留档：负 spacing 伪值


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/xray_gs/stage1.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--threshold", type=float, default=0.0344)
    ap.add_argument("--out", default=None, help="可选：把结果写成 json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.init_from = args.ckpt
    trainer = Trainer(cfg)

    vol = trainer.extract_volume(0.5, 0.0).astype(np.float32)
    meta = trainer.meta
    assert meta.label_3d_info is not None
    spacing = np.abs(np.diag(meta.centering_affine)[:3])
    print(f"volume shape={vol.shape} spacing={tuple(np.round(spacing, 4))}", flush=True)

    res = evaluate_3d(vol, meta.label_3d_info.data, spacing,
                      threshold=args.threshold, tau=(1.0, 2.0), crop=True)

    print("\n=== 对比旧实现参考值（hd95 除外，见文件头说明）===", flush=True)
    print(f"{'metric':24s}{'new':>10s}{'legacy':>10s}{'diff%':>10s}", flush=True)
    for k, ref in LEGACY.items():
        new = res.get(k, float("nan"))
        diff = (new - ref) / abs(ref) * 100.0 if ref else float("nan")
        note = "  <- 旧值为负 spacing 伪值" if k == "seg/hd95" else ""
        print(f"{k:24s}{new:10.4f}{ref:10.4f}{diff:+10.2f}{note}", flush=True)

    print("\n=== 额外指标（旧实现未记录）===", flush=True)
    for k in ("shape/NSD1", "shape/NSD2", "shape/assd", "topo/n_junctions",
              "topo/n_branches", "topo/branch_len_mean", "topo/w1_len"):
        print(f"{k:24s}{res[k]:10.4f}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"\nsaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
