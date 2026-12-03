"""Phase 3 验收：新 xray_gs 实现的 stage1 结果与 legacy 对比。

用法:
    python scripts/verify_stage1_metrics.py --ckpt /tmp/xray_gs_stage1_full/checkpoints/step=20000.ckpt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xray_gs.config import load_config  # noqa: E402
from xray_gs.metrics3d import SegmentationMetricsComputer  # noqa: E402
from xray_gs.trainer import Trainer  # noqa: E402


# legacy 参考值（outputs/dev_grid_views/stage1-hashgrid_regular_and_depth_regular/pper4-regress）
LEGACY = {
    "thd-0.0344/dice": 0.7028470635414124,
    "thd-0.0344/precision": 0.6543013453483582,
    "thd-0.0344/recall": 0.7592175602912903,
    "thd-0.0344/hd95": 25.40056800842285,
    "thd-0.0344/cldice": 0.7819844484329224,
    "thd-0.0344/dist_avg_cl": 1.0525709390640259,
    "thd-0.0344/hd95_cl": 3.8506016731262207,
    "density/soft_dice": 0.4361661970615387,
    "density/roc_auc": 0.9777441024780273,
    "density/pr_auc": 0.7584717869758606,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/xray_gs/stage1.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="/tmp/xray_gs_stage1_full/metrics3d.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.out_dir = "/tmp/xray_gs_stage1_full"
    trainer = Trainer(cfg)
    trainer._load_checkpoint(args.ckpt)

    vol = trainer.extract_volume(0.5, 0.0).astype(np.float32)
    meta = trainer.meta
    assert meta.label_3d_info is not None
    gt = (meta.label_3d_info.data > 0).astype(np.uint8)
    aabb = meta.label_3d_info.aabb
    spacing = tuple(np.diag(meta.centering_affine)[:3])
    print(f"volume shape={vol.shape} gt shape={gt.shape} spacing={spacing}", flush=True)

    computer = SegmentationMetricsComputer(gt, aabb, spacing)
    result: dict[str, float] = {}
    for name, thd in (("thd-0.0344", 0.0344),
                      ("thd-99.50%", float(np.percentile(vol, 99.5)))):
        pred = ((vol > thd) & aabb).astype(bool)
        seg = computer.compute(torch.from_numpy(pred))
        result.update({f"{name}/{k}": float(v) for k, v in seg.items()})
    dens = computer.compute_density(torch.from_numpy(vol))
    result.update({f"density/{k}": float(v) for k, v in dens.items()})

    print("\n=== 对比 legacy (thd-0.0344) ===", flush=True)
    print(f"{'metric':32s}{'new':>10s}{'legacy':>10s}{'diff%':>10s}", flush=True)
    for k, ref in LEGACY.items():
        new = result.get(k, float("nan"))
        diff = (new - ref) / abs(ref) * 100.0 if ref else float("nan")
        print(f"{k:32s}{new:10.4f}{ref:10.4f}{diff:+10.2f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"\nsaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
