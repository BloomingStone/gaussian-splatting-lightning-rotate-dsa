"""汇总 ASOCA 实验全部指标到 CSV（每例一行，tidy 长表），便于后续查询。

收集范围：
  - L1: outputs/asoca/l1/<case>_stage1/vol3d/metrics3d.json  (3D)
        outputs/asoca/l1/<case>_stage2/grid_eval/metrics.json (2D)
  - L2 stage1 消融: outputs/asoca/l2/<case>_{spike,abl-noscale,abl-noconc,abl-nodeform}/vol3d/metrics3d.json
  - L2 stage2 消融: outputs/asoca/l2/<case>_{base,joint}/grid_eval/metrics.json
        base-gate 变体 = L1 的 stage2（grid_eval/metrics.json），本脚本直接引用 L1。

输出（默认写当前目录）：
  - asoca_metrics_l1.csv  每行一个 case，stage1 3D + stage2 2D 并排
  - asoca_metrics_l2.csv  每行一个 (case, variant)，3D 或 2D 指标

用法（在装有 outputs 的机器上运行）：
    python scripts/asoca/collect_asoca_metrics.py --root outputs/asoca \
        --out-dir scripts/asoca_results
"""
import argparse
import csv
import json
import glob
import os
from pathlib import Path

THR = "thd-0.0344"

S1_3D_FIELDS = [
    ("dice", f"metric3D/{THR}/dice"),
    ("precision", f"metric3D/{THR}/precision"),
    ("recall", f"metric3D/{THR}/recall"),
    ("hd95", f"metric3D/{THR}/hd95"),
    ("cldice", f"metric3D/{THR}/cldice"),
    ("dist_avg_cl", f"metric3D/{THR}/dist_avg_cl"),
    ("hd95_cl", f"metric3D/{THR}/hd95_cl"),
    ("soft_dice", "metric3D/density/soft_dice"),
    ("roc_auc", "metric3D/density/roc_auc"),
    ("pr_auc", "metric3D/density/pr_auc"),
]

S2_2D_FIELDS = [
    "n_images", "psnr", "ssim", "lpips", "v_psnr", "v_ssim", "v_l1",
    "edge_sharpness", "spike_score", "ghost_score", "edge_contrast",
    "label_l2", "flow_fp", "flow_fn",
]

# 形状/拓扑指标（来自 compute_shape_metrics.py 输出的 shape JSON）
SHAPE_FIELDS = [
    "NSD1", "NSD2", "assd", "n_junctions", "n_branches", "branch_len_mean", "w1_len",
]


def load_shape_metrics(shape_dir: Path, case: str, name: str) -> dict:
    """从 shape JSON 读取指定 name 的形状/拓扑指标。"""
    data = load_json(shape_dir / f"{case}.json")
    if not data:
        return {}
    results = data.get("results", {})
    for thr, lst in results.items():
        for item in lst:
            if item.get("name") == name:
                return {k: safe(item.get(k)) for k in SHAPE_FIELDS}
    return {}


def load_json(p: Path):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def safe(v):
    if v is None:
        return ""
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return ""
    return v


def get_s1_3d(row: dict, metrics: dict) -> None:
    for name, key in S1_3D_FIELDS:
        row[name] = safe(metrics.get(key))


def get_s2_2d(row: dict, metrics: dict) -> None:
    mean = metrics.get("mean", {})
    for name in S2_2D_FIELDS:
        row[name] = safe(mean.get(name))


def collect_l1(root: Path, out_csv: Path, shape_dir: Path | None = None) -> None:
    rows = []
    for s1 in sorted(root.glob("*_stage1")):
        case = s1.name[: -len("_stage1")]
        row = {"case": case}
        m3 = load_json(s1 / "vol3d" / "metrics3d.json")
        if m3:
            get_s1_3d(row, m3)
        s2 = root / f"{case}_stage2"
        m2 = load_json(s2 / "grid_eval" / "metrics.json")
        if m2:
            get_s2_2d(row, m2)
        if shape_dir is not None:
            row.update(load_shape_metrics(shape_dir, case, "pper4"))
        rows.append(row)

    cols = ["case"] + [n for n, _ in S1_3D_FIELDS] + SHAPE_FIELDS + S2_2D_FIELDS
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[L1] {len(rows)} cases -> {out_csv}")


def collect_l2(root: Path, out_csv: Path, shape_dir: Path | None = None,
               shape_dir2: Path | None = None) -> None:
    stage1_variants = ["spike", "abl-noscale", "abl-noconc", "abl-nodeform",
                       "noconc-noscale", "noconc-nodeform"]
    new_variants = {"noconc-noscale", "noconc-nodeform"}
    stage2_variants = ["base", "base-gate", "joint"]
    rows = []
    cases = sorted({p.name.rsplit("_", 1)[0] for p in root.glob("asoca-normal__*")
                    if p.is_dir() and not p.name.endswith(".log")})

    for case in cases:
        # stage1 消融 6 变体 (3D)
        for v in stage1_variants:
            row = {"case": case, "stage": "stage1", "variant": v}
            m3 = load_json(root / f"{case}_{v}" / "vol3d" / "metrics3d.json")
            if m3:
                get_s1_3d(row, m3)
            sd = shape_dir2 if (v in new_variants and shape_dir2 is not None) else shape_dir
            if sd is not None:
                row.update(load_shape_metrics(sd, case, v))
            rows.append(row)
        # stage2 消融 3 变体 (2D)；base-gate 引用 L1 stage2
        for v in stage2_variants:
            row = {"case": case, "stage": "stage2", "variant": v}
            if v == "base-gate":
                m2 = load_json(root.parent / "l1" / f"{case}_stage2" / "grid_eval" / "metrics.json")
            else:
                m2 = load_json(root / f"{case}_{v}" / "grid_eval" / "metrics.json")
            if m2:
                get_s2_2d(row, m2)
            rows.append(row)

    cols = ["case", "stage", "variant"] + [n for n, _ in S1_3D_FIELDS] + SHAPE_FIELDS + S2_2D_FIELDS
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[L2] {len(rows)} rows -> {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/asoca", help="outputs/asoca 目录")
    ap.add_argument("--out-dir", default="scripts/asoca_results")
    ap.add_argument("--shape-dir", default=None,
                    help="shape JSON 目录（默认 scripts/asoca_results/shape）")
    ap.add_argument("--shape-dir2", default=None,
                    help="新变体 shape JSON 目录（默认 scripts/asoca_results/shape_new）")
    ap.add_argument("--l1-only", action="store_true")
    ap.add_argument("--l2-only", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    shape_dir = Path(args.shape_dir) if args.shape_dir else (out_dir / "shape")
    if not shape_dir.is_dir():
        shape_dir = None
    shape_dir2 = Path(args.shape_dir2) if args.shape_dir2 else (out_dir / "shape_new")
    if not shape_dir2.is_dir():
        shape_dir2 = None
    if not args.l2_only:
        collect_l1(root / "l1", out_dir / "asoca_metrics_l1.csv", shape_dir)
    if not args.l1_only:
        collect_l2(root / "l2", out_dir / "asoca_metrics_l2.csv", shape_dir, shape_dir2)


if __name__ == "__main__":
    main()
