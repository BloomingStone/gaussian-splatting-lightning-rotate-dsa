"""按 LCA/RCA 分组输出 ASOCA 各指标统计表（mean ± std）。

读取 scripts/asoca_results/ 下的 L1/L2 CSV，按血管类型（LCA/RCA）分组，
输出每个指标的分组均值与标准差，便于论文表格。

用法：
    pixi run python scripts/asoca/asoca_stats_by_vessel.py \
        --l1 scripts/asoca_results/asoca_metrics_l1.csv \
        --l2 scripts/asoca_results/asoca_metrics_l2.csv
"""
import argparse
import csv
from collections import defaultdict

import numpy as np


def vessel_of(case: str) -> str:
    return "RCA" if case.endswith("__RCA") else "LCA"


def f2(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    a = np.array(vals)
    return f"{a.mean():.4f}±{a.std():.4f}"


def mean_std3(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    a = np.array(vals)
    return f"{a.mean():.3f}±{a.std():.3f}"


def mean_std2(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    a = np.array(vals)
    return f"{a.mean():.2f}±{a.std():.2f}"


def load_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", default="scripts/asoca_results/asoca_metrics_l1.csv")
    ap.add_argument("--l2", default="scripts/asoca_results/asoca_metrics_l2.csv")
    ap.add_argument("--out", default="scripts/asoca_results/stats_by_vessel.md")
    args = ap.parse_args()

    l1 = load_rows(args.l1)
    l2 = load_rows(args.l2)

    lines = []
    def out(s=""):
        lines.append(s)

    out("# ASOCA 按 LCA/RCA 分组统计（mean±std）\n")

    # ---------- L1 ----------
    out("## L1 基线（完整配置）\n")
    by_v = defaultdict(list)
    for r in l1:
        by_v[vessel_of(r["case"])].append(r)

    # 3D 指标
    out("### Stage1 3D")
    out("| 指标 | LCA | RCA |")
    out("|---|---|---|")
    m3d = ["dice", "cldice", "dist_avg_cl", "pr_auc", "precision", "recall",
           "hd95", "soft_dice", "roc_auc", "NSD1", "NSD2", "assd",
           "n_junctions", "n_branches", "branch_len_mean", "w1_len"]
    for m in m3d:
        row = f"| {m} "
        for v in ("LCA", "RCA"):
            vals = [f2(r[m]) for r in by_v[v] if r.get(m, "") != ""]
            fmt = mean_std3 if m in ("dice", "cldice", "pr_auc", "precision", "recall",
                                     "soft_dice", "roc_auc", "NSD1", "NSD2") else \
                  mean_std2 if m in ("dist_avg_cl", "assd", "branch_len_mean", "hd95") else mean_std
            row += f"| {fmt(vals)} "
        row += "|"
        out(row)

    # 2D 指标
    out("\n### Stage2 2D")
    out("| 指标 | LCA | RCA |")
    out("|---|---|---|")
    m2d = ["lpips", "v_ssim", "v_psnr", "psnr", "ssim", "flow_fp", "flow_fn", "label_l2"]
    for m in m2d:
        row = f"| {m} "
        for v in ("LCA", "RCA"):
            vals = [f2(r[m]) for r in by_v[v] if r.get(m, "") != ""]
            fmt = mean_std if m in ("lpips", "flow_fp", "flow_fn", "label_l2") else \
                  mean_std3 if m in ("v_ssim", "ssim") else mean_std2
            row += f"| {fmt(vals)} "
        row += "|"
        out(row)

    # ---------- L2 stage1 消融 ----------
    out("\n## L2 Stage1 消融（3D）\n")
    s1_vars = ["spike", "abl-noscale", "abl-noconc", "abl-nodeform"]
    out("| 变体 | 血管 | dice | cldice | dist_cl | pr_auc | NSD1 | NSD2 | assd | w1_len | n_br |")
    out("|---|---|---|---|---|---|---|---|---|---|---|")
    for var in s1_vars:
        for v in ("LCA", "RCA"):
            rows = [r for r in l2 if r["stage"] == "stage1" and r["variant"] == var
                    and vessel_of(r["case"]) == v]
            d = [f2(r["dice"]) for r in rows if r.get("dice", "") != ""]
            c = [f2(r["cldice"]) for r in rows if r.get("cldice", "") != ""]
            dc = [f2(r["dist_avg_cl"]) for r in rows if r.get("dist_avg_cl", "") != ""]
            pr = [f2(r["pr_auc"]) for r in rows if r.get("pr_auc", "") != ""]
            n1 = [f2(r["NSD1"]) for r in rows if r.get("NSD1", "") != ""]
            n2 = [f2(r["NSD2"]) for r in rows if r.get("NSD2", "") != ""]
            asd = [f2(r["assd"]) for r in rows if r.get("assd", "") != ""]
            w1 = [f2(r["w1_len"]) for r in rows if r.get("w1_len", "") != ""]
            nb = [f2(r["n_branches"]) for r in rows if r.get("n_branches", "") != ""]
            out(f"| {var} | {v} | {mean_std3(d)} | {mean_std3(c)} | {mean_std2(dc)} | "
                f"{mean_std3(pr)} | {mean_std3(n1)} | {mean_std3(n2)} | {mean_std2(asd)} | "
                f"{mean_std2(w1)} | {mean_std2(nb)} |")

    # ---------- L2 stage2 消融 ----------
    out("\n## L2 Stage2 消融（2D）\n")
    s2_vars = ["base", "base-gate", "joint"]
    out("| 变体 | 血管 | lpips | v_ssim | v_psnr | flow_fp | flow_fn | label_l2 |")
    out("|---|---|---|---|---|---|---|---|")
    for var in s2_vars:
        for v in ("LCA", "RCA"):
            rows = [r for r in l2 if r["stage"] == "stage2" and r["variant"] == var
                    and vessel_of(r["case"]) == v]
            lp = [f2(r["lpips"]) for r in rows if r.get("lpips", "") != ""]
            vs = [f2(r["v_ssim"]) for r in rows if r.get("v_ssim", "") != ""]
            vp = [f2(r["v_psnr"]) for r in rows if r.get("v_psnr", "") != ""]
            fp = [f2(r["flow_fp"]) for r in rows if r.get("flow_fp", "") != ""]
            fn = [f2(r["flow_fn"]) for r in rows if r.get("flow_fn", "") != ""]
            ll = [f2(r["label_l2"]) for r in rows if r.get("label_l2", "") != ""]
            out(f"| {var} | {v} | {mean_std(lp)} | {mean_std3(vs)} | {mean_std2(vp)} | "
                f"{mean_std(fp)} | {mean_std(fn)} | {mean_std(ll)} |")

    text = "\n".join(lines)
    with open(args.out, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
