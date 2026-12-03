"""检查并统计 stage1 新消融变体（noconc-noscale / noconc-nodeform）的 3D 指标。"""
import glob
import os
import json

import numpy as np


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    for v in ["noconc-noscale", "noconc-nodeform"]:
        files = glob.glob(f"outputs/asoca/l2/*_{v}/vol3d/metrics3d.json")
        print(f"{v}: {len(files)}/40")

    vars1 = ["full", "noconc", "noconc-noscale", "noconc-nodeform"]

    def get(case, v):
        if v == "full":
            return load(f"outputs/asoca/l1/{case}_stage1/vol3d/metrics3d.json")
        if v == "noconc":
            return load(f"outputs/asoca/l2/{case}_abl-noconc/vol3d/metrics3d.json")
        return load(f"outputs/asoca/l2/{case}_{v}/vol3d/metrics3d.json")

    cases = sorted({os.path.basename(p).split("_stage1")[0]
                    for p in glob.glob("outputs/asoca/l1/*_stage1")})

    rows = {v: [] for v in vars1}
    for c in cases:
        for v in vars1:
            m = get(c, v)
            if m:
                rows[v].append({
                    "dice": m.get("metric3D/thd-0.0344/dice"),
                    "cldice": m.get("metric3D/thd-0.0344/cldice"),
                    "dist": m.get("metric3D/thd-0.0344/dist_avg_cl"),
                    "pr": m.get("metric3D/density/pr_auc"),
                    "hd95": m.get("metric3D/thd-0.0344/hd95"),
                })

    def ms(r, k):
        a = np.array([x[k] for x in r if x[k] is not None])
        if len(a) == 0:
            return "      -       "
        return f"{a.mean():.3f}±{a.std():.3f}"

    print(f"\n=== stage1 消融 3D 统计 (n={len(cases)} cases) ===")
    print(f"{'variant':<18}{'n':>4}{'dice':>14}{'cldice':>14}{'dist_cl':>14}{'pr_auc':>14}{'hd95':>14}")
    for v in vars1:
        r = rows[v]
        if not r:
            print(f"{v:<18}{0:>4}  (无数据)")
            continue
        print(f"{v:<18}{len(r):>4}{ms(r,'dice'):>14}{ms(r,'cldice'):>14}"
              f"{ms(r,'dist'):>14}{ms(r,'pr'):>14}{ms(r,'hd95'):>14}")


if __name__ == "__main__":
    main()
