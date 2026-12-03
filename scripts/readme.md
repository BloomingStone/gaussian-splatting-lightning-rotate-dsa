# scripts/ 目录索引

| 脚本 / 目录 | 用途 |
| --- | --- |
| `make_golden.py` | 生成 `tests/golden/` 回归基准（相机 / deform / render）。**仅在需要重建基准时运行**，依赖已删除的 legacy 实现来生成相机基准。 |
| `verify_stage1_metrics.py` | stage1 精度复核：用 `evaluate_3d(crop=False)`（未裁剪口径）复算，与旧训练期 `metrics3d.json` 逐项对比。 |
| `asoca_results/` | ASOCA 40 例实验结果存档：`asoca_metrics_l1.csv`（L1/stage1）、`asoca_metrics_l2.csv`（L2/stage2 消融）、`stats_by_vessel.md`、`stage2_analysis.md`、`make_ablation_summary.py`。 |

> 日常评估直接用 CLI 即可，无需脚本：
> `python -m xray_gs eval --config ... --ckpt ...`（2D + 3D 全部指标，支持 `--json`）。

## 常用命令

```bash
# 全部指标（2D grid + 3D volume，裁剪口径）
.pixi/envs/default/bin/python -m xray_gs eval \
    --config configs/xray_gs/stage1.yaml \
    --ckpt outputs/xray_gs/stage1/checkpoints/step=20000.ckpt \
    --json outputs/eval_stage1.json

# 未裁剪口径，与旧训练日志对比
.pixi/envs/default/bin/python scripts/verify_stage1_metrics.py \
    --ckpt outputs/xray_gs/stage1/checkpoints/step=20000.ckpt

# 重建 golden 基准（需 legacy internal/ 才能生成相机基准；deform/render 不依赖）
.pixi/envs/default/bin/python scripts/make_golden.py
```

> 旧的 `training/` `eval/` `vis/` `asoca/` `legacy/` `metrics_3D/` `show_splits_influence/`
> 等子目录已随 `internal/` 一并删除，历史版本见 git。
