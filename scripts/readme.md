# scripts/ 目录索引

| 脚本 / 目录 | 用途 |
| --- | --- |
| `make_golden.py` | 生成 `tests/golden/` 回归基准（相机 / deform / render）。**仅在需要重建基准时运行**，依赖已删除的 legacy 实现来生成相机基准。 |
| `verify_stage1_metrics.py` | 对 stage1 ckpt 导出体积体并计算 3D 指标，与旧实现公开的参考值（`pper4-regress`）逐项对比。 |
| `asoca_results/` | ASOCA 40 例实验结果存档：`asoca_metrics_l1.csv`（L1/stage1）、`asoca_metrics_l2.csv`（L2/stage2 消融）、`stats_by_vessel.md`、`stage2_analysis.md`、`make_ablation_summary.py`。 |

## 常用命令

```bash
# 复现 stage1 指标（需先训练或已有 ckpt）
.pixi/envs/default/bin/python scripts/verify_stage1_metrics.py \
    --config configs/xray_gs/stage1.yaml \
    --ckpt outputs/xray_gs/stage1/checkpoints/step=20000.ckpt

# 重建 golden 基准（需 legacy internal/ 才能生成相机基准；deform/render 不依赖）
.pixi/envs/default/bin/python scripts/make_golden.py
```

> 旧的 `training/` `eval/` `vis/` `asoca/` `legacy/` `metrics_3D/` `show_splits_influence/`
> 等子目录已随 `internal/` 一并删除，历史版本见 git。
