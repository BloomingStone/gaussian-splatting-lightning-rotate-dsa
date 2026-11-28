# vis/ — 可视化与对比图脚本

本目录存放生成对比图、误差图与体积可视化的脚本。

## stage2 对比 / 分析图

- `make_stage2_grid_compare.py` — stage2 grid 对比图：指定帧多视角（GT vs pred），标注 PSNR + C-arm 角度。
- `make_stage2_grid_merged.py` — 将多个 stage2 实验同一帧 grid 对比合并成一张大图（GT + 各实验并排）。
- `make_stage2_phase0_error.py` — phase 0 单视角误差分析图（正/负误差，假阳性/漏检）。
- `make_stage2_phase0_flowcheck.py` — phase 0 单视角：用 flow 参考区分已充盈/未充盈分支，验证时间泄漏。
- `make_stage2_phase0_lpips.py` — phase 0 单视角整图 LPIPS + 冠脉/背景对比度。

## stage1 / 通用对比图

- `make_frame100_stage1.py` — stage1 frame-100 对比图（GT / stage1）。
- `make_grid_comparison.py` — 生成指标对比表 + frame-100 多视角对比图。
- `make_hg_vs_bspline_compare.py` — hashgrid（stage1-spike）vs bspline 的 frame-100 对比图。
- `plot_artifact_metrics.py` — 可视化 stage1 vs r2g 在 frame-100 各视角的 artifact 指标。
- `compare_flow_stages.py` — 比较 motion/flow 各 run 在前 40 帧验证集上的指标。
- `compare_flow_weighted.py` — 用 flow-only DRR 作为权重重新评估前 40 帧验证集 2D 指标。
- `visualize_volume.py` — 体积可视化：MIP（最大密度投影）三视图 + 中央切片。
