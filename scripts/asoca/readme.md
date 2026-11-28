# asoca/ — ASOCA 专项脚本

本目录存放 ASOCA 数据集（rot_dsa_data）的批量实验 runner 与结果统计脚本。

## 实验 runner

- `run_asoca_l1.sh` — ASOCA L1 基准实验：normal 前 10 例 ×（stage1 pper4 + stage2 full）。用法：`bash scripts/asoca/run_asoca_l1.sh <gpu> <case1> <case2> ...`。
- `run_asoca_l2.sh` — ASOCA L2 消融实验：stage1 4 变体 + stage2 3 变体，复用 L1 的 stage1/stage2。用法同 L1。
- `launch_asoca_full.sh` — 全量启动：4 卡并行调度 L1 补跑 + L2 消融 40 例。
- `batch_extract_3d_compare.sh` — 批量提取 joint + stage1 的 volume（time_s=2s, phase=0）并计算形状/拓扑指标。
- `run_shape_metrics_batch.sh` — 批量补算每例 L2 stage1 4 变体 + L1 stage1 的形状拓扑指标（并行）。

## 结果统计 / 可视化

- `collect_asoca_metrics.py` — 汇总 ASOCA 实验全部指标到 CSV（tidy 长表）。
- `asoca_stats_by_vessel.py` — 按 LCA/RCA 分组输出 ASOCA 各指标统计表（mean ± std）。
- `make_asoca_grid_compare.py` — ASOCA stage2 grid 对比图：指定 case/frame 多视角 GT vs 各变体并排。
