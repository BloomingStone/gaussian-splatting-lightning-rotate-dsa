# scripts/ 目录索引

本目录存放 4D 冠脉 X-ray 重建项目的辅助脚本，按功能分为以下子目录：

| 子目录 | 用途 | 说明 |
| --- | --- | --- |
| [`training/`](training/readme.md) | 训练/实验 runner | 启动 `gs-fit` / `main.py fit` 的训练与消融实验（.sh / .py） |
| [`eval/`](eval/readme.md) | 评估与指标 | grid 渲染评估、体积导出、3D 分割/形状指标、artifact 指标 |
| [`vis/`](vis/readme.md) | 可视化与对比图 | 对比图 / 误差图 / 体积可视化脚本 |
| [`asoca/`](asoca/readme.md) | ASOCA 专项 | ASOCA L1/L2 实验 runner 与结果统计 |
| [`legacy/`](legacy/readme.md) | 过时/一次性脚本 | 已不再使用但保留备查的脚本 |

其他保留目录：

- `metrics_3D/`：旧版 3D 评估指标包（`main.py` / `metric.py` / `nii_io.py`），已基本被 `internal/metrics/metric_3d_utils.py` 取代，保留备查。
- `show_splits_influence/`：分析 train/test 划分种子影响的 notebook 与 JSON 数据。
- `asoca_results/`：本地实验结果（CSV/JSON/MD），已加入 `.gitignore`。

> 注：`scripts/experiment_manager/` 及两个入口脚本 `experiment_manager.py`、`summarize_experiments.py` 已删除（批量实验管理功能不再使用）。根目录 `README.md` 中对其的文档性引用未随本次整理更新（整理仅限 `scripts/` 内）。
