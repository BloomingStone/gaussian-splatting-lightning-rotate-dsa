# eval/ — 评估与指标脚本

本目录存放渲染评估、体积导出与 3D 指标计算脚本。

## 渲染 / 2D 指标

- `stage1_grid_eval.py` — 在 `grid/` 多视角集上重跑 stage1 验证，导出每张渲染图并计算 PSNR/SSIM。
- `stage2_grid_eval.py` — stage2 grid 评估：冠脉区域加权 + 造影剂流动保真度 + artifact 指标。
- `compute_artifact_metrics.py` — 与主观感知相关的 artifact 指标（`v_psnr`/`v_ssim`/`v_l1`/edge_sharpness/spike/ghost/edge_contrast）。
- `eval_phase_smoothness.py` — 评估心脏相位平滑性（相邻 phase 位移是否相近、phase 0/1 是否一致）。
- `rerun_grid_eval_all.sh` — 对全部 stage2 实验重跑 grid eval（带冠脉加权 + artifact 指标）。
- `run_stage2_grid_eval.sh` — 对 5 个 stage2 实验重算 grid 指标（含 flow 保真度指标）。

## 体积导出 / 3D 指标

- `export_volume_3d_metrics.py` — 导出形变后密度体积（NIfTI）并计算 3D 分割指标（Dice/HD95/clDice/roc_auc 等）。
- `stage2_extract_volume.py` — 在已训练 stage2 模型上提取指定 `(time_s, phase)` 的 3D 密度体积。
- `compute_shape_metrics.py` — 统一 3D 评估：对已导出的密度体积一次输出全部分割/形状/拓扑指标。
- `eval_exported_volume_3d.py` — 对已导出的密度 NIfTI 与 GT label 计算 3D 分割指标。
- `voxelize_and_eval_multi.py` — 将各 phase 的形变点云体素化并逐 phase 计算 3D 指标。
- `export_deformed_volume_nii.py` — 将形变后的点云体素化导出为 NIfTI。
- `export_r2g_volume_nii.py` — 导出 R2-Gaussian 重建密度体积为 NIfTI。
