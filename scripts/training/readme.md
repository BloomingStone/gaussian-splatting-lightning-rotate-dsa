# training/ — 训练与实验 runner

本目录存放启动训练与消融实验的脚本（`.sh` / `.py`）。除注明外，均需在项目根目录执行，并假设已配置好 `pixi` 环境（`pixi run gs-fit` / `pixi run python`）。

## 深度正则 / 形变场消融（stage1 hashgrid）

- `run_ablation_depth_regularizer.sh` — 深度正则 vs 形变场复杂度贡献消融（noscale / noconc / nodeform）。
- `run_deform_ablation.sh` — 在 Optuna best 基础上对比形变场改进（max_resolution=256 / coarse-to-fine）。
- `run_norot.sh` — 对比禁用形变场旋转输出（`enable_rotation=false`）的消融。
- `run_phase_fine.sh` — 在 pper3 基础上补搜 `phase_multires ∈ {2, 4}`。
- `run_phase_periodic.sh` — phase 周期编码改进实验（pper3 / pper6）。
- `rerun_failed_trials.sh` — 重跑 sweep-v2 中因 OOM 失败的 4 个 trial（已加 `PYTORCH_CUDA_ALLOC_CONF`）。
- `run_hashgrid_depth.py` — hashgrid + 深度集中正则（`w_depth_conc` / `w_depth_scale`）权重扫描。
- `run_hashgrid_aniso.py` — hashgrid + 各向异性/重叠正则权重扫描。
- `run_hashgrid_smooth.py` — hashgrid + 空间自适应平滑正则（`w_field_smooth`）权重扫描。
- `run_bs32_smooth.py` — bs32 + 平滑正则消融（验证“高频自由度拟合噪声”假设）。
- `run_bspline_sweep.py` — bspline 控制点 sweep + frangi 加权重建实验。
- `optuna_depth_sweep.py` — Optuna 超参搜索深度正则（`w_depth_conc` / `w_depth_scale` / `depth_scale_tau` 等）。

## stage2（flow）两阶段重建

- `run_stage2_flow.sh` — stage2 flow 消融对比（base / full / smooth），训练后跑 grid 2D 指标。
- `run_stage2_rerun.sh` — 用正确数据 `data/example_grids` 重跑 stage2 四变体消融。
- `run_stage2_final.sh` — stage2 最终实验（full-smooth 训练 + 4 实验按时间分组重算 grid 指标）。
- `run_stage2_joint.sh` — joint 联合训练（motion + flow，从零初始化）消融。
- `run_stage2_nogate.sh` — 密度引导（flow gate）消融（关 `w_flow_gate`）。
- `run_fix_stage2.sh` — 补跑单个 ASOCA case（Normal_02_LCA）的 stage2 消融 5 变体。

## 数据 / 案例批量 runner

- `run_example_grids_reseed.sh` — example_grids 3-seed 重跑（stage1 → stage2 → joint → grid eval）。
- `run_xukehua.sh` — xukehua 数据 motion-only 重建（训练 + 导出体积 + shape 指标）。
