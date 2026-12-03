# two_stage — 两阶段重建与消融实验配置归档

> **⚠️ legacy 归档，不参与当前训练流程。**
> 这些 yaml 使用已删除的旧框架格式（`class_path` / `init_args` / Lightning），
> 仅作为消融实验参数的历史记录保留。当前可运行的配置见
> [`configs/xray_gs/`](../xray_gs/)，其字段含义与新格式对应关系见根 `README.md`。

本目录归档 ASOCA 40 例（20 LCA + 20 RCA）两阶段 X 射线冠脉重建实验的全部配置。
实验流程：

1. **Stage1**：静态 3D 冠脉重建（心脏运动形变场 + 透射密度），输出 stage1 checkpoint。
2. **Stage2**：造影剂流动 d_density(t)（在 stage1 冻结 motion 的基础上训 flow），
   或 joint 联合训练（motion + flow 同时优化）。

所有实验输出位于 `outputs/asoca/`，指标汇总见 `scripts/asoca_results/`。

## 目录

| 文件 | 用途 |
|---|---|
| `stage1_full.yaml` | Stage1 完整配置（= `best_pper4`，平滑旋转约束形变场 + 深度正则） |
| `stage1_ablation_base.yaml` | Stage1 消融模板（默认 spike 参数，消融变体经 CLI 覆盖） |
| `stage2_additive.yaml` | Stage2 两阶段 **加法** flow（ρ=ρ_static+d_density，含 flow gate） |
| `stage2_multiplicative.yaml` | Stage2 两阶段 **乘法** flow（ρ=ρ_static·m，无 gate） |
| `stage2_joint_additive.yaml` | Stage2 joint 联合训练，加法 flow |
| `stage2_joint_multiplicative.yaml` | Stage2 joint 联合训练，乘法 flow |

## Stage1

### 完整配置（`stage1_full.yaml`）

沿射线深度正则 + 平滑周期 hash-grid 形变场：

```yaml
metric:
  w_depth_conc: 0.212     # 深度集中度正则
  w_depth_scale: 1.851    # 沿射线尺度正则（核心组件）
  depth_scale_tau: 1.054
renderer.deform_model_config:
  max_resolution: 128     # 限制 hash-grid 最高分辨率
  max_rotation: 0.3       # 旋转软钳制
  phase_periodic: true    # 周期相位编码
  phase_multires: 4
```

### 消融矩阵（`stage1_ablation_base.yaml` + CLI 覆盖）

`stage1_ablation_base.yaml` 默认是 spike 状态（原形变场 2048/非周期，无深度正则），
消融时通过 CLI 覆盖 `w_depth_conc` / `w_depth_scale` / 形变场参数：

| 变体 | w_depth_conc | w_depth_scale | 形变场 | 说明 |
|---|---|---|---|---|
| full | 0.212 | 1.851 | 平滑 | 完整配置（= stage1_full） |
| noconc | 0.0 | 1.851 | 平滑 | 新 baseline：去掉 depth_conc |
| noconc-noscale | 0.0 | 0.0 | 平滑 | 再去掉 depth_scale |
| noconc-nodeform | 0.0 | 1.851 | 原形变场 | 再去掉平滑形变场 |
| abl-nodeform | 0.212 | 1.851 | 原形变场 | 只去掉平滑形变场 |
| abl-noscale | 0.212 | 0.0 | 平滑 | 只去掉 depth_scale |
| spike | 0.0 | 0.0 | 原形变场 | 全无（初始版本） |

CLI 覆盖形变场为平滑：

```bash
--model.renderer.init_args.deform_model_config.init_args.max_resolution 128
--model.renderer.init_args.deform_model_config.init_args.max_rotation 0.3
--model.renderer.init_args.deform_model_config.init_args.phase_periodic true
--model.renderer.init_args.deform_model_config.init_args.phase_multires 4
```

消融结论（40 例配对 t 检验）：**depth_conc 无显著作用可移除**；**depth_scale 必须保留**；
**平滑形变场以密度质量（pr_auc）换中心线贴合（dist_cl）**。详见
`dev_grid_views/stage1_2_ablation/stage1_ablation_significance.md`。

## Stage2

两阶段 stage2 从 stage1 checkpoint 初始化并冻结 motion（`freeze_motion: true`），
只训 flow；joint 从随机初始化联合训练 motion + flow（`freeze_motion: false`）。

| 变体 | 配置 | ρ(x,t) | flow gate |
|---|---|---|---|
| base-gate（加法） | `stage2_additive.yaml` | ρ_static + d_density(t) | w_flow_gate=1.0 |
| base（乘法） | `stage2_multiplicative.yaml` | ρ_static · m(x,t) | 无（0.0） |
| joint（加法） | `stage2_joint_additive.yaml` | ρ_static + d_density(t) | 无 |
| joint（乘法） | `stage2_joint_multiplicative.yaml` | ρ_static · m(x,t) | 无 |

- **加法 flow**：`d_density` 由 hash-grid + time 编码 MLP 输出，`Scale(0.001)` 限制幅度。
- **乘法 flow**：`m = sigmoid(linear + b_init)`，`b_init=4.0` 使 m 初始≈1（与 stage1
  满填充一致），ρ(x,t)=ρ_static·m(x,t)。
- 结论：乘法 flow 在 LPIPS/v_ssim/PSNR 上优于加法（40 例，RCA 20/20 全优），
  flow_fn（漏检）略升。详见 `dev_grid_views/stage1_2_ablation/stage2_ablation.md`。

## 运行示例

```bash
# Stage1 完整
pixi run python main.py fit --config configs/two_stage/stage1_full.yaml \
    --data.path <case_dir> -n <out> --overwrite_output

# Stage2 乘法（从 stage1 初始化，全 180 帧）
pixi run python main.py fit --config configs/two_stage/stage2_multiplicative.yaml \
    --data.path <case_dir> \
    --model.initialize_from outputs/asoca/l1/<case>_stage1 \
    --data.parser.init_args.spliter.init_args.end_frame 180 \
    -n <out> --overwrite_output
```

## 指标

- **Stage1 3D**：`dice/precision/recall/hd95/cldice/dist_avg_cl/hd95_cl` +
  `soft_dice/roc_auc/pr_auc`（阈值 0.0344）+ 形状拓扑 `NSD1/NSD2/assd/w1_len/n_branches`
  （`scripts/compute_shape_metrics.py`）。
- **Stage2 2D**：grid 验证集（9 phase × 10 视角 = 90 图）上的
  `psnr/ssim/lpips/v_psnr/v_ssim/flow_fp/flow_fn/label_l2`（`scripts/eval/stage2_grid_eval.py`）。
