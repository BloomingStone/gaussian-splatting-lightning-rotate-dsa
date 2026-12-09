# X-ray / DSA Gaussian Splatting（`xray_gs`）

基于 **3D Gaussian Splatting** 的旋转 X 射线（rotational X-ray / DSA）造影重建，支持两类任务：

| 任务 | 说明 | 配置 |
|---|---|---|
| **静态重建（stage1）** | 从一圈投影重建三维密度体 + 平滑形变场 | `configs/xray_gs/stage1.yaml` |
| **动态重建（stage2）** | 在 stage1 基础上学习碘造影剂随心动相的流动 | `configs/xray_gs/stage2_mult.yaml` |

两者**共用同一套训练代码**（`xray_gs/trainer.py`），差异只在配置：
`init_from`（是否从已有 ckpt 初始化）+ `freeze`（冻结哪些参数）+ `enable_flow`（是否启用 flow 分支）。
"联合训练"只是 `init_from: null` + `freeze: []` + `enable_flow: true` 的同一条路径。

---

## 1. 目录结构

```
xray_gs/
├── config.py        # 全部配置（dataclass + yaml），无 class_path / 插件层
├── data/
│   ├── meta.py      # rotate_dsa.json + 3D label 解析
│   ├── cameras.py   # 相机几何（R/T/内参/时间/相位 → 投影矩阵）
│   ├── dataset.py   # 训练集 / grid 验证集
│   ├── build.py     # DataLoader 构建
│   └── cloud.py     # 初始点云采样
├── core/
│   ├── encodings.py # 位置编码 / 相位编码
│   ├── network.py   # tinycudann hashgrid + MLP 工厂
│   ├── gaussians.py # 高斯参数（means/density/scales/rotations）
│   ├── deform.py    # 形变场（motion 分支 + 造影剂 flow 分支）
│   ├── renderer.py  # X 射线光栅化 + 体素化
│   └── densify.py   # 自适应密度控制
├── losses/          # SSIM / L1 / 各类正则
├── metrics3d.py     # 3D 分割 + 形状 + 拓扑指标
├── trainer.py       # 训练主流程（含 ckpt 存取）
├── train.py         # train(cfg) / train_from_file(path)
├── evaluate.py      # evaluate_3d / evaluate_2d
├── export.py        # 导出 density/label NIfTI
├── viewer.py        # viser 网页可视化
└── cli.py           # python -m xray_gs {train,export,eval,viewer}

configs/xray_gs/     # 新格式配置（stage1 / stage2）
configs/two_stage/   # 历史实验配置归档（legacy 格式，仅供参考）
tests/               # 16 个测试（config / data / core / 集成）
tests/golden/        # 回归基准（相机 / deform / render）
scripts/             # make_golden.py / verify_stage1_metrics.py / asoca_results/
```

## 2. 环境安装

```bash
pixi install          # 建 .pixi/envs/default
```

关键依赖：`pytorch-gpu` / `tinycudann`（hashgrid）/ `xray_gaussian_rasterization_voxelization`（CUDA 光栅器+体素化器）/ `monai` / `nibabel` / `scikit-image` / `viser`。

> 本项目**不再依赖 PyTorch Lightning**（旧 `internal/` 已删除，历史见 git）。

## 3. 快速开始

```bash
# stage1：静态重建
pixi run python -m xray_gs train --config configs/xray_gs/stage1.yaml

# stage2：加载 stage1 ckpt，冻结高斯+运动场，只学造影剂 flow
pixi run python -m xray_gs train --config configs/xray_gs/stage2_mult.yaml \
    --init-from outputs/xray_gs/stage1/checkpoints/step=20000.ckpt

# 联合训练（从头同时学 motion + flow）
pixi run python -m xray_gs train --config configs/xray_gs/stage2_mult.yaml \
    --init-from "" --out-dir outputs/xray_gs/joint
```

导出的 `density_*.nii.gz` / `label_*.nii.gz` 写在 `--out-dir`：

```bash
pixi run python -m xray_gs export --config configs/xray_gs/stage1.yaml \
    --ckpt outputs/xray_gs/stage1/checkpoints/step=20000.ckpt --time 0.5 --phase 0.0

pixi run python -m xray_gs eval --config configs/xray_gs/stage1.yaml \
    --ckpt outputs/xray_gs/stage1/checkpoints/step=20000.ckpt --max-batches 20

pixi run python -m xray_gs viewer --config configs/xray_gs/stage1.yaml \
    --ckpt outputs/xray_gs/stage1/checkpoints/step=20000.ckpt --port 8080
```

每次训练会把实际生效配置写到 `<out_dir>/run_config.yaml`。

## 4. 数据目录

```
<data_dir>/
├── rotate_dsa.json          # C 臂几何 + 旋转参数 + 逐帧 time/phase
├── coronary_label.nii.gz    # 3D 血管标签（评估用）
├── rotate_dsa/              # 按文件名排序的投影帧（PNG 或 DICOM）
├── label/                   # 可选：投影帧的 PNG 掩码
└── grid/                    # 可选：多视角 x 多相位验证集
    └── frame_000_phase_0.000/ ...
```

由于 XA C-arm 成像与重建使用的透视相机几何约定不同，`XA_IMAGE_MODE` 默认开启。
加载时，训练和验证的投影图像及对应二维掩码都会沿图像竖直轴左右镜像。
如果图像已按透视相机的约定存储，在训练和评估命令前加上 `XA_IMAGE_MODE=0`。

DICOM 输入可通过 `pip install -e '.[dicom]'` 安装解码依赖。使用逐帧文件时，每个
`.dcm` 或 `.dicom` 对应一张灰度投影，文件名顺序应与相机元数据一致。目录中有 PNG 时优先使用 PNG。

对于 `data/generated_test_data/simulated_xa`，将 `data.data_dir` 指向其 `LCA` 或
`RCA` 子目录。加载器从 `rotate_dsa.dcm` 读取多帧投影时间、机架角度和探测器几何。
直接使用后半段造影帧，保留背景和原始灰度方向。没有 `grid/` 时，使用同一序列中的留出帧做验证。

在后半段等距抽帧，用灰度的第 0.1 和 99.9 百分位估计黑白参考点，全序列共用同一组参考值。
归一化透射强度 `I` 再映射为 `I ** alpha`，等价于将 `I = exp(-τ)` 中的光学厚度
`τ` 乘以 `alpha`。可通过 `data.xa_intensity_alpha` 调整，默认 `0.4`。
设为 `auto` 时，从采样帧中央区域的灰度直方图估计主峰，避开接近黑白端点的像素。
自动模式将主峰映射到约 `0.35`，把计算出的 `alpha` 限制在 `[0.15, 3.0]`，无明显主峰时
使用 `0.4`。同一序列的全部帧共用估计值。
模拟数据生成时先计算 `exp(-0.9 * raw)`，再用分位数插值映射为 16 位灰度。
生成器未在 DICOM 中保存插值表，因此加载时采用上述近似标定。

心率取同目录 `EXG.txt` 或 `ECG.txt` 中有效 `nHeartRate` 记录的中位数。首个造影帧设为
`time_s = 0` 和 `phase = 0`，后续相位为 `(time_s * bpm / 60) % 1`。多帧示例采用
PA 相机约定，并以等中心视野初始化重建体积。

可从 XA 的 RAW 文件按模拟器导出 PNG 的方式生成训练灰度。在 YAML 中设置：

```yaml
data:
  data_dir: data/generated_test_data/simulated_xa/LCA
  read_raw: true
  raw_path: data/generated_test_data/simulated_xa/LCA/rotate_dsa.raw
```

`raw_path` 相对于运行目录解析，省略时使用 `data_dir/rotate_dsa.raw`。RAW 是无头的小端
float32，按帧、行、列连续存储，接受仅含造影帧的文件或与 DICOM 帧数相同的文件。
开启后只读取 DICOM 头部，帧时序、相位、几何和镜像约定沿用 XA 加载路径。作为临时修正，
RAW 先经过 `exp(-τ)` 和 `gamma=0.1`，再用完整造影序列的第 0.01 和 99.9 百分位
归一化并量化到 8 位。训练和 2D 验证使用预处理后的灰度，`xa_intensity_alpha` 仅用于 DICOM 像素。

`DataConfig` 关键项：

| 字段 | 说明 |
|---|---|
| `data_dir` | 数据根目录 |
| `start_frame` / `end_frame` | 训练帧区间 |
| `use_grid_val` | 用 `grid/` 做验证集（否则按 `val_ratio` 从尾部切） |
| `grid_phase_stride` | grid 里每隔多少相位取一帧验证（20 → 9 相位 × 10 视角 = 90 张） |
| `num_points` | 随机初始化的高斯点数 |

## 5. 配置说明

配置文件是**纯 yaml → dataclass**，未知字段会报错（避免拼写错误被静默忽略）。

### TrainConfig

| 字段 | 默认 | 说明 |
|---|---|---|
| `out_dir` | — | 输出目录（ckpt / run_config.yaml / export） |
| `init_from` | `null` | `null`=随机初始化；`path`=加载 ckpt 或含 `checkpoints/` 的目录。**只加载权重，`global_step` 归零** |
| `freeze` | `[]` | 冻结的参数前缀。支持语义 token：`gaussians`、`deform.motion`（非 flow 分支全部）、`deform.flow` |
| `max_steps` | 20000 | 总训练步数 |
| `seed` | 42 | 随机种子 |
| `log_every` / `val_every` / `val_batches` | 500 / 5000 / 10 | 日志、验证频率与验证 batch 数 |
| `save_iterations` | `[max_steps]` | 在这些步数保存 ckpt |

### DeformConfig（形变场）

| 分组 | 字段 |
|---|---|
| hashgrid | `x_multires=13`、`log2_hashmap_size=19`、`base_resolution=16`、`n_features_per_level=4`、`max_resolution=128` |
| 组合网络 | `combine_layers=4`、`combine_W=128`、`t_phase_combined=False` |
| 时间/相位编码 | `t_multires=6`、`phase_multires=4`、`phase_periodic=True` |
| 形变约束 | `max_rotation=0.3`、`d_scaling_min=-0.5` |
| flow 分支 | `enable_flow`、`flow_multiplicative`、`flow_init_bias=4.0`、`flow_learnable_bias`、`flow_temporal_smooth`、`flow_temporal_eps=0.05` |

motion 分支 = `embed_fn` / `xyz_warp` / `scaling_warp` / `axial_angle_warp` / `combine_phase_mlp`
flow 分支 = `embed_t_fn` / `combine_mlp` / `density_warp`

### LossConfig

`w_gray` / `w_ssim` / `rgb_diff_loss`、`w_d_density`（flow 幅值）、`w_flow_gate`+`flow_gate_quantile`+`flow_gate_sharpness`（flow 限制在高密度区）、`w_flow_spatial_smooth`+`flow_smooth_k`+`flow_smooth_sample`、`w_flow_temporal_smooth`、`w_depth_conc`+`depth_conc_*`（深度一致性）、`w_depth_scale`+`depth_scale_tau`（沿射线尺度约束）

### DensifyConfig

`enable` / `interval=300` / `densify_from_iter=500` / `densify_until_frac=0.8` / `grad_percentile=0.98` / `max_n_gaussians=1e6` / `enable_reset` / `reset_*`
（冻结高斯时自动关闭）

### GaussianOptConfig / DeformOptConfig

`means_lr_init=1e-5`、`means_lr_final=1.6e-6`（指数衰减）、`density_lr=0.02`、`scales_lr=0.005`、`rotations_lr=0.001`；形变 `lr=1e-3`、`flow_lr`、`lr_final_factor=0.002`、`enable_ast=True`（axial 角度抑制）

## 6. 输出产物

```
<out_dir>/
├── run_config.yaml               # 实际生效配置
├── checkpoints/step=N.ckpt       # state_dict（键名兼容旧实现：gaussian_model.gaussians.* / renderer.deform_model.*）
└── export/density_t0.500_p0.000.nii.gz
    export/label_t0.500_p0.000.nii.gz
```

## 6.5 评估指标

`python -m xray_gs eval` 一次输出 2D + 3D 全部指标（`--2d` / `--3d` 可单独选）。

**3D**（`evaluate_3d`，与旧 `scripts/eval/compute_shape_metrics.py` 逐项一致）

| 分组 | 指标 | 说明 |
|---|---|---|
| 分割 | `seg/dice` `precision` `recall` `hd95` | 体素级重叠与表面距离 |
| | `seg/cldice` `dist_avg_cl` `hd95_cl` | 中心线 Dice / 中心线平均距离 / HD95 |
| 密度 | `density/soft_dice` `roc_auc` `pr_auc` | 连续密度体质量 |
| 形状 | `shape/NSD1` `shape/NSD2` `shape/assd` | τ mm 容差表面 Dice（对轻微错位宽容）/ 平均对称表面距离 |
| 拓扑 | `topo/n_endpoints` `n_junctions` `n_branches` `branch_len_mean` `w1_len` | 中心线骨架的血管树结构，对全局刚体平移不敏感 |
| GT 参考 | `gt/n_endpoints` `gt/n_junctions` `gt/n_branches` `gt/branch_len_mean` | 便于对比预测的树结构 |

> **`hd95` 口径注意**：旧实现把 `np.diag(affine)[:3]`（**含负号**）直接传给 monai 的
> `compute_hausdorff_distance`，负 spacing 会让距离变换错乱，输出 ≈25mm 的伪值；
> 新实现用 `np.abs(spacing)`，同一预测得到 ≈0.84mm。因此**历史记录的 `hd95`
> 与现在不可比**，评审建议以 `NSD` / `ASSD` / `dist_avg_cl` / `cldice` 为主。
> （`dice` / `cldice` / `roc_auc` / `pr_auc` 不受 spacing 符号影响。）
>
> 3D 指标默认裁剪到 label 包围盒再算（与旧独立评估脚本做法一致）；已验证裁剪与
> 未裁剪在 `abs` spacing 下结果完全相同，裁剪只为加速。

**2D**（`evaluate_2d`，与旧 `scripts/eval/compute_artifact_metrics.py` 逐项一致）

| 分组 | 指标 | 说明 |
|---|---|---|
| 整体 | `2d/psnr` `2d/ssim` | 整图重建质量 |
| 血管区域 | `2d/v_psnr` `2d/v_ssim` `2d/v_l1` | **label 掩码内**计算，冠脉在整图中占比极小，这组才反映血管重建质量 |
| 伪影 | `2d/edge_sharpness` | GT 强边缘处梯度比，偏低 = 错位 / 重影 / 模糊 |
| | `2d/spike_score` | 背景高频能量比，偏高 = 针状尖刺 |
| | `2d/ghost_score` | 边缘法向剖面暗谷比例，>0 = 重影 |
| | `2d/edge_contrast` | 边缘对比度比，<1 = 欠重建模糊 |

```bash
# 全部指标
pixi run python -m xray_gs eval --config configs/xray_gs/stage1.yaml \
    --ckpt <ckpt> --json outputs/eval_stage1.json

# 只要 3D，多阈值 + 自定义 NSD 容差
pixi run python -m xray_gs eval --config ... --ckpt <ckpt> --3d \
    --threshold 0.02 0.0344 0.05 --tau 1.0 2.0
```

## 7. 测试

```bash
pixi run test          # 或 .pixi/envs/default/bin/python -m pytest tests/ -q
```

- `test_xray_gs_config.py`：配置加载 / 未知字段拒绝 / 默认值
- `test_xray_gs_data.py`：相机矩阵 vs `tests/golden/cameras.npz`（旧实现生成，atol 1e-6/1e-5）、数据集划分
- `test_xray_gs_core.py`：deform（3 种模式）与 render vs golden 基准（atol 1e-5）
- `test_xray_gs_integration.py`：训练→导出→指标 端到端、ckpt 存读往返

golden 基准由 `scripts/make_golden.py` 生成；这些数值此前已与旧实现逐项对齐（`allclose 1e-5`），固化成文件后可在无 legacy 代码的情况下继续做回归保护。

## 8. 精度验证（新实现 vs 旧实现）

`example_grids` 上 stage1 训练 20000 步（约 30 min / 2080Ti）：

| 指标 | 新实现 | 旧实现 | 差异 |
|---|---|---|---|
| dice | 0.6984 | 0.7028 | −0.63% |
| cldice | 0.7649 | 0.7820 | −2.18% |
| hd95 ¹ | 25.28 | 25.40 | −0.49% |
| pr_auc | 0.7707 | 0.7585 | +1.62% |
| roc_auc | 0.9867 | 0.9777 | +0.92% |
| soft_dice | 0.4585 | 0.4362 | +5.12% |
| dist_avg_cl | 0.8069 | 1.0526 | −23.3%（更优） |
| hd95_cl | 2.152 | 3.851 | −44.1%（更优） |

¹ `hd95` 这一行是用**旧实现的负 spacing 约定**复算得到的，仅用于证明新实现能逐位复现
旧行为；采用正确的 `abs(spacing)` 后同一预测的 `hd95` 是 0.84mm（见 §6.5 说明）。

复现命令：`scripts/verify_stage1_metrics.py --ckpt <stage1 ckpt>`。
训练日志：`loss 0.0594 → 0.0239`，val PSNR 28.54 / SSIM 0.9559，17624 高斯。

### 2D 指标（grid 验证集 90 张，`python -m xray_gs eval`）

| 指标 | 数值 | | 指标 | 数值 |
|---|---|---|---|---|
| `psnr` | 30.57 | | `v_psnr` | 28.81 |
| `ssim` | 0.9569 | | `v_ssim` | 0.8943 |
| `v_l1` | 0.0352 | | `edge_sharpness` | 1.030 |
| `spike_score` | 0.285 | | `ghost_score` | 0.0457 |
| `edge_contrast` | 1.053 | | | |

（`v_*` 为血管区域指标；`edge_sharpness`/`edge_contrast` 接近 1 表示与 GT
锐度相当，`ghost_score` 0.046 表示约 4.6% 的 GT 边缘剖面出现双边缘。）

### 3D 指标（裁剪到 label bbox，阈值 0.0344）

| 指标 | 值 | | 指标 | 值 |
|---|---|---|---|---|
| `dice` | 0.6984 | | `NSD1` | 0.9827 |
| `cldice` | 0.7655 | | `NSD2` | 0.9905 |
| `dist_avg_cl` | 0.8069 | | `assd` | 0.4049 |
| `hd95` | 0.8378 | | `n_branches` | 74（GT 66） |
| `pr_auc` | 0.7707 | | `n_junctions` | 28（GT 32） |
| `roc_auc` | 0.9867 | | `w1_len` | 3.576 |
| `hd95_cl` | 2.152 | | `branch_len_mean` | 12.20（GT 15.28） |

GT 骨架：18 端点 / 32 分叉 / 66 分支，平均分支长 15.28 mm。
这组数值与旧 `compute_shape_metrics.py` 在同一 volume 上**逐项完全一致**。

## 9. 交付 / C++ 重写要点

见 **[`docs/cpp_spec.md`](docs/cpp_spec.md)** —— 完整的 C++ 实现契约，包含：

- 模型导出包格式（`model.json` + `tensors.bin`）、张量清单与 offset 索引方式
- 形变场前向的逐步伪代码（hashgrid 归一化 / 时间与相位编码 / skip-MLP / 四元数）
- 相机矩阵约定（`world_to_camera` 是转置存储）
- 渲染的 Beer-Lambert 公式与 clamp 上下限
- 体素化的 affine 轴置换 + 翻转对齐
- 4 级验证清单与建议实现顺序

```bash
# 导出给 C++ 的包（含 golden 对齐数据），并自检契约自洽
python -m xray_gs export-model --config configs/xray_gs/stage1.yaml \
    --ckpt <ckpt> --out-dir export/cpp_stage1 --verify
```

**关键结论**：tiny-cudann 的参数**不需要理解内部布局** —— 用导出的 `config` 新建同配置
网络后整块拷贝 `params`，输出与原网络逐位一致（已验证 FullyFusedMLP / CutlassMLP /
HashGrid 三种）。所以 C++ 侧只需 `tcnn::create_network(cfg) + set_params(ptr)`。

真正必须自研的只有两个 CUDA 算子：

1. **X 射线光栅化**：3D 高斯投影到探测器平面 → 沿视线积分密度 → 返回 `log(I0/I)`，
   Python 侧再 `I = exp(-clamp(∫ρdz, 1e-3, 14))`。
2. **体素化**：3D 高斯直接写入体素网格（导出 `density_volume` 用）。

其余（相机几何、hashgrid+MLP 形变场、密度控制、损失、指标）都是纯数学/张量运算。
`core/renderer.py` 里那段仿射置换/翻转逻辑用于把体素化结果对齐到 NIfTI 的
`centering_affine`，重写时需一并移植。
