# 与 PyTorch 的对齐记录

每一层都先和 Python golden 逐位对拍，再接进训练循环。

## 逐步验证

| 步骤 | 内容 | 验证结果 |
|---|---|---|
| 0 | 导出包（`model.json` + `tensors.bin` + golden） | `python -m xray_gs export-model --verify`，4 输出 diff = 0.0 |
| 1 | 读包 + 相机数学 | w2c max\|diff\| = 0；center rel 4e-6 |
| 2 | 形变场（hashgrid + 编码 + skip-MLP + 四元数） | relL2 ≤ 7e-4 |
| 3 | 光栅化 CUDA 核 | PSNR 66.38 / 66.53 / 66.56 dB |
| 4 | 体素化 CUDA 核 | relL2 3.84e-3，dice 0.9986 |
| 5 | 形变场反向 + Adam | relL2 ≤ 4.1e-3，参数梯度逐位相同 |
| 6 | 渲染 + 形变联合反向 | relL2 ≤ 2.1%（加 / 乘两密度分支） |
| 7 | L1/L2 + SSIM 及反向 | loss rel ≤ 6e-5，dL/dlog_i relL2 1.5e-4 |
| 8 | densify / 密度控制器 | 17624→18396（clone 808 / split 955 / prune 991），参数 1e-8，Adam 矩逐位相同 |
| 9 | NIfTI + CLI + 单可执行 | `extract` relL2 3.84e-3 / dice 0.9986；`render` 66.38/66.53/66.56 dB |
| 10 | 完整训练循环 | 800 步 corr 0.855，median 4.8% |
| 11 | 深度正则 | 800 步 corr 0.9827，median 1.67% |

## Step 1 自检输出

```
format        : xray-gs-model/1
gaussians     : 17624
volume size   : [512,512,224]
aabb          : min=[253,119,49] max=[411,331,198]
deform        : flow=0 mult=0 scene=[-150.0,150.0] max_rot=0.300
  embed_fn    : HashGrid 3 -> 52  params=10729536
cameras       : 180 个
  transpose(w2c) vs world_to_camera : max|diff| = 0.000e+00  OK
  -R^T*T         vs camera_center   : max|diff| = 3.042e-03 (rel 4.00e-06)  OK
```

`camera_center` 的 3e-3 mm 差异来自 Python 用 **fp32** 求逆、C++ 用 fp64 重算
（体素间距 0.39 mm），可忽略。

## Step 2 形变场前向

```
d_xyz      max|diff|=1.562e-02  mean|diff|=5.926e-04  relL2=4.963e-04
d_scaling  max|diff|=1.595e-03  mean|diff|=2.059e-04  relL2=7.047e-04
d_rotation max|diff|=5.387e-04  mean|diff|=2.611e-05  relL2=8.649e-05
d_density  max|diff|=0.000e+00  mean|diff|=0.000e+00  relL2=0.000e+00
```

差异来自 tcnn C++ 侧 fp16 参数（Python 训练时是 fp32），相对 L2 < 0.1%。

## 后端等价性（Step 4 前置）

同一份**形变后**参数分别喂给 `xray_gaussian_rasterization_voxelization`（Python）
与 `gs_voxelizer`（C++），按仿射轴序对齐后：

```
relL2 ≈ 1.7e-5   corr = 0.9999927   dice(0.0344) = 0.9991
```

所以「坐标约定不一致」这个风险已解除。

## Step 10 完整训练（800 步，n=17624 → 16526）

链路：`deform(time,phase)` → 密度 ramp → `apply_deform` → 渲染 → gray+SSIM
→ 光栅化反向 → `apply_deform` 反向 → 激活链反向 → 形变场反向 → densify → Adam。

```
corr(loss) = 0.855    中位相对误差 4.8%
densify 后高斯数 16526 vs Python 16510
```

## Step 11 深度正则（800 步，含 densify）

`verify_depth` 单步对拍（n=17624，单个相机）：

| 项目 | C++ | Python | 相对误差 |
|---|---|---|---|
| depth_scale loss | 0.00236358 | 0.00236357 | 4e-6 |
| depth_conc loss | 0.00169320 | 0.00169320 | 3.4e-7 |
| g_means / g_scales | — | — | relL2 1.4e-7 / 1.6e-7 |
| g_rotations / g_density | — | — | relL2 3.0e-7 / 1.3e-7 |

接进训练后：

```
corr(loss) = 0.9827   中位相对误差 1.67%   mean 2.78%
densify 后高斯数 15884 vs Python 15886
```

对比：不加 depth 时 corr 只有 0.855、median 4.8% —— 加上后贴得更紧，
侧面印证 depth 梯度实现正确（梯度错了会系统性偏离）。

## AST（自适应时间抖动）

python：

```python
interval = 1 / ((step % train_set_length) + 1)
noise = randn(1,1) * interval * linear_noise(step, 0.1, 1e-15,
                                             lr_delay_mult=0.01,
                                             max_steps=smooth_term_max_steps)
time_ += noise;  phase += noise
```

C++ 把 randn 标量从 python 记录回放（`ast_noise.bin`），`interval` / `linear_noise`
两边各自按公式算。

- 抖动标量一致到 1e-9（`0.0096857827` vs `0.0096857818`）
- 前 10 步 loss 差 0.1%~2.3%
- **长程逐步对齐会丢失**（corr 0.66，关掉 AST 时 0.98）。这不是实现错：
  AST 每步都在不同时间点求值，形变场对 time 极敏感，fp16 导出精度这一级的
  差异会被不断放大。任何两套独立实现（甚至两个不同 seed 的 PyTorch 运行）
  都会如此。

## freeze

| 场景 | 结果 |
|---|---|
| `freeze: [gaussians]`，800 步 | 四个高斯张量与初始值**逐位相同**，n_gauss 不变 |
| `freeze: [gaussians]`，前 15 步 loss | 平均差 1.67% |
| `freeze: [gaussians, deform.motion]`，20 步 | 平均差 0.26%（无实际可训参数） |
| 模块划分 | `freeze: [gaussians, deform.motion]` → 9/15 冻结（motion=1 flow=0） |

长程逐步对齐仍会因形变场敏感度漂移（corr 约 0.69），但前 15 步和
「无可训参数」场景都能对上，说明 freeze 语义正确。

## 端到端：从零训练（stage1，20000 步）

10000 初始高斯 → 11735（densify 正常触发）。

| 指标 | 结果 |
|---|---|
| loss | 1.5837 → **0.0243** |
| gray L1 / SSIM | **0.0061** / **0.9875** |
| 训练视角 PSNR | **39.8 / 42.9 / 43.0 / 42.1 / 42.8 dB**，corr 0.997~0.9997 |
| 3D 密度体 vs PyTorch 参考 ckpt | corr **0.943**，dice **0.882**，前景 21544 vs 21429 体素 |

> 密度体的 relL2 / corr 达不到逐位一致是预期的：两边的 RNG 流不同
> （AST 噪声、depth 采样），长程会混沌发散 —— 与 AST 那条结论同源。
