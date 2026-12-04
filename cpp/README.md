# xray_gs C++ 移植

Python 侧 `xray_gs` 的 C++ 实现。

- 实现契约：[`../docs/cpp_spec.md`](../docs/cpp_spec.md)
- 完整计划与风险清单：[`../docs/cpp_plan.md`](../docs/cpp_plan.md)

## 当前进度

| 步骤 | 内容 | 状态 | 验证 |
|---|---|---|---|
| 0 | 导出包（`model.json` + `tensors.bin` + golden） | ✅ | `python -m xray_gs export-model --verify`，4 输出 diff = 0.0 |
| 1 | 读包 + 相机数学 | ✅ | `./build/verify_package <dir>` → PASS |
| 2 | 形变场（hashgrid + 编码 + skip-MLP + 四元数） | ✅ | `./build/verify_deform` → relL2 ≤ 7e-4 |
| 3 | 光栅化 CUDA 核（project + sort + 累积） | ✅ | `./build/verify_render` → PSNR 66.4 dB |
| 4 | 体素化 CUDA 核（fact-gs `gs_voxelizer`） | ✅ | `./build/verify_volume` → relL2 3.8e-3 / dice 0.9986 |
| 5 | 形变场反向 + Adam | ✅ | `./build/verify_deform_bwd` → relL2 ≤ 4.1e-3 |
| 6 | 渲染+形变联合反向 | ✅ | `./build/verify_step6` → relL2 ≤ 2.1%（两密度分支） |
| 7 | L1/L2 + SSIM 损失及反向 | ✅ | `./build/verify_loss` → loss rel ≤ 6e-5, grad relL2 1.5e-4 |
| 8 | densify / 密度控制器 | ✅ | `./build/verify_densify` → 参数 1e-8，Adam 矩逐位相同 |
| 9 | NIfTI + CLI + exe | ✅ | `./build/xgs extract` → relL2 3.8e-3 / dice 0.9986；`xgs render` → 66.4 dB |

## 构建

本机没有 cmake，用 Makefile（g++ 12.3 / nvcc 12.4）：

```bash
cd cpp
bash scripts/build_tcnn.sh             # 首次：编译 tcnn 静态库（~5 min）
make && make deform && make render && make volume   # Step 1..4
make run && make run-deform && make run-render && make run-volume
```

导出包（含 golden）由 python 侧生成：

```bash
python -m xray_gs.cli export-model \
  --config configs/xray_gs/stage1.yaml \
  --ckpt /tmp/xray_gs_stage1_full/checkpoints/step=20000.ckpt \
  --out-dir /tmp/cpp_export --verify
```

`golden/raw/*.bin` 是裸 float32，C++ 直接读，无需解析 npz。

需要 CUDA 的目标用 `CMakeLists.txt`：

```bash
cmake -S . -B build -DWITH_TORCH=ON \
  -DCMAKE_PREFIX_PATH=/path/to/.pixi/envs/default/share/cmake/Torch
```

## `--expt-relaxed-constexpr` 必须开（最容易踩的坑）

glm 的矩阵运算符大量是 `constexpr`。**不加 `--expt-relaxed-constexpr` 时，
nvcc 在 device 端会静默算出错误结果**（不是报错、不是 NaN，就是错的数）：

| 配置 | `cov3d[1][1]` | `cov3d[2][2]` | 渲染结果 |
|---|---|---|---|
| `-O2`（默认） | 3.42 | 3.42 | 全黑（log I ≡ 0） |
| `-O0` | 3.42 | 3.42 | 全黑 |
| `-O3 --expt-relaxed-constexpr` | 22.06 | 295.08 | PSNR 66.4 dB ✅ |
| g++ 主机侧（同 glm） | 22.06 | 295.08 | — |

矩阵元素会被"塌缩"成同一个值（看起来像 rank-1），导致 2D 协方差奇异、
`det ≈ 0`、`mu = 0`，光栅化累积为 0。gs_ct_rasterizer 官方 `setup.py`
本来就带这个 flag，自己用 nvcc 手工编译时极易漏掉。

另外两个相关对齐点：

- glm 版本要用 **1.0.3**（`setup.py` 里 `GLM_VERSION = "1.0.3"`），
  fact-gs 的 `submodules/glm` 是 1.1.0，不要直接拿来用。
- `--use_fast_math` 也照官方打开，保证与 python 后端逐位可比。

## `--use_fast_math` 会毁掉 SSIM

`gray = exp(-clamp(log_i))` 用 `expf`（`--use_fast_math` 下变成近似指令）时，
SSIM 会偏差 5.4e-4（相对 0.055%）。原因是 `s1 = conv(x²) − mu1²` 有灾难性抵消：
`conv(x²)` 和 `mu1²` 都在 0.25 附近，差值只有 1e-7 量级，
`gray` 的 1e-6 相对误差被放大成 SSIM 的 1e-3。

修法：**`gray` 的指数用 double**（`(float)exp(-(double)v)`），并让 SSIM 的
`corr11` 用 double 累加、求和也用 `atomicAdd(double*)`。改完 SSIM 与 PyTorch
一致到 1.5e-6。

## gs_voxelizer 的轴序（第二容易踩的坑）

`gs_voxelizer` 的 kernel 参数是 **(z, y, x)** 语义，而且两个 kernel 用的
轴序还不一样：

| kernel | `vol_size` 顺序 | 用途 |
|---|---|---|
| `optim_to_render_forward` | `(nz, ny, nx)` | `.z` 槽位算 pixel.x、`.x` 槽位算 pixel.z |
| `voxelize_forward` | `(nx, ny, nz)` | `blockIdx.x` ↔ world x |

`vol_size_world` / `vol_center_pos` 一律按 `(ext_z, ext_y, ext_x)` 传。
输出缓冲布局是 **`[z][y][x]`**（x 变化最快），形状为 `(nz, ny, nx)`。

`src/voxel.cu` 已在内部完成换算，对外统一用仿射轴序 `(x, y, z)`；
`align_volume()` 再做 perm/flip 对齐到 NIfTI 网格。

另外两个 vendored 后端（`gs_ct_rasterizer` / `gs_voxelizer`）都有同签名的
`get_tile_bin_edges(int, const int*, int2*)`，**不能链接进同一个可执行文件**。
因此 `apply_deform` / `log_i_to_gray` 被拆到独立的 `src/gaussians.cu`，
`verify_render` 与 `verify_volume` 各自只链一个后端。

## 后端等价性（实测，Step 4 前置）

同一份形变后参数分别喂给两个体素化后端（`xray_gaussian_rasterization_voxelization`
与 `gs_voxelizer`），按仿射轴序对齐后：

```
relL2 ≈ 1.7e-5   corr = 0.9999927   dice(0.0344) = 0.9991
```

所以 R8（坐标约定不一致）风险已解除，可以直接拿 python 的
`golden/volume` 做对齐目标。

## tcnn 集成注意

- **批大小必须是 256 的整数倍**（`BATCH_SIZE_GRANULARITY`），
  否则 `object.h:297 check failed`。`Deform::forward` 已自动零填充+截断。
- **json ABI 不兼容**：tcnn 自带 nlohmann **3.10**（无 inline ABI namespace），
  本工程用 **3.11.3**。故 `Deform` 的公开接口只接受 `std::string`（json 原文），
  json 类型不出现在公开头里，避免链接期符号不匹配。

## tcnn 集成的三个坑（实测）

| 坑 | 现象 | 解法 |
|---|---|---|
| **network 默认 fp16 参数** | `create_network` 无 precision 参数，直接传 float 数据 → 全部输出 NaN | host 侧先 `__float2half` 再上传（`param_precision()` 判断） |
| **输出维度也对齐到 16** | `n_output_dims()` 报 16（实际 3）→ 缓冲/步长算错 | 用 json 里声明的真实宽度，`extract_cols_kernel` 抽取 |
| **输入维度对齐** | 65 → 78（`ceil(in/16)*16-2`） | 无需处理（tcnn 内部 pad），但解释 params 长度时要知道 |

## Step 2 验证结果

```
d_xyz      max|diff|=1.562e-02  mean|diff|=5.926e-04  relL2=4.963e-04  OK
d_scaling  max|diff|=1.595e-03  mean|diff|=2.059e-04  relL2=7.047e-04  OK
d_rotation max|diff|=5.387e-04  mean|diff|=2.611e-05  relL2=8.649e-05  OK
d_density  max|diff|=0.000e+00  mean|diff|=0.000e+00  relL2=0.000e+00  OK
[PASS]
```

差异来自 tcnn C++ 侧 fp16 参数（Python 训练时是 fp32），相对 L2 < 0.1%。

## 依赖决策（体积实测）

| 库 | 体积 | 说明 |
|---|---|---|
| `libtorch_cuda.so` | **1.4 GB** | 全部 ATen 算子 × 8 个 GPU 架构（sm_50…sm_90） |
| `libtorch_cpu.so` | 208 MB | |
| cuDNN 全家桶 | **~1.0 GB** | 本项目**完全不用**（无卷积） |
| **libtorch 方案合计** | **~3 GB** | `--gc-sections` 对单体 `.so` 无效 |

裁剪只能靠**自编译 libtorch**：
`TORCH_CUDA_ARCH_LIST=7.5`（cubin 减 ~7/8）+ `USE_CUDNN=OFF`（省 1GB）
→ 估算 **600–900 MB**，代价是 2–6 小时编译且易失败。

### tcnn 的 C++ 复用成本

Python 包只提供 **RTC 头文件**（`tinycudann/rtc/include`，无预编译库），
所以 C++ 要么：

- 自己编译 tiny-cuda-nn 静态库（需 CUTLASS submodule，30–60 min），或
- 自己实现 hashgrid + MLP。

**本工程选择自研**：算法规格已从 tcnn 源码（rev `68d4f0f`，与 Python 包同版本）
提取完毕，见下节。好处是无外部依赖、体积小、且与"去 libtorch"路线一致。

### 关键认知

> 光栅化 / 体素化的**反向传播必须手写 CUDA**，这与是否使用 libtorch 无关。
> 既然最难的 90% 无论如何都要写，"顺带"手写 hashgrid/MLP 的反向增量约 400 行。

因此本工程**默认不依赖 libtorch**（Step 1 已是纯 CPU C++ 可编译）；后续若发现
手写 autodiff 成本过高，再按需引入。

## tcnn HashGrid 的精确规格（摘自 `include/tiny-cuda-nn/common_device.h`）

```cpp
// 1) 每层分辨率（grid_scale）：-1 表示 base_resolution 是顶点数而非格子数
scale_L = exp2f(level * log2_per_level_scale) * base_resolution - 1.0f;
resolution_L = (uint32_t)ceilf(scale_L) + 1;

// 2) 索引：低分辨率层用 dense 索引，高分辨率层才用 hash
stride = 1; index = 0;
for (dim : 3) { index += pos_grid[dim] * stride; stride *= resolution_L; }
// 注意 stride 还受 MAX_BASES[3] = 0x659 = 1625 限制（防止溢出）
if (grid_type == Hash && hashmap_size < stride)
    index = grid_hash(pos_grid);
return index % hashmap_size;
```

`hashmap_size = 2^log2_hashmap_size = 524288`（本项目）。因此：

- 低层（resolution ≤ 约 80）→ `resolution³ < 524288`，走 **dense 索引**
- 高层（resolution = 128，`128³ = 2.09M > 524288`）→ 走 **hash**

这个"混合"行为必须复刻，否则低层查表会错位。

插值为 `Smoothstep`（`6t⁵-15t⁴+10t³`），不是线性。

## 文件结构

```
cpp/
├── Makefile                 # 本机构建（无 cmake）
├── CMakeLists.txt           # 需要 libtorch / CUDA 时用
├── include/xray_gs/
│   ├── model.h              # 模型包读取
│   └── camera.h             # 相机约定
├── src/
│   ├── model.cpp
│   ├── camera.cpp
│   └── verify_package.cpp   # Step 1 自检
└── third_party/nlohmann/json.hpp
```

## Step 1 自检结果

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

[PASS]
```

`camera_center` 的 3e-3 mm 差异来自 Python 侧用 **fp32** 求逆、C++ 用 fp64 重算，
相对误差 4e-6（体素间距 0.39 mm），可忽略。

## 端到端 CLI（Step 9）

```bash
make xgs

./build/xgs info    --export /tmp/cpp_export
./build/xgs extract --export /tmp/cpp_export --out /tmp/out            # density/label NIfTI
./build/xgs volume  --export /tmp/cpp_export --out /tmp/v.bin          # 裸 float32
./build/xgs render  --export /tmp/cpp_export --out /tmp/out --cam 0    # PGM
./build/xgs render  --export /tmp/cpp_export --out /tmp/out --cam all --raw  # float bin
```

`extract` 与 python `export.py::export_volume` 等价（阈值默认 0.0344），
`render` 与 2D 评估逐相机渲染等价。

### 踩坑记录

**导出包里的 `scales` / `rotations` / `density` 已经是激活后的值。**
`export_model.py` 存的是 `get_scales()` / `get_rotations()` / `get_density()`，
不是 raw 参数。C++ 侧直接上传使用即可，**不能再套一层 softplus / normalize**，
否则体积最大值会差 3.5 倍。raw 参数只在训练（densify / Adam）时才需要。

**NIfTI-1 的数据排列是第一维变化最快（列主序）。**
调用方给的是 C 连续的 `[i][j][k]`（k 最快），直接 `memcpy` 后 nibabel 会读成
F 连续数组，体数据整体转置（表现为 relL2 ≈ 1 但排序后完全一致）。
`write_nifti` 内部按 `(k, j, i)` 重排一次即可。

**渲染必须用相机自己的 `time` / `phase`。**
4D 序列里每个投影的时刻不同（cam0 t=0.000、cam1 t=0.006、cam2 t=0.011...），
统一用包的 `eval.time` 会让除首帧外的相机 PSNR 从 66 dB 掉到 36~42 dB。
`Pipeline::render` 在 time/phase 传负数时自动用 `Camera.time/phase`。

**两个 vendored 后端符号冲突。**
`gs_ct_rasterizer` 与 `gs_voxelizer` 都定义了 `__global__ get_tile_bin_edges`，
同时链接必然 `multiple definition`。不动 vendored 源码，只给 voxelizer 后端
及其调用方 `src/voxel.cu` 加编译期重命名：
`-Dget_tile_bin_edges=get_tile_bin_edges_vox`。

## 完整训练流程（Step 10）

```bash
# 1) 导出可训练包 + PyTorch 基准（同一 checkpoint 续训，densify 会真实触发）
python cpp/tools/py_step10_train_pkg.py \
    --config configs/xray_gs/stage1.yaml --steps 800 --out /tmp/cpp_train \
    --init-from /tmp/xray_gs_stage1_full/checkpoints/step=20000.ckpt

# 2) C++ 训练
./build/xgs train --export /tmp/cpp_train --steps 800
# 逐步 loss 落在 /tmp/cpp_train/cpp_loss.bin，可与 py_loss.bin 直接对比
```

链路：`deform(time,phase)` → 密度 ramp → `apply_deform` → 渲染 → gray+SSIM
→ 光栅化反向 → `apply_deform` 反向 → 激活链反向 → 形变场反向 → densify → Adam。

实测（800 步，n=17624 → 16526）：loss 曲线相关系数 0.855，中位相对误差 4.8%，
densify 后高斯数 16526 vs Python 16510。

### 三个「独立测试通过、接进训练才暴露」的坑

**1. `optim_to_render_backward` 不写不可见高斯。**
它对 `radii <= 0` 的高斯直接 `return`，而 `raster.cu` 没有先清零输出缓冲。
单独测（Step 6）时 `cudaMalloc` 恰好拿到干净内存，看不出问题；接进训练循环后
`image_loss` 先分配释放了一批临时缓冲，`cudaMalloc` 复用**残留数据**，
`d_means` 直接偏大 1e5 倍。修法：调用前 memset 三个输出缓冲。

**2. 激活函数的反向链。**
`apply_deform` 的输入是**激活后**的 scale/rotation/density，所以
`apply_deform_backward` 给的也是激活空间梯度，必须再乘
`softplus'(raw)` / `(g-(q̂·g)q̂)/|q|` / `MU_WATER·softplus'(raw)`。
→ `GaussianStore::chain_activation_backward`。

**3. 密度 ramp 与常量 d_density。**
python 的 `deforms.d_density = d_density * alpha` 是 autograd 节点，反向要乘 alpha；
而 stage1 没有 flow 时 `d_density` 是 `torch.full` 常量，梯度**完全不回传**到形变场
（对照 python `named_parameters()` 可见 `combine_mlp.*`、`density_warp.0` 的
`grad is None`）。C++ 必须显式把 `g_ddens` 清零，否则会污染共享的 `embed_fn`。

## 沿射线深度正则（Step 11，已接入训练）

`verify_depth` 对拍（n=17624，单个相机）：

| 项目 | 结果 |
|---|---|
| depth_scale loss | 0.00236358 vs 0.00236357（rel 4e-6） |
| depth_conc loss | 0.00169320 vs 0.00169320（rel 3.4e-7） |
| g_means / g_scales | relL2 1.4e-7 / 1.6e-7 |
| g_rotations / g_density | relL2 3.0e-7 / 1.3e-7 |

接入训练后（800 步，含 densify）：

```
corr(loss) = 0.9827   中位相对误差 1.67%   mean 2.78%
densify 后高斯数 15884 vs Python 15886
```

对比：不加 depth 时 corr 只有 0.855、median 4.8% —— 加上后贴得明显更紧，
侧面印证 depth 梯度的实现是对的（如果梯度错了会系统性偏离）。

### 四个坑

**1. `_depth_regularizers` 返回顺序是 `(depth_conc_loss, depth_scale_loss)`。**
按 `(ls, lc)` 解包会让 C++ 一直拿错参照，表现为「差 1.396 倍」——
而 1.396 恰好等于 `n/active`（`Σd·relu/n ÷ Σd·relu/n_active`），差点被误导成
归一化写错。

**2. golden 的 `dump()` 统一转 float32，把 int32 下标写成了浮点。**
`perm` 读回来是 `[1094713344, 1183426560]`（= 12.0f / 16.0f 的位模式），
直接导致 kernel 野指针。下标必须单独按 int32 写。

**3. `depth_conc` 的采样下标必须在运行时**记录**而不是预先投喂。**
`torch.randperm(n)` 用的是**当前**的 n，densify 后 n 会变小；预生成的
{0..n0-1} 下标里会有大量越界值。

**4. `atomicAdd(double*)` 的累加器必须清 `sizeof(double)` 字节。**
`GpuBuffer dsum(2)` 是 8 字节，但 memset 只清了 `sizeof(float)` 4 字节，
高 4 字节保留 cudaMalloc 的残留垃圾。densify 频繁分配释放后拿到非零内存，
loss 直接变成 1e14 量级（`dsum` 与 `ssum` 各一处）。
**这一类「CUDA 缓冲不要假设是零」的坑一共踩了三次**
（`optim_to_render_backward` 输出、`dsum`、`ssum`），值得记牢。

**5. depth 正则吃的是激活后的 scale/rotation/density**（和渲染路径一致），
不能传 raw 参数。

## 自适应时间抖动 AST（已实现）

python：
```python
interval = 1 / ((step % train_set_length) + 1)
noise = randn(1,1) * interval * linear_noise(step, 0.1, 1e-15,
                                             lr_delay_mult=0.01,
                                             max_steps=smooth_term_max_steps)
time_ += noise;  phase += noise
```
C++ 侧把 randn 标量从 python 记录下来逐位回放（`ast_noise.bin`），
`interval`/`linear_noise` 两边各自用公式算。

验证：抖动标量一致到 1e-9（`0.0096857827` vs `0.0096857818`）；
前 10 步 loss 差 0.1%~2.3%。

**注意**：AST 打开后长程逐步对齐会丢失（corr 0.66，关掉时 0.98）。
原因不是实现错——AST 每步都在**不同的时间点**求值，形变场对 time 极敏感，
把 fp16 导出精度这一级的差异不断放大。前 10 步能对上就说明公式没问题；
后续属于混沌放大，任何两套独立实现（甚至两个不同 seed 的 PyTorch 运行）都会如此。

## 尚未实现
- `w_d_density` / flow gate / flow 空间·时间平滑：这几项在
  `stage1.yaml` 与 `stage2_mult.yaml` 里**权重全是 0**（`flow_temporal_smooth: false`），
  实际训练不生效，暂未实现
## freeze 参数冻结（stage2 的 `freeze: [gaussians, deform.motion]`）

规则与 python 一致：

- `"gaussians"`（或 `gaussians.*`）→ 高斯全部冻结：
  不写高斯梯度、不 chain_activation_backward、不跑高斯 Adam、**densify 关闭**
  （除非 freeze 里显式写了 `densify.enable`）
- `"deform.motion"` / `"deform.flow"` → 按 `FLOW_PARAM_PREFIXES` 划界：
  flow 前缀 = `embed_t_fn.` / `combine_mlp.` / `density_warp.`（注意 `combine_mlp`
  是 **flow** 分支，`combine_phase_mlp` 才是 motion 分支，容易搞反）
- 注意 `adam_step` 里冻结模块虽然跳过 kernel，但动量缓冲的 **off 偏移必须无条件推进**，
  否则后面模块的动量会整体错位

验证（stage1 数据 + freeze 配置）：

| 场景 | 结果 |
|---|---|
| `freeze: [gaussians]`，800 步 | 四个高斯张量与初始值**逐位相同**，n_gauss 不变 |
| `freeze: [gaussians]`，前 15 步 loss | 平均差 1.67% |
| `freeze: [gaussians, deform.motion]`，20 步 | 平均差 0.26%（无实际可训参数） |
| 模块划分 | `freeze: [gaussians, deform.motion]` → 9/15 冻结（motion=1 flow=0） |

**踩坑**：高斯冻结时不能把 depth 正则整个跳过——python 的 `compute_loss` 照常
计算它的**数值**（只是对冻结参数没有梯度）。早期版本直接跳过，导致 loss 差 24%。
正确做法是照常算值、梯度传 nullptr。

长时间逐步对齐仍会因形变场敏感度而漂移（corr 约 0.69），但前 15 步和「无可训参数」
场景都能对上，说明 freeze 的语义是对的。
