# 踩坑记录

都是「修好之后看起来本来就应该这样」的那些。按踩到的顺序排列。

## 1. `--expt-relaxed-constexpr` 必须开（最容易踩）

glm 的矩阵运算符大量是 `constexpr`。**不加这个 flag 时，nvcc 在 device 端会
静默算出错误结果**（不报错、不是 NaN，就是错的数）：

| 配置 | `cov3d[1][1]` | `cov3d[2][2]` | 渲染结果 |
|---|---|---|---|
| `-O2`（默认） | 3.42 | 3.42 | 全黑（log I ≡ 0） |
| `-O0` | 3.42 | 3.42 | 全黑 |
| `-O3 --expt-relaxed-constexpr` | 22.06 | 295.08 | PSNR 66.4 dB ✅ |
| g++ 主机侧（同 glm） | 22.06 | 295.08 | — |

矩阵元素会被「塌缩」成同一个值（看起来像 rank-1），导致 2D 协方差奇异、
`det ≈ 0`、`mu = 0`，光栅化累积为 0。

另外两个对齐点：

- glm 版本要用 **1.0.3**（fact-gs `setup.py` 里就写死 `GLM_VERSION = "1.0.3"`），
  `submodules/glm` 是 1.1.0，行为不同，不要直接用。
- `--use_fast_math` 照官方打开，保证与 Python 后端逐位可比。

## 2. `--use_fast_math` 会毁掉 SSIM

`gray = exp(-clamp(log_i))` 用 `expf`（fast-math 下是近似指令）时，SSIM 偏差
5.4e-4（相对 0.055%）。原因：`s1 = conv(x²) − mu1²` 有灾难性抵消，
`conv(x²)` 与 `mu1²` 都在 0.25 附近，差值只有 1e-7 量级，
`gray` 的 1e-6 相对误差被放大成 SSIM 的 1e-3。

修法：`gray` 的指数用 double（`(float)exp(-(double)v)`），SSIM 的 `corr11`
用 double 累加、求和用 `atomicAdd(double*)`。改完 SSIM 与 PyTorch 一致到 1.5e-6。

## 3. tcnn 集成的三个坑

| 坑 | 现象 | 解法 |
|---|---|---|
| **network 默认 fp16 参数** | `create_network` 无 precision 参数，直接传 float → 输出全 NaN | host 侧先 `__float2half` 再上传（判 `param_precision()`） |
| **输出维度也对齐到 16** | `n_output_dims()` 报 16（实际 3）→ 缓冲/步长算错 | 用 json 里声明的真实宽度，`extract_cols_kernel` 抽取 |
| **输入维度对齐** | 65 → 78（`ceil(in/16)*16-2`） | 无需处理（tcnn 内部 pad），但解释 params 长度时要知道 |

另外：

- **批大小必须是 256 的整数倍**（`BATCH_SIZE_GRANULARITY`），否则
  `object.h:297 check failed`。`Deform::forward` 已自动零填充 + 截断。
- **json ABI 不兼容**：tcnn 自带 nlohmann **3.10**（无 inline ABI namespace），
  本工程用 **3.11.3**。故 `Deform` 的公开接口只收 `std::string`（json 原文），
  json 类型不出现在公开头里，避免链接期符号不匹配。

## 4. gs_voxelizer 的轴序（第二容易踩）

见 [`architecture.md`](architecture.md#后端的轴序)。核心：
`optim_to_render_forward` 的 `vol_size` 是 `(nz,ny,nx)`，`voxelize_forward` 是
`(nx,ny,nz)`，两个 kernel 不一致。

## 5. 导出包的 `scales` / `rotations` / `density` 已经是激活后的值

`export_model.py` 存的是 `get_scales()` / `get_rotations()` / `get_density()`，
不是 raw 参数。C++ 侧直接上传使用，**不能再套一层 softplus / normalize**，
否则体积最大值会差 3.5 倍。raw 参数只在训练（densify / Adam）时才需要。

同理 `train` 结束导出时必须写**激活后**的量
（`activated_density()` / `activated_scales()` / `normalized_rotations()`）。

## 6. NIfTI-1 的数据排列是第一维变化最快（列主序）

调用方给的是 C 连续的 `[i][j][k]`（k 最快），直接 `memcpy` 后 nibabel 会读成
F 连续数组，体数据整体转置（表现为 relL2 ≈ 1 但排序后完全一致）。
`write_nifti` 内部按 `(k, j, i)` 重排一次即可。

## 7. 渲染必须用相机自己的 `time` / `phase`

4D 序列里每个投影时刻不同（cam0 t=0.000、cam1 t=0.006、cam2 t=0.011…），
统一用包的 `eval.time` 会让除首帧外的相机 PSNR 从 66 dB 掉到 36~42 dB。
`Pipeline::render` 在 time/phase 传负数时自动用 `Camera.time/phase`。

## 8. 三个「独立测试通过、接进训练才暴露」的坑

**a. `optim_to_render_backward` 不写不可见高斯。**
它对 `radii <= 0` 的高斯直接 `return`，而 `raster.cu` 没有先清零输出缓冲。
单独测时 `cudaMalloc` 恰好拿到干净内存，看不出问题；接进训练循环后
`image_loss` 先分配释放了一批临时缓冲，`cudaMalloc` 复用**残留数据**，
`d_means` 直接偏大 1e5 倍。修法：调用前 memset 三个输出缓冲。

**b. 激活函数的反向链。**
`apply_deform` 的输入是**激活后**的 scale/rotation/density，所以
`apply_deform_backward` 给的也是激活空间梯度，必须再乘
`softplus'(raw)` / `(g-(q̂·g)q̂)/|q|` / `MU_WATER·softplus'(raw)`。
→ `GaussianStore::chain_activation_backward`。

**c. 密度 ramp 与常量 d_density。**
python 的 `deforms.d_density = d_density * alpha` 是 autograd 节点，反向要乘 alpha；
而 stage1 没有 flow 时 `d_density` 是 `torch.full` 常量，梯度**完全不回传**到
形变场（对照 python `named_parameters()` 可见 `combine_mlp.*`、`density_warp.0`
的 `grad is None`）。C++ 必须显式把 `g_ddens` 清零，否则会污染共享的 `embed_fn`。

## 9. 深度正则的五个坑

**a. `_depth_regularizers` 返回顺序是 `(depth_conc_loss, depth_scale_loss)`。**
按 `(ls, lc)` 解包会让 C++ 一直拿错参照，表现为「差 1.396 倍」——
而 1.396 恰好等于 `n/active`（`Σd·relu/n ÷ Σd·relu/n_active`），
差点被误导成归一化写错。

**b. golden 的 `dump()` 统一转 float32，把 int32 下标写成了浮点。**
`perm` 读回来是 `[1094713344, 1183426560]`（= 12.0f / 16.0f 的位模式），
直接导致 kernel 野指针。下标必须单独按 int32 写。

**c. `depth_conc` 的采样下标必须在运行时记录，不能预先投喂。**
`torch.randperm(n)` 用的是**当前**的 n，densify 后 n 会变小；
预生成的 `{0..n0-1}` 下标里会有大量越界值。

**d. `atomicAdd(double*)` 的累加器必须清 `sizeof(double)` 字节。**
`GpuBuffer dsum(2)` 是 8 字节，但 memset 只清了 `sizeof(float)` 4 字节，
高 4 字节保留 `cudaMalloc` 的残留垃圾。densify 频繁分配释放后拿到非零内存，
loss 直接变成 1e14 量级（`dsum` 与 `ssum` 各一处）。

> **这一整类「CUDA 缓冲不要假设是零」的坑一共踩了三次**
> （`optim_to_render_backward` 输出、`dsum`、`ssum`）。第三方 kernel 的输出、
> 所有原子累加器，用之前都要按**实际访问宽度** memset。

**e. depth 正则吃的是激活后的 scale/rotation/density**（和渲染路径一致），
不能传 raw 参数。

## 10. 高斯冻结时不能把 depth 正则整个跳过

Python 的 `compute_loss` 在高斯冻结时照常计算 depth 正则的**数值**
（只是对冻结参数没有梯度）。早期版本直接跳过，导致 loss 差 24%。
正确做法：照常算值、梯度传 `nullptr`。

同理 `adam_step` 里冻结模块虽然跳过 kernel，但动量缓冲的 **off 偏移必须
无条件推进**，否则后面模块的动量整体错位。

## 11. densify 的 Adam 状态重排（Python 侧的真实 bug）

`_prune_points` 用 `data[keep]` 选参数，但 Adam 状态走的是
`_resize_state` 的 `state[:n_new]` 截断 → 一阶/二阶矩与参数错位。
修法是给 `_rebuild_param` 加 `keep` 参数，按同一掩膜选矩。

C++ 侧对应的坑：`torch.repeat(N,1)` 是 **tile** 语义（`[g0..gm-1]` 重复 N 遍），
不是 interleave，踩了 3 处（means / scales / d_density）；
`append_from` 新增的行必须**清零** Adam 矩和梯度。

## 12. `--use_fast_math` 下 softplus 差 1 ULP 会翻掉 cull 判定

Density softplus 在 fast-math 下与 PyTorch 差 1 ULP，刚好跨过 `cull_threshold`
边界，导致 prune 的集合不同。修法：用 double 中间量
`(float)log1p((double)(float)exp((double)x))`。

## 13. `train` 之前不落盘模型

早期 `train` 只把权重留在显存里，`extract` / `render` 读到的还是导出时的
**随机初始化**模型 —— 表现是「训练收敛了但体积/图像全是噪声」。

现在 `train` 结束会调用 `save_model()` 写到 `<export>/trained/`。
`save_model` 要注意：**`nbytes` 是每个张量条目里的字段**，不是 `tensors_bin`
的字段（`deform.cu` 读的是前者），漏写会报
`json.exception.out_of_range.403 key 'nbytes' not found`。

## 14. 两个相机列表的顺序不一样（对外评估必踩）

- `model.json` 的 `cameras` 是**全部 180 个**（train + eval）
- `train.json` 的 `cameras` 只有 **140 个训练相机**，且顺序不同
- 实测映射：`train_idx = model_idx - 40`（用 `camera_center` 最近邻匹配可验证）

后果：`xgs render --cam 0` 渲的不是 `gt_cams.bin[0]`，直接对比会得到 12~14 dB 的
假象（正确配对后是 39.8~43.0 dB）。

训练内部用 `order[step-1]` **同时**索引 `pkg.cameras`（TrainPackage 的 140 个）
和 `gt_cams`，所以训练本身是对的。

## 15. 导出的 8bit 图不能用来算 PSNR

写 PNG 时对每张图单独做了 min-max 归一化（不然 contrast 会很难看）→
绝对强度丢掉了。定量必须用 `raw2d`（float32 `.bin`）。

顺带：早期用的是 PGM（`P5\n<w> <h>\n255\n` + 原始字节），因为写它只要 10 行、
不引第三方库。但大部分看图软件/浏览器/VS Code 预览都不认，后来改成直接用
zlib 写 PNG（`src/png.cpp`，70 行），`-lz` 本来就链着了。

## 16. 训练包 GT 不能按 step 存

`gt[step]` 是 `max_steps × 512 × 512 × 4B`（20000 步 = **21 GB**）。
改成按**相机**存 `gt_cams.bin`（唯一的训练相机图，140 张 ≈ 140 MB），
C++ 用 `order[step-1]` 索引。

另外 `py_step10_train_pkg.py --no-train` 时 `depth_perms.bin` / `ast_noise.bin`
是空跑残渣（正则和 AST 在 PyTorch 里没被调用），必须删掉让 C++ 自生成；
`trainer.cu` 有 `file_exists()` 兜底，无文件时现场生成 perm 与 AST 噪声。
