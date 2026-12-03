# C++ 版本完整计划与问题清单

> 实现契约见 [`cpp_spec.md`](cpp_spec.md)，工程进度见 [`../cpp/README.md`](../cpp/README.md)。

## 0. 已确认的决策（2026-12-03）

| 项 | 决定 |
|---|---|
| 光栅器/体素化后端 | **fact-gs**（`gs_ct_rasterizer` + `gs_voxelizer`，MIT）—— 规避 r2_gaussian 的非商用许可，且速度更快 |
| 目标 GPU | **2080Ti (sm_75) + 3090 (sm_86)** |
| 精度要求 | 指标接近即可，不要求逐位一致 |
| 依赖策略 | 不引入 libtorch / tcnn，全部自研 |

### 0.1 等价性验证（fact-gs vs 训练时使用的 r2_gaussian）

用同一个训练好的模型（17624 高斯）+ 同一组相机矩阵，分别用两个后端渲染：

| 相机 | max\|diff\| | PSNR | mean (r2 / fact) | max (r2 / fact) |
|---|---|---|---|---|
| cam0 | 4.17e-03 | **66.52 dB** | 0.5006 / 0.5010 | 0.8471 / 0.8471 |
| cam1 | 4.49e-03 | **66.65 dB** | 0.5085 / 0.5089 | 0.8485 / 0.8489 |
| cam2 | 5.78e-03 | **66.61 dB** | 0.5154 / 0.5158 | 0.8600 / 0.8602 |

差异仅来自浮点累加顺序（tile 遍历 / 原子加），**视觉上完全不可见**。
→ 结论：**可以无缝替换**，golden 对齐标准定为 `PSNR > 60 dB`（而非逐位一致）。
→ 两边的相机矩阵约定也一致：`world_view_transform` / `world_to_camera` **都是转置存储**。

---

## 1. 现状盘点：三个可用实现

| 实现 | 位置 | 规模 | 许可 | 状态 |
|---|---|---|---|---|
| **r2_gaussian**<br>xray-gaussian-rasterization-voxelization | `/media/F/sj/Code/r2_gaussian/r2_gaussian/submodules/...` | 4202 行 | ⚠️ **Inria 非商用**（research/evaluation only） | 本地有（**有改动**，需从 GitHub 取原版对照） |
| **fact-gs**<br>`gs_ct_rasterizer` | `fact-gs/fact_gs/submodules/gs_ct_rasterizer` | 2684 行 | ✅ **MIT**（PaPieta） | 已 clone + 已编译 |
| **fact-gs**<br>`gs_voxelizer` | `fact-gs/fact_gs/submodules/gs_voxelizer` | 2407 行 | ✅ **MIT**（PaPieta） | 已 clone + 已编译 |

### 1.0 关键结论零：tiny-cuda-nn 静态库可直接用（BSD-3，49.6 MB）

**实测完成**（不是推测）：

| 项 | 结果 |
|---|---|
| 许可证 | **BSD-3-Clause**（NVIDIA）→ 可商用、可分发 |
| 编译 | `cmake -DTCNN_BUILD_BENCHMARK=OFF -DTCNN_BUILD_EXAMPLES=OFF -DTCNN_CUDA_ARCHITECTURES="75;86"` |
| 产物 | `libtiny-cuda-nn.a` **49.6 MB**（sm_75+sm_86 双架构；单架构 28 MB） |
| 耗时 | submodule 19 s + 编译 4.6 min |
| 对照 | `libtorch_cuda.so` **1.4 GB** → 体积降到 **1/28** |
| 功能验证 | 用导出的 `model.json` + `tensors.bin` 创建 `HashGrid` 编码：`n_params=10729536` **精确匹配**，前向与 Python 训练结果 `max|diff|=4.2e-4`、`mean=5.4e-6` |
| 差异来源 | 编译时 `TCNN_BUILD_USE_FAST_MATH=ON`（`exp2f` 精度），远优于「指标接近」要求 |

验证工具：`cpp/tools/verify_hashgrid.cpp`。

**构建要点（踩过的坑）**：
- 命名空间是 `tcnn::cpp::`（不是 `tcnn::`）
- 必须 `TCNN_BUILD_WITH_RTC=ON`（默认），否则 `CudaRtcKernel::set` 缺符号
- 必须链接 `libfmt.a`、`libtiny-cuda-nn-resources.a`、`-lcuda -lnvrtc`
- json 头要用 tcnn 自带的 `dependencies/json/json.hpp`（ABI 必须一致）
- 架构变量是 `TCNN_CUDA_ARCHITECTURES`（不是 `CMAKE_CUDA_ARCHITECTURES`），且它会**自动探测 GPU** 并覆盖
- 用 `--filter=blob:none` 克隆后要 `git sparse-checkout set include src dependencies`，否则缺 `json/pcg32`

**因此最终包体积预估**：tcnn 49.6 MB + fact-gs kernel ~10 MB + 自有代码/二进制 ≈ **70–90 MB**（不含 CUDA runtime 与驱动）。

### 1.1 关键结论一：kernel 层零 torch 依赖

```
grep -c 'at::\|torch::\|AT_DISPATCH' cuda_rasterizer/*.cu cuda_voxelizer/*.cu
→  全部为 0
```

`cuda_rasterizer/forward.h` 的接口就是裸指针：

```cpp
void preprocess(int P,
    const float* orig_points,
    const glm::vec3* scales,
    const glm::vec4* rotations,
    const float* opacities,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos,
    const int W, int H, const float focal_x, float focal_y,
    const float tan_fovx, float tan_fovy,
    int* radii, float2* points_xy_image, /* ... */
    const int mode);
```

**torch 只出现在绑定层**：`bindings.cu`（82 处）/`rasterize_points.cu`（51 处）/`voxelize_points.cu`（43 处）。

→ **移植方式：kernel 层整段复制，绑定层自己用裸指针重写（~150 行）。**

### 1.2 关键结论二：fact-gs 是 r2_gaussian 的 MIT 等价重写

两者的 Python 侧调用几乎逐字相同：

```python
# fact-gs/fact_gs/rasterize.py
optim_to_render(pc.get_xyz, pc.get_scaling, pc.get_rotation, pc.get_density,
                viewpoint_camera.world_view_transform,
                viewpoint_camera.full_proj_transform,
                tanfovx, tanfovy, H, W, camera.mode, ...)
mode == 0: tanfovx = tanfovy = 1.0
mode == 1: tanfovx = tan(camera.FoVx/2)     # ← 锥束，我们用的就是这个
```

fact-gs README 也写明 "Based on r2_gaussian"。**因此可以改用 MIT 版本规避许可风险**，
但必须用 golden 做等价性验证（见 §6 风险 R2）。

---

## 2. 复用策略与工作量拆分

| 模块 | 来源 | 行数 | 处理方式 |
|---|---|---|---|
| 光栅化前向 | `gs_ct_rasterizer/cuda/rasterize.cu` | 582 | 复制，裸指针接口 |
| 光栅化反向 | 同上（反向在上文件内） | — | 复制 |
| 光栅化预/后处理 | `optim_to_render.cu` (466) + helpers | 466 | 复制 |
| 体素化前向 | `gs_voxelizer/cuda/voxelize.cu` | 646 | 复制 |
| 体素化反向 | 同上 | — | 复制 |
| bin/sort | `bin_and_sort_gaussians.cu` | 63 | 复制 |
| glm | `fact-gs/fact_gs/submodules/glm` | header-only | 直接复制 |
| **绑定层** | `bindings.cu` / `bindings.h` | 806 / 211 | **重写**（去 torch，~150 行） |
| 形变场（hashgrid+MLP） | 自研（规格已提取） | — | **新写 ~800 行** |
| 训练循环 + Adam + densify | — | — | **新写 ~700 行** |
| 损失（L1/SSIM）+ 反向 | — | — | **新写 ~300 行** |
| NIfTI 写出 + CLI | — | — | **新写 ~200 行** |

**结论：可复用 ~5000 行 CUDA，需新写 ~2000 行。**

---

## 3. GPU 架构适配（重点）

### 3.1 问题本质

nvcc 通过 `-gencode` 控制生成什么：

| 写法 | 生成物 | 能否在别的卡上跑 |
|---|---|---|
| `-gencode arch=compute_75,code=sm_75` | **SASS**（sm_75 机器码） | ❌ 只能 2080Ti 等 sm_75 |
| `-gencode arch=compute_75,code=compute_75` | **PTX**（中间码） | ✅ 运行时 JIT 到 sm_75 及以上 |
| 两者都写 | SASS + PTX 兜底 | ✅ 本卡走 SASS，其他卡走 JIT |

要点：
- **SASS 不向前兼容**（sm_86 的 SASS 不能在 sm_89 上跑）
- **PTX 向前兼容**（compute_75 的 PTX 能在 sm_75/80/86/89/90 上 JIT）
- JIT 有一次性开销：首次启动多 **1–5 s**（之后有磁盘缓存）

### 3.2 现状：为什么 r2_gaussian 能跨卡用

它的 `setup.py` **没有指定任何 `-gencode`**，于是 PyTorch 的 `BuildExtension`
读取 `TORCH_CUDA_ARCH_LIST`；未设置时遍历当前可见 GPU 并加上默认列表，
结果就是多个架构都编了（这就是前面测到 `libtorch_cuda.so` 里有 8 个 `sm_` 的原因）。

### 3.3 方案选择

**已定：目标 GPU 为 2080Ti (sm_75) + 3090 (sm_86)，采用方案 C+。**

| 方案 | 体积 | 2080Ti | 3090 | 4090/A100 | 首次启动 |
|---|---|---|---|---|---|
| A. 只编 `sm_75` | 最小 | ✅ | ❌ | ❌ | 快 |
| B. 只编 PTX `compute_75` | 更小 | ✅ | ✅(JIT) | ✅(JIT) | +2–5 s |
| **C. `sm_75;sm_86`** | 中 | ✅ | ✅ | ❌ | 快 |
| **C+（采用）** | 中 | ✅ | ✅ | ✅(JIT) | 快 + 兜底 |

CMake 写法：

```cmake
set(CMAKE_CUDA_ARCHITECTURES "75;86")     # 自动生成对应 SASS
# 可选：旧卡之外的 PTX 兜底
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_90,code=compute_90")
```

等价 nvcc 参数：
```
-gencode arch=compute_75,code=sm_75
-gencode arch=compute_86,code=sm_86
-gencode arch=compute_90,code=compute_90   # 可选 PTX 兜底
```

### 3.4 另一个编译细节：`GLM_FORCE_CUDA`

`forward.h` 里必须先 `#define GLM_FORCE_CUDA` 再 include glm，否则
`glm::vec3` 在 device 端不可用。移植时保持这个顺序。

---

## 4. 依赖清单（目标：< 200 MB）

| 依赖 | 用途 | 体积 | 许可 | 取舍 |
|---|---|---|---|---|
| CUDA runtime (`cudart`) | 必须（kernel 启动/内存） | ~1 MB | NVIDIA EULA | 必须 |
| glm | 向量/矩阵数学（header-only） | ~5 MB 源码，编译后 0 | MIT | 复制 `fact-gs/.../glm` |
| nlohmann/json | 读 `model.json` | ~1 MB 源码 | MIT | 已放入 `cpp/third_party` |
| OpenMP | CPU 侧的 densify/prune 循环 | 系统自带 | — | 可选 |
| ~~cuDNN~~ | 无卷积，不需要 | 省 1 GB | — | **不要** |
| ~~cuBLAS~~ | 自研 kernel 不用 | 省 ~200 MB | — | **不要** |
| ~~libtorch~~ | 不用 | 省 1.6 GB | BSD | **已确认不需要** |
| **tiny-cuda-nn** | hashgrid + MLP（前向+反向） | **49.6 MB** | **BSD-3** | ✅ 已实测可用 |

**关于 libtorch**：如果手写 hashgrid/MLP 的反向觉得吃力，可以先引 libtorch
跑通，但这样包体会到 3 GB。本工程选择自研，故不需要。

---

## 5. 里程碑

| Step | 内容 | 验证 | 预计 |
|---|---|---|---|
| 0 | 导出包 + golden | `export-model --verify` 4 输出 diff = 0 | ✅ 已完成 |
| 1 | 读包 + 相机 | `verify_package` PASS | ✅ 已完成 |
| 2 | **形变场**（hashgrid + 编码 + skip-MLP + 四元数，前向） | 对齐 `golden/deform.npz` (<1e-4) | 1–2 天 |
| 3 | **光栅化移植**（复制 MIT kernel + 重写绑定层，仅前向） | 对齐 `golden/render.npz` (PSNR>60dB) | 2–3 天 |
| 4 | **体素化移植**（同上，仅前向） | 对齐 `golden/volume_*.npy` | 1–2 天 |
| 5 | 形变场反向 + Adam | 单步 loss 与 Python 一致（<1e-3） | 2–3 天 |
| 6 | 光栅化/体素化反向接入（kernel 已有，接 autograd 层） | 梯度对比 `gradcheck` 风格 | 2–3 天 |
| 7 | 损失（L1/SSIM）+ 反向 | loss 曲线对齐 Python | 1–2 天 |
| 8 | densify/prune | 高斯数增长曲线对齐 | 2 天 |
| 9 | NIfTI + CLI + 打包 exe | 端到端指标对齐（dice 差 <0.1%） | 1–2 天 |

合计约 **2–3 周**（比最初估计的 1–2 个月短，因为 CUDA 反向不用自己写）。

---

## 6. 风险与待确认问题

| # | 风险 | 影响 | 应对 |
|---|---|---|---|
| **R1** | r2_gaussian 是 Inria 非商用许可 | 高 | ✅ **已解决**：改用 fact-gs 的 MIT 实现（实测 PSNR 66.5 dB 等价） |
| **R2** | MIT 版本与训练时的 r2_gaussian 在数值细节上可能有差异 | 中 | ✅ **已验证**：渲染 66.5 dB；体素化在 Step 4 用 fact-gs 重生成 golden |
| **R3** | 纹理/`auxiliary.h` 里可能有隐式依赖当前 CUDA 版本的 API | 低 | 用 nvcc 12.4 直接编，报错逐个修 |
| **R4** | 手写 autodiff 的数值稳定性（尤其四元数归一化、`sinc` 在 0 附近） | 中 | 梯度用有限差分对标；golden 回归测试 |
| **R5** | densify 需要 kNN（每点到最近邻距离） | 低 | `fact-gs/submodules/simple_knn` 或自己写（~80 行） |
| **R6** | 训练中的随机性（初始化、densify 采样）与 Python 不同 → 曲线不能逐点对比 | 低 | 只对比统计量（最终指标、loss 量级） |
| **R7** | `model.json` 目前只覆盖 stage1/stage2；joint 训练需额外导初始点云 | 低 | 已有 `random_point_cloud`（AABB 均匀采样），C++ 照抄即可 |
| **R8** | fact-gs 的体素化坐标系是 `zyx` 内部反转，且后续还要过 affine 置换/翻转 | 中 | Step 4 时用 fact-gs 直接生成 volume golden，并对齐 `renderer.py::voxelize` 的 perm/sign 逻辑 |

### 已确认

1. ~~交付性质~~ → **已定：使用 MIT 的 fact-gs 后端**
2. ~~目标 GPU~~ → **已定：sm_75 + sm_86**
3. ~~是否逐位一致~~ → **已定：指标接近即可**（渲染对齐标准 PSNR > 60 dB）

---

## 7. 下一步

建议顺序：**Step 2（形变场）→ Step 3（光栅化前向）**。

Step 2 现在的工作量已大幅缩小：**不用自己写 hashgrid / MLP**，直接用 tiny-cuda-nn
静态库（`tcnn::cpp::create_encoding` / `create_network` + `forward/backward`），
只需拼装形变场、写四元数部分、以及训练循环。
