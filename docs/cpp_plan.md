# C++ 版本完整计划与问题清单

> 本文档answer三个问题：**已有代码能复用多少**、**GPU 架构适配怎么做**、**还有哪些坑**。
> 实现契约见 [`cpp_spec.md`](cpp_spec.md)，工程进度见 [`../cpp/README.md`](../cpp/README.md)。

---

## 1. 现状盘点：三个可用实现

| 实现 | 位置 | 规模 | 许可 | 状态 |
|---|---|---|---|---|
| **r2_gaussian**<br>xray-gaussian-rasterization-voxelization | `/media/F/sj/Code/r2_gaussian/r2_gaussian/submodules/...` | 4202 行 | ⚠️ **Inria 非商用**（research/evaluation only） | 本地有（**有改动**，需从 GitHub 取原版对照） |
| **fact-gs**<br>`gs_ct_rasterizer` | `fact-gs/fact_gs/submodules/gs_ct_rasterizer` | 2684 行 | ✅ **MIT**（PaPieta） | 已 clone + 已编译 |
| **fact-gs**<br>`gs_voxelizer` | `fact-gs/fact_gs/submodules/gs_voxelizer` | 2407 行 | ✅ **MIT**（PaPieta） | 已 clone + 已编译 |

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

| 方案 | 体积 | 2080Ti | 3090/4090 | A100/H100 | 首次启动 |
|---|---|---|---|---|---|
| A. 只编 `sm_75` | 最小 | ✅ | ❌ | ❌ | 快 |
| B. 只编 PTX `compute_75` | 更小 | ✅ | ✅(JIT) | ✅(JIT) | +2–5 s |
| C. 编 `sm_75;sm_86;sm_89` | 中 | ✅ | ✅ | ❌ | 快 |
| D. C + `compute_90` 兜底 | 大 | ✅ | ✅ | ✅(JIT) | 快 + 兜底 |

**推荐 D**（默认），或 **C**（如果确定只在内网 2080Ti/3090 用）。

CMake 写法：

```cmake
set(CMAKE_CUDA_ARCHITECTURES "75;86;89")   # CMake ≥3.18
# 等价于 nvcc:
#   -gencode arch=compute_75,code=sm_75
#   -gencode arch=compute_86,code=sm_86
#   -gencode arch=compute_89,code=sm_89
#   -gencode arch=compute_90,code=compute_90    # PTX 兜底
```

> 需要**用户确认目标机器**：如果只有 2080Ti，方案 A 体积最小、编译最快；
> 若可能给别人用，用 D。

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
| ~~libtorch~~ | 见下 | 省 1.6 GB | BSD | 默认不用 |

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
| **R1** | **r2_gaussian 是 Inria 非商用许可**，直接打包进 exe 有法律风险 | 高 | 改用 `fact-gs` 的 MIT 实现（已确认 API 等价） |
| **R2** | MIT 版本与训练时用的 r2_gaussian 在**数值细节**上可能有差异（插值/边界裁剪/积分步长） | 中 | Step 3/4 用 golden 严格比对；若不一致，逐行 diff 两个实现 |
| **R3** | 纹理/`auxiliary.h` 里可能有隐式依赖当前 CUDA 版本的 API | 低 | 用 nvcc 12.4 直接编，报错逐个修 |
| **R4** | 手写 autodiff 的数值稳定性（尤其四元数归一化、`sinc` 在 0 附近） | 中 | 梯度用有限差分对标；golden 回归测试 |
| **R5** | densify 需要 kNN（每点到最近邻距离） | 低 | `fact-gs/submodules/simple_knn` 或自己写（~80 行，n≤20k 时暴力可接受） |
| **R6** | 训练中的随机性（初始化、densify 采样）与 Python 不同 → 曲线不能逐点对比 | 低 | 只对比统计量（最终指标、loss 量级），不比逐步 |
| **R7** | `model.json` 目前只覆盖 stage1/stage2；joint 训练（`init_from=null`）需额外导初始点云 | 低 | 已有 `random_point_cloud`（AABB 均匀采样），C++ 照抄即可 |

### 待用户确认

1. **交付性质**：内部科研 / 对外商用？
   - 商用 → 必须走 MIT 路线（R1），且要避开 Inria 代码
   - 内部科研 → 可继续用 r2_gaussian，但建议仍换 MIT 版本省事
2. **目标 GPU**：只有 2080Ti？还是也要 3090/4090？（决定 §3.3 方案）
3. **是否要求与 Python 训练结果逐位一致**？
   - 是 → Step 5/6 需要额外对齐随机种子与 densify 触发时机
   - 否（只要指标接近）→ 常规对齐即可

---

## 7. 下一步

建议顺序：**Step 2（形变场）→ Step 3（光栅化前向）**。

理由：这两步都是纯前向、都有 golden 可比对，先把"能算出正确图像"打通，
再补反向和数据流。Step 2 不依赖 CUDA kernel 移植，风险最低。
