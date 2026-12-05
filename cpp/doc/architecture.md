# 架构与实现细节

## 数据流

一次训练 step：

```
order[step] → Camera(train 相机)
                    │
   means ──┐        │
           ▼        ▼
      deform.forward(means, t, phase)          ← tcnn hashgrid + skip-MLP
           │  d_xyz / d_scaling / d_rotation / d_density
           ▼
      xyz' = means + d_xyz
      s'   = scales  * d_scaling      (乘法分支)
      q'   = q * d_rotation
      ρ'   = ρ  + d_density  或  ρ * d_density   (flow_multiplicative)
           │  再乘 ramp alpha（warm-up）
           ▼
   ┌───────┴────────┐
   ▼                ▼
raster(2D log_i)  voxel(3D density)
   │                │
gray = exp(-clamp(log_i))
   │
L1(pred, gt) + SSIM + depth_scale + depth_conc
   │
光栅化反向 → 激活链反向 → 形变场反向
   │
densify / prune → Adam(高斯) → Adam(形变场)
```

## 坐标系约定

- 世界坐标是 **mm**（数据原始单位），`scene` 归一化范围 `[-150, 150]`。
- 形变场输入是**归一化坐标**：`(xyz + 150) / 300`。
- 相机：`world_to_camera` 与 `transpose(R)`+`T` 等价（实测 max|diff| = 0），
  `camera_center = -R^T T`（fp32/fp64 差异 3e-3 mm，相对 4e-6）。
- 体素网格用仿射轴序 `(x, y, z)`；`gs_voxelizer` 内部是 `(z, y, x)` 语义，
  换算都封在 `src/voxel.cu` 里。
- NIfTI-1 数据排列是**第一维变化最快**（列主序），`write_nifti` 内部按 `(k, j, i)`
  重排一次。

## 形变场

结构（`t_phase_combined = false`）：

```
x_emb  = HashGrid((xyz + 150) / 300)                  (N, 52)
t_emb  = [t, sin/cos(t f_k)]                          (N, 13)
p_emb  = [sin/cos(2π g_k frac(phase))]                (N, 8)
h_flow = skip_mlp(combine_mlp,       cat(x_emb, t_emb))    -> (N,128)
h_mov  = skip_mlp(combine_phase_mlp, cat(x_emb, p_emb))    -> (N,128)
d_xyz     = xyz_warp(h_mov)                                (N,3)   线性
d_scaling = a*tanh(scaling_warp(h_mov)) + b                (N,3)
axial     = tanh(axial_angle_warp(h_mov))                  (N,3)
d_density = sigmoid(density_warp(h_flow) + bias)   或  * 0.001
```

**轴角 → 四元数必须在 fp32 下算**（tcnn 输出是 fp16）。

`combine_mlp` 是 **flow** 分支，`combine_phase_mlp` 才是 **motion** 分支，
freeze 时按这个划线（flow 前缀 = `embed_t_fn.` / `combine_mlp.` / `density_warp.`）。

## 密度的两条分支

| 配置 | 公式 | 说明 |
|---|---|---|
| `flow_multiplicative=false`（stage1） | `ρ' = ρ + d_density` | `d_density` 是常量时**梯度不回传**到形变场 |
| `flow_multiplicative=true`（stage2） | `ρ' = ρ * d_density` | `d_density ≈ 1 + 残差` |

stage1 没有 flow 时，Python 的 `d_density = torch.full(...)` 是常量，
`combine_mlp.*` / `density_warp.0` 的 `grad is None`。C++ 必须显式把 `g_ddens`
清零，否则会污染共享的 `embed_fn`。

## tcnn HashGrid 精确规格

摘自 `include/tiny-cuda-nn/common_device.h`（rev `68d4f0f`，与 Python 包同版本）：

```cpp
// 1) 每层分辨率（grid_scale）：-1 表示 base_resolution 是顶点数而非格子数
scale_L = exp2f(level * log2_per_level_scale) * base_resolution - 1.0f;
resolution_L = (uint32_t)ceilf(scale_L) + 1;

// 2) 索引：低分辨率层用 dense 索引，高分辨率层才用 hash
stride = 1; index = 0;
for (dim : 3) { index += pos_grid[dim] * stride; stride *= resolution_L; }
// stride 还受 MAX_BASES[3] = 0x659 = 1625 限制（防止溢出）
if (grid_type == Hash && hashmap_size < stride)
    index = grid_hash(pos_grid);
return index % hashmap_size;
```

`hashmap_size = 2^log2_hashmap_size = 524288`（本项目），因此：

- 低层（resolution ≤ 约 80）→ `resolution³ < 524288`，走 **dense 索引**
- 高层（resolution = 128，`128³ = 2.09M > 524288`）→ 走 **hash**

这个「混合」行为必须复刻，否则低层查表会错位。插值是 **Smoothstep**
（`6t⁵-15t⁴+10t³`），不是线性。

## 后端的轴序

`gs_voxelizer` 的 kernel 参数是 `(z, y, x)` 语义，而且两个 kernel 还不一致：

| kernel | `vol_size` 顺序 | 用途 |
|---|---|---|
| `optim_to_render_forward` | `(nz, ny, nx)` | `.z` 槽位算 pixel.x、`.x` 槽位算 pixel.z |
| `voxelize_forward` | `(nx, ny, nz)` | `blockIdx.x` ↔ world x |

`vol_size_world` / `vol_center_pos` 一律按 `(ext_z, ext_y, ext_x)` 传。
输出缓冲布局是 `[z][y][x]`（x 变化最快），形状 `(nz, ny, nx)`。

fact-gs 官方 `fact_gs/voxelize.py` 是把 `(x, y, z)` `[::-1]` 后传入的。

两个 vendored 后端都有同签名的 `get_tile_bin_edges(int, const int*, int2*)`，
**不能直接链进同一个可执行文件**。解法：编译期重命名 voxelizer 那一份
（`-Dget_tile_bin_edges=get_tile_bin_edges_vox`，同时作用于 `src/voxel.o`）。

## 为什么不用 libtorch

| 库 | 体积 |
|---|---|
| `libtorch_cuda.so` | **1.4 GB**（全部 ATen 算子 × 8 个 GPU 架构） |
| `libtorch_cpu.so` | 208 MB |
| cuDNN 全家桶 | ~1.0 GB（本项目完全不用，无卷积） |
| **合计** | **~3 GB**，且 `--gc-sections` 对单体 `.so` 无效 |

关键认知：

> 光栅化 / 体素化的**反向传播必须手写 CUDA**，这与是否使用 libtorch 无关。
> 既然最难的 90% 无论如何都要写，"顺带"手写 hashgrid/MLP 的反向增量约 400 行。

因此本工程完全不依赖 libtorch。tcnn 的 C++ 复用也选择**自己编译静态库**，
因为 Python 包只提供 RTC 头文件（无预编译库）。
