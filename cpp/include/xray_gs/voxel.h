// Step 4：3D 体素化前向（gs_voxelizer 移植）。
//
// 轴序说明（最容易搞错，实测确认）：
//   gs_voxelizer 的 kernel 参数是 (z, y, x) 语义：
//     - `optim_to_render_forward` 的 vol_size = (nz, ny, nx)，
//       它用 `.z` 槽位算 pixel.x、用 `.x` 槽位算 pixel.z；
//     - `voxelize_forward` 的 vol_size = (nx, ny, nz)（内部再翻转一次）。
//   输出缓冲布局为 [z][y][x]，x 变化最快（维度 (nz, ny, nx)）。
//
// 本层对外统一用**仿射轴序 (x, y, z)**，内部完成翻转，避免调用方踩坑。
#pragma once

#include <cuda_runtime.h>

#include "xray_gs/gpu.h"

namespace xgs {

struct VoxelizeArgs {
    int n = 0;
    const float *means = nullptr;      ///< (n,3) 世界坐标
    const float *scales = nullptr;     ///< (n,3)
    const float *rotations = nullptr;  ///< (n,4) wxyz
    const float *intensity = nullptr;  ///< (n) 密度

    /// 仿射轴序下的体素尺寸 (nx, ny, nz)。
    int shape[3] = {0, 0, 0};
    /// 每轴体素物理尺寸 (sx, sy, sz)。
    float spacing[3] = {1.f, 1.f, 1.f};
    /// 体中心（世界坐标，仿射轴序）。
    float center[3] = {0.f, 0.f, 0.f};
};

/// 体素化，返回原始布局的密度体：索引 [z][y][x]，故形状为 (nz, ny, nx)。
///
/// 之所以不在这里直接转成仿射轴序，是为了让中间结果能和 fact-gs 的
/// python 输出逐位比对，便于排查。
GpuBuffer voxelize_raw(const VoxelizeArgs &a, int out_shape[3],
                       cudaStream_t stream = nullptr);

/// 把原始 (nz,ny,nx) 体素体转到仿射轴序（并做 perm / flip）。
///
/// 语义与 python `xray_gs/core/renderer.py::voxelize` 的后处理一致：
///   ``vol = np.transpose(vol_xyz, axes=perm); vol = np.flip(vol, flip_axes)``
///
/// @param raw        voxelize_raw 的输出（形状 nz*ny*nx）
/// @param xyz_shape  仿射轴序下的形状 (nx, ny, nz)
/// @param perm       perm[k] = 该输出轴取自源轴
/// @param signs      signs[k] < 0 时沿输出轴 k 翻转
/// @param out_shape  输出形状，= [xyz_shape[perm[k]] for k in 0..2]
GpuBuffer align_volume(const GpuBuffer &raw, const int xyz_shape[3],
                       const int perm[3], const int signs[3], int out_shape[3],
                       cudaStream_t stream = nullptr);

/// 由 4x4 仿射（行主序，voxel→world）推导 perm / signs，与 python 侧逻辑一致。
///
/// ``D = A / spacing; perm = argmax(|D|, axis=0); signs = sign(D[perm, arange(3)])``
///
/// 返回 false 表示仿射含斜向旋转/剪切，无法只用转置+翻转对齐。
bool affine_perm_signs(const double affine[16], const int shape[3], int perm[3],
                       int signs[3]);

}  // namespace xgs
