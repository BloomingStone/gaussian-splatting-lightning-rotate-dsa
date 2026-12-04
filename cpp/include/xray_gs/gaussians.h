// 高斯参数的后处理 kernel：形变作用 / log(I0/I) → 灰度。
//
// 单独成 TU，避免同时链接 gs_ct_rasterizer 与 gs_voxelizer 时
// 二者同名的 `get_tile_bin_edges` 发生符号冲突。
#pragma once

#include <cuda_runtime.h>

#include "xray_gs/gpu.h"

namespace xgs {

/// 把形变增量作用到高斯参数上（对应 python `apply_deform`）。
struct ApplyDeformArgs {
    const float *means;      ///< (n,3) 世界坐标
    const float *scales;     ///< (n,3) 已激活的 scale
    const float *rotations;  ///< (n,4) wxyz 单位四元数
    const float *density;    ///< (n)
    const float *d_xyz;      ///< (n,3)
    const float *d_scaling;  ///< (n,3)
    const float *d_rotation; ///< (n,4)
    const float *d_density;  ///< (n)
    int n = 0;
    /// true: density 相乘；false: 相加（stage1 用 false）
    bool flow_multiplicative = false;
};

void apply_deform(const ApplyDeformArgs &a, float *out_means, float *out_scales,
                  float *out_rotations, float *out_density,
                  cudaStream_t stream = nullptr);

/// log(I0/I) → DSA 灰度：``exp(-clamp(v, 1e-3, 14.0))``（原地，单通道）。
void log_i_to_gray(GpuBuffer &log_i, cudaStream_t stream = nullptr);

/// apply_deform 的反向输入（全部是"形变后"参数的梯度）。
struct ApplyDeformBwdArgs {
    const float *means;      ///< (n,3) 原始
    const float *scales;     ///< (n,3) 原始
    const float *rotations;  ///< (n,4) 原始
    const float *density;    ///< (n)   原始
    const float *d_scaling;  ///< (n,3)
    const float *d_rotation; ///< (n,4)
    const float *d_density;  ///< (n)
    /// 形变后参数的梯度
    const float *g_new_means;     ///< (n,3)
    const float *g_new_scales;    ///< (n,3)
    const float *g_new_rotations; ///< (n,4)
    const float *g_new_density;   ///< (n)
    int n = 0;
    bool flow_multiplicative = false;
};

/// 反向输出：对原始高斯参数的梯度 + 对形变增量的梯度。
struct ApplyDeformGrads {
    GpuBuffer d_means;      ///< (n,3)
    GpuBuffer d_scales;     ///< (n,3)
    GpuBuffer d_rotations;  ///< (n,4)
    GpuBuffer d_density;    ///< (n)
    GpuBuffer d_d_xyz;      ///< (n,3)   喂给 Deform::backward
    GpuBuffer d_d_scaling;  ///< (n,3)
    GpuBuffer d_d_rotation; ///< (n,4)
    GpuBuffer d_d_density;  ///< (n)
    int n = 0;
};

/// 反向：
///   new_means   = means + d_xyz
///   new_scales  = scales * (1 + d_scaling)
///   new_rot     = d_rotation * rotations        （Hamilton, wxyz）
///   new_density = density + d_density  |  density * d_density
ApplyDeformGrads apply_deform_backward(const ApplyDeformBwdArgs &a,
                                       cudaStream_t stream = nullptr);

}  // namespace xgs
