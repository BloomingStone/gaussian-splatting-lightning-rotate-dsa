// X 射线投影前向：形变应用 + 投影/分桶/排序 + Beer-Lambert 累积。
//
// 底层 kernel 来自 fact-gs 的 gs_ct_rasterizer（MIT，见 third_party/），
// 本层只做「去 torch 化」的 host 编排，数学与 Python 端逐位一致。
#pragma once

#include <cuda_runtime.h>

#include "xray_gs/gaussians.h"
#include "xray_gs/gpu.h"

namespace xgs {

/// 单相机前向渲染的输入。
struct RenderArgs {
    int n = 0;
    const float *means = nullptr;       ///< (n,3) 世界坐标
    const float *scales = nullptr;      ///< (n,3)
    const float *rotations = nullptr;   ///< (n,4) wxyz
    const float *intensity = nullptr;   ///< (n,1) 每高斯密度
    const float *world_to_camera = nullptr; ///< 16，列主序（= xray_gs 的存储形式）
    const float *full_projection = nullptr; ///< 16，列主序
    float tan_fovx = 1.0f;
    float tan_fovy = 1.0f;
    int height = 0;
    int width = 0;
    int mode = 1;  ///< 0=平行束, 1=锥束
    /// 非空时把逐高斯中间量落盘为 <prefix>_pos2d/conics/radii/nthit.bin（调试用）。
    const char* debug_prefix = nullptr;
};

/// 前向渲染，返回 (H*W) 的 log(I0/I) 累积图（单通道）。
///
/// 与 python 端一致：
///   ``gray = exp(-clamp(log_i, 1e-3, 14.0))``
/// 调用方负责做这一步与 HWC 重排。
GpuBuffer render_log_i(const RenderArgs &a, cudaStream_t stream = nullptr);

/// 反向所需的前向中间量（`render_log_i_cached` 填充）。
struct RenderCache {
    int n = 0, h = 0, w = 0, num_tiles = 0;
    GpuBuffer pos2d, conics_mu, radii, num_tiles_hit;
    GpuBuffer tile_min, tile_max, cum_tiles_hit;
    GpuBuffer ids_sorted, tile_bins;
    bool valid = false;
};

/// 前向 + 保存反向中间量。
GpuBuffer render_log_i_cached(const RenderArgs &a, RenderCache &cache,
                              cudaStream_t stream = nullptr);

/// 光栅化反向的逐高斯梯度（对"形变后"的参数）。
struct RenderGrads {
    GpuBuffer d_means;      ///< (n,3)
    GpuBuffer d_scales;     ///< (n,3)
    GpuBuffer d_rotations;  ///< (n,4)
    GpuBuffer d_density;    ///< (n,1)
    /// (n,2) 损失对**屏幕空间 2D 投影位置**的梯度，即 python 的 ``means2D.grad``。
    /// densify 的梯度判据只用它（3D 的 d_means 已被投影链式法则污染）。
    GpuBuffer d_pos2d;
    int n = 0;
};

/// 反向：给定 dL/d(log_i)（H*W 个 float），返回逐高斯梯度。
RenderGrads render_log_i_backward(const RenderArgs &a, const RenderCache &cache,
                                  const float *dL_dlog_i,
                                  cudaStream_t stream = nullptr);

}  // namespace xgs
