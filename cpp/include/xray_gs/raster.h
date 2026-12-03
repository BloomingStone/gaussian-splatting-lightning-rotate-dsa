// X 射线投影前向：形变应用 + 投影/分桶/排序 + Beer-Lambert 累积。
//
// 底层 kernel 来自 fact-gs 的 gs_ct_rasterizer（MIT，见 third_party/），
// 本层只做「去 torch 化」的 host 编排，数学与 Python 端逐位一致。
#pragma once

#include <cuda_runtime.h>

#include "xray_gs/gpu.h"

namespace xgs {

/// 把形变增量作用到高斯参数上（对应 python apply_deform）。
/// 输出缓冲需由调用方预分配，长度分别为 n*3 / n*3 / n*4 / n。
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

void apply_deform(const ApplyDeformArgs &a,
                  float *out_means, float *out_scales, float *out_rotations,
                  float *out_density, cudaStream_t stream = nullptr);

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

/// 把 log 累积图转成 DSA 灰度图（原地，H*W 元素）。
void log_i_to_gray(GpuBuffer &log_i, cudaStream_t stream = nullptr);

}  // namespace xgs
