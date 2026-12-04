// 形变作用 + log(I0/I)→灰度 kernel（独立 TU）。
//
// 独立成文件是为了让 verify_render / verify_volume 各自只链接一个
// vendored 后端：gs_ct_rasterizer 与 gs_voxelizer 都有同名的
// `get_tile_bin_edges(int, const int*, int2*)`，同时链接会重复定义。
#include "xray_gs/gaussians.h"

#include <cstdint>

namespace xgs {
namespace {

constexpr int kThreads = 256;

// ---------------------------------------------------------------------------
// 形变应用
// ---------------------------------------------------------------------------
__global__ void apply_deform_kernel(int n, const float* __restrict__ means,
                                    const float* __restrict__ scales,
                                    const float* __restrict__ density,
                                    const float* __restrict__ d_xyz,
                                    const float* __restrict__ d_scaling,
                                    const float* __restrict__ d_density,
                                    int multiplicative, float* __restrict__ out_means,
                                    float* __restrict__ out_scales,
                                    float* __restrict__ out_density) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_means[i * 3 + c] = means[i * 3 + c] + d_xyz[i * 3 + c];
        out_scales[i * 3 + c] = scales[i * 3 + c] * (1.0f + d_scaling[i * 3 + c]);
    }
    out_density[i] = multiplicative ? density[i] * d_density[i]
                                    : density[i] + d_density[i];
}

/// q = q1 * q0（Hamilton，wxyz）；与 python `quat_multiply(q0, q1)` 一致。
__global__ void deform_quat_kernel(int n, const float* __restrict__ rot,
                                   const float* __restrict__ d_rot,
                                   float* __restrict__ out_rot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float w0 = rot[i * 4 + 0], x0 = rot[i * 4 + 1], y0 = rot[i * 4 + 2],
                z0 = rot[i * 4 + 3];
    const float w1 = d_rot[i * 4 + 0], x1 = d_rot[i * 4 + 1], y1 = d_rot[i * 4 + 2],
                z1 = d_rot[i * 4 + 3];
    out_rot[i * 4 + 0] = -x1 * x0 - y1 * y0 - z1 * z0 + w1 * w0;
    out_rot[i * 4 + 1] = x1 * w0 + y1 * z0 - z1 * y0 + w1 * x0;
    out_rot[i * 4 + 2] = -x1 * z0 + y1 * w0 + z1 * x0 + w1 * y0;
    out_rot[i * 4 + 3] = x1 * y0 - y1 * x0 + z1 * w0 + w1 * z0;
}

// ---------------------------------------------------------------------------
// log(I0/I) → DSA 灰度
// ---------------------------------------------------------------------------
__global__ void log_i_to_gray_kernel(int n, float* __restrict__ img) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = img[i];
    img[i] = expf(-fminf(fmaxf(v, 1e-3f), 14.0f));
}

}  // namespace

void apply_deform(const ApplyDeformArgs& a, float* out_means, float* out_scales,
                  float* out_rotations, float* out_density, cudaStream_t stream) {
    if (a.n <= 0) return;
    const int blocks = (a.n + kThreads - 1) / kThreads;

    apply_deform_kernel<<<blocks, kThreads, 0, stream>>>(
        a.n, a.means, a.scales, a.density, a.d_xyz, a.d_scaling, a.d_density,
        a.flow_multiplicative ? 1 : 0, out_means, out_scales, out_density);
    XGS_CUDA_CHECK(cudaGetLastError());

    deform_quat_kernel<<<blocks, kThreads, 0, stream>>>(a.n, a.rotations,
                                                        a.d_rotation, out_rotations);
    XGS_CUDA_CHECK(cudaGetLastError());
}

void log_i_to_gray(GpuBuffer& log_i, cudaStream_t stream) {
    const int n = static_cast<int>(log_i.size());
    if (n <= 0) return;
    log_i_to_gray_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(n,
                                                                               log_i.data());
    XGS_CUDA_CHECK(cudaGetLastError());
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
}


// ---------------------------------------------------------------- backward
namespace {

// new_means = means + d_xyz；new_scales = scales*(1+d_scaling)
__global__ void deform_bwd_ms(int n, const float* __restrict__ means,
                              const float* __restrict__ scales,
                              const float* __restrict__ density,
                              const float* __restrict__ d_scaling,
                              const float* __restrict__ d_density,
                              const float* __restrict__ g_new_means,
                              const float* __restrict__ g_new_scales,
                              const float* __restrict__ g_new_density,
                              int multiplicative, float* __restrict__ g_means,
                              float* __restrict__ g_scales,
                              float* __restrict__ g_d_dxyz,
                              float* __restrict__ g_d_scaling,
                              float* __restrict__ g_density,
                              float* __restrict__ g_d_density) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int k = i * 3 + c;
        g_means[k] = g_new_means[k];
        g_d_dxyz[k] = g_new_means[k];
        // new_scales = scales * (1 + d_scaling)
        const float s = scales[k];
        const float gs = g_new_scales[k];
        g_scales[k] = gs * (1.0f + d_scaling[k]);
        g_d_scaling[k] = gs * s;
    }
    if (multiplicative) {
        // new_density = density * d_density
        g_density[i] = g_new_density[i] * d_density[i];
        g_d_density[i] = g_new_density[i] * density[i];
    } else {
        // new_density = density + d_density
        g_density[i] = g_new_density[i];
        g_d_density[i] = g_new_density[i];
    }
}

/// new_rot = q1 * q0（q1 = d_rotation，q0 = rotations），Hamilton，wxyz。
__global__ void deform_bwd_quat(int n, const float* __restrict__ rot,
                                const float* __restrict__ d_rot,
                                const float* __restrict__ g_new_rot,
                                float* __restrict__ g_rot,
                                float* __restrict__ g_d_rot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float w0 = rot[i * 4 + 0], x0 = rot[i * 4 + 1], y0 = rot[i * 4 + 2],
                z0 = rot[i * 4 + 3];
    const float w1 = d_rot[i * 4 + 0], x1 = d_rot[i * 4 + 1], y1 = d_rot[i * 4 + 2],
                z1 = d_rot[i * 4 + 3];
    const float gw = g_new_rot[i * 4 + 0], gx = g_new_rot[i * 4 + 1],
                gy = g_new_rot[i * 4 + 2], gz = g_new_rot[i * 4 + 3];

    // dL/dq0
    g_rot[i * 4 + 0] = gw * w1 + gx * x1 + gy * y1 + gz * z1;
    g_rot[i * 4 + 1] = -gw * x1 + gx * w1 + gy * z1 - gz * y1;
    g_rot[i * 4 + 2] = -gw * y1 - gx * z1 + gy * w1 + gz * x1;
    g_rot[i * 4 + 3] = -gw * z1 + gx * y1 - gy * x1 + gz * w1;
    // dL/dq1
    g_d_rot[i * 4 + 0] = gw * w0 + gx * x0 + gy * y0 + gz * z0;
    g_d_rot[i * 4 + 1] = -gw * x0 + gx * w0 - gy * z0 + gz * y0;
    g_d_rot[i * 4 + 2] = -gw * y0 + gx * z0 + gy * w0 - gz * x0;
    g_d_rot[i * 4 + 3] = -gw * z0 - gx * y0 + gy * x0 + gz * w0;
}

constexpr int kThr = 256;

}  // namespace

ApplyDeformGrads apply_deform_backward(const ApplyDeformBwdArgs& a,
                                       cudaStream_t stream) {
    ApplyDeformGrads g;
    g.n = a.n;
    if (a.n <= 0) return g;
    const size_t n = (size_t)a.n;
    g.d_means.reset(n * 3);
    g.d_scales.reset(n * 3);
    g.d_rotations.reset(n * 4);
    g.d_density.reset(n);
    g.d_d_xyz.reset(n * 3);
    g.d_d_scaling.reset(n * 3);
    g.d_d_rotation.reset(n * 4);
    g.d_d_density.reset(n);

    const int blk = ((int)n + kThr - 1) / kThr;
    deform_bwd_ms<<<blk, kThr, 0, stream>>>(
        a.n, a.means, a.scales, a.density, a.d_scaling, a.d_density, a.g_new_means,
        a.g_new_scales, a.g_new_density, a.flow_multiplicative ? 1 : 0,
        g.d_means.data(), g.d_scales.data(), g.d_d_xyz.data(), g.d_d_scaling.data(),
        g.d_density.data(), g.d_d_density.data());
    XGS_CUDA_CHECK(cudaGetLastError());

    deform_bwd_quat<<<blk, kThr, 0, stream>>>(a.n, a.rotations, a.d_rotation,
                                              a.g_new_rotations, g.d_rotations.data(),
                                              g.d_d_rotation.data());
    XGS_CUDA_CHECK(cudaGetLastError());
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return g;
}

}  // namespace xgs
