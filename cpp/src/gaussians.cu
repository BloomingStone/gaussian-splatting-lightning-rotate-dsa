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

}  // namespace xgs
