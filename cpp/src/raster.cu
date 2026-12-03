// Step 3：X 射线投影前向（形变应用 + 投影分桶排序 + Beer-Lambert 累积）。
//
// kernel 本体来自 fact-gs 的 gs_ct_rasterizer（MIT），此处只补齐 host 编排：
//   1) 逐高斯投影 → pos2d / conics_mu / radii / tile 范围
//   2) num_tiles_hit 前缀和 → cum_tiles_hit，得到 num_intersects
//   3) tile↔高斯对生成 + CUB 基数排序 + 每 tile 区间
//   4) 逐像素累积 intensity * alpha
//
// 与 python 端 `fact_gs/rasterize.py: rasterize_proj` 的调用序列一一对应。
#include "xray_gs/raster.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <cub/cub.cuh>

#include "gs_ct_rasterizer/config.h"
#include "gs_ct_rasterizer/bin_and_sort_gaussians.cuh"
#include "gs_ct_rasterizer/optim_to_render.cuh"
#include "gs_ct_rasterizer/rasterize.cuh"

namespace xgs {
namespace {

/// 按字节数申请 CUB 临时空间（向上取整到 float）。
size_t floats_for_bytes(size_t bytes) { return (bytes + sizeof(float) - 1) / sizeof(float); }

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

constexpr int kThreads = N_THREADS;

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

GpuBuffer render_log_i(const RenderArgs& a, cudaStream_t stream) {
    if (a.n <= 0) throw std::runtime_error("render_log_i: n <= 0");
    const int n = a.n;
    const uint2 image_size = make_uint2(static_cast<unsigned>(a.width),
                                        static_cast<unsigned>(a.height));
    const float focal_y = a.height / (2.0f * a.tan_fovy);
    const float focal_x = a.width / (2.0f * a.tan_fovx);
    const dim3 tile_grid((a.width + BLOCK_X - 1) / BLOCK_X,
                         (a.height + BLOCK_Y - 1) / BLOCK_Y, 1);
    const int num_tiles = static_cast<int>(tile_grid.x * tile_grid.y);

    // --- 0) 相机矩阵上传（kernel 按 device 指针读）------------------------
    GpuBuffer d_w2c(16), d_proj(16);
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_w2c.data(), a.world_to_camera, 16 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_proj.data(), a.full_projection, 16 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));

    // --- 1) 逐高斯几何量 -------------------------------------------------
    GpuBuffer pos2d(static_cast<size_t>(n) * 2);
    GpuBuffer conics_mu(static_cast<size_t>(n) * 4);
    GpuBuffer radii(n);
    GpuBuffer num_tiles_hit(n);
    GpuBuffer tile_min(static_cast<size_t>(n) * 2);
    GpuBuffer tile_max(static_cast<size_t>(n) * 2);
    GpuBuffer cum_tiles_hit(n);

    optim_to_render_forward<1><<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        n, reinterpret_cast<const float3*>(a.means),
        reinterpret_cast<const float3*>(a.scales),
        reinterpret_cast<const float4*>(a.rotations), a.intensity,
        d_w2c.data(), d_proj.data(), focal_x, focal_y, a.tan_fovx,
        a.tan_fovy, image_size, tile_grid, a.mode,
        reinterpret_cast<float2*>(pos2d.data()),
        reinterpret_cast<float4*>(conics_mu.data()), radii.data(),
        reinterpret_cast<int32_t*>(num_tiles_hit.data()),
        reinterpret_cast<int2*>(tile_min.data()),
        reinterpret_cast<int2*>(tile_max.data()));
    XGS_CUDA_CHECK(cudaGetLastError());

    // --- 2) 前缀和 → num_intersects -------------------------------------
    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes,
                                  reinterpret_cast<const int32_t*>(num_tiles_hit.data()),
                                  reinterpret_cast<int32_t*>(cum_tiles_hit.data()), n,
                                  stream);
    GpuBuffer scan_tmp(floats_for_bytes(scan_bytes));
    cub::DeviceScan::InclusiveSum(scan_tmp.data(), scan_bytes,
                                  reinterpret_cast<const int32_t*>(num_tiles_hit.data()),
                                  reinterpret_cast<int32_t*>(cum_tiles_hit.data()), n,
                                  stream);
    int32_t num_intersects = 0;
    XGS_CUDA_CHECK(cudaMemcpyAsync(&num_intersects,
                                   reinterpret_cast<int32_t*>(cum_tiles_hit.data()) + (n - 1),
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (a.debug_prefix) {
        auto dump = [&](const char* nm, const GpuBuffer& b, size_t cnt) {
            std::vector<float> h(cnt);
            b.download(h.data(), cnt);
            FILE* f = std::fopen((std::string(a.debug_prefix) + "_" + nm + ".bin").c_str(), "wb");
            std::fwrite(h.data(), sizeof(float), cnt, f);
            std::fclose(f);
        };
        dump("pos2d", pos2d, (size_t)n * 2);
        dump("conics", conics_mu, (size_t)n * 4);
        dump("radii", radii, (size_t)n);
        dump("nthit", num_tiles_hit, (size_t)n);
        std::fprintf(stderr, "[dbg] num_intersects=%d\n", num_intersects);
    }

    // --- 3) tile↔高斯对 + 排序 + 每 tile 区间 ---------------------------
    GpuBuffer out_img(static_cast<size_t>(a.height) * a.width);
    XGS_CUDA_CHECK(cudaMemsetAsync(out_img.data(), 0, out_img.size() * sizeof(float), stream));

    GpuBuffer tile_bins(static_cast<size_t>(num_tiles) * 2);
    XGS_CUDA_CHECK(cudaMemsetAsync(tile_bins.data(), 0, tile_bins.size() * sizeof(float), stream));

    if (num_intersects > 0) {
        GpuBuffer isect_ids(num_intersects);
        GpuBuffer gaussian_ids(num_intersects);
        GpuBuffer isect_ids_sorted(num_intersects);
        GpuBuffer gaussian_ids_sorted(num_intersects);

        const int2 tile_bounds = make_int2((a.width + BLOCK_X - 1) / BLOCK_X,
                                           (a.height + BLOCK_Y - 1) / BLOCK_Y);
        map_gaussian_to_intersects<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            n, reinterpret_cast<int2*>(tile_min.data()),
            reinterpret_cast<int2*>(tile_max.data()),
            reinterpret_cast<int32_t*>(cum_tiles_hit.data()), tile_bounds,
            reinterpret_cast<int32_t*>(isect_ids.data()),
            reinterpret_cast<int32_t*>(gaussian_ids.data()));
        XGS_CUDA_CHECK(cudaGetLastError());

        size_t sort_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes, reinterpret_cast<int32_t*>(isect_ids.data()),
            reinterpret_cast<int32_t*>(isect_ids_sorted.data()),
            reinterpret_cast<int32_t*>(gaussian_ids.data()),
            reinterpret_cast<int32_t*>(gaussian_ids_sorted.data()), num_intersects, 0,
            sizeof(int32_t) * 8, stream);
        GpuBuffer sort_tmp(floats_for_bytes(sort_bytes));
        cub::DeviceRadixSort::SortPairs(
            sort_tmp.data(), sort_bytes, reinterpret_cast<int32_t*>(isect_ids.data()),
            reinterpret_cast<int32_t*>(isect_ids_sorted.data()),
            reinterpret_cast<int32_t*>(gaussian_ids.data()),
            reinterpret_cast<int32_t*>(gaussian_ids_sorted.data()), num_intersects, 0,
            sizeof(int32_t) * 8, stream);

        get_tile_bin_edges<<<(num_intersects + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            num_intersects, reinterpret_cast<int32_t*>(isect_ids_sorted.data()),
            reinterpret_cast<int2*>(tile_bins.data()));
        XGS_CUDA_CHECK(cudaGetLastError());

        // --- 4) 逐像素累积 ---------------------------------------------
        const dim3 block_dim(BLOCK_X, BLOCK_Y, 1);
        rasterize_forward<1><<<tile_grid, block_dim, 0, stream>>>(
            tile_grid, image_size,
            reinterpret_cast<int32_t*>(gaussian_ids_sorted.data()),
            reinterpret_cast<int2*>(tile_bins.data()),
            reinterpret_cast<float2*>(pos2d.data()),
            reinterpret_cast<float4*>(conics_mu.data()), a.intensity, out_img.data());
        XGS_CUDA_CHECK(cudaGetLastError());
    }
    // num_intersects == 0 时所有 tile_bins 均为 {0,0}，out_img 保持 memset 的 0，
    // 与 python 的早退分支等价，无需再启动 kernel。

    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return out_img;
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
