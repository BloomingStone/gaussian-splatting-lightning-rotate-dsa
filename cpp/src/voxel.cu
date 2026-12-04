// Step 4：3D 体素化前向 = gs_voxelizer 的 host 编排（去 torch 化）。
//
// 调用序列与 fact-gs `fact_gs/voxelize.py :: voxelize_proj` 一一对应：
//   1) optim_to_render_forward → pos3d_radii / conics / tile 范围
//   2) num_tiles_hit 前缀和 → cum_tiles_hit，得 num_intersects
//   3) tile↔高斯对 + CUB 基数排序 + 每 tile 区间
//   4) voxelize_forward → 逐体素累积
//
// 注意：第 1 步与第 4 步的 vol_size 轴序**不同**（见 voxel.h 顶部说明）。
#include "xray_gs/voxel.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include <cub/cub.cuh>

#include "gs_voxelizer/config.h"
#include "gs_voxelizer/bin_and_sort_gaussians.cuh"
#include "gs_voxelizer/optim_to_render.cuh"
#include "gs_voxelizer/voxelize.cuh"

namespace xgs {
namespace {

constexpr int kThreads = N_THREADS;

size_t floats_for_bytes(size_t bytes) {
    return (bytes + sizeof(float) - 1) / sizeof(float);
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

/// raw (nz,ny,nx) → 仿射轴序 + perm/flip，单次 gather。
__global__ void to_affine_kernel(int total, int n0, int n1, int n2, int nx, int ny,
                                 int nz, int perm0, int perm1, int perm2, int sg0,
                                 int sg1, int sg2, const float* __restrict__ raw,
                                 float* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;

    // 输出坐标
    const int o2 = i % n2;
    const int t1 = i / n2;
    const int o1 = t1 % n1;
    const int o0 = t1 / n1;

    const int oc[3] = {o0, o1, o2};
    const int perm[3] = {perm0, perm1, perm2};
    const int sg[3] = {sg0, sg1, sg2};
    const int nv[3] = {nx, ny, nz};

    int v[3] = {0, 0, 0};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        v[perm[k]] = (sg[k] < 0) ? (nv[k] - 1 - oc[k]) : oc[k];
    }

    // raw 布局 [z][y][x]，x 最快
    const size_t idx = (size_t)v[2] * (size_t)ny * (size_t)nx +
                       (size_t)v[1] * (size_t)nx + (size_t)v[0];
    out[i] = raw[idx];
}

}  // namespace

GpuBuffer voxelize_raw(const VoxelizeArgs& a, int out_shape[3], cudaStream_t stream) {
    if (a.n <= 0) throw std::runtime_error("voxelize: n <= 0");
    const int n = a.n;
    const int nx = a.shape[0], ny = a.shape[1], nz = a.shape[2];
    if (nx <= 0 || ny <= 0 || nz <= 0) throw std::runtime_error("voxelize: 形状非法");
    out_shape[0] = nz;
    out_shape[1] = ny;
    out_shape[2] = nx;

    const float ext_x = a.spacing[0] * (float)nx;
    const float ext_y = a.spacing[1] * (float)ny;
    const float ext_z = a.spacing[2] * (float)nz;

    // kernel 的两套 vol_size 轴序
    const dim3 vol_size_otr(nz, ny, nx);  // optim_to_render:  .x=nz, .z=nx
    const dim3 vol_size_vox(nx, ny, nz);  // voxelize:         .x=nx, .z=nz
    const dim3 tile_bounds(ceil_div(nx, BLOCK_X), ceil_div(ny, BLOCK_Y),
                           ceil_div(nz, BLOCK_Z));
    // vol_size_world / center 按 (z,y,x) 传入
    const float3 vol_world = make_float3(ext_z, ext_y, ext_x);
    const float3 vol_center = make_float3(a.center[2], a.center[1], a.center[0]);

    const int num_tiles = tile_bounds.x * tile_bounds.y * tile_bounds.z;

    // --- 1) 逐高斯几何量 ---
    GpuBuffer pos3d_radii((size_t)n * 4);
    GpuBuffer conics((size_t)n * 6);
    GpuBuffer tile_min((size_t)n * 3);
    GpuBuffer tile_max((size_t)n * 3);
    GpuBuffer num_tiles_hit((size_t)n);
    GpuBuffer cum_tiles_hit((size_t)n);
    XGS_CUDA_CHECK(cudaMemsetAsync(pos3d_radii.data(), 0, pos3d_radii.size() * 4, stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(conics.data(), 0, conics.size() * 4, stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(tile_min.data(), 0, tile_min.size() * 4, stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(tile_max.data(), 0, tile_max.size() * 4, stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(num_tiles_hit.data(), 0, num_tiles_hit.size() * 4, stream));

    optim_to_render_forward<1><<<ceil_div(n, kThreads), kThreads, 0, stream>>>(
        n, reinterpret_cast<const float3*>(a.means),
        reinterpret_cast<const float3*>(a.scales),
        reinterpret_cast<const float4*>(a.rotations), a.intensity, vol_size_otr,
        tile_bounds, vol_world, vol_center,
        reinterpret_cast<float4*>(pos3d_radii.data()), conics.data(),
        reinterpret_cast<int3*>(tile_min.data()),
        reinterpret_cast<int3*>(tile_max.data()),
        reinterpret_cast<int32_t*>(num_tiles_hit.data()));
    XGS_CUDA_CHECK(cudaGetLastError());

    // --- 2) 前缀和 ---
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

    // --- 3) 分桶排序 ---
    GpuBuffer out_vol((size_t)nz * ny * nx);
    XGS_CUDA_CHECK(cudaMemsetAsync(out_vol.data(), 0, out_vol.size() * sizeof(float), stream));

    if (num_intersects > 0) {
        GpuBuffer isect_ids(num_intersects), gaussian_ids(num_intersects);
        GpuBuffer isect_ids_sorted(num_intersects), gaussian_ids_sorted(num_intersects);

        map_gaussian_to_intersects<<<ceil_div(n, kThreads), kThreads, 0, stream>>>(
            n, reinterpret_cast<int3*>(tile_min.data()),
            reinterpret_cast<int3*>(tile_max.data()),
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

        GpuBuffer tile_bins((size_t)num_tiles * 2);
        XGS_CUDA_CHECK(cudaMemsetAsync(tile_bins.data(), 0, tile_bins.size() * sizeof(float),
                                       stream));
        get_tile_bin_edges<<<ceil_div(num_intersects, kThreads), kThreads, 0, stream>>>(
            num_intersects, reinterpret_cast<int32_t*>(isect_ids_sorted.data()),
            reinterpret_cast<int2*>(tile_bins.data()));
        XGS_CUDA_CHECK(cudaGetLastError());

        // --- 4) 逐体素累积 ---
        const dim3 block_dim(BLOCK_X, BLOCK_Y, BLOCK_Z);
        voxelize_forward<1><<<tile_bounds, block_dim, 0, stream>>>(
            tile_bounds, vol_size_vox,
            reinterpret_cast<int32_t*>(gaussian_ids_sorted.data()),
            reinterpret_cast<int2*>(tile_bins.data()),
            reinterpret_cast<float4*>(pos3d_radii.data()), conics.data(), a.intensity,
            out_vol.data());
        XGS_CUDA_CHECK(cudaGetLastError());
    }
    // num_intersects == 0 时所有 tile_bins 为 {0,0}，输出保持 0（等价 python 早退）。

    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return out_vol;
}

GpuBuffer align_volume(const GpuBuffer& raw, const int xyz_shape[3], const int perm[3],
                       const int signs[3], int out_shape[3], cudaStream_t stream) {
    for (int k = 0; k < 3; ++k) out_shape[k] = xyz_shape[perm[k]];
    const int total = out_shape[0] * out_shape[1] * out_shape[2];
    GpuBuffer out((size_t)total);
    if (total == 0) return out;

    const int threads = 256;
    to_affine_kernel<<<ceil_div(total, threads), threads, 0, stream>>>(
        total, out_shape[0], out_shape[1], out_shape[2], xyz_shape[0], xyz_shape[1],
        xyz_shape[2], perm[0], perm[1], perm[2], signs[0], signs[1], signs[2],
        raw.data(), out.data());
    XGS_CUDA_CHECK(cudaGetLastError());
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

bool affine_perm_signs(const double affine[16], const int shape[3], int perm[3],
                       int signs[3]) {
    // A: 3x3（行主序，voxel→world），spacing = |A 的列|
    double A[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) A[r][c] = affine[r * 4 + c];

    double sp[3];
    for (int c = 0; c < 3; ++c) {
        sp[c] = std::sqrt(A[0][c] * A[0][c] + A[1][c] * A[1][c] + A[2][c] * A[2][c]);
    }
    for (int c = 0; c < 3; ++c) {
        if (sp[c] <= 0) return false;
    }

    double D[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) D[r][c] = A[r][c] / sp[c];

    // perm[c] = argmax_r |D[r][c]|   （对每一列找主方向）
    for (int c = 0; c < 3; ++c) {
        int best = 0;
        double bv = -1.0;
        for (int r = 0; r < 3; ++r) {
            const double v = std::fabs(D[r][c]);
            if (v > bv) { bv = v; best = r; }
        }
        perm[c] = best;
    }
    if (perm[0] == perm[1] || perm[0] == perm[2] || perm[1] == perm[2]) return false;

    for (int c = 0; c < 3; ++c) signs[c] = D[perm[c]][c] < 0 ? -1 : 1;
    (void)shape;
    return true;
}

}  // namespace xgs
