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

constexpr int kThreads = N_THREADS;

}  // namespace

GpuBuffer render_log_i(const RenderArgs& a, cudaStream_t stream) {
    RenderCache unused;
    return render_log_i_cached(a, unused, stream);
}

GpuBuffer render_log_i_cached(const RenderArgs& a, RenderCache& cache,
                              cudaStream_t stream) {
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
    cache.n = n; cache.h = a.height; cache.w = a.width; cache.num_tiles = num_tiles;
    cache.valid = false;
    GpuBuffer& pos2d = cache.pos2d;
    GpuBuffer& conics_mu = cache.conics_mu;
    GpuBuffer& radii = cache.radii;
    GpuBuffer& num_tiles_hit = cache.num_tiles_hit;
    GpuBuffer& tile_min = cache.tile_min;
    GpuBuffer& tile_max = cache.tile_max;
    GpuBuffer& cum_tiles_hit = cache.cum_tiles_hit;
    pos2d.reset(static_cast<size_t>(n) * 2);
    conics_mu.reset(static_cast<size_t>(n) * 4);
    radii.reset(n);
    num_tiles_hit.reset(n);
    tile_min.reset(static_cast<size_t>(n) * 2);
    tile_max.reset(static_cast<size_t>(n) * 2);
    cum_tiles_hit.reset(n);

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

    GpuBuffer& tile_bins = cache.tile_bins;
    tile_bins.reset(static_cast<size_t>(num_tiles) * 2);
    XGS_CUDA_CHECK(cudaMemsetAsync(tile_bins.data(), 0, tile_bins.size() * sizeof(float), stream));

    if (num_intersects > 0) {
        GpuBuffer isect_ids(num_intersects);
        GpuBuffer gaussian_ids(num_intersects);
        GpuBuffer isect_ids_sorted(num_intersects);
        GpuBuffer& gaussian_ids_sorted = cache.ids_sorted;   // 反向要用，留在 cache
        gaussian_ids_sorted.reset(num_intersects);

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
    cache.valid = cache.ids_sorted.size() > 0;
    return out_img;
}


RenderGrads render_log_i_backward(const RenderArgs& a, const RenderCache& cache,
                                  const float* dL_dlog_i, cudaStream_t stream) {
    if (!cache.valid) {
        // 前向没有任何高斯命中 tile（整幅图为 0）。此时损失对参数的梯度恒为 0，
        // 训练早期很容易出现，不能当错误抛。
        RenderGrads g;
        g.n = a.n;
        g.d_means.reset((size_t)a.n * 3);
        g.d_scales.reset((size_t)a.n * 3);
        g.d_rotations.reset((size_t)a.n * 4);
        g.d_density.reset((size_t)a.n * 1);
        g.d_pos2d.reset((size_t)a.n * 2);
        for (GpuBuffer* b : {&g.d_means, &g.d_scales, &g.d_rotations, &g.d_density,
                             &g.d_pos2d}) {
            XGS_CUDA_CHECK(cudaMemsetAsync(b->data(), 0, b->size() * 4, stream));
        }
        XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
        return g;
    }
    const int n = a.n;
    const uint2 image_size = make_uint2(static_cast<unsigned>(a.width),
                                        static_cast<unsigned>(a.height));
    const float focal_y = a.height / (2.0f * a.tan_fovy);
    const float focal_x = a.width / (2.0f * a.tan_fovx);
    const dim3 tile_grid((a.width + BLOCK_X - 1) / BLOCK_X,
                         (a.height + BLOCK_Y - 1) / BLOCK_Y, 1);

    GpuBuffer d_w2c(16), d_proj(16);
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_w2c.data(), a.world_to_camera, 16 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_proj.data(), a.full_projection, 16 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));

    // 1) 逐像素反向 → dL/d(pos2d), dL/d(conics_mu), dL/d(intensity)
    GpuBuffer d_pos2d((size_t)n * 2), d_conics((size_t)n * 4), d_inten(n);
    XGS_CUDA_CHECK(cudaMemsetAsync(d_pos2d.data(), 0, d_pos2d.size() * 4, stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(d_conics.data(), 0, d_conics.size() * 4, stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(d_inten.data(), 0, d_inten.size() * 4, stream));
    {
        const dim3 block_dim(BLOCK_X, BLOCK_Y, 1);
        rasterize_backward<1><<<tile_grid, block_dim, 0, stream>>>(
            tile_grid, image_size,
            reinterpret_cast<const int32_t*>(cache.ids_sorted.data()),
            reinterpret_cast<const int2*>(cache.tile_bins.data()),
            reinterpret_cast<const float2*>(cache.pos2d.data()),
            reinterpret_cast<const float4*>(cache.conics_mu.data()), a.intensity,
            dL_dlog_i, reinterpret_cast<float2*>(d_pos2d.data()),
            reinterpret_cast<float4*>(d_conics.data()), d_inten.data());
        XGS_CUDA_CHECK(cudaGetLastError());
    }

    // 2) 逐高斯反向 → dL/d(means), dL/d(scales), dL/d(rotations)
    RenderGrads g;
    g.n = n;
    g.d_means.reset((size_t)n * 3);
    g.d_scales.reset((size_t)n * 3);
    g.d_rotations.reset((size_t)n * 4);
    g.d_density = std::move(d_inten);
    // optim_to_render_backward 对 radii<=0 的高斯直接 return（不写输出），
    // 所以这三个缓冲必须先清零。否则 cudaMalloc 复用的残留数据会当成梯度，
    // 实测能让 d_means 偏大 1e5 倍（Step 6 的独立测试恰好拿到干净内存，
    // 掩盖了这个 bug；接进训练循环（image_loss 先分配过一批临时缓冲）才暴露）。
    for (GpuBuffer* b : {&g.d_means, &g.d_scales, &g.d_rotations}) {
        XGS_CUDA_CHECK(cudaMemsetAsync(b->data(), 0, b->size() * 4, stream));
    }
    optim_to_render_backward<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        n, reinterpret_cast<const float3*>(a.means),
        reinterpret_cast<const float3*>(a.scales),
        reinterpret_cast<const float4*>(a.rotations), d_w2c.data(), d_proj.data(),
        focal_x, focal_y, a.tan_fovx, a.tan_fovy, a.mode, cache.radii.data(),
        reinterpret_cast<const float2*>(d_pos2d.data()),
        reinterpret_cast<const float4*>(d_conics.data()),
        reinterpret_cast<float3*>(g.d_means.data()),
        reinterpret_cast<float3*>(g.d_scales.data()),
        reinterpret_cast<float4*>(g.d_rotations.data()));
    XGS_CUDA_CHECK(cudaGetLastError());
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    // d_pos2d 就是 python 的 means2D.grad，densify 的梯度判据直接用它。
    // 必须在 optim_to_render_backward 之后才能 move（kernel 还在读）。
    g.d_pos2d = std::move(d_pos2d);
    return g;
}

}  // namespace xgs
