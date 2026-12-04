// Step 8 实现：densify / prune / density reset。
//
// 所有"逐行"操作都走同一个 gather 内核：
//   gather(src):  new[i] = old[src[i]]，src[i] < 0 时整行置零。
// 这样参数、梯度、Adam 矩自动保持一致，且新增行天然是零状态 —— 正好
// 对应 python `_resize_state` 里 `cat([state, zeros])` 的行为。
#include "xray_gs/densify.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <curand_kernel.h>

namespace xgs {
namespace {

constexpr int kThreads = 256;

// ---------------------------------------------------------------------------
// 激活函数
// ---------------------------------------------------------------------------
__device__ __forceinline__ float softplus_fwd(float x) {
    // nn.Softplus(beta=1, threshold=10): x > 10 时直接返回 x
    if (x > kSoftplusThreshold) return x;
    // **不能**直接写 log1pf(expf(x))：--use_fast_math 会把它换成近似指令，
    // 与 PyTorch 的精确 expf+log1pf 差 1 ULP。而 prune 的判据是
    // `density < cull_threshold`，1 ULP 就足以把一个高斯卡在边界两侧。
    // 这里用 double 做中间舍入，等价地复现「fp32 exp 再 fp32 log1p」。
    const float e = (float)exp((double)x);
    return (float)log1p((double)e);
}

__device__ __forceinline__ float softplus_inv(float y) {
    // python inverse_softplus(beta=1, eps=1e-6):
    //   stable = log(expm1(y) + 1e-6); is_large = y > 9; return is_large ? y : stable
    // 同理用 double 中间量复现 fp32 expm1 + log。
    const float m = (float)expm1((double)y);
    const float stable = (float)log((double)(m + 1e-6f));
    return y > 9.0f ? y : stable;
}

__global__ void softplus_fwd_kernel(const float* __restrict__ in,
                                    float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = softplus_fwd(in[i]);
}

__global__ void softplus_inv_kernel(const float* __restrict__ in,
                                    float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = softplus_inv(in[i]);
}

__global__ void density_activate_kernel(const float* __restrict__ raw,
                                        float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kMuWater * softplus_fwd(raw[i]);
}

/// 已知目标激活密度，反解 raw。
__global__ void density_raw_from_target_kernel(const float* __restrict__ target_act,
                                               float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = softplus_inv(target_act[i] / kMuWater);
}

__global__ void normalize_rot_kernel(const float* __restrict__ q,
                                     float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 v = reinterpret_cast<const float4*>(q)[i];
    const float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float inv = len > 0.f ? 1.f / len : 0.f;
    reinterpret_cast<float4*>(out)[i] =
        make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
}

/// softplus'(x)：x>threshold 时为 1，否则 sigmoid(x)。用 double 避开 fast-math。
__device__ __forceinline__ float softplus_grad(float x) {
    if (x > kSoftplusThreshold) return 1.f;
    return (float)(1.0 / (1.0 + exp(-(double)x)));
}

__global__ void activation_bwd_kernel(const float* __restrict__ raw_s,
                                      const float* __restrict__ raw_r,
                                      const float* __restrict__ raw_d,
                                      float* __restrict__ g_s,
                                      float* __restrict__ g_r,
                                      float* __restrict__ g_d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // scale: softplus 的反向
    for (int c = 0; c < 3; ++c) {
        g_s[(size_t)i * 3 + c] *= softplus_grad(raw_s[(size_t)i * 3 + c]);
    }
    // rotation: q̂ = q/|q| 的反向
    {
        const float4 q = reinterpret_cast<const float4*>(raw_r)[i];
        float4 g = reinterpret_cast<float4*>(g_r)[i];
        const float len = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (len > 0.f) {
            const float inv = 1.f / len;
            const float qx = q.x * inv, qy = q.y * inv, qz = q.z * inv,
                        qw = q.w * inv;
            const float dot = qx * g.x + qy * g.y + qz * g.z + qw * g.w;
            g.x = (g.x - qx * dot) * inv;
            g.y = (g.y - qy * dot) * inv;
            g.z = (g.z - qz * dot) * inv;
            g.w = (g.w - qw * dot) * inv;
        } else {
            g = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        reinterpret_cast<float4*>(g_r)[i] = g;
    }
    // density: MU_WATER * softplus(raw)
    g_d[i] *= kMuWater * softplus_grad(raw_d[i]);
}

// ---------------------------------------------------------------------------
// 统计量累积
// ---------------------------------------------------------------------------
// python:
//   max_radii2D[vis] = max(max_radii2D[vis], radii[vis])
//   g = means2D.grad.squeeze()[vis, :2]; norm = |g|
//   xyz_gradient_accum[vis] += norm; denom[vis] += 1
// 注意 visibility_filter 是 *当帧* 的 radii>0，与 max_radii2D 的历史值无关。
__global__ void accum_kernel(int n, const float* __restrict__ d_means2d,
                             const float* __restrict__ radii,
                             float* __restrict__ max_radii,
                             float* __restrict__ accum,
                             float* __restrict__ denom) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float r = radii[i];
    if (!(r > 0.f)) return;
    if (r > max_radii[i]) max_radii[i] = r;
    const float gx = d_means2d[2 * i + 0];
    const float gy = d_means2d[2 * i + 1];
    accum[i] += sqrtf(gx * gx + gy * gy);
    denom[i] += 1.f;
}

// ---------------------------------------------------------------------------
// 行 gather / 覆写
// ---------------------------------------------------------------------------
/// dst[i] = src[idx[i]]（cols 列）；idx[i] < 0 → 写入 0。
__global__ void gather_cols_kernel(const float* __restrict__ src,
                                   float* __restrict__ dst,
                                   const int* __restrict__ idx, int n_new,
                                   int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_new) return;
    const int s = idx[i];
    for (int c = 0; c < cols; ++c) {
        dst[(size_t)i * cols + c] = (s < 0) ? 0.f : src[(size_t)s * cols + c];
    }
}

__global__ void write_rows_kernel(float* __restrict__ means,
                                  float* __restrict__ scales,
                                  const int* __restrict__ rows,
                                  const float* __restrict__ new_means,
                                  const float* __restrict__ new_scales,
                                  int n_rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    const int r = rows[i];
    if (new_means) {
        reinterpret_cast<float3*>(means)[r] =
            reinterpret_cast<const float3*>(new_means)[i];
    }
    if (new_scales) {
        reinterpret_cast<float3*>(scales)[r] =
            reinterpret_cast<const float3*>(new_scales)[i];
    }
}

// ---------------------------------------------------------------------------
// Adam（逐元素）
// ---------------------------------------------------------------------------
__global__ void adam_kernel(float* __restrict__ p, const float* __restrict__ g,
                            float* __restrict__ m, float* __restrict__ v,
                            int n_el, float lr, float b1, float b2, float eps,
                            float bc1, float bc2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_el) return;
    const float gi = g[i];
    m[i] = b1 * m[i] + (1.f - b1) * gi;
    v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    // 与 torch Adam 一致：step_size = lr / bias_correction1，
    // denom = sqrt(v)/sqrt(bc2) + eps
    const float mh = m[i] / bc1;
    const float vh = v[i] / bc2;
    p[i] -= lr * mh / (sqrtf(vh) + eps);
}

// ---------------------------------------------------------------------------
// split 采样
// ---------------------------------------------------------------------------
/// 由四元数构造旋转矩阵（与 python build_rotation 一致，行主序）。
__device__ __forceinline__ void quat_to_mat(const float4 q, float R[3][3]) {
    const float len = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    const float inv = len > 0.f ? 1.f / len : 0.f;
    const float r = q.x * inv, x = q.y * inv, y = q.z * inv, z = q.w * inv;
    R[0][0] = 1.f - 2.f * (y * y + z * z);
    R[0][1] = 2.f * (x * y - r * z);
    R[0][2] = 2.f * (x * z + r * y);
    R[1][0] = 2.f * (x * y + r * z);
    R[1][1] = 1.f - 2.f * (x * x + z * z);
    R[1][2] = 2.f * (y * z - r * x);
    R[2][0] = 2.f * (x * z - r * y);
    R[2][1] = 2.f * (y * z + r * x);
    R[2][2] = 1.f - 2.f * (x * x + y * y);
}

__global__ void split_sample_kernel(const float* __restrict__ means,
                                    const float* __restrict__ scales_raw,
                                    const float* __restrict__ rotations,
                                    const int* __restrict__ idx, int n_sel,
                                    int N, const float* __restrict__ noise,
                                    float* __restrict__ out_means,
                                    float* __restrict__ out_scales,
                                    unsigned long long seed) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_sel * N;
    if (t >= total) return;
    // 注意：python 用的是 `.repeat(N, 1)`，语义是**整块平铺**：
    //   [g0, g1, ..., g_{m-1}, g0, g1, ..., g_{m-1}]
    // 不是「每个元素连续重复 N 次」。
    const int sel = t % n_sel;
    const int src = idx[sel];

    // 激活后的 scale 与旋转
    const float3 s = reinterpret_cast<const float3*>(scales_raw)[src];
    const float3 sa = make_float3(softplus_fwd(s.x), softplus_fwd(s.y),
                                  softplus_fwd(s.z));
    const float4 q = reinterpret_cast<const float4*>(rotations)[src];
    float R[3][3];
    quat_to_mat(q, R);

    float3 n;
    if (noise) {
        n = reinterpret_cast<const float3*>(noise)[t];
    } else {
        // 内部 RNG（Box-Muller）；校验时应传入外部噪声
        curandStatePhilox4_32_10_t st;
        curand_init(seed, (unsigned long long)t, 0, &st);
        const float u1 = fmaxf(curand_uniform(&st), 1e-7f);
        const float u2 = curand_uniform(&st);
        const float rad = sqrtf(-2.f * logf(u1));
        n = make_float3(rad * cosf(6.2831853f * u2),
                        rad * sinf(6.2831853f * u2), 0.f);
        const float u3 = fmaxf(curand_uniform(&st), 1e-7f);
        const float u4 = curand_uniform(&st);
        n.z = sqrtf(-2.f * logf(u3)) * cosf(6.2831853f * u4);
    }

    // samples = stds * noise   (torch.normal(mean=0, std=stds))
    const float3 samp = make_float3(sa.x * n.x, sa.y * n.y, sa.z * n.z);
    const float3 mu = reinterpret_cast<const float3*>(means)[src];

    float3 nm;
    nm.x = R[0][0] * samp.x + R[0][1] * samp.y + R[0][2] * samp.z + mu.x;
    nm.y = R[1][0] * samp.x + R[1][1] * samp.y + R[1][2] * samp.z + mu.y;
    nm.z = R[2][0] * samp.x + R[2][1] * samp.y + R[2][2] * samp.z + mu.z;
    reinterpret_cast<float3*>(out_means)[t] = nm;

    // raw_scale = inv_softplus(activated / (0.8 * N))
    const float d = 0.8f * (float)N;
    reinterpret_cast<float3*>(out_scales)[t] =
        make_float3(softplus_inv(sa.x / d), softplus_inv(sa.y / d),
                    softplus_inv(sa.z / d));
}

}  // namespace

// ---------------------------------------------------------------------------
// 工具
// ---------------------------------------------------------------------------
float host_quantile(std::vector<float> v, float p) {
    if (v.empty()) return 0.f;
    std::sort(v.begin(), v.end());
    const double q = (double)(v.size() - 1) * (double)p;
    const size_t lo = (size_t)std::floor(q);
    const size_t hi = (size_t)std::ceil(q);
    if (lo == hi) return v[lo];
    const double frac = q - (double)lo;
    return (float)((double)v[lo] + frac * ((double)v[hi] - (double)v[lo]));
}

void softplus_activate(const float* in, float* out, int n, cudaStream_t stream) {
    if (n <= 0) return;
    softplus_fwd_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        in, out, n);
}

void inv_softplus_activate(const float* in, float* out, int n,
                           cudaStream_t stream) {
    if (n <= 0) return;
    softplus_inv_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        in, out, n);
}

void split_sample(const float* means, const float* scales, const float* rotations,
                  const std::vector<int>& idx, int N, const float* noise,
                  float* out_means, float* out_raw_scales,
                  cudaStream_t stream) {
    const int n_sel = (int)idx.size();
    if (n_sel == 0) return;
    GpuBuffer d_idx(n_sel);
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_idx.data(), idx.data(), n_sel * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
    const int total = n_sel * N;
    split_sample_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        means, scales, rotations, reinterpret_cast<const int*>(d_idx.data()),
        n_sel, N, noise, out_means, out_raw_scales, 0x9E3779B97F4A7C15ull);
    XGS_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// GaussianStore
// ---------------------------------------------------------------------------
void GaussianStore::init(int n_rows, const float* h_means, const float* h_scales,
                         const float* h_rot, const float* h_den) {
    n = n_rows;
    means.reset((size_t)n * 3);
    scales.reset((size_t)n * 3);
    rotations.reset((size_t)n * 4);
    density.reset((size_t)n);
    g_means.reset((size_t)n * 3);
    g_scales.reset((size_t)n * 3);
    g_rotations.reset((size_t)n * 4);
    g_density.reset((size_t)n);
    m_means.reset((size_t)n * 3);
    v_means.reset((size_t)n * 3);
    m_scales.reset((size_t)n * 3);
    v_scales.reset((size_t)n * 3);
    m_rotations.reset((size_t)n * 4);
    v_rotations.reset((size_t)n * 4);
    m_density.reset((size_t)n);
    v_density.reset((size_t)n);

    means.upload(h_means, (size_t)n * 3);
    scales.upload(h_scales, (size_t)n * 3);
    rotations.upload(h_rot, (size_t)n * 4);
    density.upload(h_den, (size_t)n);
    zero_grad();
    XGS_CUDA_CHECK(cudaMemset(m_means.data(), 0, m_means.size() * 4));
    XGS_CUDA_CHECK(cudaMemset(v_means.data(), 0, v_means.size() * 4));
    XGS_CUDA_CHECK(cudaMemset(m_scales.data(), 0, m_scales.size() * 4));
    XGS_CUDA_CHECK(cudaMemset(v_scales.data(), 0, v_scales.size() * 4));
    XGS_CUDA_CHECK(cudaMemset(m_rotations.data(), 0, m_rotations.size() * 4));
    XGS_CUDA_CHECK(cudaMemset(v_rotations.data(), 0, v_rotations.size() * 4));
    XGS_CUDA_CHECK(cudaMemset(m_density.data(), 0, m_density.size() * 4));
    XGS_CUDA_CHECK(cudaMemset(v_density.data(), 0, v_density.size() * 4));
    adam_t = 0;
}

void GaussianStore::zero_grad(cudaStream_t stream) {
    for (GpuBuffer* b : {&g_means, &g_scales, &g_rotations, &g_density}) {
        if (b->size()) {
            XGS_CUDA_CHECK(cudaMemsetAsync(b->data(), 0, b->size() * 4, stream));
        }
    }
}

namespace {

/// 用 host 端 src 把全部缓冲重建一遍。
void gather_all(GaussianStore& st, const std::vector<int>& src,
                cudaStream_t stream) {
    const int n_new = (int)src.size();
    GpuBuffer d_idx(n_new ? n_new : 1);
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_idx.data(), src.data(), n_new * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));

    auto one = [&](GpuBuffer& buf, int cols) {
        GpuBuffer out((size_t)n_new * cols);
        if (n_new > 0) {
            gather_cols_kernel<<<(n_new + kThreads - 1) / kThreads, kThreads, 0,
                                 stream>>>(
                buf.data(), out.data(), reinterpret_cast<const int*>(d_idx.data()),
                n_new, cols);
            XGS_CUDA_CHECK(cudaGetLastError());
        }
        buf = std::move(out);
    };
    one(st.means, 3);
    one(st.scales, 3);
    one(st.rotations, 4);
    one(st.density, 1);
    one(st.g_means, 3);
    one(st.g_scales, 3);
    one(st.g_rotations, 4);
    one(st.g_density, 1);
    one(st.m_means, 3);
    one(st.v_means, 3);
    one(st.m_scales, 3);
    one(st.v_scales, 3);
    one(st.m_rotations, 4);
    one(st.v_rotations, 4);
    one(st.m_density, 1);
    one(st.v_density, 1);
    st.n = n_new;
}

}  // namespace

void GaussianStore::gather_rows(const std::vector<int>& src, cudaStream_t stream) {
    gather_all(*this, src, stream);
}

void GaussianStore::set_grads(const float* d_men, const float* d_sca,
                              const float* d_rot, const float* d_den,
                              cudaStream_t stream) {
    auto cp = [&](GpuBuffer& dst, const float* src) {
        if (src && dst.size()) {
            XGS_CUDA_CHECK(cudaMemcpyAsync(dst.data(), src, dst.size() * 4,
                                           cudaMemcpyDeviceToDevice, stream));
        }
    };
    cp(g_means, d_men);
    cp(g_scales, d_sca);
    cp(g_rotations, d_rot);
    cp(g_density, d_den);
}

void GaussianStore::chain_activation_backward(cudaStream_t stream) {
    if (n <= 0) return;
    activation_bwd_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        scales.data(), rotations.data(), density.data(), g_scales.data(),
        g_rotations.data(), g_density.data(), n);
    XGS_CUDA_CHECK(cudaGetLastError());
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void GaussianStore::append_from(const std::vector<int>& idx, int repeats,
                                bool tile, cudaStream_t stream) {
    if (idx.empty() || repeats <= 0) return;
    const int n_old = n;
    std::vector<int> src;
    src.reserve((size_t)n + idx.size() * (size_t)repeats);
    for (int i = 0; i < n; ++i) src.push_back(i);
    if (tile) {
        // torch `.repeat(N, 1)`：整块平铺 [g0..gm-1, g0..gm-1, ...]
        for (int k = 0; k < repeats; ++k) {
            for (int v : idx) src.push_back(v);
        }
    } else {
        // torch `.repeat_interleave(N)`：每个元素连续重复 N 次
        for (int v : idx) {
            for (int k = 0; k < repeats; ++k) src.push_back(v);
        }
    }
    gather_all(*this, src, stream);

    // 新增行的 Adam 矩与梯度必须为 0（python `_resize_state` 是
    // `cat([state, zeros])`）。不能沿用源行的动量，否则新点一上来就带历史。
    struct Tail { GpuBuffer* buf; int cols; };
    const Tail tails[] = {{&g_means, 3},     {&g_scales, 3},
                          {&g_rotations, 4}, {&g_density, 1},
                          {&m_means, 3},     {&v_means, 3},
                          {&m_scales, 3},    {&v_scales, 3},
                          {&m_rotations, 4}, {&v_rotations, 4},
                          {&m_density, 1},   {&v_density, 1}};
    const size_t added = src.size() - (size_t)n_old;
    for (const Tail& t : tails) {
        if (added == 0) break;
        XGS_CUDA_CHECK(cudaMemsetAsync(t.buf->data() + (size_t)n_old * t.cols, 0,
                                       added * t.cols * 4, stream));
    }
}

void GaussianStore::prune(const std::vector<char>& keep, cudaStream_t stream) {
    std::vector<int> src;
    src.reserve(keep.size());
    for (int i = 0; i < (int)keep.size(); ++i) {
        if (keep[i]) src.push_back(i);
    }
    gather_all(*this, src, stream);
}

void GaussianStore::write_rows(const std::vector<int>& rows, const float* d_means,
                               const float* d_scales, cudaStream_t stream) {
    const int n_rows = (int)rows.size();
    if (n_rows == 0) return;
    GpuBuffer d_rows(n_rows);
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_rows.data(), rows.data(), n_rows * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
    write_rows_kernel<<<(n_rows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        means.data(), scales.data(),
        reinterpret_cast<const int*>(d_rows.data()), d_means, d_scales, n_rows);
    XGS_CUDA_CHECK(cudaGetLastError());
}

void GaussianStore::set_adam_state(const float* m_men, const float* v_men,
                                   const float* m_sca, const float* v_sca,
                                   const float* m_rot, const float* v_rot,
                                   const float* m_den, const float* v_den,
                                   int64_t t) {
    auto put = [&](GpuBuffer& dst, const float* src) {
        if (src && dst.size()) dst.upload(src, dst.size());
    };
    put(m_means, m_men);
    put(v_means, v_men);
    put(m_scales, m_sca);
    put(v_scales, v_sca);
    put(m_rotations, m_rot);
    put(v_rotations, v_rot);
    put(m_density, m_den);
    put(v_density, v_den);
    adam_t = t;
}

void GaussianStore::adam_step(float lr_means, float lr_scales, float lr_rots,
                              float lr_den, float b1, float b2, float eps,
                              cudaStream_t stream) {
    ++adam_t;
    const float bc1 = 1.f - std::pow(b1, (float)adam_t);
    const float bc2 = 1.f - std::pow(b2, (float)adam_t);
    auto one = [&](GpuBuffer& p, GpuBuffer& g, GpuBuffer& m, GpuBuffer& v,
                   float lr) {
        const int n_el = (int)p.size();
        if (n_el <= 0) return;
        adam_kernel<<<(n_el + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            p.data(), g.data(), m.data(), v.data(), n_el, lr, b1, b2, eps, bc1,
            bc2);
        XGS_CUDA_CHECK(cudaGetLastError());
    };
    one(means, g_means, m_means, v_means, lr_means);
    one(scales, g_scales, m_scales, v_scales, lr_scales);
    one(rotations, g_rotations, m_rotations, v_rotations, lr_rots);
    one(density, g_density, m_density, v_density, lr_den);
}

GpuBuffer GaussianStore::activated_density(cudaStream_t stream) const {
    GpuBuffer out((size_t)n);
    if (n > 0) {
        density_activate_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0,
                                  stream>>>(density.data(), out.data(), n);
        XGS_CUDA_CHECK(cudaGetLastError());
    }
    return out;
}

GpuBuffer GaussianStore::activated_scales(cudaStream_t stream) const {
    const int n_el = (int)scales.size();
    GpuBuffer out((size_t)n_el);
    if (n_el > 0) {
        softplus_fwd_kernel<<<(n_el + kThreads - 1) / kThreads, kThreads, 0,
                              stream>>>(scales.data(), out.data(), n_el);
        XGS_CUDA_CHECK(cudaGetLastError());
    }
    return out;
}

GpuBuffer GaussianStore::normalized_rotations(cudaStream_t stream) const {
    GpuBuffer out((size_t)n * 4);
    if (n > 0) {
        normalize_rot_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0,
                               stream>>>(rotations.data(), out.data(), n);
        XGS_CUDA_CHECK(cudaGetLastError());
    }
    return out;
}

void GaussianStore::set_activated_density(const float* d_target,
                                          cudaStream_t stream) {
    if (n <= 0 || !d_target) return;
    GpuBuffer tmp((size_t)n);
    density_raw_from_target_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0,
                                     stream>>>(d_target, tmp.data(), n);
    XGS_CUDA_CHECK(cudaGetLastError());
    XGS_CUDA_CHECK(cudaMemcpyAsync(density.data(), tmp.data(),
                                   (size_t)n * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// DensityController
// ---------------------------------------------------------------------------
void DensityController::reset_stats(int n, cudaStream_t stream) {
    n_ = n;
    accum_.reset((size_t)n);
    denom_.reset((size_t)n);
    max_radii_.reset((size_t)n);
    if (n > 0) {
        XGS_CUDA_CHECK(cudaMemsetAsync(accum_.data(), 0, (size_t)n * 4, stream));
        XGS_CUDA_CHECK(cudaMemsetAsync(denom_.data(), 0, (size_t)n * 4, stream));
        XGS_CUDA_CHECK(cudaMemsetAsync(max_radii_.data(), 0, (size_t)n * 4, stream));
    }
}

void DensityController::setup(int n, float cameras_extent, float prune_extent,
                              cudaStream_t stream) {
    cameras_extent_ = cameras_extent;
    prune_extent_ = prune_extent > 0.f ? prune_extent : cameras_extent;
    reset_stats(n, stream);
    recent_percentiles_.clear();
    has_threshold_ = false;
}

void DensityController::update_states(const float* d_means2d, const float* radii,
                                     int n, cudaStream_t stream) {
    if (!cfg_.enable || n <= 0) return;
    if (n != n_) throw std::runtime_error("DensityController::update_states 尺寸不符");
    accum_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        n, d_means2d, radii, max_radii_.data(), accum_.data(), denom_.data());
    XGS_CUDA_CHECK(cudaGetLastError());
}

void DensityController::download_states(std::vector<float>& accum,
                                        std::vector<float>& denom,
                                        std::vector<float>& max_radii) const {
    accum.resize(n_);
    denom.resize(n_);
    max_radii.resize(n_);
    if (n_ > 0) {
        accum_.download(accum.data(), n_);
        denom_.download(denom.data(), n_);
        max_radii_.download(max_radii.data(), n_);
    }
}

void DensityController::set_states(const float* accum, const float* denom,
                                   const float* max_radii, int n,
                                   cudaStream_t stream) {
    reset_stats(n, stream);
    if (n <= 0) return;
    if (accum) {
        XGS_CUDA_CHECK(cudaMemcpyAsync(accum_.data(), accum, (size_t)n * 4,
                                       cudaMemcpyHostToDevice, stream));
    }
    if (denom) {
        XGS_CUDA_CHECK(cudaMemcpyAsync(denom_.data(), denom, (size_t)n * 4,
                                       cudaMemcpyHostToDevice, stream));
    }
    if (max_radii) {
        XGS_CUDA_CHECK(cudaMemcpyAsync(max_radii_.data(), max_radii, (size_t)n * 4,
                                       cudaMemcpyHostToDevice, stream));
    }
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

DensifyInfo DensityController::after_backward(GaussianStore& st, int step,
                                             int max_steps,
                                             const float* d_density_mean,
                                             int n_d_density,
                                             const float* d_unit_noise,
                                             Plan* out_plan,
                                             cudaStream_t stream) {
    DensifyInfo info;
    if (!cfg_.enable) return info;

    // python: if step >= densify_until_frac * max_steps: return
    if ((float)step >= cfg_.densify_until_frac * (float)max_steps) return info;

    // 是否该做 densify（python `after_backward` 的门控）
    const bool do_densify = step > cfg_.densify_from_iter &&
                            cfg_.interval > 0 && (step % cfg_.interval == 0) &&
                            (step % cfg_.reset_interval >= cfg_.interval) &&
                            ((float)st.n < cfg_.max_n_gaussians);
    if (do_densify) {
        info = densify_and_prune(st, step > cfg_.reset_interval, d_density_mean,
                                 n_d_density, d_unit_noise, out_plan, stream);
    }

    // density reset
    if (cfg_.enable_reset && cfg_.reset_interval > 0 &&
        step % cfg_.reset_interval == 0) {
        std::vector<float> hden((size_t)st.n, 0.f);
        {
            GpuBuffer den = st.activated_density(stream);
            if (st.n > 0) den.download(hden.data(), hden.size());
        }
        std::vector<float> target((size_t)st.n);
        for (int i = 0; i < st.n; ++i) {
            target[i] = cfg_.reset_density_scale *
                        std::min(hden[i], cfg_.reset_density_min);
        }
        if (st.n > 0) {
            GpuBuffer d_target((size_t)st.n);
            d_target.upload(target.data(), target.size());
            st.set_activated_density(d_target.data(), stream);
        }
        info.did_reset = true;
    }
    return info;
}

DensifyInfo DensityController::densify_and_prune(GaussianStore& st, bool max_screen,
                                                const float* d_density_mean,
                                                int n_d_density,
                                                const float* d_unit_noise,
                                                Plan* out_plan,
                                                cudaStream_t stream) {
    DensifyInfo info;
    const int n_before = st.n;
    Plan plan;
    const int N = 2;   ///< split 的倍数（python `_densify_and_split(N=2)`）

    // --- 1) 梯度分位数阈值（python `_densify_and_prune` 开头）
    std::vector<float> accum, denom, max_radii_h;
    download_states(accum, denom, max_radii_h);
    last_grad_norms_.assign((size_t)n_, 0.f);
    {
        std::vector<float> norms;
        norms.reserve((size_t)n_);
        for (int i = 0; i < n_; ++i) {
            const float d = std::max(denom[i], 1e-8f);
            float g = accum[i] / d;
            if (std::isnan(g)) g = 0.f;   // grads[grads.isnan()] = 0
            // norm(dim=-1) 只有一个分量 -> abs；非有限值被 isfinite 过滤
            if (!std::isfinite(g)) continue;
            last_grad_norms_[i] = std::fabs(g);
            norms.push_back(std::fabs(g));
        }
        info.n_grad_valid = (int)norms.size();
        if (!norms.empty()) {
            const float pct = host_quantile(norms, cfg_.grad_percentile);
            recent_percentiles_.push_back(pct);
            if (recent_percentiles_.size() > 5) {
                recent_percentiles_.erase(recent_percentiles_.begin());
            }
            float mx = recent_percentiles_[0];
            for (float v : recent_percentiles_) mx = std::max(mx, v);
            info.grad_threshold = mx;
            has_threshold_ = true;
        }
    }
    last_max_radii_ = max_radii_h;
    plan.grad_threshold = info.grad_threshold;
    plan.n_valid = info.n_grad_valid;

    const float threshold = has_threshold_ ? info.grad_threshold : -1.f;

        // --- clone: grad >= thr 且 max_scale <= percent_dense * extent
        GpuBuffer act_scales = st.activated_scales(stream);
        std::vector<float> hs((size_t)st.n * 3);
        if (st.n > 0) act_scales.download(hs.data(), hs.size());
        auto max_scale = [&](int i) {
            return std::max({hs[(size_t)i * 3], hs[(size_t)i * 3 + 1],
                             hs[(size_t)i * 3 + 2]});
        };
        const float scale_thr = cfg_.percent_dense * cameras_extent_;
        if (threshold >= 0.f) {
            for (int i = 0; i < st.n; ++i) {
                if (last_grad_norms_[i] >= threshold && max_scale(i) <= scale_thr) {
                    plan.clone_idx.push_back(i);
                }
            }
        }
        if (!plan.clone_idx.empty()) {
            st.append_from(plan.clone_idx, 1, stream);
            // python `_reset_states`：统计量归零（**不能**用 setup，它会清掉
            // 分位数历史，而阈值的历史最大值必须保留）
            reset_stats(st.n, stream);
        }

        // --- split: 梯度仍用 clone 之前的行（其余补 0），scale 要"大"
        if (threshold >= 0.f) {
            const int n_init = st.n;
            std::vector<float> norms_pad(n_init, 0.f);
            const int n_grad = std::min((int)last_grad_norms_.size(), n_init);
            for (int i = 0; i < n_grad; ++i) norms_pad[i] = last_grad_norms_[i];

            GpuBuffer act2 = st.activated_scales(stream);
            std::vector<float> hs2((size_t)st.n * 3);
            if (st.n > 0) act2.download(hs2.data(), hs2.size());
            auto max_scale2 = [&](int i) {
                return std::max({hs2[(size_t)i * 3], hs2[(size_t)i * 3 + 1],
                                 hs2[(size_t)i * 3 + 2]});
            };
            // props 的 isnan 检查
            std::vector<float> hm((size_t)st.n * 3), hr((size_t)st.n * 4),
                hd((size_t)st.n);
            if (st.n > 0) {
                st.means.download(hm.data(), hm.size());
                st.rotations.download(hr.data(), hr.size());
                st.density.download(hd.data(), hd.size());
            }
            auto props_has_nan = [&](int i) {
                for (int c = 0; c < 3; ++c)
                    if (std::isnan(hm[(size_t)i * 3 + c])) return true;
                for (int c = 0; c < 3; ++c)
                    if (std::isnan(hs2[(size_t)i * 3 + c])) return true;
                for (int c = 0; c < 4; ++c)
                    if (std::isnan(hr[(size_t)i * 4 + c])) return true;
                if (std::isnan(hd[i])) return true;
                return false;
            };
            for (int i = 0; i < n_init; ++i) {
                if (norms_pad[i] >= threshold && max_scale2(i) > scale_thr &&
                    !props_has_nan(i)) {
                    plan.split_idx.push_back(i);
                }
            }
        }

        if (!plan.split_idx.empty()) {
            const int n_sel = (int)plan.split_idx.size();
            GpuBuffer nm((size_t)n_sel * N * 3), ns((size_t)n_sel * N * 3);
            split_sample(st.means.data(), st.scales.data(), st.rotations.data(),
                         plan.split_idx, N, d_unit_noise, nm.data(), ns.data(),
                         stream);
            XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
            // 先 append 再覆写：append 会复制参数且 Adam 矩归零，正好是 python 语义
            const int base = st.n;
            st.append_from(plan.split_idx, N, /*tile=*/true, stream);
            std::vector<int> new_rows((size_t)n_sel * N);
            for (int i = 0; i < n_sel * N; ++i) new_rows[i] = base + i;
            st.write_rows(new_rows, nm.data(), ns.data(), stream);
            XGS_CUDA_CHECK(cudaStreamSynchronize(stream));

            // 移除被分裂的原点
            std::vector<char> keep(st.n, 1);
            for (int i : plan.split_idx) keep[i] = 0;
            st.prune(keep, stream);
            reset_stats(st.n, stream);
        }
        info.n_clone = (int)plan.clone_idx.size();
        info.n_split_src = (int)plan.split_idx.size();

        // --- prune（含 screen size）
        {
            const int n_now = st.n;
            GpuBuffer den = st.activated_density(stream);
            std::vector<float> hden(n_now);
            if (n_now > 0) den.download(hden.data(), hden.size());
            std::vector<float> hdd((size_t)n_now, 0.f);
            if (d_density_mean && n_d_density > 0) {
                // `d_density_mean` 是「当前」长度（= n_before），而 clone/split 会改变行数。
                // python 端 `DeformsMARecorder` 会被 `clone_deforms_by_mask` /
                // `filter_deforms_by_mask` 同步增删，所以这里按完全相同的顺序展开：
                //   dd'  = dd ++ dd[clone_idx]
                //   dd'' = dd' ++ dd'[split_idx]*N
                //   dd'''= dd'' 去掉 split 的原点
                const int m = std::min(n_before, n_d_density);
                std::vector<float> dd0((size_t)n_before, 0.f);
                if (m > 0) {
                    XGS_CUDA_CHECK(cudaMemcpy(dd0.data(), d_density_mean,
                                              (size_t)m * 4,
                                              cudaMemcpyDeviceToHost));
                }
                std::vector<float> dd;
                dd.reserve((size_t)n_before + plan.clone_idx.size() +
                           plan.split_idx.size() * (size_t)N);
                dd = dd0;
                for (int i : plan.clone_idx) dd.push_back(dd0[i]);
                // 注意 `.repeat(N, 1)` 是整块平铺，不是交错重复
                for (int k = 0; k < N; ++k) {
                    for (int i : plan.split_idx) dd.push_back(dd0[i]);
                }
                if (!plan.split_idx.empty()) {
                    std::vector<char> drop((size_t)n_before, 0);
                    for (int i : plan.split_idx) drop[i] = 1;
                    std::vector<float> nd;
                    nd.reserve((size_t)n_now);
                    for (int i = 0; i < n_before; ++i) {
                        if (!drop[i]) nd.push_back(dd[i]);
                    }
                    for (size_t i = (size_t)n_before; i < dd.size(); ++i) {
                        nd.push_back(dd[i]);
                    }
                    dd = std::move(nd);
                }
                if ((int)dd.size() == n_now) {
                    hdd = std::move(dd);
                } else {
                    // 长度不自洽（调用方传了非 n_before 长度的数据）时保守退化为 0
                    std::fprintf(stderr,
                                 "[densify] 警告: d_density 展开后长度 %zu != %d，"
                                 "按 0 处理\n",
                                 dd.size(), n_now);
                }
            }
            // max_radii 在 split/clone 后被 setup 重置，长度已变；重新取
            std::vector<float> mr(n_now);
            if (n_now > 0) max_radii_.download(mr.data(), n_now);
            GpuBuffer act3 = st.activated_scales(stream);
            std::vector<float> hs3((size_t)n_now * 3);
            if (n_now > 0) act3.download(hs3.data(), hs3.size());

            const bool use_screen = max_screen;
            std::vector<char> keep(n_now, 1);
            int n_prune = 0;
            for (int i = 0; i < n_now; ++i) {
                const float dens = hden[i] + hdd[i];
                bool pr = dens < cfg_.cull_density_threshold;
                if (use_screen) {
                    const bool big_vs = mr[i] > 20.f;
                    const float ms = std::max({hs3[(size_t)i * 3],
                                               hs3[(size_t)i * 3 + 1],
                                               hs3[(size_t)i * 3 + 2]});
                    const bool big_ws = ms > 0.1f * prune_extent_;
                    pr = pr || big_vs || big_ws;
                }
                keep[i] = pr ? 0 : 1;
                if (pr) ++n_prune;
            }
            info.n_prune = n_prune;
            if (n_prune > 0) {
                st.prune(keep, stream);
                // python `_prune_points` 会把 `xyz_gradient_accum/denom/max_radii2D`
                // 一并切片；而它们此时已被 `_reset_states` 清成 0，
                // 所以直接按新长度重建即可。
                reset_stats(st.n, stream);
            }
            plan.prune_keep = keep;
            info.n_before = n_before;
            info.n_after = st.n;
        }
    info.did_densify = true;
    if (out_plan) *out_plan = plan;
    return info;
}

}  // namespace xgs
