// 沿射线深度正则的实现。
#include "xray_gs/depth_reg.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "xray_gs/gpu.h"

namespace xgs {
namespace {

constexpr int kThreads = 256;

/// 四元数 (w,x,y,z) → 旋转矩阵（行主序），与 python build_rotation 一致；
/// 同时给出 dR/dq（归一化后再链式回传）。
__device__ __forceinline__ void quat_to_mat(const float4 q, float R[3][3]) {
    const float r = q.x, x = q.y, y = q.z, z = q.w;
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

/// dR_dq[d][e][c] = dR[d][e]/dq[c]，c 顺序 (w,x,y,z)。
__device__ __forceinline__ void quat_to_mat_grad(const float4 q, float G[3][3][4]) {
    const float r = q.x, x = q.y, y = q.z, z = q.w;
    for (int d = 0; d < 3; ++d) {
        for (int e = 0; e < 3; ++e) {
            for (int c = 0; c < 4; ++c) G[d][e][c] = 0.f;
        }
    }
    // R[0][0] = 1-2(y²+z²)
    G[0][0][2] = -4.f * y;
    G[0][0][3] = -4.f * z;
    // R[0][1] = 2(xy - rz)
    G[0][1][1] = 2.f * y;
    G[0][1][2] = 2.f * x;
    G[0][1][0] = -2.f * z;
    G[0][1][3] = -2.f * r;
    // R[0][2] = 2(xz + ry)
    G[0][2][1] = 2.f * z;
    G[0][2][3] = 2.f * x;
    G[0][2][0] = 2.f * y;
    G[0][2][2] = 2.f * r;
    // R[1][0] = 2(xy + rz)
    G[1][0][1] = 2.f * y;
    G[1][0][2] = 2.f * x;
    G[1][0][0] = 2.f * z;
    G[1][0][3] = 2.f * r;
    // R[1][1] = 1-2(x²+z²)
    G[1][1][1] = -4.f * x;
    G[1][1][3] = -4.f * z;
    // R[1][2] = 2(yz - rx)
    G[1][2][2] = 2.f * z;
    G[1][2][3] = 2.f * y;
    G[1][2][0] = -2.f * x;
    G[1][2][1] = -2.f * r;
    // R[2][0] = 2(xz - ry)
    G[2][0][1] = 2.f * z;
    G[2][0][3] = 2.f * x;
    G[2][0][0] = -2.f * y;
    G[2][0][2] = -2.f * r;
    // R[2][1] = 2(yz + rx)
    G[2][1][2] = 2.f * z;
    G[2][1][3] = 2.f * y;
    G[2][1][0] = 2.f * x;
    G[2][1][1] = 2.f * r;
    // R[2][2] = 1-2(x²+y²)
    G[2][2][1] = -4.f * x;
    G[2][2][2] = -4.f * y;
}

// ---------------------------------------------------------------------------
// depth_scale
// ---------------------------------------------------------------------------
struct Partial {
    float v;
};

__global__ void depth_scale_fwd_bwd(int n, const float* __restrict__ means,
                                    const float* __restrict__ scales,
                                    const float* __restrict__ rotations,
                                    const float* __restrict__ density,
                                    const float* __restrict__ campos, float tau,
                                    float weight,
                                    float* __restrict__ g_means,
                                    float* __restrict__ g_scales,
                                    float* __restrict__ g_rots,
                                    float* __restrict__ g_density,
                                    float* __restrict__ loss_out,
                                    float* __restrict__ sigma_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float3 mu = reinterpret_cast<const float3*>(means)[i];
    float3 w = make_float3(mu.x - campos[0], mu.y - campos[1], mu.z - campos[2]);
    const float wl = sqrtf(w.x * w.x + w.y * w.y + w.z * w.z);
    const float wi = wl > 1e-8f ? 1.f / wl : 0.f;
    const float3 v = make_float3(w.x * wi, w.y * wi, w.z * wi);

    const float4 q = reinterpret_cast<const float4*>(rotations)[i];
    float R[3][3];
    quat_to_mat(q, R);

    // Rtv[e] = sum_d v[d] * R[d][e]
    float Rtv[3];
    for (int e = 0; e < 3; ++e) {
        Rtv[e] = v.x * R[0][e] + v.y * R[1][e] + v.z * R[2][e];
    }
    const float3 sa = reinterpret_cast<const float3*>(scales)[i];
    const float s0 = sa.x * Rtv[0], s1 = sa.y * Rtv[1], s2 = sa.z * Rtv[2];
    const float nrm = sqrtf(s0 * s0 + s1 * s1 + s2 * s2);
    const float sigma = nrm;
    const float r = sigma - tau;
    const float relu = r > 0.f ? r : 0.f;
    if (sigma_out) sigma_out[i] = sigma;
    const float den = density[i];
    // loss 是 mean(...)，所以除 n
    const float contrib = weight * den * relu / (float)n;
    atomicAdd(loss_out, contrib);

    if (r <= 0.f) return;   // relu 未激活时梯度为 0

    // d_sigma = density / n
    const float d_sigma = weight * den / (float)n;   // 与 mean 的 1/n 一致
    // sigma = |s| -> ds = d_sigma * s/|s|
    const float u0 = nrm > 1e-20f ? s0 / nrm : 0.f;
    const float u1 = nrm > 1e-20f ? s1 / nrm : 0.f;
    const float u2 = nrm > 1e-20f ? s2 / nrm : 0.f;
    const float ds0 = d_sigma * u0, ds1 = d_sigma * u1, ds2 = d_sigma * u2;

    // s = scales * Rtv
    const float d_sc0 = ds0 * Rtv[0], d_sc1 = ds1 * Rtv[1], d_sc2 = ds2 * Rtv[2];
    float dRtv[3] = {ds0 * sa.x, ds1 * sa.y, ds2 * sa.z};

    if (g_scales) {
        atomicAdd(g_scales + (size_t)i * 3 + 0, d_sc0);
        atomicAdd(g_scales + (size_t)i * 3 + 1, d_sc1);
        atomicAdd(g_scales + (size_t)i * 3 + 2, d_sc2);
    }
    if (g_density) atomicAdd(g_density + i, weight * relu / (float)n);

    // Rtv = R^T v -> dR[d][e] = v[d] * dRtv[e]；dv = R * dRtv
    if (g_rots) {
        float G[3][3][4];
        quat_to_mat_grad(q, G);
        const float vd[3] = {v.x, v.y, v.z};
        float dq[4] = {0.f, 0.f, 0.f, 0.f};
        for (int d = 0; d < 3; ++d) {
            for (int e = 0; e < 3; ++e) {
                const float gde = vd[d] * dRtv[e];
                for (int c = 0; c < 4; ++c) dq[c] += gde * G[d][e][c];
            }
        }
        // 归一化的反向：q̂ = q/|q| -> dq = (dq̂ - (q̂·dq̂) q̂)/|q|
        const float ql = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (ql > 0.f) {
            const float inv = 1.f / ql;
            const float dotq = (q.x * dq[0] + q.y * dq[1] + q.z * dq[2] +
                                q.w * dq[3]);
            // q̂ = q/|q|；q̂·dq̂ = dotq*inv
            const float proj = dotq * inv * inv;   // (q̂·dq̂)/|q|
            float4 gr;
            gr.x = dq[0] * inv - q.x * proj;
            gr.y = dq[1] * inv - q.y * proj;
            gr.z = dq[2] * inv - q.z * proj;
            gr.w = dq[3] * inv - q.w * proj;
            float4* gp = reinterpret_cast<float4*>(g_rots) + i;
            atomicAdd(&gp->x, gr.x);
            atomicAdd(&gp->y, gr.y);
            atomicAdd(&gp->z, gr.z);
            atomicAdd(&gp->w, gr.w);
        }
    }

    if (g_means) {
        // dv = R * dRtv
        float dv0 = R[0][0] * dRtv[0] + R[0][1] * dRtv[1] + R[0][2] * dRtv[2];
        float dv1 = R[1][0] * dRtv[0] + R[1][1] * dRtv[1] + R[1][2] * dRtv[2];
        float dv2 = R[2][0] * dRtv[0] + R[2][1] * dRtv[1] + R[2][2] * dRtv[2];
        // v = w/|w| -> dw = (dv - (v·dv) v)/|w|
        const float dotv = v.x * dv0 + v.y * dv1 + v.z * dv2;
        const float dw0 = (dv0 - dotv * v.x) * wi;
        const float dw1 = (dv1 - dotv * v.y) * wi;
        const float dw2 = (dv2 - dotv * v.z) * wi;
        atomicAdd(g_means + (size_t)i * 3 + 0, dw0);
        atomicAdd(g_means + (size_t)i * 3 + 1, dw1);
        atomicAdd(g_means + (size_t)i * 3 + 2, dw2);
    }
}

// ---------------------------------------------------------------------------
// depth_conc：每个采样点独立处理（m 个线程 × k 个近邻）
// ---------------------------------------------------------------------------
__global__ void depth_conc_fwd_bwd(int n, int m, int k, float clamp,
                                   float ramp, float weight,
                                   const float* __restrict__ means,
                                   const float* __restrict__ density,
                                   const float* __restrict__ R9,
                                   const float* __restrict__ T3,
                                   const int* __restrict__ perm,
                                   float* __restrict__ g_means,
                                   float* __restrict__ loss_out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    const int i = perm[t];
    if (i < 0 || i >= n) return;   // 防御：perm 里出现越界下标时直接跳过
    const float3 mu = reinterpret_cast<const float3*>(means)[i];
    // p_cam = R * mu + T（R 为 3x3 行主序）
    const float pc0 = R9[0] * mu.x + R9[1] * mu.y + R9[2] * mu.z + T3[0];
    const float pc1 = R9[3] * mu.x + R9[4] * mu.y + R9[5] * mu.z + T3[1];
    const float pc2 = R9[6] * mu.x + R9[7] * mu.y + R9[8] * mu.z + T3[2];
    const float zc = fmaxf(pc2, 1e-6f);
    const float xyi0 = pc0 / zc, xyi1 = pc1 / zc;
    const float zi = pc2;

    // 找 2D 最近 k 个（排除自己）
    float best_d2[16];
    int best_j[16];
    const int kk = k > 16 ? 16 : k;
    for (int c = 0; c < kk; ++c) {
        best_d2[c] = 1e30f;
        best_j[c] = -1;
    }
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        const float3 mj = reinterpret_cast<const float3*>(means)[j];
        const float q0 = R9[0] * mj.x + R9[1] * mj.y + R9[2] * mj.z + T3[0];
        const float q1 = R9[3] * mj.x + R9[4] * mj.y + R9[5] * mj.z + T3[1];
        const float q2 = R9[6] * mj.x + R9[7] * mj.y + R9[8] * mj.z + T3[2];
        const float zj = fmaxf(q2, 1e-6f);
        const float dx = xyi0 - q0 / zj;
        const float dy = xyi1 - q1 / zj;
        const float d2 = dx * dx + dy * dy;
        if (d2 < best_d2[kk - 1]) {
            int pos = kk - 1;
            while (pos > 0 && best_d2[pos - 1] > d2) {
                best_d2[pos] = best_d2[pos - 1];
                best_j[pos] = best_j[pos - 1];
                --pos;
            }
            best_d2[pos] = d2;
            best_j[pos] = j;
        }
    }

    const float wi = density[i];
    const float inv = 1.f / ((float)m * (float)kk);
    float acc = 0.f;
    float dz_sum = 0.f;   // 供 d/dz_i 累加
    for (int c = 0; c < kk; ++c) {
        const int j = best_j[c];
        if (j < 0) continue;
        const float3 mj = reinterpret_cast<const float3*>(means)[j];
        const float zj = R9[6] * mj.x + R9[7] * mj.y + R9[8] * mj.z + T3[2];
        const float wj = density[j];
        const float dz = zi - zj;
        const float adz = fabsf(dz);
        float pen, dpen;
        if (clamp > 0.f && adz >= clamp) {
            pen = 2.f * clamp * adz - clamp * clamp;
            dpen = 2.f * clamp * (dz > 0.f ? 1.f : -1.f);
        } else {
            pen = dz * dz;
            dpen = 2.f * dz;
        }
        const float w = wi * wj;   // python 里 detach
        acc += w * pen;
        dz_sum += w * dpen;
    }
    atomicAdd(loss_out, acc * inv * ramp * weight);

    if (g_means && dz_sum != 0.f) {
        // dL/dz_i = ramp * inv * dz_sum；z_i = w2c[8..10] · mu + w2c[14]
        const float gz = weight * ramp * inv * dz_sum;
        atomicAdd(g_means + (size_t)i * 3 + 0, gz * R9[6]);
        atomicAdd(g_means + (size_t)i * 3 + 1, gz * R9[7]);
        atomicAdd(g_means + (size_t)i * 3 + 2, gz * R9[8]);
    }
}

}  // namespace

float depth_scale_loss_backward(const DepthScaleArgs& a, float* g_means,
                                float* g_scales, float* g_rotations,
                                float* g_density, cudaStream_t stream,
                                float* sigma_out) {
    if (a.n <= 0) return 0.f;
    GpuBuffer d_campos(3), d_loss(1);
    d_campos.upload(a.campos, 3);
    XGS_CUDA_CHECK(cudaMemsetAsync(d_loss.data(), 0, sizeof(float), stream));
    depth_scale_fwd_bwd<<<(a.n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        a.n, a.means, a.scales, a.rotations, a.density, d_campos.data(), a.tau,
        a.weight, g_means, g_scales, g_rotations, g_density, d_loss.data(),
        sigma_out);
    XGS_CUDA_CHECK(cudaGetLastError());
    float h = 0.f;
    XGS_CUDA_CHECK(cudaMemcpyAsync(&h, d_loss.data(), sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return h;
}

float depth_conc_loss_backward(const DepthConcArgs& a, float* g_means,
                               cudaStream_t stream) {
    if (a.n <= 0 || a.m <= 0) return 0.f;
    GpuBuffer d_perm(a.m), d_R(9), d_T(3), d_loss(1);
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_perm.data(), a.perm, (size_t)a.m * 4,
                                   cudaMemcpyHostToDevice, stream));
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_R.data(), a.R9, 9 * 4,
                                   cudaMemcpyHostToDevice, stream));
    XGS_CUDA_CHECK(cudaMemcpyAsync(d_T.data(), a.T3, 3 * 4,
                                   cudaMemcpyHostToDevice, stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(d_loss.data(), 0, sizeof(float), stream));
    depth_conc_fwd_bwd<<<(a.m + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        a.n, a.m, a.k, a.clamp, a.ramp, a.weight, a.means, a.density, d_R.data(),
        d_T.data(),
        reinterpret_cast<const int*>(d_perm.data()), g_means, d_loss.data());
    XGS_CUDA_CHECK(cudaGetLastError());
    float h = 0.f;
    XGS_CUDA_CHECK(cudaMemcpyAsync(&h, d_loss.data(), sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    return h;
}

void make_perm(int n, int m, int* out) {
    std::vector<int> idx((size_t)n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    // 确定性洗牌（xorshift），与 python 的 randperm 不同，但两边都用同一份
    // 下标即可对拍；真实训练里只需均匀采样。
    unsigned long long s = 0x9E3779B97F4A7C15ull;
    for (int i = n - 1; i > 0; --i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const int j = (int)(s % (unsigned long long)(i + 1));
        std::swap(idx[(size_t)i], idx[(size_t)j]);
    }
    for (int i = 0; i < m && i < n; ++i) out[i] = idx[(size_t)i];
}

}  // namespace xgs
