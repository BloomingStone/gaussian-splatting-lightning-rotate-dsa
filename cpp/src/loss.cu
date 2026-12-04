// Step 7：图像损失实现。
//
// SSIM 用直接相关（11x11 高斯窗，sigma=1.5，padding=5，边界补 0），与
// python `xray_gs/losses/ssim.py` 的 conv2d 语义一致。
// 512x512 下每张图 8 次 121-tap 相关 ≈ 260M MAC，开销可忽略。
//
// SSIM 反向推导（x = pred，y = gt）：
//   mu1=W*x, mu2=W*y, s1=W*x²-mu1², s2=W*y²-mu2², s12=W*xy-mu1*mu2
//   A=2*mu1*mu2+C1, B=2*s12+C2, C=mu1²+mu2²+C1, D=s1+s2+C2, M=A*B/(C*D)
//   gM=-w_ssim/N
//   ∂M/∂mu1 = 2*mu2*B/(C*D) - 2*mu1*M/C
//   ∂M/∂s1  = -M/D
//   ∂M/∂s12 = 2*A/(C*D)
//   g_mu1_tot = g_mu1 - 2*mu1*g_s1 - mu2*g_s12
//   g_x = Wᵀ(g_mu1_tot) + 2x*Wᵀ(g_s1) + y*Wᵀ(g_s12)
#include "xray_gs/loss.h"

#include <cmath>
#include <vector>

namespace xgs {
namespace {

constexpr int kWin = 11;
constexpr int kPad = kWin / 2;
constexpr float kC1 = 0.01f * 0.01f;
constexpr float kC2 = 0.03f * 0.03f;
constexpr float kLogMin = 1e-3f;
constexpr float kLogMax = 14.0f;
constexpr int kT = 256;

__constant__ float c_win[kWin * kWin];

__device__ float corr11(const float* img, int H, int W, int y, int x) {
    double s = 0.0;   // pred≈gt 时 conv(x²)-mu1² 抵消严重，必须双精度累加
    const int y0 = max(0, y - kPad), y1 = min(H - 1, y + kPad);
    const int x0 = max(0, x - kPad), x1 = min(W - 1, x + kPad);
    for (int yy = y0; yy <= y1; ++yy) {
        const float* row = img + (size_t)yy * W;
        const float* wrow = c_win + (yy - y + kPad) * kWin + (x0 - x + kPad);
        for (int xx = x0; xx <= x1; ++xx) s += (double)wrow[xx - x0] * (double)row[xx];
    }
    return (float)s;
}

/// gray + L1/L2 梯度（链式到 log_i）
__global__ void gray_kernel(int n, const float* __restrict__ log_i,
                            float* __restrict__ gray, const float* __restrict__ gt,
                            int diff_loss, float w_gray, float inv_n,
                            float* __restrict__ d_log_i, double* __restrict__ sum) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float l = log_i[i];
    const float v = fminf(fmaxf(l, kLogMin), kLogMax);
    const float g = (float)exp(-(double)v);   // fast_math 的 expf 精度不够
    gray[i] = g;
    const float d = g - gt[i];
    const float dl = (diff_loss == 0) ? ((d > 0.f) - (d < 0.f)) : (2.f * d);
    const float inrange = (l > kLogMin && l < kLogMax) ? 1.f : 0.f;
    atomicAdd(sum, w_gray * (diff_loss == 0 ? fabsf(d) : d * d));
    d_log_i[i] = w_gray * dl * inv_n * (-g) * inrange;
}

__global__ void conv11_kernel(int H, int W, const float* __restrict__ src,
                              float* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W) return;
    dst[i] = corr11(src, H, W, i / W, i % W);
}

__global__ void elem_mul(int n, const float* a, const float* b, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

/// SSIM 统计 + 局部梯度
__global__ void ssim_stats(int n, const float* __restrict__ cx,
                           const float* __restrict__ cx2, const float* __restrict__ cxy,
                           const float* __restrict__ cy, const float* __restrict__ cy2,
                           float* __restrict__ mu1, float* __restrict__ s1,
                           float* __restrict__ s12, float* __restrict__ gmu1_tot,
                           float* __restrict__ gs1, float* __restrict__ gs12,
                           float w_ssim, float inv_n, double* __restrict__ sum) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double m1 = cx[i], m2 = cy[i];
    const double v1 = (double)cx2[i] - m1 * m1;
    const double v2 = (double)cy2[i] - m2 * m2;
    const double v12 = (double)cxy[i] - m1 * m2;
    const float A = 2.f * m1 * m2 + kC1;
    const float B = 2.f * v12 + kC2;
    const float Cc = m1 * m1 + m2 * m2 + kC1;
    const float D = v1 + v2 + kC2;
    const float M = A * B / (Cc * D);
    atomicAdd(sum, M);

    const float gM = -w_ssim * inv_n;
    const float invCD = 1.f / (Cc * D);
    const float gmu1 = gM * (2.f * m2 * B * invCD - 2.f * m1 * M / Cc);
    const float lg_s1 = gM * (-M / D);
    const float lg_s12 = gM * (2.f * A * invCD);

    mu1[i] = m1;
    s1[i] = v1;
    s12[i] = v12;
    gmu1_tot[i] = gmu1 - 2.f * m1 * lg_s1 - m2 * lg_s12;
    gs1[i] = lg_s1;
    gs12[i] = lg_s12;
}

/// 合成 g_x 并累加到 d_log_i
__global__ void ssim_combine(int n, const float* __restrict__ x,
                             const float* __restrict__ y, const float* __restrict__ wgmu1,
                             const float* __restrict__ wgs1, const float* __restrict__ wgs12,
                             const float* __restrict__ log_i, float* __restrict__ d_log_i) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float l = log_i[i];
    const float inrange = (l > kLogMin && l < kLogMax) ? 1.f : 0.f;
    // gray = exp(-clamp(log_i)) ⇒ dL/dlog_i = dL/dgray * (-gray) * inrange
    d_log_i[i] += (wgmu1[i] + 2.f * x[i] * wgs1[i] + y[i] * wgs12[i]) * (-x[i]) * inrange;
}

}  // namespace

ImageLossResult image_loss(const ImageLossArgs& a, cudaStream_t stream) {
    ImageLossResult r;
    const int n = a.height * a.width;
    if (n <= 0) return r;
    const float inv_n = 1.f / (float)n;

    // ---- 高斯窗 ----
    float hw[kWin], acc = 0.f;
    for (int i = 0; i < kWin; ++i) {
        hw[i] = expf(-((i - kPad) * (i - kPad)) / (2.f * 1.5f * 1.5f));
        acc += hw[i];
    }
    for (auto& v : hw) v /= acc;
    float w2[kWin * kWin];
    for (int i = 0; i < kWin; ++i)
        for (int j = 0; j < kWin; ++j) w2[i * kWin + j] = hw[i] * hw[j];
    XGS_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_win, w2, sizeof(w2), 0,
                                           cudaMemcpyHostToDevice, stream));

    GpuBuffer gray(n), dsum(2);
    r.d_log_i.reset(n);
    // dsum 是 8 字节的 double 累加器：必须清 sizeof(double)。
    // 只清 4 字节时高半部分是 cudaMalloc 的残留垃圾，atomicAdd(double*) 会读它，
    // 表现为 loss 突然变成 1e14 量级（densify 频繁分配释放后才稳定复现）。
    XGS_CUDA_CHECK(cudaMemsetAsync(dsum.data(), 0, sizeof(double), stream));

    // ---- 1) gray + L1/L2 ----
    gray_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(
        n, a.log_i, gray.data(), a.gt, a.diff_loss, a.w_gray, inv_n,
        r.d_log_i.data(), reinterpret_cast<double*>(dsum.data()));
    double h;
    XGS_CUDA_CHECK(cudaMemcpyAsync(&h, dsum.data(), sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    r.gray = (float)(h * inv_n);   // 与 python .mean() 一致

    // ---- 2) SSIM ----
    if (a.w_ssim > 0.f) {
        GpuBuffer cx(n), cx2(n), cxy(n), cy(n), cy2(n), tmp(n), x2(n), xy(n);
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, gray.data(),
                                                            cx.data());
        elem_mul<<<(n + kT - 1) / kT, kT, 0, stream>>>(n, gray.data(), gray.data(),
                                                       x2.data());
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, x2.data(),
                                                            cx2.data());
        elem_mul<<<(n + kT - 1) / kT, kT, 0, stream>>>(n, gray.data(), a.gt, xy.data());
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, xy.data(),
                                                            cxy.data());
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, a.gt,
                                                            cy.data());
        elem_mul<<<(n + kT - 1) / kT, kT, 0, stream>>>(n, a.gt, a.gt, tmp.data());
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, tmp.data(),
                                                            cy2.data());

        GpuBuffer mu1(n), s1(n), s12(n), gmu1(n), gs1(n), gs12(n), ssum(2);
        XGS_CUDA_CHECK(cudaMemsetAsync(ssum.data(), 0, sizeof(double), stream));
        ssim_stats<<<(n + kT - 1) / kT, kT, 0, stream>>>(
            n, cx.data(), cx2.data(), cxy.data(), cy.data(), cy2.data(), mu1.data(),
            s1.data(), s12.data(), gmu1.data(), gs1.data(), gs12.data(), a.w_ssim,
            inv_n, reinterpret_cast<double*>(ssum.data()));
        double hs;
        XGS_CUDA_CHECK(cudaMemcpyAsync(&hs, ssum.data(), sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
        XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
        r.ssim_metric = (float)(hs * inv_n);

        // 3 次相关反传
        GpuBuffer wgmu1(n), wgs1(n), wgs12(n);
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, gmu1.data(),
                                                            wgmu1.data());
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, gs1.data(),
                                                            wgs1.data());
        conv11_kernel<<<(n + kT - 1) / kT, kT, 0, stream>>>(a.height, a.width, gs12.data(),
                                                            wgs12.data());
        ssim_combine<<<(n + kT - 1) / kT, kT, 0, stream>>>(
            n, gray.data(), a.gt, wgmu1.data(), wgs1.data(), wgs12.data(), a.log_i,
            r.d_log_i.data());
    }

    XGS_CUDA_CHECK(cudaStreamSynchronize(stream));
    r.loss = r.gray + a.w_ssim * (1.f - r.ssim_metric);
    return r;
}

}  // namespace xgs
