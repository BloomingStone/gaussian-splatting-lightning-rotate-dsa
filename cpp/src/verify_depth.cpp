// Step 11 自检：沿射线深度正则（depth_scale / depth_conc）的损失与梯度。
//
// golden 由 cpp/tools/py_step11_depth.py 生成到 /tmp/py11_*
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "xray_gs/densify.h"
#include "xray_gs/depth_reg.h"
#include "xray_gs/gpu.h"

using namespace xgs;

static std::vector<float> load_f32(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    return v;
}
static std::vector<int> load_i32(const std::string& p, size_t n) {
    std::vector<int> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    return v;
}

static bool cmp(const char* what, const GpuBuffer& got, const std::vector<float>& ref,
                double tol) {
    std::vector<float> g(ref.size());
    if (got.size()) got.download(g.data(), g.size());
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)g[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        mx = std::fmax(mx, std::fabs(d));
    }
    const double rel = den > 0 ? std::sqrt(num / den) : (num > 0 ? 1.0 : 0.0);
    const bool pass = rel <= tol;
    std::printf("  %-18s relL2=%.3e  max|d|=%.3e  |ref|mean=%.3e  %s\n", what, rel, mx,
                den > 0 ? std::sqrt(den / (double)ref.size()) : 0.0,
                pass ? "OK" : "**FAIL**");
    return pass;
}

int main(int argc, char** argv) {
    const float tau = argc > 1 ? std::strtof(argv[1], nullptr) : 1.054f;
    const int step = argc > 2 ? std::atoi(argv[2]) : 1000;
    const float w_scale = argc > 3 ? std::strtof(argv[3], nullptr) : 1.851f;
    const float w_conc = argc > 4 ? std::strtof(argv[4], nullptr) : 0.212f;
    std::printf("=== Step 11 深度正则（tau=%.4f step=%d w=%.3f/%.3f）===\n", tau, step,
                w_scale, w_conc);

    // 先用 py11_in_* 的规模确定 n
    std::ifstream mf("/tmp/py11_in_means.bin", std::ios::binary | std::ios::ate);
    if (!mf) { std::fprintf(stderr, "缺 /tmp/py11_*，请先跑 py_step11_depth.py\n"); return 1; }
    const int n = (int)(mf.tellg() / 4 / 3);
    std::printf("n=%d\n", n);

    auto hm = load_f32("/tmp/py11_in_means.bin", (size_t)n * 3);
    auto hs = load_f32("/tmp/py11_in_scales.bin", (size_t)n * 3);
    auto hr = load_f32("/tmp/py11_in_rotations.bin", (size_t)n * 4);
    auto hd = load_f32("/tmp/py11_in_density.bin", (size_t)n);
    auto hR = load_f32("/tmp/py11_in_R.bin", 9);
    auto hT = load_f32("/tmp/py11_in_T.bin", 3);
    auto ref_loss = load_f32("/tmp/py11_out_loss.bin", 2);

    GpuBuffer d_means((size_t)n * 3), d_scales((size_t)n * 3),
        d_rots((size_t)n * 4), d_dens((size_t)n);
    d_means.upload(hm.data(), hm.size());
    d_scales.upload(hs.data(), hs.size());
    d_rots.upload(hr.data(), hr.size());
    d_dens.upload(hd.data(), hd.size());

    GpuBuffer g_means((size_t)n * 3), g_scales((size_t)n * 3),
        g_rots((size_t)n * 4), g_dens((size_t)n);
    for (GpuBuffer* b : {&g_means, &g_scales, &g_rots, &g_dens}) {
        XGS_CUDA_CHECK(cudaMemset(b->data(), 0, b->size() * 4));
    }

    // ---- depth_scale ----
    DepthScaleArgs da{};
    da.means = d_means.data();
    da.scales = d_scales.data();
    da.rotations = d_rots.data();
    da.density = d_dens.data();
    auto hcampos = load_f32("/tmp/py11_in_campos.bin", 3);
    for (int c = 0; c < 3; ++c) da.campos[c] = hcampos[(size_t)c];
    std::printf("campos: %.4f %.4f %.4f\n", da.campos[0], da.campos[1], da.campos[2]);
    da.tau = tau;
    da.weight = w_scale;   // 未加权值用于对比 loss，梯度按权重累加
    da.n = n;
    GpuBuffer d_sigma((size_t)n);
    XGS_CUDA_CHECK(cudaMemset(d_sigma.data(), 0, d_sigma.size() * 4));
    const float ls = depth_scale_loss_backward(da, g_means.data(), g_scales.data(),
                                               g_rots.data(), g_dens.data(), nullptr,
                                               d_sigma.data()) /
                     w_scale;
    {
        std::vector<float> hs(n);
        d_sigma.download(hs.data(), n);
        auto ref_sigma = load_f32("/tmp/py11_mid_sigma.bin", (size_t)n);
        auto ref_act = load_f32("/tmp/py11_mid_act.bin", (size_t)n);
        int act = 0, same_act = 0;
        double num = 0, den = 0;
        for (int i = 0; i < n; ++i) {
            const bool a = hs[i] > tau, b = ref_act[i] > 0.5f;
            act += a ? 1 : 0;
            same_act += (a == b) ? 1 : 0;
            const double d = (double)hs[i] - (double)ref_sigma[i];
            num += d * d;
            den += (double)ref_sigma[i] * (double)ref_sigma[i];
        }
        std::printf("sigma: C++ active=%d  PY active=%d  一致=%d/%d  relL2=%.3e\n", act,
                    (int)std::count(ref_act.begin(), ref_act.end(), 1.0f), same_act, n,
                    std::sqrt(num / den));
        std::printf("       C++ sigma mean=%.6f  PY mean=%.6f\n",
                    [&] { double s = 0; for (float x : hs) s += x; return s / n; }(),
                    [&] { double s = 0; for (float x : ref_sigma) s += x; return s / n; }());
    }
    std::printf("depth_scale: C++=%.8f  PY=%.8f  rel=%.3e\n", ls, ref_loss[0],
                std::fabs(ls - ref_loss[0]) / std::fmax(1e-12, std::fabs(ref_loss[0])));

    // ---- depth_conc（梯度累加到同一组缓冲）----
    std::ifstream pf("/tmp/py11_in_perm.bin", std::ios::binary | std::ios::ate);
    const int m = (int)(pf.tellg() / 4);
    auto hperm = load_i32("/tmp/py11_in_perm.bin", (size_t)m);
    {
        int lo = hperm[0], hi = hperm[0];
        for (int x : hperm) { lo = std::min(lo, x); hi = std::max(hi, x); }
        std::printf("perm: m=%d  [%d, %d]  n=%d\n", m, lo, hi, n);
    }
    DepthConcArgs ca{};
    ca.means = d_means.data();
    ca.density = d_dens.data();
    ca.R9 = hR.data();
    ca.T3 = hT.data();
    ca.perm = hperm.data();
    ca.m = m;
    ca.k = 4;
    ca.clamp = 5.0f;
    ca.ramp = step >= 2000 ? 1.f : (float)step / 2000.f;
    ca.weight = w_conc;
    ca.n = n;
    const float lc = depth_conc_loss_backward(ca, g_means.data()) / w_conc;
    std::printf("depth_conc : C++=%.8f  PY=%.8f  rel=%.3e\n", lc, ref_loss[1],
                std::fabs(lc - ref_loss[1]) / std::fmax(1e-12, std::fabs(ref_loss[1])));

    // ---- 梯度 ----
    bool ok = true;
    ok &= cmp("g_means", g_means, load_f32("/tmp/py11_out_g_means.bin", (size_t)n * 3),
              2e-3);
    ok &= cmp("g_scales", g_scales,
              load_f32("/tmp/py11_out_g_scales.bin", (size_t)n * 3), 2e-3);
    ok &= cmp("g_rotations", g_rots,
              load_f32("/tmp/py11_out_g_rotations.bin", (size_t)n * 4), 2e-3);
    ok &= cmp("g_density", g_dens,
              load_f32("/tmp/py11_out_g_density.bin", (size_t)n), 2e-3);

    std::printf(ok ? "\n[PASS]\n" : "\n[FAIL]\n");
    return ok ? 0 : 1;
}
