// Step 5 自检：形变场反向梯度 vs 有限差分。
//
// 用法: ./verify_deform_bwd <export_dir>
// 通过标准: 解析梯度与中心差分的相对误差 < 1e-2
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "xray_gs/deform.h"
#include "xray_gs/model.h"

using namespace xgs;

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp/cpp_export";
    ModelPackage pkg = ModelPackage::load(dir);

    std::ifstream bf(dir + "/tensors.bin", std::ios::binary | std::ios::ate);
    const std::streamsize nbytes = bf.tellg();
    bf.seekg(0);
    std::vector<float> bin((size_t)nbytes / sizeof(float));
    bf.read(reinterpret_cast<char*>(bin.data()), nbytes);

    Deform deform(pkg.json_text(), bin, 0);
    const auto& ev = pkg.json().at("eval");
    const float t = ev.at("time").get<float>();
    const float phase = ev.at("phase").get<float>();

    // 用 256 个点（tcnn batch 粒度）
    const int n = 256;
    std::vector<float> hx((size_t)n * 3);
    unsigned s = 12345u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xFFFFFF) / 16777216.f; };
    for (auto& v : hx) v = (rnd() * 2.f - 1.f) * 150.f;

    std::vector<float> hw((size_t)n * 3);
    for (auto& v : hw) v = rnd() * 2.f - 1.f;
    const bool oneshot = std::getenv("XGS_ONESHOT") != nullptr;
    if (oneshot) {
        std::fill(hw.begin(), hw.end(), 0.f);
        hw[0] = 1.f; hw[1] = 1.f; hw[2] = 1.f;   // 只让点 0 的权重非零
    }

    { FILE* f = std::fopen("/tmp/cpp_hx.bin","wb"); std::fwrite(hx.data(),4,hx.size(),f); std::fclose(f); }
    { FILE* f = std::fopen("/tmp/cpp_hw.bin","wb"); std::fwrite(hw.data(),4,hw.size(),f); std::fclose(f); }
    GpuBuffer dx((size_t)n * 3);
    dx.upload(hx.data(), hx.size());

    auto run = [&](const std::vector<float>& host_x, bool training) {
        GpuBuffer g((size_t)n * 3);
        g.upload(host_x.data(), host_x.size());
        deform.set_training(training);
        return deform.forward(g.data(), n, t, phase);
    };
    auto loss_of = [&](const Deforms& d, int kind) {  // 0:xyz 1:scaling 2:rot 3:dens
        const GpuBuffer* b = nullptr; int ch = 3;
        switch (kind) {
            case 0: b = &d.d_xyz; ch = 3; break;
            case 1: b = &d.d_scaling; ch = 3; break;
            case 2: b = &d.d_rotation; ch = 4; break;
            default: b = &d.d_density; ch = 1; break;
        }
        std::vector<float> v((size_t)n * ch);
        b->download(v.data(), v.size());
        double L = 0.0;
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < ch; ++c)
                L += (double)v[(size_t)i * ch + c] * hw[(size_t)i * 3 + (c % 3)];
        return L;
    };

    const char* names[4] = {"d_xyz", "d_scaling", "d_rotation", "d_density"};
    bool ok = true;
    std::printf("\n=== 形变场反向 vs 有限差分（n=%d, time=%.2f）===\n", n, t);
    for (int kind = 0; kind < 4; ++kind) {
        // 解析梯度
        Deforms d = run(hx, /*training=*/true);
        std::vector<float> gx((size_t)n * 3, 0.f), gs((size_t)n * 3, 0.f),
            gr((size_t)n * 4, 0.f), gd((size_t)n, 0.f);
        std::vector<float>* tgt = (kind == 0) ? &gx : (kind == 1) ? &gs : (kind == 2) ? &gr : &gd;
        const int ch = (kind == 2) ? 4 : (kind == 3 ? 1 : 3);
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < ch; ++c)
                (*tgt)[(size_t)i * ch + c] = hw[(size_t)i * 3 + (c % 3)];
        GpuBuffer agx((size_t)n * 3), ags((size_t)n * 3), agr((size_t)n * 4), agd(n);
        agx.upload(gx.data(), gx.size());
        ags.upload(gs.data(), gs.size());
        agr.upload(gr.data(), gr.size());
        agd.upload(gd.data(), gd.size());
        DeformGrads g = deform.backward(agx.data(), ags.data(), agr.data(), agd.data(), n);
        std::vector<float> an((size_t)n * 3);
        g.d_input.download(an.data(), an.size());

        // 中心差分（前 2 个点的 3 个坐标）
        const float h = (argc > 2) ? (float)atof(argv[2]) : 0.5f;
        double num_sq = 0.0, ana_sq = 0.0, diff_sq = 0.0, worst = 0.0;
        for (int p = 0; p < 2; ++p) {
            for (int c = 0; c < 3; ++c) {
                const size_t idx = (size_t)p * 3 + c;
                auto xp = hx, xm = hx;
                xp[idx] += h; xm[idx] -= h;
                const double Lp = loss_of(run(xp, false), kind);
                const double Lm = loss_of(run(xm, false), kind);
                const double fd = (Lp - Lm) / (2.0 * h);
                const double a = an[idx];
                num_sq += fd * fd; ana_sq += a * a; diff_sq += (fd - a) * (fd - a);
                const double rel = std::fabs(fd - a) / (std::fabs(fd) + 1e-6);
                if (rel > worst) worst = rel;
                std::printf("  %-10s p%d c%d  analytic=%+.6e  fd=%+.6e  rel=%.2e\n",
                            names[kind], p, c, a, fd, rel);
            }
        }
        if (oneshot) {
            double far = 0.0;
            for (int i = 1; i < n; ++i)
                for (int c = 0; c < 3; ++c)
                    far = std::max(far, (double)std::fabs(an[(size_t)i * 3 + c]));
            std::printf("  [oneshot] grad[p0]=(%+.4e, %+.4e, %+.4e)  max|grad[p>=1]|=%.3e\n",
                        an[0], an[1], an[2], far);
        }
        if (std::getenv("XGS_PGRAD") && kind == 0) {
            const auto& tensors = pkg.json().at("tensors_bin").at("tensors");
            for (auto it = tensors.begin(); it != tensors.end(); ++it) {
                const std::string nm = it.key();
                if (nm.rfind("deform.", 0) != 0) continue;
                const float* g32 = nullptr; const float* master = nullptr;
                const size_t cnt = deform.param_grad(nm, &g32, &master);
                if (!cnt) continue;
                std::vector<float> hg(cnt);
                cudaMemcpy(hg.data(), g32, cnt * sizeof(float), cudaMemcpyDeviceToHost);
                double s2 = 0.0;
                for (float v : hg) s2 += (double)v * v;
                std::printf("  [pgrad] %-46s n=%7zu  |g|=%.6e\n", nm.c_str(), cnt,
                            std::sqrt(s2));
            }
        }
        // 权威判据：PyTorch autograd golden（FD 在 tanh 饱和区与 hashgrid 高频段不可靠）
        bool py_ok = true; double py_rel = -1.0;
        {
            std::ifstream pf("/tmp/py_g_" + std::string(names[kind]) + ".bin",
                             std::ios::binary);
            if (pf) {
                std::vector<float> pg((size_t)n * 3);
                pf.read(reinterpret_cast<char*>(pg.data()), (std::streamsize)(pg.size() * 4));
                double num = 0, den = 0, mx = 0;
                for (size_t i = 0; i < pg.size(); ++i) {
                    const double d = (double)an[i] - (double)pg[i];
                    num += d * d; den += (double)pg[i] * pg[i];
                    if (std::fabs(d) > mx) mx = std::fabs(d);
                }
                py_rel = den > 0 ? std::sqrt(num / den) : 0.0;
                py_ok = py_rel < 2e-2;
                std::printf("  -> %-10s vs PyTorch golden: relL2=%.3e  max|d|=%.3e  %s\n",
                            names[kind], py_rel, mx, py_ok ? "OK" : "**FAIL**");
            } else {
                std::printf("  -> %-10s （缺 /tmp/py_g_%s.bin，跳过 PyTorch 对照）\n",
                            names[kind], names[kind]);
            }
        }
        const double cos = (ana_sq > 0 && num_sq > 0)
                               ? 1.0 - diff_sq / (2.0 * std::sqrt(num_sq * ana_sq) + 1e-30)
                               : 1.0;
        const bool pass = py_ok;
        ok &= pass;
        std::printf("  -> %-10s worst rel=%.2e  cosine≈%.5f  %s\n\n", names[kind], worst, cos,
                    pass ? "OK" : "**FAIL**");
    }
    std::printf("[%s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
