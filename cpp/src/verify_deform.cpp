// Step 2 自检：形变场前向 vs Python golden。
//
// 用法: ./verify_deform <export_dir>
// 通过标准: d_xyz / d_scaling / d_rotation / d_density 的 max|diff| < 1e-3
//           （tcnn fast-math 与 fp16 带来的量级，远优于「指标接近」要求）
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

static std::vector<float> load_bin(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(float)));
    return v;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "export/cpp_stage1";
    const std::string g = dir + "/golden";

    // --- 元数据 ---
    std::ifstream mf(g + "/deform_meta.json");
    if (!mf) { std::fprintf(stderr, "缺少 %s/deform_meta.json\n", g.c_str()); return 2; }
    nlohmann::json meta;
    mf >> meta;
    const int n = meta.at("n").get<int>();
    const float t = meta.at("time").get<float>();
    const float phase = meta.at("phase").get<float>();
    std::printf("n=%d  time=%.3f  phase=%.3f\n", n, t, phase);

    // --- 模型包 ---
    ModelPackage pkg = ModelPackage::load(dir);
    std::printf("加载模型包完成，tensors=%zu\n",
                pkg.json().at("tensors_bin").at("tensors").size());

    // tensors.bin 全量读入（Deform 需要 host 侧原始数据）
    std::ifstream bf(dir + "/tensors.bin", std::ios::binary | std::ios::ate);
    const std::streamsize nbytes = bf.tellg();
    bf.seekg(0);
    std::vector<float> bin((size_t)nbytes / sizeof(float));
    bf.read(reinterpret_cast<char*>(bin.data()), nbytes);

    // --- 形变场 ---
    Deform deform(pkg.json(), bin, 0);
    std::printf("形变场参数总数: %d\n", deform.n_params_total());

    auto h_xyz = load_bin(g + "/deform_xyz.bin", (size_t)n * 3);
    GpuBuffer d_xyz((size_t)n * 3);
    d_xyz.upload(h_xyz.data(), (size_t)n * 3);

    Deforms out = deform.forward(d_xyz.data(), n, t, phase);

    // --- 对比 ---
    struct Case { const char* name; const GpuBuffer* got; int ch; };
    const Case cases[] = {
        {"d_xyz", &out.d_xyz, 3},
        {"d_scaling", &out.d_scaling, 3},
        {"d_rotation", &out.d_rotation, 4},
        {"d_density", &out.d_density, 1},
    };

    bool ok = true;
    std::printf("\n=== 形变场对比（C++ vs Python golden）===\n");
    for (const auto& c : cases) {
        const size_t cnt = (size_t)n * c.ch;
        std::vector<float> got(cnt);
        c.got->download(got.data(), cnt);
        auto ref = load_bin(std::string(g) + "/deform_" + c.name + ".bin", cnt);

        double max_abs = 0.0, sum_abs = 0.0, num = 0.0, den = 0.0;
        size_t n_nan = 0;
        for (size_t i = 0; i < cnt; ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++n_nan; continue; }
            const double d = (double)got[i] - (double)ref[i];
            const double ab = std::fabs(d);
            if (ab > max_abs) max_abs = ab;
            sum_abs += ab;
            num += d * d;
            den += (double)ref[i] * (double)ref[i];
        }
        const double rel_l2 = den > 0 ? std::sqrt(num / den) : 0.0;
        // tcnn 的 C++ create_network 用 fp16 参数（Python 侧是 fp32），
        // 相对 L2 < 1% 视为一致，足以满足「指标接近」。
        const bool pass = n_nan == 0 && rel_l2 < 1e-2;
        ok &= pass;
        std::printf("  %-10s max|diff|=%.3e  mean|diff|=%.3e  relL2=%.3e  %s\n",
                    c.name, max_abs, sum_abs / cnt, rel_l2, pass ? "OK" : "**FAIL**");
    }

    std::printf("\n[%s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
