// Step 8 自检：densify / prune / 参数与 Adam 状态迁移。
//
// 用**真实的** DensifyController 复现 python `_densify_and_prune`：
//   输入：合成的 accum/denom/max_radii + d_density_mean + 固定的 split 噪声
//   输出：clone/split 下标、prune 结果、最终四个参数张量、最终 Adam 矩
// golden 由 cpp/tools/py_step8_golden.py 生成到 /tmp/py8_*
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include "xray_gs/densify.h"
#include "xray_gs/model.h"

using namespace xgs;

static std::vector<float> load_bin(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    if (!f) { std::fprintf(stderr, "%s 读取不足\n", p.c_str()); std::exit(1); }
    return v;
}
static bool exists(const std::string& p) {
    std::ifstream f(p);
    return (bool)f;
}

/// 逐元素比较，返回 relL2 并打印。
static bool compare(const char* what, const float* got, const std::vector<float>& ref,
                    double tol = 1e-5) {
    if (ref.empty()) {
        std::printf("  %-22s （缺 golden）\n", what);
        return true;
    }
    const size_t n = ref.size();
    double num = 0, den = 0, mx = 0;
    size_t n_bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        if (std::fabs(d) > mx) mx = std::fabs(d);
        if (d != 0.0) ++n_bad;
    }
    const double rel = den > 0 ? std::sqrt(num / den) : (num > 0 ? 1.0 : 0.0);
    const bool pass = rel <= tol;
    std::printf("  %-22s relL2=%.3e  max|d|=%.3e  非零差=%zu/%zu  %s\n", what, rel, mx,
                n_bad, n, pass ? "OK" : "**FAIL**");
    return pass;
}

static bool same_idx(const char* what, const std::vector<int>& got,
                     const std::vector<int>& ref) {
    if (ref != got) {
        size_t first = 0;
        while (first < std::min(ref.size(), got.size()) && ref[first] == got[first]) {
            ++first;
        }
        std::printf("  %-22s **FAIL** 长度 %zu vs %zu，第 %zu 个起不同\n", what,
                    got.size(), ref.size(), first);
        if (first < std::min(ref.size(), got.size())) {
            std::printf("       C++=%d  PY=%d\n", got[first], ref[first]);
        }
        return false;
    }
    std::printf("  %-22s %zu 个下标完全一致  OK\n", what, got.size());
    return true;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp/cpp_export";
    std::printf("=== Step 8 densify / prune ===\n");

    const std::string plan_path = "/tmp/py8_plan.json";
    if (!exists(plan_path)) {
        std::fprintf(stderr, "缺 %s，请先跑 cpp/tools/py_step8_golden.py\n",
                     plan_path.c_str());
        return 1;
    }
    std::ifstream pf(plan_path);
    nlohmann::json plan_js;
    pf >> plan_js;

    ModelPackage pkg = ModelPackage::load(dir);
    const int n = (int)pkg.n_gaussians();
    const auto& gt = pkg.json().at("gaussians").at("tensors");
    auto grab = [&](const char* k, int ch) {
        const TensorView& v = pkg.tensor(gt.at(k).get<std::string>());
        return std::vector<float>(v.data, v.data + (size_t)n * ch);
    };
    auto hm = grab("means", 3), hs = grab("scales", 3), hr = grab("rotations", 4),
         hd = grab("density", 1);

    const float extent = plan_js.at("camera_extent").get<float>();
    const auto& c = plan_js.at("cfg");

    DensifyConfig cfg;
    cfg.enable = true;
    cfg.grad_percentile = c.at("grad_percentile").get<float>();
    cfg.percent_dense = c.at("percent_dense").get<float>();
    cfg.cull_density_threshold = c.at("cull_density_threshold").get<float>();
    cfg.enable_reset = false;
    const bool max_screen = c.at("max_screen").get<int>() > 0;

    std::printf("n=%d  extent=%.4f  percentile=%.2f  percent_dense=%.5f  cull=%.2e"
                "  max_screen=%d\n",
                n, extent, cfg.grad_percentile, cfg.percent_dense,
                cfg.cull_density_threshold, (int)max_screen);

    // ---- 输入 ----
    auto accum = load_bin("/tmp/py8_in_accum.bin", (size_t)n);
    auto denom = load_bin("/tmp/py8_in_denom.bin", (size_t)n);
    auto maxr = load_bin("/tmp/py8_in_maxr.bin", (size_t)n);
    auto dden = load_bin("/tmp/py8_in_dden.bin", (size_t)n);
    auto noise = load_bin("/tmp/py8_noise.bin", (size_t)n * 2 * 3);

    GaussianStore st;
    st.init(n, hm.data(), hs.data(), hr.data(), hd.data());

    // 预置 Adam 矩（验证「非零状态沿行迁移 + 新行补零」）
    auto read_or_empty = [&](const std::string& p, size_t n_el) {
        return exists(p) ? load_bin(p, n_el) : std::vector<float>();
    };
    auto mm = read_or_empty("/tmp/py8_adam_m_means.bin", (size_t)n * 3);
    auto vm = read_or_empty("/tmp/py8_adam_v_means.bin", (size_t)n * 3);
    auto msc = read_or_empty("/tmp/py8_adam_m_scales.bin", (size_t)n * 3);
    auto vsc = read_or_empty("/tmp/py8_adam_v_scales.bin", (size_t)n * 3);
    auto mro = read_or_empty("/tmp/py8_adam_m_rotations.bin", (size_t)n * 4);
    auto vro = read_or_empty("/tmp/py8_adam_v_rotations.bin", (size_t)n * 4);
    auto mde = read_or_empty("/tmp/py8_adam_m_density.bin", (size_t)n);
    auto vde = read_or_empty("/tmp/py8_adam_v_density.bin", (size_t)n);
    st.set_adam_state(mm.data(), vm.data(), msc.data(), vsc.data(), mro.data(),
                      vro.data(), mde.data(), vde.data(), 100);

    // 噪声上传
    GpuBuffer d_noise(noise.size());
    d_noise.upload(noise.data(), noise.size());
    GpuBuffer d_dden((size_t)n);
    d_dden.upload(dden.data(), dden.size());

    // ---- 跑 densify ----
    DensityController ctrl(cfg);
    ctrl.setup(n, extent);
    ctrl.set_states(accum.data(), denom.data(), maxr.data(), n);
    DensityController::Plan plan;
    DensifyInfo info = ctrl.densify_and_prune(st, max_screen, d_dden.data(), n,
                                             d_noise.data(), &plan);

    std::printf("C++ n_before=%d n_after=%d  clone=%d split=%d prune=%d  thr=%.9f\n",
                info.n_before, info.n_after, info.n_clone, info.n_split_src,
                info.n_prune, info.grad_threshold);
    std::printf("PY  n_before=%d n_after=%d  clone=%d split=%d prune=%d  thr=%.9f\n",
                plan_js.at("n_before").get<int>(), plan_js.at("n_after").get<int>(),
                plan_js.at("n_clone").get<int>(), plan_js.at("n_split").get<int>(),
                plan_js.at("n_prune").get<int>(),
                plan_js.at("grad_threshold").get<double>());

    bool ok = true;
    ok &= (info.n_after == plan_js.at("n_after").get<int>());
    if (!ok) std::printf("  n_after 不一致 **FAIL**\n");

    // 阈值
    {
        const double ref = plan_js.at("grad_threshold").get<double>();
        const double rel = std::fabs(info.grad_threshold - ref) / std::max(1e-12, std::fabs(ref));
        const bool pass = rel < 1e-6;
        ok &= pass;
        std::printf("  grad_threshold        rel=%.3e  %s\n", rel, pass ? "OK" : "**FAIL**");
    }

    // 下标
    {
        std::vector<int> ref_clone = plan_js.at("clone_idx").get<std::vector<int>>();
        std::vector<int> ref_split = plan_js.at("split_idx").get<std::vector<int>>();
        ok &= same_idx("clone_idx", plan.clone_idx, ref_clone);
        ok &= same_idx("split_idx", plan.split_idx, ref_split);
    }

    // 参数
    {
        const size_t m = (size_t)st.n;
        std::vector<float> got(m * 3), got_r(m * 4), got_d(m);
        st.means.download(got.data(), m * 3);
        std::vector<float> got_s(m * 3);
        st.scales.download(got_s.data(), m * 3);
        st.rotations.download(got_r.data(), m * 4);
        st.density.download(got_d.data(), m);

        ok &= compare("means", got.data(),
                      load_bin("/tmp/py8_out_means.bin", m * 3));
        ok &= compare("scales(raw)", got_s.data(),
                      load_bin("/tmp/py8_out_scales.bin", m * 3));
        ok &= compare("rotations", got_r.data(),
                      load_bin("/tmp/py8_out_rotations.bin", m * 4));
        ok &= compare("density(raw)", got_d.data(),
                      load_bin("/tmp/py8_out_density.bin", m));

        // Adam 矩
        std::vector<float> a3(m * 3), a4(m * 4), a1(m);
        st.m_means.download(a3.data(), m * 3);
        ok &= compare("adam m_means", a3.data(),
                      load_bin("/tmp/py8_nadam_m_means.bin", m * 3));
        st.v_means.download(a3.data(), m * 3);
        ok &= compare("adam v_means", a3.data(),
                      load_bin("/tmp/py8_nadam_v_means.bin", m * 3));
        st.m_scales.download(a3.data(), m * 3);
        ok &= compare("adam m_scales", a3.data(),
                      load_bin("/tmp/py8_nadam_m_scales.bin", m * 3));
        st.v_scales.download(a3.data(), m * 3);
        ok &= compare("adam v_scales", a3.data(),
                      load_bin("/tmp/py8_nadam_v_scales.bin", m * 3));
        st.m_rotations.download(a4.data(), m * 4);
        ok &= compare("adam m_rotations", a4.data(),
                      load_bin("/tmp/py8_nadam_m_rotations.bin", m * 4));
        st.v_rotations.download(a4.data(), m * 4);
        ok &= compare("adam v_rotations", a4.data(),
                      load_bin("/tmp/py8_nadam_v_rotations.bin", m * 4));
        st.m_density.download(a1.data(), m);
        ok &= compare("adam m_density", a1.data(),
                      load_bin("/tmp/py8_nadam_m_density.bin", m));
        st.v_density.download(a1.data(), m);
        ok &= compare("adam v_density", a1.data(),
                      load_bin("/tmp/py8_nadam_v_density.bin", m));

        // 落盘供逐行排查
        auto dumpf = [](const char* p, const float* d, size_t cnt) {
            std::ofstream f(p, std::ios::binary);
            f.write(reinterpret_cast<const char*>(d), (std::streamsize)(cnt * 4));
        };
        dumpf("/tmp/cpp8_out_means.bin", got.data(), m * 3);
        dumpf("/tmp/cpp8_out_scales.bin", got_s.data(), m * 3);
        dumpf("/tmp/cpp8_out_rotations.bin", got_r.data(), m * 4);
        dumpf("/tmp/cpp8_out_density.bin", got_d.data(), m);
        st.m_means.download(a3.data(), m * 3);
        dumpf("/tmp/cpp8_nadam_m_means.bin", a3.data(), m * 3);
        st.m_density.download(a1.data(), m);
        dumpf("/tmp/cpp8_nadam_m_density.bin", a1.data(), m);
    }

    std::printf(ok ? "\n[PASS]\n" : "\n[FAIL]\n");
    return ok ? 0 : 1;
}
