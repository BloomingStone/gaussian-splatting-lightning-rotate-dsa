// Step 3 自检：投影/光栅化前向 vs Python golden。
//
// 用法: ./verify_render <export_dir>
// 流程完全复刻 python `xray_gs/export_model.py::_write_golden`：
//   形变 → apply_deform → 光栅化 log(I0/I) → exp(-clamp(·)) → 对比
// 通过标准: PSNR > 50 dB（fact-gs 与 python 光栅器已验证等价，实际应 > 60 dB）
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "xray_gs/camera.h"
#include "xray_gs/deform.h"
#include "xray_gs/model.h"
#include "xray_gs/raster.h"

using namespace xgs;

static std::vector<float> load_bin(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(float)));
    if (!f) { std::fprintf(stderr, "%s 读取不足（期望 %zu 个 float）\n", p.c_str(), n);
              std::exit(1); }
    return v;
}

/// 把 host 数组灌进设备缓冲。
static GpuBuffer to_dev(const std::vector<float>& h) {
    GpuBuffer b(h.size());
    b.upload(h.data(), h.size());
    return b;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp/cpp_export";
    const std::string g = dir + "/golden";
    const std::string raw = g + "/raw";

    // --- 模型包 ---
    ModelPackage pkg = ModelPackage::load(dir);
    const auto& J = pkg.json();
    const int n = (int)pkg.n_gaussians();
    std::printf("高斯数: %d\n", n);

    std::ifstream bf(dir + "/tensors.bin", std::ios::binary | std::ios::ate);
    const std::streamsize nbytes = bf.tellg();
    bf.seekg(0);
    std::vector<float> bin((size_t)nbytes / sizeof(float));
    bf.read(reinterpret_cast<char*>(bin.data()), nbytes);

    // --- 高斯参数 ---
    const auto& gt = J.at("gaussians").at("tensors");
    auto grab = [&](const char* key, int ch) {
        const std::string name = gt.at(key).get<std::string>();
        const TensorView& v = pkg.tensor(name);
        const size_t cnt = (size_t)n * ch;
        if ((size_t)v.numel() != cnt) {
            std::fprintf(stderr, "%s 元素数 %lld != 期望 %zu\n", key,
                         (long long)v.numel(), cnt);
            std::exit(1);
        }
        return std::vector<float>(v.data, v.data + cnt);
    };
    auto h_means = grab("means", 3);
    auto h_scales = grab("scales", 3);
    auto h_rots = grab("rotations", 4);
    auto h_dens = grab("density", 1);

    GpuBuffer d_means = to_dev(h_means);
    GpuBuffer d_scales = to_dev(h_scales);
    GpuBuffer d_rots = to_dev(h_rots);
    GpuBuffer d_dens = to_dev(h_dens);

    // --- 形变场 ---
    Deform deform(pkg.json_text(), bin, 0);
    const bool mult = J.at("train_config").at("flow_multiplicative").get<bool>();

    // 形变输出与作用后参数
    GpuBuffer n_means((size_t)n * 3), n_scales((size_t)n * 3), n_rots((size_t)n * 4),
        n_dens(n);

    // --- 相机 ---
    const auto& cams = J.at("cameras");
    int n_cams = std::min<int>(argc > 2 ? std::atoi(argv[2]) : 3, (int)cams.size());

    bool ok = true;
    std::printf("\n=== 渲染对比（C++ vs Python golden）===\n");
    for (int ci = 0; ci < n_cams; ++ci) {
        const Camera cam = Camera::from_json(cams.at(ci));
        const int H = (int)cam.height, W = (int)cam.width;

        // 1) 形变（全量高斯，按该相机的时间/相位）
        Deforms d = deform.forward(d_means.data(), n, (float)cam.time,
                                   (float)cam.phase);

        // 2) 形变作用
        ApplyDeformArgs ad{};
        ad.means = d_means.data();
        ad.scales = d_scales.data();
        ad.rotations = d_rots.data();
        ad.density = d_dens.data();
        ad.d_xyz = d.d_xyz.data();
        ad.d_scaling = d.d_scaling.data();
        ad.d_rotation = d.d_rotation.data();
        ad.d_density = d.d_density.data();
        ad.n = n;
        ad.flow_multiplicative = mult;
        apply_deform(ad, n_means.data(), n_scales.data(), n_rots.data(), n_dens.data());

        // 3) 光栅化
        float w2c[16], proj[16];
        for (int i = 0; i < 16; ++i) {
            w2c[i] = (float)cam.world_to_camera[i];
            proj[i] = (float)cam.full_projection[i];
        }
        RenderArgs ra{};
        ra.n = n;
        ra.means = n_means.data();
        ra.scales = n_scales.data();
        ra.rotations = n_rots.data();
        ra.intensity = n_dens.data();
        ra.world_to_camera = w2c;
        ra.full_projection = proj;
        ra.tan_fovx = (float)std::tan(cam.fov_x() * 0.5);
        ra.tan_fovy = (float)std::tan(cam.fov_y() * 0.5);
        ra.height = H;
        ra.width = W;
        ra.mode = 1;  // 锥束
        GpuBuffer log_i = render_log_i(ra);
        log_i_to_gray(log_i);

        // 4) 对比
        const size_t cnt = (size_t)H * W;
        std::vector<float> got(cnt);
        log_i.download(got.data(), cnt);
        char key[32];
        std::snprintf(key, sizeof(key), "cam_%04d", ci);
        auto ref = load_bin(raw + "/" + key + ".bin", cnt);

        double se = 0.0, max_abs = 0.0, sum_ref = 0.0, sum_got = 0.0;
        size_t n_nan = 0;
        for (size_t i = 0; i < cnt; ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++n_nan; continue; }
            const double dd = (double)got[i] - (double)ref[i];
            se += dd * dd;
            if (std::fabs(dd) > max_abs) max_abs = std::fabs(dd);
            sum_ref += ref[i];
            sum_got += got[i];
        }
        const double rmse = std::sqrt(se / (double)cnt);
        const double psnr = rmse > 0 ? 20.0 * std::log10(1.0 / rmse) : 999.0;
        const bool pass = n_nan == 0 && psnr > 50.0;
        ok &= pass;
        std::printf("  %-9s psnr=%6.2f dB  max|diff|=%.3e  mean ref=%.6f got=%.6f  %s\n",
                    key, psnr, max_abs, sum_ref / cnt, sum_got / cnt,
                    pass ? "OK" : "**FAIL**");
    }

    std::printf("\n[%s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
