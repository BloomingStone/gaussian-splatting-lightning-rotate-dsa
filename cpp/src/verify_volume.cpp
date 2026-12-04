// Step 4 自检：3D 体素化前向 vs Python golden。
//
// 用法: ./verify_volume <export_dir>
// 流程复刻 python `xray_gs/trainer.py::extract_volume`：
//   形变(time,phase) → apply_deform → 体素化 → 对齐仿射轴序
// 通过标准: relL2 < 1e-2 且 dice(0.0344) > 0.98
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "xray_gs/deform.h"
#include "xray_gs/model.h"
#include "xray_gs/raster.h"
#include "xray_gs/voxel.h"

using namespace xgs;

static std::vector<float> load_bin(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(float)));
    if (!f) { std::fprintf(stderr, "%s 读取不足（期望 %zu）\n", p.c_str(), n); std::exit(1); }
    return v;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp/cpp_export";
    const std::string raw = dir + "/golden/raw";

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
        const TensorView& v = pkg.tensor(gt.at(key).get<std::string>());
        const size_t cnt = (size_t)n * ch;
        return std::vector<float>(v.data, v.data + cnt);
    };
    auto h_means = grab("means", 3);
    GpuBuffer d_means((size_t)n * 3), d_scales((size_t)n * 3), d_rots((size_t)n * 4),
        d_dens(n);
    d_means.upload(h_means.data(), h_means.size());
    { auto h = grab("scales", 3); d_scales.upload(h.data(), h.size()); }
    { auto h = grab("rotations", 4); d_rots.upload(h.data(), h.size()); }
    { auto h = grab("density", 1); d_dens.upload(h.data(), h.size()); }

    // --- 评估时刻 ---
    const auto& ev = J.at("eval");
    const float t = ev.at("time").get<float>();
    const float phase = ev.at("phase").get<float>();
    std::printf("eval time=%.3f phase=%.3f\n", t, phase);

    // --- 形变 ---
    Deform deform(pkg.json_text(), bin, 0);
    Deforms d = deform.forward(d_means.data(), n, t, phase);

    GpuBuffer n_means((size_t)n * 3), n_scales((size_t)n * 3), n_rots((size_t)n * 4),
        n_dens(n);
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
    ad.flow_multiplicative = J.at("train_config").at("flow_multiplicative").get<bool>();
    apply_deform(ad, n_means.data(), n_scales.data(), n_rots.data(), n_dens.data());

    // --- 体积元数据（由 centering_affine 推出，与 python renderer.voxelize 一致）---
    const auto& vol = J.at("volume");
    int shape[3];
    for (int i = 0; i < 3; ++i) shape[i] = vol.at("size").at(i).get<int>();
    const auto& aff = vol.at("centering_affine");
    double A[16];
    for (int i = 0; i < 16; ++i) A[i] = aff.at(i).get<double>();

    double sp[3];
    for (int c = 0; c < 3; ++c) {
        sp[c] = std::sqrt(A[c] * A[c] + A[4 + c] * A[4 + c] + A[8 + c] * A[8 + c]);
    }
    double center[3];
    for (int r = 0; r < 3; ++r) {
        center[r] = A[r * 4 + 3];
        for (int c = 0; c < 3; ++c) center[r] += 0.5 * A[r * 4 + c] * (double)shape[c];
    }
    std::printf("shape=(%d,%d,%d)  spacing=(%.6f,%.6f,%.6f)  center=(%.4f,%.4f,%.4f)\n",
                shape[0], shape[1], shape[2], sp[0], sp[1], sp[2], center[0], center[1],
                center[2]);

    int perm[3], signs[3];
    if (!affine_perm_signs(A, shape, perm, signs)) {
        std::fprintf(stderr, "仿射含旋转/剪切，无法用转置+翻转对齐\n");
        return 2;
    }
    std::printf("perm=(%d,%d,%d)  signs=(%d,%d,%d)\n", perm[0], perm[1], perm[2],
                signs[0], signs[1], signs[2]);

    // --- 体素化 ---
    VoxelizeArgs va{};
    va.n = n;
    va.means = n_means.data();
    va.scales = n_scales.data();
    va.rotations = n_rots.data();
    va.intensity = n_dens.data();
    for (int i = 0; i < 3; ++i) {
        va.shape[i] = shape[i];
        va.spacing[i] = (float)sp[i];
        va.center[i] = (float)center[i];
    }
    int raw_shape[3];
    GpuBuffer raw_vol = voxelize_raw(va, raw_shape);
    std::printf("raw 体素体 shape=(%d,%d,%d)\n", raw_shape[0], raw_shape[1], raw_shape[2]);

    int out_shape[3];
    GpuBuffer vol_aligned = align_volume(raw_vol, shape, perm, signs, out_shape);
    std::printf("对齐后 shape=(%d,%d,%d)\n", out_shape[0], out_shape[1], out_shape[2]);

    // --- 对比 ---
    const size_t cnt = (size_t)out_shape[0] * out_shape[1] * out_shape[2];
    std::vector<float> got(cnt);
    vol_aligned.download(got.data(), cnt);
    auto ref = load_bin(raw + "/volume.bin", cnt);

    double num = 0.0, den = 0.0, max_abs = 0.0, sum_ref = 0.0;
    size_t n_nan = 0;
    int inter = 0, pa = 0, pb = 0;
    const float thr = 0.0344f;
    for (size_t i = 0; i < cnt; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++n_nan; continue; }
        const double dd = (double)got[i] - (double)ref[i];
        num += dd * dd;
        den += (double)ref[i] * (double)ref[i];
        if (std::fabs(dd) > max_abs) max_abs = std::fabs(dd);
        sum_ref += ref[i];
        const bool a = got[i] > thr, b = ref[i] > thr;
        pa += a; pb += b; inter += (a && b);
    }
    // 相对 L2（无量纲，避免 PSNR 因参考幅度不同而误读）
    const double rel_l2 = den > 0 ? std::sqrt(num / den) : 0.0;
    const double dice = (pa + pb) > 0 ? 2.0 * inter / (double)(pa + pb) : 1.0;

    bool ok = n_nan == 0 && rel_l2 < 1e-2 && dice > 0.98;
    std::printf("\n=== 体素化对比（C++ vs Python golden）===\n");
    std::printf("  relL2=%.3e  max|diff|=%.4e  mean ref=%.6f  nan=%zu\n", rel_l2,
                max_abs, sum_ref / cnt, n_nan);
    std::printf("  dice(th=%.4f)=%.4f   pred=%d  ref=%d\n", thr, dice, pa, pb);
    std::printf("\n[%s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
