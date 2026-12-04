// Step 6 自检：渲染 + 形变 的联合反向。
//
// 链路: log_i = render(apply_deform(gauss, deform(xyz))) ，L = Σ w·log_i
//       → dL/d(原始高斯参数)、dL/d(deform 输入) 与 PyTorch autograd 对比。
// 两种密度分支（加法 stage1 / 乘法 stage2）各验一次。
//
// golden 由 cpp/tools/py_step6_golden.py 生成到 /tmp/py6_*.bin
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "xray_gs/camera.h"
#include "xray_gs/deform.h"
#include "xray_gs/gaussians.h"
#include "xray_gs/model.h"
#include "xray_gs/raster.h"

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
    std::ifstream f(p); return (bool)f;
}
static void report(const char* what, const GpuBuffer& got, const std::string& py,
                   size_t n, bool& ok) {
    std::vector<float> g(n);
    got.download(g.data(), n);
    if (!exists(py)) { std::printf("  %-16s （缺 %s）\n", what, py.c_str()); return; }
    auto r = load_bin(py, n);
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)g[i] - (double)r[i];
        num += d * d; den += (double)r[i] * r[i];
        if (std::fabs(d) > mx) mx = std::fabs(d);
    }
    const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
    const bool pass = rel < 5e-2;
    ok &= pass;
    std::printf("  %-16s relL2=%.3e  max|d|=%.3e  %s\n", what, rel, mx,
                pass ? "OK" : "**FAIL**");
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp/cpp_export";
    const bool mult = argc > 2 && std::string(argv[2]) == "mult";
    const std::string tag = mult ? "mult" : "add";
    std::printf("=== Step 6 联合反向（密度%s分支）===\n", mult ? "乘法" : "加法");

    ModelPackage pkg = ModelPackage::load(dir);
    const auto& J = pkg.json();
    const int n = (int)pkg.n_gaussians();

    std::ifstream bf(dir + "/tensors.bin", std::ios::binary | std::ios::ate);
    const std::streamsize nb = bf.tellg();
    bf.seekg(0);
    std::vector<float> bin((size_t)nb / 4);
    bf.read(reinterpret_cast<char*>(bin.data()), nb);

    const auto& gt = J.at("gaussians").at("tensors");
    auto grab = [&](const char* k, int ch) {
        const TensorView& v = pkg.tensor(gt.at(k).get<std::string>());
        return std::vector<float>(v.data, v.data + (size_t)n * ch);
    };
    auto hm = grab("means", 3), hs = grab("scales", 3), hr = grab("rotations", 4),
         hd = grab("density", 1);
    GpuBuffer means((size_t)n * 3), scales((size_t)n * 3), rots((size_t)n * 4), dens(n);
    means.upload(hm.data(), hm.size());
    scales.upload(hs.data(), hs.size());
    rots.upload(hr.data(), hr.size());
    dens.upload(hd.data(), hd.size());

    // ---- 形变 ----
    Deform deform(pkg.json_text(), bin, 0);
    deform.set_training(true);
    const auto& ev = J.at("eval");
    const float t = ev.at("time").get<float>();
    const float phase = ev.at("phase").get<float>();
    Deforms d = deform.forward(means.data(), n, t, phase);
    if (mult) {
        // stage1 配置下 d_density 恒为 0，乘法分支会退化成 density*0。
        // 显式置 1 才能真正覆盖乘法分支的反向。
        std::vector<float> one(n, 1.f);
        d.d_density.upload(one.data(), one.size());
    }

    // ---- 形变作用 ----
    ApplyDeformArgs ad{};
    ad.means = means.data(); ad.scales = scales.data();
    ad.rotations = rots.data(); ad.density = dens.data();
    ad.d_xyz = d.d_xyz.data(); ad.d_scaling = d.d_scaling.data();
    ad.d_rotation = d.d_rotation.data(); ad.d_density = d.d_density.data();
    ad.n = n; ad.flow_multiplicative = mult;
    GpuBuffer nm((size_t)n * 3), ns((size_t)n * 3), nr((size_t)n * 4), nd(n);
    apply_deform(ad, nm.data(), ns.data(), nr.data(), nd.data());

    // ---- 渲染 ----
    const Camera cam = Camera::from_json(J.at("cameras").at(0));
    const int H = (int)cam.height, W = (int)cam.width;
    float w2c[16], proj[16];
    for (int i = 0; i < 16; ++i) {
        w2c[i] = (float)cam.world_to_camera[i];
        proj[i] = (float)cam.full_projection[i];
    }
    RenderArgs ra{};
    ra.n = n; ra.means = nm.data(); ra.scales = ns.data();
    ra.rotations = nr.data(); ra.intensity = nd.data();
    ra.world_to_camera = w2c; ra.full_projection = proj;
    ra.tan_fovx = (float)std::tan(cam.fov_x() * 0.5);
    ra.tan_fovy = (float)std::tan(cam.fov_y() * 0.5);
    ra.height = H; ra.width = W; ra.mode = 1;

    RenderCache cache;
    GpuBuffer log_i = render_log_i_cached(ra, cache);
    std::printf("渲染 %dx%d  n=%d\n", W, H, n);

    // ---- 损失 L = Σ w·log_i ----
    const size_t npx = (size_t)H * W;
    std::vector<float> dL(npx);
    if (exists("/tmp/py6_dL.bin")) dL = load_bin("/tmp/py6_dL.bin", npx);
    else {
        unsigned s = 777u;
        for (auto& v : dL) {
            s = s * 1664525u + 1013904223u;
            v = (((s >> 8) & 0xFFFFFF) / 16777216.f - 0.5f) * 2.f / std::sqrt((float)npx);
        }
        FILE* f = std::fopen("/tmp/py6_dL.bin", "wb");
        std::fwrite(dL.data(), 4, npx, f); std::fclose(f);
        std::printf("（已写出 /tmp/py6_dL.bin，可用 python 生成 golden）\n");
    }
    GpuBuffer gimg(npx);
    gimg.upload(dL.data(), npx);

    // ---- 光栅化反向 ----
    RenderGrads rg = render_log_i_backward(ra, cache, gimg.data());

    // ---- 形变作用反向 ----
    ApplyDeformBwdArgs ab{};
    ab.means = means.data(); ab.scales = scales.data();
    ab.rotations = rots.data(); ab.density = dens.data();
    ab.d_scaling = d.d_scaling.data(); ab.d_rotation = d.d_rotation.data();
    ab.d_density = d.d_density.data();
    ab.g_new_means = rg.d_means.data(); ab.g_new_scales = rg.d_scales.data();
    ab.g_new_rotations = rg.d_rotations.data(); ab.g_new_density = rg.d_density.data();
    ab.n = n; ab.flow_multiplicative = mult;
    ApplyDeformGrads ag = apply_deform_backward(ab);

    // ---- 形变场反向 ----
    DeformGrads dg = deform.backward(ag.d_d_xyz.data(), ag.d_d_scaling.data(),
                                     ag.d_d_rotation.data(), ag.d_d_density.data(), n);

    bool ok = true;
    std::printf("\n--- vs PyTorch autograd ---\n");
    report("d_means", ag.d_means, "/tmp/py6_" + tag + "_d_means.bin", (size_t)n * 3, ok);
    report("d_scales", ag.d_scales, "/tmp/py6_" + tag + "_d_scales.bin", (size_t)n * 3, ok);
    report("d_rotations", ag.d_rotations, "/tmp/py6_" + tag + "_d_rot.bin", (size_t)n * 4, ok);
    report("d_density", ag.d_density, "/tmp/py6_" + tag + "_d_density.bin", n, ok);
    report("d_d_dxyz", ag.d_d_xyz, "/tmp/py6_" + tag + "_d_dxyz.bin", (size_t)n * 3, ok);
    report("d_d_scaling", ag.d_d_scaling, "/tmp/py6_" + tag + "_d_dscaling.bin",
           (size_t)n * 3, ok);
    report("d_d_rotation", ag.d_d_rotation, "/tmp/py6_" + tag + "_d_drot.bin",
           (size_t)n * 4, ok);
    report("d_d_density", ag.d_d_density, "/tmp/py6_" + tag + "_d_ddensity.bin", n, ok);
    report("d_xyz_input", dg.d_input, "/tmp/py6_" + tag + "_d_xyz.bin", (size_t)n * 3, ok);

    std::printf("\n[%s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
