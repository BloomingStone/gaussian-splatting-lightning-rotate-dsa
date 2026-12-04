// Step 7 自检：图像损失 + 反向 vs PyTorch。
// 用 golden 渲染图作为 gt，用 Step3 链路渲染的 log_i 作为输入，
// 校验 loss 标量与 dL/d(log_i)。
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
#include "xray_gs/loss.h"
#include "xray_gs/model.h"
#include "xray_gs/raster.h"

using namespace xgs;

static std::vector<float> lb(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    return v;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp/cpp_export";
    const int diff_loss = (argc > 2 && std::string(argv[2]) == "l2") ? 1 : 0;

    ModelPackage pkg = ModelPackage::load(dir);
    const auto& J = pkg.json();
    const int n = (int)pkg.n_gaussians();
    std::ifstream bf(dir + "/tensors.bin", std::ios::binary | std::ios::ate);
    const std::streamsize nb = bf.tellg();
    bf.seekg(0);
    std::vector<float> bin((size_t)nb / 4);
    bf.read(reinterpret_cast<char*>(bin.data()), nb);

    const auto& gt_ = J.at("gaussians").at("tensors");
    auto grab = [&](const char* k, int ch) {
        const TensorView& v = pkg.tensor(gt_.at(k).get<std::string>());
        return std::vector<float>(v.data, v.data + (size_t)n * ch);
    };
    auto hm = grab("means", 3), hs = grab("scales", 3), hr = grab("rotations", 4),
         hd = grab("density", 1);
    GpuBuffer means((size_t)n * 3), scales((size_t)n * 3), rots((size_t)n * 4), dens(n);
    means.upload(hm.data(), hm.size());
    scales.upload(hs.data(), hs.size());
    rots.upload(hr.data(), hr.size());
    dens.upload(hd.data(), hd.size());

    Deform deform(pkg.json_text(), bin, 0);
    const auto& ev = J.at("eval");
    Deforms d = deform.forward(means.data(), n, ev.at("time").get<float>(),
                               ev.at("phase").get<float>());
    ApplyDeformArgs ad{};
    ad.means = means.data(); ad.scales = scales.data();
    ad.rotations = rots.data(); ad.density = dens.data();
    ad.d_xyz = d.d_xyz.data(); ad.d_scaling = d.d_scaling.data();
    ad.d_rotation = d.d_rotation.data(); ad.d_density = d.d_density.data();
    ad.n = n; ad.flow_multiplicative = false;
    GpuBuffer nm((size_t)n * 3), ns((size_t)n * 3), nr((size_t)n * 4), nd(n);
    apply_deform(ad, nm.data(), ns.data(), nr.data(), nd.data());

    const Camera cam = Camera::from_json(J.at("cameras").at(0));
    const int H = (int)cam.height, W = (int)cam.width;
    const size_t npx = (size_t)H * W;
    float w2c[16], proj[16];
    for (int i = 0; i < 16; ++i) {
        w2c[i] = (float)cam.world_to_camera[i];
        proj[i] = (float)cam.full_projection[i];
    }
    RenderArgs ra{};
    ra.n = n; ra.means = nm.data(); ra.scales = ns.data(); ra.rotations = nr.data();
    ra.intensity = nd.data(); ra.world_to_camera = w2c; ra.full_projection = proj;
    ra.tan_fovx = (float)std::tan(cam.fov_x() * 0.5);
    ra.tan_fovy = (float)std::tan(cam.fov_y() * 0.5);
    ra.height = H; ra.width = W; ra.mode = 1;
    GpuBuffer log_i = render_log_i(ra);

    auto hv = lb(dir + "/golden/raw/cam_0001.bin", npx);   // gt（已过 exp，[0,1]）
    GpuBuffer ggt(npx);
    ggt.upload(hv.data(), npx);

    {   // 供 Python 对照
        std::vector<float> t(npx); log_i.download(t.data(), npx);
        FILE* f = std::fopen("/tmp/py7_logi.bin", "wb");
        std::fwrite(t.data(), 4, npx, f); std::fclose(f);
    }

    ImageLossArgs la{};
    la.log_i = log_i.data(); la.gt = ggt.data(); la.height = H; la.width = W;
    la.w_gray = 1.f; la.w_ssim = 1.f; la.diff_loss = diff_loss;
    ImageLossResult r = image_loss(la);

    std::vector<float> dg(npx);
    r.d_log_i.download(dg.data(), npx);
    { FILE* f = std::fopen("/tmp/cpp7_dlogi.bin", "wb");
      std::fwrite(dg.data(), 4, npx, f); std::fclose(f); }

    std::printf("C++  loss=%.8f  gray=%.8f  ssim=%.8f  (diff=%s)\n", r.loss, r.gray,
                r.ssim_metric, diff_loss ? "L2" : "L1");

    // 与 Python golden 对比
    bool ok = true;
    std::ifstream pf("/tmp/py7_ref.bin", std::ios::binary);
    if (pf) {
        float py[3];
        pf.read(reinterpret_cast<char*>(py), sizeof(py));
        std::printf("PY   loss=%.8f  gray=%.8f  ssim=%.8f\n", py[0], py[1], py[2]);
        const double dl = std::fabs(py[0] - r.loss) / (std::fabs(py[0]) + 1e-12);
        ok &= dl < 1e-4;
        std::printf("     loss rel=%.2e  %s\n", dl, dl < 1e-4 ? "OK" : "**FAIL**");
        auto pg = lb("/tmp/py7_dlogi.bin", npx);
        double num = 0, den = 0, mx = 0;
        for (size_t i = 0; i < npx; ++i) {
            const double dd = (double)dg[i] - (double)pg[i];
            num += dd * dd; den += (double)pg[i] * pg[i];
            if (std::fabs(dd) > mx) mx = std::fabs(dd);
        }
        const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
        ok &= rel < 5e-3;
        std::printf("     dL/dlog_i relL2=%.3e  max|d|=%.3e  %s\n", rel, mx,
                    rel < 5e-3 ? "OK" : "**FAIL**");
    } else {
        std::printf("     （缺 /tmp/py7_ref.bin，先跑 py_step7_golden.py）\n");
    }
    std::printf("\n[%s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
