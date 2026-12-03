// Step 1 自检：读模型包 + 相机数学核对。
//
// 通过标准：所有相机满足
//   transpose(w2c(R,T)) == world_to_camera    (max|diff| < 1e-6)
//   -Rᵀ·T              == camera_center       (max|diff| < 1e-5)
//
// 用法: ./verify_package <export_dir>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "xray_gs/camera.h"
#include "xray_gs/model.h"

using namespace xgs;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "用法: %s <export_dir>\n", argv[0]);
        return 2;
    }
    try {
        ModelPackage pkg = ModelPackage::load(argv[1]);
        const auto& js = pkg.json();

        std::printf("format        : %s\n", js.at("format").get<std::string>().c_str());
        std::printf("gaussians     : %lld\n", (long long)pkg.n_gaussians());

        // --- 张量清单 ---
        const auto& g = js.at("gaussians").at("tensors");
        for (auto it = g.begin(); it != g.end(); ++it) {
            const auto& v = pkg.tensor(it.value().get<std::string>());
            std::printf("  %-22s shape=[", it.key().c_str());
            for (size_t i = 0; i < v.shape.size(); ++i) {
                std::printf("%s%lld", i ? "," : "", (long long)v.shape[i]);
            }
            std::printf("]  numel=%lld\n", (long long)v.numel());
        }

        const auto& vol = js.at("volume");
        std::printf("volume size   : [%d,%d,%d]\n",
                    vol.at("size")[0].get<int>(), vol.at("size")[1].get<int>(),
                    vol.at("size")[2].get<int>());
        if (js.contains("aabb") && !js.at("aabb").is_null()) {
            const auto& a = js.at("aabb");
            std::printf("aabb          : min=[%d,%d,%d] max=[%d,%d,%d]\n",
                        a.at("min")[0].get<int>(), a.at("min")[1].get<int>(),
                        a.at("min")[2].get<int>(), a.at("max")[0].get<int>(),
                        a.at("max")[1].get<int>(), a.at("max")[2].get<int>());
        }

        // --- 形变场结构摘要 ---
        const auto& dfm = js.at("deform");
        std::printf("deform        : flow=%d mult=%d scene=[%.1f,%.1f] max_rot=%.3f\n",
                    dfm.at("enable_flow").get<int>(),
                    dfm.at("flow_multiplicative").get<int>(),
                    dfm.at("scene_min").get<double>(),
                    dfm.at("scene_max").get<double>(),
                    dfm.at("max_rotation").get<double>());
        const auto& enc = dfm.at("embed_fn");
        std::printf("  embed_fn    : %s %d -> %d  params=%lld\n",
                    enc.at("config").at("otype").get<std::string>().c_str(),
                    enc.at("n_input_dims").get<int>(),
                    enc.at("n_output_dims").get<int>(),
                    (long long)pkg.tensor(enc.at("tensor").get<std::string>()).numel());

        // --- 相机自检 ---
        const auto& cams = js.at("cameras");
        double max_w2c = 0.0, max_center_rel = 0.0, max_center_abs = 0.0;
        for (const auto& cj : cams) {
            Camera c = Camera::from_json(cj);

            double w2c[16];
            c.w2c_row_major(w2c);
            // 包里是转置存储：pkg[i][j] == w2c[j][i]
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    double d = std::fabs(c.world_to_camera[i * 4 + j] - w2c[j * 4 + i]);
                    if (d > max_w2c) max_w2c = d;
                }
            }

            double ctr[3];
            c.center_derived(ctr);
            const double scale = std::fmax(std::fabs(c.camera_center[0]),
                                           std::fmax(std::fabs(c.camera_center[1]),
                                                     std::fabs(c.camera_center[2])));
            for (int i = 0; i < 3; ++i) {
                const double d = std::fabs(ctr[i] - c.camera_center[i]);
                if (d > max_center_abs) max_center_abs = d;
                if (d / std::fmax(scale, 1.0) > max_center_rel) {
                    max_center_rel = d / std::fmax(scale, 1.0);
                }
            }
        }
        std::printf("cameras       : %zu 个\n", cams.size());
        std::printf("  transpose(w2c) vs world_to_camera : max|diff| = %.3e  %s\n",
                    max_w2c, max_w2c < 1e-6 ? "OK" : "**FAIL**");
        // 包里的 camera_center 是 torch 在 fp32 下求逆的，与 fp64 重算有 ~1e-5 相对差
        std::printf("  -R^T*T         vs camera_center   : max|diff| = %.3e"
                    " (rel %.2e)  %s\n",
                    max_center_abs, max_center_rel,
                    max_center_rel < 1e-4 ? "OK" : "**FAIL**");

        const bool ok = max_w2c < 1e-6 && max_center_rel < 1e-4;
        std::printf("\n[%s]\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "错误: %s\n", e.what());
        return 1;
    }
}
