// C++ 端到端命令行（去 torch 版本）。
//
//   xgs info    --export DIR
//   xgs extract --export DIR --out DIR [--time T] [--phase P] [--threshold X]
//   xgs render  --export DIR --out DIR [--cam N] [--time T] [--phase P]
//   xgs volume  --export DIR --out FILE.npy-ish.bin [--time T] [--phase P]
//
// 对应 python CLI 的 `export` / `eval`（2D 渲染部分）。
// 注意：训练（`train`）还没接 dataloader，尚未提供。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "xray_gs/nifti.h"
#include "xray_gs/pipeline.h"
#include "xray_gs/trainer.h"

using namespace xgs;

static void usage() {
    std::printf(
        "用法: xgs <命令> [参数]\n"
        "\n"
        "命令:\n"
        "  info     --export DIR\n"
        "  extract  --export DIR --out DIR [--time T] [--phase P] [--threshold X]\n"
        "  render   --export DIR --out DIR [--cam N|all] [--time T] [--phase P]\n"
        "  volume   --export DIR --out FILE [--time T] [--phase P]\n"
        "  train    --export TRAIN_DIR [--steps N]\n"
        "\n"
        "示例:\n"
        "  xgs extract --export /tmp/cpp_export --out /tmp/out\n"
        "  xgs render  --export /tmp/cpp_export --out /tmp/out --cam 0\n");
}

struct Args {
    std::string cmd, exp, out, cam = "0";
    float time = -1.f, phase = -1.f, threshold = 0.0344f;
    bool raw = false;
    int steps = 0;
};

static bool parse(int argc, char** argv, Args& a) {
    if (argc < 2) return false;
    a.cmd = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (k == "--export") a.exp = next();
        else if (k == "--out") a.out = next();
        else if (k == "--cam") a.cam = next();
        else if (k == "--time") a.time = std::strtof(next().c_str(), nullptr);
        else if (k == "--phase") a.phase = std::strtof(next().c_str(), nullptr);
        else if (k == "--threshold") a.threshold = std::strtof(next().c_str(), nullptr);
        else if (k == "--raw") a.raw = true;
        else if (k == "--steps") a.steps = std::atoi(next().c_str());
        else if (k == "-h" || k == "--help") return false;
        else {
            std::fprintf(stderr, "未知参数: %s\n", k.c_str());
            return false;
        }
    }
    return !a.exp.empty();
}

static void ensure_dir(const std::string& d) {
    const std::string cmd = "mkdir -p '" + d + "'";
    if (std::system(cmd.c_str()) != 0) {
        std::fprintf(stderr, "无法创建目录 %s\n", d.c_str());
    }
}

/// 写 8bit PGM（无外部依赖，便于肉眼检查）
static bool write_pgm(const std::string& path, const std::vector<float>& gray, int h,
                      int w) {
    float lo = 1e30f, hi = -1e30f;
    for (float v : gray) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    const float inv = (hi - lo) > 1e-12f ? 1.f / (hi - lo) : 0.f;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P5\n%d %d\n255\n", w, h);
    std::vector<unsigned char> px((size_t)h * w);
    for (size_t i = 0; i < px.size(); ++i) {
        px[i] = (unsigned char)(255.f * (gray[i] - lo) * inv);
    }
    const size_t n = std::fwrite(px.data(), 1, px.size(), f);
    std::fclose(f);
    return n == px.size();
}

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        usage();
        return 1;
    }

    // train 只需要可训练包（不带 model.json 的推理字段）
    if (a.cmd == "train") {
        try {
            std::vector<TrainStepLog> log = run_training(a.exp, a.steps, true);
            if (log.empty()) return 1;
            std::printf("最终: loss=%.6f gray=%.6f ssim=%.6f n_gauss=%d\n",
                        log.back().loss, log.back().gray, log.back().ssim,
                        log.back().n_gauss);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "训练出错: %s\n", e.what());
            return 3;
        }
    }

    try {
        Pipeline pipe(a.exp);
        // extract/volume 用包的 eval 时刻；render 默认用各相机自身的时刻，
        // 所以这里保留 -1 透传给 render。
        const float t = a.time >= 0.f ? a.time : pipe.eval_time();
        const float phase = a.phase >= 0.f ? a.phase : pipe.eval_phase();

        if (a.cmd == "info") {
            const int* sh = pipe.volume_shape();
            const double* aff = pipe.affine();
            std::printf("高斯数      : %d\n", pipe.n_gaussians());
            std::printf("相机数      : %d\n", pipe.n_cameras());
            std::printf("volume_size : (%d, %d, %d)\n", sh[0], sh[1], sh[2]);
            std::printf("centering_affine:\n");
            for (int r = 0; r < 4; ++r) {
                std::printf("  [%9.4f %9.4f %9.4f %9.4f]\n", aff[r * 4 + 0],
                            aff[r * 4 + 1], aff[r * 4 + 2], aff[r * 4 + 3]);
            }
            std::printf("eval time/phase : %.3f / %.3f\n", pipe.eval_time(),
                        pipe.eval_phase());
            std::printf("density 分支   : %s\n",
                        pipe.flow_multiplicative() ? "乘法 (flow)" : "加法");
            return 0;
        }

        if (a.cmd == "extract") {
            const std::string dir = a.out.empty() ? "." : a.out;
            ensure_dir(dir);
            Pipeline::Volume v = pipe.extract_volume(t, phase);
            char tag[64];
            std::snprintf(tag, sizeof(tag), "t%.3f_p%.3f", t, phase);
            const std::string vp = dir + "/density_" + tag + ".nii.gz";
            const std::string lp = dir + "/label_" + tag + ".nii.gz";

            if (!write_nifti(vp, v.data.data(), v.shape, pipe.affine(), false)) {
                std::fprintf(stderr, "写 %s 失败\n", vp.c_str());
                return 2;
            }
            std::vector<unsigned char> lab(v.data.size());
            size_t npos = 0;
            for (size_t i = 0; i < v.data.size(); ++i) {
                lab[i] = v.data[i] > a.threshold ? 1 : 0;
                npos += lab[i];
            }
            if (!write_nifti(lp, lab.data(), v.shape, pipe.affine(), true)) {
                std::fprintf(stderr, "写 %s 失败\n", lp.c_str());
                return 2;
            }
            float lo = 1e30f, hi = -1e30f;
            double sum = 0;
            for (float x : v.data) {
                lo = std::min(lo, x);
                hi = std::max(hi, x);
                sum += x;
            }
            std::printf("density : %s\n", vp.c_str());
            std::printf("label   : %s  (threshold=%.4f, 前景体素 %zu / %zu = %.2f%%)\n",
                        lp.c_str(), a.threshold, npos, lab.size(),
                        100.0 * (double)npos / (double)lab.size());
            std::printf("统计    : min=%.6f max=%.6f mean=%.6f  spacing=(%.6f,%.6f,%.6f)\n",
                        lo, hi, sum / (double)v.data.size(), v.spacing[0],
                        v.spacing[1], v.spacing[2]);
            return 0;
        }

        if (a.cmd == "render") {
            const std::string dir = a.out.empty() ? "." : a.out;
            ensure_dir(dir);
            std::vector<int> ids;
            if (a.cam == "all") {
                for (int i = 0; i < pipe.n_cameras(); ++i) ids.push_back(i);
            } else {
                ids.push_back(std::atoi(a.cam.c_str()));
            }
            for (int id : ids) {
                Pipeline::Image img = pipe.render(id, a.time, a.phase);
                char name[128];
                if (a.raw) {
                    // float32 原始灰度，便于与 python golden 做 PSNR 比对
                    std::snprintf(name, sizeof(name),
                                  "%s/render_cam%04d_t%.3f_p%.3f.bin", dir.c_str(), id,
                                  img.time, img.phase);
                    std::FILE* f = std::fopen(name, "wb");
                    if (!f) {
                        std::fprintf(stderr, "写 %s 失败\n", name);
                        return 2;
                    }
                    std::fwrite(img.gray.data(), sizeof(float), img.gray.size(), f);
                    std::fclose(f);
                } else {
                    std::snprintf(name, sizeof(name),
                                  "%s/render_cam%04d_t%.3f_p%.3f.pgm", dir.c_str(), id,
                                  img.time, img.phase);
                    if (!write_pgm(name, img.gray, img.h, img.w)) {
                        std::fprintf(stderr, "写 %s 失败\n", name);
                        return 2;
                    }
                }
                std::printf("渲染 cam %d -> %s  (%dx%d, t=%.3f p=%.3f)\n", id, name,
                            img.w, img.h, img.time, img.phase);
            }
            return 0;
        }

        if (a.cmd == "volume") {
            if (a.out.empty()) {
                std::fprintf(stderr, "volume 需要 --out FILE\n");
                return 1;
            }
            Pipeline::Volume v = pipe.extract_volume(t, phase);
            std::FILE* f = std::fopen(a.out.c_str(), "wb");
            if (!f) {
                std::fprintf(stderr, "写 %s 失败\n", a.out.c_str());
                return 2;
            }
            std::fwrite(v.data.data(), sizeof(float), v.data.size(), f);
            std::fclose(f);
            std::printf("volume (%d,%d,%d) -> %s\n", v.shape[0], v.shape[1],
                        v.shape[2], a.out.c_str());
            return 0;
        }

        std::fprintf(stderr, "未知命令: %s\n", a.cmd.c_str());
        usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "错误: %s\n", e.what());
        return 3;
    }
}
