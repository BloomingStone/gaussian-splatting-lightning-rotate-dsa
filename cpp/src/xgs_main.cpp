// C++ 端到端命令行（去 torch 版本）。
//
//   xgs info    --export DIR
//   xgs export  --export DIR --config export.json [--out DIR]
//   xgs extract --export DIR --out DIR [--time T] [--phase P] [--threshold X]
//   xgs render  --export DIR --out DIR [--cam N|all] [--time T] [--phase P]
//   xgs volume  --export DIR --out FILE.bin [--time T] [--phase P]
//   xgs train   --export TRAIN_DIR [--steps N]
//
// 2D 一律写 PNG（`--raw` 时写 float32 .bin，供定量比对）。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "xray_gs/nifti.h"
#include "xray_gs/pipeline.h"
#include "xray_gs/png.h"
#include "xray_gs/trainer.h"

using namespace xgs;

static void usage() {
    std::printf(
        "用法: xgs <命令> [参数]\n"
        "\n"
        "命令:\n"
        "  info     --export DIR\n"
        "  export   --export DIR --config FILE.json [--out DIR]\n"
        "  extract  --export DIR --out DIR [--time T] [--phase P] [--threshold X]\n"
        "  render   --export DIR --out DIR [--cam N|all] [--time T] [--phase P]\n"
        "  volume   --export DIR --out FILE [--time T] [--phase P]\n"
        "  train    --export TRAIN_DIR [--steps N]\n"
        "\n"
        "export 配置文件（JSON）:\n"
        "  {\"items\": [\"png2d\",\"raw2d\",\"volume3d\",\"label3d\"],\n"
        "   \"time\": [0.05, 0.5, 0.95], \"phase\": [0.05, 0.5, 0.95],\n"
        "   \"cams\": \"all\", \"threshold\": 0.0344, \"out\": \"dir\"}\n"
        "  - time/phase 个数相等则一一对应；只有 1 个则广播；都不给则用\n"
        "    相机自身时刻（2D）/ 包的 eval 时刻（3D）\n"
        "  - items 默认 [png2d, volume3d, label3d]\n"
        "  - 2D 写到 <out>/render/，3D 写到 <out>/volume/\n"
        "\n"
        "示例:\n"
        "  xgs export  --export /tmp/cpp_export --config configs/xray_gs/export_example.json\n"
        "  xgs render  --export /tmp/cpp_export --out /tmp/out --cam 0\n");
}

struct Args {
    std::string cmd, exp, out, cam = "0", cfg;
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
        else if (k == "--config") a.cfg = next();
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

/// 导出配置（`xgs export --config`）。
struct ExportCfg {
    std::string out;
    std::vector<std::string> items;
    std::vector<float> times, phases;
    std::vector<int> cams;   // 空表示全部
    float threshold = 0.0344f;
    bool compress = true;    // 3D 写 .nii.gz（false -> .nii，快很多）
};

static ExportCfg load_export_cfg(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("打不开 " + path);
    std::string txt;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) txt.append(buf, n);
    std::fclose(f);

    const auto J = nlohmann::json::parse(txt);
    ExportCfg c;
    c.out = J.value("out", std::string());
    if (J.contains("items")) {
        for (const auto& it : J.at("items")) c.items.push_back(it.get<std::string>());
    } else {
        c.items = {"png2d", "volume3d", "label3d"};
    }
    if (J.contains("time")) {
        for (const auto& v : J.at("time")) c.times.push_back(v.get<float>());
    }
    if (J.contains("phase")) {
        for (const auto& v : J.at("phase")) c.phases.push_back(v.get<float>());
    }
    if (J.contains("cams")) {
        const auto& cj = J.at("cams");
        if (cj.is_string()) {
            if (cj.get<std::string>() != "all") {
                throw std::runtime_error("cams 只能是 \"all\" 或整数数组");
            }
        } else {
            for (const auto& v : cj) c.cams.push_back(v.get<int>());
        }
    }
    c.threshold = J.value("threshold", 0.0344f);
    c.compress = J.value("compress", true);
    return c;
}

static bool has_item(const std::vector<std::string>& v, const char* k) {
    return std::find(v.begin(), v.end(), k) != v.end();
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

        if (a.cmd == "export") {
            if (a.cfg.empty()) {
                std::fprintf(stderr, "export 需要 --config FILE.json\n");
                return 1;
            }
            const ExportCfg c = load_export_cfg(a.cfg);
            const std::string out = a.out.empty() ? c.out : a.out;
            if (out.empty()) {
                std::fprintf(stderr, "配置里没有 \"out\"，也没给 --out\n");
                return 1;
            }
            const bool want_png = has_item(c.items, "png2d");
            const bool want_raw2d = has_item(c.items, "raw2d");
            const bool want_vol = has_item(c.items, "volume3d");
            const bool want_lab = has_item(c.items, "label3d");
            const std::string rdir = out + "/render";
            const std::string vdir = out + "/volume";
            if (want_png || want_raw2d) ensure_dir(rdir);
            if (want_vol || want_lab) ensure_dir(vdir);

            // time / phase 配对：个数相等则一一对应，其中一个只有 1 个则广播
            const size_t nt = c.times.size(), np = c.phases.size();
            if (nt > 1 && np > 1 && nt != np) {
                throw std::runtime_error(
                    "time 与 phase 个数不等（要么相等，要么其中一个只给 1 个）");
            }
            const size_t npair = std::max<size_t>({nt, np, 1});

            std::vector<int> ids = c.cams;
            if (ids.empty()) {
                for (int i = 0; i < pipe.n_cameras(); ++i) ids.push_back(i);
            }

            std::printf("export -> %s  items=[", out.c_str());
            for (size_t i = 0; i < c.items.size(); ++i) {
                std::printf("%s%s", i ? "," : "", c.items[i].c_str());
            }
            std::printf("]  %zu 个时刻 x %zu 个相机\n", npair, ids.size());

            size_t n_png = 0, n_bin = 0, n_vol = 0;
            for (size_t k = 0; k < npair; ++k) {
                const float t = nt ? c.times[std::min(k, nt - 1)] : -1.f;
                const float p = np ? c.phases[std::min(k, np - 1)] : -1.f;
                char tag[64];
                std::snprintf(tag, sizeof(tag), "t%.3f_p%.3f",
                              t >= 0.f ? t : pipe.eval_time(),
                              p >= 0.f ? p : pipe.eval_phase());

                if (want_png || want_raw2d) {
                    for (int id : ids) {
                        Pipeline::Image img = pipe.render(id, t, p);
                        char nm[512];
                        if (want_png) {
                            std::snprintf(nm, sizeof(nm),
                                          "%s/render_cam%04d_t%.3f_p%.3f.png",
                                          rdir.c_str(), id, img.time, img.phase);
                            if (!write_png_gray_f32(nm, img.gray.data(), img.h,
                                                    img.w)) {
                                std::fprintf(stderr, "写 %s 失败\n", nm);
                                return 2;
                            }
                            ++n_png;
                        }
                        if (want_raw2d) {
                            std::snprintf(nm, sizeof(nm),
                                          "%s/render_cam%04d_t%.3f_p%.3f.bin",
                                          rdir.c_str(), id, img.time, img.phase);
                            std::FILE* f = std::fopen(nm, "wb");
                            if (!f) {
                                std::fprintf(stderr, "写 %s 失败\n", nm);
                                return 2;
                            }
                            std::fwrite(img.gray.data(), sizeof(float),
                                        img.gray.size(), f);
                            std::fclose(f);
                            ++n_bin;
                        }
                    }
                    std::printf("  %s: %zu 张\n", tag, ids.size());
                }

                if (want_vol || want_lab) {
                    const float tv = t >= 0.f ? t : pipe.eval_time();
                    const float pv = p >= 0.f ? p : pipe.eval_phase();
                    const std::string ext = c.compress ? ".nii.gz" : ".nii";
                    Pipeline::Volume v = pipe.extract_volume(tv, pv);
                    if (want_vol) {
                        const std::string vp = vdir + "/density_" + tag + ext;
                        if (!write_nifti(vp, v.data.data(), v.shape, pipe.affine(),
                                          false)) {
                            std::fprintf(stderr, "写 %s 失败\n", vp.c_str());
                            return 2;
                        }
                        ++n_vol;
                    }
                    if (want_lab) {
                        std::vector<unsigned char> lab(v.data.size());
                        size_t npos = 0;
                        for (size_t i = 0; i < v.data.size(); ++i) {
                            lab[i] = v.data[i] > c.threshold ? 1 : 0;
                            npos += lab[i];
                        }
                        const std::string lp = vdir + "/label_" + tag + ext;
                        if (!write_nifti(lp, lab.data(), v.shape, pipe.affine(),
                                          true)) {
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
                        std::printf("  %s: 前景 %zu / %zu = %.2f%%  "
                                    "min=%.6f max=%.6f mean=%.6f\n",
                                    tag, npos, lab.size(),
                                    100.0 * (double)npos / (double)lab.size(), lo,
                                    hi, sum / (double)v.data.size());
                    }
                }
            }
            std::printf("完成: %zu png / %zu raw2d / %zu volume\n", n_png, n_bin,
                        n_vol);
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
                                  "%s/render_cam%04d_t%.3f_p%.3f.png", dir.c_str(), id,
                                  img.time, img.phase);
                    if (!write_png_gray_f32(name, img.gray.data(), img.h, img.w)) {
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
