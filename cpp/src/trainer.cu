// Step 10 实现：完整训练循环。
#include "xray_gs/trainer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "xray_gs/deform.h"
#include "xray_gs/depth_reg.h"
#include "xray_gs/densify.h"
#include "xray_gs/gaussians.h"
#include "xray_gs/gpu.h"
#include "xray_gs/loss.h"
#include "xray_gs/model.h"
#include "xray_gs/raster.h"

namespace xgs {
namespace {

constexpr int kThreads = 256;

/// d_density 的 ramp：加法分支 x *= a；乘法分支 x = 1 + (x-1)*a。
__global__ void ramp_kernel(float* __restrict__ x, int n, float a, int mult) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = mult ? (1.f + (x[i] - 1.f) * a) : (x[i] * a);
}

std::vector<float> read_f32(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("打不开 " + p);
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    if (!f) throw std::runtime_error(p + " 读取不足");
    return v;
}

bool file_exists(const std::string& p) {
    std::ifstream f(p);
    return (bool)f;
}

/// 没有 python 记录的 AST 噪声时自行生成（LCG + Box-Muller）。
float host_randn(unsigned long long& st) {
    auto u01 = [&]() {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        return (float)((st >> 11) * (1.0 / 9007199254740992.0));
    };
    const float u1 = std::fmax(u01(), 1e-7f);
    const float u2 = u01();
    return std::sqrt(-2.f * std::log(u1)) * std::cos(6.2831853f * u2);
}

std::vector<int> read_i32(const std::string& p, size_t n) {
    std::vector<int> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("打不开 " + p);
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
    if (!f) throw std::runtime_error(p + " 读取不足");
    return v;
}

}  // namespace

std::vector<TrainStepLog> run_training(const std::string& dir, int n_steps,
                                       bool verbose) {
    using Clock = std::chrono::steady_clock;
    const auto t_begin = Clock::now();

    TrainPackage pkg = load_train_package(dir);
    const int N = n_steps > 0 ? std::min(n_steps, pkg.n_steps) : pkg.n_steps;
    if (N <= 0) throw std::runtime_error("n_steps <= 0");

    const int n0 = pkg.n_gauss_init;
    const int H = pkg.height, W = pkg.width;
    const size_t npx = (size_t)H * W;

    std::printf("=== Step 10 训练 ===\n");
    std::printf("n_gauss_init=%d  steps=%d  %dx%d  flow=%d mult=%d\n", n0, N, W, H,
                (int)pkg.enable_flow, (int)pkg.flow_multiplicative);

    // ---- 数据 ----
    auto h_means = read_f32(dir + "/init_means.bin", (size_t)n0 * 3);
    auto h_scales = read_f32(dir + "/init_scales.bin", (size_t)n0 * 3);
    auto h_rots = read_f32(dir + "/init_rotations.bin", (size_t)n0 * 4);
    auto h_dens = read_f32(dir + "/init_density.bin", (size_t)n0);
    auto order = read_i32(dir + "/order.bin", (size_t)N);
    const int ncam_gt = pkg.n_train_cams > 0 ? pkg.n_train_cams
                                            : (int)pkg.cameras.size();
    auto gt_cams = read_f32(dir + "/gt_cams.bin", (size_t)ncam_gt * npx);
    // depth_conc 的每步采样下标（python 侧预生成，逐位回放）
    // AST 的时间抖动标量（python 侧记录的 randn，逐位回放）
    std::vector<float> ast_noise;
    if (pkg.use_ast) {
        if (file_exists(dir + "/ast_noise.bin")) {
            ast_noise = read_f32(dir + "/ast_noise.bin", (size_t)N);
            std::printf("AST: 使用 python 记录的抖动标量, L=%d\n",
                        pkg.train_set_length);
        } else {
            std::printf("AST: 无记录文件，自行生成, L=%d\n", pkg.train_set_length);
        }
    }
    std::vector<int> perms;
    const int dm = std::min(pkg.depth_conc_sample, n0);
    if (pkg.w_depth_conc > 0.f && dm > 0) {
        if (file_exists(dir + "/depth_perms.bin")) {
            perms = read_i32(dir + "/depth_perms.bin", (size_t)N * (size_t)dm);
        } else {
            std::printf("depth_conc: 无记录文件，每步自行采样\n");
        }
    }
    std::vector<int> perm_buf((size_t)std::max(dm, 1));
    std::printf("depth: w_scale=%.3f w_conc=%.3f tau=%.3f sample=%d k=%d\n",
                pkg.w_depth_scale, pkg.w_depth_conc, pkg.depth_scale_tau, dm,
                pkg.depth_conc_k);

    // ---- 形变场（权重来自 model.json / tensors.bin）----
    std::ifstream mf(dir + "/model.json");
    if (!mf) throw std::runtime_error("训练包需要 model.json（形变场权重）");
    std::string json_text((std::istreambuf_iterator<char>(mf)),
                          std::istreambuf_iterator<char>());
    std::ifstream bf(dir + "/tensors.bin", std::ios::binary | std::ios::ate);
    if (!bf) throw std::runtime_error("训练包需要 tensors.bin");
    const std::streamsize nb = bf.tellg();
    bf.seekg(0);
    std::vector<float> tbin((size_t)nb / 4);
    bf.read(reinterpret_cast<char*>(tbin.data()), nb);

    Deform deform(json_text, tbin, 0);
    deform.set_training(true);
    if (!pkg.freeze.empty()) {
        std::string joined;
        for (const auto& f : pkg.freeze) joined += (joined.empty() ? "" : ",") + f;
        std::printf("freeze: [%s]  gaussians_frozen=%d\n", joined.c_str(),
                    (int)pkg.gaussians_frozen);
        deform.freeze_by_names(pkg.freeze);
    }

    // ---- 高斯 ----
    GaussianStore st;
    st.init(n0, h_means.data(), h_scales.data(), h_rots.data(), h_dens.data());

    // ---- densify ----
    DensityController dens(pkg.densify);
    dens.setup(st.n, pkg.camera_extent, pkg.prune_extent);

    // ---- GT 缓冲 ----
    GpuBuffer d_gt(npx);

    const float spatial = pkg.spatial_lr_scale > 0 ? pkg.spatial_lr_scale
                                                   : pkg.camera_extent;
    const float means_lr_final = pkg.means_lr_final * spatial;
    const float k_final = pkg.deform_lr_final_factor;
    const float warm = (float)pkg.warm_up;
    const float def_max_steps = 40000.f;

    // 训练前在 camera0 的形变输出（设 XGS_DUMP_DIR 才落盘）
    if (const char* dd = std::getenv("XGS_DUMP_DIR")) {
        const std::string dump_dir = dd;
        const Camera& c0 = pkg.cameras.at(0);
        Deforms d0 = deform.forward(st.means.data(), st.n, (float)c0.time,
                                    (float)c0.phase);
        std::vector<float> h((size_t)st.n * 3);
        d0.d_xyz.download(h.data(), h.size());
        std::ofstream f(dump_dir + "/pre_d_xyz.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(h.data()),
                (std::streamsize)(h.size() * 4));
        std::printf("camera0: t=%.6f p=%.6f\n", (float)c0.time, (float)c0.phase);
    }

    std::vector<TrainStepLog> log;
    log.reserve((size_t)N);

    // 计时：setup（读包 + 上传）与 step 循环分开；前 kWarm 步单独算，
    // 便于和 python 侧口径一致（排除各种惰性初始化）。
    const int kWarm = std::min(10, N);
    const auto t_loop0 = Clock::now();
    auto secs = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    const double setup_s = secs(t_begin, t_loop0);
    double warm_s = 0.0;

    for (int step = 1; step <= N; ++step) {
        const Camera& cam = pkg.cameras.at((size_t)order[(size_t)step - 1]);
        const int n = st.n;

        // 1) AST 自适应时间抖动（python：time/phase 都加同一个标量噪声）
        static unsigned long long rng_state = 0x243F6A8885A308D3ull;
        float t_q = (float)cam.time, p_q = (float)cam.phase;
        if (pkg.use_ast && (size_t)(step - 1) < ast_noise.size()) {
            const float frac = std::min(1.f, (float)step / pkg.smooth_term_max_steps);
            const float lin = 0.1f * (1.f - frac) + 1e-15f * frac;
            const int L = pkg.train_set_length > 0 ? pkg.train_set_length : 1;
            const float interval = 1.f / (float)((step % L) + 1);
            const float rnd = (!ast_noise.empty() &&
                              (size_t)(step - 1) < ast_noise.size())
                                  ? ast_noise[(size_t)(step - 1)]
                                  : host_randn(rng_state);
            const float noise = rnd * interval * lin;
            t_q += noise;
            p_q += noise;
            const float ast_noise_val = noise;
            if (std::getenv("XGS_TRACE") && step <= 4) {
                std::printf("    [ast] step=%d noise=%.10f t=%.8f p=%.8f\n", step,
                            ast_noise_val, t_q, p_q);
            }
        }

        // 2) 形变 + 密度 ramp
        Deforms d = deform.forward(st.means.data(), n, t_q, p_q);
        // python 里 ramp 是一个 autograd 节点，反向要乘 alpha，不能只改前向
        const float alpha =
            pkg.ramp_steps <= 0
                ? 1.f
                : std::max(0.f, std::min(1.f, (float)(step - pkg.warm_up) /
                                                   (float)pkg.ramp_steps));
        if (alpha != 1.f) {
            ramp_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(
                d.d_density.data(), n, alpha, pkg.flow_multiplicative ? 1 : 0);
            XGS_CUDA_CHECK(cudaGetLastError());
        }

        // 2) apply_deform —— 输入必须是**激活后**的 scale/rotation/density
        GpuBuffer nm((size_t)n * 3), ns((size_t)n * 3), nr((size_t)n * 4),
            nd((size_t)n);
        GpuBuffer act_s = st.activated_scales();
        GpuBuffer act_r = st.normalized_rotations();
        GpuBuffer act_d = st.activated_density();
        ApplyDeformArgs ad{};
        ad.means = st.means.data();
        ad.scales = act_s.data();
        ad.rotations = act_r.data();
        ad.density = act_d.data();
        ad.d_xyz = d.d_xyz.data();
        ad.d_scaling = d.d_scaling.data();
        ad.d_rotation = d.d_rotation.data();
        ad.d_density = d.d_density.data();
        ad.n = n;
        ad.flow_multiplicative = pkg.flow_multiplicative;
        apply_deform(ad, nm.data(), ns.data(), nr.data(), nd.data());

        // 3) 渲染（缓存反向中间量）
        float w2c[16], proj[16];
        for (int i = 0; i < 16; ++i) {
            w2c[i] = (float)cam.world_to_camera[i];
            proj[i] = (float)cam.full_projection[i];
        }
        RenderArgs ra{};
        ra.n = n;
        ra.means = nm.data();
        ra.scales = ns.data();
        ra.rotations = nr.data();
        ra.intensity = nd.data();
        ra.world_to_camera = w2c;
        ra.full_projection = proj;
        ra.tan_fovx = (float)std::tan(cam.fov_x() * 0.5);
        ra.tan_fovy = (float)std::tan(cam.fov_y() * 0.5);
        ra.height = H;
        ra.width = W;
        ra.mode = 1;

        RenderCache cache;
        GpuBuffer log_i = render_log_i_cached(ra, cache);

        // 4) 损失
        // order[step-1] 是数据集下标 = GT 表下标
        const int gt_idx = order[(size_t)step - 1];
        d_gt.upload(gt_cams.data() + (size_t)gt_idx * npx, npx);
        ImageLossArgs la{};
        la.log_i = log_i.data();
        la.gt = d_gt.data();
        la.height = H;
        la.width = W;
        la.w_gray = pkg.w_gray;
        la.w_ssim = pkg.w_ssim;
        la.diff_loss = pkg.diff_is_l2 ? 1 : 0;
        ImageLossResult lr = image_loss(la);

        // 5) 反向
        RenderGrads rg = render_log_i_backward(ra, cache, lr.d_log_i.data());

        ApplyDeformBwdArgs ba{};
        ba.means = st.means.data();
        ba.scales = act_s.data();
        ba.rotations = act_r.data();
        ba.density = act_d.data();
        ba.d_scaling = d.d_scaling.data();
        ba.d_rotation = d.d_rotation.data();
        ba.d_density = d.d_density.data();
        ba.g_new_means = rg.d_means.data();
        ba.g_new_scales = rg.d_scales.data();
        ba.g_new_rotations = rg.d_rotations.data();
        ba.g_new_density = rg.d_density.data();
        ba.n = n;
        ba.flow_multiplicative = pkg.flow_multiplicative;
        ApplyDeformGrads ag = apply_deform_backward(ba);

        // 渲染路径的梯度（激活空间）。高斯冻结时不写、也不算深度正则的梯度。
        if (!pkg.gaussians_frozen) {
            st.set_grads(ag.d_means.data(), ag.d_scales.data(),
                         ag.d_rotations.data(), ag.d_density.data());
        }

        // 沿射线深度正则（同样是激活空间，累加到同一组梯度缓冲）
        float depth_ls = 0.f, depth_lc = 0.f;
        // 高斯冻结时仍然要算 loss 值（python 的 compute_loss 照常算），只是不写梯度
        const bool want_grad = !pkg.gaussians_frozen;
        if (pkg.w_depth_scale > 0.f) {
            DepthScaleArgs dsa{};
            // 和 python 一致：depth 正则吃的是**激活后**的 scale/rotation/density
            dsa.means = st.means.data();
            dsa.scales = act_s.data();
            dsa.rotations = act_r.data();
            dsa.density = act_d.data();
            for (int c = 0; c < 3; ++c) dsa.campos[c] = (float)cam.camera_center[c];
            dsa.tau = pkg.depth_scale_tau;
            dsa.weight = pkg.w_depth_scale;
            dsa.n = st.n;
            depth_ls = depth_scale_loss_backward(
                dsa, want_grad ? st.g_means.data() : nullptr,
                want_grad ? st.g_scales.data() : nullptr,
                want_grad ? st.g_rotations.data() : nullptr,
                want_grad ? st.g_density.data() : nullptr);
        }
        if (pkg.w_depth_conc > 0.f) {
            const float ramp = pkg.depth_conc_ramp_steps > 0
                                   ? std::min(1.f, (float)step /
                                                       (float)pkg.depth_conc_ramp_steps)
                                   : 1.f;
            float R9[9], T3[3];
            for (int i = 0; i < 9; ++i) R9[i] = (float)cam.R[i];
            for (int i = 0; i < 3; ++i) T3[i] = (float)cam.T[i];
            DepthConcArgs dca{};
            dca.means = st.means.data();
            dca.density = act_d.data();
            dca.R9 = R9;
            dca.T3 = T3;
            if (!perms.empty()) {
                dca.perm = perms.data() + (size_t)(step - 1) * (size_t)dm;
                dca.m = std::min(dm, st.n);
            } else {
                const int mm = std::min(pkg.depth_conc_sample, st.n);
                make_perm(st.n, mm, perm_buf.data());
                dca.perm = perm_buf.data();
                dca.m = mm;
            }
            dca.k = pkg.depth_conc_k;
            dca.clamp = pkg.depth_conc_clamp;
            dca.ramp = ramp;
            dca.weight = pkg.w_depth_conc;
            dca.n = st.n;
            depth_lc = depth_conc_loss_backward(
                dca, want_grad ? st.g_means.data() : nullptr);
        }

        // 所有激活空间的梯度都累加完，再统一链式回传到 raw
        if (!pkg.gaussians_frozen) st.chain_activation_backward();

        // 没有 flow 时 python 的 `d_density` 是 torch.full(常量)，不参与计算图，
        // 因此梯度完全不回传到形变场。这里必须把它清零，否则会污染共享的
        // embed_fn（实测会让 d_xyz 的一步更新偏差 2.5 倍）。
        if (!pkg.enable_flow) {
            XGS_CUDA_CHECK(cudaMemsetAsync(ag.d_d_density.data(), 0,
                                           (size_t)n * sizeof(float)));
        }
        // ramp 的反向：dL/d(d_density_before) = alpha * dL/d(d_density_after)
        if (alpha != 1.f) {
            ramp_kernel<<<(n + kThreads - 1) / kThreads, kThreads>>>(
                ag.d_d_density.data(), n, alpha, /*mult=*/0);
            XGS_CUDA_CHECK(cudaGetLastError());
        }

        deform.zero_grad();
        deform.backward(ag.d_d_xyz.data(), ag.d_d_scaling.data(),
                        ag.d_d_rotation.data(), ag.d_d_density.data(), n);

        if (const char* dp = std::getenv("XGS_DUMP_GRAD")) {
            auto dumpv = [&](const char* nm, GpuBuffer& b) {
                std::vector<float> h(b.size());
                b.download(h.data(), h.size());
                std::ofstream f(std::string(dp) + nm, std::ios::binary);
                f.write(reinterpret_cast<const char*>(h.data()),
                        (std::streamsize)(h.size() * 4));
            };
            dumpv("_dxyz.bin", ag.d_d_xyz);
            dumpv("_dscaling.bin", ag.d_d_scaling);
            dumpv("_gmean.bin", rg.d_means);
            dumpv("_dlogi.bin", lr.d_log_i);
            deform.dump_grads(std::string(dp) + "__");
            std::exit(0);
        }

        // 6) densify（python 在 opt.step 之前）
        //    高斯冻结时默认关闭（除非 freeze 里显式写了 densify.enable）
        bool densify_on = pkg.densify.enable;
        if (pkg.gaussians_frozen) {
            densify_on = false;
            for (const auto& f : pkg.freeze) {
                if (f == "densify.enable") densify_on = true;
            }
        }
        if (densify_on) {
            dens.update_states(rg.d_pos2d.data(), cache.radii.data(), st.n);
            dens.after_backward(st, step, N, /*d_density_mean=*/nullptr, 0,
                                /*d_unit_noise=*/nullptr, /*out_plan=*/nullptr);
        }

        // 7) Adam
        {
            const float s = std::min((float)step / (float)N, 1.f);
            // python 的 LambdaLR 在第 1 步用的是 last_epoch=0 -> s=(step-1)/max_steps
            const float sl = std::min((float)(step - 1) / (float)N, 1.f);
            (void)s;
            const float lr_means = std::exp(std::log(pkg.means_lr_init) * (1.f - sl) +
                                            std::log(means_lr_final) * sl);
            if (!pkg.gaussians_frozen) {
                st.adam_step(lr_means, pkg.scales_lr, pkg.rotations_lr,
                             pkg.density_lr);
            }

            const float frac = std::min((float)(step - 1 - warm) / (def_max_steps - warm),
                                        1.f);
            const float lr_def = pkg.deform_lr * std::pow(k_final, frac);
            deform.adam_step(lr_def, 0.9f, 0.999f, pkg.deform_eps, step);
        }

        TrainStepLog e;
        // 与 python 的 total 一致：图像损失 + 两项深度正则
        e.loss = lr.loss + depth_ls + depth_lc;
        e.gray = lr.gray;
        e.ssim = lr.ssim_metric;
        e.n_gauss = st.n;
        log.push_back(e);
        const bool near_densify =
            std::getenv("XGS_TRACE") && step >= 596 && step <= 615;
        if (near_densify) {
            auto amax = [](GpuBuffer& b) {
                if (!b.size()) return 0.f;
                std::vector<float> h(b.size());
                b.download(h.data(), h.size());
                float m = 0.f;
                for (float x : h) {
                    if (std::isnan(x)) return 3.4e38f;
                    m = std::fmax(m, std::fabs(x));
                }
                return m;
            };
            std::printf("    [trace] step=%d gray=%.6g dls=%.4g dlc=%.4g n=%d "
                        "|max means|=%.4g |g_means|=%.4g |max scales|=%.4g\n",
                        step, lr.gray, depth_ls, depth_lc, st.n,
                        amax(st.means), amax(st.g_means), amax(st.scales));
            std::fflush(stdout);
        }
        if (verbose && (step % 100 == 0 || step <= 5)) {
            std::printf("  [%d] loss=%.6f gray=%.6f ssim=%.6f n_gauss=%d\n", step,
                        e.loss, e.gray, e.ssim, e.n_gauss);
            std::fflush(stdout);
        }
        if (step == kWarm) warm_s = secs(t_loop0, Clock::now());
    }

    {
        const auto t_loop1 = Clock::now();
        const double loop_s = secs(t_loop0, t_loop1);
        const int n_steady = N - kWarm;
        std::printf("耗时: setup %.2f s | 训练 %.2f s = %.2f ms/step"
                    " (steps=%d)\n",
                    setup_s, loop_s, 1000.0 * loop_s / (double)N, N);
        if (n_steady > 0) {
            std::printf("      前 %d 步 %.2f ms/step | 稳态 %d 步 %.2f ms/step\n",
                        kWarm, 1000.0 * warm_s / (double)kWarm, n_steady,
                        1000.0 * (loop_s - warm_s) / (double)n_steady);
        }
        std::fflush(stdout);
    }
    // 落盘「训练后形变场」的某个相机输出（设 XGS_DUMP_DIR 才落盘）
    if (const char* dd = std::getenv("XGS_DUMP_DIR")) {
        const std::string dump_dir = dd;
        const Camera& c0 = pkg.cameras.at(0);
        Deforms d0 = deform.forward(st.means.data(), st.n, (float)c0.time,
                                    (float)c0.phase);
        auto dumpd = [&](const char* nm, GpuBuffer& b) {
            std::vector<float> h(b.size());
            b.download(h.data(), h.size());
            std::ofstream f(dir + "/" + nm, std::ios::binary);
            f.write(reinterpret_cast<const char*>(h.data()),
                    (std::streamsize)(h.size() * 4));
        };
        dumpd("out_d_xyz.bin", d0.d_xyz);
        dumpd("out_d_scaling.bin", d0.d_scaling);
        dumpd("out_d_rotation.bin", d0.d_rotation);
        dumpd("out_d_density.bin", d0.d_density);
    }

    if (const char* dd = std::getenv("XGS_DUMP_DIR")) {
        const std::string dump_dir = dd;
        std::vector<float> h;
        auto dump = [&](const char* nm, GpuBuffer& b) {
            h.resize(b.size());
            b.download(h.data(), h.size());
            std::ofstream f(dir + "/" + nm, std::ios::binary);
            f.write(reinterpret_cast<const char*>(h.data()),
                    (std::streamsize)(h.size() * 4));
        };
        dump("out_means.bin", st.means);
        dump("out_scales.bin", st.scales);
        dump("out_rotations.bin", st.rotations);
        dump("out_density.bin", st.density);
        dump("out_m_means.bin", st.m_means);
        dump("out_v_means.bin", st.v_means);
        dump("out_g_means.bin", st.g_means);
    }

    // ---- 导出训练后的模型包（可直接给 info/extract/render 用）----
    {
        namespace fs = std::filesystem;
        const std::string out_dir = dir + "/trained";
        std::error_code ec;
        fs::create_directories(out_dir, ec);
        auto dl = [](const GpuBuffer& b) {
            std::vector<float> h(b.size());
            b.download(h.data(), h.size());
            return h;
        };
        std::unordered_map<std::string, std::vector<float>> ov;
        // 导出格式存的是**激活后**的量（log-scales / 归一化四元数 / softplus 密度）
        GpuBuffer act_dens = st.activated_density();
        GpuBuffer act_scl = st.activated_scales();
        GpuBuffer act_rot = st.normalized_rotations();
        ov["gaussians.means"] = dl(st.means);
        ov["gaussians.density"] = dl(act_dens);
        ov["gaussians.scales"] = dl(act_scl);
        ov["gaussians.rotations"] = dl(act_rot);
        for (const auto& nm : tensor_names(json_text)) {
            if (ov.count(nm)) continue;
            const float* master = nullptr;
            const size_t cnt = deform.param_grad(nm, nullptr, &master);
            if (!cnt || !master) continue;
            std::vector<float> h(cnt);
            cudaMemcpy(h.data(), master, cnt * sizeof(float),
                       cudaMemcpyDeviceToHost);
            ov[nm] = std::move(h);
        }
        save_model(out_dir, json_text, tbin, st.n, ov);
        std::printf("训练结果已导出: %s  (n_gauss=%d)\n", out_dir.c_str(), st.n);
        std::fflush(stdout);
    }

    // 落盘逐步日志，便于和 py_loss.bin 对齐
    {
        std::vector<float> flat((size_t)N * 3);
        for (int i = 0; i < N; ++i) {
            flat[(size_t)i * 3 + 0] = log[(size_t)i].loss;
            flat[(size_t)i * 3 + 1] = log[(size_t)i].gray;
            flat[(size_t)i * 3 + 2] = log[(size_t)i].ssim;   // 注意：SSIM 原值
        }
        std::ofstream f(dir + "/cpp_loss.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(flat.data()),
                (std::streamsize)(flat.size() * 4));
    }
    return log;
}

}  // namespace xgs
