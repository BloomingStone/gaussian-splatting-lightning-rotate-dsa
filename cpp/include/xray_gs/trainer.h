// Step 10：完整训练流程（对应 python `Trainer._train_step` / `fit`）。
//
// 与 python 逐项对齐的部分：
//   deform(time,phase) → 密度 ramp → apply_deform → 渲染 → gray+SSIM 损失
//   → 光栅化反向 → apply_deform 反向 → 形变场反向 → densify → Adam
//
// 暂时**没有**实现（stage1 配置下权重为 0，或对拍时已关闭）：
//   - depth 正则 (w_depth_conc / w_depth_scale)
//   - flow gate / flow 空间·时间平滑（enable_flow=False 时全为 0）
//   - 自适应时间抖动 AST（对拍时 enable_ast=False）
#pragma once

#include <string>
#include <vector>

#include "xray_gs/camera.h"
#include "xray_gs/densify.h"

namespace xgs {

/// 可训练包（由 cpp/tools/py_step10_train_pkg.py 导出）。
struct TrainPackage {
    int n_steps = 0;
    int n_gauss_init = 0;
    int width = 0, height = 0;
    int n_train_cams = 0;   ///< GT 按相机存，共多少张
    bool flow_multiplicative = false;
    bool enable_flow = false;
    float camera_extent = 1.f;
    float prune_extent = 1.f;
    float smooth_term_max_steps = 0.f;
    int ramp_steps = 2000;
    int train_set_length = 1;   ///< AST 的 interval = 1/((step % L)+1)
    int warm_up = -1;
    bool use_ast = false;
    /// 冻结前缀（如 ["gaussians", "deform.motion"]）
    std::vector<std::string> freeze;
    /// "gaussians" 在 freeze 里 → 不建高斯优化器、不 densify
    bool gaussians_frozen = false;

    // 损失
    float w_gray = 1.f, w_ssim = 1.f;
    bool diff_is_l2 = false;
    float w_d_density = 0.f;

    // 沿射线深度正则
    float w_depth_conc = 0.f, w_depth_scale = 0.f;
    float depth_scale_tau = 2.f;
    int depth_conc_sample = 1024, depth_conc_k = 4;
    float depth_conc_clamp = 5.f;
    int depth_conc_ramp_steps = 2000;

    // 高斯优化器
    float means_lr_init = 1e-5f, means_lr_final = 1.6e-6f;
    float density_lr = 0.02f, scales_lr = 0.005f, rotations_lr = 0.001f;
    float spatial_lr_scale = -1.f;

    // 形变优化器
    float deform_lr = 1e-3f, deform_flow_lr = -1.f;
    float deform_lr_final_factor = 0.002f, deform_eps = 1e-8f;

    DensifyConfig densify;
    std::vector<Camera> cameras;
};

/// 读 `<dir>/train.json`。
TrainPackage load_train_package(const std::string& dir);

struct TrainStepLog {
    float loss = 0.f, gray = 0.f, ssim = 0.f;
    int n_gauss = 0;
};

/// 跑训练。返回每步日志（长度 = 实际执行的步数）。
///
/// @param n_steps <= 0 时用包里的 n_steps
std::vector<TrainStepLog> run_training(const std::string& dir, int n_steps,
                                       bool verbose);

}  // namespace xgs
