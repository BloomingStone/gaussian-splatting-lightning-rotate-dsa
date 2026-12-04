// train.json 解析（放 .cpp，避免 nlohmann 进 nvcc 的编译单元）。
#include "xray_gs/trainer.h"

#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace xgs {

TrainPackage load_train_package(const std::string& dir) {
    std::ifstream f(dir + "/train.json");
    if (!f) throw std::runtime_error("打不开 " + dir + "/train.json");
    nlohmann::json J;
    f >> J;

    TrainPackage p;
    p.n_steps = J.at("n_steps").get<int>();
    p.n_gauss_init = J.at("n_gauss_init").get<int>();
    p.width = J.at("width").get<int>();
    p.height = J.at("height").get<int>();
    if (J.contains("n_train_cams")) {
        p.n_train_cams = J.at("n_train_cams").get<int>();
    }
    p.flow_multiplicative = J.at("flow_multiplicative").get<bool>();
    p.enable_flow = J.at("enable_flow").get<bool>();
    p.camera_extent = J.at("camera_extent").get<float>();
    p.prune_extent = J.at("prune_extent").get<float>();
    p.smooth_term_max_steps = J.at("smooth_term_max_steps").get<float>();
    p.ramp_steps = J.at("ramp_steps").get<int>();
    if (J.contains("train_set_length")) {
        p.train_set_length = J.at("train_set_length").get<int>();
    }
    p.warm_up = J.at("warm_up").get<int>();
    p.use_ast = J.at("use_ast").get<bool>();
    if (J.contains("freeze")) {
        for (const auto& f : J.at("freeze")) p.freeze.push_back(f.get<std::string>());
    }
    // 与 python _is_frozen(freeze, "gaussians") 一致
    for (const auto& f : p.freeze) {
        if (f == "gaussians" || f.rfind("gaussians.", 0) == 0) p.gaussians_frozen = true;
    }

    const auto& L = J.at("loss");
    p.w_gray = L.at("w_gray").get<float>();
    p.w_ssim = L.at("w_ssim").get<float>();
    p.diff_is_l2 = L.at("rgb_diff_loss").get<std::string>() == "l2";
    p.w_d_density = L.at("w_d_density").get<float>();

    if (J.contains("depth")) {
        const auto& Dp = J.at("depth");
        p.w_depth_conc = Dp.at("w_conc").get<float>();
        p.w_depth_scale = Dp.at("w_scale").get<float>();
        p.depth_scale_tau = Dp.at("scale_tau").get<float>();
        p.depth_conc_sample = Dp.at("conc_sample").get<int>();
        p.depth_conc_k = Dp.at("conc_k").get<int>();
        p.depth_conc_clamp = Dp.at("conc_clamp").get<float>();
        p.depth_conc_ramp_steps = Dp.at("conc_ramp_steps").get<int>();
    }

    const auto& G = J.at("gaussian_opt");
    p.means_lr_init = G.at("means_lr_init").get<float>();
    p.means_lr_final = G.at("means_lr_final").get<float>();
    p.density_lr = G.at("density_lr").get<float>();
    p.scales_lr = G.at("scales_lr").get<float>();
    p.rotations_lr = G.at("rotations_lr").get<float>();
    p.spatial_lr_scale = G.at("spatial_lr_scale").get<float>();

    const auto& D = J.at("deform_opt");
    p.deform_lr = D.at("lr").get<float>();
    p.deform_flow_lr = D.contains("flow_lr") && !D.at("flow_lr").is_null()
                           ? D.at("flow_lr").get<float>()
                           : -1.f;
    p.deform_lr_final_factor = D.at("lr_final_factor").get<float>();
    p.deform_eps = D.at("eps").get<float>();

    const auto& d = J.at("densify");
    p.densify.enable = d.at("enable").get<bool>();
    p.densify.interval = d.at("interval").get<int>();
    p.densify.densify_from_iter = d.at("densify_from_iter").get<int>();
    p.densify.densify_until_frac = d.at("densify_until_frac").get<float>();
    p.densify.grad_percentile = d.at("grad_percentile").get<float>();
    p.densify.cull_density_threshold = d.at("cull_density_threshold").get<float>();
    p.densify.percent_dense = d.at("percent_dense").get<float>();
    p.densify.max_n_gaussians = d.at("max_n_gaussians").get<float>();
    p.densify.enable_reset = d.at("enable_reset").get<bool>();
    p.densify.reset_interval = d.at("reset_interval").get<int>();
    p.densify.reset_density_min = d.at("reset_density_min").get<float>();
    p.densify.reset_density_scale = d.at("reset_density_scale").get<float>();

    for (const auto& c : J.at("cameras")) p.cameras.push_back(Camera::from_json(c));
    return p;
}

}  // namespace xgs
