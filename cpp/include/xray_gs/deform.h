// 形变场（hash-grid motion + 可选造影剂 flow），与 Python
// `xray_gs/core/deform.py::HashGridDeform` 的数学一致。
//
// 结构（t_phase_combined = false）：
//   x_emb  = HashGrid((xyz + 150) / 300)                  (N, 52)
//   t_emb  = [t, sin/cos(t f_k)]                          (N, 13)
//   p_emb  = [sin/cos(2*pi*g_k*frac(phase))]              (N, 8)
//   h_flow = skip_mlp(combine_mlp,       cat(x_emb, t_emb))    -> (N,128)
//   h_mov  = skip_mlp(combine_phase_mlp, cat(x_emb, p_emb))    -> (N,128)
//   d_xyz     = xyz_warp(h_mov)                                (N,3)   线性
//   d_scaling = a*tanh(scaling_warp(h_mov)) + b                (N,3)
//   axial     = tanh(axial_angle_warp(h_mov))                  (N,3)
//   d_density = sigmoid(density_warp(h_flow) + bias)  或 * 0.001
//
// 轴角->四元数必须在 **fp32** 下算（tcnn 输出为 fp16）。
#pragma once

#include <memory>
#include <vector>

#include <json/json.hpp>

#include "xray_gs/gpu.h"

namespace xgs {

/// 形变场输出（device 内存，float32）。
struct Deforms {
    GpuBuffer d_xyz;       // (N,3)
    GpuBuffer d_scaling;   // (N,3)
    GpuBuffer d_rotation;  // (N,4) wxyz
    GpuBuffer d_density;   // (N,1)
    int n = 0;
};

class Deform {
public:
    /// 从导出包构造：`model_json` 为 model.json 内容，`tensors_bin` 为 tensors.bin 全量。
    Deform(const nlohmann::json& model_json, const std::vector<float>& tensors_bin,
           int device = 0);
    ~Deform();

    Deform(const Deform&) = delete;
    Deform& operator=(const Deform&) = delete;

    /// 前向。`d_xyz` 为 device 上的 (n,3) 世界坐标（不会被修改）。
    Deforms forward(const float* d_xyz, int n, float t, float phase);

    int n_params_total() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace xgs
