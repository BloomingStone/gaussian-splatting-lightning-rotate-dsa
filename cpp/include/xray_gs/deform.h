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
#include <string>
#include <vector>

#include "xray_gs/gpu.h"

namespace xgs {

/// 形变场反向输出：dL/d(xyz 输入)。
struct DeformGrads {
    GpuBuffer d_input;   // (N,3)
    int n = 0;
};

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
    /// 从导出包构造：`model_json` 为 model.json 的**原始文本**，`tensors_bin`
    /// 为 tensors.bin 全量。
    ///
    /// 注意：这里刻意用 std::string 而非 nlohmann::json —— tcnn 自带的 json 是
    /// v3.10，本工程用的是 v3.11.3，两者的 ABI inline namespace 不同，
    /// 让 json 类型出现在公开头里会直接导致链接期符号不匹配。
    Deform(const std::string& model_json, const std::vector<float>& tensors_bin,
           int device = 0);
    ~Deform();

    Deform(const Deform&) = delete;
    Deform& operator=(const Deform&) = delete;

    /// 前向。`d_xyz` 为 device 上的 (n,3) 世界坐标（不会被修改）。
    Deforms forward(const float* d_xyz, int n, float t, float phase);

    /// 反向：给定四个输出的梯度，返回 dL/d(xyz 输入)，并把参数梯度写进各模块。
    /// 必须在同一次 forward（training 模式）之后调用，且 n 需与之一致。
    DeformGrads backward(const float* g_dxyz, const float* g_dscaling,
                         const float* g_drot, const float* g_ddens, int n);

    /// 按前缀冻结参数（对应 python `HashGridDeform.freeze_by_names`）。
    ///
    /// ``"deform.motion"`` → 冻结**非** flow 分支；``"deform.flow"`` → 冻结 flow 分支。
    /// flow 分支的前缀与 python `FLOW_PARAM_PREFIXES` 一致：
    /// ``embed_t_fn.`` / ``combine_mlp.`` / ``density_warp.``。
    void freeze_by_names(const std::vector<std::string>& prefixes);

    /// 训练模式：forward 会保存反向所需的 Context / 中间量。
    void set_training(bool on);

    /// 梯度清零（tcnn 精度 + fp32 两份）。
    void zero_grad();

    /// fp32 master → tcnn 参数（fp16 时做转换）。
    void sync_inference_params();

    /// 一次 Adam 更新（step 从 1 开始），完成后自动同步到 tcnn 参数。
    void adam_step(float lr, float beta1, float beta2, float eps, int step);

    /// 把每个模块的 fp32 梯度落盘为 `<prefix><name>.bin`（调试用）。
    void dump_grads(const std::string& prefix) const;

    /// 按 tensors_bin 张量名取 fp32 梯度/参数指针；返回元素数，找不到返回 0。
    size_t param_grad(const std::string& name, const float** grad,
                      const float** master);

private:
    /// 实际计算；要求 n 是 tcnn 的 batch 粒度（256）整数倍。
    Deforms forward_impl(const float* d_xyz, int n, float t, float phase);
    DeformGrads backward_impl(const float* g_dxyz, const float* g_dscaling,
                              const float* g_drot, const float* g_ddens, int n);
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    int n_params_total() const;
};

}  // namespace xgs
