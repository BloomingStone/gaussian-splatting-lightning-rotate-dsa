// 沿射线深度正则（对应 python `xray_gs/losses/image_loss.py::_depth_regularizers`）。
//
// 两项：
//   depth_scale : 高斯沿视线方向的投影尺度不能太大
//       v = normalize(means - campos); Rtv = R^T v
//       sigma_depth = |scales * Rtv|;  loss = mean(density * relu(sigma - tau))
//   depth_conc  : 屏幕空间近邻的深度要接近（把密度压到同一层）
//       xy = p_cam[:, :2] / p_cam[:, 2]; 取 m 个采样点，找 2D 最近 k 个，惩罚 dz
//
// 梯度约定：输出都是**对激活后参数**的梯度（scale=softplus 后、rot=归一化后、
// density=MU_WATER*softplus 后），调用方随后用
// `GaussianStore::chain_activation_backward` 统一链式回传到 raw。
#pragma once

#include <cuda_runtime.h>

namespace xgs {

struct DepthScaleArgs {
    const float* means = nullptr;        ///< (n,3) 世界坐标（raw means，无激活）
    const float* scales = nullptr;       ///< (n,3) 已激活
    const float* rotations = nullptr;    ///< (n,4) wxyz 已归一化
    const float* density = nullptr;      ///< (n)   已激活
    float campos[3] = {0.f, 0.f, 0.f};   ///< 相机中心（世界坐标）
    float tau = 1.054f;
    float weight = 1.f;   ///< 损失权重（w_depth_scale），loss 与梯度一起乘
    int n = 0;
};

/// 返回 loss 值（host），梯度**累加**到给的四个缓冲（可为 nullptr = 不要）。
float depth_scale_loss_backward(const DepthScaleArgs& a, float* g_means,
                                float* g_scales, float* g_rotations,
                                float* g_density, cudaStream_t stream = nullptr,
                                float* sigma_out = nullptr);

struct DepthConcArgs {
    const float* means = nullptr;      ///< (n,3)
    const float* density = nullptr;    ///< (n) 已激活
    /// world→camera 的旋转（3x3 行主序）与平移。
    /// 直接用 Camera.R / Camera.T，避免 16 元素矩阵的转置存储歧义。
    const float* R9 = nullptr;
    const float* T3 = nullptr;
    /// host 端采样下标，长度 m（对应 python `randperm(n)[:m]`）
    const int* perm = nullptr;
    int m = 0;
    int k = 4;
    float clamp = 5.0f;
    float ramp = 1.0f;   ///< min(1, step/ramp_steps)
    float weight = 1.f;  ///< 损失权重（w_depth_conc）
    int n = 0;
};

/// 返回 loss 值（host），梯度只对 means 累加（python 里 target 与 weight 都 detach）。
float depth_conc_loss_backward(const DepthConcArgs& a, float* g_means,
                               cudaStream_t stream = nullptr);

/// 把 `randperm(n)[:m]` 的采样下标生成到 host（确定性：按 12345 的 xorshift）。
void make_perm(int n, int m, int* out);

}  // namespace xgs
