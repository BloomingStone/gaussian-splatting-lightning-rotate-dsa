// Step 7：图像重建损失（L1/L2 + SSIM）及其反向。
//
// 与 python `xray_gs/losses/image_loss.py` 一致：
//   pred_gray = exp(-clamp(log_i, 1e-3, 14.0))
//   loss = w_gray * L1(pred, gt) + w_ssim * (1 - ssim(pred, gt))
//   ssim 用 11x11 高斯窗（sigma=1.5，归一化），conv2d padding=5，C1=1e-4, C2=9e-4
#pragma once

#include <cuda_runtime.h>

#include "xray_gs/gpu.h"

namespace xgs {

struct ImageLossArgs {
    const float *log_i = nullptr;   ///< (H*W) 渲染的 log(I0/I)
    const float *gt = nullptr;      ///< (H*W) 目标灰度图，[0,1]
    int height = 0, width = 0;
    float w_gray = 1.0f;
    float w_ssim = 1.0f;
    /// 0 = L1, 1 = L2
    int diff_loss = 0;
};

struct ImageLossResult {
    float loss = 0.f;        ///< 标量损失（用于日志）
    float gray = 0.f;        ///< L1/L2 分量
    float ssim_metric = 0.f; ///< SSIM 值（越大越好）
    GpuBuffer d_log_i;       ///< (H*W) 损失对 log_i 的梯度
};

ImageLossResult image_loss(const ImageLossArgs &a, cudaStream_t stream = nullptr);

}  // namespace xgs
