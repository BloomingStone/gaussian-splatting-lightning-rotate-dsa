// Step 8：密度控制（densify / prune / density reset），对齐 python
// `xray_gs/core/densify.py::DensifyController`。
//
// 与 python 的两点结构性差异（都是去 torch 化带来的）：
//   1. python 靠「换掉 nn.Parameter 对象 + 迁 Adam state」实现增删行；
//      这里用 GaussianStore::append_from / prune 直接对 device 缓冲做
//      gather，语义完全一致（新增行 Adam 矩补零）。
//   2. python 的 `torch.normal(mean=0, std=scales)` 自带 RNG；这里把
//      单位正态噪声作为输入传入，便于用同一份噪声做逐位校验。
//
// 决策（哪一行 clone / split / prune）需要分位数，这里把梯度范数拷回
// host 用 std::sort 算，n <= 2e5 时开销可忽略。
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "xray_gs/gpu.h"

namespace xgs {

/// 水衰减系数 MU_WATER = 0.002 mm^-1（density 激活用）。
constexpr float kMuWater = 0.002f;
/// softplus 的线性区阈值，与 python `nn.Softplus(threshold=10)` 一致。
constexpr float kSoftplusThreshold = 10.0f;

/// 高斯参数（raw，未激活）+ 梯度 + 各自独立的 Adam 状态，支持行级增删。
struct GaussianStore {
    int n = 0;

    // raw 参数：means(n,3) scales(n,3) rotations(n,4) density(n,1)
    GpuBuffer means, scales, rotations, density;
    // 损失对 raw 参数的梯度（apply_deform_backward 产出，形状同上）
    GpuBuffer g_means, g_scales, g_rotations, g_density;
    // Adam 一阶/二阶矩（形状与参数相同）
    GpuBuffer m_means, v_means, m_scales, v_scales;
    GpuBuffer m_rotations, v_rotations, m_density, v_density;
    /// Adam 步数（python 里 means 与 rest 两个 optimizer 同步 step，可共用一个计数）
    int64_t adam_t = 0;

    /// 从 host 数组初始化（n 行）。
    void init(int n, const float* h_means, const float* h_scales,
              const float* h_rotations, const float* h_density);

    /// 梯度清零。
    void zero_grad(cudaStream_t stream = nullptr);

    /// 直接从 device 上拷贝四类参数的梯度（apply_deform_backward 的输出）。
    void set_grads(const float* d_means, const float* d_scales,
                   const float* d_rotations, const float* d_density,
                   cudaStream_t stream = nullptr);

    /// 把「对激活后参数」的梯度链式回传到 raw 参数（就地改写 g_scales /
    /// g_rotations / g_density）。
    ///
    /// 训练时 `apply_deform` 的输入是激活后的 scale/rotation/density，所以
    /// `apply_deform_backward` 给出的也是激活空间的梯度，必须再乘：
    ///   scale : softplus'(raw)                   (= sigmoid, raw>10 时为 1)
    ///   rot   : (g - (q̂·g)·q̂)/|q|               (L2 归一化的反向)
    ///   density: MU_WATER * softplus'(raw)
    void chain_activation_backward(cudaStream_t stream = nullptr);

    /// 按 idx 追加行：参数值拷贝，Adam 矩置零（对应 python `_cat_and_sync`）。
    ///
    /// @param tile false = 逐个元素连续重复 N 次（repeat_interleave）；
    ///             true  = **整块平铺**（torch `.repeat(N,1)`，split 必须用这个）。
    void append_from(const std::vector<int>& idx, int repeats,
                     bool tile = false, cudaStream_t stream = nullptr);

    /// 保留 keep[i] == true 的行，其余删除（Adam 矩同步迁移）。
    void prune(const std::vector<char>& keep, cudaStream_t stream = nullptr);

    /// 按 src[i] 重建：new[i] = old[src[i]]；src[i] < 0 时该行参数/Adam 全置零，
    /// 供调用方随后覆写（split 产生的新点用）。
    void gather_rows(const std::vector<int>& src, cudaStream_t stream = nullptr);

    /// 直接覆写指定行的 means / raw scales（split 新点用）。
    void write_rows(const std::vector<int>& rows, const float* d_means,
                    const float* d_scales, cudaStream_t stream = nullptr);

    /// 注入 Adam 一阶/二阶矩（校验/断点续训用）。指针可为空 = 保持不变。
    void set_adam_state(const float* m_men, const float* v_men,
                        const float* m_sca, const float* v_sca,
                        const float* m_rot, const float* v_rot,
                        const float* m_den, const float* v_den, int64_t t);

    /// 一步 Adam。每类参数独立 lr，共用 beta/eps 与步数计数。
    /// 对齐 python：means/rest 两个 optimizer 的 eps 都是 1e-15，betas 默认。
    void adam_step(float lr_means, float lr_scales, float lr_rotations,
                   float lr_density, float beta1 = 0.9f, float beta2 = 0.999f,
                   float eps = 1e-15f, cudaStream_t stream = nullptr);

    /// 激活后的 density = MU_WATER * softplus(raw)（返回新建缓冲，长度 n）。
    GpuBuffer activated_density(cudaStream_t stream = nullptr) const;
    /// 激活后的 scale = softplus(raw)（返回 (n,3)）。
    GpuBuffer activated_scales(cudaStream_t stream = nullptr) const;
    /// 归一化后的 rotation（返回 (n,4)）。
    GpuBuffer normalized_rotations(cudaStream_t stream = nullptr) const;

    /// 把 raw density 设置为激活值等于 target 的对应 raw 值（reset 用）。
    /// target 为空指针时对全部行生效。
    void set_activated_density(const float* d_target, cudaStream_t stream = nullptr);
};

/// densify 配置（字段与 python `DensifyConfig` 一一对应）。
struct DensifyConfig {
    bool enable = true;
    int interval = 300;
    int densify_from_iter = 500;
    float densify_until_frac = 0.8f;
    float grad_percentile = 0.98f;
    float cull_density_threshold = 5e-5f;
    float percent_dense = 0.0005f;
    float max_n_gaussians = 1e6f;
    bool enable_reset = true;
    int reset_interval = 2000;
    float reset_density_min = 0.002627f;
    float reset_density_scale = 2.0f;
};

/// 一次 densify/prune + reset 的统计（用于日志与校验）。
struct DensifyInfo {
    bool did_densify = false;
    bool did_reset = false;
    float grad_threshold = 0.f;
    int n_grad_valid = 0;   ///< 参与分位数的有效范数个数
    int n_clone = 0;
    int n_split_src = 0;    ///< 被分裂的原始点个数
    int n_prune = 0;
    int n_before = 0;
    int n_after = 0;
};

/// 密度控制器。
///
/// 使用顺序（每个训练步）：
///   前向拿到 dL/d(means2D) 与 radii 后调用 `after_backward`，
///   它会累积统计量、按需 densify/prune、按需 reset。
class DensityController {
public:
    explicit DensityController(const DensifyConfig& cfg) : cfg_(cfg) {}

    /// 初始化统计量。
    void setup(int n, float cameras_extent, float prune_extent = -1.f,
               cudaStream_t stream = nullptr);

    const DensifyConfig& config() const { return cfg_; }

    /// 累积 `xyz_gradient_accum` / `denom` / `max_radii2D`。
    ///
    /// @param d_means2d   (n,2) dL/d(屏幕空间投影位置) = python `means2D.grad`
    /// @param radii       (n)   光栅化得到的像素半径，取 >0 作为 visibility_filter
    void update_states(const float* d_means2d, const float* radii, int n,
                       cudaStream_t stream = nullptr);

    /// 每步调用（对齐 python `after_backward`）。
    ///
    /// @param st             高斯参数（会被原地修改）
    /// @param d_density_mean (n) 形变 d_density 的 EMA 均值，可为空（视为 0）；
    ///                        prune 的判据是「有效密度」= density + 该值
    /// @param d_unit_noise   split 用的单位正态噪声，(n_split_src*N,3)，
    ///                       为空时用内部 curand 生成
    /// @return 本步的统计信息
    /// 决策结果（host 侧，便于逐项校验）。
    struct Plan {
        std::vector<int> clone_idx;
        std::vector<int> split_idx;
        std::vector<char> prune_keep;  ///< 长度 = 执行 clone/split 之后的 n
        float grad_threshold = 0.f;
        int n_valid = 0;
        bool valid = false;
    };

    /// @param out_plan 非空时把本次决策明细写回（校验用）
    /// @param n_d_density d_density_mean 的元素个数（clone/split 后行数会变，
    ///                    调用方可能还按旧长度传；不足部分按 0 补）
    DensifyInfo after_backward(GaussianStore& st, int step, int max_steps,
                               const float* d_density_mean = nullptr,
                               int n_d_density = 0,
                               const float* d_unit_noise = nullptr,
                               Plan* out_plan = nullptr,
                               cudaStream_t stream = nullptr);

    /// 直接执行一次 densify + prune（**不**检查 step 门控）。
    ///
    /// 对应 python `_densify_and_prune`：内部先算梯度分位数阈值，
    /// 再 clone / split / prune。便于单独校验。
    DensifyInfo densify_and_prune(GaussianStore& st, bool max_screen,
                                  const float* d_density_mean, int n_d_density,
                                  const float* d_unit_noise, Plan* out_plan,
                                  cudaStream_t stream = nullptr);

    /// 直接注入统计量（校验用；正常训练走 `update_states`）。
    void set_states(const float* accum, const float* denom,
                    const float* max_radii, int n,
                    cudaStream_t stream = nullptr);

    /// densify 输出的原始下标（调试/校验用）。
    const std::vector<float>& last_grad_norms() const { return last_grad_norms_; }
    const std::vector<float>& last_max_radii() const { return last_max_radii_; }

    /// 当前统计量（host 拷贝，调试用）。
    void download_states(std::vector<float>& accum, std::vector<float>& denom,
                         std::vector<float>& max_radii) const;

private:
    DensifyConfig cfg_;
    float cameras_extent_ = 1.f;
    float prune_extent_ = 1.f;
    int n_ = 0;

    GpuBuffer accum_, denom_, max_radii_;  ///< (n,1) (n,1) (n)
    bool has_threshold_ = false;
    std::vector<float> recent_percentiles_;  ///< deque(maxlen=5)

    std::vector<float> last_grad_norms_, last_max_radii_;

    /// 重新分配并清零统计量（对应 python `_reset_states`），
    /// **不**影响梯度分位数的历史（`_recent_percentiles`）。
    void reset_stats(int n, cudaStream_t stream = nullptr);
};

// ---------------------------------------------------------------------------
// 底层工具（单独暴露，便于单元测试）
// ---------------------------------------------------------------------------

/// 全量分位数（线性插值），对齐 `torch.quantile(x, p)`。
float host_quantile(std::vector<float> values, float p);

/// softplus / 其逆（对齐 `nn.Softplus(threshold=10)` 与 `inverse_softplus`）。
void softplus_activate(const float* in, float* out, int n,
                       cudaStream_t stream = nullptr);
void inv_softplus_activate(const float* in, float* out, int n,
                           cudaStream_t stream = nullptr);

/// split 采样：new_means = R*(scales*noise) + mean，new_raw_scale = inv_softplus(scales/(0.8N))
///
/// @param idx      host 端母体下标（长度 n_sel）
/// @param noise    (n_sel*N, 3) 单位正态噪声，行序 i*N+j（与 python `.repeat(N,1)` 一致）
void split_sample(const float* means, const float* scales, const float* rotations,
                  const std::vector<int>& idx, int N, const float* noise,
                  float* out_means, float* out_raw_scales,
                  cudaStream_t stream = nullptr);

}  // namespace xgs
