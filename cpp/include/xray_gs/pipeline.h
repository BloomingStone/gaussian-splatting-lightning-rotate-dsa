// 端到端管线：加载导出包 → 形变 → (体素化 | 渲染)。
//
// 对应 python：
//   `Trainer.extract_volume`      → Pipeline::extract_volume
//   `Trainer.render_image`(近似)  → Pipeline::render
//
// 这个 TU 同时链 gs_ct_rasterizer 和 gs_voxelizer 两个后端，二者都定义了
// `get_tile_bin_edges` 这个 __global__ 函数。Makefile 里给 voxelizer 后端
// 加了 `-Dget_tile_bin_edges=get_tile_bin_edges_vox` 做重命名，避免重复定义。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "xray_gs/camera.h"
#include "xray_gs/gpu.h"
#include "xray_gs/model.h"

namespace xgs {

class Deform;

/// 一个已导出的模型，持有可复用的形变场与高斯缓冲。
///
/// 注意：导出包里的 `scales` / `rotations` / `density` **已经是激活后的值**
/// （`export_model.py` 存的是 `get_scales()/get_rotations()/get_density()`），
/// 所以这里直接用，不能再套一层 softplus / normalize。
class Pipeline {
public:
    /// @param export_dir 含 model.json + tensors.bin 的目录
    explicit Pipeline(const std::string& export_dir, int device = 0);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    int n_gaussians() const { return n_; }
    int n_cameras() const { return (int)cams_.size(); }
    const Camera& camera(int idx) const { return cams_.at((size_t)idx); }

    /// volume_size = (nx, ny, nz)，仿射轴序
    const int* volume_shape() const { return vol_shape_; }
    /// 4x4 centering_affine，**行主序**（voxel→world）
    const double* affine() const { return aff_; }
    /// 包里记录的评估时刻
    float eval_time() const { return eval_time_; }
    float eval_phase() const { return eval_phase_; }
    bool flow_multiplicative() const { return flow_mult_; }

    /// 密度体（对齐仿射轴序），形状 volume_shape()。
    struct Volume {
        std::vector<float> data;
        int shape[3] = {0, 0, 0};
        double spacing[3] = {0, 0, 0};
    };
    /// 复刻 `Trainer.extract_volume`：形变(time,phase) → apply_deform → 体素化 → 对齐。
    Volume extract_volume(float time, float phase);

    /// 渲染结果：灰度图 (h,w)，gray = exp(-clamp(log_i, 1e-3, 14))
    struct Image {
        std::vector<float> gray;
        int h = 0, w = 0;
        float time = 0.f, phase = 0.f;
        std::string tag;
    };
    /// 渲染第 cam_idx 个相机。
    ///
    /// @param time   < 0 时用该相机自己的时刻（4D 序列每个投影的时刻不同，
    ///               与 `verify_render` / python 2D 评估一致）
    /// @param phase  < 0 时用该相机自己的 phase
    Image render(int cam_idx, float time = -1.f, float phase = -1.f);

private:
    ModelPackage pkg_;
    std::vector<float> tensors_bin_;
    std::unique_ptr<Deform> deform_;
    // 已激活的高斯参数（导出包里的值直接使用）
    GpuBuffer g_means_, g_scales_, g_rots_, g_dens_;
    std::vector<Camera> cams_;

    int n_ = 0;
    int vol_shape_[3] = {0, 0, 0};
    double aff_[16] = {0};
    double spacing_[3] = {0};
    double vol_center_[3] = {0};
    int perm_[3] = {0, 1, 2};
    int signs_[3] = {1, 1, 1};
    float eval_time_ = 0.5f, eval_phase_ = 0.f;
    bool flow_mult_ = false;

    /// 形变 + apply_deform，返回"形变后"的参数（device）。
    void deformed(float time, float phase, float* means, float* scales,
                  float* rots, float* dens);
};

}  // namespace xgs
