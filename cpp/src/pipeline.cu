// 端到端管线实现。
#include "xray_gs/pipeline.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <cuda_runtime.h>

#include "xray_gs/deform.h"
#include "xray_gs/gaussians.h"
#include "xray_gs/gpu.h"
#include "xray_gs/raster.h"
#include "xray_gs/voxel.h"

namespace xgs {
namespace {

std::vector<float> read_bin_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("打不开 " + p);
    const std::streamsize n = f.tellg();
    f.seekg(0);
    std::vector<float> v((size_t)n / sizeof(float));
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

}  // namespace

Pipeline::Pipeline(const std::string& export_dir, int device) {
    (void)device;
    pkg_ = ModelPackage::load(export_dir);
    const auto& J = pkg_.json();
    n_ = (int)pkg_.n_gaussians();

    // 形变场需要完整的 tensors.bin（含 tcnn 权重）
    tensors_bin_ = read_bin_file(export_dir + "/tensors.bin");
    deform_ = std::make_unique<Deform>(pkg_.json_text(), tensors_bin_, device);

    // 高斯参数
    const auto& gt = J.at("gaussians").at("tensors");
    auto grab = [&](const char* key, int ch) {
        const TensorView& v = pkg_.tensor(gt.at(key).get<std::string>());
        return std::vector<float>(v.data, v.data + (size_t)n_ * ch);
    };
    auto hm = grab("means", 3), hs = grab("scales", 3), hr = grab("rotations", 4),
         hd = grab("density", 1);
    // 导出包里的 scales/rotations/density 已激活，直接上传即可
    g_means_.reset((size_t)n_ * 3);
    g_scales_.reset((size_t)n_ * 3);
    g_rots_.reset((size_t)n_ * 4);
    g_dens_.reset((size_t)n_);
    g_means_.upload(hm.data(), hm.size());
    g_scales_.upload(hs.data(), hs.size());
    g_rots_.upload(hr.data(), hr.size());
    g_dens_.upload(hd.data(), hd.size());

    // 相机
    cams_.reserve(J.at("cameras").size());
    for (const auto& c : J.at("cameras")) cams_.push_back(Camera::from_json(c));

    // 体积元数据
    const auto& vol = J.at("volume");
    for (int i = 0; i < 3; ++i) vol_shape_[i] = vol.at("size").at(i).get<int>();
    const auto& aff = vol.at("centering_affine");
    for (int i = 0; i < 16; ++i) aff_[i] = aff.at(i).get<double>();

    for (int c = 0; c < 3; ++c) {
        spacing_[c] = std::sqrt(aff_[0 * 4 + c] * aff_[0 * 4 + c] +
                                aff_[1 * 4 + c] * aff_[1 * 4 + c] +
                                aff_[2 * 4 + c] * aff_[2 * 4 + c]);
    }
    for (int r = 0; r < 3; ++r) {
        vol_center_[r] = aff_[r * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            vol_center_[r] += 0.5 * aff_[r * 4 + c] * (double)vol_shape_[c];
        }
    }
    if (!affine_perm_signs(aff_, vol_shape_, perm_, signs_)) {
        throw std::runtime_error("centering_affine 含斜向旋转/剪切，无法用转置+翻转对齐");
    }

    const auto& ev = J.at("eval");
    eval_time_ = ev.at("time").get<float>();
    eval_phase_ = ev.at("phase").get<float>();
    flow_mult_ = J.at("train_config").at("flow_multiplicative").get<bool>();
}

Pipeline::~Pipeline() = default;

void Pipeline::deformed(float time, float phase, float* means, float* scales,
                        float* rots, float* dens) {
    // 形变场输入是 raw means
    Deforms d = deform_->forward(g_means_.data(), n_, time, phase);

    ApplyDeformArgs ad{};
    ad.means = g_means_.data();
    ad.scales = g_scales_.data();
    ad.rotations = g_rots_.data();
    ad.density = g_dens_.data();
    ad.d_xyz = d.d_xyz.data();
    ad.d_scaling = d.d_scaling.data();
    ad.d_rotation = d.d_rotation.data();
    ad.d_density = d.d_density.data();
    ad.n = n_;
    ad.flow_multiplicative = flow_mult_;
    apply_deform(ad, means, scales, rots, dens);
    XGS_CUDA_CHECK(cudaDeviceSynchronize());
}

Pipeline::Volume Pipeline::extract_volume(float time, float phase) {
    GpuBuffer means((size_t)n_ * 3), scales((size_t)n_ * 3),
        rots((size_t)n_ * 4), dens((size_t)n_);
    deformed(time, phase, means.data(), scales.data(), rots.data(), dens.data());

    VoxelizeArgs va{};
    va.n = n_;
    va.means = means.data();
    va.scales = scales.data();
    va.rotations = rots.data();
    va.intensity = dens.data();
    for (int i = 0; i < 3; ++i) {
        va.shape[i] = vol_shape_[i];
        va.spacing[i] = (float)spacing_[i];
        va.center[i] = (float)vol_center_[i];
    }
    int raw_shape[3];
    GpuBuffer raw = voxelize_raw(va, raw_shape);
    int out_shape[3];
    GpuBuffer aligned = align_volume(raw, vol_shape_, perm_, signs_, out_shape);

    Volume out;
    for (int i = 0; i < 3; ++i) out.shape[i] = out_shape[i];
    for (int i = 0; i < 3; ++i) out.spacing[i] = spacing_[i];
    out.data.resize((size_t)out_shape[0] * out_shape[1] * out_shape[2]);
    aligned.download(out.data.data(), out.data.size());
    return out;
}

Pipeline::Image Pipeline::render(int cam_idx, float time, float phase) {
    if (cam_idx < 0 || cam_idx >= (int)cams_.size()) {
        throw std::runtime_error("相机下标越界");
    }
    const Camera& cam = cams_[(size_t)cam_idx];
    // 默认用相机自身的时刻：4D 序列里每个投影的 time/phase 都不同，
    // 统一用 eval_time 会让非首帧的相机完全对不上。
    if (time < 0.f) time = (float)cam.time;
    if (phase < 0.f) phase = (float)cam.phase;
    GpuBuffer means((size_t)n_ * 3), scales((size_t)n_ * 3),
        rots((size_t)n_ * 4), dens((size_t)n_);
    deformed(time, phase, means.data(), scales.data(), rots.data(), dens.data());

    float w2c[16], proj[16];
    for (int i = 0; i < 16; ++i) {
        w2c[i] = (float)cam.world_to_camera[i];
        proj[i] = (float)cam.full_projection[i];
    }
    RenderArgs ra{};
    ra.n = n_;
    ra.means = means.data();
    ra.scales = scales.data();
    ra.rotations = rots.data();
    ra.intensity = dens.data();
    ra.world_to_camera = w2c;
    ra.full_projection = proj;
    ra.tan_fovx = (float)std::tan(cam.fov_x() * 0.5);
    ra.tan_fovy = (float)std::tan(cam.fov_y() * 0.5);
    ra.height = (int)cam.height;
    ra.width = (int)cam.width;
    ra.mode = 1;   // 锥束

    GpuBuffer log_i = render_log_i(ra);
    log_i_to_gray(log_i);

    Image img;
    img.h = ra.height;
    img.w = ra.width;
    img.time = time;
    img.phase = phase;
    img.tag = "cam_" + std::to_string(cam_idx);
    img.gray.resize((size_t)img.h * img.w);
    log_i.download(img.gray.data(), img.gray.size());
    return img;
}

}  // namespace xgs
