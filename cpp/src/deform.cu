// 形变场实现：tcnn(hashgrid + MLP) 串联 + 少量逐元素 kernel。
#include "xray_gs/deform.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tiny-cuda-nn/cpp_api.h>

namespace xgs {
namespace {

// ---------------------------------------------------------------- kernels
__global__ void scene_norm_kernel(const float* xyz, float* out, int n,
                                  float mn, float range) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 3) return;
    float v = (xyz[i] - mn) / range;
    out[i] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
}

/// [x, sin(x f0), cos(x f0), sin(x f1), cos(x f1), ...] -> (n, 1+2*nf)
__global__ void pos_enc_kernel(const float* x, const float* bands, int n, int nf,
                               float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int ch = 1 + 2 * nf;
    const float v = x[i];
    out[i * ch] = v;
    for (int k = 0; k < nf; ++k) {
        const float a = v * bands[k];
        out[i * ch + 1 + 2 * k] = sinf(a);
        out[i * ch + 2 + 2 * k] = cosf(a);
    }
}

/// 周期相位编码：v = frac(p/T)，输出 sin/cos(2π g_k v)
__global__ void phase_enc_kernel(const float* p, const float* bands, int n, int nf,
                                 float T, int include_input, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = p[i];
    v = v - T * floorf(v / T);
    const int off = include_input ? 1 : 0;
    const int ch = off + 2 * nf;
    if (include_input) out[i * ch] = v;
    for (int k = 0; k < nf; ++k) {
        const float a = v * bands[k];
        out[i * ch + off + 2 * k] = sinf(a);
        out[i * ch + off + 2 * k + 1] = cosf(a);
    }
}

__global__ void tanh_ip(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i]);
}
__global__ void scale_shift_ip(float* x, int n, float a, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a * x[i] + b;
}
__global__ void scale_ip(float* x, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * s;
}
__global__ void sigmoid_bias_ip(float* x, int n, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 1.f / (1.f + expf(-(x[i] + b)));
}

/// 轴角 -> 四元数（fp32），含 max_rotation 软钳制与归一化。
__global__ void axial_to_quat_kernel(const float* axial, float* quat, int n,
                                     float max_rot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ax = axial[i * 3 + 0], ay = axial[i * 3 + 1], az = axial[i * 3 + 2];
    float omega = sqrtf(ax * ax + ay * ay + az * az + 1e-10f);
    if (max_rot > 0.f) {
        const float clamped = tanhf(omega / max_rot) * max_rot;
        const float s = clamped / (omega + 1e-10f);
        ax *= s; ay *= s; az *= s;
        omega = clamped;
    }
    const float qw = cosf(omega * 0.5f);
    const float arg = omega / (2.f * float(M_PI));
    const float sn = (fabsf(arg) < 1e-8f)
                         ? 1.f
                         : sinf(float(M_PI) * arg) / (float(M_PI) * arg);
    const float k = 0.5f * sn;
    const float qx = ax * k, qy = ay * k, qz = az * k;
    const float inv =
        1.f / (sqrtf(qw * qw + qx * qx + qy * qy + qz * qz) + 1e-20f);
    quat[i * 4 + 0] = qw * inv;
    quat[i * 4 + 1] = qx * inv;
    quat[i * 4 + 2] = qy * inv;
    quat[i * 4 + 3] = qz * inv;
}

/// 行拼接：out = [a | b]，a:(n,da) b:(n,db)
__global__ void concat_kernel(const float* a, int da, const float* b, int db,
                              float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int dc = da + db;
    for (int j = 0; j < da; ++j) out[i * dc + j] = a[i * da + j];
    for (int j = 0; j < db; ++j) out[i * dc + da + j] = b[i * db + j];
}

inline int nblocks(int n, int threads = 256) { return (n + threads - 1) / threads; }

__global__ void half2float_kernel(const __half* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

/// tcnn 会把 n_output_dims 对齐到 16 的倍数；这里按行取前 cols 列。
__global__ void extract_cols_kernel(const float* src, float* dst, int n, int stride,
                                    int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * cols) return;
    const int r = i / cols, c = i % cols;
    dst[i] = src[r * stride + c];
}

}  // namespace

// ---------------------------------------------------------------- 基础结构
struct TMod {
    std::unique_ptr<tcnn::cpp::Module> mod;
    GpuBuffer params;
    GpuBuffer buf_half;    // 当 tcnn 输出 fp16 时的中转（单次 forward 用）
    int n_in = 0, n_out = 0;
    bool fp32_out = true;
};

/// warp = 一个 tcnn 网络 + 若干原地后处理（tanh / scale_shift / scale / flow_gate）
struct Warp {
    TMod net;
    std::vector<nlohmann::json> post;
    int n_out_tcnn = 0;   // tcnn 对齐后的宽度（可能是 16）
    int n_out = 0;        // 声明的真实宽度（3 或 1）
};

struct Deform::Impl {
    nlohmann::json j;
    std::vector<float> bin;
    int dev = 0;
    cudaStream_t stream = nullptr;

    TMod embed_fn;
    std::vector<TMod> flow_blocks, mov_blocks;
    TMod flow_out, mov_out;

    Warp w_xyz, w_scaling, w_axial, w_density;

    float scene_min = -150.f, scene_max = 150.f;
    float max_rot = 0.3f, d_scaling_min = -0.5f;
    float flow_bias = 0.f;
    bool enable_flow = false, flow_mult = false;
    bool has_phase_branch = false;

    GpuBuffer t_bands, p_bands;
    int nf_t = 0, nf_p = 0, ch_x = 0, ch_t = 0, ch_p = 0, W = 0;

    // 工作缓冲
    GpuBuffer b_xnorm, b_xemb, b_temb, b_pemb, b_cat, b_sc, b_h, b_h2;
    GpuBuffer b_h_mov, b_h_flow, b_axial;
    GpuBuffer b_mlp_in;   // skip-MLP 的 d_x_in（独立于内部临时区）

    GpuBuffer& ensure(GpuBuffer& b, size_t n) {
        if (b.size() < n) b.reset(n);
        return b;
    }

    TMod make_tcnn(const nlohmann::json& desc);
    Warp make_warp(const nlohmann::json& desc);
    /// 跑一次 tcnn 模块，输出统一为 fp32（内部处理 fp16 中转）
    void run_module(TMod& t, const float* d_in, int n, float* d_out);
    void skip_mlp(const std::vector<TMod>& blocks, const TMod& out_layer,
                  const float* d_x_in, int n, float* d_out);
    void run_warp(Warp& w, const float* d_in, int n, float* d_out);
};

TMod Deform::Impl::make_tcnn(const nlohmann::json& desc) {
    TMod t;
    const auto& cfg = desc.at("config");
    const bool is_enc = desc.at("role").get<std::string>() == "encoding";
    if (is_enc) {
        t.mod.reset(tcnn::cpp::create_encoding(
            desc.at("n_input_dims").get<unsigned>(), cfg,
            tcnn::cpp::Precision::Fp32));
    } else {
        t.mod.reset(tcnn::cpp::create_network(
            desc.at("n_input_dims").get<unsigned>(),
            desc.at("n_output_dims").get<unsigned>(), cfg));
    }
    if (!t.mod) throw std::runtime_error("tcnn 模块创建失败");
    t.fp32_out = (t.mod->output_precision() == tcnn::cpp::Precision::Fp32);
    t.n_in = (int)t.mod->n_input_dims();
    t.n_out = (int)t.mod->n_output_dims();

    const std::string tname = desc.at("tensor").get<std::string>();
    const size_t n_params = (size_t)t.mod->n_params();
    const auto& meta = j.at("tensors_bin").at("tensors").at(tname);
    const size_t off = meta.at("offset").get<size_t>() / sizeof(float);
    if (meta.at("nbytes").get<size_t>() / sizeof(float) != n_params) {
        throw std::runtime_error("参数数量不匹配: " + tname);
    }
    t.params.reset(n_params);   // 按 float 计量分配，fp16 时只用一半
    if (t.mod->param_precision() == tcnn::cpp::Precision::Fp16) {
        // create_network 默认 fp16 参数，需要 host 侧先把 float 转 half
        std::vector<__half> h(n_params);
        for (size_t i = 0; i < n_params; ++i) h[i] = __float2half(bin[off + i]);
        XGS_CUDA_CHECK(cudaMemcpyAsync(t.params.data(), h.data(),
                                       n_params * sizeof(__half),
                                       cudaMemcpyHostToDevice, stream));
    } else {
        XGS_CUDA_CHECK(cudaMemcpyAsync(t.params.data(), bin.data() + off,
                                       n_params * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
    }
    return t;
}

Warp Deform::Impl::make_warp(const nlohmann::json& desc) {
    Warp w;
    bool got_net = false;
    for (const auto& st : desc.at("steps")) {
        const std::string kind = st.at("kind").get<std::string>();
        if (kind == "tcnn" && !got_net) {
            w.net = make_tcnn(st);
            w.n_out_tcnn = w.net.n_out;
            w.n_out = st.at("n_output_dims").get<int>();
            got_net = true;
        } else {
            w.post.push_back(st);
        }
    }
    if (!got_net) throw std::runtime_error("warp 缺少 tcnn 层");
    return w;
}

void Deform::Impl::run_module(TMod& t, const float* d_in, int n, float* d_out) {
    if (t.fp32_out) {
        t.mod->forward(stream, (uint32_t)n, d_in, d_out,
                       const_cast<float*>(t.params.data()), false);
        return;
    }
    // tcnn 输出 fp16：先写 half 缓冲再转 float
    const size_t cnt = (size_t)n * t.n_out;
    ensure(t.buf_half, cnt * 2);   // 保守：按 fp32 的 2 倍留足空间
    t.mod->forward(stream, (uint32_t)n, d_in, t.buf_half.data(),
                   const_cast<float*>(t.params.data()), false);
    half2float_kernel<<<nblocks((int)cnt), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(t.buf_half.data()), d_out, (int)cnt);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[dbg] run_module %d->%d fp32=%d n=%d err=%s\n",
                     t.n_in, t.n_out, (int)t.fp32_out, n, cudaGetErrorString(e));
        std::exit(1);
    }
}

void Deform::Impl::skip_mlp(const std::vector<TMod>& blocks, const TMod& out_layer,
                            const float* d_x_in, int n, float* d_out) {
    const int ch_x = blocks.front().n_in;   // = ch_x_emb + ch_t (或 + ch_p)
    const int W = blocks.front().n_out;
    ensure(b_cat, (size_t)n * (ch_x + W));
    ensure(b_h, (size_t)n * W);
    ensure(b_h2, (size_t)n * W);

    const float* cur = d_x_in;
    for (size_t i = 0; i < blocks.size(); ++i) {
        float* dst = (i % 2 == 0) ? b_h.data() : b_h2.data();
        run_module(const_cast<TMod&>(blocks[i]), cur, n, dst);
        concat_kernel<<<nblocks(n), 256, 0, stream>>>(d_x_in, ch_x, dst, W,
                                                      b_cat.data(), n);
        cur = b_cat.data();
    }
    run_module(const_cast<TMod&>(out_layer), cur, n, d_out);
}

void Deform::Impl::run_warp(Warp& w, const float* d_in, int n, float* d_out) {
    ensure(b_h2, (size_t)n * w.n_out_tcnn);
    run_module(w.net, d_in, n, b_h2.data());
    const int cnt = n * w.n_out_tcnn;
    for (const auto& st : w.post) {
        const std::string kind = st.at("kind").get<std::string>();
        if (kind == "activation") {
            const std::string nm = st.at("name").get<std::string>();
            if (nm == "tanh") tanh_ip<<<nblocks(cnt), 256, 0, stream>>>(b_h2.data(), cnt);
            else if (nm != "relu") throw std::runtime_error("未实现激活 " + nm);
        } else if (kind == "scale_shift") {
            scale_shift_ip<<<nblocks(cnt), 256, 0, stream>>>(
                b_h2.data(), cnt, (float)st.at("a").get<double>(),
                (float)st.at("b").get<double>());
        } else if (kind == "scale") {
            scale_ip<<<nblocks(cnt), 256, 0, stream>>>(
                b_h2.data(), cnt, (float)st.at("s").get<double>());
        } else if (kind == "flow_gate") {
            sigmoid_bias_ip<<<nblocks(cnt), 256, 0, stream>>>(
                b_h2.data(), cnt, (float)st.at("bias").get<double>());
        } else {
            throw std::runtime_error("未知 warp step: " + kind);
        }
    }
    if (w.n_out_tcnn == w.n_out) {
        XGS_CUDA_CHECK(cudaMemcpyAsync(d_out, b_h2.data(),
                                       (size_t)n * w.n_out * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
    } else {
        extract_cols_kernel<<<nblocks(n * w.n_out), 256, 0, stream>>>(
            b_h2.data(), d_out, n, w.n_out_tcnn, w.n_out);
    }
}

// ---------------------------------------------------------------- ctor
Deform::Deform(const std::string& model_json, const std::vector<float>& tensors_bin,
               int device)
    : impl_(std::make_unique<Impl>()) {
    Impl& I = *impl_;
    I.j = nlohmann::json::parse(model_json);
    I.bin = tensors_bin;
    I.dev = device;
    tcnn::cpp::set_cuda_device(device);
    XGS_CUDA_CHECK(cudaStreamCreate(&I.stream));

    const auto& d = I.j.at("deform");
    I.scene_min = (float)d.at("scene_min").get<double>();
    I.scene_max = (float)d.at("scene_max").get<double>();
    I.max_rot = (float)d.at("max_rotation").get<double>();
    I.d_scaling_min = (float)d.at("d_scaling_min").get<double>();
    I.enable_flow = d.at("enable_flow").get<bool>();
    I.flow_mult = d.at("flow_multiplicative").get<bool>();

    auto load_bands = [&](const nlohmann::json& e, GpuBuffer& buf, int& nf, int& ch) {
        nf = e.at("n_frequencies").get<int>();
        ch = e.at("n_output_dims").get<int>();
        const std::string tn = e.at("freq_bands").get<std::string>();
        const auto& m = I.j.at("tensors_bin").at("tensors").at(tn);
        const size_t off = m.at("offset").get<size_t>() / sizeof(float);
        buf.reset((size_t)nf);
        XGS_CUDA_CHECK(cudaMemcpyAsync(buf.data(), I.bin.data() + off,
                                       nf * sizeof(float), cudaMemcpyHostToDevice,
                                       I.stream));
    };

    I.embed_fn = I.make_tcnn(d.at("embed_fn"));
    I.ch_x = I.embed_fn.n_out;
    load_bands(d.at("embed_t_fn"), I.t_bands, I.nf_t, I.ch_t);
    if (!d.at("combine_phase_mlp").is_null()) {
        I.has_phase_branch = true;
        load_bands(d.at("embed_phase_fn"), I.p_bands, I.nf_p, I.ch_p);
    }

    auto collect = [&](const nlohmann::json& mlp, std::vector<TMod>& blocks, TMod& out) {
        for (const auto& b : mlp.at("blocks")) blocks.push_back(I.make_tcnn(b));
        out = I.make_tcnn(mlp.at("out_layer"));
        I.W = out.n_out;
    };
    collect(d.at("combine_mlp"), I.flow_blocks, I.flow_out);
    if (I.has_phase_branch) {
        collect(d.at("combine_phase_mlp"), I.mov_blocks, I.mov_out);
    }

    I.w_xyz = I.make_warp(d.at("xyz_warp"));
    I.w_scaling = I.make_warp(d.at("scaling_warp"));
    I.w_axial = I.make_warp(d.at("axial_angle_warp"));
    I.w_density = I.make_warp(d.at("density_warp"));
    for (const auto& st : d.at("density_warp").at("steps")) {
        if (st.at("kind").get<std::string>() == "flow_gate") {
            I.flow_bias = (float)st.at("bias").get<double>();
        }
    }

    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
}

Deform::~Deform() {
    if (impl_ && impl_->stream) cudaStreamDestroy(impl_->stream);
}

int Deform::n_params_total() const {
    const Impl& I = *impl_;
    auto s = [](const TMod& t) { return (int)t.params.size(); };
    int total = s(I.embed_fn) + s(I.flow_out) + s(I.mov_out) + s(I.w_xyz.net) +
                s(I.w_scaling.net) + s(I.w_axial.net) + s(I.w_density.net);
    for (const auto& b : I.flow_blocks) total += s(b);
    for (const auto& b : I.mov_blocks) total += s(b);
    return total;
}

// ---------------------------------------------------------------- forward
Deforms Deform::forward(const float* d_xyz, int n, float t, float phase) {
    Impl& I = *impl_;
    // tcnn 要求 batch 是 BATCH_SIZE_GRANULARITY(256) 的整数倍；
    // 尾部用零向量补齐，算完再截断到 n。
    const int np = ((n + 255) / 256) * 256;
    if (np == n) return forward_impl(d_xyz, n, t, phase);

    GpuBuffer pad_in((size_t)np * 3);
    XGS_CUDA_CHECK(cudaMemcpyAsync(pad_in.data(), d_xyz, (size_t)n * 3 * sizeof(float),
                                   cudaMemcpyDeviceToDevice, I.stream));
    XGS_CUDA_CHECK(cudaMemsetAsync(pad_in.data() + (size_t)n * 3, 0,
                                   (size_t)(np - n) * 3 * sizeof(float), I.stream));

    Deforms big = forward_impl(pad_in.data(), np, t, phase);

    Deforms out;
    out.n = n;
    auto shrink = [&](const GpuBuffer& src, GpuBuffer& dst, int ch) {
        dst.reset((size_t)n * ch);
        XGS_CUDA_CHECK(cudaMemcpyAsync(dst.data(), src.data(), (size_t)n * ch * sizeof(float),
                                       cudaMemcpyDeviceToDevice, I.stream));
    };
    shrink(big.d_xyz, out.d_xyz, 3);
    shrink(big.d_scaling, out.d_scaling, 3);
    shrink(big.d_rotation, out.d_rotation, 4);
    shrink(big.d_density, out.d_density, 1);
    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
    return out;
}

Deforms Deform::forward_impl(const float* d_xyz, int n, float t, float phase) {
    Impl& I = *impl_;

    // 1) hashgrid 编码
    I.ensure(I.b_xnorm, (size_t)n * 3);
    scene_norm_kernel<<<nblocks(n * 3), 256, 0, I.stream>>>(
        d_xyz, I.b_xnorm.data(), n, I.scene_min, I.scene_max - I.scene_min);
    I.ensure(I.b_xemb, (size_t)n * I.ch_x);
    I.embed_fn.mod->forward(I.stream, (uint32_t)n, I.b_xnorm.data(),
                            I.b_xemb.data(), I.embed_fn.params.data(), false);
    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
    if (cudaError_t e0 = cudaGetLastError(); e0 != cudaSuccess) {
        std::fprintf(stderr, "[dbg] embed_fn forward err=%s (n=%d, in_norm=%zu, out=%zu, params=%zu)\n",
                     cudaGetErrorString(e0), n, I.b_xnorm.size(), I.b_xemb.size(),
                     I.embed_fn.params.size());
        std::exit(1);
    }

    // 2) 时间编码
    I.ensure(I.b_sc, (size_t)n);
    I.ensure(I.b_temb, (size_t)n * I.ch_t);
    {
        std::vector<float> hv(n, t);
        I.b_sc.upload(hv.data(), n);
        pos_enc_kernel<<<nblocks(n), 256, 0, I.stream>>>(
            I.b_sc.data(), I.t_bands.data(), n, I.nf_t, I.b_temb.data());
    }

    // 3) h_flow = skip_mlp(combine_mlp, cat(x_emb, t_emb))
    I.ensure(I.b_mlp_in, (size_t)n * (I.ch_x + I.ch_t));
    concat_kernel<<<nblocks(n), 256, 0, I.stream>>>(
        I.b_xemb.data(), I.ch_x, I.b_temb.data(), I.ch_t, I.b_mlp_in.data(), n);
    I.ensure(I.b_h_flow, (size_t)n * I.W);
    I.skip_mlp(I.flow_blocks, I.flow_out, I.b_mlp_in.data(), n, I.b_h_flow.data());

    // 4) h_mov
    const float* d_h_mov = I.b_h_flow.data();
    if (I.has_phase_branch) {
        I.ensure(I.b_pemb, (size_t)n * I.ch_p);
        {
            std::vector<float> hv(n, phase);
            I.b_sc.upload(hv.data(), n);
            phase_enc_kernel<<<nblocks(n), 256, 0, I.stream>>>(
                I.b_sc.data(), I.p_bands.data(), n, I.nf_p, 1.0f, 0, I.b_pemb.data());
        }
        I.ensure(I.b_mlp_in, (size_t)n * (I.ch_x + I.ch_p));
        concat_kernel<<<nblocks(n), 256, 0, I.stream>>>(
            I.b_xemb.data(), I.ch_x, I.b_pemb.data(), I.ch_p, I.b_mlp_in.data(), n);
        I.ensure(I.b_h_mov, (size_t)n * I.W);
        I.skip_mlp(I.mov_blocks, I.mov_out, I.b_mlp_in.data(), n, I.b_h_mov.data());
        d_h_mov = I.b_h_mov.data();
    }

    // 5) warps
    Deforms out;
    out.n = n;
    out.d_xyz.reset((size_t)n * 3);
    out.d_scaling.reset((size_t)n * 3);
    out.d_rotation.reset((size_t)n * 4);
    out.d_density.reset((size_t)n * 1);

    I.run_warp(I.w_xyz, d_h_mov, n, out.d_xyz.data());
    I.run_warp(I.w_scaling, d_h_mov, n, out.d_scaling.data());

    I.ensure(I.b_axial, (size_t)n * 3);
    I.run_warp(I.w_axial, d_h_mov, n, I.b_axial.data());
    axial_to_quat_kernel<<<nblocks(n), 256, 0, I.stream>>>(
        I.b_axial.data(), out.d_rotation.data(), n, I.max_rot);

    if (I.enable_flow) {
        I.run_warp(I.w_density, I.b_h_flow.data(), n, out.d_density.data());
    } else {
        const float fill = I.flow_mult ? 1.f : 0.f;
        std::vector<float> hv(n, fill);
        out.d_density.upload(hv.data(), n);
    }

    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
    return out;
}

}  // namespace xgs
