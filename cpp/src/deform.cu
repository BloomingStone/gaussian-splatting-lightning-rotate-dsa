// 形变场实现：tcnn(hashgrid + MLP) 串联 + 少量逐元素 kernel。
#include "xray_gs/deform.h"

#include <fstream>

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
    GpuBuffer params;       // tcnn 精度（fp16 或 fp32）
    GpuBuffer params_f32;   // fp32 master（训练时才分配）
    GpuBuffer grad;         // tcnn 精度的 dL_dparams
    GpuBuffer grad_f32;     // fp32 梯度
    GpuBuffer buf_half;     // tcnn 输出 fp16 时的 fp32 中转
    GpuBuffer dout_half;    // dL_doutput 的 fp16 中转
    GpuBuffer dinput;       // dL_dinput（fp32, n*n_in）
    GpuBuffer scatter_buf;  // dL_doutput 补零到 padded 宽度
    GpuBuffer out_half_keep; // fp16 输出的持久副本（backward 需要同精度的 output）
    tcnn::cpp::Context ctx; // forward 保存的反向上下文
    const float* fwd_in = nullptr;
    void* fwd_out = nullptr;
    int n_in = 0, n_out = 0;   // n_out 为 tcnn 对齐后的宽度
    int n_out_real = 0;        // 声明宽度
    int fwd_n = 0;
    bool fp32_out = true;
    bool trainable = true;     // false = 被 freeze 掉，Adam 跳过
    std::string name;          // tensors_bin 里的张量名
};

/// warp = 一个 tcnn 网络 + 若干原地后处理（tanh / scale_shift / scale / flow_gate）
struct Warp {
    TMod net;
    GpuBuffer raw_out;    // 训练模式：tcnn 原始输出（后处理之前）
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
    bool training = false;
    // flow / mov 两个分支各自的 skip-MLP 快照（concat 输入 + block 输出）
    std::vector<GpuBuffer> flow_cat, flow_h, mov_cat, mov_h;
    GpuBuffer flow_in, mov_in;         // 两个分支各自的 MLP 输入（持久化）
    GpuBuffer adam_m, adam_v;          // Adam 的一阶/二阶矩
    // 反向临时
    GpuBuffer g_xemb, g_hmov, g_dcur, g_tmp, g_tmp2;
    GpuBuffer g_flow, g_axial, g_xnorm, g_dinput, g_dtail, g_dprev;
    GpuBuffer b_quat, g_mlp_in, g_dummy;

    GpuBuffer& ensure(GpuBuffer& b, size_t n) {
        if (b.size() < n) b.reset(n);
        return b;
    }

    TMod make_tcnn(const nlohmann::json& desc);
    Warp make_warp(const nlohmann::json& desc);
    /// 跑一次 tcnn 模块，输出统一为 fp32（内部处理 fp16 中转）
    void run_module(TMod& t, const float* d_in, int n, float* d_out);
    void skip_mlp(const std::vector<TMod>& blocks, const TMod& out_layer,
                  const float* d_x_in, int n, float* d_out,
                  std::vector<GpuBuffer>* keep_cat = nullptr,
                  std::vector<GpuBuffer>* keep_h = nullptr);
    void run_warp(Warp& w, const float* d_in, int n, float* d_out);
    void run_module_bwd(TMod& t, const float* dL_dout, int n, float* dL_din);
    void warp_bwd(Warp& w, const float* g_out, int n, float* dL_din);
    void skip_mlp_bwd(const std::vector<TMod>& blocks, const TMod& out_layer,
                      const std::vector<GpuBuffer>& cat, const float* x_in,
                      int n, int ch_x, const float* dL_dout, float* g_xin);
    void finalize_grads();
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
    t.name = tname;
    t.n_out_real = desc.at("n_output_dims").get<int>();
    t.params.reset(n_params);   // 按 float 计量分配，fp16 时只用一半
    // fp32 master（Adam 的权威副本）；梯度缓冲按 tcnn 精度分配
    t.params_f32.reset(n_params);
    XGS_CUDA_CHECK(cudaMemcpyAsync(t.params_f32.data(), bin.data() + off,
                                   n_params * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    t.grad.reset(n_params);
    t.grad_f32.reset(n_params);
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
        if (training) {
            t.ctx = t.mod->forward(stream, (uint32_t)n, d_in, d_out,
                                   const_cast<float*>(t.params.data()), true);
            t.fwd_in = d_in;
            t.fwd_out = d_out;
            t.fwd_n = n;
        } else {
            t.mod->forward(stream, (uint32_t)n, d_in, d_out,
                           const_cast<float*>(t.params.data()), false);
        }
        return;
    }
    // tcnn 输出 fp16：先写 half 缓冲再转 float
    const size_t cnt = (size_t)n * t.n_out;
    ensure(t.buf_half, cnt * 2);   // 保守：按 fp32 的 2 倍留足空间
    if (training) {
        t.ctx = t.mod->forward(stream, (uint32_t)n, d_in, t.buf_half.data(),
                               const_cast<float*>(t.params.data()), true);
        // t.buf_half 是共享中转，必须留一份独占副本：
        // tcnn backward 要求 output 与 forward 同精度（fp16），不能用 fp32 快照。
        const size_t hbytes = cnt * sizeof(__half);
        t.out_half_keep.reset((hbytes + sizeof(float) - 1) / sizeof(float));
        XGS_CUDA_CHECK(cudaMemcpyAsync(t.out_half_keep.data(), t.buf_half.data(),
                                       hbytes, cudaMemcpyDeviceToDevice, stream));
        t.fwd_in = d_in;
        t.fwd_out = t.out_half_keep.data();
        t.fwd_n = n;
    } else {
        t.mod->forward(stream, (uint32_t)n, d_in, t.buf_half.data(),
                       const_cast<float*>(t.params.data()), false);
    }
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
                            const float* d_x_in, int n, float* d_out,
                            std::vector<GpuBuffer>* keep_cat,
                            std::vector<GpuBuffer>* keep_h) {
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
        if (training && keep_cat && keep_h && i > 0) {
            const_cast<TMod&>(blocks[i]).fwd_in = (*keep_cat)[i - 1].data();
        }
        if (training && keep_cat && keep_h) {
            // b_cat / dst 下一轮会被覆盖，反向需要独立副本
            if ((*keep_cat).size() < blocks.size()) {
                (*keep_cat).resize(blocks.size());
                (*keep_h).resize(blocks.size());
            }
            ensure((*keep_cat)[i], (size_t)n * (ch_x + W));
            ensure((*keep_h)[i], (size_t)n * W);
            XGS_CUDA_CHECK(cudaMemcpyAsync((*keep_cat)[i].data(), b_cat.data(),
                                           (size_t)n * (ch_x + W) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            XGS_CUDA_CHECK(cudaMemcpyAsync((*keep_h)[i].data(), dst,
                                           (size_t)n * W * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
        }
        cur = b_cat.data();
    }
    // b_cat 会被下一个分支的 skip_mlp 覆盖，反向必须用快照
    if (training && keep_cat && !(*keep_cat).empty()) cur = (*keep_cat).back().data();
    run_module(const_cast<TMod&>(out_layer), cur, n, d_out);
}

void Deform::Impl::run_warp(Warp& w, const float* d_in, int n, float* d_out) {
    ensure(b_h2, (size_t)n * w.n_out_tcnn);
    run_module(w.net, d_in, n, b_h2.data());
    if (training) {
        ensure(w.raw_out, (size_t)n * w.n_out_tcnn);
        XGS_CUDA_CHECK(cudaMemcpyAsync(w.raw_out.data(), b_h2.data(),
                                       (size_t)n * w.n_out_tcnn * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
    }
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
    if (I.training) {
        I.embed_fn.ctx = I.embed_fn.mod->forward(
            I.stream, (uint32_t)n, I.b_xnorm.data(), I.b_xemb.data(),
            I.embed_fn.params.data(), true);
        I.embed_fn.fwd_in = I.b_xnorm.data();
        I.embed_fn.fwd_out = I.b_xemb.data();
        I.embed_fn.fwd_n = n;
    } else {
        I.embed_fn.mod->forward(I.stream, (uint32_t)n, I.b_xnorm.data(),
                                I.b_xemb.data(), I.embed_fn.params.data(), false);
    }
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
    I.ensure(I.flow_in, (size_t)n * (I.ch_x + I.ch_t));
    concat_kernel<<<nblocks(n), 256, 0, I.stream>>>(
        I.b_xemb.data(), I.ch_x, I.b_temb.data(), I.ch_t, I.flow_in.data(), n);
    I.ensure(I.b_h_flow, (size_t)n * I.W);
    I.skip_mlp(I.flow_blocks, I.flow_out, I.flow_in.data(), n, I.b_h_flow.data(),
               I.training ? &I.flow_cat : nullptr, I.training ? &I.flow_h : nullptr);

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
        I.ensure(I.mov_in, (size_t)n * (I.ch_x + I.ch_p));
        concat_kernel<<<nblocks(n), 256, 0, I.stream>>>(
            I.b_xemb.data(), I.ch_x, I.b_pemb.data(), I.ch_p, I.mov_in.data(), n);
        I.ensure(I.b_h_mov, (size_t)n * I.W);
        I.skip_mlp(I.mov_blocks, I.mov_out, I.mov_in.data(), n, I.b_h_mov.data(),
                   I.training ? &I.mov_cat : nullptr, I.training ? &I.mov_h : nullptr);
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
    if (I.training) {
        I.ensure(I.b_quat, (size_t)n * 4);
        XGS_CUDA_CHECK(cudaMemcpyAsync(I.b_quat.data(), out.d_rotation.data(),
                                       (size_t)n * 4 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, I.stream));
    }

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


// =====================================================================
// 反向 kernel
// =====================================================================
namespace {

constexpr int kBwdThreads = 256;

__global__ void f32_to_half_kernel2(const float* in, __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

/// 累计相加：a += b
__global__ void add_inplace_kernel(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

/// 从提取后的宽度 scatter 回 padded 宽度（尾部补 0）
__global__ void scatter_cols_kernel(const float* src, float* dst, int n, int stride,
                                    int keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * stride) return;
    const int j = i % stride;
    dst[i] = (j < keep) ? src[(i / stride) * keep + j] : 0.f;
}

/// warp 后处理反传：scale（线性）
__global__ void bwd_scale(float* d, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] *= s;
}

/// warp 后处理反传：tanh，t = tanh(raw)
__global__ void bwd_tanh(float* d, const float* raw, int total, int stride, int keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int j = i % keep;                    // 真实通道
    const float t = tanhf(raw[(i / keep) * stride + j]);
    d[i] *= (1.f - t * t);
}

/// warp 后处理反传：sigmoid(raw + b)
__global__ void bwd_sigmoid(float* d, const float* raw, int total, int stride, int keep,
                            float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int j = i % keep;
    const float y = 1.f / (1.f + expf(-(raw[(i / keep) * stride + j] + b)));
    d[i] *= y * (1.f - y);
}

/// warp 后处理反传：y = a*tanh(raw) + b 的线性部分
__global__ void bwd_scale_shift(float* d, int n, float a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] *= a;
}

/// concat 反向：dcat → dprefix（前 da 列累加）+ dtail（后 db 列）
__global__ void concat_bwd_kernel(const float* dcat, int da, int db,
                                  float* dprefix, float* dtail, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = dcat + (size_t)i * (da + db);
    for (int c = 0; c < da; ++c) dprefix[i * da + c] += row[c];
    for (int c = 0; c < db; ++c) dtail[i * db + c] += row[da + c];
}

/// scene_norm 反向：x_norm = (x - mn) / range
__global__ void scene_norm_bwd_kernel(const float* dxn, float* dx, int n, float inv_range) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += dxn[i] * inv_range;
}

/// 轴角 → 四元数 的反传（含 max_rotation 软钳制）。
///
/// 前向可等价写成纯旋转形式：u = a/|a|（单位轴），w = clamp(|a|)，
///   q = [cos(w/2), u·sin(w/2)]
/// 这样 q 只通过 u 和 w 依赖 a，避免了 a' = a·(c/(|a|+ε)) 那条容易写错的链，
/// 且 |q| ≡ 1（normalize 只是数值保险）。
__global__ void axial_to_quat_bwd_kernel(const float* axial, const float* quat,
                                         const float* dq, float* da, int n,
                                         float max_rot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a0 = axial[i * 3 + 0], a1 = axial[i * 3 + 1], a2v = axial[i * 3 + 2];
    const float w0 = sqrtf(a0 * a0 + a1 * a1 + a2v * a2v + 1e-10f);
    const float inv_w0 = 1.f / w0;
    const float ux = a0 * inv_w0, uy = a1 * inv_w0, uz = a2v * inv_w0;

    // 角度软钳制：w = tanh(w0/M)·M，dc/dw0 = 1 - tanh²(w0/M)
    float w = w0, dcdw0 = 1.f;
    if (max_rot > 0.f) {
        const float t = tanhf(w0 / max_rot);
        w = t * max_rot;
        dcdw0 = 1.f - t * t;
    }

    // normalize 反传：|q|≈1，dq_raw = (dq - (q·dq)·q)/|q|
    const float qw = quat[i * 4 + 0], qx = quat[i * 4 + 1];
    const float qy = quat[i * 4 + 2], qz = quat[i * 4 + 3];
    const float nrm = sqrtf(qw * qw + qx * qx + qy * qy + qz * qz) + 1e-20f;
    const float g0 = dq[i * 4 + 0], g1 = dq[i * 4 + 1];
    const float g2 = dq[i * 4 + 2], g3 = dq[i * 4 + 3];
    const float dot = qw * g0 + qx * g1 + qy * g2 + qz * g3;
    const float inv_n = 1.f / nrm;
    const float rw = (g0 - dot * qw) * inv_n;
    const float rx = (g1 - dot * qx) * inv_n;
    const float ry = (g2 - dot * qy) * inv_n;
    const float rz = (g3 - dot * qz) * inv_n;

    // q_w = cos(w/2)，q_v = u·sin(w/2)
    const float sw = sinf(0.5f * w), cw = cosf(0.5f * w);
    const float udotr = rx * ux + ry * uy + rz * uz;
    const float dL_dw = rw * (-0.5f * sw) + udotr * (0.5f * cw);
    const float dL_dw0 = dL_dw * dcdw0;

    // dL/du = r_v·sin(w/2)；再经 u = a/|a| 投影回切空间
    const float gux = rx * sw, guy = ry * sw, guz = rz * sw;
    const float ugu = ux * gux + uy * guy + uz * guz;
    da[i * 3 + 0] = (gux - ugu * ux) * inv_w0 + dL_dw0 * a0 * inv_w0;
    da[i * 3 + 1] = (guy - ugu * uy) * inv_w0 + dL_dw0 * a1 * inv_w0;
    da[i * 3 + 2] = (guz - ugu * uz) * inv_w0 + dL_dw0 * a2v * inv_w0;
}

}  // namespace

// =====================================================================
// 训练支持：参数同步 / 梯度清零 / Adam
// =====================================================================
namespace {

__global__ void f32_to_half_kernel(const float* in, __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void half_to_f32_kernel(const __half* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

/// Adam：p -= lr * m_hat / (sqrt(v_hat) + eps)
__global__ void adam_kernel(float* p, const float* g, float* m, float* v, int n,
                            float lr, float b1, float b2, float eps, float bc1,
                            float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i];
    const float mi = b1 * m[i] + (1.f - b1) * gi;
    const float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

}  // namespace

void Deform::freeze_by_names(const std::vector<std::string>& prefixes) {
    Impl& I = *impl_;
    bool frozen_motion = false, frozen_flow = false;
    for (const auto& p : prefixes) {
        if (p == "deform.motion" || p.rfind("deform.motion.", 0) == 0) {
            frozen_motion = true;
        }
        if (p == "deform.flow" || p.rfind("deform.flow.", 0) == 0) {
            frozen_flow = true;
        }
    }
    if (!frozen_motion && !frozen_flow) return;

    // 与 python FLOW_PARAM_PREFIXES 一致
    static const char* kFlow[] = {"embed_t_fn.", "combine_mlp.", "density_warp."};
    int n_frozen = 0, n_total = 0;
    auto one = [&](TMod& t) {
        std::string n = t.name;
        if (n.rfind("deform.", 0) == 0) n = n.substr(7);
        bool is_flow = false;
        for (const char* f : kFlow) {
            if (n.rfind(f, 0) == 0) { is_flow = true; break; }
        }
        t.trainable = !((is_flow && frozen_flow) || (!is_flow && frozen_motion));
        ++n_total;
        if (!t.trainable) ++n_frozen;
    };
    one(I.embed_fn); one(I.flow_out); one(I.mov_out);
    for (auto& b : I.flow_blocks) one(b);
    for (auto& b : I.mov_blocks) one(b);
    one(I.w_xyz.net); one(I.w_scaling.net); one(I.w_axial.net);
    one(I.w_density.net);
    std::fprintf(stderr, "[deform] freeze: %d/%d 个模块被冻结（motion=%d flow=%d）\n",
                 n_frozen, n_total, (int)frozen_motion, (int)frozen_flow);
}

void Deform::set_training(bool on) {
    impl_->training = on;
}

void Deform::zero_grad() {
    Impl& I = *impl_;
    auto z = [&](TMod& t) {
        if (t.grad.size()) {
            XGS_CUDA_CHECK(cudaMemsetAsync(t.grad.data(), 0,
                                           t.grad.size() * sizeof(float), I.stream));
        }
        if (t.grad_f32.size()) {
            XGS_CUDA_CHECK(cudaMemsetAsync(t.grad_f32.data(), 0,
                                           t.grad_f32.size() * sizeof(float), I.stream));
        }
    };
    z(I.embed_fn); z(I.flow_out); z(I.mov_out);
    for (auto& b : I.flow_blocks) z(b);
    for (auto& b : I.mov_blocks) z(b);
    z(I.w_xyz.net); z(I.w_scaling.net); z(I.w_axial.net); z(I.w_density.net);
    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
}

void Deform::sync_inference_params() {
    Impl& I = *impl_;
    auto sync = [&](TMod& t) {
        if (!t.params_f32.size()) return;
        const int n = (int)t.params_f32.size();
        const int blk = (n + 255) / 256;
        if (t.mod->param_precision() == tcnn::cpp::Precision::Fp16) {
            // t.params 按 float 计量分配，fp16 时只占前一半
            f32_to_half_kernel<<<blk, 256, 0, I.stream>>>(
                t.params_f32.data(), reinterpret_cast<__half*>(t.params.data()), n);
        } else {
            XGS_CUDA_CHECK(cudaMemcpyAsync(t.params.data(), t.params_f32.data(),
                                           (size_t)n * sizeof(float),
                                           cudaMemcpyDeviceToDevice, I.stream));
        }
    };
    sync(I.embed_fn); sync(I.flow_out); sync(I.mov_out);
    for (auto& b : I.flow_blocks) sync(b);
    for (auto& b : I.mov_blocks) sync(b);
    sync(I.w_xyz.net); sync(I.w_scaling.net); sync(I.w_axial.net); sync(I.w_density.net);
    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
}

void Deform::dump_grads(const std::string& prefix) const {
    const Impl& I = *impl_;
    auto one = [&](const TMod& t) {
        if (t.grad_f32.size() == 0) return;
        std::vector<float> h(t.grad_f32.size());
        t.grad_f32.download(h.data(), h.size());
        std::string fn = prefix + t.name + ".bin";
        for (char& c : fn) {
            if (c == '/' || c == ' ') c = '_';
        }
        std::ofstream f(fn, std::ios::binary);
        f.write(reinterpret_cast<const char*>(h.data()),
                (std::streamsize)(h.size() * 4));
        std::fprintf(stderr, "[grad] %-40s n=%zu\n", t.name.c_str(), h.size());
    };
    one(I.embed_fn); one(I.flow_out); one(I.mov_out);
    for (auto& b : I.flow_blocks) one(b);
    for (auto& b : I.mov_blocks) one(b);
    one(I.w_xyz.net); one(I.w_scaling.net); one(I.w_axial.net);
    one(I.w_density.net);
}

void Deform::adam_step(float lr, float beta1, float beta2, float eps, int step) {
    Impl& I = *impl_;
    if (I.adam_m.size() == 0) {
        // 首次：按各模块参数总量累加分配
        size_t total = 0;
        auto acc = [&](const TMod& t) { total += t.params_f32.size(); };
        acc(I.embed_fn); acc(I.flow_out); acc(I.mov_out);
        for (auto& b : I.flow_blocks) acc(b);
        for (auto& b : I.mov_blocks) acc(b);
        acc(I.w_xyz.net); acc(I.w_scaling.net); acc(I.w_axial.net); acc(I.w_density.net);
        I.adam_m.reset(total);
        I.adam_v.reset(total);
        XGS_CUDA_CHECK(cudaMemsetAsync(I.adam_m.data(), 0, total * sizeof(float), I.stream));
        XGS_CUDA_CHECK(cudaMemsetAsync(I.adam_v.data(), 0, total * sizeof(float), I.stream));
        XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
    }
    const float bc1 = 1.f - powf(beta1, (float)step);
    const float bc2 = 1.f - powf(beta2, (float)step);
    size_t off = 0;
    auto run = [&](TMod& t) {
        const int n = (int)t.params_f32.size();
        if (n <= 0) return;
        if (t.trainable) {
            adam_kernel<<<(n + 255) / 256, 256, 0, I.stream>>>(
                t.params_f32.data(), t.grad_f32.data(), I.adam_m.data() + off,
                I.adam_v.data() + off, n, lr, beta1, beta2, eps, bc1, bc2);
        }
        // 注意：off 必须无条件推进，否则冻结模块会让后面模块的动量错位
        off += (size_t)n;
    };
    run(I.embed_fn); run(I.flow_out); run(I.mov_out);
    for (auto& b : I.flow_blocks) run(b);
    for (auto& b : I.mov_blocks) run(b);
    run(I.w_xyz.net); run(I.w_scaling.net); run(I.w_axial.net); run(I.w_density.net);
    XGS_CUDA_CHECK(cudaGetLastError());
    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
    sync_inference_params();
}


// ---------------------------------------------------------------- backward
void Deform::Impl::run_module_bwd(TMod& t, const float* dL_dout, int n, float* dL_din) {
    const int keep = t.n_out_real, pad = t.n_out;
    const float* dout_f32 = dL_dout;
    if (pad != keep) {
        ensure(t.scatter_buf, (size_t)n * pad);
        scatter_cols_kernel<<<nblocks(n * pad), kBwdThreads, 0, stream>>>(
            dL_dout, t.scatter_buf.data(), n, pad, keep);
        dout_f32 = t.scatter_buf.data();
    }
    const void* dout = dout_f32;
    if (!t.fp32_out) {
        ensure(t.dout_half, (size_t)n * pad);
        f32_to_half_kernel2<<<nblocks(n * pad), kBwdThreads, 0, stream>>>(
            dout_f32, reinterpret_cast<__half*>(t.dout_half.data()), n * pad);
        dout = t.dout_half.data();
    }
    // 输出梯度在 tcnn 输出精度下；dL_dinput 恒为 float
    t.mod->backward(stream, t.ctx, (uint32_t)n, dL_din, dout, t.grad.data(),
                    t.fwd_in, t.fwd_out, t.params.data());
    XGS_CUDA_CHECK(cudaGetLastError());
}

void Deform::Impl::warp_bwd(Warp& w, const float* g_out, int n, float* dL_din) {
    const int keep = w.n_out;
    ensure(g_tmp2, (size_t)n * keep);
    XGS_CUDA_CHECK(cudaMemcpyAsync(g_tmp2.data(), g_out, (size_t)n * keep * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    // 逆序回放后处理步骤
    for (auto it = w.post.rbegin(); it != w.post.rend(); ++it) {
        const std::string kind = it->at("kind").get<std::string>();
        if (kind == "activation") {
            if (it->at("name").get<std::string>() == "tanh")
                bwd_tanh<<<nblocks(n * keep), kBwdThreads, 0, stream>>>(
                    g_tmp2.data(), w.raw_out.data(), n * keep, w.n_out_tcnn, keep);
        } else if (kind == "scale_shift") {
            bwd_scale_shift<<<nblocks(n * keep), kBwdThreads, 0, stream>>>(
                g_tmp2.data(), n * keep, (float)it->at("a").get<double>());
        } else if (kind == "scale") {
            bwd_scale<<<nblocks(n * keep), kBwdThreads, 0, stream>>>(
                g_tmp2.data(), n * keep, (float)it->at("s").get<double>());
        } else if (kind == "flow_gate") {
            bwd_sigmoid<<<nblocks(n * keep), kBwdThreads, 0, stream>>>(
                g_tmp2.data(), w.raw_out.data(), n * keep, w.n_out_tcnn, keep,
                (float)it->at("bias").get<double>());
        }
    }
    run_module_bwd(w.net, g_tmp2.data(), n, dL_din);
}

void Deform::Impl::skip_mlp_bwd(const std::vector<TMod>& blocks, const TMod& out_layer,
                                const std::vector<GpuBuffer>& cat, const float* x_in,
                                int n, int /*ch_x*/, const float* dL_dout, float* g_xin) {
    const int B = (int)blocks.size();
    const int W = blocks[0].n_out_real;
    // 注意：skip-MLP 的输入是 cat(x_emb, t_emb|p_emb)，宽度为 blocks[0].n_in，
    // 而不是单独的 x_emb 宽度。拆分出 x_emb 的部分在调用方完成。
    const int da = blocks[0].n_in;
    ensure(g_dcur, (size_t)n * (da + W));
    ensure(g_dtail, (size_t)n * W);
    ensure(g_dprev, (size_t)n * da);

    // out_layer 的输入是最后一个 cat
    run_module_bwd(const_cast<TMod&>(out_layer), dL_dout, n, g_dcur.data());

    for (int i = B - 1; i >= 0; --i) {
        XGS_CUDA_CHECK(cudaMemsetAsync(g_dtail.data(), 0, (size_t)n * W * sizeof(float),
                                       stream));
        concat_bwd_kernel<<<nblocks(n), kBwdThreads, 0, stream>>>(
            g_dcur.data(), da, W, g_xin, g_dtail.data(), n);
        if (i == 0) {
            run_module_bwd(const_cast<TMod&>(blocks[0]), g_dtail.data(), n,
                           g_dprev.data());
            add_inplace_kernel<<<nblocks(n * da), kBwdThreads, 0, stream>>>(
                g_xin, g_dprev.data(), n * da);
        } else {
            run_module_bwd(const_cast<TMod&>(blocks[i]), g_dtail.data(), n,
                           g_dcur.data());
        }
    }
    (void)x_in; (void)cat;
}

void Deform::Impl::finalize_grads() {
    auto fin = [&](TMod& t) {
        const size_t n = t.grad.size();
        if (!n) return;
        if (t.mod->param_precision() == tcnn::cpp::Precision::Fp16) {
            half_to_f32_kernel<<<nblocks((int)n), kBwdThreads, 0, stream>>>(
                reinterpret_cast<const __half*>(t.grad.data()), t.grad_f32.data(),
                (int)n);
        } else {
            XGS_CUDA_CHECK(cudaMemcpyAsync(t.grad_f32.data(), t.grad.data(),
                                           n * sizeof(float), cudaMemcpyDeviceToDevice,
                                           stream));
        }
    };
    fin(embed_fn); fin(flow_out); fin(mov_out);
    for (auto& b : flow_blocks) fin(b);
    for (auto& b : mov_blocks) fin(b);
    fin(w_xyz.net); fin(w_scaling.net); fin(w_axial.net); fin(w_density.net);
}

DeformGrads Deform::backward(const float* g_dxyz, const float* g_dscaling,
                             const float* g_drot, const float* g_ddens, int n) {
    Impl& I = *impl_;
    // forward 内部会把 batch 补齐到 256 的整数倍，反向需做同样处理
    const int np = ((n + 255) / 256) * 256;
    if (np != n) {
        auto pad = [&](const float* src, int ch) {
            GpuBuffer b((size_t)np * ch);
            XGS_CUDA_CHECK(cudaMemcpyAsync(b.data(), src, (size_t)n * ch * sizeof(float),
                                           cudaMemcpyDeviceToDevice, I.stream));
            XGS_CUDA_CHECK(cudaMemsetAsync(b.data() + (size_t)n * ch, 0,
                                           (size_t)(np - n) * ch * sizeof(float),
                                           I.stream));
            XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
            return b;
        };
        GpuBuffer a = pad(g_dxyz, 3), b = pad(g_dscaling, 3), c = pad(g_drot, 4),
                  e = pad(g_ddens, 1);
        DeformGrads big = backward_impl(a.data(), b.data(), c.data(), e.data(), np);
        DeformGrads out;
        out.n = n;
        out.d_input.reset((size_t)n * 3);
        XGS_CUDA_CHECK(cudaMemcpyAsync(out.d_input.data(), big.d_input.data(),
                                       (size_t)n * 3 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, I.stream));
        XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
        return out;
    }
    return backward_impl(g_dxyz, g_dscaling, g_drot, g_ddens, n);
}

DeformGrads Deform::backward_impl(const float* g_dxyz, const float* g_dscaling,
                                  const float* g_drot, const float* g_ddens, int n) {
    Impl& I = *impl_;
    if (!I.training) throw std::runtime_error("backward 需要先 set_training(true)");
    if (n != I.embed_fn.fwd_n) throw std::runtime_error("backward 的 n 必须与 forward 一致");

    const int W = I.W, ch_x = I.ch_x;

    // ---- warps ----
    I.ensure(I.g_hmov, (size_t)n * W);
    XGS_CUDA_CHECK(cudaMemsetAsync(I.g_hmov.data(), 0, (size_t)n * W * sizeof(float), I.stream));
    I.ensure(I.g_tmp, (size_t)n * W);

    // d_xyz：线性，无后处理
    I.warp_bwd(I.w_xyz, g_dxyz, n, I.g_tmp.data());
    add_inplace_kernel<<<nblocks(n * W), kBwdThreads, 0, I.stream>>>(
        I.g_hmov.data(), I.g_tmp.data(), n * W);

    // d_scaling
    I.warp_bwd(I.w_scaling, g_dscaling, n, I.g_tmp.data());
    add_inplace_kernel<<<nblocks(n * W), kBwdThreads, 0, I.stream>>>(
        I.g_hmov.data(), I.g_tmp.data(), n * W);

    // d_rotation → 轴角
    I.ensure(I.g_axial, (size_t)n * 3);
    axial_to_quat_bwd_kernel<<<nblocks(n), kBwdThreads, 0, I.stream>>>(
        I.b_axial.data(), I.b_quat.data(), g_drot, I.g_axial.data(), n, I.max_rot);
    I.warp_bwd(I.w_axial, I.g_axial.data(), n, I.g_tmp.data());
    add_inplace_kernel<<<nblocks(n * W), kBwdThreads, 0, I.stream>>>(
        I.g_hmov.data(), I.g_tmp.data(), n * W);

    // d_density（仅 enable_flow 时存在）
    I.ensure(I.g_flow, (size_t)n * W);
    if (I.enable_flow) {
        I.warp_bwd(I.w_density, g_ddens, n, I.g_flow.data());
    } else {
        XGS_CUDA_CHECK(cudaMemsetAsync(I.g_flow.data(), 0, (size_t)n * W * sizeof(float),
                                       I.stream));
    }

    // ---- 两个 skip-MLP 分支 ----
    if (getenv("XGS_DBG_DIM")) {
        auto dump = [&](const char* tag, const std::vector<TMod>& bl, const TMod& out) {
            std::fprintf(stderr, "[dim] %s: blocks=%zu  blocks[0].n_in=%d n_out=%d "
                         "n_out_real=%d | out.n_in=%d n_out=%d n_out_real=%d\n",
                         tag, bl.size(), bl[0].n_in, bl[0].n_out, bl[0].n_out_real,
                         out.n_in, out.n_out, out.n_out_real);
        };
        std::fprintf(stderr, "[dim] ch_x=%d ch_t=%d ch_p=%d W=%d\n", ch_x, I.ch_t, I.ch_p, W);
        dump("flow", I.flow_blocks, I.flow_out);
        if (I.has_phase_branch) dump("mov ", I.mov_blocks, I.mov_out);
        std::fprintf(stderr, "[dim] embed_fn n_in=%d n_out=%d n_out_real=%d\n",
                     I.embed_fn.n_in, I.embed_fn.n_out, I.embed_fn.n_out_real);
    }
    I.ensure(I.g_xemb, (size_t)n * ch_x);
    XGS_CUDA_CHECK(cudaMemsetAsync(I.g_xemb.data(), 0, (size_t)n * ch_x * sizeof(float),
                                   I.stream));
    I.ensure(I.g_mlp_in, (size_t)n * (ch_x + std::max(I.ch_t, I.ch_p)));
    I.ensure(I.g_dummy, (size_t)n * std::max(I.ch_t, I.ch_p));

    auto branch = [&](const std::vector<TMod>& blocks, const TMod& out,
                      const std::vector<GpuBuffer>& cat, const float* x_in,
                      const float* dL_dout, int emb_w) {
        const int da = blocks[0].n_in;              // = ch_x + emb_w
        XGS_CUDA_CHECK(cudaMemsetAsync(I.g_mlp_in.data(), 0,
                                       (size_t)n * da * sizeof(float), I.stream));
        I.skip_mlp_bwd(blocks, out, cat, x_in, n, ch_x, dL_dout, I.g_mlp_in.data());
        // 拆出 x_emb 部分（前 ch_x 列）累加到 g_xemb
        XGS_CUDA_CHECK(cudaMemsetAsync(I.g_dummy.data(), 0,
                                       (size_t)n * (da - ch_x) * sizeof(float),
                                       I.stream));
        concat_bwd_kernel<<<nblocks(n), kBwdThreads, 0, I.stream>>>(
            I.g_mlp_in.data(), ch_x, da - ch_x, I.g_xemb.data(), I.g_dummy.data(), n);
    };
    if (I.has_phase_branch)
        branch(I.mov_blocks, I.mov_out, I.mov_cat, I.mov_in.data(), I.g_hmov.data(),
               I.ch_p);
    branch(I.flow_blocks, I.flow_out, I.flow_cat, I.flow_in.data(), I.g_flow.data(),
           I.ch_t);

    // ---- hashgrid + scene_norm ----
    I.ensure(I.g_xnorm, (size_t)n * 3);
    I.run_module_bwd(I.embed_fn, I.g_xemb.data(), n, I.g_xnorm.data());

    DeformGrads out;
    out.n = n;
    out.d_input.reset((size_t)n * 3);
    I.ensure(I.g_dinput, (size_t)n * 3);
    XGS_CUDA_CHECK(cudaMemsetAsync(I.g_dinput.data(), 0, (size_t)n * 3 * sizeof(float),
                                   I.stream));
    scene_norm_bwd_kernel<<<nblocks(n * 3), kBwdThreads, 0, I.stream>>>(
        I.g_xnorm.data(), I.g_dinput.data(), n * 3,
        1.f / (I.scene_max - I.scene_min));

    I.finalize_grads();
    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));

    out.d_input.reset((size_t)n * 3);
    XGS_CUDA_CHECK(cudaMemcpyAsync(out.d_input.data(), I.g_dinput.data(),
                                   (size_t)n * 3 * sizeof(float),
                                   cudaMemcpyDeviceToDevice, I.stream));
    XGS_CUDA_CHECK(cudaStreamSynchronize(I.stream));
    return out;
}

size_t Deform::param_grad(const std::string& name, const float** f32,
                          const float** master) {
    Impl& I = *impl_;
    TMod* hit = nullptr;
    auto probe = [&](TMod& t) { if (t.name == name) hit = &t; };
    probe(I.embed_fn); probe(I.flow_out); probe(I.mov_out);
    for (auto& b : I.flow_blocks) probe(b);
    for (auto& b : I.mov_blocks) probe(b);
    probe(I.w_xyz.net); probe(I.w_scaling.net); probe(I.w_axial.net); probe(I.w_density.net);
    if (!hit) return 0;
    if (f32) *f32 = hit->grad_f32.data();
    if (master) *master = hit->params_f32.data();
    return hit->grad_f32.size();
}

}  // namespace xgs
