// 验证：用 NVIDIA/tiny-cuda-nn 静态库（BSD-3）复算 HashGrid 编码，
// 与 Python 训练时（同一个 tcnn 库）的输出对比。
//
// 这证明「用现成轮子」可行：不需要自己实现 hashgrid / MLP。
//
// 构建：
//   nvcc -std=c++17 -O2 -arch=sm_75 \
//     -I${TCNN_ROOT}/include -I${TCNN_ROOT}/dependencies \
//     cpp.cpp ${TCNN_ROOT}/build/libtiny-cuda-nn.a -lcudart -o embed_check
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <json/json.hpp>
#include <tiny-cuda-nn/cpp_api.h>

using json = nlohmann::json;

static std::vector<char> read_all(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "打不开 %s\n", p.c_str()); std::exit(1); }
    return std::vector<char>((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "export/cpp_stage1";
    const int N = 4096;

    // --- 1. 读 model.json，取 embed_fn 的网络配置与张量 ---
    auto jbuf = read_all(dir + "/model.json");
    json M = json::parse(std::string(jbuf.begin(), jbuf.end()));
    const auto& enc = M.at("deform").at("embed_fn");
    const std::string cfg_str = enc.at("config").dump();
    const std::string tname = enc.at("tensor").get<std::string>();
    const auto& tinfo = M.at("tensors_bin").at("tensors").at(tname);
    const size_t n_params = tinfo.at("nbytes").get<size_t>() / sizeof(float);
    const size_t off = tinfo.at("offset").get<size_t>() / sizeof(float);
    std::printf("embed_fn config: %s\n", cfg_str.c_str());
    std::printf("params: %zu (offset %zu floats)\n", n_params, off);

    // --- 2. 读原始 tensors.bin 的对应片段 ---
    auto bin = read_all(dir + "/tensors.bin");
    const float* host_params = reinterpret_cast<const float*>(bin.data()) + off;

    // --- 3. 用 tcnn 静态库创建 encoding ---
    tcnn::cpp::set_cuda_device(0);
    json cfg = json::parse(cfg_str);
    std::unique_ptr<tcnn::cpp::Module> mod(
        tcnn::cpp::create_encoding(3, cfg, tcnn::cpp::Precision::Fp32));
    std::printf("created: n_input=%u n_output=%u n_params=%zu  (期望 %u / %zu)\n",
                mod->n_input_dims(), mod->n_output_dims(), mod->n_params(),
                enc.at("n_output_dims").get<unsigned>(), n_params);
    if (mod->n_params() != n_params) {
        std::fprintf(stderr, "参数数量不匹配\n");
        return 1;
    }

    // --- 4. 输入 / 输出缓冲 ---
    std::vector<float> h_in(N * 3), h_out(N * enc.at("n_output_dims").get<int>());
    std::ifstream fi(dir + "/golden/embed_in.bin", std::ios::binary);
    fi.read(reinterpret_cast<char*>(h_in.data()), N * 3 * sizeof(float));
    std::vector<float> h_ref(h_out.size());
    std::ifstream fo(dir + "/golden/embed_out.bin", std::ios::binary);
    fo.read(reinterpret_cast<char*>(h_ref.data()), h_ref.size() * sizeof(float));

    // tcnn 的 HashGrid 要求输入在 [0,1]：与 xray_gs 一致做 (x+150)/300 并 clamp
    for (int i = 0; i < N * 3; ++i) {
        float v = (h_in[i] - (-150.0f)) / 300.0f;
        h_in[i] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
    }

    float *d_in, *d_out, *d_params;
    cudaMalloc(&d_in, h_in.size() * sizeof(float));
    cudaMalloc(&d_out, h_out.size() * sizeof(float));
    cudaMalloc(&d_params, n_params * sizeof(float));
    cudaMemcpy(d_in, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_params, host_params, n_params * 4, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    mod->forward(stream, N, d_in, d_out, d_params, false);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost);

    // --- 5. 对比 ---
    double max_abs = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double d = std::fabs((double)h_out[i] - (double)h_ref[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    std::printf("\n=== HashGrid 编码对比（tcnn 静态库 vs Python 训练）===\n");
    std::printf("  max|diff| = %.3e\n", max_abs);
    std::printf("  mean|diff|= %.3e\n", sum_abs / h_out.size());
    const bool ok = max_abs < 1e-6;
    std::printf("\n[%s]\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
