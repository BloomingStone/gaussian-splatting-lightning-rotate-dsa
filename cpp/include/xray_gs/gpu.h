// 简易 GPU 缓冲 RAII（避免引入 libtorch 的 tensor 层）。
#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

namespace xgs {

#define XGS_CUDA_CHECK(expr)                                                     \
    do {                                                                         \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                         cudaGetErrorString(_e), __FILE__, __LINE__);            \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

/// 设备端 float32 缓冲（只负责申请/释放，不管形状语义）。
class GpuBuffer {
public:
    GpuBuffer() = default;
    explicit GpuBuffer(size_t n) { reset(n); }
    ~GpuBuffer() { release(); }

    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&& o) noexcept : ptr_(o.ptr_), n_(o.n_) {
        o.ptr_ = nullptr;
        o.n_ = 0;
    }
    GpuBuffer& operator=(GpuBuffer&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_;
            n_ = o.n_;
            o.ptr_ = nullptr;
            o.n_ = 0;
        }
        return *this;
    }

    void reset(size_t n) {
        release();
        if (n == 0) return;
        XGS_CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(float)));
        n_ = n;
    }
    void release() {
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        n_ = 0;
    }

    float* data() { return ptr_; }
    const float* data() const { return ptr_; }
    size_t size() const { return n_; }
    float* operator+(size_t off) { return ptr_ + off; }

    void upload(const float* host, size_t n) {
        if (n > n_) throw std::runtime_error("GpuBuffer::upload 越界");
        XGS_CUDA_CHECK(cudaMemcpy(ptr_, host, n * sizeof(float),
                                  cudaMemcpyHostToDevice));
    }
    void download(float* host, size_t n) const {
        if (n > n_) throw std::runtime_error("GpuBuffer::download 越界");
        XGS_CUDA_CHECK(cudaMemcpy(host, ptr_, n * sizeof(float),
                                  cudaMemcpyDeviceToHost));
    }

private:
    float* ptr_ = nullptr;
    size_t n_ = 0;
};

/// 一段 tcnn 模块 + 它的参数缓冲。
struct TcnnModule;

}  // namespace xgs
