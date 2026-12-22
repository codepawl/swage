// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}
inline void check_blas(cublasStatus_t status, const char* tag, int a, int b, int k) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        cudaError_t cuda_err = cudaPeekAtLastError();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        char buf[384];
        std::snprintf(buf, sizeof(buf), "%s (%s: a=%d b=%d k=%d cuda=%s free=%.1fMB)",
                      cublasGetStatusString(status), tag, a, b, k,
                      cudaGetErrorString(cuda_err),
                      double(free_b) / (1024.0 * 1024.0));
        throw std::runtime_error(buf);
    }
}
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
int blocks(int n) { return (n - 1) / 256 + 1; }

// One update across the contiguous trainable suffix of all layers.
__global__ void adamw(float* w, const float* grad, float* m, float* v,
                      int begin, int n, const float* scale, float lr, float wd) {
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float mean = m[i] = 0.9f * m[i] + 0.1f * g;
    float var = v[i] = 0.999f * v[i] + 0.001f * g * g;
    w[i] = w[i] * (1.f - lr * wd) - scale[0] * mean / (sqrtf(var) * scale[1] + 1.e-8f);
}

template<class T> struct Buffer {
    T* p = nullptr;
    size_t capacity = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : p(other.p), capacity(other.capacity) {
        other.p = nullptr;
        other.capacity = 0;
    }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            if (p) cudaFree(p);
            p = other.p;
            capacity = other.capacity;
            other.p = nullptr;
            other.capacity = 0;
        }
        return *this;
    }
    ~Buffer() { if (p) cudaFree(p); }
    void reserve(size_t n) {
        if (capacity >= n) return;
        if (p) check(cudaFree(p));
        p = nullptr;
        capacity = 0;
        check(cudaMalloc(&p, n * sizeof(T)));
        capacity = n;
    }
};

template<class F> const char* guarded(F fn) {
    static thread_local char error[512];
    try {
        fn();
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
        return error;
    }
}
} // namespace
