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

// Blockwise 8-bit AdamW: 1 threadblock (256 threads) owns one 256-param quantization group.
// Signed int8 first moment (scale = max|m|/127) and unsigned uint8 second moment (scale = max(v)/255).
__global__ void adamw_8bit(float* w, const float* grad, int8_t* m8, uint8_t* v8,
                           float* m_scale, float* v_scale, int begin, int n,
                           const float* scale, float lr, float wd) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int local_idx = blk * 256 + tid;
    const bool active = local_idx < n;
    const int i = begin + local_idx;

    float m_new = 0.f;
    float v_new = 0.f;
    if (active) {
        const float ms = m_scale[blk];
        const float vs = v_scale[blk];
        const float m_old = float(m8[local_idx]) * ms;
        const float v_old = float(v8[local_idx]) * vs;
        const float g = grad[i];
        m_new = 0.9f * m_old + 0.1f * g;
        v_new = 0.999f * v_old + 0.001f * g * g;
        w[i] = w[i] * (1.f - lr * wd) - scale[0] * m_new / (sqrtf(v_new) * scale[1] + 1.e-8f);
    }

    float abs_m = active ? fabsf(m_new) : 0.f;
    float max_v = active ? v_new : 0.f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        abs_m = fmaxf(abs_m, __shfl_xor_sync(0xffffffff, abs_m, offset));
        max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffff, max_v, offset));
    }
    __shared__ float s_m[8];
    __shared__ float s_v[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_m[warp] = abs_m;
        s_v[warp] = max_v;
    }
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_m[lane] : 0.f;
        float bv = (lane < 8) ? s_v[lane] : 0.f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, offset));
            bv = fmaxf(bv, __shfl_xor_sync(0xffffffff, bv, offset));
        }
        if (lane == 0) {
            s_m[0] = bm > 0.f ? bm / 127.f : 0.f;
            s_v[0] = bv > 0.f ? bv / 255.f : 0.f;
            m_scale[blk] = s_m[0];
            v_scale[blk] = s_v[0];
        }
    }
    __syncthreads();
    if (active) {
        const float ms_new = s_m[0];
        const float vs_new = s_v[0];
        int qm = ms_new > 0.f ? __float2int_rn(m_new / ms_new) : 0;
        int qv = vs_new > 0.f ? __float2int_rn(v_new / vs_new) : 0;
        qm = qm < -127 ? -127 : (qm > 127 ? 127 : qm);
        qv = qv < 0 ? 0 : (qv > 255 ? 255 : qv);
        m8[local_idx] = static_cast<int8_t>(qm);
        v8[local_idx] = static_cast<uint8_t>(qv);
    }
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
