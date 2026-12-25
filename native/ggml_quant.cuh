// SPDX-License-Identifier: MIT
// Native GGML Q8_0, Q4_K, and Q6_K dequantization, BF16 expand, and decode GEMV CUDA kernels.
// Block layouts match ggml / llama.cpp and rust/src/gguf.rs bit-for-bit.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ggml_cuda {

constexpr int GGML_TYPE_Q8_0 = 8;
constexpr int GGML_TYPE_Q4_K = 12;
constexpr int GGML_TYPE_Q6_K = 14;
constexpr int GGML_TYPE_MXFP4 = 39;

constexpr int QK8_0 = 32;
constexpr int Q8_0_BLOCK_BYTES = 34;

constexpr int QK_MXFP4 = 32;
constexpr int MXFP4_BLOCK_BYTES = 17;

constexpr int QK_K = 256;
constexpr int Q4_K_BLOCK_BYTES = 144;
constexpr int Q6_K_BLOCK_BYTES = 210;

__device__ __forceinline__ float ue8m0_to_f32(uint8_t exp_byte) {
    const uint32_t bits = (exp_byte == 0) ? 0x00400000u : (uint32_t(exp_byte) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float fp4_e2m1_lut(int nibble) {
    constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nibble & 0x0F];
}

__device__ __forceinline__ float f16_bits_to_f32(uint8_t lo, uint8_t hi) {
    __half_raw raw;
    raw.x = static_cast<unsigned short>(uint16_t(lo) | (uint16_t(hi) << 8));
    return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// ---------------------------------------------------------------------------
// Q8_0 (32 elems, 34 bytes: f16 d, int8 qs[32])
// ---------------------------------------------------------------------------
__global__ void gemv_q8_0(const uint8_t* w, const float* x, float* y, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= rows) return;
    const int lane = threadIdx.x & 31;
    const int num_blocks = cols >> 5;
    const size_t row_bytes = size_t(num_blocks) * Q8_0_BLOCK_BYTES;
    const uint8_t* row_ptr = w + size_t(warp) * row_bytes;

    float sum = 0.f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_ptr + size_t(b) * Q8_0_BLOCK_BYTES;
        const float d = f16_bits_to_f32(blk[0], blk[1]);
        const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
        sum = fmaf(d * float(q), x[size_t(b) * 32 + lane], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp] = sum;
}

__global__ void expand_q8_0_bf16(const uint8_t* w, __nv_bfloat16* dst, int rows, int cols) {
    const int num_blocks = cols >> 5;
    const int total_blocks = rows * num_blocks;
    const int block_index = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* blk = w + size_t(block_index) * Q8_0_BLOCK_BYTES;
    const float d = f16_bits_to_f32(blk[0], blk[1]);
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
    dst[size_t(block_index) * 32 + lane] = __float2bfloat16_rn(d * float(q));
}

// ---------------------------------------------------------------------------
// Q4_K (256 elems, 144 bytes: f16 d, f16 dmin, uint8 scales[12], uint8 qs[128])
// ---------------------------------------------------------------------------
__global__ void gemv_q4_k(const uint8_t* w, const float* x, float* y, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= rows) return;
    const int lane = threadIdx.x & 31;
    const int num_blocks = cols >> 8;
    const size_t row_bytes = size_t(num_blocks) * Q4_K_BLOCK_BYTES;
    const uint8_t* row_ptr = w + size_t(warp) * row_bytes;

    float sum = 0.f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_ptr + size_t(b) * Q4_K_BLOCK_BYTES;
        const float base_scale = f16_bits_to_f32(blk[0], blk[1]);
        const float base_min = f16_bits_to_f32(blk[2], blk[3]);
        const uint8_t* scales = blk + 4;
        const uint8_t* quants = blk + 16;
        const float* x_blk = x + size_t(b) * QK_K;

        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            uint8_t sc1 = 0, min1 = 0, sc2 = 0, min2 = 0;
            get_scale_min_k4(group * 2, scales, sc1, min1);
            get_scale_min_k4(group * 2 + 1, scales, sc2, min2);
            const float d1 = base_scale * float(sc1);
            const float m1 = base_min * float(min1);
            const float d2 = base_scale * float(sc2);
            const float m2 = base_min * float(min2);
            const uint8_t qbyte = quants[group * 32 + lane];
            const float w_lo = d1 * float(qbyte & 0x0Fu) - m1;
            const float w_hi = d2 * float(qbyte >> 4) - m2;
            sum = fmaf(w_lo, x_blk[group * 64 + lane], sum);
            sum = fmaf(w_hi, x_blk[group * 64 + 32 + lane], sum);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp] = sum;
}

__global__ void expand_q4_k_bf16(const uint8_t* w, __nv_bfloat16* dst, int rows, int cols) {
    const int num_blocks = cols >> 8;
    const int total_blocks = rows * num_blocks;
    const int block_index = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* blk = w + size_t(block_index) * Q4_K_BLOCK_BYTES;
    const float base_scale = f16_bits_to_f32(blk[0], blk[1]);
    const float base_min = f16_bits_to_f32(blk[2], blk[3]);
    const uint8_t* scales = blk + 4;
    const uint8_t* quants = blk + 16;
    __nv_bfloat16* out_blk = dst + size_t(block_index) * QK_K;

    #pragma unroll
    for (int group = 0; group < 4; ++group) {
        uint8_t sc1 = 0, min1 = 0, sc2 = 0, min2 = 0;
        get_scale_min_k4(group * 2, scales, sc1, min1);
        get_scale_min_k4(group * 2 + 1, scales, sc2, min2);
        const float d1 = base_scale * float(sc1);
        const float m1 = base_min * float(min1);
        const float d2 = base_scale * float(sc2);
        const float m2 = base_min * float(min2);
        const uint8_t qbyte = quants[group * 32 + lane];
        out_blk[group * 64 + lane] = __float2bfloat16_rn(d1 * float(qbyte & 0x0Fu) - m1);
        out_blk[group * 64 + 32 + lane] = __float2bfloat16_rn(d2 * float(qbyte >> 4) - m2);
    }
}

// ---------------------------------------------------------------------------
// Q6_K (256 elems, 210 bytes: uint8 ql[128], uint8 qh[64], int8 scales[16], f16 d)
// ---------------------------------------------------------------------------
__global__ void gemv_q6_k(const uint8_t* w, const float* x, float* y, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= rows) return;
    const int lane = threadIdx.x & 31;
    const int num_blocks = cols >> 8;
    const size_t row_bytes = size_t(num_blocks) * Q6_K_BLOCK_BYTES;
    const uint8_t* row_ptr = w + size_t(warp) * row_bytes;
    const int is_off = lane >> 4;

    float sum = 0.f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_ptr + size_t(b) * Q6_K_BLOCK_BYTES;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
        const float base_scale = f16_bits_to_f32(blk[208], blk[209]);
        const float* x_blk = x + size_t(b) * QK_K;

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const int ql_base = half_idx * 64;
            const int qh_base = half_idx * 32;
            const int sc_base = half_idx * 8;
            const int out_base = half_idx * 128;
            const uint8_t ql0 = ql[ql_base + lane];
            const uint8_t ql1 = ql[ql_base + lane + 32];
            const uint8_t qh0 = qh[qh_base + lane];
            const int q1 = int((ql0 & 0x0Fu) | ((qh0 & 3u) << 4)) - 32;
            const int q2 = int((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32;
            const int q3 = int((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32;
            const int q4 = int((ql1 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32;
            sum = fmaf(base_scale * float(scales[sc_base + is_off]) * float(q1), x_blk[out_base + lane], sum);
            sum = fmaf(base_scale * float(scales[sc_base + is_off + 2]) * float(q2), x_blk[out_base + lane + 32], sum);
            sum = fmaf(base_scale * float(scales[sc_base + is_off + 4]) * float(q3), x_blk[out_base + lane + 64], sum);
            sum = fmaf(base_scale * float(scales[sc_base + is_off + 6]) * float(q4), x_blk[out_base + lane + 96], sum);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp] = sum;
}

__global__ void expand_q6_k_bf16(const uint8_t* w, __nv_bfloat16* dst, int rows, int cols) {
    const int num_blocks = cols >> 8;
    const int total_blocks = rows * num_blocks;
    const int block_index = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int is_off = lane >> 4;
    const uint8_t* blk = w + size_t(block_index) * Q6_K_BLOCK_BYTES;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float base_scale = f16_bits_to_f32(blk[208], blk[209]);
    __nv_bfloat16* out_blk = dst + size_t(block_index) * QK_K;

    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int ql_base = half_idx * 64;
        const int qh_base = half_idx * 32;
        const int sc_base = half_idx * 8;
        const int out_base = half_idx * 128;
        const uint8_t ql0 = ql[ql_base + lane];
        const uint8_t ql1 = ql[ql_base + lane + 32];
        const uint8_t qh0 = qh[qh_base + lane];
        const int q1 = int((ql0 & 0x0Fu) | ((qh0 & 3u) << 4)) - 32;
        const int q2 = int((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32;
        const int q3 = int((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32;
        const int q4 = int((ql1 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32;
        out_blk[out_base + lane] = __float2bfloat16_rn(base_scale * float(scales[sc_base + is_off]) * float(q1));
        out_blk[out_base + lane + 32] = __float2bfloat16_rn(base_scale * float(scales[sc_base + is_off + 2]) * float(q2));
        out_blk[out_base + lane + 64] = __float2bfloat16_rn(base_scale * float(scales[sc_base + is_off + 4]) * float(q3));
        out_blk[out_base + lane + 96] = __float2bfloat16_rn(base_scale * float(scales[sc_base + is_off + 6]) * float(q4));
    }
}

// ---------------------------------------------------------------------------
// MXFP4 (32 elems, 17 bytes: uint8 e8m0 scale, uint8 qs[16] packed E2M1 nibbles)
// ---------------------------------------------------------------------------
__global__ void gemv_mxfp4(const uint8_t* w, const float* x, float* y, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= rows) return;
    const int lane = threadIdx.x & 31;
    const int num_blocks = cols >> 5;
    const size_t row_bytes = size_t(num_blocks) * MXFP4_BLOCK_BYTES;
    const uint8_t* row_ptr = w + size_t(warp) * row_bytes;
    const int nibble_byte_idx = lane & 15;
    const bool is_high = lane >= 16;

    float sum = 0.f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_ptr + size_t(b) * MXFP4_BLOCK_BYTES;
        const float scale = ue8m0_to_f32(blk[0]);
        const uint8_t byte = blk[1 + nibble_byte_idx];
        const int nibble = is_high ? (byte >> 4) : (byte & 0x0F);
        sum = fmaf(scale * fp4_e2m1_lut(nibble), x[size_t(b) * QK_MXFP4 + lane], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) y[warp] = sum;
}

__global__ void expand_mxfp4_bf16(const uint8_t* w, __nv_bfloat16* dst, int rows, int cols) {
    const int num_blocks = cols >> 5;
    const int total_blocks = rows * num_blocks;
    const int block_index = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (block_index >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* blk = w + size_t(block_index) * MXFP4_BLOCK_BYTES;
    const float scale = ue8m0_to_f32(blk[0]);
    const uint8_t byte = blk[1 + (lane & 15)];
    const int nibble = (lane >= 16) ? (byte >> 4) : (byte & 0x0F);
    dst[size_t(block_index) * QK_MXFP4 + lane] = __float2bfloat16_rn(scale * fp4_e2m1_lut(nibble));
}

inline int block_elements(int ggml_type) {
    if (ggml_type == GGML_TYPE_Q8_0) return QK8_0;
    if (ggml_type == GGML_TYPE_MXFP4) return QK_MXFP4;
    if (ggml_type == GGML_TYPE_Q4_K || ggml_type == GGML_TYPE_Q6_K) return QK_K;
    return 0;
}

inline size_t block_bytes(int ggml_type) {
    if (ggml_type == GGML_TYPE_Q8_0) return Q8_0_BLOCK_BYTES;
    if (ggml_type == GGML_TYPE_MXFP4) return MXFP4_BLOCK_BYTES;
    if (ggml_type == GGML_TYPE_Q4_K) return Q4_K_BLOCK_BYTES;
    if (ggml_type == GGML_TYPE_Q6_K) return Q6_K_BLOCK_BYTES;
    return 0;
}

inline void launch_gemv(int ggml_type, const uint8_t* w, const float* x, float* y,
                        int rows, int cols, cudaStream_t stream) {
    // 4 warps per 128-thread block -> 4 output rows per block
    const int grid = (rows + 3) / 4;
    if (ggml_type == GGML_TYPE_Q8_0) {
        gemv_q8_0<<<grid, 128, 0, stream>>>(w, x, y, rows, cols);
    } else if (ggml_type == GGML_TYPE_MXFP4) {
        gemv_mxfp4<<<grid, 128, 0, stream>>>(w, x, y, rows, cols);
    } else if (ggml_type == GGML_TYPE_Q4_K) {
        gemv_q4_k<<<grid, 128, 0, stream>>>(w, x, y, rows, cols);
    } else if (ggml_type == GGML_TYPE_Q6_K) {
        gemv_q6_k<<<grid, 128, 0, stream>>>(w, x, y, rows, cols);
    } else {
        throw std::invalid_argument("Unsupported GGML type for launch_gemv");
    }
}

inline void launch_expand_bf16(int ggml_type, const uint8_t* w, __nv_bfloat16* dst,
                               int rows, int cols, cudaStream_t stream) {
    const int blk_elems = block_elements(ggml_type);
    if (blk_elems == 0 || (cols % blk_elems) != 0) {
        throw std::invalid_argument("Invalid GGML type or unaligned cols for launch_expand_bf16");
    }
    const int total_blocks = rows * (cols / blk_elems);
    const int grid = (total_blocks + 3) / 4;
    if (ggml_type == GGML_TYPE_Q8_0) {
        expand_q8_0_bf16<<<grid, 128, 0, stream>>>(w, dst, rows, cols);
    } else if (ggml_type == GGML_TYPE_MXFP4) {
        expand_mxfp4_bf16<<<grid, 128, 0, stream>>>(w, dst, rows, cols);
    } else if (ggml_type == GGML_TYPE_Q4_K) {
        expand_q4_k_bf16<<<grid, 128, 0, stream>>>(w, dst, rows, cols);
    } else if (ggml_type == GGML_TYPE_Q6_K) {
        expand_q6_k_bf16<<<grid, 128, 0, stream>>>(w, dst, rows, cols);
    } else {
        throw std::invalid_argument("Unsupported GGML type for launch_expand_bf16");
    }
}

} // namespace ggml_cuda
