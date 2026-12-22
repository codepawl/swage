// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_bf16.h>

// NormalFloat4 with one BF16 absmax per consecutive group of 64 weights.
// The earlier element occupies the high nibble, matching bitsandbytes.
namespace nf4 {
using B = __nv_bfloat16;
__device__ constexpr float levels[16] = {
    -1.f, -.696192801f, -.525073051f, -.394917488f, -.284441382f, -.184773430f, -.0910500363f, 0.f,
    .0795802996f, .160930201f, .246112302f, .337915242f, .440709829f, .562617004f, .722956836f, 1.f
};

__device__ int nearest(float x) {
    int i=0;
    #pragma unroll
    for (int step=8;step;step>>=1) {
        int j=i+step;
        if (x > .5f*(levels[j-1]+levels[j])) i=j;
    }
    return i;
}

// A warp owns one quantization block. A zero block maps to exact zero.
__global__ void pack(const __nv_bfloat162* src, unsigned char* codes, B* scales, int pairs, int* invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pairs) return;
    float2 v=__bfloat1622float2(src[i]);
    if (!isfinite(v.x) || !isfinite(v.y)) atomicExch(invalid,1);
    float a=fmaxf(fabsf(v.x),fabsf(v.y));
    for(int d=16;d;d>>=1) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
    // The maximum is an absolute input value, so BF16 stores it exactly.
    // Keep normalization, nearest-level selection and expansion in FP32.
    if (!(i%32)) scales[i/32]=__float2bfloat16_rn(a);
    float inv=a>0 ? 1.f/a : 0.f;
    codes[i]=(nearest(v.x*inv)<<4)|nearest(v.y*inv);
}

// Each half warp holds the 16 FP32 levels. Keep all lanes active through
// the last shuffle, including tails smaller than one codebook.
__global__ void expand(const unsigned* codes,const B* scales,uint4* dst,int vectors) {
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned packed=index<vectors ? codes[index] : 0;
    const float scale=index<vectors ? __bfloat162float(scales[index/8]) : 0.f;
    const float level=levels[threadIdx.x&15];
    uint4 out;
    unsigned* bits=reinterpret_cast<unsigned*>(&out);
    #pragma unroll
    for (int pair=0;pair<4;++pair) {
        unsigned byte=packed>>(8*pair);
        float x=__shfl_sync(0xffffffff,level,(byte>>4)&15);
        float y=__shfl_sync(0xffffffff,level,byte&15);
        __nv_bfloat162_raw values=__floats2bfloat162_rn(x*scale,y*scale);
        bits[pair]=unsigned(values.x) | (unsigned(values.y)<<16);
    }
    if (index<vectors) dst[index]=out;
}

// Fused NF4-64 matrix-vector multiply for single-token decode (rows x cols) * (cols).
// One warp owns ROWS output rows and holds the 16-entry codebook in registers, issuing
// vectorized uint4 code reads (streaming __ldcs when ROWS >= 8 so weights do not evict x)
// and float4 __ldg activation reads to maximize HBM bandwidth.
// Requires cols % 64 == 0 (enforced by caller) and 16-byte aligned codes/x pointers.
template<int ROWS, bool USE_LDCS>
__global__ void gemv(const unsigned* codes, const B* scales, const float* x,
                     float* out, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int row_base = warp * ROWS;
    if (row_base >= rows) return;
    const int lane = threadIdx.x & 31;
    const float level = levels[lane & 15];
    const int vec4_count = cols >> 5;
    const int groups = cols >> 6;
    const uint4* codes4 = reinterpret_cast<const uint4*>(codes);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[ROWS];
    #pragma unroll
    for (int k = 0; k < ROWS; ++k) acc[k] = 0.f;

    for (int base_vec4 = 0; base_vec4 < vec4_count; base_vec4 += 32) {
        const int v = base_vec4 + lane;
        const bool active = v < vec4_count;
        uint4 packed[ROWS];
        float scale[ROWS];
        #pragma unroll
        for (int k = 0; k < ROWS; ++k) {
            const int row = row_base + k;
            if (active && row < rows) {
                if constexpr (USE_LDCS) {
                    packed[k] = __ldcs(codes4 + size_t(row) * vec4_count + v);
                    scale[k] = __bfloat162float(__ldcs(scales + size_t(row) * groups + (v >> 1)));
                } else {
                    packed[k] = codes4[size_t(row) * vec4_count + v];
                    scale[k] = __bfloat162float(scales[size_t(row) * groups + (v >> 1)]);
                }
            } else {
                packed[k] = make_uint4(0u, 0u, 0u, 0u);
                scale[k] = 0.f;
            }
        }
        float dot[ROWS];
        #pragma unroll
        for (int k = 0; k < ROWS; ++k) dot[k] = 0.f;
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            const float4 x_lo = active ? __ldg(x4 + size_t(v) * 8 + word * 2) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 x_hi = active ? __ldg(x4 + size_t(v) * 8 + word * 2 + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int k = 0; k < ROWS; ++k) {
                const unsigned w = word == 0 ? packed[k].x : (word == 1 ? packed[k].y : (word == 2 ? packed[k].z : packed[k].w));
                const float w0 = __shfl_sync(0xffffffff, level, (w >> 4) & 15u);
                const float w1 = __shfl_sync(0xffffffff, level, w & 15u);
                const float w2 = __shfl_sync(0xffffffff, level, (w >> 12) & 15u);
                const float w3 = __shfl_sync(0xffffffff, level, (w >> 8) & 15u);
                const float w4 = __shfl_sync(0xffffffff, level, (w >> 20) & 15u);
                const float w5 = __shfl_sync(0xffffffff, level, (w >> 16) & 15u);
                const float w6 = __shfl_sync(0xffffffff, level, (w >> 28) & 15u);
                const float w7 = __shfl_sync(0xffffffff, level, (w >> 24) & 15u);
                float local = fmaf(w0, x_lo.x, fmaf(w1, x_lo.y, fmaf(w2, x_lo.z, w3 * x_lo.w)));
                local = fmaf(w4, x_hi.x, fmaf(w5, x_hi.y, fmaf(w6, x_hi.z, fmaf(w7, x_hi.w, local))));
                dot[k] += local;
            }
        }
        #pragma unroll
        for (int k = 0; k < ROWS; ++k) {
            acc[k] = fmaf(dot[k], scale[k], acc[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; ++k) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[k] += __shfl_xor_sync(0xffffffff, acc[k], offset);
        }
    }
    if (!lane) {
        #pragma unroll
        for (int k = 0; k < ROWS; ++k) {
            const int row = row_base + k;
            if (row < rows) out[row] = acc[k];
        }
    }
}

// Software-pipelined direct-register NF4-64 GEMM for small-M verification (m = 2..8).
// Uses PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with 0 B shared memory,
// 0 __syncthreads(), N_TILES=1 (8 rows/warp, 32 rows/CTA), K_STEP=128 uint4 prefetches,
// L1-cached __ldg scales, and one absmax scale FMA per 64 weights.
// Larger counts (m = 9..16) are processed in chunks of up to 8 tokens.
// Input x is row-major [m, cols]; output out is row-major [m, rows].
// Requires cols % 64 == 0 (enforced by caller) and 16-byte aligned codes/x pointers.
__global__ void gemm_mma_small_m(const unsigned* codes, const B* scales, const float* x,
                                 float* out, int m, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int row_base = warp * 8;
    if (row_base >= rows) return;

    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int t_ig = lane & 3;
    const unsigned level_bf16 = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(levels[lane & 15])));
    const int vec4_count = cols >> 5;
    const int groups = cols >> 6;
    const uint4* codes4 = reinterpret_cast<const uint4*>(codes);
    const float2* x2 = reinterpret_cast<const float2*>(x);

    const int w_row = row_base + group_id;
    const int row0 = row_base + 2 * t_ig;
    const int row1 = row0 + 1;
    const int tok0 = group_id;
    const bool has_tok0 = tok0 < m;

    float acc0 = 0.f;
    float acc1 = 0.f;

    auto load_w = [&](int k_base_val) -> uint4 {
        const int k_vec4 = (k_base_val >> 5) + t_ig;
        return (w_row < rows && k_vec4 < vec4_count)
            ? __ldcs(codes4 + size_t(w_row) * vec4_count + k_vec4)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_a = [&](int tok, bool valid, int col_even) -> unsigned {
        if (!valid) return 0u;
        const float2 v = __ldg(x2 + ((size_t(tok) * cols + col_even) >> 1));
        const __nv_bfloat162 pair = __floats2bfloat162_rn(v.x, v.y);
        return *reinterpret_cast<const unsigned*>(&pair);
    };
    auto run_group = [&](const uint4& cur_packed, int group_k_base, int group_idx, int lane_base) {
        const float s0 = (row0 < rows) ? __bfloat162float(__ldg(scales + size_t(row0) * groups + group_idx)) : 0.f;
        const float s1 = (row1 < rows) ? __bfloat162float(__ldg(scales + size_t(row1) * groups + group_idx)) : 0.f;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src_lane = (group_id << 2) | (lane_base + (ks >> 1));
            const unsigned lo = __shfl_sync(0xffffffff, (ks & 1) ? cur_packed.z : cur_packed.x, src_lane);
            const unsigned hi = __shfl_sync(0xffffffff, (ks & 1) ? cur_packed.w : cur_packed.y, src_lane);
            const int col0 = group_k_base + ks * 16 + 2 * t_ig;
            const unsigned a0 = load_a(tok0, has_tok0, col0);
            const unsigned a2 = load_a(tok0, has_tok0, col0 + 8);
            const unsigned byte0 = (lo >> (8 * t_ig)) & 0xffu;
            const unsigned byte1 = (hi >> (8 * t_ig)) & 0xffu;
            const unsigned b0 = __shfl_sync(0xffffffff, level_bf16, (byte0 >> 4) & 15u)
                              | (__shfl_sync(0xffffffff, level_bf16, byte0 & 15u) << 16);
            const unsigned b1 = __shfl_sync(0xffffffff, level_bf16, (byte1 >> 4) & 15u)
                              | (__shfl_sync(0xffffffff, level_bf16, byte1 & 15u) << 16);
            const unsigned zero = 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(zero), "r"(a2), "r"(zero), "r"(b0), "r"(b1));
        }
        acc0 = fmaf(d0, s0, acc0);
        acc1 = fmaf(d1, s1, acc1);
    };

    uint4 cur_packed = load_w(0);
    for (int k_base = 0; k_base < cols; k_base += 128) {
        const uint4 next_packed = (k_base + 128 < cols) ? load_w(k_base + 128) : make_uint4(0u, 0u, 0u, 0u);
        const int g0 = k_base >> 6;
        run_group(cur_packed, k_base, g0, 0);
        if (k_base + 64 < cols) {
            run_group(cur_packed, k_base + 64, g0 + 1, 2);
        }
        cur_packed = next_packed;
    }

    if (has_tok0) {
        if (row0 < rows) out[size_t(tok0) * rows + row0] = acc0;
        if (row1 < rows) out[size_t(tok0) * rows + row1] = acc1;
    }
}

inline void launch_gemm_small_m(const unsigned* codes, const B* scales, const float* x,
                                float* out, int m, int rows, int cols, cudaStream_t stream) {
    const int grid = (rows + 31) / 32;
    for (int offset = 0; offset < m; offset += 8) {
        const int chunk = (m - offset) < 8 ? (m - offset) : 8;
        gemm_mma_small_m<<<grid, 128, 0, stream>>>(
            codes, scales, x + size_t(offset) * cols, out + size_t(offset) * rows, chunk, rows, cols);
    }
}
} // namespace nf4
