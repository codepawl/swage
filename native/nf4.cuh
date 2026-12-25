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

__device__ __forceinline__ unsigned pack4_bytes(unsigned char b0, unsigned char b1,
                                                unsigned char b2, unsigned char b3) {
    return unsigned(b0) | (unsigned(b1) << 8) | (unsigned(b2) << 16) | (unsigned(b3) << 24);
}

// Repacks row-major NF4 bytes into 8x128 Marlin-interleaved uint4 tiles so every warp
// reads 512 B coalesced with zero lo/hi shuffles in gemm_mma_marlin and gemv_marlin.
// Grid: (cols >> 7, rt_count), Block: 32 threads (1 warp per 8x128 tile).
__global__ void repack_to_marlin(const unsigned char* src, uint4* dst,
                                 int rt_start, int rt_count, int cols) {
    const int lane = threadIdx.x;
    const int group_id = lane >> 2;
    const int t_ig = lane & 3;
    const int kt = blockIdx.x;
    const int rt_local = blockIdx.y;
    if (rt_local >= rt_count) return;
    const int num_k_tiles = cols >> 7;
    const int row = (rt_start + rt_local) * 8 + group_id;
    const unsigned char* row_src = src + size_t(row) * (cols >> 1) + size_t(kt) * 64;
    uint4 out;
    out.x = pack4_bytes(row_src[0 + t_ig], row_src[4 + t_ig], row_src[8 + t_ig], row_src[12 + t_ig]);
    out.y = pack4_bytes(row_src[16 + t_ig], row_src[20 + t_ig], row_src[24 + t_ig], row_src[28 + t_ig]);
    out.z = pack4_bytes(row_src[32 + t_ig], row_src[36 + t_ig], row_src[40 + t_ig], row_src[44 + t_ig]);
    out.w = pack4_bytes(row_src[48 + t_ig], row_src[52 + t_ig], row_src[56 + t_ig], row_src[60 + t_ig]);
    dst[(size_t(rt_local) * num_k_tiles + kt) * 32 + lane] = out;
}

// Expands Marlin-interleaved 8x128 NF4 tiles back into row-major BF16 weights for prefill.
// Grid: (cols >> 7, rows >> 3), Block: 32 threads (1 warp per 8x128 tile).
__global__ void expand_marlin(const uint4* codes4, const B* scales, __nv_bfloat162* dst,
                              int rows, int cols) {
    __shared__ __nv_bfloat162 tile[8][64];
    const int lane = threadIdx.x;
    const int group_id = lane >> 2;
    const int t_ig = lane & 3;
    const int kt = blockIdx.x;
    const int rt = blockIdx.y;
    const int num_k_tiles = cols >> 7;
    const int groups = cols >> 6;
    const int row = rt * 8 + group_id;
    const uint4 packed = codes4[(size_t(rt) * num_k_tiles + kt) * 32 + lane];
    const float scale0 = __bfloat162float(scales[size_t(row) * groups + kt * 2]);
    const float scale1 = __bfloat162float(scales[size_t(row) * groups + kt * 2 + 1]);
    const float level = levels[lane & 15];
    #pragma unroll
    for (int word = 0; word < 4; ++word) {
        const unsigned packed_word = (word == 0) ? packed.x : ((word == 1) ? packed.y : ((word == 2) ? packed.z : packed.w));
        const float scale = (word < 2) ? scale0 : scale1;
        #pragma unroll
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            const unsigned byte = (packed_word >> (byte_idx * 8)) & 0xffu;
            const float x0 = __shfl_sync(0xffffffff, level, (byte >> 4) & 15u);
            const float x1 = __shfl_sync(0xffffffff, level, byte & 15u);
            tile[group_id][word * 16 + byte_idx * 4 + t_ig] =
                __floats2bfloat162_rn(x0 * scale, x1 * scale);
        }
    }
    __syncwarp();
    const int vec_idx = lane & 15;
    const int row_half = lane >> 4;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int r_local = iter * 2 + row_half;
        uint4* row_dst = reinterpret_cast<uint4*>(
            dst + size_t(rt * 8 + r_local) * (cols >> 1) + size_t(kt) * 64);
        row_dst[vec_idx] = reinterpret_cast<const uint4*>(tile[r_local])[vec_idx];
    }
}

// Single-token GEMV on Marlin-interleaved 8x128 NF4 tiles.
// Grid: ((rows >> 3) + 3) / 4, Block: 128 threads (4 warps; 1 strip of 8 rows per warp).
__global__ void gemv_marlin(const uint4* codes4, const B* scales, const float* x,
                            float* out, int rows, int cols) {
    const int rt = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_row_tiles = rows >> 3;
    if (rt >= num_row_tiles) return;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int t_ig = lane & 3;
    const int row = rt * 8 + group_id;
    const int num_k_tiles = cols >> 7;
    const int groups = cols >> 6;
    const float level = levels[lane & 15];
    const float2* x2 = reinterpret_cast<const float2*>(x);
    const uint4* strip = codes4 + size_t(rt) * num_k_tiles * 32;
    const B* row_scales = scales + size_t(row) * groups;

    float acc = 0.f;
    uint4 cur = __ldcs(strip + lane);
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const uint4 next = (kt + 1 < num_k_tiles) ? __ldcs(strip + size_t(kt + 1) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        const float scale0 = __bfloat162float(__ldg(row_scales + kt * 2));
        const float scale1 = __bfloat162float(__ldg(row_scales + kt * 2 + 1));
        const int x_base = kt * 64 + t_ig;
        float dot0 = 0.f;
        float dot1 = 0.f;
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            const unsigned packed_word = (word == 0) ? cur.x : ((word == 1) ? cur.y : ((word == 2) ? cur.z : cur.w));
            #pragma unroll
            for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
                const unsigned byte = (packed_word >> (byte_idx * 8)) & 0xffu;
                const float w0 = __shfl_sync(0xffffffff, level, (byte >> 4) & 15u);
                const float w1 = __shfl_sync(0xffffffff, level, byte & 15u);
                const float2 xv = __ldg(x2 + x_base + word * 16 + byte_idx * 4);
                const float prod = fmaf(w0, xv.x, w1 * xv.y);
                if (word < 2) dot0 += prod;
                else dot1 += prod;
            }
        }
        acc = fmaf(dot0, scale0, acc);
        acc = fmaf(dot1, scale1, acc);
        cur = next;
    }
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (t_ig == 0) out[row] = acc;
}

#ifndef SWAGE_MARLIN_PAIR_LUT
#define SWAGE_MARLIN_PAIR_LUT 0
#endif

#ifndef SWAGE_MARLIN_UNROLL_M16
#define SWAGE_MARLIN_UNROLL_M16 4
#endif

#ifndef SWAGE_MARLIN_TWO_TILES
#define SWAGE_MARLIN_TWO_TILES 1
#endif

#ifndef SWAGE_MARLIN_MIN_BLOCKS
#define SWAGE_MARLIN_MIN_BLOCKS 4
#endif

#ifndef SWAGE_MARLIN_SPLIT_K_KV
#define SWAGE_MARLIN_SPLIT_K_KV 7
#endif

#ifndef SWAGE_MARLIN_SPLIT_K_4K
#define SWAGE_MARLIN_SPLIT_K_4K 7
#endif

#ifndef SWAGE_MARLIN_SPLIT_K_DOWN
#define SWAGE_MARLIN_SPLIT_K_DOWN 7
#endif

#ifndef SWAGE_MARLIN_SPLIT_K_12K
#define SWAGE_MARLIN_SPLIT_K_12K 1
#endif

__global__ void reduce_split_k(const float* partials, float* out, int split_k, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float sum = partials[i];
    for (int s = 1; s < split_k; ++s) {
        sum += partials[size_t(s) * total + i];
    }
    out[i] = sum;
}

__global__ void reduce_split_k_vec4(const float4* partials, float4* out, int split_k, int total4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    float4 sum = partials[i];
    for (int s = 1; s < split_k; ++s) {
        const float4 v = partials[size_t(s) * total4 + i];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    out[i] = sum;
}

// Double-buffered shared-memory PTX mma.sync.aligned.m16n8k16 on Marlin-interleaved 8x128 NF4 tiles.
// Cooperative coalesced float4 x->BF16x2 loader + ldmatrix.sync.aligned + optional 2-strip/warp reuse.
// Prefetched bfloat162 scales loaded once per row (lanes 0..15) and broadcast via __shfl_sync.
// Optional deterministic Split-K improves SM occupancy on smaller-M projections (k/v, o, down, fc).
// Grid: (((rows >> 3) + 3) / 4, split_k) [or +7 / 8 with TWO_TILES], Block: 128 threads (4 warps).
template<bool M_GT_8, bool USE_SPLIT_K>
__global__ __launch_bounds__(128, SWAGE_MARLIN_MIN_BLOCKS) void gemm_mma_marlin(
    const uint4* codes4, const B* scales, const float* x,
    float* out, int m, int rows, int cols) {
    constexpr int M_TILE = M_GT_8 ? 16 : 8;
    // Stride 68 (= 64 + 4) maps (group_id * 68 + t_ig) % 32 == lane: zero shared bank conflicts.
    __shared__ unsigned sx[2][M_TILE][68];
#if SWAGE_MARLIN_PAIR_LUT
    __shared__ unsigned pair_lut[256];
#endif

    const int num_k_tiles = cols >> 7;
    const int split_idx = USE_SPLIT_K ? int(blockIdx.y) : 0;
    const int split_k = USE_SPLIT_K ? int(gridDim.y) : 1;
    const int k_per = USE_SPLIT_K ? ((num_k_tiles + split_k - 1) / split_k) : num_k_tiles;
    const int kt_start = USE_SPLIT_K ? (split_idx * k_per) : 0;
    const int kt_end = USE_SPLIT_K
        ? ((kt_start + k_per < num_k_tiles) ? (kt_start + k_per) : num_k_tiles)
        : num_k_tiles;
    if (kt_start >= kt_end) return;

    const int tid = threadIdx.x;
    const int row_local = tid >> 5;
    const int col4 = tid & 31;

#if SWAGE_MARLIN_PAIR_LUT
    {
        const unsigned idx0 = unsigned(tid);
        const unsigned idx1 = unsigned(tid + 128);
        const unsigned hi0 = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(levels[(idx0 >> 4) & 15u])));
        const unsigned lo0 = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(levels[idx0 & 15u])));
        const unsigned hi1 = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(levels[(idx1 >> 4) & 15u])));
        const unsigned lo1 = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(levels[idx1 & 15u])));
        pair_lut[idx0] = hi0 | (lo0 << 16);
        pair_lut[idx1] = hi1 | (lo1 << 16);
    }
#endif

    auto load_x_tile = [&](int buf, int kt) {
        const int col_base = kt * 128 + col4 * 4;
        #pragma unroll
        for (int r = row_local; r < M_TILE; r += 4) {
            if (r < m) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(x + size_t(r) * cols + col_base));
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
                sx[buf][r][col4 * 2] = *reinterpret_cast<const unsigned*>(&p0);
                sx[buf][r][col4 * 2 + 1] = *reinterpret_cast<const unsigned*>(&p1);
            } else {
                sx[buf][r][col4 * 2] = 0u;
                sx[buf][r][col4 * 2 + 1] = 0u;
            }
        }
    };

    const int warp_global = (blockIdx.x * blockDim.x + tid) >> 5;
    const int num_row_tiles = rows >> 3;
    const int rt0 = SWAGE_MARLIN_TWO_TILES ? (warp_global * 2) : warp_global;
    const bool active0 = rt0 < num_row_tiles;
#if SWAGE_MARLIN_TWO_TILES
    const int rt1 = rt0 + 1;
    const bool active1 = rt1 < num_row_tiles;
#endif

    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_ig = lane & 3;
    const int row0_0 = rt0 * 8 + 2 * t_ig;
    const int row1_0 = row0_0 + 1;
#if SWAGE_MARLIN_TWO_TILES
    const int row0_1 = rt1 * 8 + 2 * t_ig;
    const int row1_1 = row0_1 + 1;
#endif
    const int tok0 = group_id;
    const bool has_tok0 = tok0 < m;
    const int tok1 = group_id + 8;
    [[maybe_unused]] const bool has_tok1 = M_GT_8 && (tok1 < m);

#if !SWAGE_MARLIN_PAIR_LUT
    const unsigned level_bf16 = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(levels[lane & 15])));
#endif
    const int groups = cols >> 6;
    const uint4* strip0 = codes4 + size_t(active0 ? rt0 : 0) * num_k_tiles * 32;
#if SWAGE_MARLIN_TWO_TILES
    const uint4* strip1 = codes4 + size_t(active1 ? rt1 : 0) * num_k_tiles * 32;
    const bool s_lane_active = (lane < 8) ? active0 : ((lane < 16) ? active1 : false);
    const int s_row = (lane < 8) ? (rt0 * 8 + lane) : (rt1 * 8 + (lane - 8));
#else
    const bool s_lane_active = (lane < 8) && active0;
    const int s_row = rt0 * 8 + lane;
#endif
    const unsigned* s_row_pair_ptr = s_lane_active
        ? reinterpret_cast<const unsigned*>(scales + size_t(s_row) * groups)
        : nullptr;

    float acc0[M_GT_8 ? 4 : 2];
    #pragma unroll
    for (int i = 0; i < (M_GT_8 ? 4 : 2); ++i) acc0[i] = 0.f;
#if SWAGE_MARLIN_TWO_TILES
    float acc1[M_GT_8 ? 4 : 2];
    #pragma unroll
    for (int i = 0; i < (M_GT_8 ? 4 : 2); ++i) acc1[i] = 0.f;
#endif

    load_x_tile(0, kt_start);
    uint4 cur0 = active0 ? __ldcs(strip0 + size_t(kt_start) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
#if SWAGE_MARLIN_TWO_TILES
    uint4 cur1 = active1 ? __ldcs(strip1 + size_t(kt_start) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
#endif
    unsigned cur_s_pair = s_row_pair_ptr ? __ldg(s_row_pair_ptr + kt_start) : 0u;
    __syncthreads();

    auto decode_b = [&](unsigned byte) -> unsigned {
#if SWAGE_MARLIN_PAIR_LUT
        return pair_lut[byte];
#else
        return __shfl_sync(0xffffffff, level_bf16, (byte >> 4) & 15u)
             | (__shfl_sync(0xffffffff, level_bf16, byte & 15u) << 16);
#endif
    };

    auto run_half = [&](int buf, int half_idx, unsigned w0_0, unsigned w1_0,
                        [[maybe_unused]] unsigned w0_1, [[maybe_unused]] unsigned w1_1,
                        unsigned s_pair_word) {
        const unsigned s_bits = (half_idx == 0) ? (s_pair_word & 0xffffu) : (s_pair_word >> 16);
        const float s_mine = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(s_bits)));
        const float s0_0 = __shfl_sync(0xffffffff, s_mine, 2 * t_ig);
        const float s1_0 = __shfl_sync(0xffffffff, s_mine, 2 * t_ig + 1);
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#if SWAGE_MARLIN_TWO_TILES
        const float s0_1 = __shfl_sync(0xffffffff, s_mine, 8 + 2 * t_ig);
        const float s1_1 = __shfl_sync(0xffffffff, s_mine, 8 + 2 * t_ig + 1);
        float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
#endif
        const int half_off = half_idx * 32;
        if constexpr (M_GT_8) {
#if SWAGE_MARLIN_UNROLL_M16 == 4
            #pragma unroll
#elif SWAGE_MARLIN_UNROLL_M16 == 2
            #pragma unroll 2
#else
            #pragma unroll 1
#endif
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned shift = (ks & 1) ? 16u : 0u;
                const int ld_row = lane & 15;
                const int ld_col = half_off + ks * 8 + ((lane >> 4) * 4);
                const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sx[buf][ld_row][ld_col]));
                unsigned a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(smem_addr));
                const unsigned p0 = (ks < 2) ? w0_0 : w1_0;
                const unsigned b0_0 = decode_b((p0 >> shift) & 0xffu);
                const unsigned b1_0 = decode_b((p0 >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));
#if SWAGE_MARLIN_TWO_TILES
                const unsigned p1 = (ks < 2) ? w0_1 : w1_1;
                const unsigned b0_1 = decode_b((p1 >> shift) & 0xffu);
                const unsigned b1_1 = decode_b((p1 >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
#endif
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned shift = (ks & 1) ? 16u : 0u;
                const int ld_row = lane & 7;
                const int ld_col = half_off + ks * 8 + (((lane >> 3) & 1) * 4);
                const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sx[buf][ld_row][ld_col]));
                unsigned a0, a2;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(a0), "=r"(a2)
                    : "r"(smem_addr));
                const unsigned p0 = (ks < 2) ? w0_0 : w1_0;
                const unsigned b0_0 = decode_b((p0 >> shift) & 0xffu);
                const unsigned b1_0 = decode_b((p0 >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0_0), "r"(b1_0));
#if SWAGE_MARLIN_TWO_TILES
                const unsigned p1 = (ks < 2) ? w0_1 : w1_1;
                const unsigned b0_1 = decode_b((p1 >> shift) & 0xffu);
                const unsigned b1_1 = decode_b((p1 >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0_1), "r"(b1_1));
#endif
            }
        }
        acc0[0] = fmaf(d0, s0_0, acc0[0]);
        acc0[1] = fmaf(d1, s1_0, acc0[1]);
        if constexpr (M_GT_8) {
            acc0[2] = fmaf(d2, s0_0, acc0[2]);
            acc0[3] = fmaf(d3, s1_0, acc0[3]);
        }
#if SWAGE_MARLIN_TWO_TILES
        acc1[0] = fmaf(e0, s0_1, acc1[0]);
        acc1[1] = fmaf(e1, s1_1, acc1[1]);
        if constexpr (M_GT_8) {
            acc1[2] = fmaf(e2, s0_1, acc1[2]);
            acc1[3] = fmaf(e3, s1_1, acc1[3]);
        }
#endif
    };

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur_buf = (kt - kt_start) & 1;
        const int next_buf = cur_buf ^ 1;
        const bool has_next = (kt + 1) < kt_end;
        const uint4 next0 = (has_next && active0)
            ? __ldcs(strip0 + size_t(kt + 1) * 32 + lane)
            : make_uint4(0u, 0u, 0u, 0u);
#if SWAGE_MARLIN_TWO_TILES
        const uint4 next1 = (has_next && active1)
            ? __ldcs(strip1 + size_t(kt + 1) * 32 + lane)
            : make_uint4(0u, 0u, 0u, 0u);
#endif
        const unsigned next_s_pair = (has_next && s_row_pair_ptr) ? __ldg(s_row_pair_ptr + (kt + 1)) : 0u;
        if (has_next) {
            load_x_tile(next_buf, kt + 1);
        }
#if SWAGE_MARLIN_TWO_TILES
        run_half(cur_buf, 0, cur0.x, cur0.y, cur1.x, cur1.y, cur_s_pair);
        run_half(cur_buf, 1, cur0.z, cur0.w, cur1.z, cur1.w, cur_s_pair);
        cur1 = next1;
#else
        if (active0) {
            run_half(cur_buf, 0, cur0.x, cur0.y, 0u, 0u, cur_s_pair);
            run_half(cur_buf, 1, cur0.z, cur0.w, 0u, 0u, cur_s_pair);
        }
#endif
        cur0 = next0;
        cur_s_pair = next_s_pair;
        if (has_next) {
            __syncthreads();
        }
    }

    float* dst = USE_SPLIT_K ? (out + size_t(split_idx) * size_t(m) * size_t(rows)) : out;
    if (active0 && has_tok0) {
        dst[size_t(tok0) * rows + row0_0] = acc0[0];
        dst[size_t(tok0) * rows + row1_0] = acc0[1];
    }
    if constexpr (M_GT_8) {
        if (active0 && has_tok1) {
            dst[size_t(tok1) * rows + row0_0] = acc0[2];
            dst[size_t(tok1) * rows + row1_0] = acc0[3];
        }
    }
#if SWAGE_MARLIN_TWO_TILES
    if (active1 && has_tok0) {
        dst[size_t(tok0) * rows + row0_1] = acc1[0];
        dst[size_t(tok0) * rows + row1_1] = acc1[1];
    }
    if constexpr (M_GT_8) {
        if (active1 && has_tok1) {
            dst[size_t(tok1) * rows + row0_1] = acc1[2];
            dst[size_t(tok1) * rows + row1_1] = acc1[3];
        }
    }
#endif
}

inline void launch_gemm_marlin(const unsigned* codes, const B* scales, const float* x,
                               float* out, int m, int rows, int cols, cudaStream_t stream,
                               float* split_buf = nullptr, size_t split_cap = 0) {
    const int num_row_tiles = rows >> 3;
    const int grid = SWAGE_MARLIN_TWO_TILES ? ((num_row_tiles + 7) / 8) : ((num_row_tiles + 3) / 4);
    const int num_k_tiles = cols >> 7;
    const uint4* codes4 = reinterpret_cast<const uint4*>(codes);
    for (int offset = 0; offset < m; offset += 16) {
        const int chunk = (m - offset) < 16 ? (m - offset) : 16;
        int split_k = 1;
        if (split_buf != nullptr) {
            if (rows <= 1024 && num_k_tiles >= 16) split_k = SWAGE_MARLIN_SPLIT_K_KV;
            else if (rows <= 1024 && num_k_tiles >= 8) split_k = 4;
            else if (rows <= 4096 && num_k_tiles >= 64) split_k = SWAGE_MARLIN_SPLIT_K_DOWN;
            else if (rows <= 4096 && num_k_tiles >= 32) split_k = SWAGE_MARLIN_SPLIT_K_4K;
            else if (rows <= 12288 && num_k_tiles >= 32) split_k = SWAGE_MARLIN_SPLIT_K_12K;
            if (split_k > num_k_tiles) split_k = num_k_tiles;
            if (split_k > 1 && size_t(split_k) * size_t(chunk) * size_t(rows) > split_cap) {
                split_k = 1;
            }
        }
        const float* x_chunk = x + size_t(offset) * cols;
        float* out_chunk = out + size_t(offset) * rows;
        if (split_k > 1) {
            dim3 grid_dim(grid, split_k);
            if (chunk > 8) {
                gemm_mma_marlin<true, true><<<grid_dim, 128, 0, stream>>>(
                    codes4, scales, x_chunk, split_buf, chunk, rows, cols);
            } else {
                gemm_mma_marlin<false, true><<<grid_dim, 128, 0, stream>>>(
                    codes4, scales, x_chunk, split_buf, chunk, rows, cols);
            }
            const int total = chunk * rows;
            if ((total & 3) == 0) {
                const int total4 = total >> 2;
                reduce_split_k_vec4<<<(total4 + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const float4*>(split_buf),
                    reinterpret_cast<float4*>(out_chunk),
                    split_k, total4);
            } else {
                reduce_split_k<<<(total + 255) / 256, 256, 0, stream>>>(
                    split_buf, out_chunk, split_k, total);
            }
        } else if (chunk > 8) {
            gemm_mma_marlin<true, false><<<grid, 128, 0, stream>>>(
                codes4, scales, x_chunk, out_chunk, chunk, rows, cols);
        } else {
            gemm_mma_marlin<false, false><<<grid, 128, 0, stream>>>(
                codes4, scales, x_chunk, out_chunk, chunk, rows, cols);
        }
    }
}

// Fused gate_proj + up_proj + SiLU*up kernel on Marlin-interleaved 8x128 NF4 tiles.
// Loads x into shared memory once and runs ldmatrix once per K-step for both projections.
// Grid: ((rows >> 3) + 3) / 4 (384 blocks for 12288 rows = 3.43 waves on 28 SMs).
template<bool M_GT_8>
__global__ __launch_bounds__(128, SWAGE_MARLIN_MIN_BLOCKS) void gemm_mma_marlin_gate_up_swiglu(
    const uint4* gate_codes4, const B* gate_scales,
    const uint4* up_codes4, const B* up_scales,
    const float* x, float* out, int m, int rows, int cols) {
    constexpr int M_TILE = M_GT_8 ? 16 : 8;
    __shared__ unsigned sx[2][M_TILE][68];

    const int num_k_tiles = cols >> 7;
    const int tid = threadIdx.x;
    const int row_local = tid >> 5;
    const int col4 = tid & 31;

    auto load_x_tile = [&](int buf, int kt) {
        const int col_base = kt * 128 + col4 * 4;
        #pragma unroll
        for (int r = row_local; r < M_TILE; r += 4) {
            if (r < m) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(x + size_t(r) * cols + col_base));
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
                sx[buf][r][col4 * 2] = *reinterpret_cast<const unsigned*>(&p0);
                sx[buf][r][col4 * 2 + 1] = *reinterpret_cast<const unsigned*>(&p1);
            } else {
                sx[buf][r][col4 * 2] = 0u;
                sx[buf][r][col4 * 2 + 1] = 0u;
            }
        }
    };

    const int rt = (blockIdx.x * blockDim.x + tid) >> 5;
    const int num_row_tiles = rows >> 3;
    const bool active = rt < num_row_tiles;

    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_ig = lane & 3;
    const int row0 = rt * 8 + 2 * t_ig;
    const int row1 = row0 + 1;
    const int tok0 = group_id;
    const bool has_tok0 = tok0 < m;
    const int tok1 = group_id + 8;
    [[maybe_unused]] const bool has_tok1 = M_GT_8 && (tok1 < m);

    const unsigned level_bf16 = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(levels[lane & 15])));
    const int groups = cols >> 6;
    const uint4* gate_strip = gate_codes4 + size_t(active ? rt : 0) * num_k_tiles * 32;
    const uint4* up_strip = up_codes4 + size_t(active ? rt : 0) * num_k_tiles * 32;
    const bool s_lane_active = active && (lane < 16);
    const B* s_base = (lane < 8) ? gate_scales : up_scales;
    const int s_row = rt * 8 + (lane & 7);
    const unsigned* s_row_pair_ptr = s_lane_active
        ? reinterpret_cast<const unsigned*>(s_base + size_t(s_row) * groups)
        : nullptr;

    float acc_g[M_GT_8 ? 4 : 2];
    float acc_u[M_GT_8 ? 4 : 2];
    #pragma unroll
    for (int i = 0; i < (M_GT_8 ? 4 : 2); ++i) {
        acc_g[i] = 0.f;
        acc_u[i] = 0.f;
    }

    load_x_tile(0, 0);
    uint4 cur_g = active ? __ldcs(gate_strip + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_u = active ? __ldcs(up_strip + lane) : make_uint4(0u, 0u, 0u, 0u);
    unsigned cur_s_pair = s_row_pair_ptr ? __ldg(s_row_pair_ptr) : 0u;
    __syncthreads();

    auto decode_b = [&](unsigned byte) -> unsigned {
        return __shfl_sync(0xffffffff, level_bf16, (byte >> 4) & 15u)
             | (__shfl_sync(0xffffffff, level_bf16, byte & 15u) << 16);
    };

    auto run_half = [&](int buf, int half_idx, unsigned g0, unsigned g1,
                        unsigned u0, unsigned u1, unsigned s_pair_word) {
        const unsigned s_bits = (half_idx == 0) ? (s_pair_word & 0xffffu) : (s_pair_word >> 16);
        const float s_mine = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(s_bits)));
        const float sg0 = __shfl_sync(0xffffffff, s_mine, 2 * t_ig);
        const float sg1 = __shfl_sync(0xffffffff, s_mine, 2 * t_ig + 1);
        const float su0 = __shfl_sync(0xffffffff, s_mine, 8 + 2 * t_ig);
        const float su1 = __shfl_sync(0xffffffff, s_mine, 8 + 2 * t_ig + 1);
        float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
        float du0 = 0.f, du1 = 0.f, du2 = 0.f, du3 = 0.f;
        const int half_off = half_idx * 32;
        if constexpr (M_GT_8) {
#if SWAGE_MARLIN_UNROLL_M16 == 4
            #pragma unroll
#elif SWAGE_MARLIN_UNROLL_M16 == 2
            #pragma unroll 2
#else
            #pragma unroll 1
#endif
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned shift = (ks & 1) ? 16u : 0u;
                const int ld_row = lane & 15;
                const int ld_col = half_off + ks * 8 + ((lane >> 4) * 4);
                const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sx[buf][ld_row][ld_col]));
                unsigned a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(smem_addr));
                const unsigned pg = (ks < 2) ? g0 : g1;
                const unsigned bg0 = decode_b((pg >> shift) & 0xffu);
                const unsigned bg1 = decode_b((pg >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(dg0), "+f"(dg1), "+f"(dg2), "+f"(dg3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1));
                const unsigned pu = (ks < 2) ? u0 : u1;
                const unsigned bu0 = decode_b((pu >> shift) & 0xffu);
                const unsigned bu1 = decode_b((pu >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(du0), "+f"(du1), "+f"(du2), "+f"(du3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1));
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned shift = (ks & 1) ? 16u : 0u;
                const int ld_row = lane & 7;
                const int ld_col = half_off + ks * 8 + (((lane >> 3) & 1) * 4);
                const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sx[buf][ld_row][ld_col]));
                unsigned a0, a2;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(a0), "=r"(a2)
                    : "r"(smem_addr));
                const unsigned pg = (ks < 2) ? g0 : g1;
                const unsigned bg0 = decode_b((pg >> shift) & 0xffu);
                const unsigned bg1 = decode_b((pg >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(dg0), "+f"(dg1), "+f"(dg2), "+f"(dg3)
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(bg0), "r"(bg1));
                const unsigned pu = (ks < 2) ? u0 : u1;
                const unsigned bu0 = decode_b((pu >> shift) & 0xffu);
                const unsigned bu1 = decode_b((pu >> (shift + 8u)) & 0xffu);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(du0), "+f"(du1), "+f"(du2), "+f"(du3)
                    : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(bu0), "r"(bu1));
            }
        }
        acc_g[0] = fmaf(dg0, sg0, acc_g[0]);
        acc_g[1] = fmaf(dg1, sg1, acc_g[1]);
        acc_u[0] = fmaf(du0, su0, acc_u[0]);
        acc_u[1] = fmaf(du1, su1, acc_u[1]);
        if constexpr (M_GT_8) {
            acc_g[2] = fmaf(dg2, sg0, acc_g[2]);
            acc_g[3] = fmaf(dg3, sg1, acc_g[3]);
            acc_u[2] = fmaf(du2, su0, acc_u[2]);
            acc_u[3] = fmaf(du3, su1, acc_u[3]);
        }
    };

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur_buf = kt & 1;
        const int next_buf = cur_buf ^ 1;
        const bool has_next = (kt + 1) < num_k_tiles;
        const uint4 next_g = (has_next && active)
            ? __ldcs(gate_strip + size_t(kt + 1) * 32 + lane)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 next_u = (has_next && active)
            ? __ldcs(up_strip + size_t(kt + 1) * 32 + lane)
            : make_uint4(0u, 0u, 0u, 0u);
        const unsigned next_s_pair = (has_next && s_row_pair_ptr) ? __ldg(s_row_pair_ptr + (kt + 1)) : 0u;
        if (has_next) {
            load_x_tile(next_buf, kt + 1);
        }
        run_half(cur_buf, 0, cur_g.x, cur_g.y, cur_u.x, cur_u.y, cur_s_pair);
        run_half(cur_buf, 1, cur_g.z, cur_g.w, cur_u.z, cur_u.w, cur_s_pair);
        cur_g = next_g;
        cur_u = next_u;
        cur_s_pair = next_s_pair;
        if (has_next) {
            __syncthreads();
        }
    }

    auto silu_mul = [](float g, float u) -> float {
        const float sig = 1.f / (1.f + expf(-g));
        return g * sig * u;
    };
    if (active && has_tok0) {
        out[size_t(tok0) * rows + row0] = silu_mul(acc_g[0], acc_u[0]);
        out[size_t(tok0) * rows + row1] = silu_mul(acc_g[1], acc_u[1]);
    }
    if constexpr (M_GT_8) {
        if (active && has_tok1) {
            out[size_t(tok1) * rows + row0] = silu_mul(acc_g[2], acc_u[2]);
            out[size_t(tok1) * rows + row1] = silu_mul(acc_g[3], acc_u[3]);
        }
    }
}

inline void launch_gemm_marlin_gate_up_swiglu(
    const unsigned* gate_codes, const B* gate_scales,
    const unsigned* up_codes, const B* up_scales,
    const float* x, float* out, int m, int rows, int cols, cudaStream_t stream) {
    const int num_row_tiles = rows >> 3;
    const int grid = (num_row_tiles + 3) / 4;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate_codes);
    const uint4* u4 = reinterpret_cast<const uint4*>(up_codes);
    for (int offset = 0; offset < m; offset += 16) {
        const int chunk = (m - offset) < 16 ? (m - offset) : 16;
        const float* x_chunk = x + size_t(offset) * cols;
        float* out_chunk = out + size_t(offset) * rows;
        if (chunk > 8) {
            gemm_mma_marlin_gate_up_swiglu<true><<<grid, 128, 0, stream>>>(
                g4, gate_scales, u4, up_scales, x_chunk, out_chunk, chunk, rows, cols);
        } else {
            gemm_mma_marlin_gate_up_swiglu<false><<<grid, 128, 0, stream>>>(
                g4, gate_scales, u4, up_scales, x_chunk, out_chunk, chunk, rows, cols);
        }
    }
}
} // namespace nf4
