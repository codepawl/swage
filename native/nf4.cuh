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
} // namespace nf4
