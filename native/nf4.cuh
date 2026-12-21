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
// One warp owns one output row and reads 4-bit codes directly into registers.
__global__ void gemv(const unsigned* codes, const B* scales, const float* x,
                     float* out, int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= rows) return;
    const int lane = threadIdx.x & 31;
    const int vectors = cols >> 3;
    const int groups = cols >> 6;
    const unsigned* row_codes = codes + size_t(warp) * vectors;
    const B* row_scales = scales + size_t(warp) * groups;
    float acc = 0.f;
    for (int vec = lane; vec < vectors; vec += 32) {
        const unsigned packed = row_codes[vec];
        const float scale = __bfloat162float(row_scales[vec >> 3]);
        const int base = vec << 3;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned byte = (packed >> (8 * pair)) & 0xFFu;
            const float w0 = levels[byte >> 4] * scale;
            const float w1 = levels[byte & 15u] * scale;
            acc = fmaf(w0, x[base + 2 * pair], acc);
            acc = fmaf(w1, x[base + 2 * pair + 1], acc);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    if (!lane) out[warp] = acc;
}
} // namespace nf4
