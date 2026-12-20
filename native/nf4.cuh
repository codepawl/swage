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

// A 32-bit load feeds a 128-bit store. Replicate the table across
// shared-memory banks, avoiding serialized constant reads for varying codes.
__global__ void expand(const unsigned* codes,const B* scales,uint4* dst,int vectors) {
    __shared__ float lut[16][32];
    for (int j=threadIdx.x;j<512;j+=blockDim.x) lut[j/32][j%32]=levels[j/32];
    __syncthreads();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=vectors) return;
    unsigned packed=codes[i];
    float a=__bfloat162float(scales[i/8]);
    uint4 out;
    unsigned* bits=reinterpret_cast<unsigned*>(&out);
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned byte=packed>>(8*j);
        float x=lut[(byte>>4)&15][threadIdx.x%32];
        float y=lut[byte&15][threadIdx.x%32];
        bits[j]=__bfloat16_as_ushort(__float2bfloat16(x*a)) |
                (unsigned(__bfloat16_as_ushort(__float2bfloat16(y*a)))<<16);
    }
    dst[i]=out;
}
} // namespace nf4
