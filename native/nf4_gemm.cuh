// SPDX-License-Identifier: MIT
#pragma once
#include <mma.h>
#include <type_traits>
#include "nf4.cuh"

// Experimental paired gate/up projection. One CTA computes an M x 64 output
// tile. Both directions consume the same row-major packed W. Only dX needs
// FP32 output. The forward writes a BF16 pair that feeds the SwiGLU kernel.
namespace nf4 {
namespace wm = nvcuda::wmma;

template<bool DX,int M>
__global__ void gate_mm(const B* __restrict__ x, const unsigned* __restrict__ codes,
                        const B* __restrict__ absmax, void* out, int n, int k) {
    constexpr int K=32, lda=K+8, width=DX ? 64 : K, ldb=width+8;
    __shared__ __align__(32) B a[M][lda];
    __shared__ __align__(32) B b[64*K/width][ldb];
    __shared__ float lookup[16][32];
    int t=threadIdx.x, warp=t/32, lane=t%32;
    int row=M*blockIdx.y, col=64*blockIdx.x;
    int mr=32*(warp/2), mc=32*(warp%2);
    for (int j=t;j<512;j+=2*M) lookup[j/32][j%32]=levels[j/32];

    using A=wm::fragment<wm::matrix_a,16,16,16,B,wm::row_major>;
    using W=wm::fragment<wm::matrix_b,16,16,16,B,
                         typename std::conditional<DX,wm::row_major,wm::col_major>::type>;
    wm::fragment<wm::accumulator,16,16,16,float> acc[2][2];
    #pragma unroll
    for (int i=0;i<4;++i) wm::fill_fragment(acc[i/2][i%2],0.f);
    __syncthreads();
    for (int s=0;s<k;s+=K) {
        // M=192 reuses the packed tile for three times as many input rows.
        // Spread its decode across eight warps, leaving four for activations.
        constexpr int span=M==64 ? 16 : 8;
        int ar=t/2, ac=(t%2)*16;
        int br=t*span/width, bc=t*span%width;
        int index=DX ? (s+br)*n+col+bc : (col+br)*k+s+bc;
        uint2 packed{};
        float scale=0;
        if (t<64*K/span) {
            if constexpr (span==16) packed=*reinterpret_cast<const uint2*>(codes+index/8);
            else packed.x=codes[index/8];
            scale=__bfloat162float(absmax[index/64]);
        }
        auto src=reinterpret_cast<const uint4*>(x+(row+ar)*k+s+ac);
        auto dst=reinterpret_cast<uint4*>(&a[ar][ac]);
        dst[0]=src[0];
        dst[1]=src[1];
        if (t<64*K/span) {
            auto pairs=reinterpret_cast<__nv_bfloat162*>(&b[br][bc]);
            #pragma unroll
            for (int j=0;j<span/2;++j) {
                unsigned byte=(j<4 ? packed.x : packed.y)>>(8*(j%4));
                pairs[j]=__floats2bfloat162_rn(lookup[(byte>>4)&15][lane]*scale,lookup[byte&15][lane]*scale);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int q=0;q<K;q+=16) {
            A lhs[2];
            W rhs[2];
            #pragma unroll
            for (int i=0;i<2;++i) {
                wm::load_matrix_sync(lhs[i],&a[mr+16*i][q],lda);
                if constexpr (DX) wm::load_matrix_sync(rhs[i],&b[q][mc+16*i],ldb);
                else wm::load_matrix_sync(rhs[i],&b[mc+16*i][q],ldb);
            }
            #pragma unroll
            for (int i=0;i<4;++i)
                wm::mma_sync(acc[i/2][i%2],lhs[i/2],rhs[i%2],acc[i/2][i%2]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<4;++i) {
        int offset=(row+mr+16*(i/2))*n+col+mc+16*(i%2);
        if constexpr (DX) {
            wm::store_matrix_sync(static_cast<float*>(out)+offset,acc[i/2][i%2],n,wm::mem_row_major);
        } else {
            // Reuse the activation tile as independent warp scratch buffers.
            float* tile=reinterpret_cast<float*>(a)+256*warp;
            wm::store_matrix_sync(tile,acc[i/2][i%2],16,wm::mem_row_major);
            __syncwarp();
            for(int j=2*lane;j<256;j+=64)
                *reinterpret_cast<__nv_bfloat162*>(static_cast<B*>(out)+offset+(j/16)*n+j%16)
                    =__floats2bfloat162_rn(tile[j],tile[j+1]);
            __syncwarp();
        }
    }
}
} // namespace nf4
