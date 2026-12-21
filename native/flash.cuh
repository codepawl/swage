// SPDX-License-Identifier: MIT
#pragma once
// Causal FlashAttention for packed [batch,head,time,64] tensors.
// One warp owns a row, two channels per lane. K/V tiles of eight rows
// stream through registers. Only the row log-normalizer survives forward.
// Separate Q and KV sweeps recompute probabilities without global atomics.
namespace {
__device__ __forceinline__ float dot64(float2 a, float2 b) {
    float x = a.x*b.x + a.y*b.y;
    #pragma unroll
    for (int i=16; i; i>>=1) x += __shfl_xor_sync(0xffffffff,x,i);
    return x;
}

__device__ __forceinline__ void axpy(float2& a, float w, float2 b) {
    a.x += w*b.x;
    a.y += w*b.y;
}

__global__ void flash_forward(const float2* q, const float2* k, const float2* v,
                              float2* output, float* lse, int time, int count,
                              const int* doc_ids = nullptr, int heads_per_batch = 1) {
    int row = (blockDim.x*blockIdx.x + threadIdx.x)/32;
    if (row >= count) return;
    int lane = threadIdx.x % 32, pos = row*32 + lane;
    int local_t = row % time, base = row - local_t;
    const int* doc = doc_ids ? doc_ids + (row/(heads_per_batch*time))*time : nullptr;
    int query_doc = doc ? doc[local_t] : 0;
    float2 query = q[pos], acc = {0,0};
    float hi = -INFINITY, sum = 0.f;
    for (int start = base; start <= row; start += 8) {
        if (doc && doc[min(start+7-base, time-1)] < query_doc) continue;
        float score[8], next = hi;
        #pragma unroll
        for (int j=0;j<8;++j) {
            bool visible = start+j <= row && (!doc || doc[start+j-base] == query_doc);
            score[j] = visible ? dot64(query,k[(start+j)*32+lane])*0.125f : -INFINITY;
            next = fmaxf(next,score[j]);
        }
        float keep = expf(hi-next);
        sum *= keep;
        acc.x *= keep;
        acc.y *= keep;
        #pragma unroll
        for (int j=0;j<8;++j) {
            if (start+j <= row && (!doc || doc[start+j-base] == query_doc)) {
                float p = expf(score[j]-next);
                sum += p;
                axpy(acc,p,v[(start+j)*32+lane]);
            }
        }
        hi = next;
    }
    output[pos] = {acc.x/sum,acc.y/sum};
    if (!lane) lse[row] = hi + logf(sum);
}

__global__ void flash_dq(const float2* q, const float2* k, const float2* v,
                         const float2* out, const float2* dy, const float* lse,
                         float* delta, float2* dq, int time, int count,
                         const int* doc_ids = nullptr, int heads_per_batch = 1) {
    int row = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    if (row >= count) return;
    int lane = threadIdx.x % 32, pos = row*32 + lane;
    int local_t = row % time, base = row - local_t;
    const int* doc = doc_ids ? doc_ids + (row/(heads_per_batch*time))*time : nullptr;
    int query_doc = doc ? doc[local_t] : 0;
    float2 query = q[pos], grad = dy[pos], acc = {0,0};
    float dot = dot64(grad,out[pos]), norm = lse[row];
    if (!lane) delta[row] = dot;
    #pragma unroll 4
    for (int j=base; j<=row; ++j) {
        if (doc && doc[j-base] != query_doc) continue;
        int idx = j*32+lane;
        float2 key = k[idx];
        float p = expf(dot64(query,key)*0.125f - norm);
        axpy(acc,p*(dot64(grad,v[idx])-dot)*0.125f,key);
    }
    dq[pos] = acc;
}

__global__ void flash_dkv(const float2* q, const float2* k, const float2* v,
                          const float2* dy, const float* lse, const float* delta,
                          float2* dk, float2* dv, int time, int count,
                          const int* doc_ids = nullptr, int heads_per_batch = 1) {
    int row = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    if (row >= count) return;
    int lane = threadIdx.x % 32, pos = row*32 + lane;
    int local_t = row % time, base = row - local_t;
    const int* doc = doc_ids ? doc_ids + (row/(heads_per_batch*time))*time : nullptr;
    int key_doc = doc ? doc[local_t] : 0;
    float2 key = k[pos], value = v[pos], ak = {0,0}, av = {0,0};
    int end = base+time;
    #pragma unroll 4
    for (int j=row; j<end; ++j) {
        if (doc && doc[j-base] > key_doc) break;
        int idx = j*32+lane;
        float2 query = q[idx], grad = dy[idx];
        float p = expf(dot64(query,key)*0.125f - lse[j]);
        axpy(ak,p*(dot64(grad,value)-delta[j])*0.125f,query);
        axpy(av,p,grad);
    }
    dk[pos] = ak;
    dv[pos] = av;
}

float2* pair64(float* x) { return reinterpret_cast<float2*>(x); }
} // namespace
