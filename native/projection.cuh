// SPDX-License-Identifier: MIT
#pragma once
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <array>

namespace {
// Frozen BF16 projections only. Benchmark before stream capture. One plan
// serves all layers with the same layout, dimensions and accumulation mode.
struct ProjectionPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool selected = false;
    int slot = -1;
    ~ProjectionPlan() {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
    }

    void init(bool transpose, int m, int n, int k) {
        check(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        auto layout = transpose ? CUBLAS_OP_T : CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&layout,sizeof(layout)));
        check(cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,transpose ? k : m,transpose ? m : k,transpose ? k : m));
        check(cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,k,n,k));
        check(cublasLtMatrixLayoutCreate(&c,CUDA_R_32F,m,n,m));
    }
};

struct Tuning {
    using Key = std::tuple<bool,int,int>;
    std::map<Key,ProjectionPlan> plans;
    std::map<Key,int> hints;
    int reused=0;
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cudaEvent_t start = nullptr, end = nullptr;
    Buffer<unsigned char> workspace;

    ~Tuning() {
        if (end) cudaEventDestroy(end);
        if (start) cudaEventDestroy(start);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lt) cublasLtDestroy(lt);
    }

    void prepare() {
        check(cublasLtCreate(&lt));
        check(cublasLtMatmulPreferenceCreate(&pref));
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        size_t bytes = 8u << 20;
        workspace.reserve(bytes);
        check(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &bytes,sizeof(bytes)));
    }

    cublasStatus_t launch(const ProjectionPlan& p, const cublasLtMatmulAlgo_t& algo,
                          void* w, void* x, float* out, bool accum, cudaStream_t stream) {
        const float one = 1.f, beta = accum ? 1.f : 0.f;
        return cublasLtMatmul(lt,p.op,&one,w,p.a,x,p.b,&beta,out,p.c,out,p.c,
                              &algo,workspace.p,workspace.capacity,stream);
    }

    template<class Baseline>
    void choose(bool transpose,int m,int n,int k,void* w,void* x,float* out,
                cudaStream_t stream, Baseline baseline) {
        auto [entry, inserted] = plans.try_emplace(Key{transpose,m,k});
        if (!inserted) return;
        auto& p = entry->second;
        p.init(transpose,m,n,k);
        cublasLtMatmulHeuristicResult_t candidates[12];
        int count = 0;
        auto status = cublasLtMatmulAlgoGetHeuristic(lt,p.op,p.a,p.b,p.c,p.c,pref,12,candidates,&count);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) return;
        check(status);
        check(cudaMemsetAsync(x,0,size_t(k)*n*2,stream));
        check(cudaMemsetAsync(out,0,size_t(m)*n*sizeof(float),stream));
        // Hints identify a position in a fresh, compatible heuristic list.
        // Never accept serialized algorithm handles or unchecked launch data.
        auto hint=hints.find(entry->first);
        if (hint!=hints.end() && hint->second>=-1 && hint->second<count) {
            int i=hint->second;
            if (i<0) {
                baseline();
                ++reused;
                return;
            }
            if (candidates[i].state==CUBLAS_STATUS_SUCCESS) {
                auto result=launch(p,candidates[i].algo,w,x,out,!transpose,stream);
                if (result==CUBLAS_STATUS_SUCCESS) {
                    p.algo=candidates[i].algo;
                    p.selected=true;
                    p.slot=i;
                    ++reused;
                    return;
                }
                if (result!=CUBLAS_STATUS_NOT_SUPPORTED) check(result);
            }
        }
        float best = FLT_MAX;
        for (int i=-1; i<count; ++i) {
            if (i>=0 && candidates[i].state != CUBLAS_STATUS_SUCCESS) continue;
            auto call = [&]() {
                if (i<0) { baseline(); return CUBLAS_STATUS_SUCCESS; }
                return launch(p,candidates[i].algo,w,x,out,!transpose,stream);
            };
            auto warm = call();
            if (warm == CUBLAS_STATUS_NOT_SUPPORTED) continue;
            check(warm);
            std::array<float,3> elapsed{};
            for (float& ms : elapsed) {
                check(cudaEventRecord(start,stream));
                for (int j=0;j<4;++j) check(call());
                check(cudaEventRecord(end,stream));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&ms,start,end));
            }
            std::sort(elapsed.begin(),elapsed.end());
            if (elapsed[1] < best * .99f) {
                best = elapsed[1];
                if (i>=0) { p.slot=i; p.algo=candidates[i].algo; p.selected=true; }
            }
        }
    }
};

__global__ void lora_a_small_m_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight_a,
    float* __restrict__ mid,
    int in_dim,
    int rank) {
    const int rank_idx = blockIdx.x;
    const int token_idx = blockIdx.y;
    const float* in_row = in + size_t(token_idx) * in_dim;
    const float* a_row = weight_a + size_t(rank_idx) * in_dim;
    float sum = 0.f;
    const bool aligned_f4 = ((in_dim & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(in_row) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(a_row) & 15) == 0);
    if (aligned_f4) {
        const int vec_count = in_dim >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in_row);
        const float4* a4 = reinterpret_cast<const float4*>(a_row);
        for (int idx = threadIdx.x; idx < vec_count; idx += 128) {
            const float4 x_val = __ldg(in4 + idx);
            const float4 w_val = __ldg(a4 + idx);
            sum += x_val.x * w_val.x + x_val.y * w_val.y + x_val.z * w_val.z + x_val.w * w_val.w;
        }
    } else {
        for (int idx = threadIdx.x; idx < in_dim; idx += 128) {
            sum += __ldg(in_row + idx) * __ldg(a_row + idx);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    __shared__ float warp_sums[4];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        mid[size_t(token_idx) * rank + rank_idx] =
            warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    }
}

__global__ void lora_b_add_small_m_kernel(
    const float* __restrict__ mid,
    const float* __restrict__ weight_b,
    float* __restrict__ out,
    int m,
    int out_dim,
    int rank,
    float scale) {
    __shared__ float shared_mid[1024];
    const int mid_count = m * rank;
    for (int idx = threadIdx.x; idx < mid_count; idx += 128) {
        shared_mid[idx] = mid[idx];
    }
    __syncthreads();
    const int row = blockIdx.x * 128 + threadIdx.x;
    if (row >= out_dim) return;
    const float* b_row = weight_b + size_t(row) * rank;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.f;
    for (int r = 0; r < rank; ++r) {
        const float w_val = __ldg(b_row + r);
        for (int t = 0; t < m; ++t) {
            acc[t] += w_val * shared_mid[t * rank + r];
        }
    }
    for (int t = 0; t < m; ++t) {
        out[size_t(t) * out_dim + row] += scale * acc[t];
    }
}

inline void launch_lora_small_m(
    const float* in,
    const float* weight_a,
    const float* weight_b,
    float* mid,
    float* out,
    int m,
    int in_dim,
    int out_dim,
    int rank,
    float scale,
    cudaStream_t stream) {
    lora_a_small_m_kernel<<<dim3(rank, m), 128, 0, stream>>>(in, weight_a, mid, in_dim, rank);
    lora_b_add_small_m_kernel<<<(out_dim + 127) / 128, 128, 0, stream>>>(
        mid, weight_b, out, m, out_dim, rank, scale);
}
} // namespace
