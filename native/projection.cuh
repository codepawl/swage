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
} // namespace
