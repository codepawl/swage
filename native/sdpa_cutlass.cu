// SPDX-License-Identifier: MIT
#include "sdpa.h"
#include <cutlass/version.h>
#include <kernel_forward.h>
#include <kernel_backward.h>
#include <stdexcept>

namespace swage {
namespace {
using BF=cutlass::bfloat16_t;
using Arch=cutlass::arch::Sm80;

void checked(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

__global__ void broadcast_kv(const BF* k,const BF* v,BF* dst,int n,int stride,int group) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int j=i/stride/group*stride+i%stride;
    dst[i]=k[j];
    dst[i+n]=v[j];
}

// CUTLASS example 41 uses BSHD output. Flatten B*H into the batch
// dimension so output and dQ/dK/dV stay in Swage's BHSD order.
template<int D>
struct CutlassPlan final : Plan {
    using F=AttentionKernel<BF,Arch,true,64,64,D,false,false>;
    using B=AttentionBackwardKernel<Arch,BF,true,false,false,64,64,D,false,(D==64)>;
    Shape s;
    typename F::Params f{};
    typename B::Params b{};
    int n;

    template<class Kernel>
    void configure(Kernel fn, size_t size) {
        int max_bytes, device;
        checked(cudaGetDevice(&device));
        checked(cudaDeviceGetAttribute(&max_bytes,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
        if (size>size_t(max_bytes)) throw std::runtime_error("CUTLASS shared memory exceeds device limit");
        if (size>48*1024) checked(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,int(size)));
    }
    explicit CutlassPlan(Shape shape) : s(shape) {
        if (s.time%32) throw std::runtime_error("CUTLASS requires length aligned to 32 for LSE");
        version=CUTLASS_VERSION;
        n=s.batch*s.heads*s.time*D;
        auto init=[&](auto& p) {
            p.scale=1.f/std::sqrt(float(D));
            p.num_queries=p.num_keys=s.time;
            p.num_heads=1;
            p.num_batches=s.batch*s.heads;
            p.head_dim=p.head_dim_value=D;
            p.custom_mask_type=F::CausalFromTopLeft;
            p.q_strideH=p.k_strideH=p.v_strideH=D;
            p.q_strideM=p.k_strideM=p.v_strideM=D;
            p.q_strideB=p.k_strideB=p.v_strideB=s.time*D;
        };
        init(f);
        init(b);
        f.o_strideM=D;
        b.gO_strideM=D;
        b.lse_strideB=b.lse_strideH=b.delta_strideB=b.delta_strideH=s.time;
        b.o_strideH=b.gO_strideH=b.gQ_strideH=b.gK_strideH=b.gV_strideH=D;
        b.o_strideB=b.gO_strideB=b.gQ_strideB=b.gK_strideB=b.gV_strideB=s.time*D;
        // With 64-wide heads the K/V accumulators fit in registers. Divide
        // long sequences across SMs without duplicating K/V workspaces.
        if constexpr (D==64) {
            int device, sms;
            checked(cudaGetDevice(&device));
            checked(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
            int splits=(2*sms+b.num_batches-1)/b.num_batches;
            b.num_splits_key=std::min(std::max(1,s.time/256),splits);
        }
        bytes=std::max(size_t(b.workspace_size()),F::kNeedsOutputAccumulatorBuffer ? sizeof(float)*n : size_t(0));
        if (s.heads!=s.kv) bytes+=2*sizeof(BF)*n;
        configure(attention_kernel_batched_impl<F>,sizeof(typename F::SharedStorage));
        configure(attention_kernel_backward_batched_impl<B>,sizeof(typename B::SharedStorage));
    }
    void run(IO x,bool back,void* scratch) override {
        auto k=(BF*)x.k,v=(BF*)x.v;
        if (s.heads!=s.kv) {
            broadcast_kv<<<(n-1)/256+1,256,0,s.stream>>>(k,v,(BF*)scratch,n,s.time*D,s.heads/s.kv);
            k=(BF*)scratch;
            v=k+n;
            scratch=v+n;
        }
        auto set=[&](auto& p) {
            p.query_ptr=(BF*)x.q;
            p.key_ptr=k;
            p.value_ptr=v;
            p.output_ptr=(BF*)x.out;
            p.logsumexp_ptr=(float*)x.stats;
        };
        if (!back) {
            auto p=f;
            set(p);
            if (F::kNeedsOutputAccumulatorBuffer) p.output_accum_ptr=(float*)scratch;
            if (!F::check_supported(p)) throw std::runtime_error("Unsupported CUTLASS forward");
            attention_kernel_batched_impl<F><<<p.getBlocksGrid(),p.getThreadsGrid(),
                sizeof(typename F::SharedStorage),s.stream>>>(p);
        } else {
            auto p=b;
            set(p);
            p.grad_output_ptr=(BF*)x.dy;
            p.grad_query_ptr=(BF*)x.dq;
            p.grad_key_ptr=(BF*)x.dk;
            p.grad_value_ptr=(BF*)x.dv;
            p.delta_ptr=(float*)x.delta;
            p.workspace=(float*)scratch;
            if (p.should_zero_workspace())
                checked(cudaMemsetAsync(p.workspace,0,p.workspace_size(),s.stream));
            static_assert(B::kKernelComputesDelta,"Expected fused output reduction");
            if (!B::check_supported(p)) throw std::runtime_error("Unsupported CUTLASS backward");
            attention_kernel_backward_batched_impl<B><<<p.getBlocksGrid(),p.getThreadsGrid(),
                sizeof(typename B::SharedStorage),s.stream>>>(p);
        }
        checked(cudaGetLastError());
    }
};
} // namespace

std::unique_ptr<Plan> cutlass_plan(Shape shape) {
    if (shape.width==64) return std::make_unique<CutlassPlan<64>>(shape);
    return std::make_unique<CutlassPlan<128>>(shape);
}
} // namespace swage
