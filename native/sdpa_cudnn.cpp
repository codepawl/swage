// SPDX-License-Identifier: MIT
#define NOMINMAX
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <windows.h>
#include <cudnn_frontend.h>
#include "sdpa.h"
#include <mutex>
#include <stdexcept>

namespace cudnn_frontend { HMODULE cudnn_dlhandle = nullptr; }
namespace swage {
namespace {
namespace fe = cudnn_frontend;

void success(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error("cuDNN handle error " + std::to_string(int(status)));
}
void success(fe::error_t status) {
    if (!status.is_good()) throw std::runtime_error(status.get_message());
}

struct Handle {
    cudnnHandle_t value = nullptr;
    ~Handle() { if (value) fe::detail::destroy_handle(value); }
};

struct CudnnPlan final : Plan {
    Handle handle;
    fe::graph::Graph fwd, bwd;
    using Pack = std::unordered_map<int64_t,void*>;
    static constexpr int64_t Q=1, K=2, V=3, O=4, STATS=5, DY=6, DQ=7, DK=8, DV=9;

    explicit CudnnPlan(Shape s) {
        compact_kv=true;
        version=fe::detail::get_backend_version();
        success(fe::detail::create_handle(&handle.value));
        success(fe::detail::set_stream(handle.value,s.stream));
        const int64_t b=s.batch,h=s.heads,k=s.kv,t=s.time,d=s.width;
        auto set=[&](auto& node, int64_t heads, int64_t uid) -> auto& {
            return node.set_dim({b,heads,t,d}).set_stride({heads*t*d,t*d,d,1}).set_uid(uid);
        };
        const float scale=1.f/std::sqrt(float(d));
        for (auto* graph : {&fwd,&bwd}) {
            graph->set_io_data_type(fe::DataType_t::BFLOAT16)
                  .set_intermediate_data_type(fe::DataType_t::FLOAT)
                  .set_compute_data_type(fe::DataType_t::FLOAT);
            auto input=[&](int64_t n, int64_t uid) {
                fe::graph::Tensor_attributes a;
                return graph->tensor(set(a,n,uid));
            };
            auto q=input(h,Q), key=input(k,K), v=input(k,V);
            if (graph==&fwd) {
                auto options=fe::graph::SDPA_attributes().set_generate_stats(true)
                    .set_attn_scale(scale).set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT)
                    .set_diagonal_band_right_bound(0);
                auto [out,stats]=graph->sdpa(q,key,v,options);
                set(*out,h,O).set_output(true);
                stats->set_output(true).set_data_type(fe::DataType_t::FLOAT).set_uid(STATS);
            } else {
                auto stats=graph->tensor(fe::graph::Tensor_attributes().set_uid(STATS)
                    .set_dim({b,h,t,1}).set_stride({h*t,t,1,1}).set_data_type(fe::DataType_t::FLOAT));
                auto options=fe::graph::SDPA_backward_attributes().set_attn_scale(scale)
                    .set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0);
                auto [dq,dk,dv]=graph->sdpa_backward(q,key,v,input(h,O),input(h,DY),stats,options);
                set(*dq,h,DQ).set_output(true);
                set(*dk,k,DK).set_output(true);
                set(*dv,k,DV).set_output(true);
            }
            success(graph->build(handle.value,{fe::HeurMode_t::A}));
            bytes=std::max(bytes,size_t(graph->get_workspace_size()));
        }
    }

    void run(IO x, bool back, void* scratch) override {
        Pack args{{Q,const_cast<void*>(x.q)},{K,const_cast<void*>(x.k)},{V,const_cast<void*>(x.v)},
                  {O,x.out},{STATS,x.stats}};
        if (back) args.insert({{DY,x.dy},{DQ,x.dq},{DK,x.dk},{DV,x.dv}});
        success((back?bwd:fwd).execute(handle.value,args,scratch));
    }
};
} // namespace

std::unique_ptr<Plan> cudnn_plan(Shape shape, void* library) {
    if (!library) throw std::runtime_error("cuDNN 9 runtime unavailable");
    static std::once_flag init;
    std::call_once(init,[&] { fe::cudnn_dlhandle=static_cast<HMODULE>(library); });
    if (fe::cudnn_dlhandle!=library) throw std::runtime_error("Another cuDNN runtime is active");
    return std::make_unique<CudnnPlan>(shape);
}
} // namespace swage
