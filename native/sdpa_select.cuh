// SPDX-License-Identifier: MIT
#pragma once
#include "sdpa.h"
#include <array>
#include <string>

namespace {
using Low = __nv_bfloat16;
struct Measurement {
    float ms=0, relative=0;
    size_t bytes=0, version=0;
    std::string reason="not requested";
};

// Deterministic inputs independent of the model, optimizer and user RNG.
__global__ void probe_inputs(Low* x,int n,int seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    unsigned u=unsigned(i)+seed*7919u;
    u=(u^(u>>16))*0x7feb352du;
    u=(u^(u>>15))*0x846ca68bu;
    x[i]=__float2bfloat16(float(int(u>>16)-32768)/20000.f);
}

__global__ void widen(const Low* x,float* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=__bfloat162float(x[i]);
}

constexpr int samples=2048;
// Compare the same entries even when cuDNN has already reduced GQA gradients.
template<class T>
__global__ void inspect_sdpa(const T* x,float* y,int heads,int stride,int group) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int pos=int((i*2654435761u) % unsigned(heads*stride));
    int index=(pos/stride)*group*stride+pos%stride;
    float v=0;
    for(int j=0;j<group;++j) v+=float(x[index+j*stride]);
    y[i]=v;
}

struct Probe {
    swage::Shape s;
    Buffer<Low> inputs;
    Buffer<float> values,stats,subset,grad;
    cudaEvent_t begin=nullptr,end=nullptr;
    std::array<float,4*samples> baseline{},actual{};
    cudaGraphExec_t graphs[3]{};
    bool replay=false;
    ~Probe() {
        for(auto g:graphs) if(g) cudaGraphExecDestroy(g);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
    void init(swage::Shape shape,bool capture) {
        s=shape;
        replay=capture;
        int n=s.batch*s.heads*s.time*s.width;
        inputs.reserve(size_t(n)*5);
        values.reserve(size_t(n)*4);
        stats.reserve(size_t(s.batch)*s.heads*s.time*2);
        subset.reserve(4*samples);
        grad.reserve(n);
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        for (int j=0;j<4;++j)
            probe_inputs<<<blocks(n),256,0,s.stream>>>(inputs.p+size_t(j)*n,n,j+1);
        widen<<<blocks(n),256,0,s.stream>>>(inputs.p+size_t(3)*n,grad.p,n);
    }
    float measure(swage::Plan* plan,void* workspace,bool checkpoint,Measurement& result,int id,bool validate) {
        const int h=s.batch*s.heads, rows=h*s.time, n=rows*s.width;
        auto q=inputs.p,k=q+n,v=k+n,dy=v+n,cast_dy=dy+n;
        auto out=values.p,dq=out+n,dk=dq+n,dv=dk+n;
        auto delta=stats.p+rows;
        swage::IO io{q,k,v,out,stats.p,dy,dq,dk,dv,delta};
        tile::Data data{q,k,v,out,stats.p,delta,dq,dk,dv,cast_dy,s.time,s.heads/s.kv,h,nullptr,s.heads};
        auto iteration=[&] {
            for(int j=0;j<(checkpoint?2:1);++j) {
                if(plan) plan->run(io,false,workspace);
                else if(s.width==64) tile::run<64>(data,s.stream);
                else tile::run<128>(data,s.stream);
            }
            if(plan) plan->run(io,true,workspace);
            else if(s.width==64) tile::run<64>(data,s.stream,grad.p);
            else tile::run<128>(data,s.stream,grad.p);
        };
        if (!validate) {
            check(cudaEventRecord(begin,s.stream));
            if (replay) check(cudaGraphLaunch(graphs[id],s.stream));
            else iteration();
            check(cudaEventRecord(end,s.stream));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms,begin,end));
            return ms;
        }
        iteration();
        check(cudaGetLastError());
        if (replay) {
            // Reject a backend that runs eagerly but cannot replay a training step.
            cudaGraph_t graph=nullptr;
            check(cudaStreamBeginCapture(s.stream,cudaStreamCaptureModeThreadLocal));
            try { iteration(); }
            catch (...) {
                cudaStreamEndCapture(s.stream,&graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            check(cudaStreamEndCapture(s.stream,&graph));
            auto status=cudaGraphInstantiate(&graphs[id],graph,0);
            cudaGraphDestroy(graph);
            check(status);
            check(cudaGraphLaunch(graphs[id],s.stream));
        }
        for(int j=0;j<4;++j) {
            int heads=j<2?h:s.batch*s.kv;
            int group=plan && plan->compact_kv ? 1 : h/heads;
            auto p=out+size_t(j)*n;
            auto dest=subset.p+j*samples;
            if(plan) inspect_sdpa<<<samples/256,256,0,s.stream>>>((Low*)p,dest,heads,s.time*s.width,group);
            else inspect_sdpa<<<samples/256,256,0,s.stream>>>(p,dest,heads,s.time*s.width,group);
        }
        check(cudaMemcpyAsync(actual.data(),subset.p,sizeof(actual),cudaMemcpyDeviceToHost,s.stream));
        check(cudaStreamSynchronize(s.stream));
        if (!plan) baseline=actual;
        for(int j=0;j<4;++j) {
            double norm=0,err=0;
            for(int i=j*samples;i<(j+1)*samples;++i) {
                double diff=actual[i]-baseline[i];
                norm+=double(baseline[i])*baseline[i];
                err+=diff*diff;
            }
            double relative=std::sqrt(err/std::max(norm,1.e-16));
            if(!std::isfinite(relative)) throw std::runtime_error("Nonfinite SDPA probe");
            result.relative=std::max(result.relative,float(relative));
        }
        if(result.relative>0.04f) throw std::runtime_error("SDPA output or gradient mismatch");
        result.reason.clear();
        return 0;
    }
};

struct Selector {
    std::unique_ptr<swage::Plan> plan;
    std::unique_ptr<Buffer<unsigned char>> scratch;
    Measurement results[3];
    int selected=0;
    bool reused=false;
    void* workspace() const { return scratch ? scratch->p : nullptr; }

    void choose(swage::Shape s,int mode,void* library,size_t limit,bool checkpoint,bool replay,int hint) {
        if (!mode) {
            results[0].reason.clear();
            return;
        }
        require(mode>=1 && mode<=3,"Invalid SDPA selection");
#ifndef SWAGE_VENDOR
        if (mode!=3) throw std::runtime_error("Rebuild with -Vendor to enable cuDNN and CUTLASS");
        results[0].reason.clear();
        results[1].reason=results[2].reason="not built";
#else
        Probe probe;
        try {
            probe.init(s,replay);
            probe.measure(nullptr,nullptr,checkpoint,results[0],0,true);
        } catch (const std::exception&) {
            if (mode!=3 || cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
            results[0].reason.clear();
            results[1].reason=results[2].reason="insufficient probe memory";
            return;
        }
        std::unique_ptr<swage::Plan> options[3];
        std::unique_ptr<Buffer<unsigned char>> buffers[3];
        // Rebuild the winning plan rather than deserializing driver state.
        // Replay and compare it against the native gradients even on a hit.
        if (mode!=3 || hint<0 || hint>2) hint=-1;
        if (hint==0) {
            reused=true;
            results[1].reason=results[2].reason="cached native selection";
            return;
        }
        for(int i=1;i<=2;++i) {
            int id=hint==2 ? 3-i : i;
            if(mode!=3 && id!=mode) continue;
            auto& r=results[id];
            try {
                auto candidate=id==1 ? swage::cudnn_plan(s,library) : swage::cutlass_plan(s);
                r.bytes=candidate->bytes;
                r.version=candidate->version;
                if(r.bytes>limit) throw std::runtime_error("workspace limit");
                auto buffer=std::make_unique<Buffer<unsigned char>>();
                buffer->reserve(r.bytes);
                probe.measure(candidate.get(),buffer->p,checkpoint,r,id,true);
                if (id==hint) {
                    plan=std::move(candidate);
                    scratch=std::move(buffer);
                    selected=id;
                    reused=true;
                    results[3-id].reason="cached selection";
                    return;
                }
                options[id]=std::move(candidate);
                buffers[id]=std::move(buffer);
            } catch(const std::exception& e) {
                cudaGetLastError();
                check(cudaStreamSynchronize(s.stream));
                r.reason=e.what();
                if(mode!=3) throw;
            }
        }
        // Rotate the order to avoid giving a single backend a quiet window.
        std::array<float,5> times[3]{};
        for(int round=0;round<5;++round) {
            for(int j=0;j<3;++j) {
                int id=(round+j)%3;
                if(id && !options[id]) continue;
                auto ptr=buffers[id] ? buffers[id]->p : nullptr;
                times[id][round]=probe.measure(options[id].get(),ptr,checkpoint,results[id],id,false);
            }
        }
        for(int id=0;id<3;++id) {
            if(id && !options[id]) continue;
            std::sort(times[id].begin(),times[id].end());
            auto& r=results[id];
            r.ms=times[id][2];
            if (r.ms<results[selected].ms) selected=id;
        }
        if (mode!=3) selected=mode;
        else {
            const float cutoff=results[selected].ms*1.02f;
            for(int id=0;id<3;++id) {
                auto& r=results[id];
                if (r.ms>0 && r.ms<=cutoff && r.bytes<results[selected].bytes) selected=id;
            }
        }
        plan=std::move(options[selected]);
        scratch=std::move(buffers[selected]);
#endif
    }
};
} // namespace
