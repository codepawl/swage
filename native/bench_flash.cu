// SPDX-License-Identifier: MIT
// Standalone attention benchmark. Time one forward and all input gradients,
// excluding QKV layout, CPU transfers, allocations and correctness checks.
#include "runtime.cuh"
#include <cuda_bf16.h>
#include <cfloat>
#include <random>
#include "flash.cuh"
#include "flash_bf16.cuh"

namespace {
struct Timing {
    cudaEvent_t begin, end;
    Timing() {
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
    }
    ~Timing() {
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
    template<class F> float measure(F fn) {
        check(cudaEventRecord(begin));
        fn();
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms,begin,end));
        return ms;
    }
};

void series(const std::vector<float>& v) {
    std::printf("[");
    for (size_t i=0;i<v.size();++i) std::printf("%s%.9g",i?", ":"",v[i]);
    std::printf("]");
}

bool compare(int t) {
    constexpr int heads=8, d=64;
    const int rows=heads*t, n=rows*d, grid=blocks(rows*32);
    Buffer<float> src, ref, actual, lse, delta;
    Buffer<tile::B> compact;
    src.reserve(4*n);
    ref.reserve(4*n);
    actual.reserve(4*n);
    compact.reserve(4*n);
    lse.reserve(rows);
    delta.reserve(rows);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<float> x(n), y(n);
    std::vector<tile::B> low(n);
    for (int i=0;i<4;++i) {
        for (int j=0;j<n;++j) {
            low[j]=__float2bfloat16(normal(rng));
            x[j]=__bfloat162float(low[j]);
        }
        check(cudaMemcpy(src.p+i*n,x.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(compact.p+i*n,low.data(),n*sizeof(tile::B),cudaMemcpyHostToDevice));
    }
    auto legacy=[&] {
        auto q=pair64(src.p), k=pair64(src.p+n), v=pair64(src.p+2*n), dy=pair64(src.p+3*n);
        flash_forward<<<grid,256>>>(q,k,v,pair64(ref.p),lse.p,t,rows);
        flash_dq<<<grid,256>>>(q,k,v,pair64(ref.p),dy,lse.p,delta.p,pair64(ref.p+n),t,rows);
        flash_dkv<<<grid,256>>>(q,k,v,dy,lse.p,delta.p,pair64(ref.p+2*n),pair64(ref.p+3*n),t,rows);
    };
    tile::Data data{compact.p,compact.p+n,compact.p+2*n,actual.p,lse.p,delta.p,
                    actual.p+n,actual.p+2*n,actual.p+3*n,compact.p+3*n,t,1,heads,nullptr,heads};
    auto mma=[&] {
        tile::run<64>(data,nullptr);
        tile::run<64>(data,nullptr,src.p+3*n);
    };
    Timing timer;
    timer.measure(legacy);
    timer.measure(mma);
    std::vector<float> old_ms, new_ms, relative;
    for (int i=0;i<8;++i) {
        if (i%2) new_ms.push_back(timer.measure(mma));
        old_ms.push_back(timer.measure(legacy));
        if (!(i%2)) new_ms.push_back(timer.measure(mma));
    }
    bool pass=true;
    for (int i=0;i<4;++i) {
        check(cudaMemcpy(x.data(),ref.p+i*n,n*sizeof(float),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(),actual.p+i*n,n*sizeof(float),cudaMemcpyDeviceToHost));
        double norm=0, error=0;
        for (int j=0;j<n;++j) {
            double diff=double(x[j])-y[j];
            norm+=double(x[j])*x[j];
            error+=diff*diff;
        }
        double rel=std::sqrt(error/norm);
        if (!std::isfinite(rel)) throw std::runtime_error("Nonfinite attention result");
        relative.push_back(float(rel));
        pass &= rel<0.02;
    }
    std::printf("{\"length\":%d,\"legacy_fp32_ms\":",t);
    series(old_ms);
    std::printf(",\"mma_bf16_ms\":");
    series(new_ms);
    std::printf(",\"relative_l2_out_dq_dk_dv\":");
    series(relative);
    std::printf("}");
    return pass;
}
} // namespace

int main() {
    try {
        cudaDeviceProp device{};
        check(cudaGetDeviceProperties(&device,0));
        std::printf("{\"gpu\":\"%s\",\"seed\":42,\"heads\":8,\"head_dim\":64,\"cases\":[\n",device.name);
        bool pass=true;
        for (int t : {512,1024,2048,4096,8192}) {
            if (t!=512) std::printf(",\n");
            pass &= compare(t);
        }
        std::printf("\n]}\n");
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 2;
    }
}
