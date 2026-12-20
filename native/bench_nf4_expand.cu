// SPDX-License-Identifier: MIT
// Provide nf4_previous.cuh on the include path. See LLM.md for a pinned baseline.
#include "runtime.cuh"
#include "nf4.cuh"
#define nf4 previous_nf4
#include "nf4_previous.cuh"
#undef nf4
#include <random>

namespace {
__global__ void compare_vectors(const uint4* reference,const uint4* candidate,int count,int* errors) {
    int index=blockDim.x*blockIdx.x+threadIdx.x;
    if (index>=count) return;
    uint4 a=reference[index], b=candidate[index];
    if (a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w) atomicAdd(errors,1);
}

struct Event {
    cudaEvent_t value;
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

void measure(int weights,std::mt19937& random) {
    const int count=weights/8;
    std::vector<unsigned> codes(count);
    std::vector<nf4::B> scales(weights/64);
    for (auto& code:codes) code=random();
    for (auto& scale:scales) scale=__float2bfloat16(float(random()%65536)/65536);

    Buffer<unsigned> packed;
    Buffer<nf4::B> maxima;
    Buffer<uint4> reference,candidate;
    Buffer<int> errors;
    errors.reserve(1);
    packed.reserve(count);
    maxima.reserve(scales.size());
    reference.reserve(count);
    candidate.reserve(count);
    check(cudaMemset(errors.p,0,sizeof(int)));
    check(cudaMemcpy(packed.p,codes.data(),count*sizeof(unsigned),cudaMemcpyHostToDevice));
    check(cudaMemcpy(maxima.p,scales.data(),scales.size()*sizeof(nf4::B),cudaMemcpyHostToDevice));
    auto launch=[&](bool current) {
        if (current) nf4::expand<<<blocks(count),256>>>(packed.p,maxima.p,candidate.p,count);
        else previous_nf4::expand<<<blocks(count),256>>>(packed.p,maxima.p,reference.p,count);
    };

    Event begin,end;
    for (int i=0;i<10;++i) launch(i%2);
    compare_vectors<<<blocks(count),256>>>(reference.p,candidate.p,count,errors.p);
    int mismatches;
    check(cudaMemcpy(&mismatches,errors.p,sizeof(int),cudaMemcpyDeviceToHost));
    std::printf("{\"weights\":%d,\"mismatched_vectors\":%d,\"pairs_ms\":[",weights,mismatches);
    for (int i=0;i<12;++i) {
        float times[2];
        for (int j=0;j<2;++j) {
            int mode=(i+j)%2;
            check(cudaEventRecord(begin.value));
            for (int k=0;k<20;++k) launch(mode);
            check(cudaEventRecord(end.value));
            check(cudaEventSynchronize(end.value));
            check(cudaEventElapsedTime(&times[mode],begin.value,end.value));
        }
        std::printf("%s[%.9g,%.9g]",i?",":"",times[0]/20,times[1]/20);
    }
    std::printf("]}\n");
    require(mismatches==0,"Expanded BF16 weights differ");
}
} // namespace

int main() {
    try {
        std::mt19937 random(42);
        for (int weights:{64,3584*512,3584*3584,3584*18944,3584*18944*2}) measure(weights,random);
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
    return 0;
}
