// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime_api.h>
#include <memory>
#include <cstddef>

// One reusable training plan per decoder. BF16 tensors have BHSD layout.
// The stats buffer belongs to the layer. Workspace lives for graph replay.
namespace swage {
struct Shape {
    int batch, heads, kv, time, width;
    cudaStream_t stream;
};
struct IO {
    const void *q, *k, *v;
    void *out, *stats, *dy, *dq, *dk, *dv, *delta;
};
struct Plan {
    virtual ~Plan() = default;
    size_t bytes = 0;
    size_t version = 0;
    bool compact_kv = false;
    virtual void run(IO io, bool backward, void* workspace) = 0;
};
std::unique_ptr<Plan> cudnn_plan(Shape shape, void* library);
std::unique_ptr<Plan> cutlass_plan(Shape shape);
}
