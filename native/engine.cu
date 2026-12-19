// SPDX-License-Identifier: MIT
// FP32 dense classifier. Row-major samples and [output, input] weight matrices.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
int blocks(int n) { return (n - 1) / 256 + 1; }

__global__ void activate(float* a, const float* bias, int width, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) a[i] = fmaxf(0.f, a[i] + bias[i % width]);
}

__global__ void gate(float* grad, const float* a, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && a[i] <= 0) grad[i] = 0;
}

// One warp per example. Combine bias, stable cross entropy and d(logits).
__global__ void objective(const float* logits, const float* bias, const int* labels,
                          float* grad, float* losses, int rows, int classes,
                          int* step, float* scale, float lr) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    if (r == 0 && lane == 0) {
        int t = ++(*step);
        scale[0] = lr / (1.f - powf(0.9f, t));
        scale[1] = rsqrtf(1.f - powf(0.999f, t));
    }
    logits += r * classes;
    grad += r * classes;
    float hi = -INFINITY;
    for (int j = lane; j < classes; j += 32) hi = fmaxf(hi, logits[j] + bias[j]);
    for (int d = 16; d; d /= 2) hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, d));
    float z = 0;
    for (int j = lane; j < classes; j += 32) {
        grad[j] = expf(logits[j] + bias[j] - hi);
        z += grad[j];
    }
    for (int d = 16; d; d /= 2) z += __shfl_xor_sync(0xffffffff, z, d);
    int y = labels[r];
    if (lane == 0) losses[r] += logf(z) + (hi - (logits[y] + bias[y]));
    for (int j = lane; j < classes; j += 32)
        grad[j] = (grad[j] / z - float(j == y)) / rows;
}

__global__ void sum_columns(const float* grad, float* db, int rows, int width) {
    __shared__ float partial[8][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int j = 32 * blockIdx.x + lane;
    float sum = 0;
    if (j < width)
        for (int r = warp; r < rows; r += 8) sum += grad[r * width + j];
    partial[warp][lane] = sum;
    __syncthreads();
    if (!warp && j < width) {
        for (int k = 1; k < 8; ++k) sum += partial[k][lane];
        db[j] = sum;
    }
}

// One update across the contiguous trainable suffix of all layers.
__global__ void adamw(float* w, const float* grad, float* m, float* v,
                      int begin, int n, const float* scale, float lr, float wd) {
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float mean = m[i] = 0.9f * m[i] + 0.1f * g;
    float var = v[i] = 0.999f * v[i] + 0.001f * g * g;
    w[i] = w[i] * (1.f - lr * wd) - scale[0] * mean / (sqrtf(var) * scale[1] + 1.e-8f);
}

template<class T> struct Buffer {
    T* p = nullptr;
    size_t capacity = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (p) cudaFree(p); }
    void reserve(size_t n) {
        if (capacity >= n) return;
        if (p) check(cudaFree(p));
        p = nullptr;
        capacity = 0;
        check(cudaMalloc(&p, n * sizeof(T)));
        capacity = n;
    }
};

struct Layer {
    int in, out, offset, bias, input, output;
};

struct Engine {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaGraphExec_t graph = nullptr;
    Buffer<float> state, grad, act, delta, features, losses, scale, cached;
    Buffer<int> labels, target, step;
    std::vector<Layer> layers;
    int batch, count, first, updates = 0, loaded = 0;
    float lr, wd;
    bool replay, cache;

    ~Engine() {
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    void init(const int* dims, int depth, int bs, int params, const float* initial,
              int start, float rate, float decay, bool head, bool capture, bool cache_body) {
        require(depth > 0 && depth <= 128 && bs > 0 && start >= 0, "Invalid network or step");
        require(rate > 0 && decay >= 0 && std::isfinite(rate * decay), "Invalid optimizer");
        batch = bs;
        lr = rate;
        wd = decay;
        replay = capture;
        require(!cache_body || (head && depth > 1), "Feature caching requires a frozen body");
        cache = cache_body;
        first = head ? depth - 1 : 0;
        updates = start;
        long long weights = 0, cells = 0;
        for (int i = 0; i < depth; ++i) {
            int a = dims[i], b = dims[i + 1];
            require(a > 0 && b > 0 && b <= 1048576, "Invalid layer width");
            long long bias = weights + 1LL * a * b, next = cells + 1LL * batch * a;
            require(bias + b <= INT_MAX / 3 && next + 1LL * batch * b < INT_MAX, "Network too large");
            layers.push_back({a, b, int(weights), int(bias), int(cells), int(next)});
            weights = bias + b;
            cells = next;
        }
        require(weights == params && layers.back().out >= 2, "Inconsistent parameter count or classes");
        count = params;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, stream));
        check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
        state.reserve(3 * count);
        grad.reserve(count);
        act.reserve(cells + batch * layers.back().out);
        delta.reserve(act.capacity);
        losses.reserve(batch);
        target.reserve(batch);
        scale.reserve(2);
        step.reserve(1);
        check(cudaMemcpyAsync(state.p, initial, 3ULL * count * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(step.p, &start, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }

    void mm(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
            const float* a, const float* b, float* c) {
        const float one = 1, zero = 0;
        check(cublasSgemm(blas, ta, tb, m, n, k, &one, a, ta == CUBLAS_OP_N ? m : k,
                          b, tb == CUBLAS_OP_N ? k : n, &zero, c, m));
    }

    void forward(int rows, int begin, int end) {
        for (int i = begin; i < end; ++i) {
            const auto& l = layers[i];
            mm(CUBLAS_OP_T, CUBLAS_OP_N, l.out, rows, l.in,
               state.p + l.offset, act.p + l.input, act.p + l.output);
            if (i + 1 < int(layers.size()))
                activate<<<blocks(rows * l.out), 256, 0, stream>>>(
                    act.p + l.output, state.p + l.bias, l.out, rows * l.out);
        }
    }

    void update(int rows) {
        const auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
        float *w = state.p, *a = act.p, *d = delta.p;
        const auto& last = layers.back();
        forward(rows, cache ? first : 0, int(layers.size()));
        objective<<<(rows + 7) / 8, 256, 0, stream>>>(
            a + last.output, w + last.bias, target.p, d + last.output, losses.p,
            rows, last.out, step.p, scale.p, lr);
        for (int i = int(layers.size()) - 1; i >= first; --i) {
            const auto& l = layers[i];
            mm(N, T, l.in, l.out, rows, a + l.input, d + l.output, grad.p + l.offset);
            sum_columns<<<(l.out + 31) / 32, 256, 0, stream>>>(
                d + l.output, grad.p + l.bias, rows, l.out);
            if (i > first) {
                mm(N, N, l.in, rows, l.out, w + l.offset, d + l.output, d + l.input);
                gate<<<blocks(rows * l.in), 256, 0, stream>>>(d + l.input, a + l.input, rows * l.in);
            }
        }
        int begin = layers[first].offset;
        adamw<<<blocks(count - begin), 256, 0, stream>>>(
            w, grad.p, w + count, w + 2 * count, begin, count, scale.p, lr, wd);
        check(cudaGetLastError());
    }

    void capture_graph() {
        cudaGraph_t recorded = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            update(batch);
        } catch (...) {
            cudaStreamEndCapture(stream, &recorded);
            if (recorded) cudaGraphDestroy(recorded);
            throw;
        }
        check(cudaStreamEndCapture(stream, &recorded));
        auto status = cudaGraphInstantiate(&graph, recorded, 0);
        cudaGraphDestroy(recorded);
        check(status);
    }

    void upload(const float* x, const int* y, int rows) {
        loaded = 0;
        require(rows > 0, "Empty dataset");
        for (int i = 0; i < rows; ++i)
            require(y[i] >= 0 && y[i] < layers.back().out, "Label out of range");
        size_t width = layers.front().in;
        features.reserve(width * rows);
        labels.reserve(rows);
        check(cudaMemcpyAsync(features.p, x, width * rows * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(labels.p, y, rows * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (cache) {
            const auto& head = layers[first];
            cached.reserve(size_t(rows) * head.in);
            for (int row = 0; row < rows;) {
                int n = std::min(batch, rows - row);
                check(cudaMemcpyAsync(act.p, features.p + row * width, n * width * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
                forward(n, 0, first);
                check(cudaMemcpyAsync(cached.p + size_t(row) * head.in, act.p + head.input,
                                      size_t(n) * head.in * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                row += n;
            }
        }
        loaded = rows;
    }

    void epoch(float* out) {
        int rows = loaded;
        require(rows > 0 && (rows - 1) / batch < INT_MAX - updates, "Missing dataset or too many steps");
        const auto& input = layers[cache ? first : 0];
        size_t width = input.in;
        const float* data = cache ? cached.p : features.p;
        check(cudaMemsetAsync(losses.p, 0, batch * sizeof(float), stream));
        for (int row = 0; row < rows;) {
            int n = std::min(batch, rows - row);
            check(cudaMemcpyAsync(act.p + input.input, data + row * width, n * width * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(target.p, labels.p + row, n * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            if (replay && n == batch) {
                if (!graph) capture_graph();
                check(cudaGraphLaunch(graph, stream));
            } else {
                update(n);
            }
            ++updates;
            row += n;
        }
        check(cudaMemcpyAsync(out, losses.p, batch * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }
};

template<class F> const char* guarded(F fn) {
    static thread_local char error[512];
    try {
        fn();
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
        return error;
    }
}
} // namespace

// A handle belongs to one thread and CUDA device. A non-null result describes an error.
API const char* sw_create(void** out, const int* dims, int depth, int batch, int count,
                          const float* state, int step, float lr, float wd, int head, int graph, int cache) {
    return guarded([&] {
        auto engine = std::make_unique<Engine>();
        engine->init(dims, depth, batch, count, state, step, lr, wd, head, graph, cache);
        *out = engine.release();
    });
}
API const char* sw_epoch(void* handle, const float* x, const int* y, int rows, float* losses) {
    return guarded([&] {
        auto& e = *static_cast<Engine*>(handle);
        if (x) e.upload(x, y, rows);
        if (losses) e.epoch(losses);
        else check(cudaStreamSynchronize(e.stream));
    });
}
API const char* sw_read(void* handle, float* dst) {
    return guarded([&] {
        auto& e = *static_cast<Engine*>(handle);
        check(cudaMemcpy(dst, e.state.p, 3ULL * e.count * sizeof(float), cudaMemcpyDeviceToHost));
    });
}
API void sw_close(void* handle) { delete static_cast<Engine*>(handle); }
