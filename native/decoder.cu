// SPDX-License-Identifier: MIT
// Fixed-shape Llama decoder. Dense tensors are row-major. Attention uses [B,H,T,D].
#include "runtime.cuh"
#include <functional>
#include <cfloat>

namespace {
constexpr int threads = 256;

template<bool Max = false>
__device__ float reduce(float x) {
    __shared__ float tmp[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int s = 16; s; s >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, s);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (!lane) tmp[warp] = x;
    __syncthreads();
    // Replicate all eight warp totals in every eight-lane subgroup.
    x = tmp[lane % 8];
    __syncthreads();
    for (int s = 4; s; s >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, s);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool Back>
__global__ void embed(const int* ids, float* table, float* x, int n, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t j = size_t(ids[i / h]) * h + i % h;
    if (Back) atomicAdd(table + j, x[i]);
    else x[i] = table[j];
}

template<bool Back>
__global__ void rms(const float* x, const float* w, float* y, float* dx,
                    float* dw, const float* dy, int h, float eps) {
    int row = blockIdx.x * h;
    float s = 0, dot = 0;
    for (int j = threadIdx.x; j < h; j += threads) {
        float a = x[row + j];
        s += a * a;
        if (Back) dot += dy[row + j] * w[j] * a;
    }
    float inv = rsqrtf(eps + reduce(s) / h);
    if (Back) dot = reduce(dot) * inv * inv / h;
    for (int j = threadIdx.x; j < h; j += threads) {
        int i = row + j;
        if (Back) {
            dx[i] += inv * (dy[i] * w[j] - x[i] * dot);
            if (dw) atomicAdd(dw + j, dy[i] * x[i] * inv);
        } else y[i] = x[i] * inv * w[j];
    }
}

// Expand grouped keys/values during packing. Fold each group in the reverse pass.
template<bool Back>
__global__ void layout(float* flat, float* packed, int count, int heads, int kv,
                       int time, int d, const float* rope) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int j = i % d, t = i / d % time;
    int b = i / (time * d * heads), head = i / (time * d) % heads;
    int group = heads / kv;
    int pos = ((b * time + t) * kv + head / group) * d + j;
    int shift = j < d/2 ? d/2 : -d/2;
    float c = 1, s = 0;
    if (rope) {
        c = rope[t*d + j % (d/2)];
        s = rope[t*d + j % (d/2) + d/2] * (shift > 0 ? -1.f : 1.f);
    }
    if (!Back) {
        packed[i] = c * flat[pos] + s * flat[pos + shift];
    } else if (head % group == 0) {
        float g = 0;
        for (int k = 0; k < group; ++k) {
            int idx = i + k * time * d;
            g += c * packed[idx] - s * packed[idx + shift];
        }
        flat[pos] = g;
    }
}

template<bool Back>
__global__ void causal(float* prob, float* grad, int time, float scale) {
    int end = blockIdx.x % time;
    prob += blockIdx.x * time;
    float val = Back ? 0 : -FLT_MAX;
    for (int j = threadIdx.x; j <= end; j += threads)
        val = Back ? val + prob[j] * grad[blockIdx.x * time + j] : fmaxf(val, prob[j]);
    if (Back) {
        float dot = reduce(val);
        grad += blockIdx.x * time;
        for (int j = threadIdx.x; j < time; j += threads)
            grad[j] = j <= end ? prob[j] * (grad[j] - dot) * scale : 0.f;
    } else {
        float hi = reduce<true>(val), sum = 0;
        for (int j = threadIdx.x; j < time; j += threads) {
            prob[j] = j <= end ? expf((prob[j] - hi) * scale) : 0.f;
            sum += prob[j];
        }
        float z = reduce(sum);
        for (int j = threadIdx.x; j <= end; j += threads) prob[j] /= z;
    }
}

template<bool Back>
__global__ void swiglu(const float* gate, const float* up, float* out, float* dg,
                       float* du, const float* dy, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i], sig = 1.f / (1.f + expf(-g));
    if (Back) {
        dg[i] = dy[i] * up[i] * sig * (1.f + g * (1.f - sig));
        du[i] = dy[i] * g * sig;
    } else out[i] = g * sig * up[i];
}

__global__ void add(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// -100 marks prompt and padding positions. Denominator counts supervised tokens.
__global__ void cross_entropy(const float* logits, const int* labels, int vocab,
                              float* grad, float* loss, int* step, float* scale, float lr) {
    int row = blockIdx.x, y = labels[row];
    if (step && !row && !threadIdx.x) {
        int t = ++*step;
        scale[0] = lr / (1.f - powf(.9f, t));
        scale[1] = rsqrtf(1.f - powf(.999f, t));
    }
    logits += row * vocab;
    if (grad) grad += row * vocab;
    if (y < 0) {
        if (grad) for (int j = threadIdx.x; j < vocab; j += threads) grad[j] = 0;
        if (!threadIdx.x) loss[row] = 0;
        return;
    }
    float hi = -FLT_MAX;
    for (int j = threadIdx.x; j < vocab; j += threads) hi = fmaxf(hi, logits[j]);
    hi = reduce<true>(hi);
    float z = 0;
    for (int j = threadIdx.x; j < vocab; j += threads) {
        float v = expf(logits[j] - hi);
        if (grad) grad[j] = v;
        z += v;
    }
    z = reduce(z);
    if (!threadIdx.x) loss[row] = logf(z) + (hi - logits[y]);
    if (grad) for (int j = threadIdx.x; j < vocab; j += threads)
        grad[j] = (grad[j] / z - float(j == y)) / labels[gridDim.x];
}

// Operations record a static forward and reverse program. CUDA Graphs capture
// the entire update after a real warm-up. Activations never cross into Python.
struct Tensor { float *x, *g; int width; };
struct Param { Tensor tensor; int count; bool loaded; };

// Chunk allocation avoids one cudaMalloc per activation. Buffers stay put
// across graph launches, including the final partial (masked) minibatch.
struct Arena {
    std::vector<std::unique_ptr<Buffer<float>>> chunks;
    size_t left = 0;
    float* take(size_t n) {
        n = (n + 63) & ~size_t(63);
        if (n > left) {
            auto buf = std::make_unique<Buffer<float>>();
            left = std::max(n, size_t(1 << 22));
            buf->reserve(left);
            chunks.push_back(std::move(buf));
        }
        auto& chunk = *chunks.back();
        float* result = chunk.p + chunk.capacity - left;
        left -= n;
        return result;
    }
    void zero(cudaStream_t stream) {
        for (auto& chunk : chunks)
            check(cudaMemsetAsync(chunk->p, 0, chunk->capacity * sizeof(float), stream));
    }
};

struct Decoder {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaGraphExec_t graph = nullptr;
    Arena values, grads;
    Buffer<float> base, trainable, derivative, m, v, loss, scale, rope;
    Buffer<int> tokens, step;
    std::vector<Param> params;
    std::vector<std::function<void()>> forward, backward;
    int rows, batch, time, h, heads, kv, d, ff, vocab, rank;
    int train_count = 0, frozen_count = 0, updates = 0;
    bool replay;
    float lr, wd, eps;
    Tensor logits{};

    ~Decoder() {
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    Tensor tmp(int width) {
        require(width > 0 && int64_t(width) * rows < INT_MAX, "Activation too large");
        return {values.take(rows * width), grads.take(rows * width), width};
    }

    Tensor param(int out, int in, bool adapter=false) {
        bool train = !rank || adapter;
        int& offset = train ? train_count : frozen_count;
        auto& buf = train ? trainable : base;
        size_t n = size_t(out) * in;
        require(n + offset <= buf.capacity, "Unexpected parameter layout");
        Tensor w{buf.p + offset, train ? derivative.p + offset : nullptr, out};
        params.push_back({w, int(n), false});
        offset += int(n);
        return w;
    }

    // Column-major view of contiguous row-major matrices.
    void gemm(bool ta, bool tb, int a, int b, int k, float* x, float* y,
              float* z, bool accum=false, int count=1) {
        const float one = 1.f, beta = accum ? 1.f : 0.f;
        auto opx = ta ? CUBLAS_OP_T : CUBLAS_OP_N, opy = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
        if (count == 1)
            check(cublasSgemm(blas, opx, opy, a, b, k, &one, x, ta ? k : a,
                              y, tb ? b : k, &beta, z, a));
        else
            check(cublasSgemmStridedBatched(blas, opx, opy, a, b, k, &one, x, ta ? k : a,
                  a*k, y, tb ? b : k, b*k, &beta, z, a, a*b, count));
    }

    Tensor linear(Tensor x, Tensor w) {
        Tensor y = tmp(w.width);
        forward.emplace_back([=] {
            gemm(true, false, w.width, rows, x.width, w.x, x.x, y.x);
        });
        backward.emplace_back([=] {
            if (w.g) gemm(false, true, x.width, w.width, rows, x.x, y.g, w.g);
            gemm(false, false, x.width, rows, w.width, w.x, y.g, x.g, true);
        });
        return y;
    }

    // y is a fresh linear output. Its reverse operation needs only y.g.
    Tensor plus(Tensor y, Tensor x) {
        int n = rows * x.width;
        forward.emplace_back([=] { add<<<blocks(n),threads,0,stream>>>(y.x, x.x, n); });
        backward.emplace_back([=] { add<<<blocks(n),threads,0,stream>>>(x.g, y.g, n); });
        return y;
    }

    Tensor project(Tensor x, int out, bool adapt=false) {
        auto y = linear(x, param(out, x.width));
        if (!adapt || !rank) return y;
        auto a = linear(x, param(rank, x.width, true));
        return plus(y, linear(a, param(out, rank, true))); // LoRA alpha = rank
    }

    Tensor norm(Tensor x) {
        auto w = param(1, h), y = tmp(h);
        forward.emplace_back([=] {
            rms<false><<<rows,threads,0,stream>>>(x.x, w.x, y.x, nullptr, nullptr, nullptr, h, eps);
        });
        backward.emplace_back([=] {
            if (w.g) check(cudaMemsetAsync(w.g,0,h*sizeof(float),stream));
            rms<true><<<rows,threads,0,stream>>>(x.x, w.x, nullptr, x.g, w.g, y.g, h, eps);
        });
        return y;
    }

    Tensor pack(Tensor x, int groups, bool rotate) {
        auto y = tmp(h);
        int n = rows * h;
        forward.emplace_back([=] {
            layout<false><<<blocks(n),threads,0,stream>>>(x.x,y.x,n,heads,groups,time,d,rotate ? rope.p : nullptr);
        });
        backward.emplace_back([=] {
            layout<true><<<blocks(n),threads,0,stream>>>(x.g,y.g,n,heads,groups,time,d,rotate ? rope.p : nullptr);
        });
        return y;
    }

    Tensor attention(Tensor input) {
        auto q = pack(project(input, h, true), heads, true);
        auto k = pack(project(input, kv*d), kv, true);
        auto val = pack(project(input, kv*d, true), kv, false);
        auto p = tmp(heads*time), context = tmp(h), y = tmp(h);
        int groups = batch * heads, n = rows*h;
        float factor = 1.f / std::sqrt(float(d));
        forward.emplace_back([=] {
            gemm(true,false,time,time,d,k.x,q.x,p.x,false,groups);
            causal<false><<<rows*heads,threads,0,stream>>>(p.x,nullptr,time,factor);
            gemm(false,false,d,time,time,val.x,p.x,context.x,false,groups);
            layout<true><<<blocks(n),threads,0,stream>>>(y.x,context.x,n,heads,heads,time,d,nullptr);
        });
        backward.emplace_back([=] {
            layout<false><<<blocks(n),threads,0,stream>>>(y.g,context.g,n,heads,heads,time,d,nullptr);
            gemm(false,true,d,time,time,context.g,p.x,val.g,false,groups);
            gemm(true,false,time,time,d,val.x,context.g,p.g,false,groups);
            causal<true><<<rows*heads,threads,0,stream>>>(p.x,p.g,time,factor);
            gemm(false,false,d,time,time,k.x,p.g,q.g,false,groups);
            gemm(false,true,d,time,time,q.x,p.g,k.g,false,groups);
        });
        return project(y,h);
    }

    Tensor mlp(Tensor input) {
        auto gate = project(input, ff), up = project(input, ff), product = tmp(ff);
        int n = rows * ff;
        forward.emplace_back([=] {
            swiglu<false><<<blocks(n),threads,0,stream>>>(gate.x,up.x,product.x,nullptr,nullptr,nullptr,n);
        });
        backward.emplace_back([=] {
            swiglu<true><<<blocks(n),threads,0,stream>>>(gate.x,up.x,nullptr,gate.g,up.g,product.g,n);
        });
        return project(product,h);
    }

    void init(const int* shape, int frozen, int train, const float* rotary,
              float epsilon, float rate, float decay, bool capture, int start) {
        batch=shape[0]; time=shape[1]; h=shape[2]; heads=shape[3]; kv=shape[4];
        ff=shape[5]; vocab=shape[6]; rank=shape[7]; int depth=shape[8];
        for (int i=0; i<9; ++i)
            require(shape[i] >= (i==7 ? 0 : 1) && shape[i] <= (1<<20), "Invalid dimension");
        require(depth<=256 && h%heads==0 && heads%kv==0 && (h/heads)%2==0 &&
                int64_t(batch)*time <= 65536 && int64_t(heads)*time < INT_MAX &&
                int64_t(batch)*time*vocab < INT_MAX && frozen>=0 && train>0 &&
                (rank==0 || frozen>0) && start>=0, "Invalid decoder shape");
        rows=batch*time; d=h/heads; lr=rate; wd=decay; eps=epsilon; replay=capture; updates=start;
        require(lr>0 && wd>=0 && eps>0 && std::isfinite(eps+lr+wd), "Invalid optimizer or epsilon");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, stream));
        check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
        base.reserve(frozen);
        trainable.reserve(train);
        derivative.reserve(train);
        m.reserve(train); v.reserve(train);
        check(cudaMemsetAsync(m.p,0,size_t(train)*sizeof(float),stream));
        check(cudaMemsetAsync(v.p,0,size_t(train)*sizeof(float),stream));
        tokens.reserve(2*rows+1); step.reserve(1); scale.reserve(2);
        loss.reserve(rows); rope.reserve(time*d);
        check(cudaMemcpyAsync(rope.p,rotary,time*d*sizeof(float),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(step.p,&start,sizeof(int),cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
        auto table=param(vocab,h), input=tmp(h);
        int n=rows*h;
        forward.emplace_back([=] { embed<false><<<blocks(n),threads,0,stream>>>(tokens.p,table.x,input.x,n,h); });
        if (!rank) backward.emplace_back([=] {
            embed<true><<<blocks(n),threads,0,stream>>>(tokens.p,table.g,input.g,n,h);
        });
        auto x = input;
        for (int i=0;i<depth;++i) {
            x=plus(attention(norm(x)),x);
            x=plus(mlp(norm(x)),x);
        }
        auto final=norm(x);
        logits=linear(final,table);
        require(train_count==train && frozen_count==frozen, "Unused weights");
    }

    void run(bool training) {
        for (auto& f : forward) f();
        // Matrix gradients overwrite their buffers. Tied embedding scatter runs
        // after the output GEMM. Only RMSNorm needs explicit parameter clears.
        if (training) grads.zero(stream);
        cross_entropy<<<rows,threads,0,stream>>>(logits.x,tokens.p+rows,vocab,
            training ? logits.g : nullptr,loss.p,training ? step.p : nullptr,scale.p,lr);
        if (training) {
            for (auto it=backward.rbegin();it!=backward.rend();++it) (*it)();
            adamw<<<blocks(train_count),threads,0,stream>>>(trainable.p,derivative.p,m.p,v.p,
                0,train_count,scale.p,lr,wd);
        }
        check(cudaGetLastError());
    }

    void capture_graph() {
        cudaGraph_t recorded = nullptr;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try { run(true); }
        catch (...) {
            cudaStreamEndCapture(stream,&recorded);
            if (recorded) cudaGraphDestroy(recorded);
            throw;
        }
        check(cudaStreamEndCapture(stream,&recorded));
        auto status=cudaGraphInstantiate(&graph,recorded,0);
        cudaGraphDestroy(recorded);
        check(status);
    }

    void process(const int* input, bool training, float* losses, float* last) {
        require(updates<INT_MAX && input[2*rows]>0, "Invalid step or target count");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        for (int i=0;i<rows;++i) {
            int x=input[i], y=input[rows+i];
            require(x>=0 && x<vocab && (y==-100 || (y>=0 && y<vocab)), "Invalid token id");
        }
        check(cudaMemcpyAsync(tokens.p,input,(2*rows+1)*sizeof(int),cudaMemcpyHostToDevice,stream));
        if (training && replay && updates) {
            if (!graph) capture_graph();
            check(cudaGraphLaunch(graph,stream));
        } else run(training);
        if (training) ++updates;
        check(cudaMemcpyAsync(losses,loss.p,rows*sizeof(float),cudaMemcpyDeviceToHost,stream));
        if (last) check(cudaMemcpyAsync(last,logits.x+(rows-1)*vocab,vocab*sizeof(float),
                                        cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
    }
};
} // namespace

API const char* lm_create(void** out,const int* shape,int frozen,int train,const float* rotary,
                          float eps,float lr,float wd,int graph,int start) {
    return guarded([&] {
        auto e=std::make_unique<Decoder>();
        e->init(shape,frozen,train,rotary,eps,lr,wd,graph,start);
        *out=e.release();
    });
}
API const char* lm_tensor(void* handle,int idx,float* data,int n,int read) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        float* device;
        if (idx<0) {
            require((idx==-1 || idx==-2) && n==e.train_count, "Invalid moment buffer");
            device=idx==-1 ? e.m.p : e.v.p;
        } else {
            auto& p=e.params.at(idx);
            require(p.count==n && (!read || p.loaded), "Unexpected parameter size or missing weights");
            device=p.tensor.x;
        }
        check(cudaMemcpyAsync(read ? data : device, read ? device : data, size_t(n)*sizeof(float),
                              read ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,e.stream));
        check(cudaStreamSynchronize(e.stream));
        if (!read && idx>=0) e.params[idx].loaded=true;
    });
}
API const char* lm_batch(void* handle,const int* input,int train,float* loss,float* last) {
    return guarded([&] { static_cast<Decoder*>(handle)->process(input,train,loss,last); });
}
API void lm_close(void* handle) { delete static_cast<Decoder*>(handle); }
