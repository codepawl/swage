// SPDX-License-Identifier: MIT
// Fixed-shape Llama and Qwen2 decoder. Dense tensors are row-major. Attention uses [B,H,T,D].
#include "runtime.cuh"
#include <functional>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cfloat>
#include <array>
#include <cuda_bf16.h>
#include "flash.cuh"
#include "flash_bf16.cuh"
#include "projection.cuh"
#include "nf4.cuh"
#include "ggml_quant.cuh"
#ifdef SWAGE_EXPERIMENTAL_NF4
#include "nf4_gemm.cuh"
#endif
#include "sdpa_select.cuh"

namespace {
constexpr int threads = 256;
using BF = __nv_bfloat16;

using Clock = std::chrono::steady_clock;

__global__ void check_finite(const BF* data, int count, int* invalid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<count && !isfinite(float(data[i]))) atomicExch(invalid, 1);
}

__global__ void cast_bf16(const float* x, BF* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

__global__ void gather_bf16(const int* ids, const BF* table, float* x, int n, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __bfloat162float(table[ids ? size_t(ids[i / h])*h + i % h : i]);
}

__global__ void gather_nf4(const int* ids, const unsigned char* codes, const BF* absmax,
                           float* x, int n, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t idx = ids ? size_t(ids[i / h]) * h + (i % h) : size_t(i);
    unsigned char byte = codes[idx >> 1];
    int nibble = (idx & 1) ? (byte & 15) : (byte >> 4);
    float scale = __bfloat162float(absmax[idx >> 6]);
    x[i] = nf4::levels[nibble] * scale;
}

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

template<bool Back, class Out, class In>
__global__ void rms(const In* x, const float* w, Out* y, float* dx,
                    float* dw, const float* dy, int h, float eps, float unit_off = 0.f) {
    int row = blockIdx.x * h;
    float s = 0, dot = 0;
    for (int j = threadIdx.x; j < h; j += threads) {
        float a = x[row + j];
        s += a * a;
        if (Back) dot += dy[row + j] * (w[j] + unit_off) * a;
    }
    float inv = rsqrtf(eps + reduce(s) / h);
    if (Back) dot = reduce(dot) * inv * inv / h;
    for (int j = threadIdx.x; j < h; j += threads) {
        int i = row + j;
        float wv = w[j] + unit_off;
        if (Back) {
            dx[i] += inv * (dy[i] * wv - float(x[i]) * dot);
            if (dw) atomicAdd(dw + j, dy[i] * float(x[i]) * inv);
        } else y[i] = float(x[i]) * inv * wv;
    }
}

__global__ void scale_inplace(float* x, float factor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= factor;
}

__global__ void add_rms_normed_inplace(float* x, const float* delta, const float* w,
                                       int h, float eps, float unit_off = 0.f) {
    int row = blockIdx.x * h;
    float s = 0.f;
    for (int j = threadIdx.x; j < h; j += threads) {
        float v = delta[row + j];
        s += v * v;
    }
    float inv = rsqrtf(eps + reduce(s) / h);
    for (int j = threadIdx.x; j < h; j += threads) {
        int i = row + j;
        x[i] += delta[i] * inv * (w[j] + unit_off);
    }
}

__global__ void add_rms(float* x, const float* delta, const float* w, float* y, int h, float eps, float unit_off = 0.f) {
    int row = blockIdx.x * h;
    float s = 0.f;
    for (int j = threadIdx.x; j < h; j += threads) {
        float v = x[row + j] + delta[row + j];
        x[row + j] = v;
        s += v * v;
    }
    float inv = rsqrtf(eps + reduce(s) / h);
    for (int j = threadIdx.x; j < h; j += threads) {
        int i = row + j;
        y[i] = x[i] * inv * (w[j] + unit_off);
    }
}

template<bool Back, class Out, class In>
__global__ void rms_head(const In* x, const float* w, Out* y, float* dx,
                         float* dw, const float* dy, int count, int d, float eps, float unit_off = 0.f) {
    const int head_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (head_idx >= count) return;
    const int lane = threadIdx.x & 31;
    const int row = head_idx * d;
    float s = 0.f;
    [[maybe_unused]] float dot = 0.f;
    for (int j = lane; j < d; j += 32) {
        float a = float(x[row + j]);
        s += a * a;
        if constexpr (Back) dot += dy[row + j] * (w[j] + unit_off) * a;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s += __shfl_xor_sync(0xffffffff, s, offset);
        if constexpr (Back) dot += __shfl_xor_sync(0xffffffff, dot, offset);
    }
    float inv = rsqrtf(eps + s / float(d));
    if constexpr (Back) dot = dot * inv * inv / float(d);
    for (int j = lane; j < d; j += 32) {
        int i = row + j;
        float wv = w[j] + unit_off;
        if constexpr (Back) {
            dx[i] += inv * (dy[i] * wv - float(x[i]) * dot);
            if (dw) atomicAdd(dw + j, dy[i] * float(x[i]) * inv);
        } else {
            y[i] = float(x[i]) * inv * wv;
        }
    }
}

// Expand grouped keys/values during packing. Fold each group in the reverse pass.
template<bool Back, class T>
__global__ void layout(float* flat, T* packed, int count, int heads, int kv,
                       int time, int d, const float* rope, const int* pos_ids = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int vec = i / d;
    int j = i - vec * d;
    int t = vec % time;
    int hb = vec / time;
    int head = hb % heads;
    int group = heads / kv;
    if constexpr (Back) {
        if (head % group != 0) return;
    }
    int b = hb / heads;
    int pos = ((b * time + t) * kv + head / group) * d + j;
    int half_d = d >> 1;
    int shift = j < half_d ? half_d : -half_d;
    float c = 1, s = 0;
    if (rope) {
        int rt = pos_ids ? pos_ids[b * time + t] : t;
        int j_half = j < half_d ? j : j - half_d;
        c = rope[rt * d + j_half];
        s = rope[rt * d + j_half + half_d] * (shift > 0 ? -1.f : 1.f);
    }
    if constexpr (!Back) {
        packed[i] = c * flat[pos] + s * flat[pos + shift];
    } else {
        float g = 0;
        for (int k = 0; k < group; ++k) {
            int idx = i + k * time * d;
            g += c * float(packed[idx]) - s * float(packed[idx + shift]);
        }
        flat[pos] = g;
    }
}

template<bool Back>
__global__ void causal(float* prob, float* grad, int time, float scale,
                       const int* doc_ids = nullptr, int heads_per_batch = 1) {
    int end = blockIdx.x % time;
    int batch_index = blockIdx.x / (heads_per_batch * time);
    const int* doc = doc_ids ? doc_ids + batch_index * time : nullptr;
    int query_doc = doc ? doc[end] : 0;
    prob += blockIdx.x * time;
    float val = Back ? 0 : -FLT_MAX;
    for (int j = threadIdx.x; j <= end; j += threads) {
        bool visible = !doc || doc[j] == query_doc;
        if (visible)
            val = Back ? val + prob[j] * grad[blockIdx.x * time + j] : fmaxf(val, prob[j]);
    }
    if (Back) {
        float dot = reduce(val);
        grad += blockIdx.x * time;
        for (int j = threadIdx.x; j < time; j += threads) {
            bool visible = j <= end && (!doc || doc[j] == query_doc);
            grad[j] = visible ? prob[j] * (grad[j] - dot) * scale : 0.f;
        }
    } else {
        float hi = reduce<true>(val), sum = 0;
        for (int j = threadIdx.x; j < time; j += threads) {
            bool visible = j <= end && (!doc || doc[j] == query_doc);
            prob[j] = visible ? expf((prob[j] - hi) * scale) : 0.f;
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

// Gemma 3 / 4 GeGLU: gelu_pytorch_tanh(gate) * up
template<bool Back>
__global__ void geglu(const float* gate, const float* up, float* out, float* dg,
                      float* du, const float* dy, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCubic = 0.044715f;
    float g = gate[i];
    float g2 = g * g;
    float inner = kSqrt2OverPi * (g + kCubic * g2 * g);
    float t = tanhf(inner);
    float gelu = 0.5f * g * (1.f + t);
    if constexpr (Back) {
        float dt_dg = (1.f - t * t) * kSqrt2OverPi * (1.f + 3.f * kCubic * g2);
        float dgelu = 0.5f * (1.f + t) + 0.5f * g * dt_dg;
        dg[i] = dy[i] * up[i] * dgelu;
        du[i] = dy[i] * gelu;
    } else {
        out[i] = gelu * up[i];
    }
}

// gate_proj and up_proj occupy adjacent rows of the frozen weight buffer.
// Save the packed BF16 preactivations for backward. Both products use
// FP32 accumulation and the same gate/up ordering in the reverse pass.
template<bool Back>
__global__ void gated_pair(const BF* pair, BF* out, const float* dy, int ff, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n) return;
    int j = i + i/ff*ff;
    float g = __bfloat162float(pair[j]), u = __bfloat162float(pair[j+ff]);
    float sig = 1.f/(1.f+expf(-g));
    if constexpr (Back) {
        out[j] = __float2bfloat16(dy[i]*u*sig*(1.f+g*(1.f-sig)));
        out[j+ff] = __float2bfloat16(dy[i]*g*sig);
    } else out[i] = __float2bfloat16(u*g*sig);
}

__global__ void add_pair_half(BF* pair, const float* delta, int ff, int n, int offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + (i / ff) * ff + offset;
    pair[j] = __float2bfloat16(__bfloat162float(pair[j]) + delta[i]);
}

__global__ void extract_pair_half(const BF* pair, float* out, int ff, int n, int offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + (i / ff) * ff + offset;
    out[i] = __bfloat162float(pair[j]);
}

__global__ void kv_rotate_q(const float* q_in, float* q_out, const float* rope,
                            int m, int kv_pos, int heads, int d, const int* kv_pos_dev = nullptr,
                            int rotary_dim = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * heads * d;
    if (i >= total) return;
    int j = i % d;
    int rdim = (rotary_dim > 0 && rotary_dim < d) ? rotary_dim : d;
    if (j >= rdim) {
        q_out[i] = q_in[i];
        return;
    }
    int half_r = rdim >> 1;
    int t = i / (heads * d);
    int pos = (kv_pos_dev ? *kv_pos_dev : kv_pos) + t;
    int shift = j < half_r ? half_r : -half_r;
    int j_half = j < half_r ? j : j - half_r;
    float c = rope[pos * rdim + j_half];
    float s = rope[pos * rdim + j_half + half_r] * (shift > 0 ? -1.f : 1.f);
    q_out[i] = c * q_in[i] + s * q_in[i + shift];
}

template<class T>
__global__ void kv_write_kv(const float* k_in, const float* v_in, T* k_cache, T* v_cache,
                            const float* rope, int m, int kv_pos, int max_time, int kv, int d,
                            const int* kv_pos_dev = nullptr, int rotary_dim = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * kv * d;
    if (i >= total) return;
    int j = i % d;
    int head = (i / d) % kv;
    int t = i / (kv * d);
    int pos = (kv_pos_dev ? *kv_pos_dev : kv_pos) + t;
    int rdim = (rotary_dim > 0 && rotary_dim < d) ? rotary_dim : d;
    float k_rot = k_in[i];
    if (j < rdim) {
        int half_r = rdim >> 1;
        int shift = j < half_r ? half_r : -half_r;
        int j_half = j < half_r ? j : j - half_r;
        float c = rope[pos * rdim + j_half];
        float s = rope[pos * rdim + j_half + half_r] * (shift > 0 ? -1.f : 1.f);
        k_rot = c * k_in[i] + s * k_in[i + shift];
    }
    size_t dst = (size_t(head) * max_time + pos) * d + j;
    if constexpr (std::is_same_v<T, BF>) {
        k_cache[dst] = __float2bfloat16(k_rot);
        v_cache[dst] = __float2bfloat16(v_in[i]);
    } else {
        k_cache[dst] = k_rot;
        v_cache[dst] = v_in[i];
    }
}

// Multi-warp online-softmax GQA attention against a [kv, max_time, d] cache.
// Grid: (m, heads), Block: 256 threads (8 warps), smem: (16 + 8 * d) floats.
template<class T, bool Causal = true>
__global__ void kv_attention(const float* q, const T* k_cache, const T* v_cache, float* out,
                             int m, int kv_pos, int max_time, int heads, int kv, int d,
                             const int* kv_pos_dev = nullptr, int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int group = heads / kv;
    const int kv_head = head / group;
    const int base_pos = kv_pos_dev ? *kv_pos_dev : kv_pos;
    const int end = Causal ? (base_pos + q_row + 1) : (base_pos + m);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const T* k_base = k_cache + size_t(kv_head) * max_time * d;
    const T* v_base = v_cache + size_t(kv_head) * max_time * d;

    const int elems = (d + 31) >> 5;
    float q_reg[8];
    float acc[8];
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = col < d ? q_ptr[col] : 0.f;
        acc[e] = 0.f;
    }

    float local_max = -FLT_MAX;
    float local_sum = 0.f;
    const int start_pos = (Causal && window > 0 && end > window) ? (end - window) : 0;
    if constexpr (std::is_same_v<T, BF>) {
        if (d == 128) {
            const float4 qv = __ldg(reinterpret_cast<const float4*>(q_ptr) + lane);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int key = start_pos + warp; key < end; key += 8) {
                const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(k_base + size_t(key) * 128) + lane);
                const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.x));
                const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.y));
                float dot = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    dot += __shfl_xor_sync(0xffffffff, dot, offset);
                dot *= scale;
                float next_max = fmaxf(local_max, dot);
                float rescale = expf(local_max - next_max);
                float weight = expf(dot - next_max);
                local_sum = local_sum * rescale + weight;
                local_max = next_max;
                const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(v_base + size_t(key) * 128) + lane);
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.y));
                a0 = a0 * rescale + weight * v01.x;
                a1 = a1 * rescale + weight * v01.y;
                a2 = a2 * rescale + weight * v23.x;
                a3 = a3 * rescale + weight * v23.y;
            }
            if (!lane) {
                s_max[warp] = local_max;
                s_sum[warp] = local_sum;
            }
            float* acc_row = s_acc + warp * 128 + lane * 4;
            acc_row[0] = a0;
            acc_row[1] = a1;
            acc_row[2] = a2;
            acc_row[3] = a3;
            __syncthreads();
            if (warp == 0) {
                float global_max = -FLT_MAX;
                for (int w = 0; w < 8; ++w)
                    if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
                float global_sum = 0.f;
                float warp_scale[8];
                for (int w = 0; w < 8; ++w) {
                    if (s_sum[w] > 0.f) {
                        float factor = expf(s_max[w] - global_max);
                        warp_scale[w] = factor;
                        global_sum += s_sum[w] * factor;
                    } else {
                        warp_scale[w] = 0.f;
                    }
                }
                float inv_sum = 1.f / global_sum;
                float4 out_v = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int w = 0; w < 8; ++w) {
                    if (warp_scale[w] != 0.f) {
                        const float ws = warp_scale[w];
                        const float* w_row = s_acc + w * 128 + lane * 4;
                        out_v.x += w_row[0] * ws;
                        out_v.y += w_row[1] * ws;
                        out_v.z += w_row[2] * ws;
                        out_v.w += w_row[3] * ws;
                    }
                }
                out_v.x *= inv_sum;
                out_v.y *= inv_sum;
                out_v.z *= inv_sum;
                out_v.w *= inv_sum;
                reinterpret_cast<float4*>(out + (size_t(q_row) * heads + head) * 128)[lane] = out_v;
            }
            return;
        }
    }
    for (int key = start_pos + warp; key < end; key += 8) {
        const T* k_row = k_base + size_t(key) * d;
        float dot = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dot += q_reg[e] * float(k_row[col]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        dot *= scale;
        float next_max = fmaxf(local_max, dot);
        float rescale = expf(local_max - next_max);
        float weight = expf(dot - next_max);
        local_sum = local_sum * rescale + weight;
        local_max = next_max;
        const T* v_row = v_base + size_t(key) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) acc[e] = acc[e] * rescale + weight * float(v_row[col]);
        }
    }

    if (!lane) {
        s_max[warp] = local_max;
        s_sum[warp] = local_sum;
    }
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w)
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        float global_sum = 0.f;
        float warp_scale[8];
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) {
                float factor = expf(s_max[w] - global_max);
                warp_scale[w] = factor;
                global_sum += s_sum[w] * factor;
            } else {
                warp_scale[w] = 0.f;
            }
        }
        float inv_sum = 1.f / global_sum;
        float* out_ptr = out + (size_t(q_row) * heads + head) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float merged = 0.f;
                for (int w = 0; w < 8; ++w)
                    if (warp_scale[w] != 0.f) merged += s_acc[w * d + col] * warp_scale[w];
                out_ptr[col] = merged * inv_sum;
            }
        }
    }
}

// Symmetric per-32-element q8_0 KV-cache writer (1 warp per (token, kv_head, group_of_32)).
__global__ void kv_write_kv_q8(const float* k_in, const float* v_in,
                               int8_t* k_cache, BF* k_scales,
                               int8_t* v_cache, BF* v_scales,
                               const float* rope, int m, int kv_pos, int max_time,
                               int kv, int d, const int* kv_pos_dev = nullptr,
                               int rotary_dim = 0) {
    const int groups_per_head = d >> 5;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = m * kv * groups_per_head;
    if (warp >= total_warps) return;
    const int lane = threadIdx.x & 31;
    const int group_idx = warp % groups_per_head;
    const int head = (warp / groups_per_head) % kv;
    const int t = warp / (kv * groups_per_head);
    const int j = group_idx * 32 + lane;
    const int pos = (kv_pos_dev ? *kv_pos_dev : kv_pos) + t;
    const size_t src = (size_t(t) * kv + head) * d + j;
    const int rdim = (rotary_dim > 0 && rotary_dim < d) ? rotary_dim : d;
    float k_rot = k_in[src];
    if (j < rdim) {
        const int half_r = rdim >> 1;
        const int shift = j < half_r ? half_r : -half_r;
        const int j_half = j < half_r ? j : j - half_r;
        const float c = rope[pos * rdim + j_half];
        const float s = rope[pos * rdim + j_half + half_r] * (shift > 0 ? -1.f : 1.f);
        k_rot = c * k_in[src] + s * k_in[src + shift];
    }
    const float v_val = v_in[src];
    float k_max = fabsf(k_rot);
    float v_max = fabsf(v_val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        k_max = fmaxf(k_max, __shfl_xor_sync(0xffffffff, k_max, offset));
        v_max = fmaxf(v_max, __shfl_xor_sync(0xffffffff, v_max, offset));
    }
    const float k_scale = k_max > 0.f ? k_max / 127.f : 0.f;
    const float v_scale = v_max > 0.f ? v_max / 127.f : 0.f;
    const float k_inv = k_scale > 0.f ? 1.f / k_scale : 0.f;
    const float v_inv = v_scale > 0.f ? 1.f / v_scale : 0.f;
    const size_t dst = (size_t(head) * max_time + pos) * d + j;
    int qk = __float2int_rn(k_rot * k_inv);
    int qv = __float2int_rn(v_val * v_inv);
    qk = qk < -127 ? -127 : (qk > 127 ? 127 : qk);
    qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
    k_cache[dst] = static_cast<int8_t>(qk);
    v_cache[dst] = static_cast<int8_t>(qv);
    if (lane == 0) {
        const size_t s_dst = (size_t(head) * max_time + pos) * groups_per_head + group_idx;
        k_scales[s_dst] = __float2bfloat16_rn(k_scale);
        v_scales[s_dst] = __float2bfloat16_rn(v_scale);
    }
}

template<bool Causal = true>
__global__ void kv_attention_q8(const float* q, const int8_t* k_cache, const BF* k_scales,
                                const int8_t* v_cache, const BF* v_scales, float* out,
                                int m, int kv_pos, int max_time, int heads, int kv, int d,
                                const int* kv_pos_dev = nullptr, int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int group = heads / kv;
    const int kv_head = head / group;
    const int base_pos = kv_pos_dev ? *kv_pos_dev : kv_pos;
    const int end = Causal ? (base_pos + q_row + 1) : (base_pos + m);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups_per_head = d >> 5;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const int8_t* k_base = k_cache + size_t(kv_head) * max_time * d;
    const BF* ks_base = k_scales + size_t(kv_head) * max_time * groups_per_head;
    const int8_t* v_base = v_cache + size_t(kv_head) * max_time * d;
    const BF* vs_base = v_scales + size_t(kv_head) * max_time * groups_per_head;

    const int elems = (d + 31) >> 5;
    float q_reg[8];
    float acc[8];
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = col < d ? q_ptr[col] : 0.f;
        acc[e] = 0.f;
    }

    float local_max = -FLT_MAX;
    float local_sum = 0.f;
    const int start_pos = (Causal && window > 0 && end > window) ? (end - window) : 0;
    for (int key = start_pos + warp; key < end; key += 8) {
        const int8_t* k_row = k_base + size_t(key) * d;
        const BF* ks_row = ks_base + size_t(key) * groups_per_head;
        float dot = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float ks = __bfloat162float(ks_row[e]);
                dot = fmaf(q_reg[e], float(k_row[col]) * ks, dot);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        dot *= scale;
        float next_max = fmaxf(local_max, dot);
        float rescale = expf(local_max - next_max);
        float weight = expf(dot - next_max);
        local_sum = local_sum * rescale + weight;
        local_max = next_max;
        const int8_t* v_row = v_base + size_t(key) * d;
        const BF* vs_row = vs_base + size_t(key) * groups_per_head;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float vs = __bfloat162float(vs_row[e]);
                acc[e] = acc[e] * rescale + weight * (float(v_row[col]) * vs);
            }
        }
    }

    if (!lane) {
        s_max[warp] = local_max;
        s_sum[warp] = local_sum;
    }
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w)
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        float global_sum = 0.f;
        float warp_scale[8];
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) {
                float factor = expf(s_max[w] - global_max);
                warp_scale[w] = factor;
                global_sum += s_sum[w] * factor;
            } else {
                warp_scale[w] = 0.f;
            }
        }
        float inv_sum = 1.f / global_sum;
        float* out_ptr = out + (size_t(q_row) * heads + head) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float merged = 0.f;
                for (int w = 0; w < 8; ++w)
                    if (warp_scale[w] != 0.f) merged += s_acc[w * d + col] * warp_scale[w];
                out_ptr[col] = merged * inv_sum;
            }
        }
    }
}

// Paged KV cache kernels: pool shape [max_pages, depth, kv, page_size, d].
template<class T>
__global__ void kv_write_kv_paged(const float* k_in, const float* v_in,
                                  T* paged_k, T* paged_v, const int* page_table,
                                  const float* rope, int m, int kv_pos, int layer,
                                  int depth, int kv, int page_size, int d,
                                  const int* kv_pos_dev = nullptr, int rotary_dim = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * kv * d;
    if (i >= total) return;
    int j = i % d;
    int head = (i / d) % kv;
    int t = i / (kv * d);
    int pos = (kv_pos_dev ? *kv_pos_dev : kv_pos) + t;
    int phys = page_table[pos / page_size];
    int off = pos % page_size;
    int rdim = (rotary_dim > 0 && rotary_dim < d) ? rotary_dim : d;
    float k_rot = k_in[i];
    if (j < rdim) {
        int half_r = rdim >> 1;
        int shift = j < half_r ? half_r : -half_r;
        int j_half = j < half_r ? j : j - half_r;
        float c = rope[pos * rdim + j_half];
        float s = rope[pos * rdim + j_half + half_r] * (shift > 0 ? -1.f : 1.f);
        k_rot = c * k_in[i] + s * k_in[i + shift];
    }
    size_t dst = (((size_t(phys) * depth + layer) * kv + head) * page_size + off) * d + j;
    if constexpr (std::is_same_v<T, BF>) {
        paged_k[dst] = __float2bfloat16(k_rot);
        paged_v[dst] = __float2bfloat16(v_in[i]);
    } else {
        paged_k[dst] = k_rot;
        paged_v[dst] = v_in[i];
    }
}

template<class T>
__global__ void kv_attention_paged(const float* q, const T* paged_k, const T* paged_v,
                                   const int* page_table, float* out,
                                   int m, int kv_pos, int layer, int depth,
                                   int heads, int kv, int page_size, int d,
                                   const int* kv_pos_dev = nullptr, int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv);
    const int base_pos = kv_pos_dev ? *kv_pos_dev : kv_pos;
    const int end = base_pos + q_row + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));
    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const size_t page_stride = size_t(depth) * kv * page_size * d;
    const size_t layer_head_off = (size_t(layer) * kv + kv_head) * page_size * d;

    const int elems = (d + 31) >> 5;
    float q_reg[8];
    float acc[8];
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = col < d ? q_ptr[col] : 0.f;
        acc[e] = 0.f;
    }

    float local_max = -FLT_MAX;
    float local_sum = 0.f;
    const int start_pos = (window > 0 && end > window) ? (end - window) : 0;
    for (int key = start_pos + warp; key < end; key += 8) {
        const int phys = page_table[key / page_size];
        const int off = key % page_size;
        const size_t row_off = size_t(phys) * page_stride + layer_head_off + size_t(off) * d;
        const T* k_row = paged_k + row_off;
        float dot = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dot += q_reg[e] * float(k_row[col]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        dot *= scale;
        float next_max = fmaxf(local_max, dot);
        float rescale = expf(local_max - next_max);
        float weight = expf(dot - next_max);
        local_sum = local_sum * rescale + weight;
        local_max = next_max;
        const T* v_row = paged_v + row_off;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) acc[e] = acc[e] * rescale + weight * float(v_row[col]);
        }
    }

    if (!lane) {
        s_max[warp] = local_max;
        s_sum[warp] = local_sum;
    }
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w)
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        float global_sum = 0.f;
        float warp_scale[8];
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) {
                float factor = expf(s_max[w] - global_max);
                warp_scale[w] = factor;
                global_sum += s_sum[w] * factor;
            } else {
                warp_scale[w] = 0.f;
            }
        }
        float inv_sum = 1.f / global_sum;
        float* out_ptr = out + (size_t(q_row) * heads + head) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float merged = 0.f;
                for (int w = 0; w < 8; ++w)
                    if (warp_scale[w] != 0.f) merged += s_acc[w * d + col] * warp_scale[w];
                out_ptr[col] = merged * inv_sum;
            }
        }
    }
}

__global__ void kv_write_kv_paged_q8(const float* k_in, const float* v_in,
                                     int8_t* paged_k, BF* paged_ks,
                                     int8_t* paged_v, BF* paged_vs,
                                     const int* page_table, const float* rope,
                                     int m, int kv_pos, int layer, int depth,
                                     int kv, int page_size, int d,
                                     const int* kv_pos_dev = nullptr, int rotary_dim = 0) {
    const int groups_per_head = d >> 5;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = m * kv * groups_per_head;
    if (warp >= total_warps) return;
    const int lane = threadIdx.x & 31;
    const int group_idx = warp % groups_per_head;
    const int head = (warp / groups_per_head) % kv;
    const int t = warp / (kv * groups_per_head);
    const int j = group_idx * 32 + lane;
    const int pos = (kv_pos_dev ? *kv_pos_dev : kv_pos) + t;
    const int phys = page_table[pos / page_size];
    const int off = pos % page_size;
    const size_t src = (size_t(t) * kv + head) * d + j;
    const int rdim = (rotary_dim > 0 && rotary_dim < d) ? rotary_dim : d;
    float k_rot = k_in[src];
    if (j < rdim) {
        const int half_r = rdim >> 1;
        const int shift = j < half_r ? half_r : -half_r;
        const int j_half = j < half_r ? j : j - half_r;
        const float c = rope[pos * rdim + j_half];
        const float s = rope[pos * rdim + j_half + half_r] * (shift > 0 ? -1.f : 1.f);
        k_rot = c * k_in[src] + s * k_in[src + shift];
    }
    const float v_val = v_in[src];
    float k_max = fabsf(k_rot);
    float v_max = fabsf(v_val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        k_max = fmaxf(k_max, __shfl_xor_sync(0xffffffff, k_max, offset));
        v_max = fmaxf(v_max, __shfl_xor_sync(0xffffffff, v_max, offset));
    }
    const float k_scale = k_max > 0.f ? k_max / 127.f : 0.f;
    const float v_scale = v_max > 0.f ? v_max / 127.f : 0.f;
    const float k_inv = k_scale > 0.f ? 1.f / k_scale : 0.f;
    const float v_inv = v_scale > 0.f ? 1.f / v_scale : 0.f;
    const size_t dst = (((size_t(phys) * depth + layer) * kv + head) * page_size + off) * d + j;
    int qk = __float2int_rn(k_rot * k_inv);
    int qv = __float2int_rn(v_val * v_inv);
    qk = qk < -127 ? -127 : (qk > 127 ? 127 : qk);
    qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
    paged_k[dst] = static_cast<int8_t>(qk);
    paged_v[dst] = static_cast<int8_t>(qv);
    if (lane == 0) {
        const size_t s_dst = (((size_t(phys) * depth + layer) * kv + head) * page_size + off) * groups_per_head + group_idx;
        paged_ks[s_dst] = __float2bfloat16_rn(k_scale);
        paged_vs[s_dst] = __float2bfloat16_rn(v_scale);
    }
}

__global__ void kv_attention_paged_q8(const float* q, const int8_t* paged_k, const BF* paged_ks,
                                      const int8_t* paged_v, const BF* paged_vs,
                                      const int* page_table, float* out,
                                      int m, int kv_pos, int layer, int depth,
                                      int heads, int kv, int page_size, int d,
                                      const int* kv_pos_dev = nullptr, int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv);
    const int base_pos = kv_pos_dev ? *kv_pos_dev : kv_pos;
    const int end = base_pos + q_row + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups_per_head = d >> 5;
    const float scale = rsqrtf(float(d));
    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const size_t page_stride = size_t(depth) * kv * page_size * d;
    const size_t layer_head_off = (size_t(layer) * kv + kv_head) * page_size * d;
    const size_t spage_stride = size_t(depth) * kv * page_size * groups_per_head;
    const size_t slayer_head_off = (size_t(layer) * kv + kv_head) * page_size * groups_per_head;

    const int elems = (d + 31) >> 5;
    float q_reg[8];
    float acc[8];
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = col < d ? q_ptr[col] : 0.f;
        acc[e] = 0.f;
    }

    float local_max = -FLT_MAX;
    float local_sum = 0.f;
    const int start_pos = (window > 0 && end > window) ? (end - window) : 0;
    for (int key = start_pos + warp; key < end; key += 8) {
        const int phys = page_table[key / page_size];
        const int off = key % page_size;
        const size_t row_off = size_t(phys) * page_stride + layer_head_off + size_t(off) * d;
        const size_t srow_off = size_t(phys) * spage_stride + slayer_head_off + size_t(off) * groups_per_head;
        const int8_t* k_row = paged_k + row_off;
        const BF* ks_row = paged_ks + srow_off;
        float dot = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dot = fmaf(q_reg[e], float(k_row[col]) * __bfloat162float(ks_row[e]), dot);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        dot *= scale;
        float next_max = fmaxf(local_max, dot);
        float rescale = expf(local_max - next_max);
        float weight = expf(dot - next_max);
        local_sum = local_sum * rescale + weight;
        local_max = next_max;
        const int8_t* v_row = paged_v + row_off;
        const BF* vs_row = paged_vs + srow_off;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) acc[e] = acc[e] * rescale + weight * (float(v_row[col]) * __bfloat162float(vs_row[e]));
        }
    }

    if (!lane) {
        s_max[warp] = local_max;
        s_sum[warp] = local_sum;
    }
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w)
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        float global_sum = 0.f;
        float warp_scale[8];
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) {
                float factor = expf(s_max[w] - global_max);
                warp_scale[w] = factor;
                global_sum += s_sum[w] * factor;
            } else {
                warp_scale[w] = 0.f;
            }
        }
        float inv_sum = 1.f / global_sum;
        float* out_ptr = out + (size_t(q_row) * heads + head) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float merged = 0.f;
                for (int w = 0; w < 8; ++w)
                    if (warp_scale[w] != 0.f) merged += s_acc[w * d + col] * warp_scale[w];
                out_ptr[col] = merged * inv_sum;
            }
        }
    }
}

__global__ void tap_copy_bf16(const float* src, BF* dst, int m, int h,
                              int row_offset, int slot, int num_tap,
                              const int* row_offset_dev = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * h;
    if (i >= total) return;
    int t = i / h;
    int j = i - t * h;
    int base_row = row_offset_dev ? *row_offset_dev : row_offset;
    dst[(size_t(base_row + t) * num_tap + slot) * h + j] = __float2bfloat16(src[i]);
}

__global__ void bf16_to_f32(const BF* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void pack_verify_ids_kernel(int* dst_tokens, int cur_token, const int* draft_tokens, int draft_n) {
    const int i = threadIdx.x;
    if (i == 0) dst_tokens[0] = cur_token;
    if (i < draft_n) dst_tokens[1 + i] = draft_tokens[i];
}

__global__ void argmax_rows(const float* logits, int* out_ids, int vocab) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const float* row = logits + size_t(blockIdx.x) * vocab;
    float best_val = -FLT_MAX;
    int best_idx = 0;
    for (int j = threadIdx.x; j < vocab; j += threads) {
        float v = row[j];
        if (v > best_val || (v == best_val && j < best_idx)) {
            best_val = v;
            best_idx = j;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_val, offset);
        int oi = __shfl_xor_sync(0xffffffff, best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (!lane) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0) {
        best_val = (lane < 8) ? s_val[lane] : -FLT_MAX;
        best_idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_val, offset);
            int oi = __shfl_xor_sync(0xffffffff, best_idx, offset);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (!lane) out_ids[blockIdx.x] = best_idx;
    }
}

__global__ void gated_pair_f32(const BF* pair, float* out, int ff, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + (i / ff) * ff;
    float g = __bfloat162float(pair[j]), u = __bfloat162float(pair[j + ff]);
    float sig = 1.f / (1.f + expf(-g));
    out[i] = u * g * sig;
}

template<class In, class Out>
__global__ void add(const float* projected, const In* skip, Out* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = projected[i] + float(skip[i]);
}

template<bool Back>
__global__ void projection_bias(float* y, float* bias, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (Back) atomicAdd(bias + i % width, y[i]);
    else y[i] += bias[i % width];
}

__device__ void advance_step(int* step, float* scale, float lr) {
    int t = ++*step;
    scale[0] = lr / (1.f - powf(.9f, t));
    scale[1] = rsqrtf(1.f - powf(.999f, t));
}

__global__ void group_step(int* step, float* scale, float rate) {
    advance_step(step,scale,rate);
}

// -100 marks prompt and padding positions. Denominator counts supervised tokens.
__global__ void cross_entropy(const float* logits, const int* labels, const int* total, int vocab,
                              float* grad, BF* compact_grad, float* loss, int* step, float* scale, float lr) {
    int row = blockIdx.x, y = labels[row];
    if (step && !row && !threadIdx.x) advance_step(step,scale,lr);
    logits += row * vocab;
    if (grad) grad += row * vocab;
    if (compact_grad) compact_grad += row * vocab;
    if (y < 0) {
        if (grad) for (int j = threadIdx.x; j < vocab; j += threads) grad[j] = 0;
        if (compact_grad) for (int j = threadIdx.x; j < vocab; j += threads)
            compact_grad[j] = __float2bfloat16(0.f);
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
        grad[j] = (grad[j] / z - float(j == y)) / *total;
    // Frozen BF16 head consumes dY directly. Recomputing exp avoids an
    // extra full-size FP32 gradient buffer and a separate conversion pass.
    if (compact_grad) for (int j = threadIdx.x; j < vocab; j += threads)
        compact_grad[j] = __float2bfloat16((expf(logits[j]-hi)/z - float(j==y)) / *total);
}

__global__ void grpo_loss_grad(
    const float* logits, const int* labels,
    const float* ref_logp, const float* old_logp,
    float advantage, float clip_eps_low, float clip_eps_high,
    int loss_mode, int is_sequence, float seq_log_ratio,
    float beta, float inv_norm, int vocab,
    float* grad, BF* compact_grad,
    float* out_loss, float* out_kl, float* out_clipped) {
    int row = blockIdx.x, y = labels[row];
    logits += size_t(row) * vocab;
    if (grad) grad += size_t(row) * vocab;
    if (compact_grad) compact_grad += size_t(row) * vocab;
    if (y < 0) {
        if (grad) for (int j = threadIdx.x; j < vocab; j += threads) grad[j] = 0.f;
        if (compact_grad) for (int j = threadIdx.x; j < vocab; j += threads)
            compact_grad[j] = __float2bfloat16(0.f);
        if (!threadIdx.x) {
            out_loss[row] = 0.f;
            out_kl[row] = 0.f;
            out_clipped[row] = 0.f;
        }
        return;
    }
    float hi = -FLT_MAX;
    for (int j = threadIdx.x; j < vocab; j += threads) hi = fmaxf(hi, logits[j]);
    hi = reduce<true>(hi);
    float z = 0.f;
    for (int j = threadIdx.x; j < vocab; j += threads) {
        float v = expf(logits[j] - hi);
        if (grad) grad[j] = v;
        z += v;
    }
    z = reduce(z);
    float cur_logp = logits[y] - hi - logf(z);
    float ratio = 1.f;
    if (is_sequence) {
        float lr_diff = fminf(fmaxf(seq_log_ratio, -10.f), 10.f);
        ratio = expf(lr_diff);
    } else if (old_logp) {
        float lr_diff = fminf(fmaxf(cur_logp - old_logp[row], -10.f), 10.f);
        ratio = expf(lr_diff);
    }
    float clipped_ratio = fminf(fmaxf(ratio, 1.f - clip_eps_low), 1.f + clip_eps_high);
    bool is_clipped = false;
    float surr_loss = 0.f;
    float d_surr_d_nll = 0.f;
    if (loss_mode == 1) {
        // CISPO: clip importance weight with stop-gradient, preserve gradient flow on rare tokens.
        is_clipped = (ratio < 1.f - clip_eps_low) || (ratio > 1.f + clip_eps_high);
        surr_loss = -(clipped_ratio * advantage);
        d_surr_d_nll = clipped_ratio * advantage;
    } else {
        float surr1 = ratio * advantage;
        float surr2 = clipped_ratio * advantage;
        is_clipped = (old_logp || is_sequence) && (surr2 < surr1);
        surr_loss = -fminf(surr1, surr2);
        d_surr_d_nll = is_clipped ? 0.f : (ratio * advantage);
    }
    float kl = 0.f;
    float d_kl_d_nll = 0.f;
    if (beta > 0.f && ref_logp) {
        float delta = fminf(fmaxf(ref_logp[row] - cur_logp, -10.f), 10.f);
        float exp_delta = expf(delta);
        kl = exp_delta - delta - 1.f;
        d_kl_d_nll = beta * (exp_delta - 1.f);
    }
    float w_row = inv_norm * (d_surr_d_nll + d_kl_d_nll);
    if (!threadIdx.x) {
        out_loss[row] = surr_loss + beta * kl;
        out_kl[row] = kl;
        out_clipped[row] = is_clipped ? 1.f : 0.f;
    }
    if (grad) for (int j = threadIdx.x; j < vocab; j += threads)
        grad[j] = w_row * (grad[j] / z - float(j == y));
    if (compact_grad) for (int j = threadIdx.x; j < vocab; j += threads)
        compact_grad[j] = __float2bfloat16(w_row * (expf(logits[j] - hi) / z - float(j == y)));
}

// Operations record a static forward and reverse program. CUDA Graphs capture
// the entire update after a real warm-up. Activations never cross into Python.
struct Tensor {
    float *x, *g;
    int width;
    BF* low = nullptr;
    unsigned char* codes = nullptr;
    BF* absmax = nullptr;
    bool host_table = false;
    int projection = -1;
    unsigned char* host_codes = nullptr;
    bool marlin = false;
    int ggml_type = 0;
    unsigned char* ggml_raw = nullptr;
};
struct Param { Tensor tensor; int count; bool loaded; bool paired = false; int received = 0; };

// Chunk allocation avoids one cudaMalloc per activation. Buffers stay put
// across graph launches, including the final partial (masked) minibatch.
struct Arena {
    std::vector<std::unique_ptr<Buffer<float>>> chunks;
    size_t left = 0, next = 0;
    size_t bytes() const {
        size_t total=0;
        for (const auto& chunk : chunks) total+=chunk->capacity*sizeof(float);
        return total;
    }
    void rewind() { left = next = 0; }
    float* take(size_t n) {
        n = (n + 63) & ~size_t(63);
        if (n > left) {
            // Never move a previously issued pointer, even for a larger request.
            while (next < chunks.size() && chunks[next]->capacity < n) ++next;
            if (next == chunks.size()) {
                auto buf = std::make_unique<Buffer<float>>();
                buf->reserve(std::max(n, size_t(1 << 20)));
                chunks.push_back(std::move(buf));
            }
            left = chunks[next++]->capacity;
        }
        auto& chunk = *chunks[next-1];
        float* result = chunk.p + chunk.capacity - left;
        left -= n;
        return result;
    }

};

// Only explicit profiling steps insert events. Categories are exclusive,
// including attention's layout transforms and the output head's GEMMs.
struct StepTrace {
    enum Kind { Other, Expand, Mixed, Adapter, Attention };
    // A phase owns Q/K/V/O, gate+up and down. Mark replays separately
    // from the initial forward pass and the actual input-gradient products.
    static constexpr int slots=3*6*2;
    bool backward=false;
    int projection=-1;
    struct Stamp { cudaEvent_t event; Kind kind; int index; };
    std::vector<Stamp> stamps;
    cudaStream_t stream;
    explicit StepTrace(cudaStream_t s) : stream(s) {}
    ~StepTrace() { for (auto x:stamps) if (x.event) cudaEventDestroy(x.event); }
    void mark(Kind k) {
        int index=-1;
        if (projection>=0 && (k==Expand || k==Mixed)) {
            index=2*projection+(k==Mixed);
            if (k==Mixed) projection=-1;
        }
        stamps.push_back({nullptr,k,index});
        check(cudaEventCreate(&stamps.back().event));
        check(cudaEventRecord(stamps.back().event,stream));
    }
    void finish(float* sums, float* detail) {
        mark(Other);
        check(cudaEventSynchronize(stamps.back().event));
        std::fill_n(sums,5,0.f);
        std::fill_n(detail,slots,0.f);
        for (size_t i=1;i<stamps.size();++i) {
            float ms;
            check(cudaEventElapsedTime(&ms,stamps[i-1].event,stamps[i].event));
            sums[stamps[i-1].kind]+=ms;
            if (stamps[i-1].index>=0) detail[stamps[i-1].index]+=ms;
        }
    }
};

// The compute stream releases a slot before copying. Its next consumer
// waits for completion, including when both streams are captured in a graph.
struct CopyLane {
    cudaStream_t stream=nullptr;
    cudaEvent_t available=nullptr, ready=nullptr;

    void init() {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&available,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    }
    void enqueue(cudaStream_t compute,void* dst,const void* src,size_t bytes,cudaMemcpyKind kind) {
        check(cudaEventRecord(available,compute));
        check(cudaStreamWaitEvent(stream,available,0));
        check(cudaMemcpyAsync(dst,src,bytes,kind,stream));
        check(cudaEventRecord(ready,stream));
    }
    void enqueue_immediate(void* dst,const void* src,size_t bytes,cudaMemcpyKind kind) {
        check(cudaMemcpyAsync(dst,src,bytes,kind,stream));
        check(cudaEventRecord(ready,stream));
    }
    void wait(cudaStream_t compute) {
        check(cudaStreamWaitEvent(compute,ready,0));
    }
    ~CopyLane() {
        if (ready) cudaEventDestroy(ready);
        if (available) cudaEventDestroy(available);
        if (stream) cudaStreamDestroy(stream);
    }
};

struct Decoder {
    // Offload a prefix of frozen layers. The two device slots alternate in
    // both directions. Scales remain resident. Loading and tuning individual
    // parameters happen outside the layer schedule and restore their own slice.
    CopyLane weights_copy, residual_copy;
    int host_layers=0;
    size_t layer_bytes=0;
    unsigned char* host_codes=nullptr;
    bool async_checkpoints=false;

    unsigned char* layer_slot(int layer) {
        return codes.p+size_t(layer%2)*layer_bytes;
    }
    void prefetch_layer(int layer) {
        weights_copy.enqueue(stream,layer_slot(layer),host_codes+size_t(layer)*layer_bytes,
                             layer_bytes,cudaMemcpyHostToDevice);
    }
    void enter_layer(int layer,int direction) {
        if (layer>=host_layers) return;
        if (layer==(direction>0 ? 0 : host_layers-1)) prefetch_layer(layer);
        weights_copy.wait(stream);
        int next=layer+direction;
        if (next>=0 && next<host_layers) prefetch_layer(next);
    }
    void restore_codes(Tensor weight,int count) {
        if (weight.host_codes)
            check(cudaMemcpyAsync(weight.codes,weight.host_codes,size_t(count)/2,cudaMemcpyHostToDevice,stream));
    }

    StepTrace* trace=nullptr;
    float projection_ms[StepTrace::slots]{};
    void mark(StepTrace::Kind k) { if (trace) trace->mark(k); }
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    static constexpr int kMaxVerifyTokens = 16;
    cudaGraphExec_t graph = nullptr, micro_graph = nullptr, decode_graph = nullptr;
    cudaGraphExec_t verify_graphs[kMaxVerifyTokens + 1]{};
    bool verify_warmed[kMaxVerifyTokens + 1]{};
    bool verify_graph_lora[kMaxVerifyTokens + 1]{};
    cudaGraphExec_t verify_greedy_graphs[kMaxVerifyTokens + 1]{};
    bool verify_greedy_warmed[kMaxVerifyTokens + 1]{};
    bool verify_greedy_graph_lora[kMaxVerifyTokens + 1]{};
    bool decode_graph_enabled = true, decode_warmed = false, decode_graph_lora = true;
    bool quantize_lm_head = false;
    bool marlin_ready = false;
    Buffer<unsigned char> head_codes;
    Buffer<BF> head_absmax;
    Buffer<int> kv_pos_dev;
    int zero_tap_offset_stage = 0;
    Buffer<int> kv_verify_ids_dev;
    Buffer<float> kv_split_buf;
    float* kv_logits_host = nullptr;
    int kv_logits_host_rows = 0;
    int* kv_verify_ids_host = nullptr;
    void invalidate_decode_graph() {
        if (decode_graph) {
            cudaGraphExecDestroy(decode_graph);
            decode_graph = nullptr;
        }
        for (int i = 0; i <= kMaxVerifyTokens; ++i) {
            if (verify_graphs[i]) {
                cudaGraphExecDestroy(verify_graphs[i]);
                verify_graphs[i] = nullptr;
            }
            verify_warmed[i] = false;
            if (verify_greedy_graphs[i]) {
                cudaGraphExecDestroy(verify_greedy_graphs[i]);
                verify_greedy_graphs[i] = nullptr;
            }
            verify_greedy_warmed[i] = false;
        }
    }
    Buffer<float> accumulated, dpo_chosen_grad;
    Buffer<float> grpo_ref_buf, grpo_old_buf, grpo_kl_buf, grpo_clip_buf;
    Arena values, grads, recomputed, scales;
    // Gate/up storage can double as SDPA workspace only when block
    // activations are rematerialized before each backward pass.
    Buffer<float> pair_space, boundaries;
    float* mlp_grad = nullptr;
    BF* tuning_input = nullptr;
    unsigned char* host = nullptr;
    size_t host_bytes = 0;
    bool fused_mlp = false, training_step = false, compact = false;
    size_t replay_end = 0;
    void* attention_workspace() const {
        return pair_space.p ? pair_space.p : sdpa.workspace();
    }
    Buffer<BF> frozen16, input16, weight16, dy16;
    Buffer<unsigned char> codes;
    Buffer<BF> absmax;
    bool four_bit=false;
#ifdef SWAGE_EXPERIMENTAL_NF4
    int fused_gate=0;
    template<bool DX>
    void gate_mm(Tensor w,BF* input,void* output) {
        const int n=DX ? h : 2*ff, k=DX ? 2*ff : h;
        if (trace) trace->projection=w.projection+6*(DX ? 2 : int(trace->backward));
        mark(StepTrace::Mixed);
        const unsigned* packed=reinterpret_cast<const unsigned*>(w.codes);
        if (fused_gate==192)
            nf4::gate_mm<DX,192><<<dim3(n/64,rows/192),384,0,stream>>>(input,packed,w.absmax,output,n,k);
        else
            nf4::gate_mm<DX,64><<<dim3(n/64,rows/64),128,0,stream>>>(input,packed,w.absmax,output,n,k);
        mark(StepTrace::Other);
    }
#endif
    // Untied, frozen embeddings need only the rows referenced by this batch.
    // Stage them in the same BF16 buffer consumed before the first projection.
    std::vector<uint16_t> host_table;
    bool stream_table=false;
    std::filesystem::path table_path;
    std::filesystem::file_time_type table_time;
    std::streamoff table_offset=0;
    BF* packed_input=nullptr;

    void read_rows(std::ifstream& file, void* destination, int row, size_t bytes) {
        file.seekg(table_offset+std::streamoff(row)*h*sizeof(BF));
        file.read(static_cast<char*>(destination),bytes);
        require(bool(file),"Unable to read BF16 embedding rows");
    }
    // Keep the transfer window small. Each slot is released by the copy
    // stream before the CPU refills it. The full input table stays pageable.
    static constexpr int gather_rows=256;
    uint16_t* embedding_rows=nullptr;
    cudaEvent_t gathered[2]={};
    // Use the existing streamed loss kernel for single-tile LoRA heads as
    // well. It emits BF16 dY directly instead of allocating FP32 then casting.
    bool compact_head() const { return rank && bf16; }
    size_t logical_frozen=0, packed_count=0, dense_count=0;
    int nf4_count=0;

    BF* materialize(Tensor w, int rows_out, int cols_in, bool gradient=false) {
        if (!w.codes) return w.low;
        const size_t n = size_t(rows_out) * size_t(cols_in);
        if (trace) trace->projection = w.projection + 6 * (gradient ? 2 : int(trace->backward));
        mark(StepTrace::Expand);
        const bool in_layer_codes = codes.p && w.codes >= codes.p && w.codes < codes.p + codes.capacity;
        const bool in_head_codes = head_codes.p && w.codes >= head_codes.p && w.codes < head_codes.p + head_codes.capacity;
        const bool is_tied_embed = tied_head && !params.empty() && w.codes == params.at(0).tensor.codes;
        const bool is_marlin = marlin_ready && !w.host_table && !w.host_codes && !is_tied_embed
            && (in_layer_codes || in_head_codes)
            && (rows_out % 8) == 0 && (cols_in % 128) == 0;
        if (is_marlin) {
            nf4::expand_marlin<<<dim3(cols_in >> 7, rows_out >> 3), 32, 0, stream>>>(
                reinterpret_cast<const uint4*>(w.codes), w.absmax,
                reinterpret_cast<__nv_bfloat162*>(weight16.p), rows_out, cols_in);
        } else {
            nf4::expand<<<blocks(int(n / 8)), threads, 0, stream>>>(
                reinterpret_cast<unsigned*>(w.codes), w.absmax,
                reinterpret_cast<uint4*>(weight16.p), int(n / 8));
        }
        mark(StepTrace::Other);
        return weight16.p;
    }
    Buffer<float> carry, logit_grad;
    bool bf16, flash, checkpoint, qkv_bias, qk_norm;
    bool is_causal = true;
    int mlp_act = 0; // 0 = silu, 1 = gelu_tanh (Gemma 3/4)
    float rms_unit_off = 0.f; // 1.0f for Gemma 3/4
    float embed_scale = 1.f; // sqrt(h) for Gemma 3/4
    int sliding_window = 0;
    int rotary_dim_override = 0;
    int qat_mode = 0; // 0 = none, 1 = int4 STE, 2 = fp8 e4m3 STE
    std::vector<int> layer_is_sliding;
    Buffer<float> local_rope;
    bool has_gemma_post_norms = false;
    std::vector<std::unique_ptr<Buffer<float>>> gemma_pre_ffn_norm;
    std::vector<std::unique_ptr<Buffer<float>>> gemma_post_ffn_norm;
    int checkpoint_layers = -1;
    bool building_checkpoint = false;
    Tuning tuning;
    Selector sdpa;
    Buffer<float> base, trainable, derivative, m, v, loss, scale, rope;
    Buffer<int> tokens, step, pos_ids, doc_ids;
    std::vector<Param> params;
    std::vector<std::function<void()>> forward, backward;
    int rows, batch, time, h, heads, kv, d, ff, vocab, rank;
    int q_dim = 0, head_dim_override = 0;
    int depth = 0;
    bool tied_head = false;
    int target_mask = 5;
    float lora_scale = 1.f;
    bool lora_enabled = true;
    bool packed_seq = false;
    // Lazily allocated KV-cache buffers for fast single-batch inference.
    int kv_quant = 0;
    bool paged_kv = false;
    int page_size = 16;
    int max_pages = 0;
    int optim_mode = 0;
    Buffer<int8_t> m8;
    Buffer<uint8_t> v8;
    Buffer<float> m8_scale, v8_scale;
    std::vector<std::unique_ptr<Buffer<unsigned char>>> ggml_buffers;
    Buffer<BF> kv_k16, kv_v16, kv_in16;
    Buffer<float> kv_k32, kv_v32, kv_x, kv_norm, kv_q, kv_q_rot, kv_k_tmp, kv_v_tmp;
    Buffer<int8_t> kv_k8, kv_v8;
    Buffer<BF> kv_k8_scale, kv_v8_scale;
    Buffer<BF> paged_k16, paged_v16;
    Buffer<float> paged_k32, paged_v32;
    Buffer<int8_t> paged_k8, paged_v8;
    Buffer<BF> paged_k8_scale, paged_v8_scale;
    Buffer<int> page_table_dev;
    Buffer<float> kv_gate, kv_up, kv_lora, kv_logits;
    int kv_len = 0;
    std::vector<int> tap_layers;
    Buffer<BF> tap_buf;
    Buffer<int> tap_row_offset_dev;
    int tap_last_rows = 0;
    int tap_row_offset = 0;
    bool has_lora(int bit) const { return rank && ((target_mask >> bit) & 1); }
    int train_count = 0, updates = 0, chunk = 0;
    size_t frozen_count = 0;
    bool replay;
    float lr, wd, eps;
    double selection_s=0, capture_s=0;
    Tensor logits{}, final_hidden{}, head_weight{};
    BF* head_dy=nullptr;
    float* saved_tail=nullptr;

    ~Decoder() {
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        if (micro_graph) cudaGraphExecDestroy(micro_graph);
        if (decode_graph) cudaGraphExecDestroy(decode_graph);
        for (auto& verify_graph : verify_graphs) {
            if (verify_graph) cudaGraphExecDestroy(verify_graph);
        }
        for (auto& verify_greedy_graph : verify_greedy_graphs) {
            if (verify_greedy_graph) cudaGraphExecDestroy(verify_greedy_graph);
        }
        if (weights_copy.stream) cudaStreamSynchronize(weights_copy.stream);
        if (residual_copy.stream) cudaStreamSynchronize(residual_copy.stream);
        for (auto event:gathered) if (event) cudaEventDestroy(event);
        if (embedding_rows) cudaFreeHost(embedding_rows);
        if (kv_logits_host) cudaFreeHost(kv_logits_host);
        if (kv_verify_ids_host) cudaFreeHost(kv_verify_ids_host);
        if (host_codes) cudaFreeHost(host_codes);
        if (host) cudaFreeHost(host);
        sdpa.plan.reset();
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    Tensor tmp(int width, bool transient=false) {
        require(width > 0 && int64_t(width) * rows < INT_MAX, "Activation too large");
        // Transient outputs have no backward readers. During checkpoint
        // replay the incoming gradient still lives in carry, outside grads.
        float* g = grads.take(rows * width);
        auto& storage = building_checkpoint ? recomputed : values;
        return {transient ? g : storage.take(rows * width), g, width};
    }

    // Reverse execution consumes a block before the preceding block needs
    // its gradients. Only the gradient of the residual crosses the boundary.
    Tensor boundary(Tensor out, size_t begin, int layer, int depth) {
        // A frozen MLP needs the gate/up pair for dX. Neither the product,
        // the down projection nor the final residual feeds its backward pass.
        const size_t end = fused_mlp ? replay_end : forward.size();
        require(end>begin && end<=forward.size(), "Invalid block replay range");
        const bool layer_ckpt = building_checkpoint;
        float* saved = out.x;
        const size_t stride = size_t(rows)*h*(compact ? sizeof(BF) : sizeof(float));
        if (layer_ckpt) {
            // Keep the residual, reuse the other activations. The decoder has
            // no stochastic layers and no weights change until backward ends.
            if (!fused_mlp) {
                saved = values.take(rows*h);
                forward.emplace_back([=] {
                    check(cudaMemcpyAsync(saved,out.x,rows*h*sizeof(float),cudaMemcpyDeviceToDevice,stream));
                });
            }
            // Copy only interior boundaries. The embedding and last output
            // stay on device. Copies share the graph's compute stream.
            if (async_checkpoints) {
                const void* source=out.low ? static_cast<const void*>(out.low) : saved;
                forward.emplace_back([=] {
                    if (!training_step) return;
                    // Do not overwrite the previous slot until its copy finishes.
                    if (layer && layer<=depth-2) residual_copy.wait(stream);
                    // The penultimate output stays in the other slot through the head.
                    if (layer<depth-2)
                        residual_copy.enqueue(stream,host+layer*stride,source,stride,cudaMemcpyDeviceToHost);
                });
            } else if (host && layer+1<depth) {
                // Save the rounded residual, never its temporary FP32 input.
                const void* source = out.low ? static_cast<const void*>(out.low) : saved;
                forward.emplace_back([=] {
                    if (training_step)
                        check(cudaMemcpyAsync(host+layer*stride,source,stride,cudaMemcpyDeviceToHost,stream));
                });
            }
            recomputed.rewind();
        }
        backward.emplace_back([=] {
            enter_layer(layer,-1);
            if (async_checkpoints) {
                if (layer && layer<depth-1) residual_copy.wait(stream);
                if (layer>1) {
                    auto dst=reinterpret_cast<unsigned char*>(boundaries.p)+size_t(layer%2)*stride;
                    residual_copy.enqueue(stream,dst,host+(layer-2)*stride,stride,cudaMemcpyHostToDevice);
                }
            } else if (host && layer) {
                auto input=reinterpret_cast<unsigned char*>(boundaries.p)+((layer-1)%2)*stride;
                check(cudaMemcpyAsync(input,host+(layer-1)*stride,stride,cudaMemcpyHostToDevice,stream));
            }
            if (layer_ckpt) for (size_t j=begin; j<end; ++j) forward[j]();
            if (out.g!=carry.p)
                check(cudaMemcpyAsync(out.g,carry.p,rows*h*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        });
        grads.rewind();
        return {out.low ? nullptr : saved,carry.p,h,out.low};
    }

    Tensor param(int out, int in, bool adapter=false, bool scale_vector=false, bool keep_dense=false,
                 bool quant_head=false) {
        bool train = !rank || adapter;
        size_t offset = train ? train_count : frozen_count;
        size_t n = size_t(out) * in;
        bool compact = !train && bf16;
        size_t capacity = train ? trainable.capacity : (compact ? logical_frozen : base.capacity);
        require(n < INT_MAX && n + offset <= capacity, "Unexpected parameter layout");
        Tensor w{nullptr, train ? derivative.p + offset : nullptr, out};
        if (compact && keep_dense && !offset && (stream_table || !host_table.empty())) {
            require(stream_table || host_table.size()==n,"Unexpected host embedding size");
            w.host_table=true;
        } else if (compact && quant_head) {
            require(four_bit && n%64==0 && n/2==head_codes.capacity && n/64==head_absmax.capacity,
                    "Invalid NF4 lm_head layout");
            w.codes=head_codes.p;
            w.absmax=head_absmax.p;
            // Leave w.projection = -1 so layer NF4 cache and host_layers stay untouched.
        } else if (compact && !scale_vector && four_bit && !keep_dense) {
            require(n%64==0 && n+packed_count<=absmax.capacity*64 && n<=weight16.capacity,
                    "Invalid NF4 projection");
            const size_t offset_bytes=packed_count/2;
            const size_t prefix=size_t(host_layers)*layer_bytes;
            if (offset_bytes<prefix) {
                require(offset_bytes%layer_bytes+n/2<=layer_bytes,"Projection spans NF4 slots");
                w.codes=layer_slot(int(offset_bytes/layer_bytes))+offset_bytes%layer_bytes;
                w.host_codes=host_codes+offset_bytes;
            } else w.codes=codes.p+(offset_bytes-prefix)+(host_layers ? 2*layer_bytes : 0);
            w.absmax=absmax.p+packed_count/64;
            packed_count+=n;
            // Parameter construction order is Q, K, V, O, gate, up, down.
            // Gate and up run in one paired projection.
            constexpr int ids[]={0,1,2,3,4,4,5};
            w.projection=ids[nf4_count%7];
            ++nf4_count;
        } else if (compact && !scale_vector) {
            require(dense_count+n<=frozen16.capacity,"Invalid BF16 base size");
            w.low=frozen16.p+dense_count;
            dense_count+=n;
        }
        else if (compact) w.x = scales.take(n); // RMSNorm scales stay in FP32.
        else w.x = (train ? trainable.p : base.p) + offset;
        params.push_back({w, int(n), false});
        if (train) train_count += int(n);
        else frozen_count += n;
        return w;
    }

    // Frozen layers never need the BF16 input and output gradient at the
    // same time. Full updates need both operands for dW.
    Buffer<BF>& inputs() { return rank ? dy16 : input16; }

    // Column-major view of contiguous row-major matrices.
    void gemm(bool ta, bool tb, int a, int b, int k, float* x, float* y,
              float* z, bool accum=false, int count=1, float gemm_scale=1.f) {
        if (flash) mark(StepTrace::Adapter);
        const float beta = accum ? 1.f : 0.f;
        auto opx = ta ? CUBLAS_OP_T : CUBLAS_OP_N, opy = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
        if (count == 1)
            check_blas(cublasSgemm(blas, opx, opy, a, b, k, &gemm_scale, x, ta ? k : a,
                                   y, tb ? b : k, &beta, z, a),
                       "gemm", a, b, k);
        else
            check_blas(cublasSgemmStridedBatched(blas, opx, opy, a, b, k, &gemm_scale, x, ta ? k : a,
                       a*k, y, tb ? b : k, b*k, &beta, z, a, a*b, count),
                       "gemm_batched", a, b, k);
        if (flash) mark(StepTrace::Other);
    }

    void mixed(bool ta, bool tb, int a, int b, int k, BF* x, BF* y, float* out, bool add=false) {
        mark(StepTrace::Mixed);
        mixed_impl(ta,tb,a,b,k,x,y,out,add);
        mark(StepTrace::Other);
    }

    void mixed_impl(bool ta, bool tb, int a, int b, int k, BF* x, BF* y, float* out, bool add=false) {
        if (tuning.lt && b==rows && !tb && (uintptr_t(x) % 256)==0) {
            auto it = tuning.plans.find({ta,a,k});
            if (it != tuning.plans.end() && it->second.selected) {
                check(tuning.launch(it->second,it->second.algo,x,y,out,add,stream));
                return;
            }
        }
        const float one = 1, beta = add ? 1.f : 0.f;
        check_blas(cublasGemmEx(blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
            a, b, k, &one, x, CUDA_R_16BF, ta ? k : a, y, CUDA_R_16BF, tb ? b : k,
            &beta, out, CUDA_R_32F, a, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "mixed_impl", a, b, k);
    }

    int tune() {
        require(bf16 && rank && !graph && !micro_graph && !tuning.lt, "Tune BF16 LoRA once before capture");
        tuning.prepare();
        // Only temporary buffers are overwritten. No optimizer steps are taken.
        Buffer<float> out;
        // Fused gate/up and streamed heads do not use the tuner.
        // A single-tile head sharing the NF4 expansion has its own disjoint
        // input/output slices. Do not allocate a second logits tile for tuning.
        const bool shared_head = saved_tail && chunk==rows;
        const int max_proj = std::max(h, std::max(q_dim, ff));
        const size_t largest = size_t(rows) * (chunk < rows || shared_head ? max_proj : std::max(max_proj, vocab));
        // The MLP scratch is idle until the first update.
        if (!mlp_grad || largest>size_t(rows)*ff) out.reserve(largest);
        float* dst=out.p ? out.p : mlp_grad;
        // The down projection has a wider input than the regular dY buffer.
        // Its packed gate/up array is unused during tuning.
        BF* src=dy16.capacity>=largest ? dy16.p : tuning_input;
        require(src && (src==dy16.p || largest<=size_t(rows)*ff),"Insufficient tuner storage");
        for (auto& p : params) {
            auto w = p.tensor;
            if (p.paired || (!w.low && (!w.codes || w.projection < 0)) || (chunk < rows && w.width == vocab) || uintptr_t(w.low)%256) continue;
            // An untied input table is gathered, never multiplied. Its width
            // can exceed the MLP scratch reserved for a shared output head.
            if (shared_head && w.low && w.width==vocab && w.low!=head_weight.low) continue;
            require(p.loaded,"Load weights before tuning");
            int a=p.count/w.width,b=w.width;
            if (a%8 || b%8) continue;
            if (tuning.plans.count({true,b,a}) && tuning.plans.count({false,a,b})) continue;
            restore_codes(w,p.count);
            BF* matrix=materialize(w,b,a);
            const bool output_head = shared_head && w.low && w.low==head_weight.low;
            BF* input = output_head ? head_dy : src;
            float* output = output_head ? logits.x : dst;
            tuning.choose(true,b,rows,a,matrix,input,output,stream,[&] {
                mixed(true,false,b,rows,a,matrix,input,output);
            });
            tuning.choose(false,a,rows,b,matrix,input,output,stream,[&] {
                mixed(false,false,a,rows,b,matrix,input,output,true);
            });
        }
        int selected=0;
        for (const auto& item : tuning.plans) selected += item.second.selected;
        check(cudaStreamSynchronize(stream));
        return selected;
    }

    BF* cast(const float* x, BF* dst, int n) {
        cast_bf16<<<blocks(n),threads,0,stream>>>(x,dst,n);
        return dst;
    }

    Tensor linear(Tensor x, Tensor w, bool accumulate=false, Tensor dst={}, bool add_output=false,
                  float gemm_scale=1.f, bool dynamic_lora=false) {
        Tensor y = dst.x ? dst : tmp(w.width);
        // Small trainable adapters stay FP32. All full-training matrices
        // retain FP32 master weights and reuse one BF16 conversion buffer.
        if (w.low || w.codes || (bf16 && !rank)) {
            int a = x.width, b = w.width;
            inputs().reserve(rows*a);
            dy16.reserve(rows*b);
            if (!w.low && !w.codes) weight16.reserve(size_t(a)*b);
            forward.emplace_back([=] {
                auto weights = w.g ? cast(w.x,weight16.p,a*b) : materialize(w,b,a);
                mixed(true,false,b,rows,a,weights,cast(x.x,inputs().p,rows*a),y.x);
            });
            backward.emplace_back([=] {
                auto dy = cast(y.g,dy16.p,rows*b);
                if (w.g) mixed(false,true,a,b,rows,cast(x.x,inputs().p,rows*a),dy,w.g);
                auto weights = w.g ? cast(w.x,weight16.p,a*b) : materialize(w,b,a,true);
                mixed(false,false,a,rows,b,weights,dy,x.g,accumulate);
            });
        } else {
            forward.emplace_back([=] {
                if (dynamic_lora && !lora_enabled) return;
                gemm(true, false, w.width, rows, x.width, w.x, x.x, y.x, add_output, 1, gemm_scale);
            });
            backward.emplace_back([=] {
                if (w.g) gemm(false, true, x.width, w.width, rows, x.x, y.g, w.g, false, 1, gemm_scale);
                gemm(false, false, x.width, rows, w.width, w.x, y.g, x.g, accumulate, 1, gemm_scale);
            });
        }
        return y;
    }

    // y is a fresh linear output. Its reverse operation needs only y.g.
    Tensor plus(Tensor y, Tensor x) {
        int n = rows * x.width;
        forward.emplace_back([=] {
            // Round the block output once, at the skip addition. Both
            // forward and replay consume the same rounded residual.
            if (y.low) add<<<blocks(n),threads,0,stream>>>(y.x,x.x,y.low,n);
            else if (x.low) add<<<blocks(n),threads,0,stream>>>(y.x,x.low,y.x,n);
            else add<<<blocks(n),threads,0,stream>>>(y.x,x.x,y.x,n);
        });
        // The skip edge writes x.g first. A subsequent RMSNorm reverse adds
        // its contribution. A LoRA branch instead has just this one edge.
        backward.emplace_back([=] {
            check(cudaMemcpyAsync(x.g,y.g,n*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        });
        return y;
    }

    // In reverse order V initializes the attention input gradient, K and Q
    // add to it. Likewise the up projection runs before the gate. With LoRA,
    // the low-rank branch runs before the base projection.
    Tensor project(Tensor x, int out, bool adapt=false, bool accumulate=false,
                   bool biased=false, float* flat=nullptr) {
        bool lora = adapt && rank;
        auto y = linear(x, param(out, x.width), accumulate || lora, {flat,flat,out});
        if (biased) {
            auto bias = param(1, out, false, true);
            int n = rows*out;
            forward.emplace_back([=] {
                projection_bias<false><<<blocks(n),threads,0,stream>>>(y.x,bias.x,n,out);
            });
            if (bias.g) backward.emplace_back([=] {
                check(cudaMemsetAsync(bias.g,0,out*sizeof(float),stream));
                projection_bias<true><<<blocks(n),threads,0,stream>>>(y.g,bias.g,n,out);
            });
        }
        if (!lora) return y;
        // Scale the FP32 B projection by alpha / rank and add directly to
        // the base projection so both branches share the output gradient.
        auto a = linear(x, param(rank, x.width, true), accumulate);
        return linear(a, param(out, rank, true), false, y, true, lora_scale, true);
    }

    Tensor norm(Tensor x, bool transient=false, bool pack_mlp=false) {
        auto w = param(1, h, false, true);
        // The forward MLP product uses only the first half of mlp_grad
        // (BF16). Its FP32 derivative dies before gate/up writes dNorm.
        Tensor y{};
        if (pack_mlp && building_checkpoint && transient && ff>=2*h) {
            auto tail=mlp_grad+size_t(rows)*(ff-h);
            y=Tensor{tail,tail,h};
        } else y=tmp(h,transient);
        forward.emplace_back([=] {
            // Frozen gate/up GEMM consumes BF16 directly. Backward needs
            // the original residual and scale, never the normalized output.
            if (pack_mlp)
                rms<false><<<rows,threads,0,stream>>>(x.x,w.x,inputs().p,nullptr,nullptr,nullptr,h,eps,rms_unit_off);
            else if (x.low)
                rms<false><<<rows,threads,0,stream>>>(x.low,w.x,y.x,nullptr,nullptr,nullptr,h,eps,rms_unit_off);
            else rms<false><<<rows,threads,0,stream>>>(x.x, w.x, y.x, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
        });
        backward.emplace_back([=] {
            if (w.g) check(cudaMemsetAsync(w.g,0,h*sizeof(float),stream));
            if (x.low) rms<true,float><<<rows,threads,0,stream>>>(x.low,w.x,nullptr,x.g,w.g,y.g,h,eps,rms_unit_off);
            else rms<true,float><<<rows,threads,0,stream>>>(x.x,w.x,nullptr,x.g,w.g,y.g,h,eps,rms_unit_off);
        });
        return y;
    }

    Tensor pack(Tensor x, int groups, bool rotate) {
        Tensor y{};
        if (flash && bf16) {
            // Forward packs each distinct KV head only once. Backward expands
            // only in scratch storage shared by all decoder layers.
            auto& storage = building_checkpoint ? recomputed : values;
            y.low = reinterpret_cast<BF*>(storage.take(size_t(rows)*groups*d/2));
            int saved_heads=sdpa.plan && sdpa.plan->compact_kv ? groups : heads;
            y.g = grads.take(size_t(rows)*saved_heads*d/(sdpa.plan ? 2 : 1));
        } else y = tmp(q_dim);
        int n = rows * q_dim;
        const int* rope_pos = rotate && packed_seq ? pos_ids.p : nullptr;
        forward.emplace_back([=] {
            if (y.low) {
                int count=rows*groups*d;
                layout<false><<<blocks(count),threads,0,stream>>>(x.x,y.low,count,groups,groups,time,d,rotate ? rope.p : nullptr,rope_pos);
            } else layout<false><<<blocks(n),threads,0,stream>>>(x.x,y.x,n,heads,groups,time,d,rotate ? rope.p : nullptr,rope_pos);
        });
        backward.emplace_back([=] {
            if (sdpa.plan) {
                int saved=sdpa.plan->compact_kv ? groups : heads;
                int count=rows*saved*d;
                layout<true><<<blocks(count),threads,0,stream>>>(x.g,(BF*)y.g,count,saved,groups,time,d,rotate ? rope.p : nullptr,rope_pos);
            } else layout<true><<<blocks(n),threads,0,stream>>>(x.g,y.g,n,heads,groups,time,d,rotate ? rope.p : nullptr,rope_pos);
        });
        return y;
    }

    Tensor query_key(Tensor input, int groups, bool adapt, float* flat) {
        if (!qk_norm) return project(input,groups*d,adapt,true,qkv_bias,flat);
        // Qwen3 normalizes each head before RoPE, sharing a scale across heads.
        // Keep the unnormalized projection until its backward pass or replay.
        auto raw=project(input,groups*d,adapt,true);
        auto weight=param(1,d,false,true);
        const int count=rows*groups;
        forward.emplace_back([=] {
            rms_head<false><<<blocks(count * 32), threads, 0, stream>>>(raw.x, weight.x, flat, nullptr, nullptr, nullptr, count, d, eps);
        });
        backward.emplace_back([=] {
            if (weight.g) check(cudaMemsetAsync(weight.g,0,d*sizeof(float),stream));
            check(cudaMemsetAsync(raw.g,0,size_t(count)*d*sizeof(float),stream));
            rms_head<true, float><<<blocks(count * 32), threads, 0, stream>>>(raw.x, weight.x, nullptr, raw.g, weight.g, flat, count, d, eps);
        });
        return {flat,flat,groups*d};
    }

    Tensor attention(Tensor input) {
        // Each projection is packed before the next starts. In reverse,
        // unpacking immediately precedes the corresponding projection VJP.
        auto flat = grads.take(rows*q_dim);
        auto q = pack(query_key(input,heads,has_lora(0),flat),heads,true);
        auto k = pack(query_key(input,kv,has_lora(1),flat),kv,true);
        auto val = pack(project(input,kv*d,has_lora(2),false,qkv_bias,flat), kv, false);
        auto p = tmp(flash ? heads : heads*time);
        // Vendor kernels consume and produce BF16 directly in the layout kernels.
        auto context = tmp(sdpa.plan ? q_dim/2 : q_dim,!flash);
        auto y = (rank && !has_lora(3)) ? Tensor{flat,flat,q_dim} : tmp(q_dim);
        int groups = batch * heads, n = rows*q_dim;
        float factor = 1.f / std::sqrt(float(d));
        const int* attn_docs = packed_seq ? doc_ids.p : nullptr;
        tile::Data data{q.low,k.low,val.low,context.x,p.x,p.g,q.g,k.g,val.g,
                        q.low && !sdpa.plan ? reinterpret_cast<BF*>(grads.take(n/2)) : nullptr,time,heads/kv,groups,
                        attn_docs,heads};
        swage::IO io{q.low,k.low,val.low,context.x,p.x,context.g,q.g,k.g,val.g,p.g};
        forward.emplace_back([=] {
            mark(StepTrace::Attention);
            if (sdpa.plan) {
                sdpa.plan->run(io,false,attention_workspace());
                layout<true><<<blocks(n),threads,0,stream>>>(y.x,(BF*)context.x,n,heads,heads,time,d,nullptr);
                mark(StepTrace::Other);
                return;
            }
            if (q.low) {
                if (d==64) tile::run<64>(data,stream);
                else tile::run<128>(data,stream);
            } else if (flash) {
                flash_forward<<<blocks(rows*heads*32),threads,0,stream>>>(
                    pair64(q.x),pair64(k.x),pair64(val.x),pair64(context.x),p.x,time,rows*heads,attn_docs,heads);
            } else {
                gemm(true,false,time,time,d,k.x,q.x,p.x,false,groups);
                causal<false><<<rows*heads,threads,0,stream>>>(p.x,nullptr,time,factor,attn_docs,heads);
                gemm(false,false,d,time,time,val.x,p.x,context.x,false,groups);
            }
            layout<true><<<blocks(n),threads,0,stream>>>(y.x,context.x,n,heads,heads,time,d,nullptr);
            mark(StepTrace::Other);
        });
        backward.emplace_back([=] {
            mark(StepTrace::Attention);
            if(sdpa.plan) {
                layout<false><<<blocks(n),threads,0,stream>>>(y.g,(BF*)context.g,n,heads,heads,time,d,nullptr);
                sdpa.plan->run(io,true,attention_workspace());
                mark(StepTrace::Other);
                return;
            }
            layout<false><<<blocks(n),threads,0,stream>>>(y.g,context.g,n,heads,heads,time,d,nullptr);
            if (q.low) {
                if (d==64) tile::run<64>(data,stream,context.g);
                else tile::run<128>(data,stream,context.g);
                mark(StepTrace::Other);
                return;
            }
            if (flash) {
                int grid = blocks(rows*heads*32);
                flash_dq<<<grid,threads,0,stream>>>(pair64(q.x),pair64(k.x),pair64(val.x),
                    pair64(context.x),pair64(context.g),p.x,p.g,pair64(q.g),time,rows*heads,attn_docs,heads);
                flash_dkv<<<grid,threads,0,stream>>>(pair64(q.x),pair64(k.x),pair64(val.x),
                    pair64(context.g),p.x,p.g,pair64(k.g),pair64(val.g),time,rows*heads,attn_docs,heads);
                return;
            }
            gemm(false,true,d,time,time,context.g,p.x,val.g,false,groups);
            gemm(true,false,time,time,d,val.x,context.g,p.g,false,groups);
            causal<true><<<rows*heads,threads,0,stream>>>(p.x,p.g,time,factor,attn_docs,heads);
            gemm(false,false,d,time,time,k.x,p.g,q.g,false,groups);
            gemm(false,true,d,time,time,q.x,p.g,k.g,false,groups);
        });
        // The output projection's skip gradient is live during MLP
        // backward. Keep it outside the reused first gradient chunk.
        if (mlp_grad && grads.next==1) grads.left=0;
        return project(y,h,has_lora(3));
    }

    Tensor frozen_mlp(Tensor input, int layer) {
        const bool has_gate = has_lora(4), has_up = has_lora(5), has_down = has_lora(6);
        const bool mlp_in_lora = has_gate || has_up;
        if (mlp_in_lora && mlp_grad) require(input.g != mlp_grad, "Aliased MLP input gradient");
        auto gate=param(ff,h);
        params.back().paired=true;
        Tensor gate_A{}, gate_B{}, gate_a{};
        if (has_gate) {
            gate_A=param(rank,h,true);
            gate_B=param(ff,rank,true);
            gate_a=tmp(rank);
        }
        auto up=param(ff,h);
        params.back().paired=true;
        Tensor up_A{}, up_B{}, up_a{};
        if (has_up) {
            up_A=param(rank,h,true);
            up_B=param(ff,rank,true);
            up_a=tmp(rank);
        }
        require(four_bit ? up.codes==gate.codes+size_t(ff)*h/2 : up.low==gate.low+size_t(ff)*h,
                "Noncontiguous gate projections");
        auto down=param(h,ff);
        Tensor down_A{}, down_B{}, down_a{};
        if (has_down) {
            down_A=param(rank,ff,true);
            down_B=param(h,rank,true);
            down_a=tmp(rank);
        }
        // FP32 writes directly to the checkpoint. In compact mode the
        // skip kernel packs the projection result into the BF16 checkpoint.
        // The down projection consumes carry before the attention skip
        // replaces it. Compact mode stages the projection in the still
        // unused post-attention norm gradient.
        Tensor output{nullptr,carry.p,h};
        const bool layer_ckpt = building_checkpoint;
        if (!layer_ckpt) output.x=values.take(rows*h);
        else if (compact) {
            output.x=input.g;
            output.low=reinterpret_cast<BF*>(boundaries.p)+size_t(host ? layer%2 : layer)*rows*h;
        } else output.x=boundaries.p+size_t(host ? layer%2 : layer)*rows*h;
        int n=rows*ff;
        auto pair=reinterpret_cast<BF*>(layer_ckpt ? pair_space.p : values.take(n));
        tuning_input=pair;
        // Attention derivatives and the MLP product have disjoint lifetimes.
        float* grad=mlp_grad;
        auto product=reinterpret_cast<BF*>(grad);
        dy16.reserve(size_t(rows)*h);
        forward.emplace_back([=] {
            const float one=1,zero=0;
            auto x=mlp_in_lora ? cast(input.x,inputs().p,rows*h) : inputs().p;
#ifdef SWAGE_EXPERIMENTAL_NF4
            if (fused_gate) gate_mm<false>(gate,x,pair);
            else
#endif
            {
                BF* weights=materialize(gate,2*ff,h);
                mark(StepTrace::Mixed);
                check(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,2*ff,rows,h,&one,
                    weights,CUDA_R_16BF,h,x,CUDA_R_16BF,h,&zero,pair,CUDA_R_16BF,2*ff,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                mark(StepTrace::Other);
            }
            if (has_gate && lora_enabled) {
                gemm(true,false,rank,rows,h,gate_A.x,input.x,gate_a.x);
                gemm(true,false,ff,rows,rank,gate_B.x,gate_a.x,grad,false,1,lora_scale);
                add_pair_half<<<blocks(n),threads,0,stream>>>(pair,grad,ff,n,0);
            }
            if (has_up && lora_enabled) {
                gemm(true,false,rank,rows,h,up_A.x,input.x,up_a.x);
                gemm(true,false,ff,rows,rank,up_B.x,up_a.x,grad,false,1,lora_scale);
                add_pair_half<<<blocks(n),threads,0,stream>>>(pair,grad,ff,n,ff);
            }
        });
        replay_end=forward.size();
        forward.emplace_back([=] {
            if (has_down && lora_enabled) {
                gated_pair_f32<<<blocks(n),threads,0,stream>>>(pair,grad,ff,n);
                gemm(true,false,rank,rows,ff,down_A.x,grad,down_a.x);
            }
            gated_pair<false><<<blocks(n),threads,0,stream>>>(pair,product,nullptr,ff,n);
            mixed(true,false,h,rows,ff,materialize(down,h,ff),product,output.x);
            if (has_down && lora_enabled)
                gemm(true,false,h,rows,rank,down_B.x,down_a.x,output.x,true,1,lora_scale);
        });
        backward.emplace_back([=] {
            if (has_down) {
                gated_pair_f32<<<blocks(n),threads,0,stream>>>(pair,grad,ff,n);
                if (layer_ckpt) gemm(true,false,rank,rows,ff,down_A.x,grad,down_a.x);
                gemm(false,true,rank,h,rows,down_a.x,output.g,down_B.g,false,1,lora_scale);
                gemm(false,false,rank,rows,h,down_B.x,output.g,down_a.g,false,1,lora_scale);
                gemm(false,true,ff,rank,rows,grad,down_a.g,down_A.g);
                gemm(false,false,ff,rows,rank,down_A.x,down_a.g,grad,false);
            }
            mixed(false,false,ff,rows,h,materialize(down,h,ff,true),cast(output.g,dy16.p,rows*h),grad,has_down);
            // Each thread reads both values of its own pair before
            // replacing them with their two BF16 derivatives.
            gated_pair<true><<<blocks(n),threads,0,stream>>>(pair,pair,grad,ff,n);
            if (has_up) {
                extract_pair_half<<<blocks(n),threads,0,stream>>>(pair,grad,ff,n,ff);
                gemm(false,true,rank,ff,rows,up_a.x,grad,up_B.g,false,1,lora_scale);
                gemm(false,false,rank,rows,ff,up_B.x,grad,up_a.g,false,1,lora_scale);
                gemm(false,true,h,rank,rows,input.x,up_a.g,up_A.g);
                gemm(false,false,h,rows,rank,up_A.x,up_a.g,input.g,false);
            }
            if (has_gate) {
                extract_pair_half<<<blocks(n),threads,0,stream>>>(pair,grad,ff,n,0);
                gemm(false,true,rank,ff,rows,gate_a.x,grad,gate_B.g,false,1,lora_scale);
                gemm(false,false,rank,rows,ff,gate_B.x,grad,gate_a.g,false,1,lora_scale);
                gemm(false,true,h,rank,rows,input.x,gate_a.g,gate_A.g);
                gemm(false,false,h,rows,rank,gate_A.x,gate_a.g,input.g,has_up);
            }
#ifdef SWAGE_EXPERIMENTAL_NF4
            if (fused_gate) {
                gate_mm<true>(gate,pair,input.g);
                return;
            }
#endif
            mixed(false,false,h,rows,2*ff,materialize(gate,2*ff,h,true),pair,input.g,mlp_in_lora);
        });
        return output;
    }

    Tensor mlp(Tensor input, int layer) {
        if (fused_mlp) return frozen_mlp(input,layer);
        auto gate = project(input, ff,has_lora(4),true), up = project(input, ff,has_lora(5),false);
        auto product = tmp(ff,rank!=0 && !has_lora(6));
        int n = rows * ff;
        forward.emplace_back([=] {
            if (qat_mode > 0) {
                launch_fake_quant_ste(gate.x, n, qat_mode, stream);
                launch_fake_quant_ste(up.x, n, qat_mode, stream);
            }
            if (mlp_act == 1)
                geglu<false><<<blocks(n),threads,0,stream>>>(gate.x,up.x,product.x,nullptr,nullptr,nullptr,n);
            else
                swiglu<false><<<blocks(n),threads,0,stream>>>(gate.x,up.x,product.x,nullptr,nullptr,nullptr,n);
        });
        backward.emplace_back([=] {
            if (mlp_act == 1)
                geglu<true><<<blocks(n),threads,0,stream>>>(gate.x,up.x,nullptr,gate.g,up.g,product.g,n);
            else
                swiglu<true><<<blocks(n),threads,0,stream>>>(gate.x,up.x,nullptr,gate.g,up.g,product.g,n);
        });
        return project(product,h,has_lora(6));
    }

    void init(const int* shape, size_t frozen, int train, const float* rotary,
              float epsilon, float rate, float decay, bool capture, int start, void* library) {
        batch=shape[0]; time=shape[1]; h=shape[2]; heads=shape[3]; kv=shape[4];
        ff=shape[5]; vocab=shape[6]; rank=shape[7]; depth=shape[8];
        for (int i=0; i<9; ++i)
            require(shape[i] >= (i==7 ? 0 : 1) && shape[i] <= (1<<20), "Invalid dimension");
        if (head_dim_override > 0) {
            d = head_dim_override;
        } else {
            require(h % heads == 0, "Invalid decoder shape");
            d = h / heads;
        }
        require(d >= 2 && d <= (1 << 20) && (d % 2) == 0 && int64_t(heads) * d <= (1 << 20), "Invalid decoder shape");
        q_dim = heads * d;
        require(depth<=256 && heads%kv==0 &&
                int64_t(batch)*time <= 65536 && int64_t(heads)*time < INT_MAX &&
                int64_t(batch)*time*std::max(h, std::max(ff, q_dim)) < INT_MAX &&
                int64_t(h)*q_dim < INT_MAX && train>0 &&
                (rank==0 || frozen>0) && start>=0, "Invalid decoder shape");
        bf16=shape[9]!=0; flash=shape[10]!=0;
        const bool tied = shape[11]!=0;
        tied_head = tied;
        if (checkpoint_layers < 0) checkpoint_layers = shape[12] ? depth : 0;
        require(checkpoint_layers >= 0 && checkpoint_layers <= depth, "Invalid checkpoint_layers");
        checkpoint = checkpoint_layers > 0;
        require(shape[13]>=0 && shape[13]<=2,"Invalid attention projection layout");
        qkv_bias = shape[13]==1;
        qk_norm = shape[13]==2;
        rows=batch*time; lr=rate; wd=decay; eps=epsilon; replay=capture; updates=start;
        chunk = rank && bf16 ? std::min(rows,256) : rows;
        require(int64_t(chunk)*vocab < INT_MAX && (flash || int64_t(rows)*time*heads < INT_MAX),
                "Dense output or attention tensor too large");
        require(!flash || d==64 || (bf16 && d==128), "Unsupported Flash head dimension");
        require(!flash || int64_t(batch)*heads<=65535, "Too many Flash heads");
        require(lr>0 && wd>=0 && eps>0 && std::isfinite(eps+lr+wd), "Invalid optimizer or epsilon");
        if (rank) require(target_mask>0 && (target_mask&~0x7f)==0 && std::isfinite(lora_scale) && lora_scale>0.f,
                          "Invalid LoRA targets or alpha");
        else require(target_mask==0, "LoRA targets require a positive rank");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, stream));
        check(cublasSetMathMode(blas, bf16 ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH));
        const char* no_decode_graph = std::getenv("SWAGE_NO_DECODE_GRAPH");
        decode_graph_enabled = !(no_decode_graph && no_decode_graph[0] == '1');
        if (bf16) {
            int device, major;
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
            require(major>=8,"BF16 requires compute capability 8.0 or later");
            logical_frozen=frozen;
            four_bit=shape[18]!=0;
            stream_table=shape[18]==5;
            require(!quantize_lm_head || four_bit, "NF4 lm_head requires NF4 mode");
            if (four_bit) {
                require(rank && flash && h%64==0 && q_dim%64==0 && int64_t(rows)*ff*2<INT_MAX &&
                        int64_t(ff)*h*2<INT_MAX && int64_t(h)*h<INT_MAX && int64_t(h)*q_dim<INT_MAX,
                        "NF4 needs BF16 Flash LoRA with aligned projections");
                size_t total=size_t(depth)*size_t(h)*(2*size_t(q_dim)+2*size_t(kv)*size_t(d)+3*size_t(ff));
                require(total<=frozen,"NF4 projection count exceeds base");
                layer_bytes=total/2/depth;
                require(!host_layers || (host_layers>=3 && host_layers<=depth && checkpoint_layers==depth && (shape[18]<=2 || stream_table)),
                        "Use 3 to depth host layers with all layers checkpointed in NF4");
                if (host_layers) {
                    weights_copy.init();
                    check(cudaMallocHost(&host_codes,size_t(host_layers)*layer_bytes));
                }
                codes.reserve((depth-host_layers+(host_layers ? 2 : 0))*layer_bytes);
                absmax.reserve(total/64);
                int widest=2*ff;
#ifdef SWAGE_EXPERIMENTAL_NF4
                fused_gate=shape[18]==4 ? 192 : (shape[18]==3 ? 64 : 0);
                if (fused_gate) {
                    require(!(target_mask&0x70),"Experimental gate does not support MLP LoRA targets");
                    require(rows%fused_gate==0 && (2*ff)%64==0,"Fused gate needs aligned rows and projections");
                    widest=ff;
                }
#else
                require(shape[18]<3 || stream_table,"Rebuild with the experimental NF4 gate kernel");
#endif
                weight16.reserve(size_t(h)*std::max(h,std::max(q_dim,widest)));
                if (shape[18]==2 || stream_table) {
                    require(!tied,"Host embedding lookup needs an untied output head");
                    if (!stream_table) host_table.resize(size_t(vocab)*h);
                    size_t window=std::min(rows,2*gather_rows);
                    check(cudaMallocHost(&embedding_rows,window*h*sizeof(BF)));
                    for (auto& event:gathered) check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
                }
                size_t dense_tables = 0;
                if (quantize_lm_head) {
                    require((size_t(vocab) * h) % 64 == 0, "NF4 lm_head requires vocab * hidden divisible by 64");
                    if (!tied) dense_tables = (stream_table || !host_table.empty()) ? 0 : 1;
                    head_codes.reserve(size_t(vocab) * h / 2);
                    head_absmax.reserve(size_t(vocab) * h / 64);
                } else {
                    dense_tables = (tied || stream_table || !host_table.empty()) ? 1 : 2;
                }
                if (dense_tables > 0) frozen16.reserve(size_t(vocab) * h * dense_tables);
            } else frozen16.reserve(frozen);
        } else base.reserve(frozen);
        carry.reserve(rows*h);
        if (!compact_head()) logit_grad.reserve(chunk*vocab);
        trainable.reserve(train);
        derivative.reserve(train);
        m.reserve(train); v.reserve(train);
        check(cudaMemsetAsync(m.p,0,size_t(train)*sizeof(float),stream));
        check(cudaMemsetAsync(v.p,0,size_t(train)*sizeof(float),stream));
        tokens.reserve(2*rows+1); step.reserve(1); scale.reserve(2);
        loss.reserve(rows); rope.reserve(time*d);
        if (packed_seq) {
            pos_ids.reserve(rows);
            doc_ids.reserve(rows);
            std::vector<int> default_pos(rows), default_doc(rows, 0);
            for (int b=0; b<batch; ++b)
                for (int t=0; t<time; ++t) default_pos[b*time+t] = t;
            check(cudaMemcpyAsync(pos_ids.p,default_pos.data(),size_t(rows)*sizeof(int),cudaMemcpyHostToDevice,stream));
            check(cudaMemcpyAsync(doc_ids.p,default_doc.data(),size_t(rows)*sizeof(int),cudaMemcpyHostToDevice,stream));
        }
        check(cudaMemcpyAsync(rope.p,rotary,time*d*sizeof(float),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(step.p,&start,sizeof(int),cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
        if (shape[14]) {
            require(flash && bf16 && shape[15]>=0,"Auto SDPA requires BF16 Flash");
            if (packed_seq) {
                require(shape[14]==3,"Sequence packing requires the native or auto attention backend");
                sdpa.selected=0;
                sdpa.results[0].reason.clear();
                sdpa.results[1].reason=sdpa.results[2].reason="sequence packing";
            } else {
                auto begin=Clock::now();
                sdpa.choose({batch,heads,kv,time,d,stream},shape[14],library,size_t(shape[15])<<20,
                            checkpoint,replay,shape[17]);
                selection_s=std::chrono::duration<double>(Clock::now()-begin).count();
            }
        }
        fused_mlp=bf16 && rank && flash && int64_t(rows)*ff*2<INT_MAX;
        const bool offload=shape[16]==1 || shape[16]==3;
        compact=shape[16]==2 || shape[16]==3;
        require(shape[16]>=0 && shape[16]<=3 && (!compact || (checkpoint && fused_mlp)),
                "Invalid checkpoint storage for this decoder");
        require(!offload || (checkpoint_layers==depth && fused_mlp && depth>2),
                "Host checkpoints require BF16 Flash LoRA, at least three blocks, and all layers checkpointed");
        require(!host_layers || four_bit,"Host layers require NF4");
        require(!async_checkpoints || offload,"Async copies need host checkpoints");
        if (async_checkpoints) residual_copy.init();
        if (fused_mlp) {
            // Reserve a contiguous prefix for attention gradients. The
            // MLP uses this region before those gradients are produced.
            mlp_grad=grads.take(size_t(rows)*ff);
            grads.rewind();
            if (checkpoint) {
                size_t scratch=sdpa.scratch ? sdpa.scratch->capacity : 0;
                sdpa.scratch.reset();
                pair_space.reserve(std::max(size_t(rows)*ff,(scratch+3)/4));
                boundaries.reserve(size_t(rows)*h*(offload ? 2 : checkpoint_layers)/(compact ? 2 : 1));
                if (offload) {
                    host_bytes=size_t(depth-(async_checkpoints ? 2 : 1))*rows*h*(compact ? sizeof(BF) : sizeof(float));
                    check(cudaMallocHost(&host,host_bytes));
                }
            }
        }
        auto table=param(vocab,h,false,false,true,tied && quantize_lm_head);
        int n=rows*h;
        Tensor input{nullptr,carry.p,h};
        if (table.host_table) {
            // Gather directly into the persistent input for the first block.
            // Its norm and skip addition already accept BF16 residuals.
            packed_input=reinterpret_cast<BF*>(values.take(n/2));
            input.low=packed_input;
        } else {
            input.x=values.take(n);
            if (table.codes) forward.emplace_back([=] {
                gather_nf4<<<blocks(n),threads,0,stream>>>(tokens.p,table.codes,table.absmax,input.x,n,h);
            });
            else if (table.low) forward.emplace_back([=] {
                gather_bf16<<<blocks(n),threads,0,stream>>>(tokens.p,table.low,input.x,n,h);
            });
            else forward.emplace_back([=] {
                embed<false><<<blocks(n),threads,0,stream>>>(tokens.p,table.x,input.x,n,h);
                if (embed_scale != 1.f) scale_inplace<<<blocks(n),threads,0,stream>>>(input.x, embed_scale, n);
            });
        }
        if (!rank) backward.emplace_back([=] {
            if (!tied) check(cudaMemsetAsync(table.g,0,size_t(vocab)*h*sizeof(float),stream));
            embed<true><<<blocks(n),threads,0,stream>>>(tokens.p,table.g,input.g,n,h);
        });
        auto x = input;
        for (int i=0;i<depth;++i) {
            building_checkpoint = i < checkpoint_layers;
            if (i<host_layers) forward.emplace_back([=] {enter_layer(i,1);});
            size_t begin=forward.size();
            x=plus(attention(norm(x)),x);
            const bool mlp_in_lora=has_lora(4)||has_lora(5);
            x=boundary(plus(mlp(norm(x,rank!=0 && !mlp_in_lora,fused_mlp && !mlp_in_lora),i),x),begin,i,depth);
        }
        building_checkpoint = false;
        final_hidden=norm(x,rank!=0);
        head_weight=tied ? table : param(vocab,h,false,false,true,quantize_lm_head);
        require(!four_bit || (packed_count==absmax.capacity*64 && dense_count==frozen16.capacity),
                "Incomplete NF4 layout");
        if (compact_head()) {
            const size_t tile=size_t(chunk)*vocab;
            // All projections expand on demand. The output head only uses
            // its dense frozen matrix, so the expansion buffer stays idle
            // until backward, even when block checkpointing is disabled.
            // Short runs also tune the head in place. Both GEMM directions
            // need space for max(h,vocab) columns and aligned BF16 inputs.
            const bool single_tile = rows==chunk && vocab>=h && tile%128==0 && fused_mlp;
            const bool streamed = checkpoint && rows>chunk;
            if (four_bit && (single_tile || streamed) && 3*tile<=weight16.capacity) {
                logits={reinterpret_cast<float*>(weight16.p),nullptr,vocab};
                head_dy=weight16.p+2*tile;
                saved_tail=values.take(vocab);
            } else {
                dy16.reserve(tile);
                logits={values.take(tile),nullptr,vocab};
                head_dy=dy16.p;
            }
        } else {
            const size_t tile = size_t(chunk) * vocab;
            logits = {values.take(tile), logit_grad.p, vocab};
            if (rows > chunk) saved_tail = values.take(vocab);
        }
        require(train_count==train && frozen_count==frozen, "Unused weights");
    }

    void launch_adamw(float* gradient, float rate) {
        if (optim_mode == 1) {
            const int num_blocks = (train_count + 255) / 256;
            adamw_8bit<<<num_blocks, 256, 0, stream>>>(
                trainable.p, gradient, m8.p, v8.p, m8_scale.p, v8_scale.p,
                0, train_count, scale.p, rate, wd);
        } else {
            adamw<<<blocks(train_count), threads, 0, stream>>>(
                trainable.p, gradient, m.p, v.p, 0, train_count, scale.p, rate, wd);
        }
    }

    void set_arch_options(int mlp_act_mode, int unit_offset, float embed_scale_val,
                          int window_val, const int* layer_sliding_ptr,
                          const float* local_rope_ptr, int local_rope_len, int rotary_dim_val) {
        require(mlp_act_mode == 0 || mlp_act_mode == 1, "mlp_act must be 0 (silu) or 1 (gelu_tanh)");
        require(embed_scale_val > 0.f && std::isfinite(embed_scale_val), "Invalid embed_scale");
        require(window_val >= 0, "Invalid sliding_window");
        require(rotary_dim_val >= 0 && rotary_dim_val <= d && (rotary_dim_val % 2) == 0,
                "Invalid rotary_dim");
        mlp_act = mlp_act_mode;
        rms_unit_off = unit_offset ? 1.f : 0.f;
        embed_scale = embed_scale_val;
        sliding_window = window_val;
        rotary_dim_override = rotary_dim_val;
        if (layer_sliding_ptr) {
            layer_is_sliding.assign(layer_sliding_ptr, layer_sliding_ptr + depth);
        } else {
            layer_is_sliding.clear();
        }
        if (local_rope_ptr && local_rope_len > 0) {
            local_rope.reserve(size_t(local_rope_len));
            check(cudaMemcpyAsync(local_rope.p, local_rope_ptr,
                                  size_t(local_rope_len) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
        }
        invalidate_decode_graph();
    }

    void set_causal(int causal_flag) {
        is_causal = (causal_flag != 0);
        invalidate_decode_graph();
    }

    void set_gemma_post_norms(int layer, const float* pre_ffn_ptr, const float* post_ffn_ptr, int count) {
        require(layer >= 0 && layer < depth, "Invalid Gemma norm layer index");
        require(count == h && pre_ffn_ptr && post_ffn_ptr, "Invalid Gemma norm pointers or size");
        if (gemma_pre_ffn_norm.size() != size_t(depth)) {
            gemma_pre_ffn_norm.resize(size_t(depth));
            gemma_post_ffn_norm.resize(size_t(depth));
            for (int l = 0; l < depth; ++l) {
                gemma_pre_ffn_norm[l] = std::make_unique<Buffer<float>>();
                gemma_post_ffn_norm[l] = std::make_unique<Buffer<float>>();
            }
        }
        gemma_pre_ffn_norm[layer]->reserve(size_t(h));
        gemma_post_ffn_norm[layer]->reserve(size_t(h));
        check(cudaMemcpyAsync(gemma_pre_ffn_norm[layer]->p, pre_ffn_ptr,
                              size_t(h) * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(gemma_post_ffn_norm[layer]->p, post_ffn_ptr,
                              size_t(h) * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
        has_gemma_post_norms = true;
        invalidate_decode_graph();
    }

    void set_qat_mode(int mode) {
        require(mode >= 0 && mode <= 2, "qat_mode must be 0 (none), 1 (int4), or 2 (fp8)");
        qat_mode = mode;
    }

    void set_optimizer_mode(int mode) {
        require(mode == 0 || mode == 1, "Invalid optimizer mode (expected 0=fp32 or 1=8bit)");
        require(updates == 0, "Set optimizer mode before the first optimizer update");
        if (mode == optim_mode) return;
        optim_mode = mode;
        if (mode == 1) {
            m = Buffer<float>();
            v = Buffer<float>();
            const size_t num_groups = (size_t(train_count) + 255) / 256;
            m8.reserve(size_t(train_count));
            v8.reserve(size_t(train_count));
            m8_scale.reserve(num_groups);
            v8_scale.reserve(num_groups);
            check(cudaMemsetAsync(m8.p, 0, size_t(train_count) * sizeof(int8_t), stream));
            check(cudaMemsetAsync(v8.p, 0, size_t(train_count) * sizeof(uint8_t), stream));
            check(cudaMemsetAsync(m8_scale.p, 0, num_groups * sizeof(float), stream));
            check(cudaMemsetAsync(v8_scale.p, 0, num_groups * sizeof(float), stream));
            check(cudaStreamSynchronize(stream));
        } else {
            m8 = Buffer<int8_t>();
            v8 = Buffer<uint8_t>();
            m8_scale = Buffer<float>();
            v8_scale = Buffer<float>();
            m.reserve(size_t(train_count));
            v.reserve(size_t(train_count));
            check(cudaMemsetAsync(m.p, 0, size_t(train_count) * sizeof(float), stream));
            check(cudaMemsetAsync(v.p, 0, size_t(train_count) * sizeof(float), stream));
            check(cudaStreamSynchronize(stream));
        }
    }

    void run(bool training, bool micro=false) {
        require(!training || !quantize_lm_head, "NF4 lm_head is only supported for inference");
        require(!quantize_lm_head, "Use prefill/decode_step/logits_at with NF4 lm_head");
        training_step=training;
        for (auto& f : forward) f();
        // Matrix gradients overwrite their buffers. Tied embedding scatter runs
        // after the output GEMM. Only RMSNorm needs explicit parameter clears.
        if (training) check(cudaMemsetAsync(carry.p,0,rows*h*sizeof(float),stream));
        // A frozen head only needs dX. Consume each slice before reusing the
        // logits and dY buffers. Normalize once across all supervised tokens.
        for (int start=0; start<rows; start+=chunk) {
            int n=std::min(chunk,rows-start);
            if (compact_head()) {
                mixed(true,false,vocab,n,h,head_weight.low,
                      cast(final_hidden.x+start*h,inputs().p,n*h),logits.x);
            } else {
                gemm(true,false,vocab,n,h,head_weight.x,final_hidden.x+size_t(start)*h,logits.x);
            }
            cross_entropy<<<n,threads,0,stream>>>(logits.x,tokens.p+rows+start,tokens.p+2*rows,vocab,
                training ? logits.g : nullptr, training ? head_dy : nullptr,
                loss.p+start,training && !micro && !start ? step.p : nullptr,scale.p,lr);
            if (training) {
                if (compact_head()) {
                    mixed(false,false,h,n,vocab,head_weight.low,head_dy,final_hidden.g+start*h);
                } else {
                    gemm(false,false,h,n,vocab,head_weight.x,logits.g,final_hidden.g+size_t(start)*h);
                    if (head_weight.g) {
                        gemm(false,true,h,vocab,n,final_hidden.x+size_t(start)*h,logits.g,
                             head_weight.g,true,start==0 ? 0.f : 1.f);
                    }
                }
            }
        }
        if (training) {
            // Graph replay must also serve a later last_logits request.
            if (saved_tail)
                check(cudaMemcpyAsync(saved_tail,logits.x+((rows-1)%chunk)*vocab,
                                      vocab*sizeof(float),cudaMemcpyDeviceToDevice,stream));
            if (trace) trace->backward=true;
            for (auto it=backward.rbegin();it!=backward.rend();++it) (*it)();
            if (!micro) launch_adamw(derivative.p, lr);
        }
        check(cudaGetLastError());
    }

    void capture_graph(cudaGraphExec_t& target, bool micro) {
        cudaGraph_t recorded = nullptr;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try { run(true,micro); }
        catch (...) {
            cudaStreamEndCapture(stream,&recorded);
            if (recorded) cudaGraphDestroy(recorded);
            throw;
        }
        check(cudaStreamEndCapture(stream,&recorded));
        auto status=cudaGraphInstantiate(&target,recorded,0);
        cudaGraphDestroy(recorded);
        check(status);
    }

    void gather_input_rows(const int* input) {
        std::ifstream file;
        if (stream_table) {
            require(!table_path.empty() && std::filesystem::last_write_time(table_path)==table_time,
                    "Embedding shard changed during training");
            file.open(table_path,std::ios::binary);
            require(bool(file),"Cannot reopen embedding shard");
        }
        // process() and logits_at() synchronize before returning. Only copies
        // within this batch can still own a slot.
        for (int start=0;start<rows;start+=gather_rows) {
            int slot=(start/gather_rows)%2;
            if (start>=2*gather_rows) check(cudaEventSynchronize(gathered[slot]));
            auto dst=embedding_rows+size_t(slot)*gather_rows*h;
            int count=std::min(rows-start,gather_rows);
            for (int i=0;i<count;++i) {
                auto output=dst+size_t(i)*h;
                int token=input[start+i];
                if (stream_table) read_rows(file,output,token,h*sizeof(BF));
                else std::memcpy(output,host_table.data()+size_t(token)*h,h*sizeof(BF));
            }
            check(cudaMemcpyAsync(packed_input+size_t(start)*h,dst,size_t(count)*h*sizeof(BF),
                                  cudaMemcpyHostToDevice,stream));
            if (start+2*gather_rows<rows) check(cudaEventRecord(gathered[slot],stream));
        }
    }

    void pack_nf4_chunked(const BF* host_bf16, unsigned char* dst_codes, BF* dst_absmax,
                          size_t elem_offset, size_t elem_count) {
        require(elem_offset % 64 == 0 && elem_count % 64 == 0, "Unaligned NF4 slice");
        size_t cap = (weight16.capacity / 64) * 64;
        require(cap >= 64, "Insufficient NF4 staging buffer");
        check(cudaMemsetAsync(tokens.p, 0, sizeof(int), stream));
        for (size_t done = 0; done < elem_count; done += cap) {
            size_t step = std::min(elem_count - done, cap);
            check(cudaMemcpyAsync(weight16.p, host_bf16 + done, step * sizeof(BF),
                                  cudaMemcpyHostToDevice, stream));
            nf4::pack<<<blocks(int(step / 2)), threads, 0, stream>>>(
                reinterpret_cast<__nv_bfloat162*>(weight16.p),
                dst_codes + (elem_offset + done) / 2,
                dst_absmax + (elem_offset + done) / 64,
                int(step / 2), tokens.p);
        }
        int invalid = 0;
        check(cudaMemcpyAsync(&invalid, tokens.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(!invalid, "Nonfinite NF4 input");
    }

    void read_nf4_chunked(const unsigned char* src_codes, const BF* src_absmax,
                          BF* host_bf16, size_t elem_count) {
        require(elem_count % 64 == 0, "Unaligned NF4 read");
        size_t cap = (weight16.capacity / 64) * 64;
        require(cap >= 64, "Insufficient NF4 staging buffer");
        for (size_t done = 0; done < elem_count; done += cap) {
            size_t step = std::min(elem_count - done, cap);
            nf4::expand<<<blocks(int(step / 8)), threads, 0, stream>>>(
                reinterpret_cast<const unsigned*>(src_codes + done / 2),
                src_absmax + done / 64,
                reinterpret_cast<uint4*>(weight16.p),
                int(step / 8));
            check(cudaMemcpyAsync(host_bf16 + done, weight16.p, step * sizeof(BF),
                                  cudaMemcpyDeviceToHost, stream));
        }
        check(cudaStreamSynchronize(stream));
    }

    void ensure_kv_buffers(int chunk_size, int logits_rows = 1) {
        require(d <= 256, "KV-cache attention supports head_dim <= 256");
        size_t cache_elems = paged_kv ? 0 : (size_t(depth) * kv * time * d);
        size_t scale_elems = paged_kv ? 0 : (size_t(depth) * kv * time * (d >> 5));
        size_t in16_need = size_t(chunk_size) * std::max(h, std::max(q_dim, ff));
        size_t x_need = size_t(chunk_size) * h;
        size_t q_need = size_t(chunk_size) * q_dim;
        size_t kv_need = size_t(chunk_size) * kv * d;
        size_t ff_need = size_t(chunk_size) * ff;
        size_t lora_need = rank > 0 ? size_t(chunk_size) * rank : 0;
        size_t logits_need = size_t(logits_rows) * vocab;
        bool cache_grow = false;
        if (!paged_kv) {
            if (kv_quant == 1) {
                cache_grow = kv_k8.capacity < cache_elems || kv_v8.capacity < cache_elems
                    || kv_k8_scale.capacity < scale_elems || kv_v8_scale.capacity < scale_elems;
            } else if (bf16) {
                cache_grow = kv_k16.capacity < cache_elems || kv_v16.capacity < cache_elems;
            } else {
                cache_grow = kv_k32.capacity < cache_elems || kv_v32.capacity < cache_elems;
            }
        }
        bool will_grow = cache_grow
            || kv_in16.capacity < in16_need || kv_x.capacity < x_need || kv_norm.capacity < x_need
            || kv_q.capacity < q_need || kv_q_rot.capacity < q_need
            || kv_k_tmp.capacity < kv_need || kv_v_tmp.capacity < kv_need
            || kv_gate.capacity < ff_need || kv_up.capacity < ff_need
            || (lora_need > 0 && kv_lora.capacity < lora_need)
            || kv_logits.capacity < logits_need || kv_pos_dev.capacity < 1
            || tap_row_offset_dev.capacity < 1;
        if (will_grow) {
            invalidate_decode_graph();
            decode_warmed = false;
        }
        if (!paged_kv) {
            if (kv_quant == 1) {
                require((d % 32) == 0, "q8_0 KV cache requires head_dim divisible by 32");
                kv_k8.reserve(cache_elems);
                kv_v8.reserve(cache_elems);
                kv_k8_scale.reserve(scale_elems);
                kv_v8_scale.reserve(scale_elems);
            } else if (bf16) {
                kv_k16.reserve(cache_elems);
                kv_v16.reserve(cache_elems);
            } else {
                kv_k32.reserve(cache_elems);
                kv_v32.reserve(cache_elems);
            }
        }
        kv_in16.reserve(in16_need);
        kv_x.reserve(x_need);
        kv_norm.reserve(x_need);
        kv_q.reserve(q_need);
        kv_q_rot.reserve(q_need);
        kv_k_tmp.reserve(kv_need);
        kv_v_tmp.reserve(kv_need);
        kv_gate.reserve(ff_need);
        kv_up.reserve(ff_need);
        if (rank > 0) kv_lora.reserve(lora_need);
        kv_logits.reserve(logits_need);
        kv_pos_dev.reserve(1);
        tap_row_offset_dev.reserve(1);
        const size_t split_need = size_t(8) * size_t(kMaxVerifyTokens) * size_t(std::max(h, std::max(q_dim, kv * d)));
        kv_split_buf.reserve(split_need);
        if (!kv_logits_host || kv_logits_host_rows < logits_rows) {
            if (kv_logits_host) {
                cudaFreeHost(kv_logits_host);
                kv_logits_host = nullptr;
            }
            check(cudaMallocHost(&kv_logits_host, logits_need * sizeof(float)));
            kv_logits_host_rows = logits_rows;
        }
    }

    void ensure_marlin_weights() {
        if (marlin_ready || !four_bit) return;
        const size_t staging_bytes = weight16.capacity * sizeof(BF);
        if (staging_bytes == 0) return;
        bool repacked_any = false;
        for (size_t idx = 0; idx < params.size(); ++idx) {
            if (tied_head && idx == 0) continue;
            auto& param = params[idx];
            auto& w = param.tensor;
            if (!w.codes || w.host_table || w.host_codes || w.marlin) continue;
            const bool in_layer_codes = codes.p && w.codes >= codes.p && w.codes < codes.p + codes.capacity;
            const bool in_head_codes = head_codes.p && w.codes >= head_codes.p && w.codes < head_codes.p + head_codes.capacity;
            if (!in_layer_codes && !in_head_codes) continue;
            const int rows = w.width;
            if (rows <= 0 || (param.count % rows) != 0) continue;
            const int cols = param.count / rows;
            if ((rows % 8) != 0 || (cols % 128) != 0) continue;
            const size_t strip_bytes = size_t(4) * cols;
            const size_t num_row_tiles = size_t(rows >> 3);
            const size_t max_strips = std::min(num_row_tiles, staging_bytes / strip_bytes);
            if (max_strips == 0) continue;
            for (size_t rt_start = 0; rt_start < num_row_tiles; rt_start += max_strips) {
                const size_t rt_count = std::min(max_strips, num_row_tiles - rt_start);
                const size_t chunk_bytes = rt_count * strip_bytes;
                nf4::repack_to_marlin<<<dim3(cols >> 7, int(rt_count)), 32, 0, stream>>>(
                    w.codes, reinterpret_cast<uint4*>(weight16.p), int(rt_start), int(rt_count), cols);
                check(cudaMemcpyAsync(w.codes + rt_start * strip_bytes, weight16.p,
                                      chunk_bytes, cudaMemcpyDeviceToDevice, stream));
            }
            w.marlin = true;
            if (in_head_codes && !tied_head && head_weight.codes == w.codes) {
                head_weight.marlin = true;
            }
            repacked_any = true;
        }
        if (repacked_any) {
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            if (graph) {
                cudaGraphExecDestroy(graph);
                graph = nullptr;
            }
            if (micro_graph) {
                cudaGraphExecDestroy(micro_graph);
                micro_graph = nullptr;
            }
            invalidate_decode_graph();
            decode_warmed = false;
        }
        marlin_ready = true;
    }

    void set_kv_quant(int mode) {
        require(mode == 0 || mode == 1, "Invalid KV cache quant mode (expected 0=bf16 or 1=q8_0)");
        require(kv_len == 0, "Cannot change KV cache quantization while kv_len > 0");
        require(!paged_kv, "Set KV cache quantization before enabling paged KV");
        if (mode == 1) {
            require((d % 32) == 0, "q8_0 KV cache requires head_dim divisible by 32");
        }
        if (mode == kv_quant) return;
        kv_quant = mode;
        kv_k16 = Buffer<BF>();
        kv_v16 = Buffer<BF>();
        kv_k32 = Buffer<float>();
        kv_v32 = Buffer<float>();
        kv_k8 = Buffer<int8_t>();
        kv_v8 = Buffer<int8_t>();
        kv_k8_scale = Buffer<BF>();
        kv_v8_scale = Buffer<BF>();
        invalidate_decode_graph();
        decode_warmed = false;
    }

    void paged_kv_init(int num_pages, int blk_size) {
        require(num_pages > 0 && (blk_size == 16 || blk_size == 32),
                "paged_kv_init requires max_pages > 0 and page_size in {16, 32}");
        require(kv_len == 0, "Cannot initialize paged KV while kv_len > 0");
        if (kv_quant == 1) {
            require((d % 32) == 0, "q8_0 paged KV cache requires head_dim divisible by 32");
        }
        kv_k16 = Buffer<BF>();
        kv_v16 = Buffer<BF>();
        kv_k32 = Buffer<float>();
        kv_v32 = Buffer<float>();
        kv_k8 = Buffer<int8_t>();
        kv_v8 = Buffer<int8_t>();
        kv_k8_scale = Buffer<BF>();
        kv_v8_scale = Buffer<BF>();
        paged_kv = true;
        max_pages = num_pages;
        page_size = blk_size;
        const size_t pool_elems = size_t(num_pages) * size_t(depth) * size_t(kv) * size_t(blk_size) * size_t(d);
        if (kv_quant == 1) {
            const size_t scale_elems = size_t(num_pages) * size_t(depth) * size_t(kv) * size_t(blk_size) * size_t(d >> 5);
            paged_k8.reserve(pool_elems);
            paged_v8.reserve(pool_elems);
            paged_k8_scale.reserve(scale_elems);
            paged_v8_scale.reserve(scale_elems);
        } else if (bf16) {
            paged_k16.reserve(pool_elems);
            paged_v16.reserve(pool_elems);
        } else {
            paged_k32.reserve(pool_elems);
            paged_v32.reserve(pool_elems);
        }
        const int max_logical_pages = (time + blk_size - 1) / blk_size;
        page_table_dev.reserve(size_t(max_logical_pages));
        invalidate_decode_graph();
        decode_warmed = false;
        check(cudaStreamSynchronize(stream));
    }

    void paged_kv_set_table(const int* page_ids, int num_pages, int logical_kv_len) {
        require(paged_kv, "paged_kv_set_table called without paged_kv_init");
        require(logical_kv_len >= 0 && logical_kv_len <= time, "Invalid logical_kv_len");
        const int max_logical_pages = (time + page_size - 1) / page_size;
        require(num_pages >= 0 && num_pages <= max_logical_pages, "Invalid page table length");
        if (num_pages > 0) {
            require(page_ids != nullptr, "Null page_ids pointer");
            for (int i = 0; i < num_pages; ++i) {
                require(page_ids[i] >= 0 && page_ids[i] < max_pages, "Physical page id out of range");
            }
            check(cudaMemcpyAsync(page_table_dev.p, page_ids, size_t(num_pages) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
        }
        kv_len = logical_kv_len;
    }

    void paged_kv_copy_page(int src_page, int dst_page) {
        require(paged_kv, "paged_kv_copy_page called without paged_kv_init");
        require(src_page >= 0 && src_page < max_pages && dst_page >= 0 && dst_page < max_pages,
                "Physical page id out of range");
        if (src_page == dst_page) return;
        const size_t page_elems = size_t(depth) * size_t(kv) * size_t(page_size) * size_t(d);
        if (kv_quant == 1) {
            const size_t spage_elems = size_t(depth) * size_t(kv) * size_t(page_size) * size_t(d >> 5);
            check(cudaMemcpyAsync(paged_k8.p + size_t(dst_page) * page_elems,
                                  paged_k8.p + size_t(src_page) * page_elems,
                                  page_elems * sizeof(int8_t), cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(paged_v8.p + size_t(dst_page) * page_elems,
                                  paged_v8.p + size_t(src_page) * page_elems,
                                  page_elems * sizeof(int8_t), cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(paged_k8_scale.p + size_t(dst_page) * spage_elems,
                                  paged_k8_scale.p + size_t(src_page) * spage_elems,
                                  spage_elems * sizeof(BF), cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(paged_v8_scale.p + size_t(dst_page) * spage_elems,
                                  paged_v8_scale.p + size_t(src_page) * spage_elems,
                                  spage_elems * sizeof(BF), cudaMemcpyDeviceToDevice, stream));
        } else if (bf16) {
            check(cudaMemcpyAsync(paged_k16.p + size_t(dst_page) * page_elems,
                                  paged_k16.p + size_t(src_page) * page_elems,
                                  page_elems * sizeof(BF), cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(paged_v16.p + size_t(dst_page) * page_elems,
                                  paged_v16.p + size_t(src_page) * page_elems,
                                  page_elems * sizeof(BF), cudaMemcpyDeviceToDevice, stream));
        } else {
            check(cudaMemcpyAsync(paged_k32.p + size_t(dst_page) * page_elems,
                                  paged_k32.p + size_t(src_page) * page_elems,
                                  page_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(paged_v32.p + size_t(dst_page) * page_elems,
                                  paged_v32.p + size_t(src_page) * page_elems,
                                  page_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        check(cudaStreamSynchronize(stream));
    }

    void write_ggml(int index, int ggml_type, const void* bytes, size_t byte_len) {
        require(index >= 0 && index < int(params.size()), "Invalid parameter index for lm_write_ggml");
        require(bytes != nullptr && byte_len > 0, "Invalid GGML buffer");
        auto& param = params.at(index);
        const int rows_out = param.tensor.width;
        require(rows_out > 0 && (param.count % rows_out) == 0, "Invalid GGML matrix shape");
        const int cols_in = param.count / rows_out;
        const int blk_elems = ggml_cuda::block_elements(ggml_type);
        const size_t blk_bytes = ggml_cuda::block_bytes(ggml_type);
        require(blk_elems > 0 && (cols_in % blk_elems) == 0, "Unsupported GGML type or unaligned cols");
        const size_t expected = size_t(rows_out) * size_t(cols_in / blk_elems) * blk_bytes;
        require(byte_len == expected, "GGML byte length mismatch");
        auto buf = std::make_unique<Buffer<unsigned char>>();
        buf->reserve(byte_len);
        check(cudaMemcpyAsync(buf->p, bytes, byte_len, cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
        param.tensor.ggml_type = ggml_type;
        param.tensor.ggml_raw = buf->p;
        param.tensor.codes = nullptr;
        param.tensor.absmax = nullptr;
        param.tensor.low = nullptr;
        param.tensor.marlin = false;
        param.loaded = true;
        if (index == int(params.size()) - 1 && !tied_head) {
            head_weight.ggml_type = ggml_type;
            head_weight.ggml_raw = buf->p;
            head_weight.codes = nullptr;
            head_weight.low = nullptr;
        }
        ggml_buffers.push_back(std::move(buf));
    }

    void infer_linear(const float* in, int m, int in_dim, int out_dim, const Param& param, float* out) {
        auto w = param.tensor;
        if (w.ggml_raw) {
            if (m <= 4) {
                for (int r = 0; r < m; ++r) {
                    ggml_cuda::launch_gemv(
                        w.ggml_type, w.ggml_raw, in + size_t(r) * in_dim, out + size_t(r) * out_dim,
                        out_dim, in_dim, stream);
                }
                return;
            }
            const size_t blk_bytes = ggml_cuda::block_bytes(w.ggml_type);
            const int blk_elems = ggml_cuda::block_elements(w.ggml_type);
            const size_t row_bytes = size_t(in_dim / blk_elems) * blk_bytes;
            const int row_chunk = std::max(1, std::min(out_dim, int((size_t(8) * 1024 * 1024) / size_t(in_dim))));
            if (weight16.capacity < size_t(row_chunk) * size_t(in_dim)) {
                weight16.reserve(size_t(row_chunk) * size_t(in_dim));
            }
            BF* x16 = cast(in, kv_in16.p, m * in_dim);
            const float one = 1.f;
            const float zero = 0.f;
            for (int r0 = 0; r0 < out_dim; r0 += row_chunk) {
                const int rc = std::min(row_chunk, out_dim - r0);
                ggml_cuda::launch_expand_bf16(
                    w.ggml_type, w.ggml_raw + size_t(r0) * row_bytes, weight16.p, rc, in_dim, stream);
                check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        rc, m, in_dim, &one,
                                        weight16.p, CUDA_R_16BF, in_dim,
                                        x16, CUDA_R_16BF, in_dim,
                                        &zero, out + r0, CUDA_R_32F, out_dim,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                           "ggml_cublas_gemm", rc, m, in_dim);
            }
            return;
        }
        if (w.codes) {
            if (w.marlin) {
                if (m == 1) {
                    nf4::gemv_marlin<<<((out_dim >> 3) + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint4*>(w.codes), w.absmax, in, out, out_dim, in_dim);
                    return;
                }
                if (m >= 2 && m <= kMaxVerifyTokens) {
                    nf4::launch_gemm_marlin(
                        reinterpret_cast<const unsigned*>(w.codes), w.absmax, in, out, m, out_dim, in_dim, stream,
                        kv_split_buf.p, kv_split_buf.capacity);
                    return;
                }
                nf4::expand_marlin<<<dim3(in_dim >> 7, out_dim >> 3), 32, 0, stream>>>(
                    reinterpret_cast<const uint4*>(w.codes), w.absmax,
                    reinterpret_cast<__nv_bfloat162*>(weight16.p), out_dim, in_dim);
                mixed_impl(true, false, out_dim, m, in_dim, weight16.p, cast(in, kv_in16.p, m * in_dim), out);
                return;
            }
            if (m == 1 && (in_dim % 64) == 0) {
                const unsigned* packed_codes = reinterpret_cast<const unsigned*>(w.codes);
                if (out_dim > 1024) {
                    nf4::gemv<8, true><<<(out_dim + 31) / 32, 128, 0, stream>>>(
                        packed_codes, w.absmax, in, out, out_dim, in_dim);
                } else {
                    nf4::gemv<4, false><<<(out_dim + 15) / 16, 128, 0, stream>>>(
                        packed_codes, w.absmax, in, out, out_dim, in_dim);
                }
                return;
            }
            if (m >= 2 && m <= kMaxVerifyTokens && (in_dim % 64) == 0) {
                nf4::launch_gemm_small_m(
                    reinterpret_cast<const unsigned*>(w.codes), w.absmax, in, out, m, out_dim, in_dim, stream);
                return;
            }
            BF* weights = materialize(w, out_dim, in_dim);
            mixed_impl(true, false, out_dim, m, in_dim, weights, cast(in, kv_in16.p, m * in_dim), out);
        } else if (w.low) {
            mixed_impl(true, false, out_dim, m, in_dim, w.low, cast(in, kv_in16.p, m * in_dim), out);
        } else if (bf16 && !rank) {
            BF* weights = cast(w.x, weight16.p, out_dim * in_dim);
            mixed_impl(true, false, out_dim, m, in_dim, weights, cast(in, kv_in16.p, m * in_dim), out);
        } else {
            gemm(true, false, out_dim, m, in_dim, w.x, const_cast<float*>(in), out);
        }
    }

    void infer_project(const float* in, int m, int in_dim, int out_dim, int lora_bit,
                       bool biased, float* out, int& p_cursor) {
        const auto& base_param = params.at(p_cursor++);
        infer_linear(in, m, in_dim, out_dim, base_param, out);
        if (biased) {
            const auto& bias_param = params.at(p_cursor++);
            int n = m * out_dim;
            projection_bias<false><<<blocks(n), threads, 0, stream>>>(out, bias_param.tensor.x, n, out_dim);
        }
        if (has_lora(lora_bit)) {
            const auto& lora_a = params.at(p_cursor++);
            const auto& lora_b = params.at(p_cursor++);
            if (lora_enabled) {
                if (m >= 1 && m <= 16 && rank >= 1 && rank <= 64) {
                    launch_lora_small_m(
                        in, lora_a.tensor.x, lora_b.tensor.x, kv_lora.p, out,
                        m, in_dim, out_dim, rank, lora_scale, stream);
                } else {
                    gemm(true, false, rank, m, in_dim, lora_a.tensor.x, const_cast<float*>(in), kv_lora.p);
                    gemm(true, false, out_dim, m, rank, lora_b.tensor.x, kv_lora.p, out, true, 1, lora_scale);
                }
            }
        }
    }

    void stage_kv_inputs(const int* ids, int m) {
        const auto& embed_param = params.at(0);
        int n = m * h;
        if (embed_param.tensor.host_table) {
            std::ifstream file;
            if (stream_table) {
                require(!table_path.empty() && std::filesystem::last_write_time(table_path) == table_time,
                        "Embedding shard changed during inference");
                file.open(table_path, std::ios::binary);
                require(bool(file), "Cannot reopen embedding shard");
            }
            for (int i = 0; i < m; ++i) {
                uint16_t* dst = embedding_rows + size_t(i) * h;
                int token = ids[i];
                if (stream_table) read_rows(file, dst, token, size_t(h) * sizeof(BF));
                else std::memcpy(dst, host_table.data() + size_t(token) * h, size_t(h) * sizeof(BF));
            }
            check(cudaMemcpyAsync(kv_in16.p, embedding_rows, size_t(n) * sizeof(BF),
                                  cudaMemcpyHostToDevice, stream));
        } else {
            check(cudaMemcpyAsync(tokens.p, ids, size_t(m) * sizeof(int), cudaMemcpyHostToDevice, stream));
        }
    }

    void set_tap_layers(const int* ids, int count) {
        require(count >= 0 && count <= 16, "Invalid tap layer count");
        tap_layers.clear();
        for (int i = 0; i < count; ++i) {
            require(ids && ids[i] >= 0 && ids[i] < depth, "Invalid tap layer index");
            tap_layers.push_back(ids[i]);
        }
        tap_last_rows = 0;
        tap_row_offset = 0;
        invalidate_decode_graph();
        decode_warmed = false;
    }

    void ensure_tap_buffer(int rows_needed, bool preserve = true) {
        if (tap_layers.empty()) return;
        const size_t row_width = tap_layers.size() * size_t(h);
        const int target_rows = std::max(rows_needed, 128);
        size_t need = size_t(target_rows) * row_width;
        if (tap_buf.capacity < need) {
            invalidate_decode_graph();
            decode_warmed = false;
            if (preserve && tap_buf.p && tap_last_rows > 0) {
                Buffer<BF> grown;
                grown.reserve(need);
                size_t keep_bytes = size_t(tap_last_rows) * row_width * sizeof(BF);
                check(cudaMemcpyAsync(grown.p, tap_buf.p, keep_bytes, cudaMemcpyDeviceToDevice, stream));
                check(cudaStreamSynchronize(stream));
                tap_buf = std::move(grown);
            } else {
                tap_buf.reserve(need);
            }
        }
    }

    void embed_tokens_into(const int* ids, int m, float* dst_mh) {
        require(ids && dst_mh && m >= 1 && m <= kMaxVerifyTokens, "Invalid embed_tokens_into args");
        for (int i = 0; i < m; ++i)
            require(ids[i] >= 0 && ids[i] < vocab, "Invalid token id");
        ensure_kv_buffers(std::max(m, 1), std::max(m, 1));
        stage_kv_inputs(ids, m);
        const auto& embed_param = params.at(0);
        int n = m * h;
        if (embed_param.tensor.host_table) {
            gather_bf16<<<blocks(n), threads, 0, stream>>>(nullptr, kv_in16.p, dst_mh, n, h);
        } else if (embed_param.tensor.codes) {
            gather_nf4<<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.codes, embed_param.tensor.absmax, dst_mh, n, h);
        } else if (embed_param.tensor.low) {
            gather_bf16<<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.low, dst_mh, n, h);
        } else {
            embed<false><<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.x, dst_mh, n, h);
        }
    }

    void embed_tokens_batch(const int* ids, int m, float* dst_mh) {
        require(ids && dst_mh && m >= 1 && m <= 65536, "Invalid embed_tokens_batch args");
        for (int i = 0; i < m; ++i)
            require(ids[i] >= 0 && ids[i] < vocab, "Invalid token id");
        const auto& embed_param = params.at(0);
        const int chunk_cap = embed_param.tensor.host_table
            ? std::min(m, 256)
            : std::max(1, std::min(m, int(tokens.capacity)));
        if (embed_param.tensor.host_table) {
            ensure_kv_buffers(chunk_cap, 1);
            std::ifstream file;
            if (stream_table) {
                require(!table_path.empty() && std::filesystem::last_write_time(table_path) == table_time,
                        "Embedding shard changed during draft training");
                file.open(table_path, std::ios::binary);
                require(bool(file), "Cannot reopen embedding shard");
            }
            for (int off = 0; off < m; off += chunk_cap) {
                int c = std::min(chunk_cap, m - off);
                for (int i = 0; i < c; ++i) {
                    uint16_t* dst = embedding_rows + size_t(i) * h;
                    int token = ids[off + i];
                    if (stream_table) read_rows(file, dst, token, size_t(h) * sizeof(BF));
                    else std::memcpy(dst, host_table.data() + size_t(token) * h, size_t(h) * sizeof(BF));
                }
                int n = c * h;
                check(cudaMemcpyAsync(kv_in16.p, embedding_rows, size_t(n) * sizeof(BF),
                                      cudaMemcpyHostToDevice, stream));
                gather_bf16<<<blocks(n), threads, 0, stream>>>(
                    nullptr, kv_in16.p, dst_mh + size_t(off) * h, n, h);
                check(cudaStreamSynchronize(stream));
            }
            return;
        }
        for (int off = 0; off < m; off += chunk_cap) {
            int c = std::min(chunk_cap, m - off);
            int n = c * h;
            check(cudaMemcpyAsync(tokens.p, ids + off, size_t(c) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            float* out_ptr = dst_mh + size_t(off) * h;
            if (embed_param.tensor.codes) {
                gather_nf4<<<blocks(n), threads, 0, stream>>>(
                    tokens.p, embed_param.tensor.codes, embed_param.tensor.absmax, out_ptr, n, h);
            } else if (embed_param.tensor.low) {
                gather_bf16<<<blocks(n), threads, 0, stream>>>(
                    tokens.p, embed_param.tensor.low, out_ptr, n, h);
            } else {
                embed<false><<<blocks(n), threads, 0, stream>>>(
                    tokens.p, embed_param.tensor.x, out_ptr, n, h);
            }
        }
    }

    void lm_head_fwd_chunked(const float* in_f32, int m, float* out_logits, Buffer<BF>& tmp_in16) {
        require(in_f32 && out_logits && m >= 1, "Invalid lm_head_fwd_chunked args");
        const auto& head_param = params.at(tied_head ? 0 : params.size() - 1);
        const auto w = head_param.tensor;
        if (!bf16) {
            gemm(true, false, vocab, m, h, w.x, const_cast<float*>(in_f32), out_logits);
            return;
        }
        tmp_in16.reserve(size_t(m) * h);
        BF* in16 = cast(in_f32, tmp_in16.p, m * h);
        if (w.low) {
            mixed_impl(true, false, vocab, m, h, w.low, in16, out_logits);
            return;
        }
        require(w.codes != nullptr, "Missing lm_head weights");
        int vc = (size_t(vocab) * h <= weight16.capacity)
            ? vocab
            : int((weight16.capacity / size_t(h)) & ~size_t(63));
        require(vc > 0, "weight16 too small for NF4 lm_head chunk");
        const float one = 1.f, zero = 0.f;
        for (int v0 = 0; v0 < vocab; v0 += vc) {
            int cur = std::min(vc, vocab - v0);
            if (w.marlin) {
                require((v0 % 8) == 0 && (cur % 8) == 0 && (h % 128) == 0,
                        "Unaligned Marlin lm_head chunk");
                nf4::expand_marlin<<<dim3(h >> 7, cur >> 3), 32, 0, stream>>>(
                    reinterpret_cast<const uint4*>(w.codes) + size_t(v0 >> 3) * (h >> 7) * 32,
                    w.absmax + size_t(v0) * (h >> 6),
                    reinterpret_cast<__nv_bfloat162*>(weight16.p), cur, h);
            } else {
                size_t elem_off = size_t(v0) * h;
                size_t elem_n = size_t(cur) * h;
                require((elem_off % 64) == 0 && (elem_n % 64) == 0, "Unaligned NF4 lm_head chunk");
                nf4::expand<<<blocks(int(elem_n / 8)), threads, 0, stream>>>(
                    reinterpret_cast<const unsigned*>(w.codes) + elem_off / 8,
                    w.absmax + elem_off / 64,
                    reinterpret_cast<uint4*>(weight16.p), int(elem_n / 8));
            }
            check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cur, m, h, &one,
                                    weight16.p, CUDA_R_16BF, h, in16, CUDA_R_16BF, h,
                                    &zero, out_logits + v0, CUDA_R_32F, vocab,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                       "lm_head_fwd_chunked", cur, m, h);
        }
    }

    void lm_head_bwd_chunked(const float* dlogits_f32, int m, float* dx_f32, Buffer<BF>& tmp_dy16) {
        require(dlogits_f32 && dx_f32 && m >= 1, "Invalid lm_head_bwd_chunked args");
        const auto& head_param = params.at(tied_head ? 0 : params.size() - 1);
        const auto w = head_param.tensor;
        if (!bf16) {
            gemm(false, false, h, m, vocab, w.x, const_cast<float*>(dlogits_f32), dx_f32);
            return;
        }
        tmp_dy16.reserve(size_t(m) * vocab);
        BF* dy16_ptr = cast(dlogits_f32, tmp_dy16.p, m * vocab);
        if (w.low) {
            mixed_impl(false, false, h, m, vocab, w.low, dy16_ptr, dx_f32);
            return;
        }
        require(w.codes != nullptr, "Missing lm_head weights");
        int vc = (size_t(vocab) * h <= weight16.capacity)
            ? vocab
            : int((weight16.capacity / size_t(h)) & ~size_t(63));
        require(vc > 0, "weight16 too small for NF4 lm_head chunk");
        const float one = 1.f;
        for (int v0 = 0; v0 < vocab; v0 += vc) {
            int cur = std::min(vc, vocab - v0);
            if (w.marlin) {
                require((v0 % 8) == 0 && (cur % 8) == 0 && (h % 128) == 0,
                        "Unaligned Marlin lm_head chunk");
                nf4::expand_marlin<<<dim3(h >> 7, cur >> 3), 32, 0, stream>>>(
                    reinterpret_cast<const uint4*>(w.codes) + size_t(v0 >> 3) * (h >> 7) * 32,
                    w.absmax + size_t(v0) * (h >> 6),
                    reinterpret_cast<__nv_bfloat162*>(weight16.p), cur, h);
            } else {
                size_t elem_off = size_t(v0) * h;
                size_t elem_n = size_t(cur) * h;
                require((elem_off % 64) == 0 && (elem_n % 64) == 0, "Unaligned NF4 lm_head chunk");
                nf4::expand<<<blocks(int(elem_n / 8)), threads, 0, stream>>>(
                    reinterpret_cast<const unsigned*>(w.codes) + elem_off / 8,
                    w.absmax + elem_off / 64,
                    reinterpret_cast<uint4*>(weight16.p), int(elem_n / 8));
            }
            const float beta = (v0 == 0) ? 0.f : 1.f;
            check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, h, m, cur, &one,
                                    weight16.p, CUDA_R_16BF, h, dy16_ptr + v0, CUDA_R_16BF, vocab,
                                    &beta, dx_f32, CUDA_R_32F, h,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                       "lm_head_bwd_chunked", h, m, cur);
        }
    }

    void project_lm_head(const float* hidden_f32, int m, float* out_logits) {
        require(hidden_f32 && out_logits && m >= 1 && m <= kMaxVerifyTokens, "Invalid project_lm_head args");
        ensure_kv_buffers(std::max(m, 1), std::max(m, 1));
        if (four_bit && m >= 2 && m <= kMaxVerifyTokens) ensure_marlin_weights();
        const auto& head_param = params.at(tied_head ? 0 : params.size() - 1);
        infer_linear(hidden_f32, m, h, vocab, head_param, out_logits);
    }

    void launch_kv_compute(int m, int kv_pos, const int* kv_pos_ptr, int emit_logits_mode,
                           const int* tap_offset_ptr = nullptr,
                           const float* embed_override_dev = nullptr) {
        const auto& embed_param = params.at(0);
        int n = m * h;
        if (embed_override_dev) {
            check(cudaMemcpyAsync(kv_x.p, embed_override_dev, size_t(n) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        } else {
            if (embed_param.tensor.host_table) {
                gather_bf16<<<blocks(n), threads, 0, stream>>>(nullptr, kv_in16.p, kv_x.p, n, h);
            } else if (embed_param.tensor.codes) {
                gather_nf4<<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.codes, embed_param.tensor.absmax, kv_x.p, n, h);
            } else if (embed_param.tensor.low) {
                gather_bf16<<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.low, kv_x.p, n, h);
            } else {
                embed<false><<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.x, kv_x.p, n, h);
            }
            if (embed_scale != 1.f) {
                scale_inplace<<<blocks(n), threads, 0, stream>>>(kv_x.p, embed_scale, n);
            }
        }

        int p_cursor = 1;
        size_t layer_stride = size_t(kv) * time * d;
        size_t smem_bytes = size_t(16 + 8 * d) * sizeof(float);
        {
            const auto& first_norm = params.at(p_cursor++);
            rms<false><<<m, threads, 0, stream>>>(kv_x.p, first_norm.tensor.x, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
        }
        for (int layer = 0; layer < depth; ++layer) {
            enter_layer(layer, +1);
            const bool is_sliding_layer = (layer < int(layer_is_sliding.size())) && (layer_is_sliding[layer] != 0);
            const int active_window = is_sliding_layer ? sliding_window : 0;
            const float* active_rope = (is_sliding_layer && local_rope.p) ? local_rope.p : rope.p;

            infer_project(kv_norm.p, m, h, q_dim, 0, qkv_bias, kv_q.p, p_cursor);
            float* q_src = kv_q.p;
            if (qk_norm) {
                const auto& q_norm_param = params.at(p_cursor++);
                int q_count = m * heads;
                rms_head<false><<<blocks(q_count * 32), threads, 0, stream>>>(kv_q.p, q_norm_param.tensor.x, kv_q.p, nullptr, nullptr, nullptr, q_count, d, eps, rms_unit_off);
            }
            infer_project(kv_norm.p, m, h, kv * d, 1, qkv_bias, kv_k_tmp.p, p_cursor);
            if (qk_norm) {
                const auto& k_norm_param = params.at(p_cursor++);
                int k_count = m * kv;
                rms_head<false><<<blocks(k_count * 32), threads, 0, stream>>>(kv_k_tmp.p, k_norm_param.tensor.x, kv_k_tmp.p, nullptr, nullptr, nullptr, k_count, d, eps, rms_unit_off);
            }
            infer_project(kv_norm.p, m, h, kv * d, 2, qkv_bias, kv_v_tmp.p, p_cursor);

            kv_rotate_q<<<blocks(m * heads * d), threads, 0, stream>>>(q_src, kv_q_rot.p, active_rope, m, kv_pos, heads, d, kv_pos_ptr, rotary_dim_override);
            if (paged_kv) {
                if (kv_quant == 1) {
                    const int total_warps = m * kv * (d >> 5);
                    kv_write_kv_paged_q8<<<(total_warps + 3) / 4, 128, 0, stream>>>(
                        kv_k_tmp.p, kv_v_tmp.p, paged_k8.p, paged_k8_scale.p, paged_v8.p, paged_v8_scale.p,
                        page_table_dev.p, active_rope, m, kv_pos, layer, depth, kv, page_size, d, kv_pos_ptr, rotary_dim_override);
                    kv_attention_paged_q8<<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, paged_k8.p, paged_k8_scale.p, paged_v8.p, paged_v8_scale.p,
                        page_table_dev.p, kv_q.p, m, kv_pos, layer, depth, heads, kv, page_size, d, kv_pos_ptr, active_window);
                } else if (bf16) {
                    kv_write_kv_paged<BF><<<blocks(m * kv * d), threads, 0, stream>>>(
                        kv_k_tmp.p, kv_v_tmp.p, paged_k16.p, paged_v16.p,
                        page_table_dev.p, active_rope, m, kv_pos, layer, depth, kv, page_size, d, kv_pos_ptr, rotary_dim_override);
                    kv_attention_paged<BF><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, paged_k16.p, paged_v16.p,
                        page_table_dev.p, kv_q.p, m, kv_pos, layer, depth, heads, kv, page_size, d, kv_pos_ptr, active_window);
                } else {
                    kv_write_kv_paged<float><<<blocks(m * kv * d), threads, 0, stream>>>(
                        kv_k_tmp.p, kv_v_tmp.p, paged_k32.p, paged_v32.p,
                        page_table_dev.p, active_rope, m, kv_pos, layer, depth, kv, page_size, d, kv_pos_ptr, rotary_dim_override);
                    kv_attention_paged<float><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, paged_k32.p, paged_v32.p,
                        page_table_dev.p, kv_q.p, m, kv_pos, layer, depth, heads, kv, page_size, d, kv_pos_ptr, active_window);
                }
            } else if (kv_quant == 1) {
                const size_t scale_layer_stride = size_t(kv) * time * (d >> 5);
                int8_t* k_layer = kv_k8.p + size_t(layer) * layer_stride;
                int8_t* v_layer = kv_v8.p + size_t(layer) * layer_stride;
                BF* ks_layer = kv_k8_scale.p + size_t(layer) * scale_layer_stride;
                BF* vs_layer = kv_v8_scale.p + size_t(layer) * scale_layer_stride;
                const int total_warps = m * kv * (d >> 5);
                kv_write_kv_q8<<<(total_warps + 3) / 4, 128, 0, stream>>>(
                    kv_k_tmp.p, kv_v_tmp.p, k_layer, ks_layer, v_layer, vs_layer,
                    active_rope, m, kv_pos, time, kv, d, kv_pos_ptr, rotary_dim_override);
                if (is_causal) {
                    kv_attention_q8<true><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, ks_layer, v_layer, vs_layer,
                        kv_q.p, m, kv_pos, time, heads, kv, d, kv_pos_ptr, active_window);
                } else {
                    kv_attention_q8<false><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, ks_layer, v_layer, vs_layer,
                        kv_q.p, m, kv_pos, time, heads, kv, d, kv_pos_ptr, active_window);
                }
            } else if (bf16) {
                BF* k_layer = kv_k16.p + size_t(layer) * layer_stride;
                BF* v_layer = kv_v16.p + size_t(layer) * layer_stride;
                kv_write_kv<BF><<<blocks(m * kv * d), threads, 0, stream>>>(
                    kv_k_tmp.p, kv_v_tmp.p, k_layer, v_layer, active_rope, m, kv_pos, time, kv, d, kv_pos_ptr, rotary_dim_override);
                if (is_causal) {
                    kv_attention<BF, true><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, m, kv_pos, time, heads, kv, d, kv_pos_ptr, active_window);
                } else {
                    kv_attention<BF, false><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, m, kv_pos, time, heads, kv, d, kv_pos_ptr, active_window);
                }
            } else {
                float* k_layer = kv_k32.p + size_t(layer) * layer_stride;
                float* v_layer = kv_v32.p + size_t(layer) * layer_stride;
                kv_write_kv<float><<<blocks(m * kv * d), threads, 0, stream>>>(
                    kv_k_tmp.p, kv_v_tmp.p, k_layer, v_layer, active_rope, m, kv_pos, time, kv, d, kv_pos_ptr, rotary_dim_override);
                if (is_causal) {
                    kv_attention<float, true><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, m, kv_pos, time, heads, kv, d, kv_pos_ptr, active_window);
                } else {
                    kv_attention<float, false><<<dim3(m, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, m, kv_pos, time, heads, kv, d, kv_pos_ptr, active_window);
                }
            }
            infer_project(kv_q.p, m, q_dim, h, 3, false, kv_norm.p, p_cursor);
            const auto& post_norm = params.at(p_cursor++);
            if (has_gemma_post_norms && gemma_pre_ffn_norm[layer] && gemma_pre_ffn_norm[layer]->p) {
                add_rms_normed_inplace<<<m, threads, 0, stream>>>(kv_x.p, kv_norm.p, post_norm.tensor.x, h, eps, rms_unit_off);
                rms<false><<<m, threads, 0, stream>>>(kv_x.p, gemma_pre_ffn_norm[layer]->p, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
            } else {
                add_rms<<<m, threads, 0, stream>>>(kv_x.p, kv_norm.p, post_norm.tensor.x, kv_norm.p, h, eps, rms_unit_off);
            }

            const auto& gate_param = params.at(p_cursor);
            const int up_cursor = p_cursor + (has_lora(4) ? 3 : 1);
            const auto& up_param = params.at(up_cursor);
            const bool can_fuse_mlp = (mlp_act == 0) && (m >= 2 && m <= kMaxVerifyTokens)
                && gate_param.tensor.codes && gate_param.tensor.marlin
                && up_param.tensor.codes && up_param.tensor.marlin
                && (!lora_enabled || (!has_lora(4) && !has_lora(5)));
            if (can_fuse_mlp) {
                nf4::launch_gemm_marlin_gate_up_swiglu(
                    reinterpret_cast<const unsigned*>(gate_param.tensor.codes), gate_param.tensor.absmax,
                    reinterpret_cast<const unsigned*>(up_param.tensor.codes), up_param.tensor.absmax,
                    kv_norm.p, kv_gate.p, m, ff, h, stream);
                p_cursor = up_cursor + (has_lora(5) ? 3 : 1);
            } else {
                infer_project(kv_norm.p, m, h, ff, 4, false, kv_gate.p, p_cursor);
                infer_project(kv_norm.p, m, h, ff, 5, false, kv_up.p, p_cursor);
                int mlp_n = m * ff;
                if (mlp_act == 1)
                    geglu<false><<<blocks(mlp_n), threads, 0, stream>>>(kv_gate.p, kv_up.p, kv_gate.p, nullptr, nullptr, nullptr, mlp_n);
                else
                    swiglu<false><<<blocks(mlp_n), threads, 0, stream>>>(kv_gate.p, kv_up.p, kv_gate.p, nullptr, nullptr, nullptr, mlp_n);
            }
            infer_project(kv_gate.p, m, ff, h, 6, false, kv_norm.p, p_cursor);
            if (has_gemma_post_norms && gemma_post_ffn_norm[layer] && gemma_post_ffn_norm[layer]->p) {
                add_rms_normed_inplace<<<m, threads, 0, stream>>>(kv_x.p, kv_norm.p, gemma_post_ffn_norm[layer]->p, h, eps, rms_unit_off);
                if (layer + 1 < depth) {
                    const auto& next_in_norm = params.at(p_cursor++);
                    rms<false><<<m, threads, 0, stream>>>(kv_x.p, next_in_norm.tensor.x, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
                } else if (emit_logits_mode == 2 || emit_logits_mode == 3) {
                    const auto& final_norm = params.at(p_cursor);
                    rms<false><<<m, threads, 0, stream>>>(kv_x.p, final_norm.tensor.x, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
                }
            } else if (layer + 1 < depth) {
                const auto& next_in_norm = params.at(p_cursor++);
                add_rms<<<m, threads, 0, stream>>>(kv_x.p, kv_norm.p, next_in_norm.tensor.x, kv_norm.p, h, eps, rms_unit_off);
            } else if (emit_logits_mode == 2 || emit_logits_mode == 3) {
                const auto& final_norm = params.at(p_cursor);
                add_rms<<<m, threads, 0, stream>>>(kv_x.p, kv_norm.p, final_norm.tensor.x, kv_norm.p, h, eps, rms_unit_off);
            } else {
                add<<<blocks(n), threads, 0, stream>>>(kv_x.p, kv_norm.p, kv_x.p, n);
            }
            if (!tap_layers.empty()) {
                const int num_tap = int(tap_layers.size());
                for (int slot = 0; slot < num_tap; ++slot) {
                    if (tap_layers[slot] == layer) {
                        tap_copy_bf16<<<blocks(n), threads, 0, stream>>>(
                            kv_x.p, tap_buf.p, m, h, tap_row_offset, slot, num_tap, tap_offset_ptr);
                    }
                }
            }
        }
        const auto& final_norm = params.at(p_cursor++);
        const auto& head_param = tied_head ? params.at(0) : params.at(p_cursor++);
        require(p_cursor == int(params.size()), "KV parameter cursor mismatch");
        if (emit_logits_mode == 1) {
            const float* last_hidden = kv_x.p + size_t(m - 1) * h;
            rms<false><<<1, threads, 0, stream>>>(last_hidden, final_norm.tensor.x, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
            infer_linear(kv_norm.p, 1, h, vocab, head_param, kv_logits.p);
        } else if (emit_logits_mode == 2) {
            infer_linear(kv_norm.p, m, h, vocab, head_param, kv_logits.p);
        }
    }

    void hidden_state(const int* input, int count, float* out_hidden) {
        require(batch == 1 && input && out_hidden && count > 0 && count <= time,
                "Invalid hidden_state args");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        ensure_kv_buffers(count);
        stage_kv_inputs(input, count);
        launch_kv_compute(count, 0, nullptr, 3);
        check(cudaMemcpyAsync(out_hidden, kv_norm.p, size_t(count) * h * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        kv_len = 0;
    }

    void prefill_embeds(const float* host_embeds, int count, float* out_logits) {
        require(batch == 1 && host_embeds && out_logits && count > 0 && count <= time,
                "Invalid prefill_embeds args");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        ensure_kv_buffers(count);
        Buffer<float> emb_dev;
        emb_dev.reserve(size_t(count) * h);
        check(cudaMemcpyAsync(emb_dev.p, host_embeds, size_t(count) * h * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
        kv_len = 0;
        launch_kv_compute(count, 0, nullptr, 1, nullptr, emb_dev.p);
        check(cudaMemcpyAsync(kv_logits_host, kv_logits.p, size_t(vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        kv_len = count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, kv_logits_host, size_t(vocab) * sizeof(float));
    }

    void prefill_stage(const int* input_ids, const float* host_in_x, int count, int kv_offset,
                       int layer_start, int layer_end, float* host_out_x, float* host_out_logits) {
        require(batch == 1 && count > 0 && count <= time, "Invalid prefill_stage count");
        require(layer_start >= 0 && layer_end >= layer_start && layer_end <= depth,
                "Invalid prefill_stage layer range");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        ensure_kv_buffers(count);
        const int n = count * h;
        const size_t layer_stride = size_t(kv) * time * d;
        const size_t smem_bytes = size_t(16 + 8 * d) * sizeof(float);
        int p_cursor = 1;
        if (layer_start == 0) {
            if (host_in_x) {
                check(cudaMemcpyAsync(kv_x.p, host_in_x, size_t(n) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
            } else {
                require(input_ids != nullptr, "stage 0 requires input_ids or host_in_x");
                stage_kv_inputs(input_ids, count);
                const auto& embed_param = params.at(0);
                if (embed_param.tensor.host_table) {
                    gather_bf16<<<blocks(n), threads, 0, stream>>>(nullptr, kv_in16.p, kv_x.p, n, h);
                } else if (embed_param.tensor.codes) {
                    gather_nf4<<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.codes, embed_param.tensor.absmax, kv_x.p, n, h);
                } else if (embed_param.tensor.low) {
                    gather_bf16<<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.low, kv_x.p, n, h);
                } else {
                    embed<false><<<blocks(n), threads, 0, stream>>>(tokens.p, embed_param.tensor.x, kv_x.p, n, h);
                }
                if (embed_scale != 1.f) {
                    scale_inplace<<<blocks(n), threads, 0, stream>>>(kv_x.p, embed_scale, n);
                }
            }
        } else {
            require(host_in_x != nullptr, "stage > 0 requires host_in_x");
            check(cudaMemcpyAsync(kv_x.p, host_in_x, size_t(n) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
        }

        // Advance cursor across layers [0..depth), executing only [layer_start..layer_end).
        for (int layer = 0; layer < depth; ++layer) {
            const int in_norm_idx = p_cursor++;
            const bool active = (layer >= layer_start && layer < layer_end);
            if (!active) {
                // Skip q, q_norm?, k, k_norm?, v, o, post_norm, gate, up, down
                p_cursor += (has_lora(0) ? 3 : 1) + (qkv_bias ? 1 : 0) + (qk_norm ? 1 : 0);
                p_cursor += (has_lora(1) ? 3 : 1) + (qkv_bias ? 1 : 0) + (qk_norm ? 1 : 0);
                p_cursor += (has_lora(2) ? 3 : 1) + (qkv_bias ? 1 : 0);
                p_cursor += (has_lora(3) ? 3 : 1);
                p_cursor += 1;
                p_cursor += (has_lora(4) ? 3 : 1);
                p_cursor += (has_lora(5) ? 3 : 1);
                p_cursor += (has_lora(6) ? 3 : 1);
                continue;
            }
            enter_layer(layer, +1);
            rms<false><<<count, threads, 0, stream>>>(kv_x.p, params.at(in_norm_idx).tensor.x, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
            const bool is_sliding_layer = (layer < int(layer_is_sliding.size())) && (layer_is_sliding[layer] != 0);
            const int active_window = is_sliding_layer ? sliding_window : 0;
            const float* active_rope = (is_sliding_layer && local_rope.p) ? local_rope.p : rope.p;

            infer_project(kv_norm.p, count, h, q_dim, 0, qkv_bias, kv_q.p, p_cursor);
            if (qk_norm) {
                const auto& q_norm_param = params.at(p_cursor++);
                rms_head<false><<<blocks(count * heads * 32), threads, 0, stream>>>(kv_q.p, q_norm_param.tensor.x, kv_q.p, nullptr, nullptr, nullptr, count * heads, d, eps, rms_unit_off);
            }
            infer_project(kv_norm.p, count, h, kv * d, 1, qkv_bias, kv_k_tmp.p, p_cursor);
            if (qk_norm) {
                const auto& k_norm_param = params.at(p_cursor++);
                rms_head<false><<<blocks(count * kv * 32), threads, 0, stream>>>(kv_k_tmp.p, k_norm_param.tensor.x, kv_k_tmp.p, nullptr, nullptr, nullptr, count * kv, d, eps, rms_unit_off);
            }
            infer_project(kv_norm.p, count, h, kv * d, 2, qkv_bias, kv_v_tmp.p, p_cursor);
            kv_rotate_q<<<blocks(count * heads * d), threads, 0, stream>>>(kv_q.p, kv_q_rot.p, active_rope, count, kv_offset, heads, d, nullptr, rotary_dim_override);
            if (bf16) {
                BF* k_layer = kv_k16.p + size_t(layer) * layer_stride;
                BF* v_layer = kv_v16.p + size_t(layer) * layer_stride;
                kv_write_kv<BF><<<blocks(count * kv * d), threads, 0, stream>>>(
                    kv_k_tmp.p, kv_v_tmp.p, k_layer, v_layer, active_rope, count, kv_offset, time, kv, d, nullptr, rotary_dim_override);
                if (is_causal) {
                    kv_attention<BF, true><<<dim3(count, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, count, kv_offset, time, heads, kv, d, nullptr, active_window);
                } else {
                    kv_attention<BF, false><<<dim3(count, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, count, kv_offset, time, heads, kv, d, nullptr, active_window);
                }
            } else {
                float* k_layer = kv_k32.p + size_t(layer) * layer_stride;
                float* v_layer = kv_v32.p + size_t(layer) * layer_stride;
                kv_write_kv<float><<<blocks(count * kv * d), threads, 0, stream>>>(
                    kv_k_tmp.p, kv_v_tmp.p, k_layer, v_layer, active_rope, count, kv_offset, time, kv, d, nullptr, rotary_dim_override);
                if (is_causal) {
                    kv_attention<float, true><<<dim3(count, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, count, kv_offset, time, heads, kv, d, nullptr, active_window);
                } else {
                    kv_attention<float, false><<<dim3(count, heads), threads, smem_bytes, stream>>>(
                        kv_q_rot.p, k_layer, v_layer, kv_q.p, count, kv_offset, time, heads, kv, d, nullptr, active_window);
                }
            }
            infer_project(kv_q.p, count, q_dim, h, 3, false, kv_norm.p, p_cursor);
            const auto& post_norm = params.at(p_cursor++);
            if (has_gemma_post_norms && gemma_pre_ffn_norm[layer] && gemma_pre_ffn_norm[layer]->p) {
                add_rms_normed_inplace<<<count, threads, 0, stream>>>(kv_x.p, kv_norm.p, post_norm.tensor.x, h, eps, rms_unit_off);
                rms<false><<<count, threads, 0, stream>>>(kv_x.p, gemma_pre_ffn_norm[layer]->p, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
            } else {
                add_rms<<<count, threads, 0, stream>>>(kv_x.p, kv_norm.p, post_norm.tensor.x, kv_norm.p, h, eps, rms_unit_off);
            }
            infer_project(kv_norm.p, count, h, ff, 4, false, kv_gate.p, p_cursor);
            infer_project(kv_norm.p, count, h, ff, 5, false, kv_up.p, p_cursor);
            if (mlp_act == 1) {
                geglu<false><<<blocks(count * ff), threads, 0, stream>>>(kv_gate.p, kv_up.p, kv_gate.p, nullptr, nullptr, nullptr, count * ff);
            } else {
                swiglu<false><<<blocks(count * ff), threads, 0, stream>>>(kv_gate.p, kv_up.p, kv_gate.p, nullptr, nullptr, nullptr, count * ff);
            }
            infer_project(kv_gate.p, count, ff, h, 6, false, kv_norm.p, p_cursor);
            if (has_gemma_post_norms && gemma_post_ffn_norm[layer] && gemma_post_ffn_norm[layer]->p) {
                add_rms_normed_inplace<<<count, threads, 0, stream>>>(kv_x.p, kv_norm.p, gemma_post_ffn_norm[layer]->p, h, eps, rms_unit_off);
            } else {
                add<<<blocks(n), threads, 0, stream>>>(kv_x.p, kv_norm.p, kv_x.p, n);
            }
        }
        const auto& final_norm = params.at(p_cursor++);
        const auto& head_param = tied_head ? params.at(0) : params.at(p_cursor++);
        if (host_out_x) {
            check(cudaMemcpyAsync(host_out_x, kv_x.p, size_t(n) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        }
        if (layer_end == depth && host_out_logits) {
            const float* last_hidden = kv_x.p + size_t(count - 1) * h;
            rms<false><<<1, threads, 0, stream>>>(last_hidden, final_norm.tensor.x, kv_norm.p, nullptr, nullptr, nullptr, h, eps, rms_unit_off);
            infer_linear(kv_norm.p, 1, h, vocab, head_param, kv_logits.p);
            check(cudaMemcpyAsync(host_out_logits, kv_logits.p, size_t(vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        }
        kv_len = kv_offset + count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void prefill(const int* input, int count, float* out_logits) {
        require(batch == 1, "KV-cache generation requires batch=1");
        require(input && out_logits && count > 0 && count <= time, "Invalid prefill input or length");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        for (int i = 0; i < count; ++i)
            require(input[i] >= 0 && input[i] < vocab, "Invalid token id");
        const int chunk_cap = std::min(time, 256);
        ensure_kv_buffers(chunk_cap);
        ensure_tap_buffer(count, false);
        kv_len = 0;
        for (int pos = 0; pos < count; pos += chunk_cap) {
            int m = std::min(chunk_cap, count - pos);
            bool last = (pos + m) == count;
            tap_row_offset = pos;
            stage_kv_inputs(input + pos, m);
            launch_kv_compute(m, pos, nullptr, last ? 1 : 0);
        }
        tap_row_offset = 0;
        tap_last_rows = count;
        check(cudaMemcpyAsync(kv_logits_host, kv_logits.p, size_t(vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        kv_len = count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, kv_logits_host, size_t(vocab) * sizeof(float));
    }

    void prefill_append(const int* input, int count, float* out_logits) {
        require(batch == 1, "KV-cache generation requires batch=1");
        require(input && out_logits && count > 0 && kv_len + count <= time,
                "Invalid prefill_append input or length exceeds context");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        for (int i = 0; i < count; ++i)
            require(input[i] >= 0 && input[i] < vocab, "Invalid token id");
        const int base_pos = kv_len;
        const int chunk_cap = std::min(time, 256);
        ensure_kv_buffers(chunk_cap);
        ensure_tap_buffer(count, false);
        for (int pos = 0; pos < count; pos += chunk_cap) {
            int m = std::min(chunk_cap, count - pos);
            bool last = (pos + m) == count;
            tap_row_offset = pos;
            stage_kv_inputs(input + pos, m);
            launch_kv_compute(m, base_pos + pos, nullptr, last ? 1 : 0, nullptr);
        }
        tap_row_offset = 0;
        tap_last_rows = count;
        check(cudaMemcpyAsync(kv_logits_host, kv_logits.p, size_t(vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        kv_len = base_pos + count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, kv_logits_host, size_t(vocab) * sizeof(float));
    }

    void decode_step(int token_id, float* out_logits) {
        decode_step_ex(token_id, false, out_logits);
    }

    void decode_step_ex(int token_id, bool append_tap, float* out_logits) {
        require(batch == 1, "KV-cache generation requires batch=1");
        require(out_logits && kv_len > 0 && kv_len < time, "Call prefill first and stay within context length");
        require(token_id >= 0 && token_id < vocab, "Invalid token id");
        if (decode_graph && decode_graph_lora != lora_enabled) invalidate_decode_graph();
        if (!tap_layers.empty()) {
            const int row_off = append_tap ? tap_last_rows : 0;
            ensure_tap_buffer(row_off + 1);
            check(cudaMemcpyAsync(tap_row_offset_dev.p, &row_off, sizeof(int), cudaMemcpyHostToDevice, stream));
            tap_last_rows = row_off + 1;
        }
        stage_kv_inputs(&token_id, 1);
        check(cudaMemcpyAsync(kv_pos_dev.p, &kv_len, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (decode_graph_enabled) {
            if (decode_graph) {
                check(cudaGraphLaunch(decode_graph, stream));
            } else if (!decode_warmed) {
                launch_kv_compute(1, 0, kv_pos_dev.p, 1, tap_row_offset_dev.p);
                decode_warmed = true;
            } else {
                cudaGraph_t recorded = nullptr;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                try {
                    launch_kv_compute(1, 0, kv_pos_dev.p, 1, tap_row_offset_dev.p);
                } catch (...) {
                    cudaStreamEndCapture(stream, &recorded);
                    if (recorded) cudaGraphDestroy(recorded);
                    throw;
                }
                check(cudaStreamEndCapture(stream, &recorded));
                auto status = cudaGraphInstantiate(&decode_graph, recorded, 0);
                cudaGraphDestroy(recorded);
                check(status);
                decode_graph_lora = lora_enabled;
                check(cudaGraphLaunch(decode_graph, stream));
            }
        } else {
            launch_kv_compute(1, 0, kv_pos_dev.p, 1, tap_row_offset_dev.p);
        }
        check(cudaMemcpyAsync(kv_logits_host, kv_logits.p, size_t(vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ++kv_len;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, kv_logits_host, size_t(vocab) * sizeof(float));
    }

    void verify_step(const int* ids, int count, float* out_logits) {
        require(batch == 1, "KV-cache generation requires batch=1");
        require(ids && out_logits && count >= 1 && count <= kMaxVerifyTokens, "Invalid verify_step count");
        require(kv_len > 0 && kv_len + count <= time, "Call prefill first and stay within context length");
        for (int i = 0; i < count; ++i)
            require(ids[i] >= 0 && ids[i] < vocab, "Invalid token id");
        if (count == 1) {
            decode_step(ids[0], out_logits);
            return;
        }
        ensure_kv_buffers(std::max(count, 1), count);
        ensure_marlin_weights();
        if (!tap_layers.empty()) {
            const int zero = 0;
            ensure_tap_buffer(count);
            check(cudaMemcpyAsync(tap_row_offset_dev.p, &zero, sizeof(int), cudaMemcpyHostToDevice, stream));
            tap_last_rows = count;
        }
        if (verify_graphs[count] && verify_graph_lora[count] != lora_enabled) {
            cudaGraphExecDestroy(verify_graphs[count]);
            verify_graphs[count] = nullptr;
            verify_warmed[count] = false;
        }
        stage_kv_inputs(ids, count);
        check(cudaMemcpyAsync(kv_pos_dev.p, &kv_len, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (decode_graph_enabled) {
            if (verify_graphs[count]) {
                check(cudaGraphLaunch(verify_graphs[count], stream));
            } else if (!verify_warmed[count]) {
                launch_kv_compute(count, 0, kv_pos_dev.p, 2, tap_row_offset_dev.p);
                verify_warmed[count] = true;
            } else {
                cudaGraph_t recorded = nullptr;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                try {
                    launch_kv_compute(count, 0, kv_pos_dev.p, 2, tap_row_offset_dev.p);
                } catch (...) {
                    cudaStreamEndCapture(stream, &recorded);
                    if (recorded) cudaGraphDestroy(recorded);
                    throw;
                }
                check(cudaStreamEndCapture(stream, &recorded));
                auto status = cudaGraphInstantiate(&verify_graphs[count], recorded, 0);
                cudaGraphDestroy(recorded);
                check(status);
                verify_graph_lora[count] = lora_enabled;
                check(cudaGraphLaunch(verify_graphs[count], stream));
            }
        } else {
            launch_kv_compute(count, 0, kv_pos_dev.p, 2, tap_row_offset_dev.p);
        }
        size_t total_floats = size_t(count) * vocab;
        check(cudaMemcpyAsync(kv_logits_host, kv_logits.p, total_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        kv_len += count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, kv_logits_host, total_floats * sizeof(float));
    }

    void launch_verify_greedy_graph_or_eager(int count) {
        if (verify_greedy_graphs[count] && verify_greedy_graph_lora[count] != lora_enabled) {
            cudaGraphExecDestroy(verify_greedy_graphs[count]);
            verify_greedy_graphs[count] = nullptr;
            verify_greedy_warmed[count] = false;
        }
        if (decode_graph_enabled) {
            if (verify_greedy_graphs[count]) {
                check(cudaGraphLaunch(verify_greedy_graphs[count], stream));
            } else if (!verify_greedy_warmed[count]) {
                launch_kv_compute(count, 0, kv_pos_dev.p, 2, tap_row_offset_dev.p);
                argmax_rows<<<count, threads, 0, stream>>>(kv_logits.p, kv_verify_ids_dev.p, vocab);
                verify_greedy_warmed[count] = true;
            } else {
                cudaGraph_t recorded = nullptr;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                try {
                    launch_kv_compute(count, 0, kv_pos_dev.p, 2, tap_row_offset_dev.p);
                    argmax_rows<<<count, threads, 0, stream>>>(kv_logits.p, kv_verify_ids_dev.p, vocab);
                } catch (...) {
                    cudaStreamEndCapture(stream, &recorded);
                    if (recorded) cudaGraphDestroy(recorded);
                    throw;
                }
                check(cudaStreamEndCapture(stream, &recorded));
                auto status = cudaGraphInstantiate(&verify_greedy_graphs[count], recorded, 0);
                cudaGraphDestroy(recorded);
                check(status);
                verify_greedy_graph_lora[count] = lora_enabled;
                check(cudaGraphLaunch(verify_greedy_graphs[count], stream));
            }
        } else {
            launch_kv_compute(count, 0, kv_pos_dev.p, 2, tap_row_offset_dev.p);
            argmax_rows<<<count, threads, 0, stream>>>(kv_logits.p, kv_verify_ids_dev.p, vocab);
        }
    }

    void verify_step_greedy(const int* ids, int count, int* out_tokens) {
        require(batch == 1, "KV-cache generation requires batch=1");
        require(ids && out_tokens && count >= 1 && count <= kMaxVerifyTokens, "Invalid verify_step_greedy count");
        require(kv_len > 0 && kv_len + count <= time, "Call prefill first and stay within context length");
        for (int i = 0; i < count; ++i)
            require(ids[i] >= 0 && ids[i] < vocab, "Invalid token id");
        ensure_kv_buffers(std::max(count, 1), count);
        ensure_marlin_weights();
        kv_verify_ids_dev.reserve(kMaxVerifyTokens);
        if (!kv_verify_ids_host) {
            check(cudaMallocHost(&kv_verify_ids_host, size_t(kMaxVerifyTokens) * sizeof(int)));
        }
        if (!tap_layers.empty()) {
            zero_tap_offset_stage = 0;
            ensure_tap_buffer(count);
            check(cudaMemcpyAsync(tap_row_offset_dev.p, &zero_tap_offset_stage, sizeof(int), cudaMemcpyHostToDevice, stream));
            tap_last_rows = count;
        }
        stage_kv_inputs(ids, count);
        check(cudaMemcpyAsync(kv_pos_dev.p, &kv_len, sizeof(int), cudaMemcpyHostToDevice, stream));
        launch_verify_greedy_graph_or_eager(count);
        check(cudaMemcpyAsync(kv_verify_ids_host, kv_verify_ids_dev.p, size_t(count) * sizeof(int),
                              cudaMemcpyDeviceToHost, stream));
        kv_len += count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_tokens, kv_verify_ids_host, size_t(count) * sizeof(int));
    }

    void kv_truncate(int new_len) {
        require(new_len >= 0 && new_len <= kv_len, "Invalid kv_truncate length");
        const int dropped = kv_len - new_len;
        if (tap_last_rows > 0 && dropped > 0) {
            tap_last_rows = std::max(0, tap_last_rows - dropped);
        }
        kv_len = new_len;
    }

    size_t kv_snapshot_bytes(int len) const {
        require(len >= 0 && len <= time, "Invalid kv_snapshot length");
        if (kv_quant == 1) {
            return size_t(2) * size_t(depth) * size_t(kv) * size_t(len) *
                   (size_t(d) * sizeof(int8_t) + size_t(d >> 5) * sizeof(BF));
        }
        const size_t elem_bytes = bf16 ? sizeof(BF) : sizeof(float);
        return size_t(2) * size_t(depth) * size_t(kv) * size_t(len) * size_t(d) * elem_bytes;
    }

    void kv_snapshot_save(void* host_dst, size_t dst_bytes) {
        require(!paged_kv, "Use paged KV page table instead of contiguous kv_snapshot_save");
        require(host_dst != nullptr, "Invalid kv_snapshot_save pointer");
        require(kv_len > 0 && kv_len <= time, "Call prefill before kv_snapshot_save");
        const size_t needed = kv_snapshot_bytes(kv_len);
        require(dst_bytes >= needed, "kv_snapshot_save buffer too small");
        uint8_t* cursor = static_cast<uint8_t*>(host_dst);
        if (kv_quant == 1) {
            const int gph = d >> 5;
            const size_t layer_stride = size_t(kv) * size_t(time) * size_t(d);
            const size_t src_pitch = size_t(time) * size_t(d) * sizeof(int8_t);
            const size_t width_bytes = size_t(kv_len) * size_t(d) * sizeof(int8_t);
            const size_t layer_bytes = width_bytes * size_t(kv);
            const size_t sl_stride = size_t(kv) * size_t(time) * size_t(gph);
            const size_t s_pitch = size_t(time) * size_t(gph) * sizeof(BF);
            const size_t s_width = size_t(kv_len) * size_t(gph) * sizeof(BF);
            const size_t s_layer = s_width * size_t(kv);
            for (int layer = 0; layer < depth; ++layer) {
                check(cudaMemcpy2DAsync(cursor, width_bytes, kv_k8.p + size_t(layer) * layer_stride,
                                        src_pitch, width_bytes, size_t(kv), cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(cursor, width_bytes, kv_v8.p + size_t(layer) * layer_stride,
                                        src_pitch, width_bytes, size_t(kv), cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(cursor, s_width, kv_k8_scale.p + size_t(layer) * sl_stride,
                                        s_pitch, s_width, size_t(kv), cudaMemcpyDeviceToHost, stream));
                cursor += s_layer;
                check(cudaMemcpy2DAsync(cursor, s_width, kv_v8_scale.p + size_t(layer) * sl_stride,
                                        s_pitch, s_width, size_t(kv), cudaMemcpyDeviceToHost, stream));
                cursor += s_layer;
            }
        } else {
            const size_t elem_bytes = bf16 ? sizeof(BF) : sizeof(float);
            const size_t layer_stride = size_t(kv) * size_t(time) * size_t(d);
            const size_t src_pitch = size_t(time) * size_t(d) * elem_bytes;
            const size_t width_bytes = size_t(kv_len) * size_t(d) * elem_bytes;
            const size_t layer_bytes = width_bytes * size_t(kv);
            for (int layer = 0; layer < depth; ++layer) {
                const void* k_src = bf16
                    ? static_cast<const void*>(kv_k16.p + size_t(layer) * layer_stride)
                    : static_cast<const void*>(kv_k32.p + size_t(layer) * layer_stride);
                const void* v_src = bf16
                    ? static_cast<const void*>(kv_v16.p + size_t(layer) * layer_stride)
                    : static_cast<const void*>(kv_v32.p + size_t(layer) * layer_stride);
                check(cudaMemcpy2DAsync(cursor, width_bytes, k_src, src_pitch,
                                        width_bytes, size_t(kv), cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(cursor, width_bytes, v_src, src_pitch,
                                        width_bytes, size_t(kv), cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
            }
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void kv_snapshot_restore(const void* host_src, size_t src_bytes, int new_kv_len) {
        require(!paged_kv, "Use paged KV page table instead of contiguous kv_snapshot_restore");
        require(host_src != nullptr, "Invalid kv_snapshot_restore pointer");
        require(new_kv_len > 0 && new_kv_len <= time, "Invalid kv_snapshot_restore length");
        const size_t needed = kv_snapshot_bytes(new_kv_len);
        require(src_bytes >= needed, "kv_snapshot_restore buffer too small");
        ensure_kv_buffers(std::min(time, 256));
        const uint8_t* cursor = static_cast<const uint8_t*>(host_src);
        if (kv_quant == 1) {
            const int gph = d >> 5;
            const size_t layer_stride = size_t(kv) * size_t(time) * size_t(d);
            const size_t dst_pitch = size_t(time) * size_t(d) * sizeof(int8_t);
            const size_t width_bytes = size_t(new_kv_len) * size_t(d) * sizeof(int8_t);
            const size_t layer_bytes = width_bytes * size_t(kv);
            const size_t sl_stride = size_t(kv) * size_t(time) * size_t(gph);
            const size_t s_pitch = size_t(time) * size_t(gph) * sizeof(BF);
            const size_t s_width = size_t(new_kv_len) * size_t(gph) * sizeof(BF);
            const size_t s_layer = s_width * size_t(kv);
            for (int layer = 0; layer < depth; ++layer) {
                check(cudaMemcpy2DAsync(kv_k8.p + size_t(layer) * layer_stride, dst_pitch, cursor,
                                        width_bytes, width_bytes, size_t(kv), cudaMemcpyHostToDevice, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(kv_v8.p + size_t(layer) * layer_stride, dst_pitch, cursor,
                                        width_bytes, width_bytes, size_t(kv), cudaMemcpyHostToDevice, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(kv_k8_scale.p + size_t(layer) * sl_stride, s_pitch, cursor,
                                        s_width, s_width, size_t(kv), cudaMemcpyHostToDevice, stream));
                cursor += s_layer;
                check(cudaMemcpy2DAsync(kv_v8_scale.p + size_t(layer) * sl_stride, s_pitch, cursor,
                                        s_width, s_width, size_t(kv), cudaMemcpyHostToDevice, stream));
                cursor += s_layer;
            }
        } else {
            const size_t elem_bytes = bf16 ? sizeof(BF) : sizeof(float);
            const size_t layer_stride = size_t(kv) * size_t(time) * size_t(d);
            const size_t dst_pitch = size_t(time) * size_t(d) * elem_bytes;
            const size_t width_bytes = size_t(new_kv_len) * size_t(d) * elem_bytes;
            const size_t layer_bytes = width_bytes * size_t(kv);
            for (int layer = 0; layer < depth; ++layer) {
                void* k_dst = bf16
                    ? static_cast<void*>(kv_k16.p + size_t(layer) * layer_stride)
                    : static_cast<void*>(kv_k32.p + size_t(layer) * layer_stride);
                void* v_dst = bf16
                    ? static_cast<void*>(kv_v16.p + size_t(layer) * layer_stride)
                    : static_cast<void*>(kv_v32.p + size_t(layer) * layer_stride);
                check(cudaMemcpy2DAsync(k_dst, dst_pitch, cursor, width_bytes,
                                        width_bytes, size_t(kv), cudaMemcpyHostToDevice, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(v_dst, dst_pitch, cursor, width_bytes,
                                        width_bytes, size_t(kv), cudaMemcpyHostToDevice, stream));
                cursor += layer_bytes;
            }
        }
        kv_len = new_kv_len;
        tap_last_rows = 0;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void logits_at(const int* input, int position, float* out) {
        require(input && out && position>=0 && position<rows, "Invalid logits position");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        for (int i=0;i<rows;++i)
            require(input[i]>=0 && input[i]<vocab, "Invalid token id");
        check(cudaMemcpyAsync(tokens.p,input,size_t(rows)*sizeof(int),cudaMemcpyHostToDevice,stream));
        if (packed_input) gather_input_rows(input);
        training_step=false;
        for (auto& f : forward) f();
        if (compact_head()) {
            if (head_weight.codes) {
                const auto& head_param = params.at(tied_head ? 0 : params.size() - 1);
                infer_linear(final_hidden.x + size_t(position) * h, 1, h, vocab, head_param, logits.x);
            } else {
                mixed(true,false,vocab,1,h,head_weight.low,
                      cast(final_hidden.x+size_t(position)*h,inputs().p,h),logits.x);
            }
            check(cudaMemcpyAsync(out,logits.x,size_t(vocab)*sizeof(float),cudaMemcpyDeviceToHost,stream));
        } else {
            gemm(true, false, vocab, 1, h, head_weight.x, final_hidden.x + size_t(position) * h, logits.x);
            check(cudaMemcpyAsync(out, logits.x, size_t(vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void process(const int* input, bool training, float* losses, float* last, bool micro=false) {
        require(updates<INT_MAX && input[2*rows]>0, "Invalid step or target count");
        for (auto& p : params) require(p.loaded, "Missing parameter");
        for (int i=0;i<rows;++i) {
            int x=input[i], y=input[rows+i];
            require(x>=0 && x<vocab && (y==-100 || (y>=0 && y<vocab)), "Invalid token id");
        }
        check(cudaMemcpyAsync(tokens.p,input,(2*rows+1)*sizeof(int),cudaMemcpyHostToDevice,stream));
        if (packed_input) gather_input_rows(input);
        if (training && replay && updates && !trace) {
            auto& target=micro ? micro_graph : graph;
            if (!target) {
                auto begin=Clock::now();
                capture_graph(target,micro);
                capture_s=std::chrono::duration<double>(Clock::now()-begin).count();
            }
            check(cudaGraphLaunch(target,stream));
        } else run(training,micro);
        if (training && !micro) ++updates;
        check(cudaMemcpyAsync(losses,loss.p,rows*sizeof(float),cudaMemcpyDeviceToHost,stream));
        if (last) {
            float* tail=training && saved_tail ? saved_tail : logits.x+((rows-1)%chunk)*vocab;
            check(cudaMemcpyAsync(last,tail,vocab*sizeof(float),cudaMemcpyDeviceToHost,stream));
        }
        check(cudaStreamSynchronize(stream));
    }
    // Normalize each microbatch by the group's label count. AdamW runs once,
    // including for a partial group at the end of an epoch.
    void update_group(const int* data,int count,float rate,float clip,float* losses,float* norm) {
        require(count>0 && std::isfinite(rate) && rate>0 && std::isfinite(clip) && clip>=0,
                "Invalid optimizer group");
        const size_t stride=size_t(2)*rows+1;
        const int labels=data[2*rows];
        int64_t total=0;
        for (int batch=0;batch<count;++batch) {
            auto input=data+size_t(batch)*stride;
            require(input[2*rows]==labels,"Mismatched group denominator");
            for (int i=0;i<rows;++i) total+=input[rows+i]!=-100;
        }
        require(total>0 && total==labels,"Invalid group label count");
        if (count>1) accumulated.reserve(train_count);
        float* gradient=count>1 ? accumulated.p : derivative.p;
        const float one=1.f;
        for (int batch=0;batch<count;++batch) {
            auto output=losses+size_t(batch)*rows;
            process(data+size_t(batch)*stride,true,output,nullptr,true);
            for (int i=0;i<rows;++i) require(std::isfinite(output[i]),"Nonfinite microbatch loss");
            if (batch==0 && count>1)
                check(cudaMemcpyAsync(gradient,derivative.p,size_t(train_count)*sizeof(float),
                                      cudaMemcpyDeviceToDevice,stream));
            else if (batch>0)
                check(cublasSaxpy(blas,train_count,&one,derivative.p,1,gradient,1));
        }
        if (clip>0) {
            check(cublasSnrm2(blas,train_count,gradient,1,norm));
            require(std::isfinite(*norm),"Nonfinite group gradient norm");
            if (*norm>clip) {
                const float factor=clip / *norm;
                check(cublasSscal(blas,train_count,&factor,gradient,1));
            }
        }
        group_step<<<1,1,0,stream>>>(step.p,scale.p,rate);
        launch_adamw(gradient, rate);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        ++updates;
    }

    void copy_packing(const int* positions, const int* documents) {
        require(packed_seq && positions && documents, "Sequence packing is not enabled on this decoder");
        for (int b=0; b<batch; ++b) {
            int offset=b*time;
            for (int t=0; t<time; ++t) {
                int pos=positions[offset+t];
                int doc=documents[offset+t];
                require(pos>=0 && pos<time && doc>=0, "Invalid position or document id");
                if (t>0) require(doc>=documents[offset+t-1], "Document ids must be nondecreasing within each row");
            }
        }
        check(cudaMemcpyAsync(pos_ids.p,positions,size_t(rows)*sizeof(int),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(doc_ids.p,documents,size_t(rows)*sizeof(int),cudaMemcpyHostToDevice,stream));
    }
    void process_packed(const int* input, bool training, float* losses, float* last, bool micro=false) {
        require(input && losses, "Invalid packed batch pointers");
        copy_packing(input+2*rows+1, input+3*rows+1);
        process(input, training, losses, last, micro);
    }
    void update_group_packed(const int* data,int count,float rate,float clip,float* losses,float* norm) {
        require(packed_seq && count>0 && std::isfinite(rate) && rate>0 && std::isfinite(clip) && clip>=0,
                "Invalid packed optimizer group");
        const size_t stride=size_t(4)*rows+1;
        const int labels=data[2*rows];
        int64_t total=0;
        for (int item=0;item<count;++item) {
            auto input=data+size_t(item)*stride;
            require(input[2*rows]==labels,"Mismatched group denominator");
            for (int i=0;i<rows;++i) total+=input[rows+i]!=-100;
        }
        require(total>0 && total==labels,"Invalid group label count");
        if (count>1) accumulated.reserve(train_count);
        float* gradient=count>1 ? accumulated.p : derivative.p;
        const float one=1.f;
        for (int item=0;item<count;++item) {
            auto output=losses+size_t(item)*rows;
            process_packed(data+size_t(item)*stride,true,output,nullptr,true);
            for (int i=0;i<rows;++i) require(std::isfinite(output[i]),"Nonfinite microbatch loss");
            if (item==0 && count>1)
                check(cudaMemcpyAsync(gradient,derivative.p,size_t(train_count)*sizeof(float),
                                      cudaMemcpyDeviceToDevice,stream));
            else if (item>0)
                check(cublasSaxpy(blas,train_count,&one,derivative.p,1,gradient,1));
        }
        if (clip>0) {
            check(cublasSnrm2(blas,train_count,gradient,1,norm));
            require(std::isfinite(*norm),"Nonfinite group gradient norm");
            if (*norm>clip) {
                const float factor=clip / *norm;
                check(cublasSscal(blas,train_count,&factor,gradient,1));
            }
        }
        group_step<<<1,1,0,stream>>>(step.p,scale.p,rate);
        launch_adamw(gradient, rate);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        ++updates;
    }

    void eval_logprob(const int* input, bool use_lora, double* out_logprob) {
        require(input && out_logprob, "Invalid logprob arguments");
        require(use_lora || rank > 0, "Reference logprob toggle requires LoRA");
        require(input[2 * rows] > 0, "Invalid target count");
        struct RestoreLora {
            bool& flag;
            bool previous;
            ~RestoreLora() { flag = previous; }
        } guard{lora_enabled, lora_enabled};
        lora_enabled = use_lora;
        std::vector<float> host_losses(rows);
        process(input, false, host_losses.data(), nullptr, false);
        double total_logprob = 0.0;
        for (int i = 0; i < rows; ++i) {
            require(std::isfinite(host_losses[i]), "Nonfinite logprob loss");
            total_logprob -= double(host_losses[i]);
        }
        *out_logprob = total_logprob;
    }

    void update_dpo_group(const int* chosen_data, const int* rejected_data,
                          const double* ref_chosen, const double* ref_rejected,
                          int count, float beta, float rate, float clip,
                          double* out_metrics, float* out_norm) {
        require(rank > 0 && batch == 1 && !packed_seq,
                "DPO requires LoRA, batch=1, and unpacked sequences");
        require(chosen_data && rejected_data && ref_chosen && ref_rejected && out_metrics && out_norm,
                "Invalid DPO pointers");
        require(count > 0 && std::isfinite(beta) && beta > 0.f &&
                std::isfinite(rate) && rate > 0.f &&
                std::isfinite(clip) && clip >= 0.f,
                "Invalid DPO hyperparameters");
        const size_t stride = size_t(2) * rows + 1;
        for (int k = 0; k < count; ++k) {
            const int* chosen = chosen_data + size_t(k) * stride;
            const int* rejected = rejected_data + size_t(k) * stride;
            require(chosen[2 * rows] == 1 && rejected[2 * rows] == 1,
                    "DPO microbatches must use denominator 1");
            int64_t chosen_labels = 0, rejected_labels = 0;
            for (int i = 0; i < rows; ++i) {
                chosen_labels += chosen[rows + i] != -100;
                rejected_labels += rejected[rows + i] != -100;
            }
            require(chosen_labels > 0 && rejected_labels > 0,
                    "DPO pair has no supervised completion tokens");
            require(std::isfinite(ref_chosen[k]) && std::isfinite(ref_rejected[k]),
                    "Nonfinite reference logprob");
        }
        dpo_chosen_grad.reserve(train_count);
        if (count > 1) {
            accumulated.reserve(train_count);
            check(cudaMemsetAsync(accumulated.p, 0, size_t(train_count) * sizeof(float), stream));
        }
        float* final_grad = count > 1 ? accumulated.p : dpo_chosen_grad.p;
        std::vector<float> host_losses(rows);
        double loss_sum = 0.0, rw_sum = 0.0, rl_sum = 0.0, margin_sum = 0.0, acc_sum = 0.0;
        const bool previous_lora = lora_enabled;
        lora_enabled = true;
        try {
            for (int k = 0; k < count; ++k) {
                const int* chosen = chosen_data + size_t(k) * stride;
                const int* rejected = rejected_data + size_t(k) * stride;
                process(chosen, true, host_losses.data(), nullptr, true);
                double pol_w = 0.0;
                for (int i = 0; i < rows; ++i) {
                    require(std::isfinite(host_losses[i]), "Nonfinite chosen DPO loss");
                    pol_w -= double(host_losses[i]);
                }
                check(cudaMemcpyAsync(dpo_chosen_grad.p, derivative.p,
                                      size_t(train_count) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
                process(rejected, true, host_losses.data(), nullptr, true);
                double pol_l = 0.0;
                for (int i = 0; i < rows; ++i) {
                    require(std::isfinite(host_losses[i]), "Nonfinite rejected DPO loss");
                    pol_l -= double(host_losses[i]);
                }
                const double r_w = double(beta) * (pol_w - ref_chosen[k]);
                const double r_l = double(beta) * (pol_l - ref_rejected[k]);
                const double margin = r_w - r_l;
                const double neg_margin = -margin;
                const double pair_loss = neg_margin > 0.0
                    ? neg_margin + std::log1p(std::exp(-neg_margin))
                    : std::log1p(std::exp(neg_margin));
                const double sigma_neg = neg_margin >= 0.0
                    ? 1.0 / (1.0 + std::exp(-neg_margin))
                    : std::exp(neg_margin) / (1.0 + std::exp(neg_margin));
                const float coeff_w = float((double(beta) * sigma_neg) / double(count));
                const float coeff_l = -coeff_w;
                if (count == 1) {
                    check(cublasSscal(blas, train_count, &coeff_w, dpo_chosen_grad.p, 1));
                    check(cublasSaxpy(blas, train_count, &coeff_l, derivative.p, 1, dpo_chosen_grad.p, 1));
                } else {
                    check(cublasSaxpy(blas, train_count, &coeff_w, dpo_chosen_grad.p, 1, accumulated.p, 1));
                    check(cublasSaxpy(blas, train_count, &coeff_l, derivative.p, 1, accumulated.p, 1));
                }
                loss_sum += pair_loss;
                rw_sum += r_w;
                rl_sum += r_l;
                margin_sum += margin;
                acc_sum += margin > 0.0 ? 1.0 : 0.0;
            }
        } catch (...) {
            lora_enabled = previous_lora;
            throw;
        }
        lora_enabled = previous_lora;
        *out_norm = 0.f;
        if (clip > 0.f) {
            check(cublasSnrm2(blas, train_count, final_grad, 1, out_norm));
            require(std::isfinite(*out_norm), "Nonfinite DPO gradient norm");
            if (*out_norm > clip) {
                const float factor = clip / *out_norm;
                check(cublasSscal(blas, train_count, &factor, final_grad, 1));
            }
        }
        group_step<<<1, 1, 0, stream>>>(step.p, scale.p, rate);
        launch_adamw(final_grad, rate);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        ++updates;
        out_metrics[0] = loss_sum / double(count);
        out_metrics[1] = rw_sum / double(count);
        out_metrics[2] = rl_sum / double(count);
        out_metrics[3] = margin_sum / double(count);
        out_metrics[4] = acc_sum / double(count);
    }

    void eval_token_logprobs(const int* input, bool use_lora, float* out_logprobs) {
        require(input && out_logprobs, "Invalid token_logprobs arguments");
        require(use_lora || rank > 0, "Reference logprob toggle requires LoRA");
        require(input[2 * rows] > 0, "Invalid target count");
        struct RestoreLora {
            bool& flag;
            bool previous;
            ~RestoreLora() { flag = previous; }
        } guard{lora_enabled, lora_enabled};
        lora_enabled = use_lora;
        std::vector<float> host_losses(rows);
        process(input, false, host_losses.data(), nullptr, false);
        for (int i = 0; i < rows; ++i) {
            require(std::isfinite(host_losses[i]), "Nonfinite token logprob loss");
            out_logprobs[i] = (input[rows + i] >= 0) ? -host_losses[i] : 0.f;
        }
    }

    void update_grpo_group_v2(const int* seq_data, const float* ref_logprobs,
                              const float* old_logprobs, const float* advantages,
                              int count, float beta, float clip_eps_low, float clip_eps_high,
                              int loss_mode, int is_sequence,
                              const float* seq_log_ratios, const float* per_seq_inv_norm,
                              float rate, float clip, bool do_step, double* out_metrics,
                              float* out_norm, float* out_grad) {
        require(rank > 0 && batch == 1 && !packed_seq && !quantize_lm_head,
                "GRPO requires LoRA, batch=1, unpacked sequences, and BF16 lm_head");
        require(seq_data && advantages && out_metrics && out_norm, "Invalid GRPO pointers");
        require(beta == 0.f || ref_logprobs != nullptr, "GRPO beta > 0 requires ref_logprobs");
        require(count > 0 && std::isfinite(beta) && beta >= 0.f &&
                std::isfinite(clip_eps_low) && clip_eps_low >= 0.f &&
                std::isfinite(clip_eps_high) && clip_eps_high >= 0.f &&
                (loss_mode == 0 || loss_mode == 1) &&
                std::isfinite(rate) && rate >= 0.f &&
                std::isfinite(clip) && clip >= 0.f,
                "Invalid GRPO hyperparameters");
        require(!do_step || rate > 0.f, "GRPO optimizer step requires positive lr");
        const size_t stride = size_t(2) * rows + 1;
        int64_t total_resp_tokens = 0;
        for (int k = 0; k < count; ++k) {
            const int* seq_k = seq_data + size_t(k) * stride;
            require(std::isfinite(advantages[k]), "Nonfinite GRPO advantage");
            if (seq_log_ratios) require(std::isfinite(seq_log_ratios[k]), "Nonfinite seq_log_ratio");
            if (per_seq_inv_norm) require(std::isfinite(per_seq_inv_norm[k]) && per_seq_inv_norm[k] >= 0.f, "Invalid per_seq_inv_norm");
            for (int i = 0; i < rows; ++i) {
                const int x = seq_k[i];
                const int y = seq_k[rows + i];
                require(x >= 0 && x < vocab && (y == -100 || (y >= 0 && y < vocab)),
                        "Invalid GRPO token id");
                if (y >= 0) ++total_resp_tokens;
            }
        }
        require(total_resp_tokens > 0, "GRPO group has no supervised completion tokens");
        const float default_inv_norm = 1.f / float(total_resp_tokens);
        accumulated.reserve(train_count);
        grpo_ref_buf.reserve(rows);
        grpo_old_buf.reserve(rows);
        grpo_kl_buf.reserve(rows);
        grpo_clip_buf.reserve(rows);
        check(cudaMemsetAsync(accumulated.p, 0, size_t(train_count) * sizeof(float), stream));

        struct RestoreLora {
            bool& flag;
            bool previous;
            ~RestoreLora() { flag = previous; }
        } guard{lora_enabled, lora_enabled};
        lora_enabled = true;

        std::vector<float> host_loss(rows), host_kl(rows), host_clip(rows);
        double loss_sum = 0.0, kl_sum = 0.0, clip_sum = 0.0, adv_abs_sum = 0.0;
        const float one = 1.f;
        for (int k = 0; k < count; ++k) {
            const int* seq_k = seq_data + size_t(k) * stride;
            const float inv_norm = per_seq_inv_norm ? per_seq_inv_norm[k] : default_inv_norm;
            const float seq_lr = seq_log_ratios ? seq_log_ratios[k] : 0.f;
            check(cudaMemcpyAsync(tokens.p, seq_k, stride * sizeof(int), cudaMemcpyHostToDevice, stream));
            if (packed_input) gather_input_rows(seq_k);
            const float* ref_ptr = nullptr;
            if (ref_logprobs) {
                check(cudaMemcpyAsync(grpo_ref_buf.p, ref_logprobs + size_t(k) * rows,
                                      size_t(rows) * sizeof(float), cudaMemcpyHostToDevice, stream));
                ref_ptr = grpo_ref_buf.p;
            }
            const float* old_ptr = nullptr;
            if (old_logprobs) {
                check(cudaMemcpyAsync(grpo_old_buf.p, old_logprobs + size_t(k) * rows,
                                      size_t(rows) * sizeof(float), cudaMemcpyHostToDevice, stream));
                old_ptr = grpo_old_buf.p;
            }
            training_step = true;
            for (auto& f : forward) f();
            check(cudaMemsetAsync(carry.p, 0, size_t(rows) * h * sizeof(float), stream));
            for (int start = 0; start < rows; start += chunk) {
                const int n = std::min(chunk, rows - start);
                if (compact_head()) {
                    mixed(true, false, vocab, n, h, head_weight.low,
                          cast(final_hidden.x + size_t(start) * h, inputs().p, n * h), logits.x);
                } else {
                    gemm(true, false, vocab, n, h, head_weight.x,
                         final_hidden.x + size_t(start) * h, logits.x);
                }
                grpo_loss_grad<<<n, threads, 0, stream>>>(
                    logits.x, tokens.p + rows + start,
                    ref_ptr ? ref_ptr + start : nullptr,
                    old_ptr ? old_ptr + start : nullptr,
                    advantages[k], clip_eps_low, clip_eps_high, loss_mode, is_sequence, seq_lr,
                    beta, inv_norm, vocab,
                    logits.g, head_dy,
                    loss.p + start, grpo_kl_buf.p + start, grpo_clip_buf.p + start);
                if (compact_head()) {
                    mixed(false, false, h, n, vocab, head_weight.low, head_dy,
                          final_hidden.g + size_t(start) * h);
                } else {
                    gemm(false, false, h, n, vocab, head_weight.x, logits.g,
                         final_hidden.g + size_t(start) * h);
                    if (head_weight.g) {
                        gemm(false, true, h, vocab, n, final_hidden.x + size_t(start) * h,
                             logits.g, head_weight.g, true, start == 0 ? 0.f : 1.f);
                    }
                }
            }
            for (auto it = backward.rbegin(); it != backward.rend(); ++it) (*it)();
            check_blas(cublasSaxpy(blas, train_count, &one, derivative.p, 1, accumulated.p, 1),
                       "grpo_accum", train_count, 1, 1);
            check(cudaMemcpyAsync(host_loss.data(), loss.p, size_t(rows) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(host_kl.data(), grpo_kl_buf.p, size_t(rows) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(host_clip.data(), grpo_clip_buf.p, size_t(rows) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            for (int i = 0; i < rows; ++i) {
                if (seq_k[rows + i] >= 0) {
                    require(std::isfinite(host_loss[i]) && std::isfinite(host_kl[i]),
                            "Nonfinite GRPO loss or KL");
                    loss_sum += double(host_loss[i]);
                    kl_sum += double(host_kl[i]);
                    clip_sum += double(host_clip[i]);
                }
            }
            adv_abs_sum += std::abs(double(advantages[k]));
        }
        *out_norm = 0.f;
        check(cublasSnrm2(blas, train_count, accumulated.p, 1, out_norm));
        require(std::isfinite(*out_norm), "Nonfinite GRPO gradient norm");
        if (out_grad) {
            check(cudaMemcpyAsync(out_grad, accumulated.p, size_t(train_count) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
        }
        if (do_step) {
            if (clip > 0.f && *out_norm > clip) {
                const float factor = clip / *out_norm;
                check(cublasSscal(blas, train_count, &factor, accumulated.p, 1));
            }
            group_step<<<1, 1, 0, stream>>>(step.p, scale.p, rate);
            launch_adamw(accumulated.p, rate);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            ++updates;
        }
        out_metrics[0] = loss_sum / double(total_resp_tokens);
        out_metrics[1] = kl_sum / double(total_resp_tokens);
        out_metrics[2] = clip_sum / double(total_resp_tokens);
        out_metrics[3] = adv_abs_sum / double(count);
    }

};
#include "dflash.cuh"
#include "qwen35.cuh"
} // namespace

API const char* lm_embedding_source(void* handle,const char* path,int64_t offset) {
    return guarded([&] {
        auto& decoder=*static_cast<Decoder*>(handle);
        require(decoder.stream_table && path && offset>=0 && decoder.table_path.empty(),
                "Invalid embedding source");
        auto source=std::filesystem::u8path(path);
        auto size=std::filesystem::file_size(source);
        auto bytes=size_t(decoder.vocab)*decoder.h*sizeof(BF);
        require(bytes<=size && uint64_t(offset)<=size-bytes,"Invalid embedding shard size");
        decoder.table_time=std::filesystem::last_write_time(source);
        decoder.table_path=source;
        decoder.table_offset=offset;
    });
}
API int lm_embedding_window_rows() { return 2*Decoder::gather_rows; }
API const char* lm_create_v13(void** out,const int* shape,size_t frozen,int train,const float* rotary,
                           float eps,float lr,float wd,int graph,int start,void* library,
                           int host_layers,int async_copy,int target_mask,float lora_scale,
                           int packed,int checkpoint_layers,int head_dim,int quantize_lm_head) {
    return guarded([&] {
        auto e=std::make_unique<Decoder>();
        e->host_layers=host_layers;
        e->async_checkpoints=async_copy!=0;
        e->target_mask=target_mask;
        e->lora_scale=lora_scale;
        e->packed_seq=packed!=0;
        e->checkpoint_layers=checkpoint_layers;
        e->head_dim_override=head_dim;
        e->quantize_lm_head=quantize_lm_head!=0;
        e->init(shape,frozen,train,rotary,eps,lr,wd,graph,start,library);
        *out=e.release();
    });
}
API const char* lm_create_v12(void** out,const int* shape,size_t frozen,int train,const float* rotary,
                           float eps,float lr,float wd,int graph,int start,void* library,
                           int host_layers,int async_copy,int target_mask,float lora_scale,
                           int packed,int checkpoint_layers,int head_dim) {
    return lm_create_v13(out,shape,frozen,train,rotary,eps,lr,wd,graph,start,library,
                         host_layers,async_copy,target_mask,lora_scale,packed,checkpoint_layers,head_dim,0);
}
API const char* lm_set_lora_enabled(void* handle,int enabled) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        bool next=enabled!=0;
        if (e.lora_enabled!=next) {
            e.lora_enabled=next;
            e.invalidate_decode_graph();
        }
    });
}
API int lm_decode_graph_active(void* handle) {
    return int(static_cast<Decoder*>(handle)->decode_graph != nullptr);
}
API const char* lm_create_v11(void** out,const int* shape,size_t frozen,int train,const float* rotary,
                           float eps,float lr,float wd,int graph,int start,void* library,
                           int host_layers,int async_copy,int target_mask,float lora_scale,
                           int packed,int checkpoint_layers) {
    return lm_create_v12(out,shape,frozen,train,rotary,eps,lr,wd,graph,start,library,
                         host_layers,async_copy,target_mask,lora_scale,packed,checkpoint_layers,0);
}
API const char* lm_create_v10(void** out,const int* shape,size_t frozen,int train,const float* rotary,
                           float eps,float lr,float wd,int graph,int start,void* library,
                           int host_layers,int async_copy,int target_mask,float lora_scale,int packed) {
    return lm_create_v11(out,shape,frozen,train,rotary,eps,lr,wd,graph,start,library,
                         host_layers,async_copy,target_mask,lora_scale,packed,-1);
}
API const char* lm_create_v9(void** out,const int* shape,size_t frozen,int train,const float* rotary,
                          float eps,float lr,float wd,int graph,int start,void* library,
                          int host_layers,int async_copy,int target_mask,float lora_scale) {
    return lm_create_v10(out,shape,frozen,train,rotary,eps,lr,wd,graph,start,library,
                         host_layers,async_copy,target_mask,lora_scale,0);
}
API const char* lm_create_v8(void** out,const int* shape,size_t frozen,int train,const float* rotary,
                          float eps,float lr,float wd,int graph,int start,void* library,int host_layers,int async_copy) {
    return lm_create_v9(out,shape,frozen,train,rotary,eps,lr,wd,graph,start,library,
                        host_layers,async_copy,shape[7] ? 5 : 0,1.f);
}
API const char* lm_create_v7(void** out,const int* shape,size_t frozen,int train,const float* rotary,
                          float eps,float lr,float wd,int graph,int start,void* library) {
    return lm_create_v8(out,shape,frozen,train,rotary,eps,lr,wd,graph,start,library,0,0);
}
// Large frozen tables arrive in bounded, contiguous BF16 slices. A partial
// write never exposes an initialized tensor, and a new transfer starts at zero.
API const char* lm_table_slice(void* handle,int index,const void* data,int offset,int count) {
    return guarded([&] {
        auto& decoder=*static_cast<Decoder*>(handle);
        auto& parameter=decoder.params.at(index);
        auto& tensor=parameter.tensor;
        require(decoder.four_bit && (tensor.host_table || tensor.low || tensor.codes) && data &&
                count>0 && offset>=0 && offset<=parameter.count-count,"Invalid table slice");
        if (!offset) {
            parameter.loaded=false;
            parameter.received=0;
        }
        require(!parameter.loaded && offset==parameter.received,"Out of order table slice");
        if (tensor.host_table) {
            auto src=static_cast<const uint16_t*>(data);
            for (int i=0;i<count;++i) require((src[i]&0x7f80)!=0x7f80,"Nonfinite host embedding");
            if (decoder.stream_table) require(!decoder.table_path.empty(),"Missing embedding shard");
            else std::memcpy(decoder.host_table.data()+offset,data,size_t(count)*sizeof(BF));
        } else if (tensor.codes) {
            decoder.pack_nf4_chunked(static_cast<const BF*>(data),tensor.codes,tensor.absmax,
                                     size_t(offset),size_t(count));
        } else {
            check(cudaMemcpyAsync(tensor.low+offset,data,size_t(count)*sizeof(BF),
                                  cudaMemcpyHostToDevice,decoder.stream));
            check(cudaStreamSynchronize(decoder.stream));
        }
        parameter.received+=count;
        parameter.loaded=parameter.received==parameter.count;
    });
}
API const char* lm_tensor_v2(void* handle,int idx,void* data,int n,int read,int bytes) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        void* device;
        int element=sizeof(float);
        if (idx<0) {
            require(e.optim_mode == 0, "8-bit AdamW state cannot be accessed as FP32 moment buffer");
            require((idx==-1 || idx==-2) && n==e.train_count, "Invalid moment buffer");
            device=idx==-1 ? e.m.p : e.v.p;
        } else {
            auto& p=e.params.at(idx);
            require(p.count==n && (!read || p.loaded), "Unexpected parameter size or missing weights");
            if (p.tensor.host_table) {
                if (e.stream_table) {
                    require(read && bytes==sizeof(BF),"Streamed embeddings are read-only");
                    std::ifstream file(e.table_path,std::ios::binary);
                    e.read_rows(file,data,0,size_t(n)*bytes);
                    return;
                }
                require(bytes==sizeof(BF) && size_t(n)==e.host_table.size(),"Invalid host embedding transfer");
                if (read) std::memcpy(data,e.host_table.data(),size_t(n)*bytes);
                else {
                    p.loaded=false;
                    std::memcpy(e.host_table.data(),data,size_t(n)*bytes);
                    for (auto v:e.host_table) require((v & 0x7f80)!=0x7f80,"Nonfinite host embedding");
                    p.loaded=true;
                }
                return;
            }
            if (p.tensor.codes) {
                require(bytes==sizeof(BF),"NF4 expects BF16 source tensors");
                if (read) {
                    require(!p.tensor.marlin, "Cannot read back Marlin-repacked NF4 weight");
                    e.restore_codes(p.tensor,n);
                    e.read_nf4_chunked(p.tensor.codes,p.tensor.absmax,static_cast<BF*>(data),size_t(n));
                } else {
                    p.loaded=false;
                    e.pack_nf4_chunked(static_cast<const BF*>(data),p.tensor.codes,p.tensor.absmax,0,size_t(n));
                    if (p.tensor.host_codes) {
                        check(cudaMemcpyAsync(p.tensor.host_codes,p.tensor.codes,size_t(n)/2,cudaMemcpyDeviceToHost,e.stream));
                        check(cudaStreamSynchronize(e.stream));
                    }
                    p.loaded=true;
                }
                return;
            }
            if (p.tensor.low) {
                device=p.tensor.low;
                element=sizeof(BF);
            } else device=p.tensor.x;
        }
        require(element==bytes,"Mismatched tensor dtype");
        check(cudaMemcpyAsync(read ? data : device, read ? device : data, size_t(n)*element,
                              read ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,e.stream));
        check(cudaStreamSynchronize(e.stream));
        if (!read && idx>=0) e.params[idx].loaded=true;
    });
}
// The fixed NF4-64 layout stores all code bytes, then one BF16 scale per group.
// No trainable state, base pointers or serialized CUDA objects cross the ABI.
API const char* lm_packed_v2(void* handle,void* data,size_t bytes,int read) {
    return guarded([&] {
        auto& engine=*static_cast<Decoder*>(handle);
        const size_t codes=engine.packed_count/2;
        const size_t scales=engine.absmax.capacity*sizeof(BF);
        require(engine.four_bit && data && bytes==codes+scales,"Invalid packed NF4 layout");
        for (auto& param:engine.params) if (param.tensor.codes && param.tensor.projection>=0) {
            if (read) require(param.loaded,"Missing NF4 projection");
            else param.loaded=false;
        }
        auto transfer=[&](void* device,void* host,size_t count) {
            if (read) check(cudaMemcpyAsync(host,device,count,cudaMemcpyDeviceToHost,engine.stream));
            else check(cudaMemcpyAsync(device,host,count,cudaMemcpyHostToDevice,engine.stream));
        };
        const size_t prefix=engine.host_layers*engine.layer_bytes;
        if (prefix) {
            if (read) std::memcpy(data,engine.host_codes,prefix);
            else std::memcpy(engine.host_codes,data,prefix);
        }
        if (codes>prefix)
            transfer(engine.codes.p+(prefix ? 2*engine.layer_bytes : 0),
                     static_cast<unsigned char*>(data)+prefix,codes-prefix);
        transfer(engine.absmax.p,static_cast<unsigned char*>(data)+codes,scales);
        check(cudaStreamSynchronize(engine.stream));
        if (!read) for (auto& param:engine.params) if (param.tensor.codes && param.tensor.projection>=0) param.loaded=true;
    });
}

// The loader uploads frozen BF16 tensors in file order. Validate on the
// device once. Quantization already checked all NF4 inputs.
API const char* lm_check_base(void* handle) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        check(cudaMemsetAsync(e.tokens.p,0,sizeof(int),e.stream));
        for (auto& p:e.params) if (p.tensor.low) {
            require(p.loaded,"Missing BF16 base parameter");
            check_finite<<<blocks(p.count),threads,0,e.stream>>>(p.tensor.low,p.count,e.tokens.p);
        }
        int invalid=0;
        check(cudaMemcpyAsync(&invalid,e.tokens.p,sizeof(int),cudaMemcpyDeviceToHost,e.stream));
        check(cudaStreamSynchronize(e.stream));
        require(!invalid,"Nonfinite BF16 base weights");
    });
}
API const char* lm_gpu_memory(size_t* free_bytes,size_t* total_bytes) {
    return guarded([&] {
        require(free_bytes && total_bytes,"Invalid memory output pointers");
        check(cudaMemGetInfo(free_bytes,total_bytes));
    });
}
API const char* lm_logits_at(void* handle,const int* input,int position,float* output) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->logits_at(input,position,output);
    });
}
API const char* lm_prefill(void* handle,const int* tokens,int count,float* output) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->prefill(tokens,count,output);
    });
}
API const char* lm_prefill_append(void* handle,const int* tokens,int count,float* output) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->prefill_append(tokens,count,output);
    });
}
API const char* lm_decode_step(void* handle,int token_id,float* output) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->decode_step(token_id,output);
    });
}
API const char* lm_decode_step_append_tap(void* handle,int token_id,float* output) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->decode_step_ex(token_id,true,output);
    });
}
API const char* lm_verify_step(void* handle,const int* tokens,int count,float* output) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->verify_step(tokens,count,output);
    });
}
API const char* lm_verify_step_greedy(void* handle,const int* tokens,int count,int* out_tokens) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->verify_step_greedy(tokens,count,out_tokens);
    });
}
API const char* lm_kv_truncate(void* handle,int new_len) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->kv_truncate(new_len);
    });
}
API const char* lm_kv_snapshot_bytes(void* handle,int len,size_t* out_bytes) {
    return guarded([&] {
        require(out_bytes != nullptr, "Invalid out_bytes pointer");
        *out_bytes = static_cast<Decoder*>(handle)->kv_snapshot_bytes(len);
    });
}
API const char* lm_kv_snapshot_save(void* handle,void* host_dst,size_t dst_bytes,int* out_kv_len) {
    return guarded([&] {
        require(out_kv_len != nullptr, "Invalid out_kv_len pointer");
        auto* decoder = static_cast<Decoder*>(handle);
        decoder->kv_snapshot_save(host_dst, dst_bytes);
        *out_kv_len = decoder->kv_len;
    });
}
API const char* lm_kv_snapshot_restore(void* handle,const void* host_src,size_t src_bytes,int new_kv_len) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->kv_snapshot_restore(host_src, src_bytes, new_kv_len);
    });
}
API int lm_kv_len(void* handle) {
    return static_cast<Decoder*>(handle)->kv_len;
}
API const char* lm_set_kv_quant(void* handle,int mode) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->set_kv_quant(mode);
    });
}
API const char* lm_set_optimizer_mode(void* handle,int mode) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->set_optimizer_mode(mode);
    });
}
API const char* lm_set_arch_options(void* handle,int mlp_act_mode,int unit_offset,float embed_scale_val,
                                    int window_val,const int* layer_sliding_ptr,
                                    const float* local_rope_ptr,int local_rope_len,int rotary_dim_val) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->set_arch_options(
            mlp_act_mode,unit_offset,embed_scale_val,window_val,
            layer_sliding_ptr,local_rope_ptr,local_rope_len,rotary_dim_val);
    });
}
API const char* lm_set_gemma_post_norms(void* handle,int layer,const float* pre_ffn_ptr,
                                        const float* post_ffn_ptr,int count) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->set_gemma_post_norms(layer,pre_ffn_ptr,post_ffn_ptr,count);
    });
}
API const char* lm_set_qat_mode(void* handle,int mode) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->set_qat_mode(mode);
    });
}
API const char* lm_set_causal(void* handle,int is_causal) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->set_causal(is_causal);
    });
}
API const char* lm_prefill_stage(void* handle,const int* input_ids,const float* host_in_x,
                                 int count,int kv_offset,int layer_start,int layer_end,
                                 float* host_out_x,float* host_out_logits) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->prefill_stage(
            input_ids,host_in_x,count,kv_offset,layer_start,layer_end,host_out_x,host_out_logits);
    });
}
// Runs C[m,n] = A[m,k] * B[n,k]^T in FP32 via cuBLAS on GPU (used by vision towers).
API const char* swage_sgemm_nt(int m,int n,int k,const float* host_a,const float* host_b,float* host_c) {
    return guarded([&] {
        require(m > 0 && n > 0 && k > 0 && host_a && host_b && host_c, "Invalid swage_sgemm_nt args");
        static cublasHandle_t handle = nullptr;
        if (!handle) { check(cublasCreate(&handle)); }
        float *dev_a = nullptr, *dev_b = nullptr, *dev_c = nullptr;
        const size_t bytes_a = size_t(m) * k * sizeof(float);
        const size_t bytes_b = size_t(n) * k * sizeof(float);
        const size_t bytes_c = size_t(m) * n * sizeof(float);
        check(cudaMalloc(&dev_a, bytes_a));
        check(cudaMalloc(&dev_b, bytes_b));
        check(cudaMalloc(&dev_c, bytes_c));
        check(cudaMemcpy(dev_a, host_a, bytes_a, cudaMemcpyHostToDevice));
        check(cudaMemcpy(dev_b, host_b, bytes_b, cudaMemcpyHostToDevice));
        const float alpha = 1.f, beta = 0.f;
        // Column-major C^T[n,m] = B^T[n,k] * A[k,m] yields row-major C[m,n].
        check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                          &alpha, dev_b, k, dev_a, k, &beta, dev_c, n));
        check(cudaMemcpy(host_c, dev_c, bytes_c, cudaMemcpyDeviceToHost));
        cudaFree(dev_a);
        cudaFree(dev_b);
        cudaFree(dev_c);
    });
}
API int swage_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}
API int swage_set_device(int device_id) {
    return cudaSetDevice(device_id) == cudaSuccess ? 0 : -1;
}
API const char* swage_device_info(int device_id,char* out_json,size_t cap) {
    return guarded([&] {
        require(out_json && cap >= 64, "Invalid swage_device_info buffer");
        int count = 0;
        check(cudaGetDeviceCount(&count));
        require(device_id >= 0 && device_id < count, "device_id out of range");
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        check(cudaSetDevice(device_id));
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device_id));
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        std::string peers = "[";
        for (int other = 0; other < count; ++other) {
            if (other == device_id) continue;
            int can_access = 0;
            cudaDeviceCanAccessPeer(&can_access, device_id, other);
            if (can_access) {
                if (peers.size() > 1) peers += ",";
                peers += std::to_string(other);
            }
        }
        peers += "]";
        cudaSetDevice(prev_dev);
        std::snprintf(
            out_json, cap,
            "{\"id\":%d,\"name\":\"%s\",\"sm_major\":%d,\"sm_minor\":%d,\"free_bytes\":%zu,\"total_bytes\":%zu,\"peer_access\":%s}",
            device_id, prop.name, prop.major, prop.minor, free_bytes, total_bytes, peers.c_str());
    });
}
API const char* swage_peer_copy(int dst_dev,float* dst_host_or_dev,int src_dev,const float* src_host_or_dev,size_t bytes) {
    return guarded([&] {
        require(dst_host_or_dev && src_host_or_dev, "Null buffer in swage_peer_copy");
        if (bytes == 0) return;
        if (dst_dev == src_dev) {
            std::memcpy(dst_host_or_dev, src_host_or_dev, bytes);
            return;
        }
        int can_peer = 0;
        cudaDeviceCanAccessPeer(&can_peer, dst_dev, src_dev);
        if (can_peer) {
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);
            cudaSetDevice(dst_dev);
            cudaError_t enable_err = cudaDeviceEnablePeerAccess(src_dev, 0);
            if (enable_err == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            }
            float *d_src = nullptr, *d_dst = nullptr;
            cudaSetDevice(src_dev);
            check(cudaMalloc(&d_src, bytes));
            check(cudaMemcpy(d_src, src_host_or_dev, bytes, cudaMemcpyHostToDevice));
            cudaSetDevice(dst_dev);
            check(cudaMalloc(&d_dst, bytes));
            check(cudaMemcpyPeer(d_dst, dst_dev, d_src, src_dev, bytes));
            check(cudaMemcpy(dst_host_or_dev, d_dst, bytes, cudaMemcpyDeviceToHost));
            cudaFree(d_dst);
            cudaSetDevice(src_dev);
            cudaFree(d_src);
            cudaSetDevice(prev_dev);
        } else {
            // Safe pinned host bounce fallback when consumer motherboard lacks P2P.
            void* bounce = nullptr;
            check(cudaMallocHost(&bounce, bytes));
            std::memcpy(bounce, src_host_or_dev, bytes);
            std::memcpy(dst_host_or_dev, bounce, bytes);
            cudaFreeHost(bounce);
        }
    });
}
API const char* lm_hidden_state(void* handle,const int* input,int count,float* out_hidden) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->hidden_state(input,count,out_hidden);
    });
}
API const char* lm_prefill_embeds(void* handle,const float* host_embeds,int count,float* out_logits) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->prefill_embeds(host_embeds,count,out_logits);
    });
}
API const char* lm_write_ggml(void* handle,int index,int ggml_type,const void* bytes,size_t byte_len) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->write_ggml(index,ggml_type,bytes,byte_len);
    });
}
API const char* lm_paged_kv_init(void* handle,int max_pages,int page_size) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->paged_kv_init(max_pages,page_size);
    });
}
API const char* lm_paged_kv_set_table(void* handle,const int* page_ids,int num_pages,int logical_kv_len) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->paged_kv_set_table(page_ids,num_pages,logical_kv_len);
    });
}
API const char* lm_paged_kv_copy_page(void* handle,int src_page,int dst_page) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->paged_kv_copy_page(src_page,dst_page);
    });
}
API const char* swage_ggml_gemv_check(int ggml_type,const void* host_w,size_t w_bytes,
                                      const float* host_x,float* host_y,int rows,int cols) {
    return guarded([&] {
        require(host_w && host_x && host_y && rows > 0 && cols > 0, "Invalid swage_ggml_gemv_check args");
        const int blk_elems = ggml_cuda::block_elements(ggml_type);
        const size_t blk_bytes = ggml_cuda::block_bytes(ggml_type);
        require(blk_elems > 0 && (cols % blk_elems) == 0, "Unsupported GGML type or unaligned cols");
        const size_t expected = size_t(rows) * size_t(cols / blk_elems) * blk_bytes;
        require(w_bytes == expected, "GGML weight byte length mismatch");
        Buffer<uint8_t> dev_w;
        Buffer<float> dev_x, dev_y;
        dev_w.reserve(w_bytes);
        dev_x.reserve(size_t(cols));
        dev_y.reserve(size_t(rows));
        check(cudaMemcpy(dev_w.p, host_w, w_bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(dev_x.p, host_x, size_t(cols) * sizeof(float), cudaMemcpyHostToDevice));
        ggml_cuda::launch_gemv(ggml_type, dev_w.p, dev_x.p, dev_y.p, rows, cols, nullptr);
        check(cudaGetLastError());
        check(cudaMemcpy(host_y, dev_y.p, size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost));
    });
}
API const char* lm_scores(void* handle,int start,int count,float* output) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        require(e.rows==e.chunk && start>=0 && count>0 && start<=e.vocab-count,"Invalid logits slice");
        check(cudaMemcpy2DAsync(output,size_t(count)*sizeof(float),e.logits.x+start,
            size_t(e.vocab)*sizeof(float),size_t(count)*sizeof(float),e.rows,cudaMemcpyDeviceToHost,e.stream));
        check(cudaStreamSynchronize(e.stream));
    });
}
API const char* lm_group_packed(void* handle,const int* data,int count,float rate,float clip,
                                float* losses,float* norm) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->update_group_packed(data,count,rate,clip,losses,norm);
    });
}
API const char* lm_group_v1(void* handle,const int* data,int count,float rate,float clip,
                            float* losses,float* norm) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->update_group(data,count,rate,clip,losses,norm);
    });
}
API const char* lm_batch_packed(void* handle,const int* input,int train,float* loss,float* last) {
    return guarded([&] { static_cast<Decoder*>(handle)->process_packed(input,train,loss,last); });
}
API const char* lm_batch(void* handle,const int* input,int train,float* loss,float* last) {
    return guarded([&] { static_cast<Decoder*>(handle)->process(input,train,loss,last); });
}
API const char* lm_trace_step(void* handle,const int* input,float* loss,float* sums) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        require(e.bf16 && e.flash && e.fused_mlp,"Step tracing requires BF16 Flash LoRA");
        StepTrace trace(e.stream);
        trace.mark(StepTrace::Other);
        e.trace=&trace;
        try { e.process(input,true,loss,nullptr); }
        catch (...) { e.trace=nullptr; throw; }
        e.trace=nullptr;
        trace.finish(sums,e.projection_ms);
    });
}
API void lm_projection_ms(void* handle,float* values) {
    std::copy_n(static_cast<Decoder*>(handle)->projection_ms,StepTrace::slots,values);
}
API void lm_memory(void* handle,size_t* sizes) {
    auto& e=*static_cast<Decoder*>(handle);
    sizes[0]=e.values.bytes();
    sizes[1]=e.recomputed.bytes();
    sizes[2]=e.scales.bytes();
    sizes[3]=e.grads.bytes();
    sizes[4]=e.dy16.capacity*sizeof(BF);
    sizes[5]=e.carry.capacity*sizeof(float);
    sizes[6]=e.sdpa.scratch ? e.sdpa.scratch->capacity : 0;
    sizes[7]=e.frozen16.capacity*sizeof(BF) + e.head_codes.capacity + e.head_absmax.capacity*sizeof(BF);
    sizes[8]=e.host_bytes;
    sizes[9]=e.pair_space.capacity*sizeof(float);
    sizes[10]=e.boundaries.capacity*sizeof(float);
    sizes[11]=e.codes.capacity;
    sizes[12]=e.absmax.capacity*sizeof(BF);
    sizes[13]=e.weight16.capacity*sizeof(BF);
}
#ifdef SWAGE_EXPERIMENTAL_NF4
// A diagnostic read of the first packed MLP, without changing optimizer state.
API const char* lm_gate_probe(void* handle,const BF* input,void* output,int gradient,
                              size_t in_bytes,size_t out_bytes) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        require(e.fused_gate && (gradient==0 || gradient==1),"Invalid gate probe");
        const int n=gradient ? e.h : 2*e.ff, k=gradient ? 2*e.ff : e.h;
        require(in_bytes==size_t(e.rows)*k*sizeof(BF) &&
                out_bytes==size_t(e.rows)*n*(gradient ? sizeof(float) : sizeof(BF)),
                "Unexpected gate probe size");
        auto p=std::find_if(e.params.begin(),e.params.end(),[](auto& x){return x.paired;});
        require(p!=e.params.end() && p->loaded && (p+1)->loaded,"Load gate weights first");
        Buffer<BF> src;
        Buffer<unsigned char> dst;
        src.reserve(in_bytes/sizeof(BF));
        dst.reserve(out_bytes);
        check(cudaMemcpyAsync(src.p,input,in_bytes,cudaMemcpyHostToDevice,e.stream));
        if (gradient) e.gate_mm<true>(p->tensor,src.p,dst.p);
        else e.gate_mm<false>(p->tensor,src.p,dst.p);
        check(cudaMemcpyAsync(output,dst.p,out_bytes,cudaMemcpyDeviceToHost,e.stream));
        check(cudaStreamSynchronize(e.stream));
    });
}
API int lm_fused_gate(void* handle) { return static_cast<Decoder*>(handle)->fused_gate; }
#endif
API int lm_supports_qk_norm() { return 1; }
API int lm_nf4_count(void* handle) { return static_cast<Decoder*>(handle)->nf4_count; }
API int lm_has_vendor() {
#ifdef SWAGE_VENDOR
    return 1;
#else
    return 0;
#endif
}
API const char* lm_sdpa(void* handle,int id,int* selected,float* ms,float* rel,size_t* bytes,size_t* version) {
    if (id<0 || id>2) return "Invalid backend";
    auto& s=static_cast<Decoder*>(handle)->sdpa;
    const auto& result=s.results[id];
    *selected=s.selected;
    *ms=result.ms;
    *rel=result.relative;
    *bytes=result.bytes;
    *version=result.version;
    return result.reason.c_str();
}
API const char* lm_identity(int* key) {
    return guarded([&] {
        int device;
        cudaDeviceProp info{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&info,device));
        std::memcpy(key,info.uuid.bytes,16);
        check(cudaDriverGetVersion(key+4));
        check(cudaRuntimeGetVersion(key+5));
        key[6]=int(cublasLtGetVersion());
        key[7]=info.major*10+info.minor;
        key[8]=info.multiProcessorCount;
    });
}
API int lm_profile(void* handle,double* seconds) {
    auto& e=*static_cast<Decoder*>(handle);
    seconds[0]=e.selection_s;
    seconds[1]=e.capture_s;
    return int(e.sdpa.reused);
}
// Each cache row contains transpose, output size, reduction size and
// heuristic slot. The batch dimension is fixed for this decoder.
API const char* lm_tune_v2(void* handle,int* rows,int capacity,int* count,int* selected,int* reused) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        require(*count>=0 && *count<=capacity,"Invalid projection hints");
        for (int i=0;i<*count;++i) {
            auto p=rows+4*i;
            e.tuning.hints[{bool(p[0]),p[1],p[2]}]=p[3];
        }
        *selected=e.tune();
        *reused=e.tuning.reused;
        *count=0;
        for (const auto& [key,plan]:e.tuning.plans) {
            if (*count>=capacity) break;
            auto p=rows+4*(*count)++;
            p[0]=std::get<0>(key);
            p[1]=std::get<1>(key);
            p[2]=std::get<2>(key);
            p[3]=plan.slot;
        }
    });
}
API const char* lm_logprob(void* handle,const int* input,int use_lora,double* out_logprob) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->eval_logprob(input,use_lora!=0,out_logprob);
    });
}
API const char* lm_dpo_group(void* handle,const int* chosen_data,const int* rejected_data,
                             const double* ref_chosen,const double* ref_rejected,int count,
                             float beta,float rate,float clip,double* out_metrics,float* out_norm) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->update_dpo_group(
            chosen_data,rejected_data,ref_chosen,ref_rejected,count,beta,rate,clip,out_metrics,out_norm);
    });
}
API const char* lm_token_logprobs(void* handle,const int* input,int use_lora,float* out_logprobs) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->eval_token_logprobs(input,use_lora!=0,out_logprobs);
    });
}
API const char* lm_grpo_group_v2(void* handle,const int* seq_data,const float* ref_logprobs,
                                 const float* old_logprobs,const float* advantages,int count,
                                 float beta,float clip_eps_low,float clip_eps_high,
                                 int loss_mode,int is_sequence,
                                 const float* seq_log_ratios,const float* per_seq_inv_norm,
                                 float rate,float clip,int do_step,
                                 double* out_metrics,float* out_norm,float* out_grad) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->update_grpo_group_v2(
            seq_data,ref_logprobs,old_logprobs,advantages,count,beta,clip_eps_low,clip_eps_high,
            loss_mode,is_sequence,seq_log_ratios,per_seq_inv_norm,rate,clip,
            do_step!=0,out_metrics,out_norm,out_grad);
    });
}
API const char* lm_grpo_group(void* handle,const int* seq_data,const float* ref_logprobs,
                              const float* old_logprobs,const float* advantages,int count,
                              float beta,float clip_eps,float rate,float clip,int do_step,
                              double* out_metrics,float* out_norm,float* out_grad) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->update_grpo_group_v2(
            seq_data,ref_logprobs,old_logprobs,advantages,count,beta,clip_eps,clip_eps,
            0,0,nullptr,nullptr,rate,clip,
            do_step!=0,out_metrics,out_norm,out_grad);
    });
}
API const char* lm_trainable_slice(void* handle,int offset,float* data,int count,int read) {
    return guarded([&] {
        auto& e=*static_cast<Decoder*>(handle);
        require(data && offset>=0 && count>0 && offset<=e.train_count-count,
                "Invalid trainable slice");
        if (!read) {
            for (int i=0; i<count; ++i)
                require(std::isfinite(data[i]),"Nonfinite trainable weight");
        }
        check(cudaMemcpyAsync(read ? data : e.trainable.p+offset,
                              read ? e.trainable.p+offset : data,
                              size_t(count)*sizeof(float),
                              read ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,
                              e.stream));
        check(cudaStreamSynchronize(e.stream));
    });
}
API const char* lm_set_tap_layers(void* handle,const int* layers,int count) {
    return guarded([&] {
        static_cast<Decoder*>(handle)->set_tap_layers(layers,count);
    });
}
API const char* dflash_create(void** out,void* target_handle,const int* shape,
                              const float* rotary,float eps,int use_nf4) {
    return guarded([&] {
        auto& target=*static_cast<Decoder*>(target_handle);
        auto engine=std::make_unique<DFlashEngine>();
        engine->init(target,shape,rotary,eps,use_nf4!=0);
        *out=engine.release();
    });
}
API const char* dflash_load_tensor(void* dflash_handle,void* target_handle,int idx,
                                   const void* data,int count,int elem_bytes) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->load_tensor(
            *static_cast<Decoder*>(target_handle),idx,data,count,elem_bytes);
    });
}
API const char* dflash_load_tensor_merged(void* dflash_handle,void* target_handle,int idx,
                                          const void* data,int count,int elem_bytes,
                                          const float* lora_a,const float* lora_b,
                                          int rank,float scale) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->load_tensor_merged(
            *static_cast<Decoder*>(target_handle),idx,data,count,elem_bytes,
            lora_a,lora_b,rank,scale);
    });
}
API const char* dflash_reset(void* dflash_handle) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->reset();
    });
}
API const char* dflash_ingest_ctx(void* dflash_handle,void* target_handle,int ctx_len) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->ingest_ctx(
            *static_cast<Decoder*>(target_handle),ctx_len);
    });
}
API int dflash_kv_len(void* dflash_handle) {
    return static_cast<DFlashEngine*>(dflash_handle)->kv_len;
}
API const char* dflash_step(void* dflash_handle,void* target_handle,int ctx_len,
                            const int* block_ids,int block_size,int* out_tokens,float* out_logits) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->step(
            *static_cast<Decoder*>(target_handle),ctx_len,block_ids,block_size,out_tokens,out_logits);
    });
}
API const char* dflash_draft_and_verify_greedy(
    void* dflash_handle,void* target_handle,int ctx_len,int cur_token,int mask_token_id,
    int block_size,int* out_draft_tokens,int* out_verify_tokens) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->draft_and_verify_greedy(
            *static_cast<Decoder*>(target_handle),ctx_len,cur_token,mask_token_id,
            block_size,out_draft_tokens,out_verify_tokens);
    });
}
API const char* dflash_init_lora(void* dflash_handle,void* target_handle,
                                 int rank,float alpha,int target_mask) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->init_lora(
            *static_cast<Decoder*>(target_handle),rank,alpha,target_mask);
    });
}
API int dflash_lora_count(void* dflash_handle) {
    return static_cast<DFlashEngine*>(dflash_handle)->lora_count;
}
API const char* dflash_lora_slice(void* dflash_handle,void* target_handle,
                                  int offset,float* data,int count,int read) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->lora_slice(
            *static_cast<Decoder*>(target_handle),offset,data,count,read);
    });
}
API const char* dflash_lora_grad_slice(void* dflash_handle,void* target_handle,
                                       int offset,float* data,int count) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->lora_grad_slice(
            *static_cast<Decoder*>(target_handle),offset,data,count);
    });
}
API const char* dflash_zero_grad(void* dflash_handle,void* target_handle) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->zero_grad(
            *static_cast<Decoder*>(target_handle));
    });
}
API const char* dflash_train_step(void* dflash_handle,void* target_handle,int ctx_len,
                                  const int* anchors,int num_anchors,
                                  const int* block_ids,const int* labels,const float* weights,
                                  int block_size,float grad_scale,int do_backward,
                                  float* out_loss,int* out_slot_correct,int* out_slot_total) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->train_step(
            *static_cast<Decoder*>(target_handle),ctx_len,anchors,num_anchors,
            block_ids,labels,weights,block_size,grad_scale,do_backward!=0,
            out_loss,out_slot_correct,out_slot_total);
    });
}
API const char* dflash_optimizer_step(void* dflash_handle,void* target_handle,
                                      float lr,float wd,float clip,float* out_grad_norm) {
    return guarded([&] {
        static_cast<DFlashEngine*>(dflash_handle)->optimizer_step(
            *static_cast<Decoder*>(target_handle),lr,wd,clip,out_grad_norm);
    });
}
API void dflash_close(void* dflash_handle) { delete static_cast<DFlashEngine*>(dflash_handle); }
API const char* qwen35_create(void** out,const int* shape,const int* layer_is_linear,
                              const float* rotary,float eps,int use_nf4,
                              int quantize_lm_head,int host_embeddings) {
    return guarded([&] {
        auto engine=std::make_unique<Qwen35Engine>();
        engine->init(shape,layer_is_linear,rotary,eps,use_nf4,quantize_lm_head,host_embeddings,0);
        *out=engine.release();
    });
}
API const char* qwen35_create_v2(void** out,const int* shape,const int* layer_is_linear,
                                 const float* rotary,float eps,int use_nf4,
                                 int quantize_lm_head,int host_embeddings,int host_layers) {
    return guarded([&] {
        auto engine=std::make_unique<Qwen35Engine>();
        engine->init(shape,layer_is_linear,rotary,eps,use_nf4,quantize_lm_head,
                     host_embeddings,host_layers);
        *out=engine.release();
    });
}
API const char* qwen35_create_v3(void** out,const int* shape,const int* layer_is_linear,
                                 const float* rotary,float eps,int use_nf4,
                                 int quantize_lm_head,int host_embeddings,int host_layers,
                                 int num_experts,int top_k,int moe_ff,int shared_ff,
                                 int expert_cache_slots) {
    return guarded([&] {
        auto engine=std::make_unique<Qwen35Engine>();
        engine->init(shape,layer_is_linear,rotary,eps,use_nf4,quantize_lm_head,
                     host_embeddings,host_layers,num_experts,top_k,moe_ff,
                     shared_ff,expert_cache_slots);
        *out=engine.release();
    });
}
API const char* qwen35_create_v4(void** out,const int* shape,const int* layer_is_linear,
                                 const float* rotary,float eps,int use_nf4,
                                 int quantize_lm_head,int host_embeddings,int host_layers,
                                 int num_experts,int top_k,int moe_ff,int shared_ff,
                                 int expert_cache_slots,int gated_q_proj,int rms_unit_offset,
                                 int has_shared_expert,int mlp_act_mode,int has_attn_sinks,
                                 int qk_norm,int sliding_window,const int* layer_is_sliding) {
    return guarded([&] {
        auto engine=std::make_unique<Qwen35Engine>();
        engine->init(shape,layer_is_linear,rotary,eps,use_nf4,quantize_lm_head,
                     host_embeddings,host_layers,num_experts,top_k,moe_ff,
                     shared_ff,expert_cache_slots,gated_q_proj,rms_unit_offset,
                     has_shared_expert,mlp_act_mode,has_attn_sinks,qk_norm,
                     sliding_window,layer_is_sliding);
        *out=engine.release();
    });
}
API const char* qwen35_set_cpu_moe_layers(void* handle,int n) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->set_cpu_moe_layers(n);
    });
}
API const char* qwen35_set_qat_mode(void* handle,int mode) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->set_qat_mode(mode);
    });
}
API const char* qwen35_hidden_state(void* handle,const int* ids,int count,float* out_hidden) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->hidden_state(ids,count,out_hidden);
    });
}
API const char* qwen35_prefill_embeds(void* handle,const float* host_embeds,int count,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->prefill_embeds(host_embeds,count,out_logits);
    });
}
API const char* qwen35_load_expert_tensor(void* handle,int layer_idx,int expert_idx,int proj_kind,
                                          const void* data,size_t count,int elem_bytes) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->load_expert_tensor(
            layer_idx,expert_idx,proj_kind,data,count,elem_bytes);
    });
}
API const char* qwen35_load_expert_batch(void* handle,int layer_idx,int proj_kind,
                                         int start_expert,int count_experts,
                                         const void* data,size_t per_expert_count,int elem_bytes) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->load_expert_batch(
            layer_idx,proj_kind,start_expert,count_experts,data,per_expert_count,elem_bytes);
    });
}
API const char* qwen35_moe_cache_stats(void* handle,unsigned long long* out_hits,
                                       unsigned long long* out_misses,int* out_slots) {
    return guarded([&] {
        auto* engine=static_cast<Qwen35Engine*>(handle);
        if (out_hits) *out_hits=static_cast<unsigned long long>(engine->moe_cache_hits);
        if (out_misses) *out_misses=static_cast<unsigned long long>(engine->moe_cache_misses);
        if (out_slots) *out_slots=engine->expert_cache_slots;
    });
}
API const char* qwen35_load_tensor(void* handle,const char* name,const void* data,
                                   size_t count,int elem_bytes) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->load_tensor(name,data,count,elem_bytes);
    });
}
API const char* qwen35_load_ggml(void* handle,const char* name,int ggml_type,
                                 const void* bytes,size_t byte_len) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->load_ggml(name,ggml_type,bytes,byte_len);
    });
}
API const char* qwen35_set_kv_quant(void* handle,int mode) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->set_kv_quant(mode);
    });
}
API const char* qwen35_set_optimizer_mode(void* handle,int mode) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->set_optimizer_mode(mode);
    });
}
API const char* qwen35_prefill(void* handle,const int* ids,int count,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->prefill(ids,count,out_logits);
    });
}
API const char* qwen35_prefill_append(void* handle,const int* ids,int count,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->prefill_append(ids,count,out_logits);
    });
}
API const char* qwen35_prefill_snap(void* handle,const int* ids,int count,int snap_rel_len,
                                    void* host_snap_dst,size_t snap_bytes,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->prefill_snap(
            ids,count,snap_rel_len,host_snap_dst,snap_bytes,out_logits);
    });
}
API const char* qwen35_prefill_append_snap(void* handle,const int* ids,int count,int snap_rel_len,
                                           void* host_snap_dst,size_t snap_bytes,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->prefill_append_snap(
            ids,count,snap_rel_len,host_snap_dst,snap_bytes,out_logits);
    });
}
API const char* qwen35_decode_step(void* handle,int token_id,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->decode_step(token_id,out_logits);
    });
}
API const char* qwen35_batch_fork(void* handle,int batch_size) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->batch_fork(batch_size);
    });
}
API const char* qwen35_decode_batch(void* handle,const int* token_ids,int batch_size,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->decode_batch(token_ids,batch_size,out_logits);
    });
}
API const char* qwen35_batch_load_slot(void* handle,int slot,int batch_size) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->batch_load_slot(slot,batch_size);
    });
}
API const char* qwen35_batch_save_slot(void* handle,int slot) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->batch_save_slot(slot);
    });
}
API const char* qwen35_decode_batch_ragged(void* handle,const int* token_ids,
                                           const int* slot_active,int batch_size,
                                           float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->decode_batch_ragged(
            token_ids,slot_active,batch_size,out_logits);
    });
}
API const char* qwen35_state_bytes(void* handle,int len,int mtp_len,int include_mtp,
                                   size_t* out_bytes) {
    return guarded([&] {
        require(out_bytes != nullptr, "Invalid out_bytes pointer");
        *out_bytes = static_cast<Qwen35Engine*>(handle)->state_bytes(
            len, mtp_len, include_mtp != 0);
    });
}
API const char* qwen35_state_save(void* handle,void* host_dst,size_t dst_bytes,
                                  int include_mtp,int* out_kv_len,int* out_mtp_kv_len) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->state_save(
            host_dst, dst_bytes, include_mtp != 0, out_kv_len, out_mtp_kv_len);
    });
}
API const char* qwen35_state_restore(void* handle,const void* host_src,size_t src_bytes,
                                     int new_kv_len,int include_mtp,int new_mtp_kv_len) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->state_restore(
            host_src, src_bytes, new_kv_len, include_mtp != 0, new_mtp_kv_len);
    });
}
API int qwen35_kv_len(void* handle) {
    return static_cast<Qwen35Engine*>(handle)->kv_len;
}
API int qwen35_has_mtp(void* handle) {
    return static_cast<Qwen35Engine*>(handle)->has_mtp() ? 1 : 0;
}
API const char* qwen35_mtp_step_greedy(void* handle,int cur_token,int draft_k,
                                       int* out_draft_ids,int* out_accepted,
                                       int* out_bonus_token) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->mtp_step_greedy(
            cur_token,draft_k,out_draft_ids,out_accepted,out_bonus_token);
    });
}
API const char* qwen35_mtp_draft_logits(void* handle,int token_id,int step_idx,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->mtp_draft_logits(token_id,step_idx,out_logits);
    });
}
API const char* qwen35_verify_step_logits(void* handle,const int* ids,int count,float* out_logits) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->verify_step_logits(ids,count,out_logits);
    });
}
API const char* qwen35_mtp_commit(void* handle,const int* accepted_draft_ids,int accepted,int draft_k) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->mtp_commit(accepted_draft_ids,accepted,draft_k);
    });
}
API const char* qwen35_reset(void* handle) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->reset();
    });
}
API const char* qwen35_init_lora(void* handle,int rank,float alpha,int target_mask,unsigned long long seed) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->init_lora(rank,alpha,target_mask,seed);
    });
}
API const char* qwen35_set_lora_enabled(void* handle,int enabled) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->set_lora_enabled(enabled!=0);
    });
}
API int qwen35_lora_count(void* handle) {
    return static_cast<Qwen35Engine*>(handle)->train.lora_count;
}
API const char* qwen35_lora_slice(void* handle,int offset,float* data,int count,int read) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->lora_slice(offset,data,count,read);
    });
}
API const char* qwen35_lora_grad_slice(void* handle,int offset,float* data,int count) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->lora_grad_slice(offset,data,count);
    });
}
API const char* qwen35_zero_grad(void* handle) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->zero_grad();
    });
}
API const char* qwen35_train_sft_step(void* handle,const int* inputs,const int* labels,int len,
                                      float grad_scale,int do_backward,float* out_loss,
                                      int* out_valid_tokens) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->train_sft_step(
            inputs,labels,len,grad_scale,do_backward!=0,out_loss,out_valid_tokens);
    });
}
API const char* qwen35_train_sft_step_packed(void* handle,const int* inputs,const int* labels,
                                             const int* seg_ids,const int* positions,int len,
                                             float grad_scale,int do_backward,float* out_loss,
                                             int* out_valid_tokens) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->train_sft_step_packed(
            inputs,labels,seg_ids,positions,len,grad_scale,do_backward!=0,
            out_loss,out_valid_tokens);
    });
}
API const char* qwen35_optim_state(void* handle,float* m_buf,float* v_buf,int count,
                                   int* step_ptr,int read) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->optim_state(m_buf,v_buf,count,step_ptr,read);
    });
}
API const char* qwen35_token_logprobs(void* handle,const int* inputs,const int* labels,int len,
                                      float* out_logprobs) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->token_logprobs(inputs,labels,len,out_logprobs);
    });
}
API const char* qwen35_train_grpo_seq_v2(void* handle,const int* inputs,const int* labels,
                                         const float* ref_logp,const float* old_logp,int len,
                                         float advantage,float clip_eps_low,float clip_eps_high,
                                         int loss_mode,int is_sequence,float seq_log_ratio,
                                         float beta,float inv_norm,
                                         float* out_loss,float* out_kl,float* out_clipped) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->train_grpo_seq_v2(
            inputs,labels,ref_logp,old_logp,len,advantage,clip_eps_low,clip_eps_high,
            loss_mode,is_sequence,seq_log_ratio,beta,inv_norm,
            out_loss,out_kl,out_clipped);
    });
}
API const char* qwen35_train_grpo_seq(void* handle,const int* inputs,const int* labels,
                                      const float* ref_logp,const float* old_logp,int len,
                                      float advantage,float clip_eps,float beta,float inv_norm,
                                      float* out_loss,float* out_kl,float* out_clipped) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->train_grpo_seq_v2(
            inputs,labels,ref_logp,old_logp,len,advantage,clip_eps,clip_eps,
            0,0,0.f,beta,inv_norm,
            out_loss,out_kl,out_clipped);
    });
}
API const char* qwen35_optimizer_step(void* handle,float lr,float wd,float clip,float* out_grad_norm) {
    return guarded([&] {
        static_cast<Qwen35Engine*>(handle)->optimizer_step(lr,wd,clip,out_grad_norm);
    });
}
API void qwen35_close(void* handle) { delete static_cast<Qwen35Engine*>(handle); }
API void lm_close(void* handle) { delete static_cast<Decoder*>(handle); }
