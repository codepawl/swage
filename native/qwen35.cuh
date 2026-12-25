// SPDX-License-Identifier: MIT
// Native Qwen 3.5 Dense hybrid inference + QLoRA/GRPO engine (Gated DeltaNet + partial-RoPE gated full attention).
#pragma once

struct Q35Matrix {
    int rows = 0;
    int cols = 0;
    bool loaded = false;
    bool marlin = false;
    int ggml_type = 0;
    Buffer<unsigned char> ggml_raw;
    Buffer<unsigned char> codes;
    unsigned char* codes_ptr = nullptr;
    unsigned char* host_codes_ptr = nullptr;
    size_t code_bytes = 0;
    Buffer<BF> absmax;
    Buffer<BF> low;
    Buffer<float> f32;

    size_t numel() const { return size_t(rows) * size_t(cols); }
    unsigned char* dev_codes() const { return codes_ptr ? codes_ptr : codes.p; }
};

struct Q35Lora {
    int offset_a = -1;
    int offset_b = -1;
    int in_dim = 0;
    int out_dim = 0;
};

__global__ void qwen35_split_q_gate(const float* q_raw, float* q_out, float* gate_out,
                                    int m, int heads, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * heads * d;
    if (i >= total) return;
    int j = i % d;
    int row_head = i / d;
    size_t src_base = size_t(row_head) * size_t(2 * d);
    q_out[i] = q_raw[src_base + j];
    gate_out[i] = q_raw[src_base + d + j];
}

__global__ void qwen35_partial_rope(const float* in, float* out, const float* rope,
                                    int m, int base_pos, int heads, int d, int rotary_dim,
                                    const int* pos_dev, const int* positions_arr = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * heads * d;
    if (i >= total) return;
    int j = i % d;
    if (j >= rotary_dim) {
        out[i] = in[i];
        return;
    }
    int row = i / (heads * d);
    int pos = positions_arr ? positions_arr[row] : ((pos_dev ? *pos_dev : base_pos) + row);
    int half = rotary_dim >> 1;
    int shift = (j < half) ? half : -half;
    int j_half = (j < half) ? j : (j - half);
    float cos_val = rope[size_t(pos) * rotary_dim + j_half];
    float sin_val = rope[size_t(pos) * rotary_dim + j_half + half] * (shift > 0 ? -1.f : 1.f);
    out[i] = cos_val * in[i] + sin_val * in[i + shift];
}

template<class T>
__global__ void qwen35_kv_write(const float* k_rot, const float* v_in, T* k_cache, T* v_cache,
                                int m, int base_pos, int max_time, int kv_heads, int d,
                                const int* pos_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * kv_heads * d;
    if (i >= total) return;
    int j = i % d;
    int head = (i / d) % kv_heads;
    int row = i / (kv_heads * d);
    int pos = (pos_dev ? *pos_dev : base_pos) + row;
    size_t dst = (size_t(head) * max_time + pos) * d + j;
    if constexpr (std::is_same_v<T, BF>) {
        k_cache[dst] = __float2bfloat16(k_rot[i]);
        v_cache[dst] = __float2bfloat16(v_in[i]);
    } else {
        k_cache[dst] = k_rot[i];
        v_cache[dst] = v_in[i];
    }
}

__global__ void qwen35_kv_write_q8(const float* k_rot, const float* v_in,
                                   int8_t* k_cache, BF* k_scales,
                                   int8_t* v_cache, BF* v_scales,
                                   int m, int base_pos, int max_time, int kv_heads, int d,
                                   const int* pos_dev) {
    const int groups_per_head = d >> 5;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = m * kv_heads * groups_per_head;
    if (warp >= total_warps) return;
    const int lane = threadIdx.x & 31;
    const int group_idx = warp % groups_per_head;
    const int head = (warp / groups_per_head) % kv_heads;
    const int row = warp / (kv_heads * groups_per_head);
    const int j = group_idx * 32 + lane;
    const int pos = (pos_dev ? *pos_dev : base_pos) + row;
    const size_t src = (size_t(row) * kv_heads + head) * d + j;
    const float k_val = k_rot[src];
    const float v_val = v_in[src];
    float k_max = fabsf(k_val);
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
    int qk = __float2int_rn(k_val * k_inv);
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

__global__ void qwen35_kv_attention_gated_q8(const float* q,
                                             const int8_t* k_cache, const BF* k_scales,
                                             const int8_t* v_cache, const BF* v_scales,
                                             const float* gate, float* out,
                                             int base_pos, int max_time, int heads, int kv_heads, int d,
                                             const int* pos_dev,
                                             int use_gate = 1, const float* attn_sinks = nullptr,
                                             int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int cur_pos = (pos_dev ? *pos_dev : base_pos) + q_row;
    const int end = cur_pos + 1;
    const int start_pos = (window > 0 && end > window) ? (end - window) : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups_per_head = d >> 5;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const float* g_ptr = gate ? (gate + (size_t(q_row) * heads + head) * d) : nullptr;
    float* out_ptr = out + (size_t(q_row) * heads + head) * d;
    const int8_t* k_base = k_cache + size_t(kv_head) * max_time * d;
    const BF* ks_base = k_scales + size_t(kv_head) * max_time * groups_per_head;
    const int8_t* v_base = v_cache + size_t(kv_head) * max_time * d;
    const BF* vs_base = v_scales + size_t(kv_head) * max_time * groups_per_head;

    float q_reg[8];
    float acc_reg[8];
    const int num_elems = (d + 31) >> 5;
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = (col < d) ? q_ptr[col] : 0.f;
        acc_reg[e] = 0.f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.f;
    for (int key_pos = start_pos + warp; key_pos < end; key_pos += 8) {
        const int8_t* k_row = k_base + size_t(key_pos) * d;
        const BF* ks_row = ks_base + size_t(key_pos) * groups_per_head;
        float dot = 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float kval = float(k_row[col]) * __bfloat162float(ks_row[e]);
                dot = fmaf(q_reg[e], kval, dot);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float next_max = fmaxf(max_score, score);
        float alpha = (sum_exp > 0.f) ? expf(max_score - next_max) : 0.f;
        float weight = expf(score - next_max);
        max_score = next_max;
        sum_exp = sum_exp * alpha + weight;
        const int8_t* v_row = v_base + size_t(key_pos) * d;
        const BF* vs_row = vs_base + size_t(key_pos) * groups_per_head;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float vval = float(v_row[col]) * __bfloat162float(vs_row[e]);
                acc_reg[e] = fmaf(weight, vval, acc_reg[e] * alpha);
            }
        }
    }

    if (lane == 0) {
        s_max[warp] = max_score;
        s_sum[warp] = sum_exp;
    }
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc_reg[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        }
        if (attn_sinks) global_max = fmaxf(global_max, attn_sinks[head]);
        float global_sum = attn_sinks ? expf(attn_sinks[head] - global_max) : 0.f;
        float factors[8];
        for (int w = 0; w < 8; ++w) {
            factors[w] = (s_sum[w] > 0.f) ? expf(s_max[w] - global_max) : 0.f;
            global_sum += s_sum[w] * factors[w];
        }
        float inv_sum = (global_sum > 0.f) ? (1.f / global_sum) : 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float merged = 0.f;
                for (int w = 0; w < 8; ++w) {
                    if (factors[w] != 0.f) merged += s_acc[w * d + col] * factors[w];
                }
                float scale_out = inv_sum;
                if (use_gate && g_ptr) {
                    float g = g_ptr[col];
                    scale_out *= 1.f / (1.f + expf(-g));
                }
                out_ptr[col] = merged * scale_out;
            }
        }
    }
}

__global__ void qwen35_kv_write_batch_q8(const float* k_rot, const float* v_in,
                                         int8_t* k_cache, BF* k_scales,
                                         int8_t* v_cache, BF* v_scales,
                                         int batch, int base_pos, int max_time, int kv_heads, int d,
                                         const int* pos_dev, const int* pos_per_slot = nullptr,
                                         const int* active_per_slot = nullptr) {
    const int groups_per_head = d >> 5;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = batch * kv_heads * groups_per_head;
    if (warp >= total_warps) return;
    const int lane = threadIdx.x & 31;
    const int group_idx = warp % groups_per_head;
    const int head = (warp / groups_per_head) % kv_heads;
    const int slot = warp / (kv_heads * groups_per_head);
    if (active_per_slot && !active_per_slot[slot]) return;
    const int j = group_idx * 32 + lane;
    const int pos = pos_per_slot ? pos_per_slot[slot] : (pos_dev ? *pos_dev : base_pos);
    const size_t src = (size_t(slot) * kv_heads + head) * d + j;
    const float k_val = k_rot[src];
    const float v_val = v_in[src];
    float k_max = fabsf(k_val);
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
    const size_t dst = ((size_t(slot) * kv_heads + head) * max_time + pos) * d + j;
    int qk = __float2int_rn(k_val * k_inv);
    int qv = __float2int_rn(v_val * v_inv);
    qk = qk < -127 ? -127 : (qk > 127 ? 127 : qk);
    qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
    k_cache[dst] = static_cast<int8_t>(qk);
    v_cache[dst] = static_cast<int8_t>(qv);
    if (lane == 0) {
        const size_t s_dst = ((size_t(slot) * kv_heads + head) * max_time + pos) * groups_per_head + group_idx;
        k_scales[s_dst] = __float2bfloat16_rn(k_scale);
        v_scales[s_dst] = __float2bfloat16_rn(v_scale);
    }
}

__global__ void qwen35_kv_attention_gated_batch_q8(const float* q,
                                                   const int8_t* k_cache, const BF* k_scales,
                                                   const int8_t* v_cache, const BF* v_scales,
                                                   const float* gate, float* out,
                                                   int base_pos, int max_time, int heads, int kv_heads, int d,
                                                   const int* pos_dev, const int* pos_per_slot = nullptr,
                                                   const int* active_per_slot = nullptr,
                                                   int use_gate = 1, const float* attn_sinks = nullptr,
                                                   int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int slot = blockIdx.x;
    const int head = blockIdx.y;
    if (active_per_slot && !active_per_slot[slot]) return;
    const int kv_head = head / (heads / kv_heads);
    const int cur_pos = pos_per_slot ? pos_per_slot[slot] : (pos_dev ? *pos_dev : base_pos);
    const int end = cur_pos + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups_per_head = d >> 5;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q + (size_t(slot) * heads + head) * d;
    const float* g_ptr = gate + (size_t(slot) * heads + head) * d;
    float* out_ptr = out + (size_t(slot) * heads + head) * d;
    const int8_t* k_base = k_cache + (size_t(slot) * kv_heads + kv_head) * max_time * d;
    const BF* ks_base = k_scales + (size_t(slot) * kv_heads + kv_head) * max_time * groups_per_head;
    const int8_t* v_base = v_cache + (size_t(slot) * kv_heads + kv_head) * max_time * d;
    const BF* vs_base = v_scales + (size_t(slot) * kv_heads + kv_head) * max_time * groups_per_head;

    float q_reg[8];
    float acc_reg[8];
    const int num_elems = (d + 31) >> 5;
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = (col < d) ? q_ptr[col] : 0.f;
        acc_reg[e] = 0.f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.f;
    for (int key_pos = warp; key_pos < end; key_pos += 8) {
        const int8_t* k_row = k_base + size_t(key_pos) * d;
        const BF* ks_row = ks_base + size_t(key_pos) * groups_per_head;
        float dot = 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dot = fmaf(q_reg[e], float(k_row[col]) * __bfloat162float(ks_row[e]), dot);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float next_max = fmaxf(max_score, score);
        float alpha = (sum_exp > 0.f) ? expf(max_score - next_max) : 0.f;
        float weight = expf(score - next_max);
        max_score = next_max;
        sum_exp = sum_exp * alpha + weight;
        const int8_t* v_row = v_base + size_t(key_pos) * d;
        const BF* vs_row = vs_base + size_t(key_pos) * groups_per_head;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) acc_reg[e] = fmaf(weight, float(v_row[col]) * __bfloat162float(vs_row[e]), acc_reg[e] * alpha);
        }
    }

    if (lane == 0) {
        s_max[warp] = max_score;
        s_sum[warp] = sum_exp;
    }
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc_reg[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        }
        if (attn_sinks) global_max = fmaxf(global_max, attn_sinks[head]);
        float global_sum = attn_sinks ? expf(attn_sinks[head] - global_max) : 0.f;
        float factors[8];
        for (int w = 0; w < 8; ++w) {
            factors[w] = (s_sum[w] > 0.f) ? expf(s_max[w] - global_max) : 0.f;
            global_sum += s_sum[w] * factors[w];
        }
        float inv_sum = (global_sum > 0.f) ? (1.f / global_sum) : 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float merged = 0.f;
                for (int w = 0; w < 8; ++w) {
                    if (factors[w] != 0.f) merged += s_acc[w * d + col] * factors[w];
                }
                float scale_out = inv_sum;
                if (use_gate && g_ptr) {
                    float g = g_ptr[col];
                    scale_out *= 1.f / (1.f + expf(-g));
                }
                out_ptr[col] = merged * scale_out;
            }
        }
    }
}

// Multi-warp online-softmax causal GQA attention fused with sigmoid output gate.
// Supports arbitrary head_dim (including 256) with 256 threads (8 warps).
template<class T>
__global__ void qwen35_kv_attention_gated(const float* q, const T* k_cache, const T* v_cache,
                                          const float* gate, float* out,
                                          int base_pos, int max_time, int heads, int kv_heads, int d,
                                          const int* pos_dev,
                                          int use_gate = 1, const float* attn_sinks = nullptr,
                                          int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int cur_pos = (pos_dev ? *pos_dev : base_pos) + q_row;
    const int end = cur_pos + 1;
    const int start_pos = (window > 0 && end > window) ? (end - window) : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const float* g_ptr = gate ? (gate + (size_t(q_row) * heads + head) * d) : nullptr;
    float* out_ptr = out + (size_t(q_row) * heads + head) * d;
    const T* k_base = k_cache + size_t(kv_head) * max_time * d;
    const T* v_base = v_cache + size_t(kv_head) * max_time * d;

    float q_reg[8];
    float acc_reg[8];
    const int num_elems = (d + 31) >> 5;
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = (col < d) ? q_ptr[col] : 0.f;
        acc_reg[e] = 0.f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.f;
    for (int key_pos = start_pos + warp; key_pos < end; key_pos += 8) {
        const T* k_row = k_base + size_t(key_pos) * d;
        float dot = 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float kval = std::is_same_v<T, BF> ? __bfloat162float(k_row[col]) : float(k_row[col]);
                dot = fmaf(q_reg[e], kval, dot);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float next_max = fmaxf(max_score, score);
        float alpha = (sum_exp > 0.f) ? expf(max_score - next_max) : 0.f;
        float weight = expf(score - next_max);
        max_score = next_max;
        sum_exp = sum_exp * alpha + weight;
        const T* v_row = v_base + size_t(key_pos) * d;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float vval = std::is_same_v<T, BF> ? __bfloat162float(v_row[col]) : float(v_row[col]);
                acc_reg[e] = fmaf(weight, vval, acc_reg[e] * alpha);
            }
        }
    }

    if (lane == 0) {
        s_max[warp] = max_score;
        s_sum[warp] = sum_exp;
    }
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc_reg[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        }
        if (attn_sinks) global_max = fmaxf(global_max, attn_sinks[head]);
        float global_sum = attn_sinks ? expf(attn_sinks[head] - global_max) : 0.f;
        float factors[8];
        for (int w = 0; w < 8; ++w) {
            factors[w] = (s_sum[w] > 0.f) ? expf(s_max[w] - global_max) : 0.f;
            global_sum += s_sum[w] * factors[w];
        }
        float inv_sum = (global_sum > 0.f) ? (1.f / global_sum) : 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float total = 0.f;
                for (int w = 0; w < 8; ++w) total = fmaf(s_acc[w * d + col], factors[w], total);
                float scale_out = inv_sum;
                if (use_gate && g_ptr) {
                    float gate_val = g_ptr[col];
                    scale_out *= 1.f / (1.f + expf(-gate_val));
                }
                out_ptr[col] = total * scale_out;
            }
        }
    }
}

// Causal depthwise conv1d (kernel_size=4) + SiLU reading/updating conv_state [conv_dim, 3].
// When single_snap_t >= 0, writes only post-token-single_snap_t state into state_snap at offset 0.
// Otherwise when state_snap is non-null, writes post-token-t state for t in [0, m - 2] into snapshot slots.
__global__ void qwen35_causal_conv1d_silu(const float* in, const float* weight, float* state,
                                          float* out, int m, int conv_dim,
                                          float* state_snap = nullptr, size_t snap_stride = 0,
                                          const int* seg_ids = nullptr, int single_snap_t = -1) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float s0 = state[size_t(ch) * 3 + 0];
    float s1 = state[size_t(ch) * 3 + 1];
    float s2 = state[size_t(ch) * 3 + 2];
    float w0 = weight[size_t(ch) * 4 + 0];
    float w1 = weight[size_t(ch) * 4 + 1];
    float w2 = weight[size_t(ch) * 4 + 2];
    float w3 = weight[size_t(ch) * 4 + 3];
    for (int t = 0; t < m; ++t) {
        if (t > 0 && seg_ids && seg_ids[t] != seg_ids[t - 1]) {
            s0 = 0.f;
            s1 = 0.f;
            s2 = 0.f;
        }
        size_t offset = size_t(t) * conv_dim + ch;
        float cur = in[offset];
        float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        float sig = 1.f / (1.f + expf(-conv));
        out[offset] = conv * sig;
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (state_snap) {
            if (single_snap_t >= 0) {
                if (t == single_snap_t) {
                    float* snap = state_snap + size_t(ch) * 3;
                    snap[0] = s0;
                    snap[1] = s1;
                    snap[2] = s2;
                }
            } else if (t < m - 1) {
                float* snap = state_snap + size_t(t) * snap_stride + size_t(ch) * 3;
                snap[0] = s0;
                snap[1] = s1;
                snap[2] = s2;
            }
        }
    }
    state[size_t(ch) * 3 + 0] = s0;
    state[size_t(ch) * 3 + 1] = s1;
    state[size_t(ch) * 3 + 2] = s2;
}

// Exact FP32 recurrent gated delta rule matching torch_recurrent_gated_delta_rule.
// Grid: (num_v_heads), Block: (head_v_dim) (128 threads for Qwen 3.5).
// State layout: [num_v_heads, head_k_dim, head_v_dim] so threads along j coalesce reads/writes.
// When single_snap_t >= 0, writes only post-token-single_snap_t state into state_snap at offset 0.
// Otherwise when state_snap is non-null, writes post-token-t state for t in [0, m - 2] into snapshot slots.
__global__ void qwen35_gated_delta_net(const float* qkv_act, const float* a_in, const float* b_in,
                                       const float* a_log, const float* dt_bias, float* state,
                                       float* out, int m, int num_k_heads, int num_v_heads,
                                       int head_k_dim, int head_v_dim,
                                       float* state_snap = nullptr, size_t snap_stride = 0,
                                       const int* seg_ids = nullptr, int single_snap_t = -1) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + head_k_dim;
    float* s_red_q = smem + 2 * head_k_dim;
    float* s_red_k = s_red_q + 8;

    const int hv = blockIdx.x;
    const int j = threadIdx.x;
    if (hv >= num_v_heads || j >= head_v_dim) return;

    const int group = num_v_heads / num_k_heads;
    const int hk = hv / group;
    const int key_dim = num_k_heads * head_k_dim;
    const int value_dim = num_v_heads * head_v_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int num_warps = head_v_dim >> 5;
    const float q_dim_scale = rsqrtf(float(head_k_dim));
    const float neg_exp_a = -expf(a_log[hv]);
    const float bias_h = dt_bias[hv];
    const size_t snap_base = size_t(hv) * size_t(head_k_dim) * size_t(head_v_dim) + j;
    float* state_h = state + snap_base;

    for (int t = 0; t < m; ++t) {
        if (t > 0 && seg_ids && seg_ids[t] != seg_ids[t - 1]) {
            for (int i = 0; i < head_k_dim; ++i) state_h[size_t(i) * head_v_dim] = 0.f;
        }
        const float* row = qkv_act + size_t(t) * conv_dim;
        const float* q_ptr = row + size_t(hk) * head_k_dim;
        const float* k_ptr = row + key_dim + size_t(hk) * head_k_dim;
        const float v_val = row[2 * key_dim + size_t(hv) * head_v_dim + j];

        float q_sq = 0.f;
        float k_sq = 0.f;
        for (int i = j; i < head_k_dim; i += head_v_dim) {
            float qv = q_ptr[i];
            float kv = k_ptr[i];
            s_q[i] = qv;
            s_k[i] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
            k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
        }
        if (lane == 0) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
        __syncthreads();
        float total_q = 0.f;
        float total_k = 0.f;
        for (int w = 0; w < num_warps; ++w) {
            total_q += s_red_q[w];
            total_k += s_red_k[w];
        }
        float q_scale = rsqrtf(total_q + 1e-6f) * q_dim_scale;
        float k_scale = rsqrtf(total_k + 1e-6f);
        for (int i = j; i < head_k_dim; i += head_v_dim) {
            s_q[i] *= q_scale;
            s_k[i] *= k_scale;
        }
        __syncthreads();

        float a_val = a_in[size_t(t) * num_v_heads + hv] + bias_h;
        float sp = (a_val > 20.f) ? a_val : log1pf(expf(a_val));
        float decay = expf(neg_exp_a * sp);
        float b_val = b_in[size_t(t) * num_v_heads + hv];
        float beta = 1.f / (1.f + expf(-b_val));

        float kv_mem = 0.f;
        for (int i = 0; i < head_k_dim; ++i) {
            float sval = state_h[size_t(i) * head_v_dim] * decay;
            state_h[size_t(i) * head_v_dim] = sval;
            kv_mem = fmaf(sval, s_k[i], kv_mem);
        }
        float delta = (v_val - kv_mem) * beta;
        float acc = 0.f;
        const bool write_snap = state_snap && (single_snap_t >= 0 ? (t == single_snap_t) : (t < m - 1));
        float* snap_h = write_snap
            ? (single_snap_t >= 0 ? (state_snap + snap_base) : (state_snap + size_t(t) * snap_stride + snap_base))
            : nullptr;
        for (int i = 0; i < head_k_dim; ++i) {
            float sval = fmaf(s_k[i], delta, state_h[size_t(i) * head_v_dim]);
            state_h[size_t(i) * head_v_dim] = sval;
            if (snap_h) {
                snap_h[size_t(i) * head_v_dim] = sval;
            }
            acc = fmaf(sval, s_q[i], acc);
        }
        out[(size_t(t) * num_v_heads + hv) * head_v_dim + j] = acc;
        __syncthreads();
    }
}

// Zero-spill 2-half register-resident gated delta rule for head_k_dim == head_v_dim == 128.
// Grid: (num_v_heads), Block: 256 threads (half_k=0 owns i in [0..63], half_k=1 owns i in [64..127]).
// Each thread keeps 64 state floats in registers so prefill runs with zero local stack spills.
__global__ void __launch_bounds__(256, 2) qwen35_gated_delta_net_kd128_split(
    const float* qkv_act, const float* a_in, const float* b_in,
    const float* a_log, const float* dt_bias, float* state,
    float* out, int m, int num_k_heads, int num_v_heads,
    float* state_snap = nullptr, size_t snap_stride = 0,
    const int* seg_ids = nullptr, int single_snap_t = -1) {
    constexpr int KD = 128;
    constexpr int HALF_K = 64;
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + KD;
    float* s_red_q = smem + 2 * KD;
    float* s_red_k = s_red_q + 8;
    float* s_half = s_red_k + 8;

    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    const int j = tid & 127;
    const int half_k = tid >> 7;
    const int i_base = half_k * HALF_K;
    if (hv >= num_v_heads) return;

    const int group = num_v_heads / num_k_heads;
    const int hk = hv / group;
    const int key_dim = num_k_heads * KD;
    const int value_dim = num_v_heads * KD;
    const int conv_dim = 2 * key_dim + value_dim;
    const int lane = j & 31;
    const int warp = j >> 5;
    const float q_dim_scale = rsqrtf(float(KD));
    const float neg_exp_a = -expf(a_log[hv]);
    const float bias_h = dt_bias[hv];
    const size_t snap_base = size_t(hv) * size_t(KD) * size_t(KD) + j;
    float* state_h = state + snap_base;

    float r_state[HALF_K];
    #pragma unroll
    for (int i = 0; i < HALF_K; ++i) {
        r_state[i] = state_h[size_t(i_base + i) * KD];
    }

    for (int t = 0; t < m; ++t) {
        if (t > 0 && seg_ids && seg_ids[t] != seg_ids[t - 1]) {
            #pragma unroll
            for (int i = 0; i < HALF_K; ++i) r_state[i] = 0.f;
        }
        const float* row = qkv_act + size_t(t) * conv_dim;
        float qv = 0.f;
        float kv = 0.f;
        float v_val = 0.f;
        if (half_k == 0) {
            qv = row[size_t(hk) * KD + j];
            kv = row[key_dim + size_t(hk) * KD + j];
            v_val = row[2 * key_dim + size_t(hv) * KD + j];
            float q_sq = qv * qv;
            float k_sq = kv * kv;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
                k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
            }
            if (lane == 0) {
                s_red_q[warp] = q_sq;
                s_red_k[warp] = k_sq;
            }
        }
        __syncthreads();
        if (half_k == 0) {
            float total_q = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3];
            float total_k = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
            s_q[j] = qv * (rsqrtf(total_q + 1e-6f) * q_dim_scale);
            s_k[j] = kv * rsqrtf(total_k + 1e-6f);
        }
        __syncthreads();

        float a_val = a_in[size_t(t) * num_v_heads + hv] + bias_h;
        float sp = (a_val > 20.f) ? a_val : log1pf(expf(a_val));
        float decay = expf(neg_exp_a * sp);
        float b_val = b_in[size_t(t) * num_v_heads + hv];
        float beta = 1.f / (1.f + expf(-b_val));

        float kv_mem_half = 0.f;
        #pragma unroll
        for (int i = 0; i < HALF_K; ++i) {
            float sval = r_state[i] * decay;
            r_state[i] = sval;
            kv_mem_half = fmaf(sval, s_k[i_base + i], kv_mem_half);
        }
        if (half_k == 1) {
            s_half[j] = kv_mem_half;
        }
        __syncthreads();
        if (half_k == 0) {
            float kv_mem = kv_mem_half + s_half[j];
            s_half[j] = (v_val - kv_mem) * beta;
        }
        __syncthreads();
        const float delta = s_half[j];

        float acc_half = 0.f;
        #pragma unroll
        for (int i = 0; i < HALF_K; ++i) {
            float sval = fmaf(s_k[i_base + i], delta, r_state[i]);
            r_state[i] = sval;
            acc_half = fmaf(sval, s_q[i_base + i], acc_half);
        }
        const bool write_snap = state_snap && (single_snap_t >= 0 ? (t == single_snap_t) : (t < m - 1));
        if (write_snap) {
            float* snap_h = single_snap_t >= 0
                ? (state_snap + snap_base)
                : (state_snap + size_t(t) * snap_stride + snap_base);
            #pragma unroll
            for (int i = 0; i < HALF_K; ++i) {
                snap_h[size_t(i_base + i) * KD] = r_state[i];
            }
        }
        if (half_k == 1) {
            s_half[j] = acc_half;
        }
        __syncthreads();
        if (half_k == 0) {
            out[(size_t(t) * num_v_heads + hv) * KD + j] = acc_half + s_half[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < HALF_K; ++i) {
        state_h[size_t(i_base + i) * KD] = r_state[i];
    }
}

// Per-head 1-centered RMSNorm * SiLU(gate) matching Qwen3_5RMSNormGated.
// Grid: (m, num_v_heads), Block: (head_v_dim) (or power-of-two <= 256).
__global__ void qwen35_rms_norm_gated(const float* x, const float* z, const float* w,
                                      float* out, int num_v_heads, int head_v_dim, float eps) {
    __shared__ float s_sum[8];
    const int row = blockIdx.x;
    const int hv = blockIdx.y;
    const int j = threadIdx.x;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int num_warps = blockDim.x >> 5;
    const size_t base = (size_t(row) * num_v_heads + hv) * head_v_dim;
    float val = (j < head_v_dim) ? x[base + j] : 0.f;
    float sq = val * val;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, offset);
    }
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < num_warps; ++w) total += s_sum[w];
    float inv = rsqrtf(total / float(head_v_dim) + eps);
    if (j < head_v_dim) {
        float g = z[base + j];
        float silu_g = g / (1.f + expf(-g));
        out[base + j] = val * inv * w[j] * silu_g;
    }
}

__global__ void qwen35_add_inplace(float* y, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ void qwen35_concat_halves(const float* a, const float* b, float* out, int m, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * 2 * h;
    if (i >= total) return;
    int row = i / (2 * h);
    int col = i % (2 * h);
    out[i] = (col < h) ? a[size_t(row) * h + col] : b[size_t(row) * h + (col - h)];
}

// Batched single-step partial RoPE where sequences share `pos_dev` or use per-slot `pos_per_slot`.
__global__ void qwen35_partial_rope_batch(const float* in, float* out, const float* rope,
                                          int batch, int base_pos, int heads, int d,
                                          int rotary_dim, const int* pos_dev,
                                          const int* pos_per_slot = nullptr, int max_time = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * heads * d;
    if (i >= total) return;
    int j = i % d;
    if (j >= rotary_dim) {
        out[i] = in[i];
        return;
    }
    int slot = i / (heads * d);
    int pos = pos_per_slot ? pos_per_slot[slot] : (pos_dev ? *pos_dev : base_pos);
    if (max_time > 0 && pos >= max_time) pos = max_time - 1;
    if (pos < 0) pos = 0;
    int half = rotary_dim >> 1;
    int shift = (j < half) ? half : -half;
    int j_half = (j < half) ? j : (j - half);
    float cos_val = rope[size_t(pos) * rotary_dim + j_half];
    float sin_val = rope[size_t(pos) * rotary_dim + j_half + half] * (shift > 0 ? -1.f : 1.f);
    out[i] = cos_val * in[i] + sin_val * in[i + shift];
}

template<class T>
__global__ void qwen35_kv_write_batch(const float* k_rot, const float* v_in,
                                      T* k_cache, T* v_cache, int batch, int base_pos,
                                      int max_time, int kv_heads, int d, const int* pos_dev,
                                      const int* pos_per_slot = nullptr,
                                      const int* active_per_slot = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * kv_heads * d;
    if (i >= total) return;
    int j = i % d;
    int head = (i / d) % kv_heads;
    int slot = i / (kv_heads * d);
    if (active_per_slot && !active_per_slot[slot]) return;
    int pos = pos_per_slot ? pos_per_slot[slot] : (pos_dev ? *pos_dev : base_pos);
    if (pos < 0 || pos >= max_time) return;
    size_t dst = ((size_t(slot) * kv_heads + head) * max_time + pos) * d + j;
    if constexpr (std::is_same_v<T, BF>) {
        k_cache[dst] = __float2bfloat16(k_rot[i]);
        v_cache[dst] = __float2bfloat16(v_in[i]);
    } else {
        k_cache[dst] = k_rot[i];
        v_cache[dst] = v_in[i];
    }
}

template<class T>
__global__ void qwen35_kv_attention_gated_batch(const float* q, const T* k_cache, const T* v_cache,
                                                const float* gate, float* out, int base_pos,
                                                int max_time, int heads, int kv_heads, int d,
                                                const int* pos_dev,
                                                const int* pos_per_slot = nullptr,
                                                const int* active_per_slot = nullptr,
                                                int use_gate = 1, const float* attn_sinks = nullptr,
                                                int window = 0) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int slot = blockIdx.x;
    const int head = blockIdx.y;
    if (active_per_slot && !active_per_slot[slot]) return;
    const int kv_head = head / (heads / kv_heads);
    const int cur_pos = pos_per_slot ? pos_per_slot[slot] : (pos_dev ? *pos_dev : base_pos);
    if (cur_pos < 0 || cur_pos >= max_time) return;
    const int end = cur_pos + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q + (size_t(slot) * heads + head) * d;
    const float* g_ptr = gate + (size_t(slot) * heads + head) * d;
    float* out_ptr = out + (size_t(slot) * heads + head) * d;
    const T* k_base = k_cache + (size_t(slot) * kv_heads + kv_head) * max_time * d;
    const T* v_base = v_cache + (size_t(slot) * kv_heads + kv_head) * max_time * d;

    float q_reg[8];
    float acc_reg[8];
    const int num_elems = (d + 31) >> 5;
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = (col < d) ? q_ptr[col] : 0.f;
        acc_reg[e] = 0.f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.f;
    for (int key_pos = warp; key_pos < end; key_pos += 8) {
        const T* k_row = k_base + size_t(key_pos) * d;
        float dot = 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float kval = std::is_same_v<T, BF> ? __bfloat162float(k_row[col]) : float(k_row[col]);
                dot = fmaf(q_reg[e], kval, dot);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float next_max = fmaxf(max_score, score);
        float alpha = (sum_exp > 0.f) ? expf(max_score - next_max) : 0.f;
        float weight = expf(score - next_max);
        max_score = next_max;
        sum_exp = sum_exp * alpha + weight;
        const T* v_row = v_base + size_t(key_pos) * d;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float vval = std::is_same_v<T, BF> ? __bfloat162float(v_row[col]) : float(v_row[col]);
                acc_reg[e] = fmaf(weight, vval, acc_reg[e] * alpha);
            }
        }
    }

    if (lane == 0) {
        s_max[warp] = max_score;
        s_sum[warp] = sum_exp;
    }
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc_reg[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        }
        if (attn_sinks) global_max = fmaxf(global_max, attn_sinks[head]);
        float global_sum = attn_sinks ? expf(attn_sinks[head] - global_max) : 0.f;
        float factors[8];
        for (int w = 0; w < 8; ++w) {
            factors[w] = (s_sum[w] > 0.f) ? expf(s_max[w] - global_max) : 0.f;
            global_sum += s_sum[w] * factors[w];
        }
        float inv_sum = (global_sum > 0.f) ? (1.f / global_sum) : 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float total = 0.f;
                for (int w = 0; w < 8; ++w) total = fmaf(s_acc[w * d + col], factors[w], total);
                float scale_out = inv_sum;
                if (use_gate && g_ptr) {
                    float gate_val = g_ptr[col];
                    scale_out *= 1.f / (1.f + expf(-gate_val));
                }
                out_ptr[col] = total * scale_out;
            }
        }
    }
}

__global__ void qwen35_causal_conv1d_silu_batch(const float* in, const float* weight,
                                                float* state_all, float* out, int batch,
                                                int conv_dim, int lin_idx, size_t conv_layer_elems,
                                                size_t conv_slot_stride,
                                                const int* active_per_slot = nullptr) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (ch >= conv_dim || slot >= batch) return;
    if (active_per_slot && !active_per_slot[slot]) return;
    float* state = state_all + size_t(slot) * conv_slot_stride +
                   size_t(lin_idx) * conv_layer_elems + size_t(ch) * 3;
    float s0 = state[0];
    float s1 = state[1];
    float s2 = state[2];
    float w0 = weight[size_t(ch) * 4 + 0];
    float w1 = weight[size_t(ch) * 4 + 1];
    float w2 = weight[size_t(ch) * 4 + 2];
    float w3 = weight[size_t(ch) * 4 + 3];
    size_t offset = size_t(slot) * conv_dim + ch;
    float cur = in[offset];
    float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    float sig = 1.f / (1.f + expf(-conv));
    out[offset] = conv * sig;
    state[0] = s1;
    state[1] = s2;
    state[2] = cur;
}

__global__ void qwen35_gated_delta_net_batch(const float* qkv_act, const float* a_in,
                                             const float* b_in, const float* a_log,
                                             const float* dt_bias, float* state_all, float* out,
                                             int batch, int num_k_heads, int num_v_heads,
                                             int head_k_dim, int head_v_dim, int lin_idx,
                                             size_t ssm_layer_elems, size_t ssm_slot_stride,
                                             const int* active_per_slot = nullptr) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + head_k_dim;
    float* s_red_q = smem + 2 * head_k_dim;
    float* s_red_k = s_red_q + 8;

    const int hv = blockIdx.x;
    const int slot = blockIdx.y;
    const int j = threadIdx.x;
    if (hv >= num_v_heads || slot >= batch || j >= head_v_dim) return;
    if (active_per_slot && !active_per_slot[slot]) return;

    const int group = num_v_heads / num_k_heads;
    const int hk = hv / group;
    const int key_dim = num_k_heads * head_k_dim;
    const int value_dim = num_v_heads * head_v_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int num_warps = head_v_dim >> 5;
    const float q_dim_scale = rsqrtf(float(head_k_dim));
    const float neg_exp_a = -expf(a_log[hv]);
    const float bias_h = dt_bias[hv];
    float* state_h = state_all + size_t(slot) * ssm_slot_stride +
                     size_t(lin_idx) * ssm_layer_elems +
                     size_t(hv) * size_t(head_k_dim) * size_t(head_v_dim) + j;

    const float* row = qkv_act + size_t(slot) * conv_dim;
    const float* q_ptr = row + size_t(hk) * head_k_dim;
    const float* k_ptr = row + key_dim + size_t(hk) * head_k_dim;
    const float v_val = row[2 * key_dim + size_t(hv) * head_v_dim + j];

    float q_sq = 0.f;
    float k_sq = 0.f;
    for (int i = j; i < head_k_dim; i += head_v_dim) {
        float qv = q_ptr[i];
        float kv = k_ptr[i];
        s_q[i] = qv;
        s_k[i] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
        k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
    }
    if (lane == 0) {
        s_red_q[warp] = q_sq;
        s_red_k[warp] = k_sq;
    }
    __syncthreads();
    float total_q = 0.f;
    float total_k = 0.f;
    for (int w = 0; w < num_warps; ++w) {
        total_q += s_red_q[w];
        total_k += s_red_k[w];
    }
    float q_scale = rsqrtf(total_q + 1e-6f) * q_dim_scale;
    float k_scale = rsqrtf(total_k + 1e-6f);
    for (int i = j; i < head_k_dim; i += head_v_dim) {
        s_q[i] *= q_scale;
        s_k[i] *= k_scale;
    }
    __syncthreads();

    float a_val = a_in[size_t(slot) * num_v_heads + hv] + bias_h;
    float sp = (a_val > 20.f) ? a_val : log1pf(expf(a_val));
    float decay = expf(neg_exp_a * sp);
    float b_val = b_in[size_t(slot) * num_v_heads + hv];
    float beta = 1.f / (1.f + expf(-b_val));

    float kv_mem = 0.f;
    for (int i = 0; i < head_k_dim; ++i) {
        float sval = state_h[size_t(i) * head_v_dim] * decay;
        state_h[size_t(i) * head_v_dim] = sval;
        kv_mem = fmaf(sval, s_k[i], kv_mem);
    }
    float delta = (v_val - kv_mem) * beta;
    float acc = 0.f;
    for (int i = 0; i < head_k_dim; ++i) {
        float sval = fmaf(s_k[i], delta, state_h[size_t(i) * head_v_dim]);
        state_h[size_t(i) * head_v_dim] = sval;
        acc = fmaf(sval, s_q[i], acc);
    }
    out[(size_t(slot) * num_v_heads + hv) * head_v_dim + j] = acc;
}

__global__ void qwen35_gather_bf16(const int* ids, const BF* table, float* out, int n, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __bfloat162float(table[size_t(ids[i / h]) * h + (i % h)]);
}

__global__ void qwen35_gather_f32(const int* ids, const float* table, float* out, int n, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = table[size_t(ids[i / h]) * h + (i % h)];
}

__global__ void qwen35_bf16_to_f32_copy(const BF* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void qwen35_f32_to_bf16_copy(const float* src, BF* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void qwen35_split_q_gate_bwd(const float* dq, const float* dgate, float* dq_raw,
                                        int m, int heads, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * heads * d;
    if (i >= total) return;
    int j = i % d;
    int row_head = i / d;
    size_t dst_base = size_t(row_head) * size_t(2 * d);
    dq_raw[dst_base + j] = dq[i];
    dq_raw[dst_base + d + j] = dgate[i];
}

__global__ void qwen35_partial_rope_bwd(const float* dout, float* din, const float* rope,
                                        int m, int base_pos, int heads, int d, int rotary_dim,
                                        const int* positions_arr = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * heads * d;
    if (i >= total) return;
    int j = i % d;
    if (j >= rotary_dim) {
        din[i] = dout[i];
        return;
    }
    int row = i / (heads * d);
    int pos = positions_arr ? positions_arr[row] : (base_pos + row);
    int half = rotary_dim >> 1;
    int shift = (j < half) ? half : -half;
    int j_half = (j < half) ? j : (j - half);
    float cos_val = rope[size_t(pos) * rotary_dim + j_half];
    float sin_val = rope[size_t(pos) * rotary_dim + j_half + half] * (shift > 0 ? -1.f : 1.f);
    din[i] = cos_val * dout[i] - sin_val * dout[i + shift];
}

__global__ void qwen35_attn_fwd_train(const float* q, const float* k, const float* v,
                                      const float* gate, float* attn_raw, float* attn_out,
                                      float* lse, int T, int heads, int kv_heads, int d,
                                      const int* seg_ids = nullptr) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int end = q_row + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));
    const int num_elems = (d + 31) >> 5;

    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const float* g_ptr = gate + (size_t(q_row) * heads + head) * d;
    float* raw_ptr = attn_raw + (size_t(q_row) * heads + head) * d;
    float* out_ptr = attn_out + (size_t(q_row) * heads + head) * d;

    float q_reg[8];
    float acc_reg[8];
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = (col < d) ? q_ptr[col] : 0.f;
        acc_reg[e] = 0.f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.f;
    const int q_seg = seg_ids ? seg_ids[q_row] : 0;
    for (int key_pos = warp; key_pos < end; key_pos += 8) {
        if (seg_ids && seg_ids[key_pos] != q_seg) continue;
        const float* k_row = k + (size_t(key_pos) * kv_heads + kv_head) * d;
        float dot = 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dot = fmaf(q_reg[e], k_row[col], dot);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float next_max = fmaxf(max_score, score);
        float alpha = (sum_exp > 0.f) ? expf(max_score - next_max) : 0.f;
        float weight = expf(score - next_max);
        max_score = next_max;
        sum_exp = sum_exp * alpha + weight;
        const float* v_row = v + (size_t(key_pos) * kv_heads + kv_head) * d;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) acc_reg[e] = fmaf(weight, v_row[col], acc_reg[e] * alpha);
        }
    }

    if (lane == 0) {
        s_max[warp] = max_score;
        s_sum[warp] = sum_exp;
    }
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = acc_reg[e];
    }
    __syncthreads();

    if (warp == 0) {
        float global_max = -FLT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) global_max = fmaxf(global_max, s_max[w]);
        }
        float global_sum = 0.f;
        float factors[8];
        for (int w = 0; w < 8; ++w) {
            factors[w] = (s_sum[w] > 0.f) ? expf(s_max[w] - global_max) : 0.f;
            global_sum += s_sum[w] * factors[w];
        }
        if (lane == 0) lse[size_t(q_row) * heads + head] = global_max + logf(global_sum);
        float inv_sum = (global_sum > 0.f) ? (1.f / global_sum) : 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float total = 0.f;
                for (int w = 0; w < 8; ++w) total = fmaf(s_acc[w * d + col], factors[w], total);
                float raw_val = total * inv_sum;
                float sig = 1.f / (1.f + expf(-g_ptr[col]));
                raw_ptr[col] = raw_val;
                out_ptr[col] = raw_val * sig;
            }
        }
    }
}

__global__ void qwen35_attn_gate_bwd(const float* d_out, const float* attn_raw, const float* gate,
                                     float* d_raw, float* d_gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.f / (1.f + expf(-g));
    float dy = d_out[i];
    d_raw[i] = dy * sig;
    d_gate[i] = dy * attn_raw[i] * sig * (1.f - sig);
}

__global__ void qwen35_attn_dq(const float* q, const float* k, const float* v,
                               const float* attn_raw, const float* lse, const float* d_raw,
                               float* dq, float* D_out, int T, int heads, int kv_heads, int d,
                               const int* seg_ids = nullptr) {
    extern __shared__ float smem[];
    float* s_acc = smem + 8;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));
    const int num_elems = (d + 31) >> 5;

    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const float* dr_ptr = d_raw + (size_t(q_row) * heads + head) * d;
    const float* ar_ptr = attn_raw + (size_t(q_row) * heads + head) * d;
    float* dq_ptr = dq + (size_t(q_row) * heads + head) * d;
    const float lse_val = lse[size_t(q_row) * heads + head];

    float q_reg[8];
    float dr_reg[8];
    float dq_acc[8];
    float d_local = 0.f;
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        q_reg[e] = (col < d) ? q_ptr[col] : 0.f;
        dr_reg[e] = (col < d) ? dr_ptr[col] : 0.f;
        dq_acc[e] = 0.f;
        if (col < d) d_local = fmaf(dr_reg[e], ar_ptr[col], d_local);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d_local += __shfl_xor_sync(0xffffffff, d_local, offset);
    }
    // Every warp holds the full dot product across all d columns via col = lane + e * 32.
    const float D_val = d_local;
    if (threadIdx.x == 0) D_out[size_t(q_row) * heads + head] = D_val;

    const int q_seg = seg_ids ? seg_ids[q_row] : 0;
    for (int key_pos = warp; key_pos <= q_row; key_pos += 8) {
        if (seg_ids && seg_ids[key_pos] != q_seg) continue;
        const float* k_row = k + (size_t(key_pos) * kv_heads + kv_head) * d;
        const float* v_row = v + (size_t(key_pos) * kv_heads + kv_head) * d;
        float dot_qk = 0.f;
        float dot_dv = 0.f;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                dot_qk = fmaf(q_reg[e], k_row[col], dot_qk);
                dot_dv = fmaf(dr_reg[e], v_row[col], dot_dv);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_qk += __shfl_xor_sync(0xffffffff, dot_qk, offset);
            dot_dv += __shfl_xor_sync(0xffffffff, dot_dv, offset);
        }
        float prob = expf(dot_qk * scale - lse_val);
        float ds = prob * (dot_dv - D_val) * scale;
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dq_acc[e] = fmaf(ds, k_row[col], dq_acc[e]);
        }
    }
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_acc[warp * d + col] = dq_acc[e];
    }
    __syncthreads();
    if (warp == 0) {
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float total = 0.f;
                for (int w = 0; w < 8; ++w) total += s_acc[w * d + col];
                dq_ptr[col] = total;
            }
        }
    }
}

__global__ void qwen35_attn_dkv(const float* q, const float* k, const float* v,
                                const float* lse, const float* D_in, const float* d_raw,
                                float* dk, float* dv, int T, int heads, int kv_heads, int d,
                                const int* seg_ids = nullptr) {
    extern __shared__ float smem[];
    float* s_dk = smem;
    float* s_dv = smem + 8 * d;

    const int key_pos = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int group = heads / kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));
    const int num_elems = (d + 31) >> 5;

    const float* k_ptr = k + (size_t(key_pos) * kv_heads + kv_head) * d;
    const float* v_ptr = v + (size_t(key_pos) * kv_heads + kv_head) * d;
    float* dk_ptr = dk + (size_t(key_pos) * kv_heads + kv_head) * d;
    float* dv_ptr = dv + (size_t(key_pos) * kv_heads + kv_head) * d;

    float k_reg[8];
    float v_reg[8];
    float dk_acc[8];
    float dv_acc[8];
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        k_reg[e] = (col < d) ? k_ptr[col] : 0.f;
        v_reg[e] = (col < d) ? v_ptr[col] : 0.f;
        dk_acc[e] = 0.f;
        dv_acc[e] = 0.f;
    }

    const int key_seg = seg_ids ? seg_ids[key_pos] : 0;
    for (int h_off = 0; h_off < group; ++h_off) {
        const int head = kv_head * group + h_off;
        for (int q_row = key_pos + warp; q_row < T; q_row += 8) {
            if (seg_ids && seg_ids[q_row] != key_seg) continue;
            const float* q_row_ptr = q + (size_t(q_row) * heads + head) * d;
            const float* dr_row_ptr = d_raw + (size_t(q_row) * heads + head) * d;
            float dot_qk = 0.f;
            float dot_dv = 0.f;
            for (int e = 0; e < num_elems; ++e) {
                int col = lane + e * 32;
                if (col < d) {
                    dot_qk = fmaf(q_row_ptr[col], k_reg[e], dot_qk);
                    dot_dv = fmaf(dr_row_ptr[col], v_reg[e], dot_dv);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot_qk += __shfl_xor_sync(0xffffffff, dot_qk, offset);
                dot_dv += __shfl_xor_sync(0xffffffff, dot_dv, offset);
            }
            const float lse_val = lse[size_t(q_row) * heads + head];
            const float D_val = D_in[size_t(q_row) * heads + head];
            const float prob = expf(dot_qk * scale - lse_val);
            const float ds = prob * (dot_dv - D_val) * scale;
            for (int e = 0; e < num_elems; ++e) {
                int col = lane + e * 32;
                if (col < d) {
                    dv_acc[e] = fmaf(prob, dr_row_ptr[col], dv_acc[e]);
                    dk_acc[e] = fmaf(ds, q_row_ptr[col], dk_acc[e]);
                }
            }
        }
    }
    for (int e = 0; e < num_elems; ++e) {
        int col = lane + e * 32;
        if (col < d) {
            s_dk[warp * d + col] = dk_acc[e];
            s_dv[warp * d + col] = dv_acc[e];
        }
    }
    __syncthreads();
    if (warp == 0) {
        for (int e = 0; e < num_elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float sum_k = 0.f;
                float sum_v = 0.f;
                for (int w = 0; w < 8; ++w) {
                    sum_k += s_dk[w * d + col];
                    sum_v += s_dv[w * d + col];
                }
                dk_ptr[col] = sum_k;
                dv_ptr[col] = sum_v;
            }
        }
    }
}

__global__ void qwen35_rms_norm_gated_bwd(const float* x, const float* z, const float* w,
                                          const float* dy, float* dx, float* dz,
                                          int num_v_heads, int head_v_dim, float eps) {
    __shared__ float s_sum[8];
    __shared__ float s_dot[8];
    const int row = blockIdx.x;
    const int hv = blockIdx.y;
    const int j = threadIdx.x;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int num_warps = blockDim.x >> 5;
    const size_t base = (size_t(row) * num_v_heads + hv) * head_v_dim;
    float val = (j < head_v_dim) ? x[base + j] : 0.f;
    float sq = val * val;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, offset);
    }
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    float total_sq = 0.f;
    for (int wk = 0; wk < num_warps; ++wk) total_sq += s_sum[wk];
    float inv = rsqrtf(total_sq / float(head_v_dim) + eps);

    float g = (j < head_v_dim) ? z[base + j] : 0.f;
    float dy_val = (j < head_v_dim) ? dy[base + j] : 0.f;
    float w_val = (j < head_v_dim) ? w[j] : 0.f;
    float sig = 1.f / (1.f + expf(-g));
    float silu_g = g * sig;
    float dsilu_g = sig * (1.f + g * (1.f - sig));
    float d_norm = dy_val * silu_g;
    float local_dot = d_norm * w_val * val;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_dot += __shfl_xor_sync(0xffffffff, local_dot, offset);
    }
    if (lane == 0) s_dot[warp] = local_dot;
    __syncthreads();
    float total_dot = 0.f;
    for (int wk = 0; wk < num_warps; ++wk) total_dot += s_dot[wk];
    float mean_dot = total_dot / float(head_v_dim);
    if (j < head_v_dim) {
        dz[base + j] = dy_val * (val * inv * w_val) * dsilu_g;
        dx[base + j] = inv * (d_norm * w_val - val * (inv * inv * mean_dot));
    }
}

__global__ void qwen35_conv1d_silu_bwd_du(const float* in, const float* weight, const float* dout,
                                          float* du, int T, int conv_dim,
                                          const int* seg_ids = nullptr) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float w0 = weight[size_t(ch) * 4 + 0];
    float w1 = weight[size_t(ch) * 4 + 1];
    float w2 = weight[size_t(ch) * 4 + 2];
    float w3 = weight[size_t(ch) * 4 + 3];
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    for (int t = 0; t < T; ++t) {
        if (t > 0 && seg_ids && seg_ids[t] != seg_ids[t - 1]) {
            s0 = 0.f;
            s1 = 0.f;
            s2 = 0.f;
        }
        size_t offset = size_t(t) * conv_dim + ch;
        float cur = in[offset];
        float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        float sig = 1.f / (1.f + expf(-conv));
        float dsilu = sig * (1.f + conv * (1.f - sig));
        du[offset] = dout[offset] * dsilu;
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

__global__ void qwen35_conv1d_silu_bwd_dx(const float* du, const float* weight, float* din,
                                          int T, int conv_dim, const int* seg_ids = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * conv_dim;
    if (i >= total) return;
    int t = i / conv_dim;
    int ch = i % conv_dim;
    float w0 = weight[size_t(ch) * 4 + 0];
    float w1 = weight[size_t(ch) * 4 + 1];
    float w2 = weight[size_t(ch) * 4 + 2];
    float w3 = weight[size_t(ch) * 4 + 3];
    const int my_seg = seg_ids ? seg_ids[t] : 0;
    float sum = w3 * du[i];
    if (t + 1 < T && (!seg_ids || seg_ids[t + 1] == my_seg))
        sum = fmaf(w2, du[size_t(t + 1) * conv_dim + ch], sum);
    if (t + 2 < T && (!seg_ids || seg_ids[t + 2] == my_seg))
        sum = fmaf(w1, du[size_t(t + 2) * conv_dim + ch], sum);
    if (t + 3 < T && (!seg_ids || seg_ids[t + 3] == my_seg))
        sum = fmaf(w0, du[size_t(t + 3) * conv_dim + ch], sum);
    din[i] = sum;
}

__global__ void qwen35_gated_delta_net_fwd_ckpt(
    const float* qkv_act, const float* a_in, const float* b_in,
    const float* a_log, const float* dt_bias, float* state, float* out,
    float* state_ckpts, size_t ckpt_stride, int ckpt_every,
    int T, int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,
    const int* seg_ids = nullptr) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + head_k_dim;
    float* s_red_q = smem + 2 * head_k_dim;
    float* s_red_k = s_red_q + 8;

    const int hv = blockIdx.x;
    const int j = threadIdx.x;
    if (hv >= num_v_heads || j >= head_v_dim) return;

    const int group = num_v_heads / num_k_heads;
    const int hk = hv / group;
    const int key_dim = num_k_heads * head_k_dim;
    const int value_dim = num_v_heads * head_v_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int num_warps = head_v_dim >> 5;
    const float q_dim_scale = rsqrtf(float(head_k_dim));
    const float neg_exp_a = -expf(a_log[hv]);
    const float bias_h = dt_bias[hv];
    const size_t h_base = size_t(hv) * size_t(head_k_dim) * size_t(head_v_dim) + j;
    float* state_h = state + h_base;

    for (int i = 0; i < head_k_dim; ++i) state_h[size_t(i) * head_v_dim] = 0.f;

    for (int t = 0; t < T; ++t) {
        if (t > 0 && seg_ids && seg_ids[t] != seg_ids[t - 1]) {
            for (int i = 0; i < head_k_dim; ++i) state_h[size_t(i) * head_v_dim] = 0.f;
        }
        if ((t % ckpt_every) == 0) {
            float* ckpt_h = state_ckpts + size_t(t / ckpt_every) * ckpt_stride + h_base;
            for (int i = 0; i < head_k_dim; ++i) {
                ckpt_h[size_t(i) * head_v_dim] = state_h[size_t(i) * head_v_dim];
            }
        }
        const float* row = qkv_act + size_t(t) * conv_dim;
        const float* q_ptr = row + size_t(hk) * head_k_dim;
        const float* k_ptr = row + key_dim + size_t(hk) * head_k_dim;
        const float v_val = row[2 * key_dim + size_t(hv) * head_v_dim + j];

        float q_sq = 0.f, k_sq = 0.f;
        for (int i = j; i < head_k_dim; i += head_v_dim) {
            float qv = q_ptr[i];
            float kv = k_ptr[i];
            s_q[i] = qv;
            s_k[i] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
            k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
        }
        if (lane == 0) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
        __syncthreads();
        float total_q = 0.f, total_k = 0.f;
        for (int w = 0; w < num_warps; ++w) {
            total_q += s_red_q[w];
            total_k += s_red_k[w];
        }
        float q_scale = rsqrtf(total_q + 1e-6f) * q_dim_scale;
        float k_scale = rsqrtf(total_k + 1e-6f);
        for (int i = j; i < head_k_dim; i += head_v_dim) {
            s_q[i] *= q_scale;
            s_k[i] *= k_scale;
        }
        __syncthreads();

        float a_val = a_in[size_t(t) * num_v_heads + hv] + bias_h;
        float sp = (a_val > 20.f) ? a_val : log1pf(expf(a_val));
        float decay = expf(neg_exp_a * sp);
        float b_val = b_in[size_t(t) * num_v_heads + hv];
        float beta = 1.f / (1.f + expf(-b_val));

        float kv_mem = 0.f;
        for (int i = 0; i < head_k_dim; ++i) {
            float sval = state_h[size_t(i) * head_v_dim] * decay;
            state_h[size_t(i) * head_v_dim] = sval;
            kv_mem = fmaf(sval, s_k[i], kv_mem);
        }
        float delta = (v_val - kv_mem) * beta;
        float acc = 0.f;
        for (int i = 0; i < head_k_dim; ++i) {
            float sval = fmaf(s_k[i], delta, state_h[size_t(i) * head_v_dim]);
            state_h[size_t(i) * head_v_dim] = sval;
            acc = fmaf(sval, s_q[i], acc);
        }
        out[(size_t(t) * num_v_heads + hv) * head_v_dim + j] = acc;
        __syncthreads();
    }
}

__global__ void qwen35_gated_delta_net_bwd(
    const float* qkv_act, const float* a_in, const float* b_in,
    const float* a_log, const float* dt_bias, const float* state_ckpts,
    const float* d_out, float* S_chunk, float* dS_buf,
    float* d_qkv_act, float* da_out, float* db_out,
    size_t ckpt_stride, int ckpt_every,
    int T, int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim,
    const int* seg_ids = nullptr) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + head_k_dim;
    float* s_dq = s_k + head_k_dim;
    float* s_dk = s_dq + head_k_dim;
    float* s_red0 = s_dk + head_k_dim;
    float* s_red1 = s_red0 + 8;

    const int hv = blockIdx.x;
    const int j = threadIdx.x;
    if (hv >= num_v_heads || j >= head_v_dim) return;

    const int group = num_v_heads / num_k_heads;
    const int hk = hv / group;
    const int key_dim = num_k_heads * head_k_dim;
    const int value_dim = num_v_heads * head_v_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const int lane = j & 31;
    const int warp = j >> 5;
    const int num_warps = head_v_dim >> 5;
    const float q_dim_scale = rsqrtf(float(head_k_dim));
    const float neg_exp_a = -expf(a_log[hv]);
    const float bias_h = dt_bias[hv];
    const size_t head_elems = size_t(head_k_dim) * size_t(head_v_dim);
    const size_t h_base = size_t(hv) * head_elems + j;
    const size_t slot_stride = size_t(num_v_heads) * head_elems;
    float* dS_h = dS_buf + h_base;

    auto warp_sum = [&](float val) -> float {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xffffffff, val, offset);
        }
        return val;
    };
    auto block_sum_pair = [&](float v0, float v1, float& out0, float& out1) {
        v0 = warp_sum(v0);
        v1 = warp_sum(v1);
        if (lane == 0) {
            s_red0[warp] = v0;
            s_red1[warp] = v1;
        }
        __syncthreads();
        float t0 = 0.f, t1 = 0.f;
        for (int w = 0; w < num_warps; ++w) {
            t0 += s_red0[w];
            t1 += s_red1[w];
        }
        __syncthreads();
        out0 = t0;
        out1 = t1;
    };
    auto block_sum = [&](float v0) -> float {
        v0 = warp_sum(v0);
        if (lane == 0) s_red0[warp] = v0;
        __syncthreads();
        float t0 = 0.f;
        for (int w = 0; w < num_warps; ++w) t0 += s_red0[w];
        __syncthreads();
        return t0;
    };

    const int num_chunks = (T + ckpt_every - 1) / ckpt_every;
    for (int c = num_chunks - 1; c >= 0; --c) {
        const int t0 = c * ckpt_every;
        const int t1 = min(T, t0 + ckpt_every);
        const float* ckpt_h = state_ckpts + size_t(c) * ckpt_stride + h_base;
        float* s0_ptr = S_chunk + h_base;
        for (int i = 0; i < head_k_dim; ++i) {
            s0_ptr[size_t(i) * head_v_dim] = ckpt_h[size_t(i) * head_v_dim];
        }
        // Forward replay storing S_t at slot (t - t0) and S_{t+1} at slot (t - t0 + 1).
        for (int t = t0; t < t1; ++t) {
            const int local = t - t0;
            float* s_cur = S_chunk + size_t(local) * slot_stride + h_base;
            float* s_nxt = S_chunk + size_t(local + 1) * slot_stride + h_base;
            const bool seg_reset = (t > 0 && seg_ids && seg_ids[t] != seg_ids[t - 1]);
            const float* row = qkv_act + size_t(t) * conv_dim;
            const float* q_ptr = row + size_t(hk) * head_k_dim;
            const float* k_ptr = row + key_dim + size_t(hk) * head_k_dim;
            const float v_val = row[2 * key_dim + size_t(hv) * head_v_dim + j];

            float q_sq = 0.f, k_sq = 0.f;
            for (int i = j; i < head_k_dim; i += head_v_dim) {
                float qv = q_ptr[i];
                float kv = k_ptr[i];
                s_q[i] = qv;
                s_k[i] = kv;
                q_sq = fmaf(qv, qv, q_sq);
                k_sq = fmaf(kv, kv, k_sq);
            }
            float total_q = 0.f, total_k = 0.f;
            block_sum_pair(q_sq, k_sq, total_q, total_k);
            float k_scale = rsqrtf(total_k + 1e-6f);
            for (int i = j; i < head_k_dim; i += head_v_dim) s_k[i] *= k_scale;
            __syncthreads();

            float a_val = a_in[size_t(t) * num_v_heads + hv] + bias_h;
            float sp = (a_val > 20.f) ? a_val : log1pf(expf(a_val));
            float decay = expf(neg_exp_a * sp);
            float b_val = b_in[size_t(t) * num_v_heads + hv];
            float beta = 1.f / (1.f + expf(-b_val));

            float kv_mem = 0.f;
            for (int i = 0; i < head_k_dim; ++i) {
                float s_val = seg_reset ? 0.f : s_cur[size_t(i) * head_v_dim];
                kv_mem = fmaf(s_val * decay, s_k[i], kv_mem);
            }
            float delta = (v_val - kv_mem) * beta;
            for (int i = 0; i < head_k_dim; ++i) {
                float s_val = seg_reset ? 0.f : s_cur[size_t(i) * head_v_dim];
                s_nxt[size_t(i) * head_v_dim] = fmaf(s_k[i], delta, s_val * decay);
            }
            __syncthreads();
        }

        // Backward sweep over chunk [t1 - 1 .. t0].
        for (int t = t1 - 1; t >= t0; --t) {
            const int local = t - t0;
            const float* s_cur = S_chunk + size_t(local) * slot_stride + h_base;
            const float* s_nxt = S_chunk + size_t(local + 1) * slot_stride + h_base;
            const bool seg_reset = (t > 0 && seg_ids && seg_ids[t] != seg_ids[t - 1]);
            const float* row = qkv_act + size_t(t) * conv_dim;
            const float* q_ptr = row + size_t(hk) * head_k_dim;
            const float* k_ptr = row + key_dim + size_t(hk) * head_k_dim;
            const float v_val = row[2 * key_dim + size_t(hv) * head_v_dim + j];
            const float do_val = d_out[(size_t(t) * num_v_heads + hv) * head_v_dim + j];

            float q_sq = 0.f, k_sq = 0.f;
            for (int i = j; i < head_k_dim; i += head_v_dim) {
                float qv = q_ptr[i];
                float kv = k_ptr[i];
                s_q[i] = qv;
                s_k[i] = kv;
                q_sq = fmaf(qv, qv, q_sq);
                k_sq = fmaf(kv, kv, k_sq);
            }
            float total_q = 0.f, total_k = 0.f;
            block_sum_pair(q_sq, k_sq, total_q, total_k);
            float q_scale = rsqrtf(total_q + 1e-6f) * q_dim_scale;
            float k_scale = rsqrtf(total_k + 1e-6f);
            for (int i = j; i < head_k_dim; i += head_v_dim) {
                s_q[i] *= q_scale;
                s_k[i] *= k_scale;
            }
            __syncthreads();

            float a_val = a_in[size_t(t) * num_v_heads + hv] + bias_h;
            float sp = (a_val > 20.f) ? a_val : log1pf(expf(a_val));
            float decay = expf(neg_exp_a * sp);
            float sig_a = 1.f / (1.f + expf(-a_val));
            float b_val = b_in[size_t(t) * num_v_heads + hv];
            float beta = 1.f / (1.f + expf(-b_val));

            float kv_mem = 0.f;
            for (int i = 0; i < head_k_dim; ++i) {
                float s_cur_val = seg_reset ? 0.f : s_cur[size_t(i) * head_v_dim];
                kv_mem = fmaf(s_cur_val * decay, s_k[i], kv_mem);
            }
            float diff = v_val - kv_mem;
            float delta = diff * beta;

            // Compute dq_norm[i] = sum_j S_next[i, j] * do[j] and accumulate d_delta[j].
            float d_delta = 0.f;
            for (int i = 0; i < head_k_dim; ++i) {
                float s_next_val = s_nxt[size_t(i) * head_v_dim];
                float dq_i = warp_sum(s_next_val * do_val);
                if (lane == 0) s_red0[warp] = dq_i;
                __syncthreads();
                if (j == 0) {
                    float sum_dq = 0.f;
                    for (int w = 0; w < num_warps; ++w) sum_dq += s_red0[w];
                    s_dq[i] = sum_dq;
                }
                float dS_tot = fmaf(s_q[i], do_val, dS_h[size_t(i) * head_v_dim]);
                d_delta = fmaf(dS_tot, s_k[i], d_delta);
                __syncthreads();
            }

            float dv_val = beta * d_delta;
            float dm_val = -beta * d_delta;
            d_qkv_act[size_t(t) * conv_dim + 2 * key_dim + size_t(hv) * head_v_dim + j] = dv_val;
            float d_beta = block_sum(d_delta * diff);
            if (j == 0) {
                db_out[size_t(t) * num_v_heads + hv] = d_beta * beta * (1.f - beta);
            }

            float dg_local = 0.f;
            for (int i = 0; i < head_k_dim; ++i) {
                float s_cur_val = seg_reset ? 0.f : s_cur[size_t(i) * head_v_dim];
                float dS_tot = fmaf(s_q[i], do_val, dS_h[size_t(i) * head_v_dim]);
                float dS_decayed = fmaf(s_k[i], dm_val, dS_tot);
                dg_local = fmaf(dS_decayed, s_cur_val, dg_local);
                float dk_i = warp_sum(fmaf(dS_tot, delta, decay * s_cur_val * dm_val));
                if (lane == 0) s_red0[warp] = dk_i;
                dS_h[size_t(i) * head_v_dim] = decay * dS_decayed;
                __syncthreads();
                if (j == 0) {
                    float sum_dk = 0.f;
                    for (int w = 0; w < num_warps; ++w) sum_dk += s_red0[w];
                    s_dk[i] = sum_dk;
                }
                __syncthreads();
            }
            float dg = block_sum(dg_local);
            if (j == 0) {
                da_out[size_t(t) * num_v_heads + hv] = dg * decay * neg_exp_a * sig_a;
            }

            // Backprop L2 normalization for q and k (atomicAdd handles GVA num_v_heads > num_k_heads).
            float dot_q_local = 0.f, dot_k_local = 0.f;
            for (int i = j; i < head_k_dim; i += head_v_dim) {
                dot_q_local = fmaf(s_dq[i], s_q[i], dot_q_local);
                dot_k_local = fmaf(s_dk[i], s_k[i], dot_k_local);
            }
            float dot_q = 0.f, dot_k = 0.f;
            block_sum_pair(dot_q_local, dot_k_local, dot_q, dot_k);
            float q_corr = dot_q / (total_q + 1e-6f);
            float k_corr = dot_k / (total_k + 1e-6f);
            float* dq_out = d_qkv_act + size_t(t) * conv_dim + size_t(hk) * head_k_dim;
            float* dk_out = d_qkv_act + size_t(t) * conv_dim + key_dim + size_t(hk) * head_k_dim;
            for (int i = j; i < head_k_dim; i += head_v_dim) {
                atomicAdd(dq_out + i, fmaf(q_scale, s_dq[i], -q_corr * q_ptr[i]));
                atomicAdd(dk_out + i, fmaf(k_scale, s_dk[i], -k_corr * k_ptr[i]));
            }
            if (seg_reset) {
                for (int i = 0; i < head_k_dim; ++i) dS_h[size_t(i) * head_v_dim] = 0.f;
            }
            __syncthreads();
        }
    }
}

__global__ void qwen35_ce_loss_grad(const float* logits, const int* labels, float inv_norm,
                                    int vocab, BF* compact_grad, float* grad_f32, float* out_loss) {
    int row = blockIdx.x;
    int y = labels[row];
    logits += size_t(row) * vocab;
    if (compact_grad) compact_grad += size_t(row) * vocab;
    if (grad_f32) grad_f32 += size_t(row) * vocab;
    if (y < 0) {
        if (compact_grad) {
            for (int j = threadIdx.x; j < vocab; j += threads) {
                compact_grad[j] = __float2bfloat16(0.f);
            }
        }
        if (grad_f32) {
            for (int j = threadIdx.x; j < vocab; j += threads) grad_f32[j] = 0.f;
        }
        if (!threadIdx.x) out_loss[row] = 0.f;
        return;
    }
    float hi = -FLT_MAX;
    for (int j = threadIdx.x; j < vocab; j += threads) hi = fmaxf(hi, logits[j]);
    hi = reduce<true>(hi);
    float z = 0.f;
    for (int j = threadIdx.x; j < vocab; j += threads) z += expf(logits[j] - hi);
    z = reduce(z);
    if (!threadIdx.x) out_loss[row] = logf(z) + (hi - logits[y]);
    if (compact_grad) {
        for (int j = threadIdx.x; j < vocab; j += threads) {
            float prob = expf(logits[j] - hi) / z;
            compact_grad[j] = __float2bfloat16((prob - float(j == y)) * inv_norm);
        }
    }
    if (grad_f32) {
        for (int j = threadIdx.x; j < vocab; j += threads) {
            float prob = expf(logits[j] - hi) / z;
            grad_f32[j] = (prob - float(j == y)) * inv_norm;
        }
    }
}

__global__ void qwen35_chunk_token_logprobs(const float* logits, const int* labels,
                                            int vocab, float* out_logp) {
    int row = blockIdx.x;
    int y = labels[row];
    if (y < 0) {
        if (!threadIdx.x) out_logp[row] = 0.f;
        return;
    }
    logits += size_t(row) * vocab;
    float hi = -FLT_MAX;
    for (int j = threadIdx.x; j < vocab; j += threads) hi = fmaxf(hi, logits[j]);
    hi = reduce<true>(hi);
    float z = 0.f;
    for (int j = threadIdx.x; j < vocab; j += threads) z += expf(logits[j] - hi);
    z = reduce(z);
    if (!threadIdx.x) out_logp[row] = (logits[y] - hi) - logf(z);
}

// OpenAI gpt-oss clamped SwiGLU: alpha = 1.702, limit = 7.0, (up + 1.0).
template<bool Back>
__global__ void clamped_swiglu(const float* gate, const float* up, float* out,
                               float* dg, float* du, const float* dy, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr float kAlpha = 1.702f;
    constexpr float kLimit = 7.0f;
    float g_raw = gate[i];
    float u_raw = up[i];
    float g = fminf(g_raw, kLimit);
    float u = fminf(kLimit, fmaxf(-kLimit, u_raw));
    float sig = 1.f / (1.f + expf(-kAlpha * g));
    float glu = g * sig;
    if constexpr (Back) {
        float dglu = sig * (1.f + kAlpha * g * (1.f - sig));
        dg[i] = (g_raw <= kLimit) ? (dy[i] * (u + 1.f) * dglu) : 0.f;
        du[i] = (u_raw >= -kLimit && u_raw <= kLimit) ? (dy[i] * glu) : 0.f;
    } else {
        out[i] = glu * (u + 1.f);
    }
}

static inline float cpu_bf16_to_f32(uint16_t raw) {
    uint32_t bits = uint32_t(raw) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline void cpu_gemv_marlin_nf4(const unsigned char* codes_ptr, const BF* scales_ptr,
                                       const float* x_in, float* y_out, int rows, int cols) {
    static constexpr float kNf4[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
    };
    const uint4* codes4 = reinterpret_cast<const uint4*>(codes_ptr);
    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(scales_ptr);
    const int num_k_tiles = cols >> 7;
    const int num_scales_per_row = cols >> 6;
    for (int row = 0; row < rows; ++row) {
        const int rt_local = row >> 3;
        const int group_id = row & 7;
        const uint16_t* row_scales = scales_u16 + size_t(row) * num_scales_per_row;
        float acc = 0.f;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const float s0 = cpu_bf16_to_f32(row_scales[kt * 2]);
            const float s1 = cpu_bf16_to_f32(row_scales[kt * 2 + 1]);
            const uint4* tile_ptr = codes4 + (size_t(rt_local) * num_k_tiles + kt) * 32;
            const float* x_tile = x_in + size_t(kt) * 128;
            for (int t_ig = 0; t_ig < 4; ++t_ig) {
                const uint4 pack = tile_ptr[(group_id << 2) | t_ig];
                const uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
                for (int p = 0; p < 4; ++p) {
                    const float sc = (p < 2) ? s0 : s1;
                    const uint32_t word = words[p];
                    const int base_col = p * 32;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte = uint8_t((word >> (b * 8)) & 0xFFu);
                        const int col_pair = base_col + b * 8 + t_ig * 2;
                        acc += (kNf4[byte >> 4] * sc) * x_tile[col_pair];
                        acc += (kNf4[byte & 0x0F] * sc) * x_tile[col_pair + 1];
                    }
                }
            }
        }
        y_out[row] = acc;
    }
}

static inline void cpu_gemv_bf16(const BF* w_ptr, const float* x_in, float* y_out, int rows, int cols) {
    const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(w_ptr);
    for (int row = 0; row < rows; ++row) {
        const uint16_t* row_ptr = w_u16 + size_t(row) * cols;
        float acc = 0.f;
        for (int col = 0; col < cols; ++col) {
            acc += cpu_bf16_to_f32(row_ptr[col]) * x_in[col];
        }
        y_out[row] = acc;
    }
}

static inline void cpu_gemv_f32(const float* w_ptr, const float* x_in, float* y_out, int rows, int cols) {
    for (int row = 0; row < rows; ++row) {
        const float* row_ptr = w_ptr + size_t(row) * cols;
        float acc = 0.f;
        for (int col = 0; col < cols; ++col) {
            acc += row_ptr[col] * x_in[col];
        }
        y_out[row] = acc;
    }
}

__global__ void qwen35_moe_gather_scaled_rows(const float* src, const int* indices,
                                              const float* weights, float* dst, int k, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k * h) return;
    int r = idx / h;
    int c = idx % h;
    dst[idx] = weights[r] * src[size_t(indices[r]) * h + c];
}

__global__ void qwen35_moe_scatter_add_unit_rows(const float* src, const int* indices,
                                                 float* dst, int k, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k * h) return;
    int r = idx / h;
    int c = idx % h;
    atomicAdd(dst + size_t(indices[r]) * h + c, src[idx]);
}

__global__ void qwen35_moe_router_topk(const float* logits, int num_experts, int top_k,
                                       int* out_ids, float* out_weights) {
    extern __shared__ float smem[];
    const int token = blockIdx.x;
    const float* row = logits + size_t(token) * num_experts;
    float local_max = -FLT_MAX;
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float v = row[e];
        smem[e] = v;
        local_max = fmaxf(local_max, v);
    }
    __shared__ float s_reduce[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) s_reduce[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < num_warps) ? s_reduce[lane] : -FLT_MAX;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
        }
        if (lane == 0) s_reduce[0] = v;
    }
    __syncthreads();
    float row_max = s_reduce[0];
    float local_sum = 0.f;
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float p = expf(smem[e] - row_max);
        smem[e] = p;
        local_sum += p;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
    }
    if (lane == 0) s_reduce[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < num_warps) ? s_reduce[lane] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, offset);
        }
        if (lane == 0) s_reduce[0] = v;
    }
    __syncthreads();
    float inv_sum = (s_reduce[0] > 0.f) ? (1.f / s_reduce[0]) : 0.f;
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        smem[e] *= inv_sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int* ids_row = out_ids + size_t(token) * top_k;
        float* w_row = out_weights + size_t(token) * top_k;
        float weight_sum = 0.f;
        for (int r = 0; r < top_k; ++r) {
            float best_val = -1.f;
            int best_idx = 0;
            for (int e = 0; e < num_experts; ++e) {
                float p = smem[e];
                if (p > best_val) {
                    best_val = p;
                    best_idx = e;
                }
            }
            ids_row[r] = best_idx;
            w_row[r] = best_val;
            weight_sum += best_val;
            smem[best_idx] = -2.f;
        }
        float renorm = (weight_sum > 0.f) ? (1.f / weight_sum) : 0.f;
        for (int r = 0; r < top_k; ++r) {
            w_row[r] *= renorm;
        }
    }
}

__global__ void qwen35_sigmoid_scale_rows(float* data, const float* gate_logits, int m, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * h;
    if (idx < total) {
        int row = idx / h;
        float g = 1.f / (1.f + expf(-gate_logits[row]));
        data[idx] *= g;
    }
}

__global__ void qwen35_scaled_add_inplace(float* dst, const float* src, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = fmaf(scale, src[idx], dst[idx]);
}

__global__ void qwen35_moe_gather_rows(const float* src, const int* tok_ids, float* dst, int k, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = k * h;
    if (idx < total) {
        int r = idx / h;
        int col = idx % h;
        dst[idx] = src[size_t(tok_ids[r]) * h + col];
    }
}

__global__ void qwen35_moe_scatter_add_rows(const float* src, const int* tok_ids,
                                            const float* tok_w, float* dst, int k, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = k * h;
    if (idx < total) {
        int r = idx / h;
        int col = idx % h;
        float* target = dst + size_t(tok_ids[r]) * h + col;
        *target = fmaf(tok_w[r], src[idx], *target);
    }
}

struct Qwen35Engine {
    static constexpr int kPrefillChunk = 256;
    static constexpr int kMaxMtpDraft = 4;
    static constexpr int kMaxMtpVerify = kMaxMtpDraft + 1;
    static constexpr int kMaxBatchDecode = Decoder::kMaxVerifyTokens;

    int prefill_chunk = kPrefillChunk;
    int max_time = 0;
    int h = 0;
    int ff = 0;
    int depth = 0;
    int num_linear = 0;
    size_t conv_layer_elems = 0;
    size_t ssm_layer_elems = 0;
    int vocab = 0;
    int heads = 0;
    int kv_heads = 0;
    int d = 0;
    int rotary_dim = 0;
    int q_dim = 0;
    int kv_dim = 0;
    int lin_k_heads = 0;
    int lin_v_heads = 0;
    int lin_kd = 0;
    int lin_vd = 0;
    int lin_key_dim = 0;
    int lin_val_dim = 0;
    int conv_dim = 0;
    int conv_k = 0;
    int num_experts = 0;
    int top_k = 0;
    int moe_ff = 0;
    int shared_ff = 0;
    int expert_cache_slots = 0;
    bool is_moe = false;
    bool gated_q_proj = true;
    bool rms_unit_offset = true;
    bool has_shared_expert = true;
    int mlp_act_mode = 0;
    bool has_attn_sinks = false;
    bool use_qk_norm = true;
    int sliding_window = 0;
    std::vector<int> layer_is_sliding;
    int cpu_moe_layers = 0;
    int qat_mode = 0;
    bool exp_use_nf4 = false;
    size_t exp_code_off[3] = {0, 0, 0};
    size_t exp_scale_off[3] = {0, 0, 0};
    size_t expert_slot_bytes = 0;
    bool tied = false;
    bool use_nf4 = false;
    bool quantize_lm_head = false;
    bool host_embeddings = false;
    float eps = 1e-6f;
    int kv_len = 0;
    int kv_quant = 0;
    int optim_mode = 0;
    bool decode_graph_enabled = true;
    bool decode_warmed = false;
    bool decode_graph_lora = false;
    cudaGraphExec_t decode_graph = nullptr;

    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;

    struct Layer {
        bool is_linear = false;
        int linear_idx = -1;
        Buffer<float> in_norm;
        Buffer<float> post_norm;
        bool in_norm_loaded = false;
        bool post_norm_loaded = false;

        // Full attention
        Q35Matrix q_proj, k_proj, v_proj, o_proj;
        Buffer<float> q_norm, k_norm, attn_sinks;
        bool q_norm_loaded = false;
        bool k_norm_loaded = false;
        bool attn_sinks_loaded = false;
        Buffer<BF> kv_k16, kv_v16;
        Buffer<float> kv_k32, kv_v32;
        Buffer<int8_t> kv_k8, kv_v8;
        Buffer<BF> kv_k8_scale, kv_v8_scale;
        Buffer<BF> batch_kv_k16, batch_kv_v16;
        Buffer<float> batch_kv_k32, batch_kv_v32;
        Buffer<int8_t> batch_kv_k8, batch_kv_v8;
        Buffer<BF> batch_kv_k8_scale, batch_kv_v8_scale;

        // Linear attention (Gated DeltaNet)
        Q35Matrix in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj;
        Buffer<float> conv_w, a_log, dt_bias, lin_norm;
        bool conv_w_loaded = false;
        bool a_log_loaded = false;
        bool dt_bias_loaded = false;
        bool lin_norm_loaded = false;

        // SwiGLU MLP (Dense) or Shared Expert + Router (MoE)
        Q35Matrix gate_proj, up_proj, down_proj;
        Q35Matrix router_w, shared_gate_w;
        Q35Matrix shared_gate_proj, shared_up_proj, shared_down_proj;
        std::vector<uint8_t> expert_proj_loaded;

        // Optional QLoRA adapters
        Q35Lora lora_q, lora_k, lora_v, lora_o;
        Q35Lora lora_gate, lora_up, lora_down;
        Q35Lora lora_in_qkv, lora_in_z, lora_out;

        // Pinned host-RAM NF4 code offload metadata
        size_t host_code_offset = 0;
        size_t code_bytes = 0;
    };

    static constexpr int kLossChunk = 64;
    static constexpr int kDeltaCkpt = 16;

    struct TrainState {
        bool initialized = false;
        int rank = 0;
        float alpha = 0.f;
        float scale = 0.f;
        int target_mask = 0;
        int lora_count = 0;
        bool lora_enabled = false;

        Buffer<float> lora_params;
        Buffer<float> lora_grads;
        Buffer<float> lora_m;
        Buffer<float> lora_v;
        Buffer<int8_t> lora_m8;
        Buffer<uint8_t> lora_v8;
        Buffer<float> lora_m8_scale;
        Buffer<float> lora_v8_scale;
        Buffer<int> lora_step_dev;
        Buffer<float> lora_scale_buf;
        Buffer<float> lora_mid;
        Buffer<float> lora_dmid;

        // Training activation checkpoints and single-layer scratch sized to max_time.
        Buffer<BF> layer_ckpt;
        Buffer<float> layer_ckpt_f32;
        Buffer<float> x, dx, layer_in, d_layer_in, final_h, d_final_h;
        Buffer<float> norm_in, d_norm_in, delta, d_delta;
        Buffer<float> q_raw, dq_raw, q_split, dq_split, gate_attn, dgate_attn;
        Buffer<float> q_normed, dq_normed, q_rot, dq_rot;
        Buffer<float> k_raw, dk_raw, k_normed, dk_normed, k_rot, dk_rot;
        Buffer<float> v_buf, dv_buf, attn_raw, d_attn_raw, attn_out, d_attn_out;
        Buffer<float> attn_lse, attn_d;
        Buffer<float> lin_qkv, d_lin_qkv, lin_qkv_act, d_qkv_act, lin_d_conv_u;
        Buffer<float> lin_z, d_lin_z, lin_a, d_lin_a, lin_b, d_lin_b;
        Buffer<float> lin_out, d_lin_out, lin_norm_out, d_lin_norm_out;
        Buffer<float> delta_state, delta_ckpts, delta_s_chunk, delta_ds;
        Buffer<float> mlp_gate, d_mlp_gate, mlp_up, d_mlp_up, mlp_act, d_mlp_act;
        Buffer<float> chunk_logits;
        Buffer<float> chunk_dlogits_f32;
        Buffer<BF> chunk_dlogits16;
        Buffer<int> chunk_labels_dev;
        Buffer<float> chunk_ref_logp, chunk_old_logp;
        Buffer<float> chunk_loss, chunk_kl, chunk_clipped, chunk_logp;
        Buffer<int> seg_ids_dev;
        Buffer<int> positions_dev;
        Buffer<float> dummy_vec_grad;
    };

    TrainState train;

    struct MtpState {
        bool allocated = false;
        Buffer<float> pre_fc_norm_emb, pre_fc_norm_hid, norm;
        bool pre_fc_norm_emb_loaded = false;
        bool pre_fc_norm_hid_loaded = false;
        bool norm_loaded = false;
        Q35Matrix fc;
        Layer layer;
        int kv_len = 0;
        int step_kv_len = 0;

        Buffer<float> all_conv_snap;
        Buffer<float> all_ssm_snap;
        Buffer<float> last_target_hidden;
        Buffer<float> prefill_hidden;
        Buffer<float> verify_hidden;
        Buffer<float> verify_logits;
        Buffer<float> in_emb;
        Buffer<float> in_hid;
        Buffer<float> concat;
        Buffer<float> mtp_x;
        Buffer<float> step_hidden;
        Buffer<int> verify_ids_dev;
        int verify_ids_host[kMaxMtpVerify] = {};
    };

    std::vector<std::unique_ptr<Layer>> layers;
    Buffer<float> all_conv_state;
    Buffer<float> all_ssm_state;
    MtpState mtp;
    Q35Matrix embed_weight;
    Q35Matrix head_weight;
    std::vector<BF> host_embed_bf16;
    std::vector<float> host_embed_f32;
    bool host_embed_loaded = false;
    bool host_embed_is_bf16 = true;
    Buffer<float> final_norm;
    bool final_norm_loaded = false;

    Buffer<float> rope;
    Buffer<int> invalid_flag;
    Buffer<int> token_ids_dev;
    Buffer<int> pos_dev;
    Buffer<BF> embed_stage_dev;
    BF* embed_stage_host_bf16 = nullptr;
    float* embed_stage_host_f32 = nullptr;

    Buffer<float> x, norm_buf, delta_buf;
    Buffer<float> q_raw, q_buf, q_rot, gate_attn, k_buf, k_rot, v_buf, attn_out;
    Buffer<float> lin_qkv, lin_qkv_act, lin_z, lin_a, lin_b, lin_out, lin_norm_out;
    Buffer<float> mlp_gate, mlp_up, mlp_act;
    Buffer<float> logits_dev;
    Buffer<BF> tmp_in16;
    Buffer<BF> expand_w16;
    Buffer<float> split_buf;
    float* logits_host = nullptr;

    int batch_cap = 0;
    int batch_active = 0;
    int batch_kv_len = 0;
    int batch_slot_kv_len[kMaxBatchDecode] = {};
    Buffer<int> batch_pos_dev;
    Buffer<int> batch_active_dev;
    Buffer<float> batch_conv_state;
    Buffer<float> batch_ssm_state;
    Buffer<float> batch_logits_dev;
    float* batch_logits_host = nullptr;
    cudaGraphExec_t batch_decode_graph = nullptr;
    int batch_graph_b = 0;
    bool batch_graph_warmed = false;
    bool batch_graph_lora = false;
    cudaGraphExec_t ragged_batch_graph = nullptr;
    int ragged_graph_b = 0;
    bool ragged_graph_warmed = false;
    bool ragged_graph_lora = false;

    CopyLane weights_copy;
    int host_layers = 0;
    size_t max_layer_code_bytes = 0;
    size_t total_host_code_bytes = 0;
    unsigned char* host_layer_codes = nullptr;
    Buffer<unsigned char> host_layer_slots;
    unsigned char* host_expert_store = nullptr;
    Buffer<unsigned char> gpu_expert_pool;
    Buffer<unsigned char> moe_upload_slot;
    Buffer<BF> moe_load_stage_bf16;
    Buffer<float> moe_load_stage_f32;
    Buffer<unsigned char> moe_load_codes;
    Buffer<unsigned char> moe_load_marlin;
    Buffer<BF> moe_load_scales;
    cudaEvent_t moe_router_done = nullptr;
    Buffer<float> moe_router_logits;
    Buffer<int> moe_topk_ids_dev;
    Buffer<float> moe_topk_w_dev;
    int* moe_topk_ids_host = nullptr;
    float* moe_topk_w_host = nullptr;
    Buffer<float> moe_shared_gate_logits;
    Buffer<float> moe_gate_buf;
    Buffer<float> moe_up_buf;
    Buffer<float> moe_act_buf;
    Buffer<float> moe_gather_buf;
    Buffer<float> moe_out_buf;
    Buffer<int> moe_group_idx_dev;
    Buffer<float> moe_group_w_dev;
    int* moe_group_idx_host = nullptr;
    float* moe_group_w_host = nullptr;
    std::vector<int> moe_csr_count;
    std::vector<int> moe_csr_offset;
    std::vector<int> moe_csr_cursor;
    std::vector<int> moe_hit_experts;
    std::vector<int> moe_miss_experts;
    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<int> slot_prev;
    std::vector<int> slot_next;
    std::vector<uint32_t> slot_pin_gen;
    int lru_head = -1;
    int lru_tail = -1;
    uint32_t cur_pin_gen = 0;
    uint64_t moe_cache_hits = 0;
    uint64_t moe_cache_misses = 0;
    uint8_t* state_stage_host = nullptr;
    size_t state_stage_bytes = 0;
    Buffer<float> snap_conv_layer_dev;
    Buffer<float> snap_ssm_layer_dev;

    void ensure_state_stage(size_t needed) {
        if (state_stage_bytes >= needed && state_stage_host != nullptr) return;
        if (state_stage_host) {
            cudaFreeHost(state_stage_host);
            state_stage_host = nullptr;
            state_stage_bytes = 0;
        }
        check(cudaMallocHost(&state_stage_host, needed));
        state_stage_bytes = needed;
    }

    void release_expert_load_staging() {
        moe_upload_slot = Buffer<unsigned char>{};
        moe_load_stage_bf16 = Buffer<BF>{};
        moe_load_stage_f32 = Buffer<float>{};
        moe_load_codes = Buffer<unsigned char>{};
        moe_load_marlin = Buffer<unsigned char>{};
        moe_load_scales = Buffer<BF>{};
    }

    ~Qwen35Engine() {
        invalidate_decode_graph();
        if (moe_router_done) cudaEventDestroy(moe_router_done);
        if (moe_group_idx_host) cudaFreeHost(moe_group_idx_host);
        if (moe_group_w_host) cudaFreeHost(moe_group_w_host);
        if (moe_topk_ids_host) cudaFreeHost(moe_topk_ids_host);
        if (moe_topk_w_host) cudaFreeHost(moe_topk_w_host);
        if (host_expert_store) cudaFreeHost(host_expert_store);
        if (state_stage_host) cudaFreeHost(state_stage_host);
        if (host_layer_codes) cudaFreeHost(host_layer_codes);
        if (logits_host) cudaFreeHost(logits_host);
        if (batch_logits_host) cudaFreeHost(batch_logits_host);
        if (embed_stage_host_bf16) cudaFreeHost(embed_stage_host_bf16);
        if (embed_stage_host_f32) cudaFreeHost(embed_stage_host_f32);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    void invalidate_batch_decode_graph() {
        if (batch_decode_graph) {
            cudaGraphExecDestroy(batch_decode_graph);
            batch_decode_graph = nullptr;
        }
        batch_graph_warmed = false;
        batch_graph_b = 0;
        if (ragged_batch_graph) {
            cudaGraphExecDestroy(ragged_batch_graph);
            ragged_batch_graph = nullptr;
        }
        ragged_graph_warmed = false;
        ragged_graph_b = 0;
    }

    void invalidate_decode_graph() {
        if (decode_graph) {
            cudaGraphExecDestroy(decode_graph);
            decode_graph = nullptr;
        }
        decode_warmed = false;
        invalidate_batch_decode_graph();
    }

    static size_t align_up_256(size_t n) {
        return (n + 255) & ~size_t(255);
    }

    static bool can_nf4(int rows, int cols) {
        return (rows % 8) == 0 && (cols % 128) == 0;
    }

    unsigned char* host_layer_slot(int layer_idx) {
        return host_layer_slots.p + size_t(layer_idx % 2) * max_layer_code_bytes;
    }

    void prefetch_host_layer(int layer_idx) {
        const auto& layer = *layers[layer_idx];
        if (layer.code_bytes == 0) return;
        weights_copy.enqueue(stream, host_layer_slot(layer_idx),
                             host_layer_codes + layer.host_code_offset,
                             layer.code_bytes, cudaMemcpyHostToDevice);
    }

    void enter_host_layer(int layer_idx, int direction) {
        if (host_layers <= 0 || layer_idx >= host_layers) return;
        if (layer_idx == (direction > 0 ? 0 : host_layers - 1)) {
            prefetch_host_layer(layer_idx);
        }
        weights_copy.wait(stream);
        int next = layer_idx + direction;
        if (next >= 0 && next < host_layers) {
            prefetch_host_layer(next);
        }
    }

    size_t compute_layer_code_bytes(bool is_linear) const {
        size_t cursor = 0;
        auto add = [&](int rows, int cols) {
            if (use_nf4 && can_nf4(rows, cols)) {
                cursor = align_up_256(cursor) + (size_t(rows) * size_t(cols)) / 2;
            }
        };
        if (is_linear) {
            add(conv_dim, h);
            add(lin_val_dim, h);
            add(h, lin_val_dim);
        } else {
            add(2 * q_dim, h);
            add(kv_dim, h);
            add(kv_dim, h);
            add(h, q_dim);
        }
        add(ff, h);
        add(ff, h);
        add(h, ff);
        return align_up_256(cursor);
    }

    void alloc_matrix(Q35Matrix& mat, int rows, int cols, bool want_nf4,
                      int offload_layer = -1, size_t host_layer_offset = 0,
                      size_t* layer_cursor = nullptr) {
        mat.rows = rows;
        mat.cols = cols;
        size_t n = size_t(rows) * size_t(cols);
        if (want_nf4 && can_nf4(rows, cols)) {
            mat.absmax.reserve(n / 64);
            mat.code_bytes = n / 2;
            if (offload_layer >= 0 && offload_layer < host_layers && layer_cursor != nullptr) {
                size_t off = align_up_256(*layer_cursor);
                *layer_cursor = off + mat.code_bytes;
                mat.codes_ptr = host_layer_slot(offload_layer) + off;
                mat.host_codes_ptr = host_layer_codes + host_layer_offset + off;
            } else {
                mat.codes.reserve(n / 2);
                mat.codes_ptr = mat.codes.p;
            }
        } else if (use_nf4) {
            mat.low.reserve(n);
        } else {
            mat.f32.reserve(n);
        }
    }

    void init(const int* shape, const int* layer_is_linear, const float* rotary, float eps_val,
              int use_nf4_flag, int quant_head_flag, int host_emb_flag, int host_layers_flag = 0,
              int num_experts_arg = 0, int top_k_arg = 0, int moe_ff_arg = 0,
              int shared_ff_arg = 0, int expert_cache_slots_arg = 0,
              int gated_q_proj_arg = 1, int rms_unit_offset_arg = 1,
              int has_shared_expert_arg = 1, int mlp_act_mode_arg = 0,
              int has_attn_sinks_arg = 0, int qk_norm_arg = 1,
              int sliding_window_arg = 0, const int* layer_is_sliding_arg = nullptr) {
        // shape: [max_time, h, ff, depth, vocab, heads, kv_heads, d, rotary_dim,
        //         lin_k_heads, lin_v_heads, lin_kd, lin_vd, conv_k, tied]
        require(shape && layer_is_linear && rotary, "Invalid Qwen 3.5 init pointers");
        max_time = shape[0];
        h = shape[1];
        ff = shape[2];
        depth = shape[3];
        vocab = shape[4];
        heads = shape[5];
        kv_heads = shape[6];
        d = shape[7];
        rotary_dim = shape[8];
        lin_k_heads = shape[9];
        lin_v_heads = shape[10];
        lin_kd = shape[11];
        lin_vd = shape[12];
        conv_k = shape[13];
        tied = shape[14] != 0;
        use_nf4 = use_nf4_flag != 0;
        quantize_lm_head = use_nf4 && (quant_head_flag != 0);
        host_embeddings = host_emb_flag != 0;
        eps = eps_val;
        q_dim = heads * d;
        kv_dim = kv_heads * d;
        lin_key_dim = lin_k_heads * lin_kd;
        lin_val_dim = lin_v_heads * lin_vd;
        conv_dim = 2 * lin_key_dim + lin_val_dim;
        num_experts = num_experts_arg;
        top_k = top_k_arg;
        moe_ff = moe_ff_arg;
        shared_ff = shared_ff_arg;
        expert_cache_slots = expert_cache_slots_arg;
        is_moe = (num_experts > 0);
        gated_q_proj = gated_q_proj_arg != 0;
        rms_unit_offset = rms_unit_offset_arg != 0;
        has_shared_expert = is_moe && (has_shared_expert_arg != 0);
        mlp_act_mode = mlp_act_mode_arg;
        has_attn_sinks = has_attn_sinks_arg != 0;
        use_qk_norm = qk_norm_arg != 0;
        sliding_window = sliding_window_arg;
        if (layer_is_sliding_arg) {
            layer_is_sliding.assign(layer_is_sliding_arg, layer_is_sliding_arg + depth);
        } else {
            layer_is_sliding.assign(size_t(depth), 0);
        }
        if (is_moe) {
            require(num_experts >= 1 && num_experts <= 1024, "Invalid num_experts for Qwen 3.5 MoE");
            require(top_k >= 1 && top_k <= num_experts && top_k <= 32, "Invalid top_k for Qwen 3.5 MoE");
            require(moe_ff > 0 && (!has_shared_expert || shared_ff > 0), "Invalid MoE intermediate dimensions");
            require(host_layers_flag == 0, "host_layers cannot be combined with MoE expert offload");
            int total_experts = depth * num_experts;
            require(expert_cache_slots == 0 ||
                    (expert_cache_slots >= top_k + 2 && expert_cache_slots < total_experts),
                    "Invalid expert_cache_slots for Qwen 3.5 MoE");
            ff = shared_ff;
        }

        require(max_time >= 16 && depth >= 1 && d > 0 && d <= 256 && (d % 32) == 0,
                "Unsupported Qwen 3.5 dimensions");
        require(rotary_dim > 0 && rotary_dim <= d && (rotary_dim % 2) == 0,
                "Unsupported Qwen 3.5 rotary_dim");
        bool any_linear = false;
        for (int l = 0; l < depth; ++l) {
            if (layer_is_linear[l] != 0) any_linear = true;
        }
        if (any_linear) {
            require(conv_k == 4 && lin_vd > 0 && lin_vd <= 256 && (lin_vd % 32) == 0 &&
                    (lin_v_heads % lin_k_heads) == 0,
                    "Unsupported Qwen 3.5 Gated DeltaNet dimensions");
        }
        require(!host_embeddings || !tied, "host_embeddings requires untied lm_head for Qwen 3.5");
        require(host_layers_flag >= 0 && host_layers_flag <= depth,
                "Invalid host_layers count for Qwen 3.5");
        require(host_layers_flag == 0 || use_nf4,
                "host_layers requires NF4 mode for Qwen 3.5");
        host_layers = host_layers_flag;
        prefill_chunk = (is_moe && expert_cache_slots > 0)
            ? std::max(1, std::min(512, max_time))
            : kPrefillChunk;

        const char* no_graph = std::getenv("SWAGE_NO_DECODE_GRAPH");
        decode_graph_enabled = (host_layers == 0 && !is_moe) && !(no_graph && no_graph[0] == '1');

        check(cudaStreamCreate(&stream));
        check_blas(cublasCreate(&blas), "qwen35_cublas_create", 0, 0, 0);
        check_blas(cublasSetStream(blas, stream), "qwen35_cublas_stream", 0, 0, 0);

        if (is_moe) {
            size_t cursor = 0;
            size_t proj_numel = size_t(moe_ff) * size_t(h);
            if (use_nf4 && can_nf4(moe_ff, h) && can_nf4(h, moe_ff)) {
                exp_use_nf4 = true;
                size_t code_b = proj_numel / 2;
                size_t scale_b = (proj_numel / 64) * sizeof(BF);
                for (int p = 0; p < 3; ++p) {
                    exp_code_off[p] = align_up_256(cursor);
                    cursor = exp_code_off[p] + code_b;
                    exp_scale_off[p] = align_up_256(cursor);
                    cursor = exp_scale_off[p] + scale_b;
                }
            } else {
                exp_use_nf4 = false;
                size_t elem_b = use_nf4 ? sizeof(BF) : sizeof(float);
                size_t mat_b = proj_numel * elem_b;
                for (int p = 0; p < 3; ++p) {
                    exp_code_off[p] = align_up_256(cursor);
                    exp_scale_off[p] = 0;
                    cursor = exp_code_off[p] + mat_b;
                }
            }
            expert_slot_bytes = align_up_256(cursor);
            size_t total_experts = size_t(depth) * size_t(num_experts);
            if (expert_cache_slots == 0) {
                gpu_expert_pool.reserve(total_experts * expert_slot_bytes);
            } else {
                weights_copy.init();
                check(cudaMallocHost(&host_expert_store, total_experts * expert_slot_bytes));
                gpu_expert_pool.reserve(size_t(expert_cache_slots) * expert_slot_bytes);
                expert_to_slot.assign(total_experts, -1);
                slot_to_expert.assign(size_t(expert_cache_slots), -1);
                slot_prev.assign(size_t(expert_cache_slots), -1);
                slot_next.assign(size_t(expert_cache_slots), -1);
                slot_pin_gen.assign(size_t(expert_cache_slots), 0);
                for (int s = 0; s < expert_cache_slots; ++s) {
                    slot_prev[s] = (s > 0) ? (s - 1) : -1;
                    slot_next[s] = (s + 1 < expert_cache_slots) ? (s + 1) : -1;
                }
                lru_head = 0;
                lru_tail = expert_cache_slots - 1;
            }
            check(cudaEventCreateWithFlags(&moe_router_done, cudaEventDisableTiming));
            size_t max_assign = size_t(prefill_chunk) * size_t(top_k);
            moe_router_logits.reserve(size_t(prefill_chunk) * size_t(num_experts));
            moe_topk_ids_dev.reserve(max_assign);
            moe_topk_w_dev.reserve(max_assign);
            check(cudaMallocHost(&moe_topk_ids_host, max_assign * sizeof(int)));
            check(cudaMallocHost(&moe_topk_w_host, max_assign * sizeof(float)));
            moe_shared_gate_logits.reserve(prefill_chunk);
            int max_moe_ff = std::max(moe_ff, shared_ff);
            moe_gate_buf.reserve(size_t(prefill_chunk) * size_t(max_moe_ff));
            moe_up_buf.reserve(size_t(prefill_chunk) * size_t(max_moe_ff));
            moe_act_buf.reserve(size_t(prefill_chunk) * size_t(max_moe_ff));
            moe_gather_buf.reserve(size_t(prefill_chunk) * size_t(h));
            moe_out_buf.reserve(size_t(prefill_chunk) * size_t(h));
            moe_group_idx_dev.reserve(max_assign);
            moe_group_w_dev.reserve(max_assign);
            check(cudaMallocHost(&moe_group_idx_host, max_assign * sizeof(int)));
            check(cudaMallocHost(&moe_group_w_host, max_assign * sizeof(float)));
            moe_csr_count.resize(size_t(num_experts), 0);
            moe_csr_offset.resize(size_t(num_experts) + 1, 0);
            moe_csr_cursor.resize(size_t(num_experts), 0);
            moe_hit_experts.reserve(size_t(num_experts));
            moe_miss_experts.reserve(size_t(num_experts));
        }

        if (host_layers > 0) {
            max_layer_code_bytes = 0;
            total_host_code_bytes = 0;
            for (int l = 0; l < host_layers; ++l) {
                size_t lb = compute_layer_code_bytes(layer_is_linear[l] != 0);
                max_layer_code_bytes = std::max(max_layer_code_bytes, lb);
                total_host_code_bytes += lb;
            }
            if (max_layer_code_bytes > 0 && total_host_code_bytes > 0) {
                weights_copy.init();
                host_layer_slots.reserve(2 * max_layer_code_bytes);
                check(cudaMallocHost(&host_layer_codes, total_host_code_bytes));
            } else {
                host_layers = 0;
            }
        }

        if (host_embeddings) {
            if (use_nf4) {
                host_embed_bf16.resize(size_t(vocab) * h);
                host_embed_is_bf16 = true;
                check(cudaMallocHost(&embed_stage_host_bf16, size_t(prefill_chunk) * h * sizeof(BF)));
                embed_stage_dev.reserve(size_t(prefill_chunk) * h);
            } else {
                host_embed_f32.resize(size_t(vocab) * h);
                host_embed_is_bf16 = false;
                check(cudaMallocHost(&embed_stage_host_f32, size_t(prefill_chunk) * h * sizeof(float)));
            }
        } else {
            if (tied && quantize_lm_head) {
                alloc_matrix(embed_weight, vocab, h, true);
            } else if (use_nf4) {
                embed_weight.rows = vocab;
                embed_weight.cols = h;
                embed_weight.low.reserve(size_t(vocab) * h);
            } else {
                embed_weight.rows = vocab;
                embed_weight.cols = h;
                embed_weight.f32.reserve(size_t(vocab) * h);
            }
        }
        if (!tied) {
            alloc_matrix(head_weight, vocab, h, quantize_lm_head);
        }
        final_norm.reserve(h);

        conv_layer_elems = size_t(conv_dim) * 3;
        ssm_layer_elems = size_t(lin_v_heads) * size_t(lin_kd) * size_t(lin_vd);
        num_linear = 0;
        layers.reserve(depth);
        size_t running_host_offset = 0;
        for (int l = 0; l < depth; ++l) {
            auto layer = std::make_unique<Layer>();
            layer->is_linear = layer_is_linear[l] != 0;
            layer->in_norm.reserve(h);
            layer->post_norm.reserve(h);
            const int offload_layer = (l < host_layers) ? l : -1;
            const size_t host_off = (l < host_layers) ? running_host_offset : 0;
            size_t cursor = 0;
            size_t* cursor_ptr = (l < host_layers) ? &cursor : nullptr;
            if (l < host_layers) {
                layer->host_code_offset = host_off;
            }
            if (layer->is_linear) {
                layer->linear_idx = num_linear++;
                alloc_matrix(layer->in_proj_qkv, conv_dim, h, use_nf4, offload_layer, host_off, cursor_ptr);
                alloc_matrix(layer->in_proj_z, lin_val_dim, h, use_nf4, offload_layer, host_off, cursor_ptr);
                // Keep tiny gate projections dense for stability and alignment.
                alloc_matrix(layer->in_proj_b, lin_v_heads, h, false);
                alloc_matrix(layer->in_proj_a, lin_v_heads, h, false);
                alloc_matrix(layer->out_proj, h, lin_val_dim, use_nf4, offload_layer, host_off, cursor_ptr);
                layer->conv_w.reserve(size_t(conv_dim) * 4);
                layer->a_log.reserve(lin_v_heads);
                layer->dt_bias.reserve(lin_v_heads);
                layer->lin_norm.reserve(lin_vd);
            } else {
                const int q_rows = gated_q_proj ? (2 * q_dim) : q_dim;
                alloc_matrix(layer->q_proj, q_rows, h, use_nf4, offload_layer, host_off, cursor_ptr);
                alloc_matrix(layer->k_proj, kv_dim, h, use_nf4, offload_layer, host_off, cursor_ptr);
                alloc_matrix(layer->v_proj, kv_dim, h, use_nf4, offload_layer, host_off, cursor_ptr);
                alloc_matrix(layer->o_proj, h, q_dim, use_nf4, offload_layer, host_off, cursor_ptr);
                if (use_qk_norm) {
                    layer->q_norm.reserve(d);
                    layer->k_norm.reserve(d);
                }
                if (has_attn_sinks) {
                    layer->attn_sinks.reserve(heads);
                }
                size_t kv_elems = size_t(kv_heads) * max_time * d;
                if (use_nf4) {
                    layer->kv_k16.reserve(kv_elems);
                    layer->kv_v16.reserve(kv_elems);
                } else {
                    layer->kv_k32.reserve(kv_elems);
                    layer->kv_v32.reserve(kv_elems);
                }
            }
            if (is_moe) {
                layer->router_w.rows = num_experts;
                layer->router_w.cols = h;
                layer->router_w.f32.reserve(size_t(num_experts) * size_t(h));
                if (has_shared_expert) {
                    layer->shared_gate_w.rows = 1;
                    layer->shared_gate_w.cols = h;
                    layer->shared_gate_w.f32.reserve(size_t(h));
                    alloc_matrix(layer->shared_gate_proj, shared_ff, h, use_nf4);
                    alloc_matrix(layer->shared_up_proj, shared_ff, h, use_nf4);
                    alloc_matrix(layer->shared_down_proj, h, shared_ff, use_nf4);
                }
                layer->expert_proj_loaded.assign(size_t(num_experts) * 3, 0);
            } else {
                alloc_matrix(layer->gate_proj, ff, h, use_nf4, offload_layer, host_off, cursor_ptr);
                alloc_matrix(layer->up_proj, ff, h, use_nf4, offload_layer, host_off, cursor_ptr);
                alloc_matrix(layer->down_proj, h, ff, use_nf4, offload_layer, host_off, cursor_ptr);
            }
            if (l < host_layers) {
                layer->code_bytes = align_up_256(cursor);
                running_host_offset += layer->code_bytes;
            }
            layers.push_back(std::move(layer));
        }
        if (num_linear > 0) {
            all_conv_state.reserve(size_t(num_linear) * conv_layer_elems);
            all_ssm_state.reserve(size_t(num_linear) * ssm_layer_elems);
        }

        rope.reserve(size_t(max_time) * rotary_dim);
        check(cudaMemcpyAsync(rope.p, rotary, size_t(max_time) * rotary_dim * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
        invalid_flag.reserve(1);
        token_ids_dev.reserve(prefill_chunk);
        pos_dev.reserve(1);

        int cap_m = prefill_chunk;
        x.reserve(size_t(cap_m) * h);
        norm_buf.reserve(size_t(cap_m) * h);
        delta_buf.reserve(size_t(cap_m) * h);
        q_raw.reserve(size_t(cap_m) * 2 * q_dim);
        q_buf.reserve(size_t(cap_m) * q_dim);
        q_rot.reserve(size_t(cap_m) * q_dim);
        gate_attn.reserve(size_t(cap_m) * q_dim);
        k_buf.reserve(size_t(cap_m) * kv_dim);
        k_rot.reserve(size_t(cap_m) * kv_dim);
        v_buf.reserve(size_t(cap_m) * kv_dim);
        attn_out.reserve(size_t(cap_m) * q_dim);
        lin_qkv.reserve(size_t(cap_m) * conv_dim);
        lin_qkv_act.reserve(size_t(cap_m) * conv_dim);
        lin_z.reserve(size_t(cap_m) * lin_val_dim);
        lin_a.reserve(size_t(cap_m) * lin_v_heads);
        lin_b.reserve(size_t(cap_m) * lin_v_heads);
        lin_out.reserve(size_t(cap_m) * lin_val_dim);
        lin_norm_out.reserve(size_t(cap_m) * lin_val_dim);
        mlp_gate.reserve(size_t(cap_m) * ff);
        mlp_up.reserve(size_t(cap_m) * ff);
        mlp_act.reserve(size_t(cap_m) * ff);
        logits_dev.reserve(vocab);
        size_t max_cols = size_t(std::max(2 * h, std::max(ff, std::max(2 * q_dim, lin_val_dim))));
        tmp_in16.reserve(size_t(cap_m) * max_cols);
        size_t split_max = size_t(8) * size_t(Decoder::kMaxVerifyTokens) *
                           size_t(std::max(2 * h, std::max(2 * q_dim, std::max(ff, conv_dim))));
        split_buf.reserve(split_max);
        check(cudaMallocHost(&logits_host, size_t(vocab) * sizeof(float)));
        reset();
    }

    float* layer_conv_state(int lin_idx) {
        return all_conv_state.p + size_t(lin_idx) * conv_layer_elems;
    }

    float* layer_ssm_state(int lin_idx) {
        return all_ssm_state.p + size_t(lin_idx) * ssm_layer_elems;
    }

    void ensure_mtp_allocated() {
        if (mtp.allocated) return;
        mtp.pre_fc_norm_emb.reserve(h);
        mtp.pre_fc_norm_hid.reserve(h);
        mtp.norm.reserve(h);
        alloc_matrix(mtp.fc, h, 2 * h, use_nf4);

        mtp.layer.is_linear = false;
        mtp.layer.in_norm.reserve(h);
        mtp.layer.post_norm.reserve(h);
        alloc_matrix(mtp.layer.q_proj, 2 * q_dim, h, use_nf4);
        alloc_matrix(mtp.layer.k_proj, kv_dim, h, use_nf4);
        alloc_matrix(mtp.layer.v_proj, kv_dim, h, use_nf4);
        alloc_matrix(mtp.layer.o_proj, h, q_dim, use_nf4);
        mtp.layer.q_norm.reserve(d);
        mtp.layer.k_norm.reserve(d);
        size_t kv_elems = size_t(kv_heads) * max_time * d;
        if (kv_quant == 1) {
            size_t scale_elems = size_t(kv_heads) * max_time * (d >> 5);
            mtp.layer.kv_k8.reserve(kv_elems);
            mtp.layer.kv_v8.reserve(kv_elems);
            mtp.layer.kv_k8_scale.reserve(scale_elems);
            mtp.layer.kv_v8_scale.reserve(scale_elems);
        } else if (use_nf4) {
            mtp.layer.kv_k16.reserve(kv_elems);
            mtp.layer.kv_v16.reserve(kv_elems);
        } else {
            mtp.layer.kv_k32.reserve(kv_elems);
            mtp.layer.kv_v32.reserve(kv_elems);
        }
        alloc_matrix(mtp.layer.gate_proj, ff, h, use_nf4);
        alloc_matrix(mtp.layer.up_proj, ff, h, use_nf4);
        alloc_matrix(mtp.layer.down_proj, h, ff, use_nf4);

        if (num_linear > 0) {
            mtp.all_conv_snap.reserve(size_t(kMaxMtpDraft) * all_conv_state.capacity);
            mtp.all_ssm_snap.reserve(size_t(kMaxMtpDraft) * all_ssm_state.capacity);
        }
        mtp.last_target_hidden.reserve(h);
        mtp.prefill_hidden.reserve(size_t(kPrefillChunk) * h);
        mtp.verify_hidden.reserve(size_t(kMaxMtpVerify) * h);
        mtp.verify_logits.reserve(size_t(kMaxMtpVerify) * vocab);
        mtp.in_emb.reserve(size_t(kPrefillChunk) * h);
        mtp.in_hid.reserve(size_t(kPrefillChunk) * h);
        mtp.concat.reserve(size_t(kPrefillChunk) * 2 * h);
        mtp.mtp_x.reserve(size_t(kPrefillChunk) * h);
        mtp.step_hidden.reserve(size_t(kPrefillChunk) * h);
        mtp.verify_ids_dev.reserve(kMaxMtpVerify);
        mtp.kv_len = 0;
        mtp.step_kv_len = 0;
        mtp.allocated = true;
    }

    bool has_mtp() const {
        return mtp.allocated && mtp.pre_fc_norm_emb_loaded && mtp.pre_fc_norm_hid_loaded &&
               mtp.norm_loaded && mtp.fc.loaded && mtp.layer.in_norm_loaded &&
               mtp.layer.post_norm_loaded && mtp.layer.q_proj.loaded &&
               mtp.layer.k_proj.loaded && mtp.layer.v_proj.loaded &&
               mtp.layer.o_proj.loaded && mtp.layer.q_norm_loaded &&
               mtp.layer.k_norm_loaded && mtp.layer.gate_proj.loaded &&
               mtp.layer.up_proj.loaded && mtp.layer.down_proj.loaded;
    }

    void reset() {
        kv_len = 0;
        mtp.kv_len = 0;
        mtp.step_kv_len = 0;
        if (num_linear > 0) {
            check(cudaMemsetAsync(all_conv_state.p, 0, all_conv_state.capacity * sizeof(float), stream));
            check(cudaMemsetAsync(all_ssm_state.p, 0, all_ssm_state.capacity * sizeof(float), stream));
        }
        check(cudaStreamSynchronize(stream));
    }

    void repack_matrix_to_marlin(Q35Matrix& mat, Buffer<BF>& stage, size_t cap) {
        if (!can_nf4(mat.rows, mat.cols)) return;
        unsigned char* dst_codes = mat.dev_codes();
        const size_t strip_bytes = size_t(4) * mat.cols;
        const size_t num_row_tiles = size_t(mat.rows >> 3);
        const size_t max_strips = std::min(num_row_tiles, (cap * sizeof(BF)) / strip_bytes);
        if (max_strips == 0) return;
        for (size_t rt_start = 0; rt_start < num_row_tiles; rt_start += max_strips) {
            const size_t rt_count = std::min(max_strips, num_row_tiles - rt_start);
            nf4::repack_to_marlin<<<dim3(mat.cols >> 7, int(rt_count)), 32, 0, stream>>>(
                dst_codes, reinterpret_cast<uint4*>(stage.p),
                int(rt_start), int(rt_count), mat.cols);
            check(cudaMemcpyAsync(dst_codes + rt_start * strip_bytes, stage.p,
                                  rt_count * strip_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        mat.marlin = true;
    }

    void upload_matrix(Q35Matrix& mat, const void* data, size_t count, int elem_bytes,
                       bool allow_marlin = true) {
        require(data && count == mat.numel(), "Unexpected Qwen 3.5 matrix size");
        require(elem_bytes == int(sizeof(BF)) || elem_bytes == int(sizeof(float)),
                "Unsupported Qwen 3.5 weight dtype");
        unsigned char* dst_codes = mat.dev_codes();
        if (dst_codes) {
            constexpr size_t kMaxStage = 8 * 1024 * 1024;
            size_t cap = (std::min(count, kMaxStage) / 64) * 64;
            require(cap >= 64, "Invalid NF4 stage size");
            Buffer<BF> stage;
            stage.reserve(cap);
            Buffer<float> stage_f32;
            if (elem_bytes == int(sizeof(float))) stage_f32.reserve(cap);
            check(cudaMemsetAsync(invalid_flag.p, 0, sizeof(int), stream));
            for (size_t done = 0; done < count; done += cap) {
                size_t step = std::min(count - done, cap);
                if (elem_bytes == int(sizeof(BF))) {
                    check(cudaMemcpyAsync(stage.p, static_cast<const BF*>(data) + done,
                                          step * sizeof(BF), cudaMemcpyHostToDevice, stream));
                } else {
                    check(cudaMemcpyAsync(stage_f32.p, static_cast<const float*>(data) + done,
                                          step * sizeof(float), cudaMemcpyHostToDevice, stream));
                    qwen35_f32_to_bf16_copy<<<blocks(int(step)), threads, 0, stream>>>(
                        stage_f32.p, stage.p, int(step));
                }
                nf4::pack<<<blocks(int(step / 2)), threads, 0, stream>>>(
                    reinterpret_cast<__nv_bfloat162*>(stage.p),
                    dst_codes + done / 2, mat.absmax.p + done / 64,
                    int(step / 2), invalid_flag.p);
            }
            int invalid = 0;
            check(cudaMemcpyAsync(&invalid, invalid_flag.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            require(!invalid, "Nonfinite Qwen 3.5 weight");
            if (allow_marlin) {
                repack_matrix_to_marlin(mat, stage, cap);
            }
            if (mat.host_codes_ptr) {
                check(cudaMemcpyAsync(mat.host_codes_ptr, dst_codes, mat.code_bytes,
                                      cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
            }
        } else if (mat.low.p) {
            if (elem_bytes == int(sizeof(BF))) {
                check(cudaMemcpyAsync(mat.low.p, data, count * sizeof(BF), cudaMemcpyHostToDevice, stream));
            } else {
                Buffer<float> stage_f32;
                stage_f32.reserve(count);
                check(cudaMemcpyAsync(stage_f32.p, data, count * sizeof(float), cudaMemcpyHostToDevice, stream));
                qwen35_f32_to_bf16_copy<<<blocks(int(count)), threads, 0, stream>>>(
                    stage_f32.p, mat.low.p, int(count));
            }
            check(cudaStreamSynchronize(stream));
        } else {
            if (elem_bytes == int(sizeof(float))) {
                check(cudaMemcpyAsync(mat.f32.p, data, count * sizeof(float), cudaMemcpyHostToDevice, stream));
            } else {
                Buffer<BF> stage_bf16;
                stage_bf16.reserve(count);
                check(cudaMemcpyAsync(stage_bf16.p, data, count * sizeof(BF), cudaMemcpyHostToDevice, stream));
                qwen35_bf16_to_f32_copy<<<blocks(int(count)), threads, 0, stream>>>(
                    stage_bf16.p, mat.f32.p, int(count));
            }
            check(cudaStreamSynchronize(stream));
        }
        mat.loaded = true;
    }

    void upload_f32_vec(Buffer<float>& dst, bool& flag, const void* data, size_t count,
                        int elem_bytes, bool zero_centered_plus_one) {
        require(data && count == dst.capacity, "Unexpected Qwen 3.5 vector size");
        require(elem_bytes == int(sizeof(BF)) || elem_bytes == int(sizeof(float)),
                "Unsupported Qwen 3.5 vector dtype");
        std::vector<float> host(count);
        if (elem_bytes == int(sizeof(float))) {
            const float* src = static_cast<const float*>(data);
            for (size_t i = 0; i < count; ++i) host[i] = src[i] + (zero_centered_plus_one ? 1.f : 0.f);
        } else {
            const BF* src = static_cast<const BF*>(data);
            for (size_t i = 0; i < count; ++i) {
                host[i] = __bfloat162float(src[i]) + (zero_centered_plus_one ? 1.f : 0.f);
            }
        }
        for (size_t i = 0; i < count; ++i) require(std::isfinite(host[i]), "Nonfinite Qwen 3.5 vector");
        check(cudaMemcpyAsync(dst.p, host.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
        flag = true;
    }

    void load_mtp_tensor(const std::string& name, const void* data, size_t count, int elem_bytes) {
        if (name == "mtp.pre_fc_norm_embedding.weight") {
            ensure_mtp_allocated();
            upload_f32_vec(mtp.pre_fc_norm_emb, mtp.pre_fc_norm_emb_loaded, data, count, elem_bytes, true);
        } else if (name == "mtp.pre_fc_norm_hidden.weight") {
            ensure_mtp_allocated();
            upload_f32_vec(mtp.pre_fc_norm_hid, mtp.pre_fc_norm_hid_loaded, data, count, elem_bytes, true);
        } else if (name == "mtp.fc.weight") {
            ensure_mtp_allocated();
            upload_matrix(mtp.fc, data, count, elem_bytes);
        } else if (name == "mtp.norm.weight") {
            ensure_mtp_allocated();
            upload_f32_vec(mtp.norm, mtp.norm_loaded, data, count, elem_bytes, true);
        } else if (name.rfind("mtp.layers.0.", 0) == 0) {
            ensure_mtp_allocated();
            std::string sub = name.substr(std::strlen("mtp.layers.0."));
            auto& layer = mtp.layer;
            if (sub == "input_layernorm.weight") upload_f32_vec(layer.in_norm, layer.in_norm_loaded, data, count, elem_bytes, true);
            else if (sub == "post_attention_layernorm.weight") upload_f32_vec(layer.post_norm, layer.post_norm_loaded, data, count, elem_bytes, true);
            else if (sub == "self_attn.q_proj.weight") upload_matrix(layer.q_proj, data, count, elem_bytes);
            else if (sub == "self_attn.k_proj.weight") upload_matrix(layer.k_proj, data, count, elem_bytes);
            else if (sub == "self_attn.v_proj.weight") upload_matrix(layer.v_proj, data, count, elem_bytes);
            else if (sub == "self_attn.o_proj.weight") upload_matrix(layer.o_proj, data, count, elem_bytes);
            else if (sub == "self_attn.q_norm.weight") upload_f32_vec(layer.q_norm, layer.q_norm_loaded, data, count, elem_bytes, true);
            else if (sub == "self_attn.k_norm.weight") upload_f32_vec(layer.k_norm, layer.k_norm_loaded, data, count, elem_bytes, true);
            else if (sub == "mlp.gate_proj.weight") upload_matrix(layer.gate_proj, data, count, elem_bytes);
            else if (sub == "mlp.up_proj.weight") upload_matrix(layer.up_proj, data, count, elem_bytes);
            else if (sub == "mlp.down_proj.weight") upload_matrix(layer.down_proj, data, count, elem_bytes);
            else require(false, ("Unexpected Qwen 3.5 MTP layer tensor: " + name).c_str());
        }
    }

    void load_tensor(const char* raw_name, const void* data, size_t count, int elem_bytes) {
        require(raw_name && data, "Invalid Qwen 3.5 tensor load arguments");
        std::string name(raw_name);
        if (name.rfind("model.visual.", 0) == 0) return;
        if (name.rfind("mtp.", 0) == 0) {
            load_mtp_tensor(name, data, count, elem_bytes);
            return;
        }
        if (name.rfind("model.language_model.", 0) == 0) {
            name = name.substr(std::strlen("model.language_model."));
        } else if (name.rfind("model.", 0) == 0) {
            name = name.substr(std::strlen("model."));
        }

        if (name == "embed_tokens.weight") {
            if (host_embeddings) {
                require(count == size_t(vocab) * h, "Unexpected embed_tokens size");
                if (host_embed_is_bf16) {
                    if (elem_bytes == int(sizeof(BF))) {
                        std::memcpy(host_embed_bf16.data(), data, count * sizeof(BF));
                    } else {
                        const float* src = static_cast<const float*>(data);
                        for (size_t i = 0; i < count; ++i) host_embed_bf16[i] = __float2bfloat16_rn(src[i]);
                    }
                } else {
                    if (elem_bytes == int(sizeof(float))) {
                        std::memcpy(host_embed_f32.data(), data, count * sizeof(float));
                    } else {
                        const BF* src = static_cast<const BF*>(data);
                        for (size_t i = 0; i < count; ++i) host_embed_f32[i] = __bfloat162float(src[i]);
                    }
                }
                host_embed_loaded = true;
            } else {
                upload_matrix(embed_weight, data, count, elem_bytes, false);
            }
            return;
        }
        if (name == "lm_head.weight") {
            if (!tied) upload_matrix(head_weight, data, count, elem_bytes);
            return;
        }
        if (name == "norm.weight") {
            upload_f32_vec(final_norm, final_norm_loaded, data, count, elem_bytes, rms_unit_offset);
            return;
        }
        if (name.rfind("layers.", 0) != 0) return;
        size_t dot = name.find('.', 7);
        require(dot != std::string::npos, "Malformed Qwen 3.5 layer tensor name");
        int l = std::stoi(name.substr(7, dot - 7));
        require(l >= 0 && l < depth, "Out-of-range Qwen 3.5 layer index");
        std::string sub = name.substr(dot + 1);
        auto& layer = *layers[l];

        if (sub == "input_layernorm.weight") {
            upload_f32_vec(layer.in_norm, layer.in_norm_loaded, data, count, elem_bytes, rms_unit_offset);
        } else if (sub == "post_attention_layernorm.weight") {
            upload_f32_vec(layer.post_norm, layer.post_norm_loaded, data, count, elem_bytes, rms_unit_offset);
        } else if (is_moe && sub == "mlp.gate.weight") {
            upload_matrix(layer.router_w, data, count, elem_bytes, false);
        } else if (has_shared_expert && sub == "mlp.shared_expert_gate.weight") {
            upload_matrix(layer.shared_gate_w, data, count, elem_bytes, false);
        } else if (has_shared_expert && sub == "mlp.shared_expert.gate_proj.weight") {
            upload_matrix(layer.shared_gate_proj, data, count, elem_bytes);
        } else if (has_shared_expert && sub == "mlp.shared_expert.up_proj.weight") {
            upload_matrix(layer.shared_up_proj, data, count, elem_bytes);
        } else if (has_shared_expert && sub == "mlp.shared_expert.down_proj.weight") {
            upload_matrix(layer.shared_down_proj, data, count, elem_bytes);
        } else if (!is_moe && sub == "mlp.gate_proj.weight") {
            upload_matrix(layer.gate_proj, data, count, elem_bytes);
        } else if (!is_moe && sub == "mlp.up_proj.weight") {
            upload_matrix(layer.up_proj, data, count, elem_bytes);
        } else if (!is_moe && sub == "mlp.down_proj.weight") {
            upload_matrix(layer.down_proj, data, count, elem_bytes);
        } else if (!layer.is_linear) {
            if (sub == "self_attn.q_proj.weight") upload_matrix(layer.q_proj, data, count, elem_bytes);
            else if (sub == "self_attn.k_proj.weight") upload_matrix(layer.k_proj, data, count, elem_bytes);
            else if (sub == "self_attn.v_proj.weight") upload_matrix(layer.v_proj, data, count, elem_bytes);
            else if (sub == "self_attn.o_proj.weight") upload_matrix(layer.o_proj, data, count, elem_bytes);
            else if (use_qk_norm && sub == "self_attn.q_norm.weight") upload_f32_vec(layer.q_norm, layer.q_norm_loaded, data, count, elem_bytes, rms_unit_offset);
            else if (use_qk_norm && sub == "self_attn.k_norm.weight") upload_f32_vec(layer.k_norm, layer.k_norm_loaded, data, count, elem_bytes, rms_unit_offset);
            else if (has_attn_sinks && sub == "self_attn.sinks") upload_f32_vec(layer.attn_sinks, layer.attn_sinks_loaded, data, count, elem_bytes, false);
            else require(false, ("Unexpected Qwen 3.5 full-attention tensor: " + name).c_str());
        } else {
            if (sub == "linear_attn.in_proj_qkv.weight") upload_matrix(layer.in_proj_qkv, data, count, elem_bytes);
            else if (sub == "linear_attn.in_proj_z.weight") upload_matrix(layer.in_proj_z, data, count, elem_bytes);
            else if (sub == "linear_attn.in_proj_b.weight") upload_matrix(layer.in_proj_b, data, count, elem_bytes);
            else if (sub == "linear_attn.in_proj_a.weight") upload_matrix(layer.in_proj_a, data, count, elem_bytes);
            else if (sub == "linear_attn.out_proj.weight") upload_matrix(layer.out_proj, data, count, elem_bytes);
            else if (sub == "linear_attn.conv1d.weight") upload_f32_vec(layer.conv_w, layer.conv_w_loaded, data, count, elem_bytes, false);
            else if (sub == "linear_attn.A_log") upload_f32_vec(layer.a_log, layer.a_log_loaded, data, count, elem_bytes, false);
            else if (sub == "linear_attn.dt_bias") upload_f32_vec(layer.dt_bias, layer.dt_bias_loaded, data, count, elem_bytes, false);
            else if (sub == "linear_attn.norm.weight") upload_f32_vec(layer.lin_norm, layer.lin_norm_loaded, data, count, elem_bytes, false);
            else require(false, ("Unexpected Qwen 3.5 linear-attention tensor: " + name).c_str());
        }
    }

    void load_expert_batch(int layer_idx, int proj_kind, int start_expert, int count_experts,
                           const void* data, size_t per_expert_count, int elem_bytes) {
        require(is_moe, "load_expert_batch requires a Qwen 3.5 MoE engine");
        require(layer_idx >= 0 && layer_idx < depth, "Out-of-range MoE layer_idx");
        require(proj_kind >= 0 && proj_kind < 3, "Invalid MoE proj_kind (expected 0=gate,1=up,2=down)");
        require(count_experts >= 1 && start_expert >= 0 &&
                start_expert + count_experts <= num_experts,
                "Out-of-range MoE expert batch range");
        require(data && per_expert_count == size_t(moe_ff) * size_t(h),
                "Unexpected MoE expert matrix size");
        require(elem_bytes == int(sizeof(BF)) || elem_bytes == int(sizeof(float)),
                "Unsupported MoE expert weight dtype");

        const int rows = (proj_kind == 2) ? h : moe_ff;
        const int cols = (proj_kind == 2) ? moe_ff : h;
        const size_t total_elems = size_t(count_experts) * per_expert_count;
        require(total_elems <= size_t(INT_MAX), "MoE expert batch exceeds int index range");

        if (exp_use_nf4) {
            const size_t code_bytes = per_expert_count / 2;
            const size_t scale_elems = per_expert_count / 64;
            const size_t scale_bytes = scale_elems * sizeof(BF);
            moe_load_stage_bf16.reserve(total_elems);
            moe_load_codes.reserve(size_t(count_experts) * code_bytes);
            moe_load_marlin.reserve(size_t(count_experts) * code_bytes);
            moe_load_scales.reserve(size_t(count_experts) * scale_elems);
            check(cudaMemsetAsync(invalid_flag.p, 0, sizeof(int), stream));
            if (elem_bytes == int(sizeof(BF))) {
                check(cudaMemcpyAsync(moe_load_stage_bf16.p, data, total_elems * sizeof(BF),
                                      cudaMemcpyHostToDevice, stream));
            } else {
                moe_load_stage_f32.reserve(total_elems);
                check(cudaMemcpyAsync(moe_load_stage_f32.p, data, total_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                qwen35_f32_to_bf16_copy<<<blocks(int(total_elems)), threads, 0, stream>>>(
                    moe_load_stage_f32.p, moe_load_stage_bf16.p, int(total_elems));
            }
            nf4::pack<<<blocks(int(total_elems / 2)), threads, 0, stream>>>(
                reinterpret_cast<__nv_bfloat162*>(moe_load_stage_bf16.p),
                moe_load_codes.p, moe_load_scales.p, int(total_elems / 2), invalid_flag.p);
            const int num_row_tiles = rows >> 3;
            for (int b = 0; b < count_experts; ++b) {
                const int expert_idx = start_expert + b;
                const size_t global_idx = size_t(layer_idx) * size_t(num_experts) + size_t(expert_idx);
                unsigned char* src_codes = moe_load_codes.p + size_t(b) * code_bytes;
                unsigned char* src_marlin = moe_load_marlin.p + size_t(b) * code_bytes;
                const BF* src_scales = moe_load_scales.p + size_t(b) * scale_elems;
                nf4::repack_to_marlin<<<dim3(cols >> 7, num_row_tiles), 32, 0, stream>>>(
                    src_codes, reinterpret_cast<uint4*>(src_marlin), 0, num_row_tiles, cols);
                if (expert_cache_slots == 0) {
                    unsigned char* gpu_slot = gpu_expert_pool.p + global_idx * expert_slot_bytes;
                    check(cudaMemcpyAsync(gpu_slot + exp_code_off[proj_kind], src_marlin,
                                          code_bytes, cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpyAsync(gpu_slot + exp_scale_off[proj_kind], src_scales,
                                          scale_bytes, cudaMemcpyDeviceToDevice, stream));
                } else {
                    unsigned char* host_slot = host_expert_store + global_idx * expert_slot_bytes;
                    check(cudaMemcpyAsync(host_slot + exp_code_off[proj_kind], src_marlin,
                                          code_bytes, cudaMemcpyDeviceToHost, stream));
                    check(cudaMemcpyAsync(host_slot + exp_scale_off[proj_kind], src_scales,
                                          scale_bytes, cudaMemcpyDeviceToHost, stream));
                }
            }
            int invalid = 0;
            check(cudaMemcpyAsync(&invalid, invalid_flag.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            require(!invalid, "Nonfinite Qwen 3.5 MoE expert weight");
        } else {
            const size_t elem_b = use_nf4 ? sizeof(BF) : sizeof(float);
            const size_t mat_bytes = per_expert_count * elem_b;
            const unsigned char* base_src = static_cast<const unsigned char*>(data);
            bool need_sync = false;
            if (expert_cache_slots == 0) {
                if (use_nf4 && elem_bytes != int(sizeof(BF))) {
                    moe_load_stage_f32.reserve(total_elems);
                } else if (!use_nf4 && elem_bytes != int(sizeof(float))) {
                    moe_load_stage_bf16.reserve(total_elems);
                }
                need_sync = true;
            }
            for (int b = 0; b < count_experts; ++b) {
                const int expert_idx = start_expert + b;
                const size_t global_idx = size_t(layer_idx) * size_t(num_experts) + size_t(expert_idx);
                const unsigned char* src_ptr =
                    base_src + size_t(b) * per_expert_count * size_t(elem_bytes);
                unsigned char* dst = (expert_cache_slots == 0)
                    ? (gpu_expert_pool.p + global_idx * expert_slot_bytes + exp_code_off[proj_kind])
                    : (host_expert_store + global_idx * expert_slot_bytes + exp_code_off[proj_kind]);
                if (expert_cache_slots == 0) {
                    if (use_nf4) {
                        if (elem_bytes == int(sizeof(BF))) {
                            check(cudaMemcpyAsync(dst, src_ptr, mat_bytes,
                                                  cudaMemcpyHostToDevice, stream));
                        } else {
                            float* stage_ptr = moe_load_stage_f32.p + size_t(b) * per_expert_count;
                            check(cudaMemcpyAsync(stage_ptr, src_ptr, per_expert_count * sizeof(float),
                                                  cudaMemcpyHostToDevice, stream));
                            qwen35_f32_to_bf16_copy<<<blocks(int(per_expert_count)), threads, 0, stream>>>(
                                stage_ptr, reinterpret_cast<BF*>(dst), int(per_expert_count));
                        }
                    } else {
                        if (elem_bytes == int(sizeof(float))) {
                            check(cudaMemcpyAsync(dst, src_ptr, mat_bytes,
                                                  cudaMemcpyHostToDevice, stream));
                        } else {
                            BF* stage_ptr = moe_load_stage_bf16.p + size_t(b) * per_expert_count;
                            check(cudaMemcpyAsync(stage_ptr, src_ptr, per_expert_count * sizeof(BF),
                                                  cudaMemcpyHostToDevice, stream));
                            qwen35_bf16_to_f32_copy<<<blocks(int(per_expert_count)), threads, 0, stream>>>(
                                stage_ptr, reinterpret_cast<float*>(dst), int(per_expert_count));
                        }
                    }
                } else {
                    if (use_nf4) {
                        BF* out_bf = reinterpret_cast<BF*>(dst);
                        if (elem_bytes == int(sizeof(BF))) {
                            std::memcpy(out_bf, src_ptr, mat_bytes);
                        } else {
                            const float* src = reinterpret_cast<const float*>(src_ptr);
                            for (size_t i = 0; i < per_expert_count; ++i) {
                                out_bf[i] = __float2bfloat16_rn(src[i]);
                            }
                        }
                    } else {
                        float* out_f = reinterpret_cast<float*>(dst);
                        if (elem_bytes == int(sizeof(float))) {
                            std::memcpy(out_f, src_ptr, mat_bytes);
                        } else {
                            const BF* src = reinterpret_cast<const BF*>(src_ptr);
                            for (size_t i = 0; i < per_expert_count; ++i) {
                                out_f[i] = __bfloat162float(src[i]);
                            }
                        }
                    }
                }
            }
            if (need_sync) {
                check(cudaGetLastError());
                check(cudaStreamSynchronize(stream));
            }
        }
        for (int b = 0; b < count_experts; ++b) {
            layers[layer_idx]->expert_proj_loaded[size_t(start_expert + b) * 3 + size_t(proj_kind)] = 1;
        }
    }

    void load_expert_tensor(int layer_idx, int expert_idx, int proj_kind,
                            const void* data, size_t count, int elem_bytes) {
        load_expert_batch(layer_idx, proj_kind, expert_idx, 1, data, count, elem_bytes);
    }

    void check_all_loaded() {
        require(host_embeddings ? host_embed_loaded : embed_weight.loaded, "Missing Qwen 3.5 embed_tokens");
        require(tied || head_weight.loaded, "Missing Qwen 3.5 lm_head");
        require(final_norm_loaded, "Missing Qwen 3.5 final norm");
        for (int l = 0; l < depth; ++l) {
            const auto& layer = *layers[l];
            require(layer.in_norm_loaded && layer.post_norm_loaded, "Missing Qwen 3.5 layer norm");
            if (is_moe) {
                require(layer.router_w.loaded, "Missing MoE router weight");
                if (has_shared_expert) {
                    require(layer.shared_gate_w.loaded &&
                            layer.shared_gate_proj.loaded && layer.shared_up_proj.loaded &&
                            layer.shared_down_proj.loaded,
                            "Missing Qwen 3.5 MoE shared expert weight");
                }
                for (uint8_t loaded_flag : layer.expert_proj_loaded) {
                    require(loaded_flag != 0, "Missing Qwen 3.5 MoE routed expert weight");
                }
            } else {
                require(layer.gate_proj.loaded && layer.up_proj.loaded && layer.down_proj.loaded,
                        "Missing Qwen 3.5 MLP weight");
            }
            if (layer.is_linear) {
                require(layer.in_proj_qkv.loaded && layer.in_proj_z.loaded && layer.in_proj_b.loaded &&
                        layer.in_proj_a.loaded && layer.out_proj.loaded && layer.conv_w_loaded &&
                        layer.a_log_loaded && layer.dt_bias_loaded && layer.lin_norm_loaded,
                        "Missing Qwen 3.5 linear_attn weight");
            } else {
                require(layer.q_proj.loaded && layer.k_proj.loaded && layer.v_proj.loaded &&
                        layer.o_proj.loaded,
                        "Missing full-attention projection weight");
                if (use_qk_norm) {
                    require(layer.q_norm_loaded && layer.k_norm_loaded,
                            "Missing full-attention q_norm/k_norm weight");
                }
                if (has_attn_sinks) {
                    require(layer.attn_sinks_loaded, "Missing gpt-oss self_attn.sinks weight");
                }
            }
        }
        release_expert_load_staging();
    }

    void set_cpu_moe_layers(int n) {
        require(n >= 0 && n <= depth, "Invalid cpu_moe_layers count");
        cpu_moe_layers = n;
    }

    void set_qat_mode(int mode) {
        require(mode >= 0 && mode <= 2, "qat_mode must be 0 (none), 1 (int4), or 2 (fp8)");
        qat_mode = mode;
    }

    void hidden_state(const int* ids, int count, float* out_hidden) {
        check_all_loaded();
        require(ids && out_hidden && count > 0 && count <= max_time, "Invalid hidden_state args");
        for (int pos = 0; pos < count; pos += prefill_chunk) {
            int m = std::min(prefill_chunk, count - pos);
            stage_inputs(ids + pos, m);
            launch_compute(m, pos, nullptr, false, false);
            rms<false><<<m, threads, 0, stream>>>(
                x.p, final_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
            check(cudaMemcpyAsync(out_hidden + size_t(pos) * h, norm_buf.p,
                                  size_t(m) * h * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        reset();
    }

    void prefill_embeds(const float* host_embeds, int count, float* out_logits) {
        check_all_loaded();
        require(host_embeds && out_logits && count > 0 && count <= max_time,
                "Invalid prefill_embeds args");
        reset();
        for (int pos = 0; pos < count; pos += prefill_chunk) {
            int m = std::min(prefill_chunk, count - pos);
            bool last = (pos + m) == count;
            check(cudaMemcpyAsync(x.p, host_embeds + size_t(pos) * h,
                                  size_t(m) * h * sizeof(float), cudaMemcpyHostToDevice, stream));
            launch_compute(m, pos, nullptr, last, false);
        }
        kv_len = count;
        check(cudaMemcpyAsync(out_logits, logits_dev.p, size_t(vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void set_kv_quant(int mode) {
        require(mode == 0 || mode == 1, "Invalid Qwen 3.5 KV cache quant mode");
        require(kv_len == 0, "Cannot change Qwen 3.5 KV cache quant while kv_len > 0");
        if (mode == 1) {
            require((d % 32) == 0, "q8_0 KV cache requires head_dim divisible by 32");
        }
        if (mode == kv_quant) return;
        kv_quant = mode;
        const size_t kv_elems = size_t(kv_heads) * max_time * d;
        const size_t scale_elems = size_t(kv_heads) * max_time * (d >> 5);
        auto switch_layer = [&](Layer& layer) {
            if (layer.is_linear) return;
            layer.kv_k16 = Buffer<BF>();
            layer.kv_v16 = Buffer<BF>();
            layer.kv_k32 = Buffer<float>();
            layer.kv_v32 = Buffer<float>();
            layer.kv_k8 = Buffer<int8_t>();
            layer.kv_v8 = Buffer<int8_t>();
            layer.kv_k8_scale = Buffer<BF>();
            layer.kv_v8_scale = Buffer<BF>();
            layer.batch_kv_k16 = Buffer<BF>();
            layer.batch_kv_v16 = Buffer<BF>();
            layer.batch_kv_k32 = Buffer<float>();
            layer.batch_kv_v32 = Buffer<float>();
            layer.batch_kv_k8 = Buffer<int8_t>();
            layer.batch_kv_v8 = Buffer<int8_t>();
            layer.batch_kv_k8_scale = Buffer<BF>();
            layer.batch_kv_v8_scale = Buffer<BF>();
            if (kv_quant == 1) {
                layer.kv_k8.reserve(kv_elems);
                layer.kv_v8.reserve(kv_elems);
                layer.kv_k8_scale.reserve(scale_elems);
                layer.kv_v8_scale.reserve(scale_elems);
            } else if (use_nf4) {
                layer.kv_k16.reserve(kv_elems);
                layer.kv_v16.reserve(kv_elems);
            } else {
                layer.kv_k32.reserve(kv_elems);
                layer.kv_v32.reserve(kv_elems);
            }
        };
        for (int l = 0; l < depth; ++l) switch_layer(*layers[l]);
        if (mtp.allocated) switch_layer(mtp.layer);
        batch_cap = 0;
        invalidate_decode_graph();
        invalidate_batch_decode_graph();
        check(cudaStreamSynchronize(stream));
    }

    void set_optimizer_mode(int mode) {
        require(mode == 0 || mode == 1, "Invalid Qwen 3.5 optimizer mode");
        if (mode == optim_mode) return;
        optim_mode = mode;
        if (train.initialized && train.lora_count > 0) {
            if (mode == 1) {
                train.lora_m = Buffer<float>();
                train.lora_v = Buffer<float>();
                const size_t num_groups = (size_t(train.lora_count) + 255) / 256;
                train.lora_m8.reserve(size_t(train.lora_count));
                train.lora_v8.reserve(size_t(train.lora_count));
                train.lora_m8_scale.reserve(num_groups);
                train.lora_v8_scale.reserve(num_groups);
                check(cudaMemsetAsync(train.lora_m8.p, 0, size_t(train.lora_count) * sizeof(int8_t), stream));
                check(cudaMemsetAsync(train.lora_v8.p, 0, size_t(train.lora_count) * sizeof(uint8_t), stream));
                check(cudaMemsetAsync(train.lora_m8_scale.p, 0, num_groups * sizeof(float), stream));
                check(cudaMemsetAsync(train.lora_v8_scale.p, 0, num_groups * sizeof(float), stream));
            } else {
                train.lora_m8 = Buffer<int8_t>();
                train.lora_v8 = Buffer<uint8_t>();
                train.lora_m8_scale = Buffer<float>();
                train.lora_v8_scale = Buffer<float>();
                train.lora_m.reserve(size_t(train.lora_count));
                train.lora_v.reserve(size_t(train.lora_count));
                check(cudaMemsetAsync(train.lora_m.p, 0, size_t(train.lora_count) * sizeof(float), stream));
                check(cudaMemsetAsync(train.lora_v.p, 0, size_t(train.lora_count) * sizeof(float), stream));
            }
            check(cudaStreamSynchronize(stream));
        }
    }

    Q35Matrix* find_matrix_by_name(const char* raw_name) {
        if (!raw_name) return nullptr;
        std::string name(raw_name);
        if (name.rfind("model.language_model.", 0) == 0) {
            name = name.substr(std::strlen("model.language_model."));
        } else if (name.rfind("model.", 0) == 0) {
            name = name.substr(std::strlen("model."));
        }
        if (name == "embed_tokens.weight") return host_embeddings ? nullptr : &embed_weight;
        if (name == "lm_head.weight") return tied ? nullptr : &head_weight;
        if (name.rfind("layers.", 0) != 0) return nullptr;
        size_t dot = name.find('.', 7);
        if (dot == std::string::npos) return nullptr;
        int l = std::stoi(name.substr(7, dot - 7));
        if (l < 0 || l >= depth) return nullptr;
        std::string sub = name.substr(dot + 1);
        auto& layer = *layers[l];
        if (!is_moe) {
            if (sub == "mlp.gate_proj.weight") return &layer.gate_proj;
            if (sub == "mlp.up_proj.weight") return &layer.up_proj;
            if (sub == "mlp.down_proj.weight") return &layer.down_proj;
        } else {
            if (sub == "mlp.shared_expert.gate_proj.weight") return &layer.shared_gate_proj;
            if (sub == "mlp.shared_expert.up_proj.weight") return &layer.shared_up_proj;
            if (sub == "mlp.shared_expert.down_proj.weight") return &layer.shared_down_proj;
        }
        if (!layer.is_linear) {
            if (sub == "self_attn.q_proj.weight") return &layer.q_proj;
            if (sub == "self_attn.k_proj.weight") return &layer.k_proj;
            if (sub == "self_attn.v_proj.weight") return &layer.v_proj;
            if (sub == "self_attn.o_proj.weight") return &layer.o_proj;
        } else {
            if (sub == "linear_attn.in_proj_qkv.weight") return &layer.in_proj_qkv;
            if (sub == "linear_attn.in_proj_z.weight") return &layer.in_proj_z;
            if (sub == "linear_attn.out_proj.weight") return &layer.out_proj;
        }
        return nullptr;
    }

    void load_ggml(const char* raw_name, int ggml_type, const void* bytes, size_t byte_len) {
        require(raw_name && bytes && byte_len > 0, "Invalid qwen35_load_ggml arguments");
        Q35Matrix* mat = find_matrix_by_name(raw_name);
        require(mat != nullptr, "Unsupported tensor name for qwen35_load_ggml");
        const int blk_elems = ggml_cuda::block_elements(ggml_type);
        const size_t blk_bytes = ggml_cuda::block_bytes(ggml_type);
        require(blk_elems > 0 && (mat->cols % blk_elems) == 0,
                "Unsupported GGML type or unaligned cols for qwen35_load_ggml");
        const size_t expected = size_t(mat->rows) * size_t(mat->cols / blk_elems) * blk_bytes;
        require(byte_len == expected, "GGML tensor byte length mismatch");
        mat->ggml_raw.reserve(byte_len);
        check(cudaMemcpyAsync(mat->ggml_raw.p, bytes, byte_len, cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
        mat->ggml_type = ggml_type;
        mat->codes = Buffer<unsigned char>();
        mat->codes_ptr = nullptr;
        mat->absmax = Buffer<BF>();
        mat->low = Buffer<BF>();
        mat->f32 = Buffer<float>();
        mat->marlin = false;
        mat->loaded = true;
    }

    void linear_raw(const float* in, int m,
                    unsigned char* mat_codes, const BF* mat_absmax,
                    const BF* mat_low, const float* mat_f32,
                    int rows, int cols, bool marlin, float* out) {
        const float one = 1.f;
        const float zero = 0.f;
        const size_t numel = size_t(rows) * size_t(cols);
        if (mat_codes) {
            if (marlin && m == 1) {
                nf4::gemv_marlin<<<((rows >> 3) + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint4*>(mat_codes), mat_absmax, in, out, rows, cols);
            } else if (marlin && m >= 2 && m <= Decoder::kMaxVerifyTokens) {
                nf4::launch_gemm_marlin(
                    reinterpret_cast<const unsigned*>(mat_codes), mat_absmax, in, out, m, rows, cols,
                    stream, split_buf.p, split_buf.capacity);
            } else if (!marlin && m == 1 && (cols % 64) == 0) {
                const unsigned* packed = reinterpret_cast<const unsigned*>(mat_codes);
                if (rows > 1024) {
                    nf4::gemv<8, true><<<(rows + 31) / 32, 128, 0, stream>>>(
                        packed, mat_absmax, in, out, rows, cols);
                } else {
                    nf4::gemv<4, false><<<(rows + 15) / 16, 128, 0, stream>>>(
                        packed, mat_absmax, in, out, rows, cols);
                }
            } else if (!marlin && m >= 2 && m <= Decoder::kMaxVerifyTokens && (cols % 64) == 0) {
                nf4::launch_gemm_small_m(
                    reinterpret_cast<const unsigned*>(mat_codes), mat_absmax,
                    in, out, m, rows, cols, stream);
            } else {
                expand_w16.reserve(numel);
                if (marlin) {
                    nf4::expand_marlin<<<dim3(cols >> 7, rows >> 3), 32, 0, stream>>>(
                        reinterpret_cast<const uint4*>(mat_codes), mat_absmax,
                        reinterpret_cast<__nv_bfloat162*>(expand_w16.p), rows, cols);
                } else {
                    nf4::expand<<<blocks(int(numel / 8)), threads, 0, stream>>>(
                        reinterpret_cast<const unsigned*>(mat_codes), mat_absmax,
                        reinterpret_cast<uint4*>(expand_w16.p), int(numel / 8));
                }
                tmp_in16.reserve(size_t(m) * size_t(cols));
                qwen35_f32_to_bf16_copy<<<blocks(m * cols), threads, 0, stream>>>(
                    in, tmp_in16.p, m * cols);
                check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        rows, m, cols, &one,
                                        expand_w16.p, CUDA_R_16BF, cols,
                                        tmp_in16.p, CUDA_R_16BF, cols,
                                        &zero, out, CUDA_R_32F, rows,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                           "qwen35_nf4_cublas", rows, m, cols);
            }
        } else if (mat_low) {
            tmp_in16.reserve(size_t(m) * size_t(cols));
            qwen35_f32_to_bf16_copy<<<blocks(m * cols), threads, 0, stream>>>(
                in, tmp_in16.p, m * cols);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    rows, m, cols, &one,
                                    mat_low, CUDA_R_16BF, cols,
                                    tmp_in16.p, CUDA_R_16BF, cols,
                                    &zero, out, CUDA_R_32F, rows,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_bf16_cublas", rows, m, cols);
        } else {
            check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                   rows, m, cols, &one,
                                   mat_f32, cols, in, cols,
                                   &zero, out, rows),
                       "qwen35_f32_cublas", rows, m, cols);
        }
    }

    void linear(const float* in, int m, const Q35Matrix& mat, float* out) {
        if (mat.ggml_type != 0 && mat.ggml_raw.p) {
            if (m <= 4) {
                for (int r = 0; r < m; ++r) {
                    ggml_cuda::launch_gemv(
                        mat.ggml_type, mat.ggml_raw.p, in + size_t(r) * mat.cols,
                        out + size_t(r) * mat.rows, mat.rows, mat.cols, stream);
                }
                return;
            }
            const size_t blk_bytes = ggml_cuda::block_bytes(mat.ggml_type);
            const int blk_elems = ggml_cuda::block_elements(mat.ggml_type);
            const size_t row_bytes = size_t(mat.cols / blk_elems) * blk_bytes;
            const int row_chunk = std::max(1, std::min(mat.rows, int((size_t(8) * 1024 * 1024) / size_t(mat.cols))));
            expand_w16.reserve(size_t(row_chunk) * size_t(mat.cols));
            tmp_in16.reserve(size_t(m) * size_t(mat.cols));
            qwen35_f32_to_bf16_copy<<<blocks(m * mat.cols), threads, 0, stream>>>(
                in, tmp_in16.p, m * mat.cols);
            const float one = 1.f;
            const float zero = 0.f;
            for (int r0 = 0; r0 < mat.rows; r0 += row_chunk) {
                const int rc = std::min(row_chunk, mat.rows - r0);
                ggml_cuda::launch_expand_bf16(
                    mat.ggml_type, mat.ggml_raw.p + size_t(r0) * row_bytes, expand_w16.p, rc, mat.cols, stream);
                check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        rc, m, mat.cols, &one,
                                        expand_w16.p, CUDA_R_16BF, mat.cols,
                                        tmp_in16.p, CUDA_R_16BF, mat.cols,
                                        &zero, out + r0, CUDA_R_32F, mat.rows,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                           "qwen35_ggml_cublas", rc, m, mat.cols);
            }
            return;
        }
        linear_raw(in, m, mat.dev_codes(), mat.absmax.p, mat.low.p, mat.f32.p,
                   mat.rows, mat.cols, mat.marlin, out);
    }

    void linear_expert_slot(const float* in, int m, unsigned char* slot_ptr,
                            int proj_kind, float* out) {
        int rows = (proj_kind == 2) ? h : moe_ff;
        int cols = (proj_kind == 2) ? moe_ff : h;
        if (exp_use_nf4) {
            unsigned char* codes = slot_ptr + exp_code_off[proj_kind];
            const BF* scales = reinterpret_cast<const BF*>(slot_ptr + exp_scale_off[proj_kind]);
            linear_raw(in, m, codes, scales, nullptr, nullptr, rows, cols, true, out);
        } else if (use_nf4) {
            const BF* low = reinterpret_cast<const BF*>(slot_ptr + exp_code_off[proj_kind]);
            linear_raw(in, m, nullptr, nullptr, low, nullptr, rows, cols, false, out);
        } else {
            const float* f32 = reinterpret_cast<const float*>(slot_ptr + exp_code_off[proj_kind]);
            linear_raw(in, m, nullptr, nullptr, nullptr, f32, rows, cols, false, out);
        }
    }

    void linear_expert_slot_bwd(const float* dy, int m, unsigned char* slot_ptr,
                                int proj_kind, float* dx_accum) {
        int rows = (proj_kind == 2) ? h : moe_ff;
        int cols = (proj_kind == 2) ? moe_ff : h;
        const float one = 1.f;
        if (exp_use_nf4) {
            unsigned char* codes = slot_ptr + exp_code_off[proj_kind];
            const BF* scales = reinterpret_cast<const BF*>(slot_ptr + exp_scale_off[proj_kind]);
            expand_w16.reserve(size_t(rows) * size_t(cols));
            nf4::expand_marlin<<<dim3(cols >> 7, rows >> 3), 32, 0, stream>>>(
                reinterpret_cast<const uint4*>(codes), scales,
                reinterpret_cast<__nv_bfloat162*>(expand_w16.p), rows, cols);
            tmp_in16.reserve(size_t(m) * size_t(rows));
            qwen35_f32_to_bf16_copy<<<blocks(m * rows), threads, 0, stream>>>(
                dy, tmp_in16.p, m * rows);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    cols, m, rows, &one,
                                    expand_w16.p, CUDA_R_16BF, cols,
                                    tmp_in16.p, CUDA_R_16BF, rows,
                                    &one, dx_accum, CUDA_R_32F, cols,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_exp_nf4_bwd", cols, m, rows);
        } else if (use_nf4) {
            const BF* low = reinterpret_cast<const BF*>(slot_ptr + exp_code_off[proj_kind]);
            tmp_in16.reserve(size_t(m) * size_t(rows));
            qwen35_f32_to_bf16_copy<<<blocks(m * rows), threads, 0, stream>>>(
                dy, tmp_in16.p, m * rows);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    cols, m, rows, &one,
                                    low, CUDA_R_16BF, cols,
                                    tmp_in16.p, CUDA_R_16BF, rows,
                                    &one, dx_accum, CUDA_R_32F, cols,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_exp_bf16_bwd", cols, m, rows);
        } else {
            const float* f32 = reinterpret_cast<const float*>(slot_ptr + exp_code_off[proj_kind]);
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   cols, m, rows, &one,
                                   f32, cols, dy, rows,
                                   &one, dx_accum, cols),
                       "qwen35_exp_f32_bwd", cols, m, rows);
        }
    }

    unsigned char* get_expert_slot_for_train(int global_expert) {
        if (expert_cache_slots == 0) {
            return gpu_expert_pool.p + size_t(global_expert) * expert_slot_bytes;
        }
        int slot = expert_to_slot[global_expert];
        if (slot >= 0) {
            ++cur_pin_gen;
            slot_pin_gen[slot] = cur_pin_gen;
            lru_move_to_head(slot);
            return gpu_expert_pool.p + size_t(slot) * expert_slot_bytes;
        }
        ++cur_pin_gen;
        slot = lru_evict_and_assign(global_expert);
        unsigned char* dst = gpu_expert_pool.p + size_t(slot) * expert_slot_bytes;
        check(cudaMemcpyAsync(dst, host_expert_store + size_t(global_expert) * expert_slot_bytes,
                              expert_slot_bytes, cudaMemcpyHostToDevice, stream));
        return dst;
    }

    void lru_move_to_head(int slot) {
        if (slot == lru_head) return;
        int p = slot_prev[slot];
        int n = slot_next[slot];
        if (p >= 0) slot_next[p] = n;
        if (n >= 0) slot_prev[n] = p;
        if (slot == lru_tail) lru_tail = p;
        slot_prev[slot] = -1;
        slot_next[slot] = lru_head;
        if (lru_head >= 0) slot_prev[lru_head] = slot;
        lru_head = slot;
        if (lru_tail < 0) lru_tail = slot;
    }

    int lru_evict_and_assign(int global_expert) {
        int victim = lru_tail;
        while (victim >= 0 && slot_pin_gen[victim] == cur_pin_gen) {
            victim = slot_prev[victim];
        }
        require(victim >= 0, "MoE LRU cache exhausted all unpinned slots");
        int old_expert = slot_to_expert[victim];
        if (old_expert >= 0) {
            expert_to_slot[old_expert] = -1;
        }
        slot_to_expert[victim] = global_expert;
        expert_to_slot[global_expert] = victim;
        slot_pin_gen[victim] = cur_pin_gen;
        lru_move_to_head(victim);
        return victim;
    }

    void run_moe_mlp_block(Layer& layer, int layer_idx, float* x_ptr, int m) {
        rms<false><<<m, threads, 0, stream>>>(
            x_ptr, layer.post_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
        // 1. Router softmax -> top-k -> renorm, kick off D2H async
        linear(norm_buf.p, m, layer.router_w, moe_router_logits.p);
        qwen35_moe_router_topk<<<m, 256, size_t(num_experts) * sizeof(float), stream>>>(
            moe_router_logits.p, num_experts, top_k, moe_topk_ids_dev.p, moe_topk_w_dev.p);
        check(cudaMemcpyAsync(moe_topk_ids_host, moe_topk_ids_dev.p,
                              size_t(m) * size_t(top_k) * sizeof(int),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(moe_topk_w_host, moe_topk_w_dev.p,
                              size_t(m) * size_t(top_k) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaEventRecord(moe_router_done, stream));
        // 2. Overlap shared expert + sigmoid gate on GPU (when present) while router top-k D2H completes
        if (has_shared_expert) {
            linear(norm_buf.p, m, layer.shared_gate_proj, moe_gate_buf.p);
            linear(norm_buf.p, m, layer.shared_up_proj, moe_up_buf.p);
            if (mlp_act_mode == 1) {
                clamped_swiglu<false><<<blocks(m * shared_ff), threads, 0, stream>>>(
                    moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, m * shared_ff);
            } else {
                swiglu<false><<<blocks(m * shared_ff), threads, 0, stream>>>(
                    moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, m * shared_ff);
            }
            linear(moe_act_buf.p, m, layer.shared_down_proj, delta_buf.p);
            linear(norm_buf.p, m, layer.shared_gate_w, moe_shared_gate_logits.p);
            qwen35_sigmoid_scale_rows<<<blocks(m * h), threads, 0, stream>>>(
                delta_buf.p, moe_shared_gate_logits.p, m, h);
        } else {
            check(cudaMemsetAsync(delta_buf.p, 0, size_t(m) * size_t(h) * sizeof(float), stream));
        }
        check(cudaEventSynchronize(moe_router_done));

        const int layer_base = layer_idx * num_experts;
        if (cpu_moe_layers > 0 && host_expert_store != nullptr && layer_idx >= depth - cpu_moe_layers) {
            // CPU+GPU hybrid MoE: run active experts directly on pinned RAM without PCIe weight copies.
            std::vector<float> host_in(static_cast<size_t>(m) * static_cast<size_t>(h), 0.f);
            std::vector<float> host_delta(static_cast<size_t>(m) * static_cast<size_t>(h), 0.f);
            std::vector<float> host_gate(static_cast<size_t>(moe_ff), 0.f);
            std::vector<float> host_up(static_cast<size_t>(moe_ff), 0.f);
            std::vector<float> host_act(static_cast<size_t>(moe_ff), 0.f);
            std::vector<float> host_out(static_cast<size_t>(h), 0.f);
            check(cudaMemcpyAsync(host_in.data(), norm_buf.p, host_in.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            for (int t = 0; t < m; ++t) {
                const float* x_row = host_in.data() + size_t(t) * size_t(h);
                float* d_row = host_delta.data() + size_t(t) * size_t(h);
                for (int r = 0; r < top_k; ++r) {
                    const int e = moe_topk_ids_host[size_t(t) * size_t(top_k) + size_t(r)];
                    const float w = moe_topk_w_host[size_t(t) * size_t(top_k) + size_t(r)];
                    const unsigned char* slot_ptr = host_expert_store + size_t(layer_base + e) * expert_slot_bytes;
                    if (exp_use_nf4) {
                        cpu_gemv_marlin_nf4(slot_ptr + exp_code_off[0],
                                            reinterpret_cast<const BF*>(slot_ptr + exp_scale_off[0]),
                                            x_row, host_gate.data(), moe_ff, h);
                        cpu_gemv_marlin_nf4(slot_ptr + exp_code_off[1],
                                            reinterpret_cast<const BF*>(slot_ptr + exp_scale_off[1]),
                                            x_row, host_up.data(), moe_ff, h);
                    } else if (use_nf4) {
                        cpu_gemv_bf16(reinterpret_cast<const BF*>(slot_ptr + exp_code_off[0]),
                                      x_row, host_gate.data(), moe_ff, h);
                        cpu_gemv_bf16(reinterpret_cast<const BF*>(slot_ptr + exp_code_off[1]),
                                      x_row, host_up.data(), moe_ff, h);
                    } else {
                        cpu_gemv_f32(reinterpret_cast<const float*>(slot_ptr + exp_code_off[0]),
                                     x_row, host_gate.data(), moe_ff, h);
                        cpu_gemv_f32(reinterpret_cast<const float*>(slot_ptr + exp_code_off[1]),
                                     x_row, host_up.data(), moe_ff, h);
                    }
                    for (int j = 0; j < moe_ff; ++j) {
                        if (mlp_act_mode == 1) {
                            float g = std::min(host_gate[j], 7.0f);
                            float u = std::min(7.0f, std::max(-7.0f, host_up[j]));
                            float sig = 1.0f / (1.0f + std::exp(-1.702f * g));
                            host_act[j] = (g * sig) * (u + 1.0f);
                        } else {
                            float g = host_gate[j];
                            float sig = 1.0f / (1.0f + std::exp(-g));
                            host_act[j] = (g * sig) * host_up[j];
                        }
                    }
                    if (exp_use_nf4) {
                        cpu_gemv_marlin_nf4(slot_ptr + exp_code_off[2],
                                            reinterpret_cast<const BF*>(slot_ptr + exp_scale_off[2]),
                                            host_act.data(), host_out.data(), h, moe_ff);
                    } else if (use_nf4) {
                        cpu_gemv_bf16(reinterpret_cast<const BF*>(slot_ptr + exp_code_off[2]),
                                      host_act.data(), host_out.data(), h, moe_ff);
                    } else {
                        cpu_gemv_f32(reinterpret_cast<const float*>(slot_ptr + exp_code_off[2]),
                                     host_act.data(), host_out.data(), h, moe_ff);
                    }
                    for (int j = 0; j < h; ++j) d_row[j] += w * host_out[j];
                }
            }
            check(cudaMemcpyAsync(moe_out_buf.p, host_delta.data(), host_delta.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
            qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(delta_buf.p, moe_out_buf.p, m * h);
            qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x_ptr, delta_buf.p, m * h);
            return;
        }
        auto run_expert_m1 = [&](unsigned char* slot_ptr, float weight) {
            linear_expert_slot(norm_buf.p, 1, slot_ptr, 0, moe_gate_buf.p);
            linear_expert_slot(norm_buf.p, 1, slot_ptr, 1, moe_up_buf.p);
            if (mlp_act_mode == 1) {
                clamped_swiglu<false><<<blocks(moe_ff), threads, 0, stream>>>(
                    moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, moe_ff);
            } else {
                swiglu<false><<<blocks(moe_ff), threads, 0, stream>>>(
                    moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, moe_ff);
            }
            linear_expert_slot(moe_act_buf.p, 1, slot_ptr, 2, moe_out_buf.p);
            qwen35_scaled_add_inplace<<<blocks(h), threads, 0, stream>>>(
                delta_buf.p, moe_out_buf.p, weight, h);
        };

        if (m == 1) {
            if (expert_cache_slots == 0) {
                for (int r = 0; r < top_k; ++r) {
                    int global_e = layer_base + moe_topk_ids_host[r];
                    ++moe_cache_hits;
                    run_expert_m1(gpu_expert_pool.p + size_t(global_e) * expert_slot_bytes,
                                  moe_topk_w_host[r]);
                }
            } else {
                ++cur_pin_gen;
                std::pair<int, float> hits[32];
                std::pair<int, float> misses[32];
                int n_hits = 0, n_misses = 0;
                for (int r = 0; r < top_k; ++r) {
                    int global_e = layer_base + moe_topk_ids_host[r];
                    float w = moe_topk_w_host[r];
                    int slot = expert_to_slot[global_e];
                    if (slot >= 0) {
                        slot_pin_gen[slot] = cur_pin_gen;
                        lru_move_to_head(slot);
                        hits[n_hits++] = {slot, w};
                        ++moe_cache_hits;
                    } else {
                        misses[n_misses++] = {global_e, w};
                        ++moe_cache_misses;
                    }
                }
                int cur_miss_slot = -1;
                if (n_misses > 0) {
                    cur_miss_slot = lru_evict_and_assign(misses[0].first);
                    weights_copy.enqueue_immediate(
                        gpu_expert_pool.p + size_t(cur_miss_slot) * expert_slot_bytes,
                        host_expert_store + size_t(misses[0].first) * expert_slot_bytes,
                        expert_slot_bytes, cudaMemcpyHostToDevice);
                }
                for (int i = 0; i < n_hits; ++i) {
                    run_expert_m1(gpu_expert_pool.p + size_t(hits[i].first) * expert_slot_bytes,
                                  hits[i].second);
                }
                for (int i = 0; i < n_misses; ++i) {
                    weights_copy.wait(stream);
                    int run_slot = cur_miss_slot;
                    float run_w = misses[i].second;
                    if (i + 1 < n_misses) {
                        cur_miss_slot = lru_evict_and_assign(misses[i + 1].first);
                        weights_copy.enqueue(
                            stream,
                            gpu_expert_pool.p + size_t(cur_miss_slot) * expert_slot_bytes,
                            host_expert_store + size_t(misses[i + 1].first) * expert_slot_bytes,
                            expert_slot_bytes, cudaMemcpyHostToDevice);
                    }
                    run_expert_m1(gpu_expert_pool.p + size_t(run_slot) * expert_slot_bytes, run_w);
                }
            }
        } else {
            // Prefill path (m > 1): build zero-allocation CSR grouping into pinned host buffers.
            std::fill(moe_csr_count.begin(), moe_csr_count.end(), 0);
            const int total_assign = m * top_k;
            for (int idx = 0; idx < total_assign; ++idx) {
                ++moe_csr_count[moe_topk_ids_host[idx]];
            }
            moe_csr_offset[0] = 0;
            for (int e = 0; e < num_experts; ++e) {
                moe_csr_offset[e + 1] = moe_csr_offset[e] + moe_csr_count[e];
                moe_csr_cursor[e] = moe_csr_offset[e];
            }
            for (int t = 0; t < m; ++t) {
                const size_t base = size_t(t) * size_t(top_k);
                for (int r = 0; r < top_k; ++r) {
                    int e = moe_topk_ids_host[base + size_t(r)];
                    float w = moe_topk_w_host[base + size_t(r)];
                    int dst = moe_csr_cursor[e]++;
                    moe_group_idx_host[dst] = t;
                    moe_group_w_host[dst] = w;
                }
            }
            check(cudaMemcpyAsync(moe_group_idx_dev.p, moe_group_idx_host,
                                  size_t(total_assign) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(moe_group_w_dev.p, moe_group_w_host,
                                  size_t(total_assign) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
            auto run_expert_group = [&](unsigned char* slot_ptr, int e) {
                int k = moe_csr_count[e];
                int off = moe_csr_offset[e];
                const int* idx_ptr = moe_group_idx_dev.p + off;
                const float* w_ptr = moe_group_w_dev.p + off;
                qwen35_moe_gather_rows<<<blocks(k * h), threads, 0, stream>>>(
                    norm_buf.p, idx_ptr, moe_gather_buf.p, k, h);
                linear_expert_slot(moe_gather_buf.p, k, slot_ptr, 0, moe_gate_buf.p);
                linear_expert_slot(moe_gather_buf.p, k, slot_ptr, 1, moe_up_buf.p);
                if (mlp_act_mode == 1) {
                    clamped_swiglu<false><<<blocks(k * moe_ff), threads, 0, stream>>>(
                        moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, k * moe_ff);
                } else {
                    swiglu<false><<<blocks(k * moe_ff), threads, 0, stream>>>(
                        moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, k * moe_ff);
                }
                linear_expert_slot(moe_act_buf.p, k, slot_ptr, 2, moe_out_buf.p);
                qwen35_moe_scatter_add_rows<<<blocks(k * h), threads, 0, stream>>>(
                    moe_out_buf.p, idx_ptr, w_ptr, delta_buf.p, k, h);
            };
            if (expert_cache_slots == 0) {
                for (int e = 0; e < num_experts; ++e) {
                    if (moe_csr_count[e] == 0) continue;
                    ++moe_cache_hits;
                    run_expert_group(gpu_expert_pool.p + size_t(layer_base + e) * expert_slot_bytes, e);
                }
            } else {
                moe_hit_experts.clear();
                moe_miss_experts.clear();
                ++cur_pin_gen;
                for (int e = 0; e < num_experts; ++e) {
                    if (moe_csr_count[e] == 0) continue;
                    int slot = expert_to_slot[layer_base + e];
                    if (slot >= 0) {
                        slot_pin_gen[slot] = cur_pin_gen;
                        lru_move_to_head(slot);
                        moe_hit_experts.push_back(e);
                        ++moe_cache_hits;
                    } else {
                        moe_miss_experts.push_back(e);
                        ++moe_cache_misses;
                    }
                }
                int cur_slot = -1;
                const bool prefetch_miss0_early =
                    !moe_miss_experts.empty() && moe_hit_experts.size() < size_t(expert_cache_slots);
                if (prefetch_miss0_early) {
                    cur_slot = lru_evict_and_assign(layer_base + moe_miss_experts[0]);
                    weights_copy.enqueue_immediate(
                        gpu_expert_pool.p + size_t(cur_slot) * expert_slot_bytes,
                        host_expert_store + size_t(layer_base + moe_miss_experts[0]) * expert_slot_bytes,
                        expert_slot_bytes, cudaMemcpyHostToDevice);
                }
                for (int e : moe_hit_experts) {
                    int slot = expert_to_slot[layer_base + e];
                    run_expert_group(gpu_expert_pool.p + size_t(slot) * expert_slot_bytes, e);
                }
                if (!moe_miss_experts.empty()) {
                    if (!prefetch_miss0_early) {
                        ++cur_pin_gen;
                        cur_slot = lru_evict_and_assign(layer_base + moe_miss_experts[0]);
                        weights_copy.enqueue(
                            stream,
                            gpu_expert_pool.p + size_t(cur_slot) * expert_slot_bytes,
                            host_expert_store + size_t(layer_base + moe_miss_experts[0]) * expert_slot_bytes,
                            expert_slot_bytes, cudaMemcpyHostToDevice);
                    }
                    for (size_t i = 0; i < moe_miss_experts.size(); ++i) {
                        weights_copy.wait(stream);
                        int run_slot = cur_slot;
                        int run_e = moe_miss_experts[i];
                        if (i + 1 < moe_miss_experts.size()) {
                            ++cur_pin_gen;
                            slot_pin_gen[run_slot] = cur_pin_gen;
                            cur_slot = lru_evict_and_assign(layer_base + moe_miss_experts[i + 1]);
                            weights_copy.enqueue(
                                stream,
                                gpu_expert_pool.p + size_t(cur_slot) * expert_slot_bytes,
                                host_expert_store + size_t(layer_base + moe_miss_experts[i + 1]) * expert_slot_bytes,
                                expert_slot_bytes, cudaMemcpyHostToDevice);
                        }
                        run_expert_group(gpu_expert_pool.p + size_t(run_slot) * expert_slot_bytes, run_e);
                    }
                }
            }
        }
        qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x_ptr, delta_buf.p, m * h);
    }

    void linear_maybe_lora(const float* in, int m, const Q35Matrix& mat, const Q35Lora& lora,
                           float* out) {
        linear(in, m, mat, out);
        if (train.lora_enabled && lora.offset_a >= 0) {
            const float* weight_a = train.lora_params.p + lora.offset_a;
            const float* weight_b = train.lora_params.p + lora.offset_b;
            train.lora_mid.reserve(size_t(m) * train.rank);
            if (m >= 1 && m <= 16 && train.rank >= 1 && train.rank <= 64) {
                launch_lora_small_m(
                    in, weight_a, weight_b, train.lora_mid.p, out,
                    m, lora.in_dim, lora.out_dim, train.rank, train.scale, stream);
            } else {
                const float one = 1.f;
                const float zero = 0.f;
                check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                       train.rank, m, lora.in_dim, &one,
                                       weight_a, lora.in_dim, in, lora.in_dim,
                                       &zero, train.lora_mid.p, train.rank),
                           "qwen35_lora_fwd_a", train.rank, m, lora.in_dim);
                check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                       lora.out_dim, m, train.rank, &train.scale,
                                       weight_b, train.rank, train.lora_mid.p, train.rank,
                                       &one, out, lora.out_dim),
                           "qwen35_lora_fwd_b", lora.out_dim, m, train.rank);
            }
        }
    }

    void linear_bwd(const float* in, const float* dy, int m, const Q35Matrix& mat,
                    const Q35Lora& lora, float* dx_accum) {
        const float one = 1.f;
        const float zero = 0.f;
        if (unsigned char* mat_codes = mat.dev_codes()) {
            expand_w16.reserve(mat.numel());
            if (mat.marlin) {
                nf4::expand_marlin<<<dim3(mat.cols >> 7, mat.rows >> 3), 32, 0, stream>>>(
                    reinterpret_cast<const uint4*>(mat_codes), mat.absmax.p,
                    reinterpret_cast<__nv_bfloat162*>(expand_w16.p), mat.rows, mat.cols);
            } else {
                nf4::expand<<<blocks(int(mat.numel() / 8)), threads, 0, stream>>>(
                    reinterpret_cast<const unsigned*>(mat_codes), mat.absmax.p,
                    reinterpret_cast<uint4*>(expand_w16.p), int(mat.numel() / 8));
            }
            tmp_in16.reserve(size_t(m) * mat.rows);
            qwen35_f32_to_bf16_copy<<<blocks(m * mat.rows), threads, 0, stream>>>(
                dy, tmp_in16.p, m * mat.rows);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    mat.cols, m, mat.rows, &one,
                                    expand_w16.p, CUDA_R_16BF, mat.cols,
                                    tmp_in16.p, CUDA_R_16BF, mat.rows,
                                    &one, dx_accum, CUDA_R_32F, mat.cols,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_nf4_bwd", mat.cols, m, mat.rows);
        } else if (mat.low.p) {
            tmp_in16.reserve(size_t(m) * mat.rows);
            qwen35_f32_to_bf16_copy<<<blocks(m * mat.rows), threads, 0, stream>>>(
                dy, tmp_in16.p, m * mat.rows);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    mat.cols, m, mat.rows, &one,
                                    mat.low.p, CUDA_R_16BF, mat.cols,
                                    tmp_in16.p, CUDA_R_16BF, mat.rows,
                                    &one, dx_accum, CUDA_R_32F, mat.cols,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_bf16_bwd", mat.cols, m, mat.rows);
        } else {
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   mat.cols, m, mat.rows, &one,
                                   mat.f32.p, mat.cols, dy, mat.rows,
                                   &one, dx_accum, mat.cols),
                       "qwen35_f32_bwd", mat.cols, m, mat.rows);
        }
        if (train.lora_enabled && lora.offset_a >= 0) {
            const float* weight_a = train.lora_params.p + lora.offset_a;
            const float* weight_b = train.lora_params.p + lora.offset_b;
            float* grad_a = train.lora_grads.p + lora.offset_a;
            float* grad_b = train.lora_grads.p + lora.offset_b;
            train.lora_mid.reserve(size_t(m) * train.rank);
            train.lora_dmid.reserve(size_t(m) * train.rank);
            check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                   train.rank, m, lora.in_dim, &one,
                                   weight_a, lora.in_dim, in, lora.in_dim,
                                   &zero, train.lora_mid.p, train.rank),
                       "qwen35_lora_bwd_mid", train.rank, m, lora.in_dim);
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T,
                                   train.rank, lora.out_dim, m, &train.scale,
                                   train.lora_mid.p, train.rank, dy, lora.out_dim,
                                   &one, grad_b, train.rank),
                       "qwen35_lora_bwd_db", train.rank, lora.out_dim, m);
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   train.rank, m, lora.out_dim, &one,
                                   weight_b, train.rank, dy, lora.out_dim,
                                   &zero, train.lora_dmid.p, train.rank),
                       "qwen35_lora_bwd_dmid", train.rank, m, lora.out_dim);
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T,
                                   lora.in_dim, train.rank, m, &train.scale,
                                   in, lora.in_dim, train.lora_dmid.p, train.rank,
                                   &one, grad_a, lora.in_dim),
                       "qwen35_lora_bwd_da", lora.in_dim, train.rank, m);
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   lora.in_dim, m, train.rank, &train.scale,
                                   weight_a, lora.in_dim, train.lora_dmid.p, train.rank,
                                   &one, dx_accum, lora.in_dim),
                       "qwen35_lora_bwd_dx", lora.in_dim, m, train.rank);
        }
    }

    void stage_inputs_into(const int* ids, int m, float* dst) {
        if (host_embeddings) {
            if (host_embed_is_bf16) {
                for (int t = 0; t < m; ++t) {
                    std::memcpy(embed_stage_host_bf16 + size_t(t) * h,
                                host_embed_bf16.data() + size_t(ids[t]) * h,
                                size_t(h) * sizeof(BF));
                }
                check(cudaMemcpyAsync(embed_stage_dev.p, embed_stage_host_bf16,
                                      size_t(m) * h * sizeof(BF), cudaMemcpyHostToDevice, stream));
                qwen35_bf16_to_f32_copy<<<blocks(m * h), threads, 0, stream>>>(
                    embed_stage_dev.p, dst, m * h);
            } else {
                for (int t = 0; t < m; ++t) {
                    std::memcpy(embed_stage_host_f32 + size_t(t) * h,
                                host_embed_f32.data() + size_t(ids[t]) * h,
                                size_t(h) * sizeof(float));
                }
                check(cudaMemcpyAsync(dst, embed_stage_host_f32,
                                      size_t(m) * h * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
        } else {
            check(cudaMemcpyAsync(token_ids_dev.p, ids, size_t(m) * sizeof(int), cudaMemcpyHostToDevice, stream));
            if (embed_weight.codes.p) {
                gather_nf4<<<blocks(m * h), threads, 0, stream>>>(
                    token_ids_dev.p, embed_weight.codes.p, embed_weight.absmax.p, dst, m * h, h);
            } else if (embed_weight.low.p) {
                qwen35_gather_bf16<<<blocks(m * h), threads, 0, stream>>>(
                    token_ids_dev.p, embed_weight.low.p, dst, m * h, h);
            } else {
                qwen35_gather_f32<<<blocks(m * h), threads, 0, stream>>>(
                    token_ids_dev.p, embed_weight.f32.p, dst, m * h, h);
            }
        }
    }

    void stage_inputs(const int* ids, int m) {
        stage_inputs_into(ids, m, x.p);
    }

    void run_mlp_block(Layer& layer, int layer_idx, float* x_ptr, int m) {
        if (is_moe && layer_idx >= 0) {
            run_moe_mlp_block(layer, layer_idx, x_ptr, m);
            return;
        }
        rms<false><<<m, threads, 0, stream>>>(
            x_ptr, layer.post_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
        linear_maybe_lora(norm_buf.p, m, layer.gate_proj, layer.lora_gate, mlp_gate.p);
        linear_maybe_lora(norm_buf.p, m, layer.up_proj, layer.lora_up, mlp_up.p);
        swiglu<false><<<blocks(m * ff), threads, 0, stream>>>(
            mlp_gate.p, mlp_up.p, mlp_act.p, nullptr, nullptr, nullptr, m * ff);
        linear_maybe_lora(mlp_act.p, m, layer.down_proj, layer.lora_down, delta_buf.p);
        qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x_ptr, delta_buf.p, m * h);
    }

    void run_full_attn_layer(Layer& layer, int layer_idx, float* x_ptr, int m, int base_pos, const int* pdev) {
        const size_t attn_smem = size_t(16 + 8 * d) * sizeof(float);
        const bool is_slide = (layer_idx >= 0 && layer_idx < int(layer_is_sliding.size())) && (layer_is_sliding[layer_idx] != 0);
        const int active_window = is_slide ? sliding_window : 0;
        const float* sinks_ptr = (has_attn_sinks && layer.attn_sinks.p) ? layer.attn_sinks.p : nullptr;
        rms<false><<<m, threads, 0, stream>>>(
            x_ptr, layer.in_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
        if (gated_q_proj) {
            linear_maybe_lora(norm_buf.p, m, layer.q_proj, layer.lora_q, q_raw.p);
            qwen35_split_q_gate<<<blocks(m * q_dim), threads, 0, stream>>>(
                q_raw.p, q_buf.p, gate_attn.p, m, heads, d);
        } else {
            linear_maybe_lora(norm_buf.p, m, layer.q_proj, layer.lora_q, q_buf.p);
        }
        if (use_qk_norm) {
            rms_head<false><<<m * heads, 32, 0, stream>>>(
                q_buf.p, layer.q_norm.p, q_buf.p, nullptr, nullptr, nullptr, m * heads, d, eps);
        }
        qwen35_partial_rope<<<blocks(m * q_dim), threads, 0, stream>>>(
            q_buf.p, q_rot.p, rope.p, m, base_pos, heads, d, rotary_dim, pdev);
        linear_maybe_lora(norm_buf.p, m, layer.k_proj, layer.lora_k, k_buf.p);
        if (use_qk_norm) {
            rms_head<false><<<m * kv_heads, 32, 0, stream>>>(
                k_buf.p, layer.k_norm.p, k_buf.p, nullptr, nullptr, nullptr, m * kv_heads, d, eps);
        }
        qwen35_partial_rope<<<blocks(m * kv_dim), threads, 0, stream>>>(
            k_buf.p, k_rot.p, rope.p, m, base_pos, kv_heads, d, rotary_dim, pdev);
        linear_maybe_lora(norm_buf.p, m, layer.v_proj, layer.lora_v, v_buf.p);
        if (kv_quant == 1) {
            const int total_warps = m * kv_heads * (d >> 5);
            qwen35_kv_write_q8<<<(total_warps + 3) / 4, 128, 0, stream>>>(
                k_rot.p, v_buf.p, layer.kv_k8.p, layer.kv_k8_scale.p,
                layer.kv_v8.p, layer.kv_v8_scale.p, m, base_pos, max_time, kv_heads, d, pdev);
            qwen35_kv_attention_gated_q8<<<dim3(m, heads), threads, attn_smem, stream>>>(
                q_rot.p, layer.kv_k8.p, layer.kv_k8_scale.p,
                layer.kv_v8.p, layer.kv_v8_scale.p, gated_q_proj ? gate_attn.p : nullptr, attn_out.p,
                base_pos, max_time, heads, kv_heads, d, pdev,
                gated_q_proj ? 1 : 0, sinks_ptr, active_window);
        } else if (use_nf4) {
            qwen35_kv_write<BF><<<blocks(m * kv_dim), threads, 0, stream>>>(
                k_rot.p, v_buf.p, layer.kv_k16.p, layer.kv_v16.p,
                m, base_pos, max_time, kv_heads, d, pdev);
            qwen35_kv_attention_gated<BF><<<dim3(m, heads), threads, attn_smem, stream>>>(
                q_rot.p, layer.kv_k16.p, layer.kv_v16.p, gated_q_proj ? gate_attn.p : nullptr, attn_out.p,
                base_pos, max_time, heads, kv_heads, d, pdev,
                gated_q_proj ? 1 : 0, sinks_ptr, active_window);
        } else {
            qwen35_kv_write<float><<<blocks(m * kv_dim), threads, 0, stream>>>(
                k_rot.p, v_buf.p, layer.kv_k32.p, layer.kv_v32.p,
                m, base_pos, max_time, kv_heads, d, pdev);
            qwen35_kv_attention_gated<float><<<dim3(m, heads), threads, attn_smem, stream>>>(
                q_rot.p, layer.kv_k32.p, layer.kv_v32.p, gated_q_proj ? gate_attn.p : nullptr, attn_out.p,
                base_pos, max_time, heads, kv_heads, d, pdev,
                gated_q_proj ? 1 : 0, sinks_ptr, active_window);
        }
        linear_maybe_lora(attn_out.p, m, layer.o_proj, layer.lora_o, delta_buf.p);
        qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x_ptr, delta_buf.p, m * h);
        run_mlp_block(layer, layer_idx, x_ptr, m);
    }

    void launch_compute(int m, int base_pos, const int* pdev, bool emit_last_logits,
                        bool save_snaps = false, int single_snap_t = -1,
                        uint8_t* conv_stage_base = nullptr, uint8_t* ssm_stage_base = nullptr) {
        const size_t ssm_smem = size_t(2 * lin_kd + 16) * sizeof(float);
        const bool use_single_snap = (single_snap_t >= 0) && conv_stage_base != nullptr &&
                                     ssm_stage_base != nullptr && num_linear > 0;
        float* conv_snap_base = use_single_snap ? snap_conv_layer_dev.p
                              : ((save_snaps && num_linear > 0) ? mtp.all_conv_snap.p : nullptr);
        float* ssm_snap_base = use_single_snap ? snap_ssm_layer_dev.p
                             : ((save_snaps && num_linear > 0) ? mtp.all_ssm_snap.p : nullptr);
        const size_t conv_snap_stride = all_conv_state.capacity;
        const size_t ssm_snap_stride = all_ssm_state.capacity;
        const size_t conv_layer_bytes = conv_layer_elems * sizeof(float);
        const size_t ssm_layer_bytes = ssm_layer_elems * sizeof(float);
        for (int l = 0; l < depth; ++l) {
            enter_host_layer(l, +1);
            auto& layer = *layers[l];
            if (layer.is_linear) {
                rms<false><<<m, threads, 0, stream>>>(
                    x.p, layer.in_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
                linear_maybe_lora(norm_buf.p, m, layer.in_proj_qkv, layer.lora_in_qkv, lin_qkv.p);
                linear_maybe_lora(norm_buf.p, m, layer.in_proj_z, layer.lora_in_z, lin_z.p);
                linear(norm_buf.p, m, layer.in_proj_a, lin_a.p);
                linear(norm_buf.p, m, layer.in_proj_b, lin_b.p);
                float* conv_state = layer_conv_state(layer.linear_idx);
                float* ssm_state = layer_ssm_state(layer.linear_idx);
                float* c_snap = use_single_snap ? snap_conv_layer_dev.p
                              : (conv_snap_base ? (conv_snap_base + size_t(layer.linear_idx) * conv_layer_elems) : nullptr);
                float* s_snap = use_single_snap ? snap_ssm_layer_dev.p
                              : (ssm_snap_base ? (ssm_snap_base + size_t(layer.linear_idx) * ssm_layer_elems) : nullptr);
                qwen35_causal_conv1d_silu<<<blocks(conv_dim), threads, 0, stream>>>(
                    lin_qkv.p, layer.conv_w.p, conv_state, lin_qkv_act.p, m, conv_dim,
                    c_snap, conv_snap_stride, nullptr, use_single_snap ? single_snap_t : -1);
                if (m >= 8 && lin_kd == 128 && lin_vd == 128) {
                    const size_t ssm_split_smem = size_t(2 * 128 + 16 + 128) * sizeof(float);
                    qwen35_gated_delta_net_kd128_split<<<lin_v_heads, 256, ssm_split_smem, stream>>>(
                        lin_qkv_act.p, lin_a.p, lin_b.p, layer.a_log.p, layer.dt_bias.p,
                        ssm_state, lin_out.p, m, lin_k_heads, lin_v_heads,
                        s_snap, ssm_snap_stride, nullptr, use_single_snap ? single_snap_t : -1);
                } else {
                    qwen35_gated_delta_net<<<lin_v_heads, lin_vd, ssm_smem, stream>>>(
                        lin_qkv_act.p, lin_a.p, lin_b.p, layer.a_log.p, layer.dt_bias.p,
                        ssm_state, lin_out.p, m, lin_k_heads, lin_v_heads, lin_kd, lin_vd,
                        s_snap, ssm_snap_stride, nullptr, use_single_snap ? single_snap_t : -1);
                }
                if (use_single_snap) {
                    check(cudaMemcpyAsync(
                        conv_stage_base + size_t(layer.linear_idx) * conv_layer_bytes,
                        snap_conv_layer_dev.p, conv_layer_bytes,
                        cudaMemcpyDeviceToHost, stream));
                    check(cudaMemcpyAsync(
                        ssm_stage_base + size_t(layer.linear_idx) * ssm_layer_bytes,
                        snap_ssm_layer_dev.p, ssm_layer_bytes,
                        cudaMemcpyDeviceToHost, stream));
                }
                qwen35_rms_norm_gated<<<dim3(m, lin_v_heads), lin_vd, 0, stream>>>(
                    lin_out.p, lin_z.p, layer.lin_norm.p, lin_norm_out.p, lin_v_heads, lin_vd, eps);
                linear_maybe_lora(lin_norm_out.p, m, layer.out_proj, layer.lora_out, delta_buf.p);
                qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x.p, delta_buf.p, m * h);
                run_mlp_block(layer, l, x.p, m);
            } else {
                run_full_attn_layer(layer, l, x.p, m, base_pos, pdev);
            }
        }
        if (emit_last_logits) {
            const float* last_h = x.p + size_t(m - 1) * h;
            rms<false><<<1, threads, 0, stream>>>(
                last_h, final_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
            const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
            linear(norm_buf.p, 1, head_mat, logits_dev.p);
        }
    }

    void run_mtp_forward(const int* ids, const float* hidden_in, int m, int base_pos,
                         float* hidden_out) {
        require(m >= 1 && m <= kPrefillChunk, "Invalid Qwen 3.5 MTP forward batch size");
        stage_inputs_into(ids, m, mtp.in_emb.p);
        rms<false><<<m, threads, 0, stream>>>(
            mtp.in_emb.p, mtp.pre_fc_norm_emb.p, mtp.in_emb.p, nullptr, nullptr, nullptr, h, eps);
        rms<false><<<m, threads, 0, stream>>>(
            hidden_in, mtp.pre_fc_norm_hid.p, mtp.in_hid.p, nullptr, nullptr, nullptr, h, eps);
        qwen35_concat_halves<<<blocks(m * 2 * h), threads, 0, stream>>>(
            mtp.in_emb.p, mtp.in_hid.p, mtp.concat.p, m, h);
        linear(mtp.concat.p, m, mtp.fc, mtp.mtp_x.p);
        run_full_attn_layer(mtp.layer, -1, mtp.mtp_x.p, m, base_pos, nullptr);
        if (hidden_out) {
            rms<false><<<m, threads, 0, stream>>>(
                mtp.mtp_x.p, mtp.norm.p, hidden_out, nullptr, nullptr, nullptr, h, eps);
        }
    }

    void prefill_impl(const int* ids, int count, int start_pos, float* out_logits) {
        check_all_loaded();
        require(ids && out_logits && count > 0 && start_pos + count <= max_time,
                "Invalid Qwen 3.5 prefill length");
        for (int i = 0; i < count; ++i) require(ids[i] >= 0 && ids[i] < vocab, "Invalid token id");
        const bool track_mtp = has_mtp();
        for (int pos = 0; pos < count; pos += prefill_chunk) {
            int m = std::min(prefill_chunk, count - pos);
            bool last = (pos + m) == count;
            stage_inputs(ids + pos, m);
            launch_compute(m, start_pos + pos, nullptr, last && !track_mtp, false);
            if (track_mtp) {
                rms<false><<<m, threads, 0, stream>>>(
                    x.p, final_norm.p, mtp.prefill_hidden.p, nullptr, nullptr, nullptr, h, eps);
                if (start_pos + pos > 0) {
                    run_mtp_forward(ids + pos, mtp.last_target_hidden.p, 1, mtp.kv_len, nullptr);
                    ++mtp.kv_len;
                }
                if (m >= 2) {
                    run_mtp_forward(ids + pos + 1, mtp.prefill_hidden.p, m - 1, mtp.kv_len, nullptr);
                    mtp.kv_len += m - 1;
                }
                check(cudaMemcpyAsync(mtp.last_target_hidden.p,
                                      mtp.prefill_hidden.p + size_t(m - 1) * h,
                                      size_t(h) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                if (last) {
                    const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
                    linear(mtp.last_target_hidden.p, 1, head_mat, logits_dev.p);
                }
            }
        }
        check(cudaMemcpyAsync(logits_host, logits_dev.p, size_t(vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        kv_len = start_pos + count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, logits_host, size_t(vocab) * sizeof(float));
    }

    void prefill_impl_with_snap(const int* ids, int count, int start_pos, int snap_rel_len,
                                void* host_snap_dst, size_t snap_bytes, float* out_logits) {
        check_all_loaded();
        require(!has_mtp(), "Single-pass prefill_snap is only supported when MTP is disabled");
        require(ids && out_logits && host_snap_dst && count > 0 && start_pos + count <= max_time,
                "Invalid Qwen 3.5 prefill_snap arguments");
        require(snap_rel_len > 0 && snap_rel_len < count,
                "snap_rel_len must be strictly between 0 and count");
        for (int i = 0; i < count; ++i) require(ids[i] >= 0 && ids[i] < vocab, "Invalid token id");
        const int snap_kv_len = start_pos + snap_rel_len;
        const size_t needed = state_bytes(snap_kv_len, 0, false);
        require(snap_bytes >= needed, "Qwen 3.5 prefill_snap buffer too small");
        ensure_state_stage(needed);
        if (num_linear > 0) {
            snap_conv_layer_dev.reserve(conv_layer_elems);
            snap_ssm_layer_dev.reserve(ssm_layer_elems);
        }
        const size_t elem_bytes = use_nf4 ? sizeof(BF) : sizeof(float);
        int num_attn = 0;
        for (int l = 0; l < depth; ++l) {
            if (!layers[l]->is_linear) ++num_attn;
        }
        const size_t per_tok_bytes = (kv_quant == 1)
            ? (size_t(d) * sizeof(int8_t) + size_t(d >> 5) * sizeof(BF))
            : (size_t(d) * elem_bytes);
        const size_t kv_section_bytes =
            size_t(2) * size_t(num_attn) * size_t(kv_heads) * size_t(snap_kv_len) * per_tok_bytes;
        uint8_t* conv_stage_base = state_stage_host + kv_section_bytes;
        uint8_t* ssm_stage_base = conv_stage_base + all_conv_state.capacity * sizeof(float);
        const int snap_target_pos = snap_rel_len - 1;
        for (int pos = 0; pos < count; pos += prefill_chunk) {
            int m = std::min(prefill_chunk, count - pos);
            bool last = (pos + m) == count;
            int single_snap_t = -1;
            if (snap_target_pos >= pos && snap_target_pos < pos + m) {
                single_snap_t = snap_target_pos - pos;
            }
            stage_inputs(ids + pos, m);
            launch_compute(m, start_pos + pos, nullptr, last, false,
                           single_snap_t, conv_stage_base, ssm_stage_base);
        }
        check(cudaMemcpyAsync(logits_host, logits_dev.p, size_t(vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        uint8_t* cursor = state_stage_host;
        if (kv_quant == 1) {
            const int gph = d >> 5;
            const size_t pitch_bytes = size_t(max_time) * size_t(d) * sizeof(int8_t);
            const size_t width_bytes = size_t(snap_kv_len) * size_t(d) * sizeof(int8_t);
            const size_t layer_bytes = width_bytes * size_t(kv_heads);
            const size_t s_pitch = size_t(max_time) * size_t(gph) * sizeof(BF);
            const size_t s_width = size_t(snap_kv_len) * size_t(gph) * sizeof(BF);
            const size_t s_layer = s_width * size_t(kv_heads);
            for (int l = 0; l < depth; ++l) {
                auto& layer = *layers[l];
                if (layer.is_linear) continue;
                check(cudaMemcpy2DAsync(cursor, width_bytes, layer.kv_k8.p, pitch_bytes,
                                        width_bytes, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(cursor, width_bytes, layer.kv_v8.p, pitch_bytes,
                                        width_bytes, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(cursor, s_width, layer.kv_k8_scale.p, s_pitch,
                                        s_width, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += s_layer;
                check(cudaMemcpy2DAsync(cursor, s_width, layer.kv_v8_scale.p, s_pitch,
                                        s_width, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += s_layer;
            }
        } else {
            const size_t pitch_bytes = size_t(max_time) * size_t(d) * elem_bytes;
            const size_t width_bytes = size_t(snap_kv_len) * size_t(d) * elem_bytes;
            const size_t layer_bytes = width_bytes * size_t(kv_heads);
            for (int l = 0; l < depth; ++l) {
                auto& layer = *layers[l];
                if (layer.is_linear) continue;
                const void* k_src = use_nf4 ? static_cast<const void*>(layer.kv_k16.p)
                                            : static_cast<const void*>(layer.kv_k32.p);
                const void* v_src = use_nf4 ? static_cast<const void*>(layer.kv_v16.p)
                                            : static_cast<const void*>(layer.kv_v32.p);
                check(cudaMemcpy2DAsync(cursor, width_bytes, k_src, pitch_bytes,
                                        width_bytes, size_t(kv_heads),
                                        cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(cursor, width_bytes, v_src, pitch_bytes,
                                        width_bytes, size_t(kv_heads),
                                        cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
            }
        }
        kv_len = start_pos + count;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, logits_host, size_t(vocab) * sizeof(float));
        std::memcpy(host_snap_dst, state_stage_host, needed);
    }

    void prefill_snap(const int* ids, int count, int snap_rel_len,
                      void* host_snap_dst, size_t snap_bytes, float* out_logits) {
        reset();
        prefill_impl_with_snap(ids, count, 0, snap_rel_len, host_snap_dst, snap_bytes, out_logits);
    }

    void prefill_append_snap(const int* ids, int count, int snap_rel_len,
                             void* host_snap_dst, size_t snap_bytes, float* out_logits) {
        prefill_impl_with_snap(ids, count, kv_len, snap_rel_len, host_snap_dst, snap_bytes, out_logits);
    }

    void prefill(const int* ids, int count, float* out_logits) {
        reset();
        prefill_impl(ids, count, 0, out_logits);
    }

    void prefill_append(const int* ids, int count, float* out_logits) {
        prefill_impl(ids, count, kv_len, out_logits);
    }

    void decode_step(int token_id, float* out_logits) {
        check_all_loaded();
        require(out_logits && kv_len > 0 && kv_len < max_time, "Call prefill first and stay within max_time");
        require(token_id >= 0 && token_id < vocab, "Invalid token id");
        if (decode_graph && decode_graph_lora != train.lora_enabled) {
            invalidate_decode_graph();
        }
        if (has_mtp()) {
            run_mtp_forward(&token_id, mtp.last_target_hidden.p, 1, mtp.kv_len, nullptr);
            ++mtp.kv_len;
            stage_inputs(&token_id, 1);
            launch_compute(1, kv_len, nullptr, true, false);
            check(cudaMemcpyAsync(mtp.last_target_hidden.p, norm_buf.p,
                                  size_t(h) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else {
            stage_inputs(&token_id, 1);
            check(cudaMemcpyAsync(pos_dev.p, &kv_len, sizeof(int), cudaMemcpyHostToDevice, stream));
            if (decode_graph_enabled) {
                if (decode_graph) {
                    check(cudaGraphLaunch(decode_graph, stream));
                } else if (!decode_warmed) {
                    launch_compute(1, 0, pos_dev.p, true, false);
                    decode_warmed = true;
                } else {
                    cudaGraph_t recorded = nullptr;
                    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    try {
                        launch_compute(1, 0, pos_dev.p, true, false);
                    } catch (...) {
                        cudaStreamEndCapture(stream, &recorded);
                        if (recorded) cudaGraphDestroy(recorded);
                        throw;
                    }
                    check(cudaStreamEndCapture(stream, &recorded));
                    auto status = cudaGraphInstantiate(&decode_graph, recorded, 0);
                    cudaGraphDestroy(recorded);
                    check(status);
                    decode_graph_lora = train.lora_enabled;
                    check(cudaGraphLaunch(decode_graph, stream));
                }
            } else {
                launch_compute(1, 0, pos_dev.p, true, false);
            }
        }
        check(cudaMemcpyAsync(logits_host, logits_dev.p, size_t(vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        ++kv_len;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, logits_host, size_t(vocab) * sizeof(float));
    }

    void ensure_batch_allocated(int batch_size) {
        require(batch_size >= 1 && batch_size <= kMaxBatchDecode, "Invalid Qwen 3.5 batch size");
        if (batch_cap < batch_size) {
            invalidate_batch_decode_graph();
            const size_t kv_slot_elems = size_t(kv_heads) * max_time * d;
            const size_t scale_slot_elems = size_t(kv_heads) * max_time * (d >> 5);
            for (int l = 0; l < depth; ++l) {
                auto& layer = *layers[l];
                if (!layer.is_linear) {
                    if (kv_quant == 1) {
                        layer.batch_kv_k8.reserve(size_t(batch_size) * kv_slot_elems);
                        layer.batch_kv_v8.reserve(size_t(batch_size) * kv_slot_elems);
                        layer.batch_kv_k8_scale.reserve(size_t(batch_size) * scale_slot_elems);
                        layer.batch_kv_v8_scale.reserve(size_t(batch_size) * scale_slot_elems);
                    } else if (use_nf4) {
                        layer.batch_kv_k16.reserve(size_t(batch_size) * kv_slot_elems);
                        layer.batch_kv_v16.reserve(size_t(batch_size) * kv_slot_elems);
                    } else {
                        layer.batch_kv_k32.reserve(size_t(batch_size) * kv_slot_elems);
                        layer.batch_kv_v32.reserve(size_t(batch_size) * kv_slot_elems);
                    }
                }
            }
            if (num_linear > 0) {
                batch_conv_state.reserve(size_t(batch_size) * all_conv_state.capacity);
                batch_ssm_state.reserve(size_t(batch_size) * all_ssm_state.capacity);
            }
            batch_pos_dev.reserve(size_t(kMaxBatchDecode));
            batch_active_dev.reserve(size_t(kMaxBatchDecode));
            batch_logits_dev.reserve(size_t(batch_size) * vocab);
            if (batch_logits_host) {
                cudaFreeHost(batch_logits_host);
                batch_logits_host = nullptr;
            }
            check(cudaMallocHost(&batch_logits_host, size_t(batch_size) * vocab * sizeof(float)));
            batch_cap = batch_size;
        }
        if (train.initialized) {
            train.lora_mid.reserve(size_t(batch_size) * train.rank);
        }
    }

    size_t state_bytes(int len, int mtp_len, bool include_mtp) const {
        require(len >= 0 && len <= max_time, "Invalid Qwen 3.5 state snapshot length");
        require(mtp_len >= 0 && mtp_len <= max_time, "Invalid Qwen 3.5 MTP snapshot length");
        const size_t elem_bytes = use_nf4 ? sizeof(BF) : sizeof(float);
        const size_t per_tok_bytes = (kv_quant == 1)
            ? (size_t(d) * sizeof(int8_t) + size_t(d >> 5) * sizeof(BF))
            : (size_t(d) * elem_bytes);
        int num_attn = 0;
        for (int l = 0; l < depth; ++l) {
            if (!layers[l]->is_linear) ++num_attn;
        }
        size_t total = size_t(2) * size_t(num_attn) * size_t(kv_heads) * size_t(len) * per_tok_bytes;
        if (num_linear > 0) {
            total += (all_conv_state.capacity + all_ssm_state.capacity) * sizeof(float);
        }
        if (include_mtp && has_mtp()) {
            total += size_t(2) * size_t(kv_heads) * size_t(mtp_len) * per_tok_bytes;
            total += size_t(h) * sizeof(float);
        }
        return total;
    }

    void state_save(void* host_dst, size_t dst_bytes, bool include_mtp,
                    int* out_kv_len, int* out_mtp_kv_len) {
        check_all_loaded();
        require(host_dst && out_kv_len && out_mtp_kv_len, "Invalid Qwen 3.5 state_save pointers");
        require(kv_len > 0 && kv_len <= max_time, "Call prefill before state_save");
        const bool save_mtp = include_mtp && has_mtp();
        const int mtp_len = save_mtp ? mtp.kv_len : 0;
        const size_t needed = state_bytes(kv_len, mtp_len, save_mtp);
        require(dst_bytes >= needed, "Qwen 3.5 state_save buffer too small");
        ensure_state_stage(needed);
        const size_t elem_bytes = use_nf4 ? sizeof(BF) : sizeof(float);
        const size_t pitch_bytes = size_t(max_time) * size_t(d) * elem_bytes;
        uint8_t* cursor = state_stage_host;
        if (kv_quant == 1) {
            const int gph = d >> 5;
            const size_t qpitch = size_t(max_time) * size_t(d) * sizeof(int8_t);
            const size_t qwidth = size_t(kv_len) * size_t(d) * sizeof(int8_t);
            const size_t qlayer = qwidth * size_t(kv_heads);
            const size_t spitch = size_t(max_time) * size_t(gph) * sizeof(BF);
            const size_t swidth = size_t(kv_len) * size_t(gph) * sizeof(BF);
            const size_t slayer = swidth * size_t(kv_heads);
            for (int l = 0; l < depth; ++l) {
                auto& layer = *layers[l];
                if (layer.is_linear) continue;
                check(cudaMemcpy2DAsync(cursor, qwidth, layer.kv_k8.p, qpitch,
                                        qwidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += qlayer;
                check(cudaMemcpy2DAsync(cursor, qwidth, layer.kv_v8.p, qpitch,
                                        qwidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += qlayer;
                check(cudaMemcpy2DAsync(cursor, swidth, layer.kv_k8_scale.p, spitch,
                                        swidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += slayer;
                check(cudaMemcpy2DAsync(cursor, swidth, layer.kv_v8_scale.p, spitch,
                                        swidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                cursor += slayer;
            }
        } else {
            const size_t width_bytes = size_t(kv_len) * size_t(d) * elem_bytes;
            const size_t layer_bytes = width_bytes * size_t(kv_heads);
            for (int l = 0; l < depth; ++l) {
                auto& layer = *layers[l];
                if (layer.is_linear) continue;
                const void* k_src = use_nf4 ? static_cast<const void*>(layer.kv_k16.p)
                                            : static_cast<const void*>(layer.kv_k32.p);
                const void* v_src = use_nf4 ? static_cast<const void*>(layer.kv_v16.p)
                                            : static_cast<const void*>(layer.kv_v32.p);
                check(cudaMemcpy2DAsync(cursor, width_bytes, k_src, pitch_bytes,
                                        width_bytes, size_t(kv_heads),
                                        cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(cursor, width_bytes, v_src, pitch_bytes,
                                        width_bytes, size_t(kv_heads),
                                        cudaMemcpyDeviceToHost, stream));
                cursor += layer_bytes;
            }
        }
        if (num_linear > 0) {
            const size_t conv_bytes = all_conv_state.capacity * sizeof(float);
            const size_t ssm_bytes = all_ssm_state.capacity * sizeof(float);
            check(cudaMemcpyAsync(cursor, all_conv_state.p, conv_bytes,
                                  cudaMemcpyDeviceToHost, stream));
            cursor += conv_bytes;
            check(cudaMemcpyAsync(cursor, all_ssm_state.p, ssm_bytes,
                                  cudaMemcpyDeviceToHost, stream));
            cursor += ssm_bytes;
        }
        if (save_mtp) {
            if (mtp_len > 0) {
                if (kv_quant == 1) {
                    const int gph = d >> 5;
                    const size_t qpitch = size_t(max_time) * size_t(d) * sizeof(int8_t);
                    const size_t qwidth = size_t(mtp_len) * size_t(d) * sizeof(int8_t);
                    const size_t qlayer = qwidth * size_t(kv_heads);
                    const size_t spitch = size_t(max_time) * size_t(gph) * sizeof(BF);
                    const size_t swidth = size_t(mtp_len) * size_t(gph) * sizeof(BF);
                    const size_t slayer = swidth * size_t(kv_heads);
                    check(cudaMemcpy2DAsync(cursor, qwidth, mtp.layer.kv_k8.p, qpitch,
                                            qwidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                    cursor += qlayer;
                    check(cudaMemcpy2DAsync(cursor, qwidth, mtp.layer.kv_v8.p, qpitch,
                                            qwidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                    cursor += qlayer;
                    check(cudaMemcpy2DAsync(cursor, swidth, mtp.layer.kv_k8_scale.p, spitch,
                                            swidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                    cursor += slayer;
                    check(cudaMemcpy2DAsync(cursor, swidth, mtp.layer.kv_v8_scale.p, spitch,
                                            swidth, size_t(kv_heads), cudaMemcpyDeviceToHost, stream));
                    cursor += slayer;
                } else {
                    const size_t mtp_width = size_t(mtp_len) * size_t(d) * elem_bytes;
                    const size_t mtp_layer_bytes = mtp_width * size_t(kv_heads);
                    const void* mk_src = use_nf4 ? static_cast<const void*>(mtp.layer.kv_k16.p)
                                                 : static_cast<const void*>(mtp.layer.kv_k32.p);
                    const void* mv_src = use_nf4 ? static_cast<const void*>(mtp.layer.kv_v16.p)
                                                 : static_cast<const void*>(mtp.layer.kv_v32.p);
                    check(cudaMemcpy2DAsync(cursor, mtp_width, mk_src, pitch_bytes,
                                            mtp_width, size_t(kv_heads),
                                            cudaMemcpyDeviceToHost, stream));
                    cursor += mtp_layer_bytes;
                    check(cudaMemcpy2DAsync(cursor, mtp_width, mv_src, pitch_bytes,
                                            mtp_width, size_t(kv_heads),
                                            cudaMemcpyDeviceToHost, stream));
                    cursor += mtp_layer_bytes;
                }
            }
            const size_t hid_bytes = size_t(h) * sizeof(float);
            check(cudaMemcpyAsync(cursor, mtp.last_target_hidden.p, hid_bytes,
                                  cudaMemcpyDeviceToHost, stream));
            cursor += hid_bytes;
        }
        *out_kv_len = kv_len;
        *out_mtp_kv_len = mtp_len;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(host_dst, state_stage_host, needed);
    }

    void state_restore(const void* host_src, size_t src_bytes, int new_kv_len,
                       bool include_mtp, int new_mtp_kv_len) {
        check_all_loaded();
        require(host_src != nullptr, "Invalid Qwen 3.5 state_restore pointer");
        require(new_kv_len > 0 && new_kv_len <= max_time, "Invalid Qwen 3.5 restore kv_len");
        const bool restore_mtp = include_mtp && has_mtp();
        const int mtp_len = restore_mtp ? new_mtp_kv_len : 0;
        require(!restore_mtp || (mtp_len >= 0 && mtp_len <= max_time),
                "Invalid Qwen 3.5 restore mtp_kv_len");
        const size_t needed = state_bytes(new_kv_len, mtp_len, restore_mtp);
        require(src_bytes >= needed, "Qwen 3.5 state_restore buffer too small");
        ensure_state_stage(needed);
        std::memcpy(state_stage_host, host_src, needed);
        const size_t elem_bytes = use_nf4 ? sizeof(BF) : sizeof(float);
        const size_t pitch_bytes = size_t(max_time) * size_t(d) * elem_bytes;
        const uint8_t* cursor = state_stage_host;
        if (kv_quant == 1) {
            const int gph = d >> 5;
            const size_t qpitch = size_t(max_time) * size_t(d) * sizeof(int8_t);
            const size_t qwidth = size_t(new_kv_len) * size_t(d) * sizeof(int8_t);
            const size_t qlayer = qwidth * size_t(kv_heads);
            const size_t spitch = size_t(max_time) * size_t(gph) * sizeof(BF);
            const size_t swidth = size_t(new_kv_len) * size_t(gph) * sizeof(BF);
            const size_t slayer = swidth * size_t(kv_heads);
            for (int l = 0; l < depth; ++l) {
                auto& layer = *layers[l];
                if (layer.is_linear) continue;
                check(cudaMemcpy2DAsync(layer.kv_k8.p, qpitch, cursor, qwidth,
                                        qwidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                cursor += qlayer;
                check(cudaMemcpy2DAsync(layer.kv_v8.p, qpitch, cursor, qwidth,
                                        qwidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                cursor += qlayer;
                check(cudaMemcpy2DAsync(layer.kv_k8_scale.p, spitch, cursor, swidth,
                                        swidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                cursor += slayer;
                check(cudaMemcpy2DAsync(layer.kv_v8_scale.p, spitch, cursor, swidth,
                                        swidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                cursor += slayer;
            }
        } else {
            const size_t width_bytes = size_t(new_kv_len) * size_t(d) * elem_bytes;
            const size_t layer_bytes = width_bytes * size_t(kv_heads);
            for (int l = 0; l < depth; ++l) {
                auto& layer = *layers[l];
                if (layer.is_linear) continue;
                void* k_dst = use_nf4 ? static_cast<void*>(layer.kv_k16.p)
                                      : static_cast<void*>(layer.kv_k32.p);
                void* v_dst = use_nf4 ? static_cast<void*>(layer.kv_v16.p)
                                      : static_cast<void*>(layer.kv_v32.p);
                check(cudaMemcpy2DAsync(k_dst, pitch_bytes, cursor, width_bytes,
                                        width_bytes, size_t(kv_heads),
                                        cudaMemcpyHostToDevice, stream));
                cursor += layer_bytes;
                check(cudaMemcpy2DAsync(v_dst, pitch_bytes, cursor, width_bytes,
                                        width_bytes, size_t(kv_heads),
                                        cudaMemcpyHostToDevice, stream));
                cursor += layer_bytes;
            }
        }
        if (num_linear > 0) {
            const size_t conv_bytes = all_conv_state.capacity * sizeof(float);
            const size_t ssm_bytes = all_ssm_state.capacity * sizeof(float);
            check(cudaMemcpyAsync(all_conv_state.p, cursor, conv_bytes,
                                  cudaMemcpyHostToDevice, stream));
            cursor += conv_bytes;
            check(cudaMemcpyAsync(all_ssm_state.p, cursor, ssm_bytes,
                                  cudaMemcpyHostToDevice, stream));
            cursor += ssm_bytes;
        }
        if (restore_mtp) {
            if (mtp_len > 0) {
                if (kv_quant == 1) {
                    const int gph = d >> 5;
                    const size_t qpitch = size_t(max_time) * size_t(d) * sizeof(int8_t);
                    const size_t qwidth = size_t(mtp_len) * size_t(d) * sizeof(int8_t);
                    const size_t qlayer = qwidth * size_t(kv_heads);
                    const size_t spitch = size_t(max_time) * size_t(gph) * sizeof(BF);
                    const size_t swidth = size_t(mtp_len) * size_t(gph) * sizeof(BF);
                    const size_t slayer = swidth * size_t(kv_heads);
                    check(cudaMemcpy2DAsync(mtp.layer.kv_k8.p, qpitch, cursor, qwidth,
                                            qwidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                    cursor += qlayer;
                    check(cudaMemcpy2DAsync(mtp.layer.kv_v8.p, qpitch, cursor, qwidth,
                                            qwidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                    cursor += qlayer;
                    check(cudaMemcpy2DAsync(mtp.layer.kv_k8_scale.p, spitch, cursor, swidth,
                                            swidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                    cursor += slayer;
                    check(cudaMemcpy2DAsync(mtp.layer.kv_v8_scale.p, spitch, cursor, swidth,
                                            swidth, size_t(kv_heads), cudaMemcpyHostToDevice, stream));
                    cursor += slayer;
                } else {
                    const size_t mtp_width = size_t(mtp_len) * size_t(d) * elem_bytes;
                    const size_t mtp_layer_bytes = mtp_width * size_t(kv_heads);
                    void* mk_dst = use_nf4 ? static_cast<void*>(mtp.layer.kv_k16.p)
                                           : static_cast<void*>(mtp.layer.kv_k32.p);
                    void* mv_dst = use_nf4 ? static_cast<void*>(mtp.layer.kv_v16.p)
                                           : static_cast<void*>(mtp.layer.kv_v32.p);
                    check(cudaMemcpy2DAsync(mk_dst, pitch_bytes, cursor, mtp_width,
                                            mtp_width, size_t(kv_heads),
                                            cudaMemcpyHostToDevice, stream));
                    cursor += mtp_layer_bytes;
                    check(cudaMemcpy2DAsync(mv_dst, pitch_bytes, cursor, mtp_width,
                                            mtp_width, size_t(kv_heads),
                                            cudaMemcpyHostToDevice, stream));
                    cursor += mtp_layer_bytes;
                }
            }
            const size_t hid_bytes = size_t(h) * sizeof(float);
            check(cudaMemcpyAsync(mtp.last_target_hidden.p, cursor, hid_bytes,
                                  cudaMemcpyHostToDevice, stream));
            cursor += hid_bytes;
            mtp.kv_len = mtp_len;
            mtp.step_kv_len = 0;
        } else if (has_mtp()) {
            mtp.kv_len = 0;
            mtp.step_kv_len = 0;
        }
        kv_len = new_kv_len;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void batch_load_slot(int slot, int batch_size) {
        check_all_loaded();
        require(batch_size >= 1 && batch_size <= kMaxBatchDecode, "Invalid Qwen 3.5 batch size");
        require(slot >= 0 && slot < batch_size, "Invalid Qwen 3.5 batch slot");
        require(kv_len > 0 && kv_len <= max_time, "Call prefill before batch_load_slot");
        ensure_batch_allocated(batch_size);
        const size_t elem_bytes = use_nf4 ? sizeof(BF) : sizeof(float);
        const size_t kv_slot_elems = size_t(kv_heads) * max_time * d;
        const size_t pitch_bytes = size_t(max_time) * d * elem_bytes;
        const size_t width_bytes = size_t(kv_len) * d * elem_bytes;
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            if (!layer.is_linear) {
                if (kv_quant == 1) {
                    const size_t s_slot_elems = size_t(kv_heads) * max_time * (d >> 5);
                    const size_t q_pitch = size_t(max_time) * d * sizeof(int8_t);
                    const size_t q_width = size_t(kv_len) * d * sizeof(int8_t);
                    const size_t s_pitch = size_t(max_time) * (d >> 5) * sizeof(BF);
                    const size_t s_width = size_t(kv_len) * (d >> 5) * sizeof(BF);
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_k8.p + size_t(slot) * kv_slot_elems, q_pitch,
                        layer.kv_k8.p, q_pitch, q_width, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_v8.p + size_t(slot) * kv_slot_elems, q_pitch,
                        layer.kv_v8.p, q_pitch, q_width, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_k8_scale.p + size_t(slot) * s_slot_elems, s_pitch,
                        layer.kv_k8_scale.p, s_pitch, s_width, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_v8_scale.p + size_t(slot) * s_slot_elems, s_pitch,
                        layer.kv_v8_scale.p, s_pitch, s_width, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                } else if (use_nf4) {
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_k16.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        layer.kv_k16.p, pitch_bytes, width_bytes, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_v16.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        layer.kv_v16.p, pitch_bytes, width_bytes, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                } else {
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_k32.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        layer.kv_k32.p, pitch_bytes, width_bytes, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.batch_kv_v32.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        layer.kv_v32.p, pitch_bytes, width_bytes, size_t(kv_heads),
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        if (num_linear > 0) {
            const size_t conv_bytes = all_conv_state.capacity * sizeof(float);
            const size_t ssm_bytes = all_ssm_state.capacity * sizeof(float);
            check(cudaMemcpyAsync(
                batch_conv_state.p + size_t(slot) * all_conv_state.capacity,
                all_conv_state.p, conv_bytes, cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(
                batch_ssm_state.p + size_t(slot) * all_ssm_state.capacity,
                all_ssm_state.p, ssm_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        batch_slot_kv_len[slot] = kv_len;
        batch_active = batch_size;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void batch_save_slot(int slot) {
        check_all_loaded();
        require(slot >= 0 && slot < batch_active, "Invalid Qwen 3.5 batch slot");
        const int slot_len = batch_slot_kv_len[slot];
        require(slot_len > 0 && slot_len <= max_time, "Invalid Qwen 3.5 batch slot kv_len");
        const size_t elem_bytes = use_nf4 ? sizeof(BF) : sizeof(float);
        const size_t kv_slot_elems = size_t(kv_heads) * max_time * d;
        const size_t pitch_bytes = size_t(max_time) * d * elem_bytes;
        const size_t width_bytes = size_t(slot_len) * d * elem_bytes;
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            if (!layer.is_linear) {
                if (kv_quant == 1) {
                    const size_t s_slot_elems = size_t(kv_heads) * max_time * (d >> 5);
                    const size_t q_pitch = size_t(max_time) * d * sizeof(int8_t);
                    const size_t q_width = size_t(slot_len) * d * sizeof(int8_t);
                    const size_t s_pitch = size_t(max_time) * (d >> 5) * sizeof(BF);
                    const size_t s_width = size_t(slot_len) * (d >> 5) * sizeof(BF);
                    check(cudaMemcpy2DAsync(
                        layer.kv_k8.p, q_pitch,
                        layer.batch_kv_k8.p + size_t(slot) * kv_slot_elems, q_pitch,
                        q_width, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.kv_v8.p, q_pitch,
                        layer.batch_kv_v8.p + size_t(slot) * kv_slot_elems, q_pitch,
                        q_width, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.kv_k8_scale.p, s_pitch,
                        layer.batch_kv_k8_scale.p + size_t(slot) * s_slot_elems, s_pitch,
                        s_width, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.kv_v8_scale.p, s_pitch,
                        layer.batch_kv_v8_scale.p + size_t(slot) * s_slot_elems, s_pitch,
                        s_width, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                } else if (use_nf4) {
                    check(cudaMemcpy2DAsync(
                        layer.kv_k16.p, pitch_bytes,
                        layer.batch_kv_k16.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        width_bytes, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.kv_v16.p, pitch_bytes,
                        layer.batch_kv_v16.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        width_bytes, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                } else {
                    check(cudaMemcpy2DAsync(
                        layer.kv_k32.p, pitch_bytes,
                        layer.batch_kv_k32.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        width_bytes, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpy2DAsync(
                        layer.kv_v32.p, pitch_bytes,
                        layer.batch_kv_v32.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                        width_bytes, size_t(kv_heads), cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        if (num_linear > 0) {
            const size_t conv_bytes = all_conv_state.capacity * sizeof(float);
            const size_t ssm_bytes = all_ssm_state.capacity * sizeof(float);
            check(cudaMemcpyAsync(
                all_conv_state.p,
                batch_conv_state.p + size_t(slot) * all_conv_state.capacity,
                conv_bytes, cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(
                all_ssm_state.p,
                batch_ssm_state.p + size_t(slot) * all_ssm_state.capacity,
                ssm_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        kv_len = slot_len;
        if (has_mtp()) {
            mtp.kv_len = 0;
            mtp.step_kv_len = 0;
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void batch_fork(int batch_size) {
        check_all_loaded();
        require(kv_len > 0 && kv_len <= max_time, "Call prefill before batch_fork");
        ensure_batch_allocated(batch_size);
        const size_t elem_bytes = use_nf4 ? sizeof(BF) : sizeof(float);
        const size_t kv_slot_elems = size_t(kv_heads) * max_time * d;
        const size_t pitch_bytes = size_t(max_time) * d * elem_bytes;
        const size_t width_bytes = size_t(kv_len) * d * elem_bytes;
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            if (!layer.is_linear) {
                if (kv_quant == 1) {
                    const size_t s_slot_elems = size_t(kv_heads) * max_time * (d >> 5);
                    const size_t q_pitch = size_t(max_time) * d * sizeof(int8_t);
                    const size_t q_width = size_t(kv_len) * d * sizeof(int8_t);
                    const size_t s_pitch = size_t(max_time) * (d >> 5) * sizeof(BF);
                    const size_t s_width = size_t(kv_len) * (d >> 5) * sizeof(BF);
                    for (int slot = 0; slot < batch_size; ++slot) {
                        check(cudaMemcpy2DAsync(
                            layer.batch_kv_k8.p + size_t(slot) * kv_slot_elems, q_pitch,
                            layer.kv_k8.p, q_pitch, q_width, size_t(kv_heads),
                            cudaMemcpyDeviceToDevice, stream));
                        check(cudaMemcpy2DAsync(
                            layer.batch_kv_v8.p + size_t(slot) * kv_slot_elems, q_pitch,
                            layer.kv_v8.p, q_pitch, q_width, size_t(kv_heads),
                            cudaMemcpyDeviceToDevice, stream));
                        check(cudaMemcpy2DAsync(
                            layer.batch_kv_k8_scale.p + size_t(slot) * s_slot_elems, s_pitch,
                            layer.kv_k8_scale.p, s_pitch, s_width, size_t(kv_heads),
                            cudaMemcpyDeviceToDevice, stream));
                        check(cudaMemcpy2DAsync(
                            layer.batch_kv_v8_scale.p + size_t(slot) * s_slot_elems, s_pitch,
                            layer.kv_v8_scale.p, s_pitch, s_width, size_t(kv_heads),
                            cudaMemcpyDeviceToDevice, stream));
                    }
                } else {
                    for (int slot = 0; slot < batch_size; ++slot) {
                        if (use_nf4) {
                            check(cudaMemcpy2DAsync(
                                layer.batch_kv_k16.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                                layer.kv_k16.p, pitch_bytes, width_bytes, size_t(kv_heads),
                                cudaMemcpyDeviceToDevice, stream));
                            check(cudaMemcpy2DAsync(
                                layer.batch_kv_v16.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                                layer.kv_v16.p, pitch_bytes, width_bytes, size_t(kv_heads),
                                cudaMemcpyDeviceToDevice, stream));
                        } else {
                            check(cudaMemcpy2DAsync(
                                layer.batch_kv_k32.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                                layer.kv_k32.p, pitch_bytes, width_bytes, size_t(kv_heads),
                                cudaMemcpyDeviceToDevice, stream));
                            check(cudaMemcpy2DAsync(
                                layer.batch_kv_v32.p + size_t(slot) * kv_slot_elems, pitch_bytes,
                                layer.kv_v32.p, pitch_bytes, width_bytes, size_t(kv_heads),
                                cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
        if (num_linear > 0) {
            const size_t conv_bytes = all_conv_state.capacity * sizeof(float);
            const size_t ssm_bytes = all_ssm_state.capacity * sizeof(float);
            for (int slot = 0; slot < batch_size; ++slot) {
                check(cudaMemcpyAsync(
                    batch_conv_state.p + size_t(slot) * all_conv_state.capacity,
                    all_conv_state.p, conv_bytes, cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(
                    batch_ssm_state.p + size_t(slot) * all_ssm_state.capacity,
                    all_ssm_state.p, ssm_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
        batch_active = batch_size;
        batch_kv_len = kv_len;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void launch_compute_batch(int batch_size, int base_pos, const int* pdev,
                              const int* pos_per_slot = nullptr,
                              const int* active_per_slot = nullptr) {
        const size_t ssm_smem = size_t(2 * lin_kd + 16) * sizeof(float);
        const size_t attn_smem = size_t(16 + 8 * d) * sizeof(float);
        const size_t conv_slot_stride = all_conv_state.capacity;
        const size_t ssm_slot_stride = all_ssm_state.capacity;
        for (int l = 0; l < depth; ++l) {
            enter_host_layer(l, +1);
            auto& layer = *layers[l];
            if (layer.is_linear) {
                rms<false><<<batch_size, threads, 0, stream>>>(
                    x.p, layer.in_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
                linear_maybe_lora(norm_buf.p, batch_size, layer.in_proj_qkv, layer.lora_in_qkv, lin_qkv.p);
                linear_maybe_lora(norm_buf.p, batch_size, layer.in_proj_z, layer.lora_in_z, lin_z.p);
                linear(norm_buf.p, batch_size, layer.in_proj_a, lin_a.p);
                linear(norm_buf.p, batch_size, layer.in_proj_b, lin_b.p);
                qwen35_causal_conv1d_silu_batch<<<dim3(blocks(conv_dim), batch_size), threads, 0, stream>>>(
                    lin_qkv.p, layer.conv_w.p, batch_conv_state.p, lin_qkv_act.p,
                    batch_size, conv_dim, layer.linear_idx, conv_layer_elems, conv_slot_stride,
                    active_per_slot);
                qwen35_gated_delta_net_batch<<<dim3(lin_v_heads, batch_size), lin_vd, ssm_smem, stream>>>(
                    lin_qkv_act.p, lin_a.p, lin_b.p, layer.a_log.p, layer.dt_bias.p,
                    batch_ssm_state.p, lin_out.p, batch_size, lin_k_heads, lin_v_heads,
                    lin_kd, lin_vd, layer.linear_idx, ssm_layer_elems, ssm_slot_stride,
                    active_per_slot);
                qwen35_rms_norm_gated<<<dim3(batch_size, lin_v_heads), lin_vd, 0, stream>>>(
                    lin_out.p, lin_z.p, layer.lin_norm.p, lin_norm_out.p, lin_v_heads, lin_vd, eps);
                linear_maybe_lora(lin_norm_out.p, batch_size, layer.out_proj, layer.lora_out, delta_buf.p);
                qwen35_add_inplace<<<blocks(batch_size * h), threads, 0, stream>>>(x.p, delta_buf.p, batch_size * h);
                run_mlp_block(layer, l, x.p, batch_size);
            } else {
                rms<false><<<batch_size, threads, 0, stream>>>(
                    x.p, layer.in_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
                linear_maybe_lora(norm_buf.p, batch_size, layer.q_proj, layer.lora_q, q_raw.p);
                qwen35_split_q_gate<<<blocks(batch_size * q_dim), threads, 0, stream>>>(
                    q_raw.p, q_buf.p, gate_attn.p, batch_size, heads, d);
                rms_head<false><<<batch_size * heads, 32, 0, stream>>>(
                    q_buf.p, layer.q_norm.p, q_buf.p, nullptr, nullptr, nullptr, batch_size * heads, d, eps);
                qwen35_partial_rope_batch<<<blocks(batch_size * q_dim), threads, 0, stream>>>(
                    q_buf.p, q_rot.p, rope.p, batch_size, base_pos, heads, d, rotary_dim, pdev,
                    pos_per_slot, max_time);
                linear_maybe_lora(norm_buf.p, batch_size, layer.k_proj, layer.lora_k, k_buf.p);
                rms_head<false><<<batch_size * kv_heads, 32, 0, stream>>>(
                    k_buf.p, layer.k_norm.p, k_buf.p, nullptr, nullptr, nullptr, batch_size * kv_heads, d, eps);
                qwen35_partial_rope_batch<<<blocks(batch_size * kv_dim), threads, 0, stream>>>(
                    k_buf.p, k_rot.p, rope.p, batch_size, base_pos, kv_heads, d, rotary_dim, pdev,
                    pos_per_slot, max_time);
                linear_maybe_lora(norm_buf.p, batch_size, layer.v_proj, layer.lora_v, v_buf.p);
                if (kv_quant == 1) {
                    const int total_warps = batch_size * kv_heads * (d >> 5);
                    qwen35_kv_write_batch_q8<<<(total_warps + 3) / 4, 128, 0, stream>>>(
                        k_rot.p, v_buf.p, layer.batch_kv_k8.p, layer.batch_kv_k8_scale.p,
                        layer.batch_kv_v8.p, layer.batch_kv_v8_scale.p,
                        batch_size, base_pos, max_time, kv_heads, d, pdev,
                        pos_per_slot, active_per_slot);
                    qwen35_kv_attention_gated_batch_q8<<<dim3(batch_size, heads), threads, attn_smem, stream>>>(
                        q_rot.p, layer.batch_kv_k8.p, layer.batch_kv_k8_scale.p,
                        layer.batch_kv_v8.p, layer.batch_kv_v8_scale.p, gate_attn.p, attn_out.p,
                        base_pos, max_time, heads, kv_heads, d, pdev,
                        pos_per_slot, active_per_slot);
                } else if (use_nf4) {
                    qwen35_kv_write_batch<BF><<<blocks(batch_size * kv_dim), threads, 0, stream>>>(
                        k_rot.p, v_buf.p, layer.batch_kv_k16.p, layer.batch_kv_v16.p,
                        batch_size, base_pos, max_time, kv_heads, d, pdev,
                        pos_per_slot, active_per_slot);
                    qwen35_kv_attention_gated_batch<BF><<<dim3(batch_size, heads), threads, attn_smem, stream>>>(
                        q_rot.p, layer.batch_kv_k16.p, layer.batch_kv_v16.p, gate_attn.p, attn_out.p,
                        base_pos, max_time, heads, kv_heads, d, pdev,
                        pos_per_slot, active_per_slot);
                } else {
                    qwen35_kv_write_batch<float><<<blocks(batch_size * kv_dim), threads, 0, stream>>>(
                        k_rot.p, v_buf.p, layer.batch_kv_k32.p, layer.batch_kv_v32.p,
                        batch_size, base_pos, max_time, kv_heads, d, pdev,
                        pos_per_slot, active_per_slot);
                    qwen35_kv_attention_gated_batch<float><<<dim3(batch_size, heads), threads, attn_smem, stream>>>(
                        q_rot.p, layer.batch_kv_k32.p, layer.batch_kv_v32.p, gate_attn.p, attn_out.p,
                        base_pos, max_time, heads, kv_heads, d, pdev,
                        pos_per_slot, active_per_slot);
                }
                linear_maybe_lora(attn_out.p, batch_size, layer.o_proj, layer.lora_o, delta_buf.p);
                qwen35_add_inplace<<<blocks(batch_size * h), threads, 0, stream>>>(x.p, delta_buf.p, batch_size * h);
                run_mlp_block(layer, l, x.p, batch_size);
            }
        }
        rms<false><<<batch_size, threads, 0, stream>>>(
            x.p, final_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        linear(norm_buf.p, batch_size, head_mat, batch_logits_dev.p);
    }

    void decode_batch_ragged(const int* token_ids, const int* slot_active,
                             int batch_size, float* out_logits) {
        check_all_loaded();
        require(token_ids && slot_active && out_logits && batch_size == batch_active &&
                batch_size >= 1 && batch_size <= kMaxBatchDecode,
                "Invalid Qwen 3.5 decode_batch_ragged arguments");
        int staged_ids[kMaxBatchDecode] = {};
        int staged_pos[kMaxBatchDecode] = {};
        int staged_active[kMaxBatchDecode] = {};
        for (int slot = 0; slot < batch_size; ++slot) {
            if (slot_active[slot]) {
                require(batch_slot_kv_len[slot] > 0 && batch_slot_kv_len[slot] < max_time,
                        "Active ragged batch slot out of bounds");
                require(token_ids[slot] >= 0 && token_ids[slot] < vocab, "Invalid token id");
                staged_ids[slot] = token_ids[slot];
                staged_pos[slot] = batch_slot_kv_len[slot];
                staged_active[slot] = 1;
            } else {
                staged_ids[slot] = 0;
                staged_pos[slot] = 0;
                staged_active[slot] = 0;
            }
        }
        if (train.initialized) {
            train.lora_mid.reserve(size_t(batch_size) * train.rank);
        }
        if (ragged_batch_graph &&
            (ragged_graph_b != batch_size || ragged_graph_lora != train.lora_enabled)) {
            if (ragged_batch_graph) {
                cudaGraphExecDestroy(ragged_batch_graph);
                ragged_batch_graph = nullptr;
            }
            ragged_graph_warmed = false;
            ragged_graph_b = 0;
        }
        stage_inputs(staged_ids, batch_size);
        check(cudaMemcpyAsync(batch_pos_dev.p, staged_pos, size_t(batch_size) * sizeof(int),
                              cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(batch_active_dev.p, staged_active, size_t(batch_size) * sizeof(int),
                              cudaMemcpyHostToDevice, stream));
        if (decode_graph_enabled) {
            if (ragged_batch_graph) {
                check(cudaGraphLaunch(ragged_batch_graph, stream));
            } else if (!ragged_graph_warmed || ragged_graph_b != batch_size) {
                launch_compute_batch(batch_size, 0, nullptr, batch_pos_dev.p, batch_active_dev.p);
                ragged_graph_warmed = true;
                ragged_graph_b = batch_size;
            } else {
                cudaGraph_t recorded = nullptr;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                try {
                    launch_compute_batch(batch_size, 0, nullptr, batch_pos_dev.p, batch_active_dev.p);
                } catch (...) {
                    cudaStreamEndCapture(stream, &recorded);
                    if (recorded) cudaGraphDestroy(recorded);
                    throw;
                }
                check(cudaStreamEndCapture(stream, &recorded));
                auto status = cudaGraphInstantiate(&ragged_batch_graph, recorded, 0);
                cudaGraphDestroy(recorded);
                check(status);
                ragged_graph_b = batch_size;
                ragged_graph_lora = train.lora_enabled;
                check(cudaGraphLaunch(ragged_batch_graph, stream));
            }
        } else {
            launch_compute_batch(batch_size, 0, nullptr, batch_pos_dev.p, batch_active_dev.p);
        }
        check(cudaMemcpyAsync(batch_logits_host, batch_logits_dev.p,
                              size_t(batch_size) * vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        for (int slot = 0; slot < batch_size; ++slot) {
            if (staged_active[slot]) ++batch_slot_kv_len[slot];
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, batch_logits_host, size_t(batch_size) * vocab * sizeof(float));
    }

    void decode_batch(const int* token_ids, int batch_size, float* out_logits) {
        check_all_loaded();
        require(token_ids && out_logits && batch_size == batch_active &&
                batch_size >= 1 && batch_size <= kMaxBatchDecode,
                "Invalid Qwen 3.5 decode_batch arguments");
        require(batch_kv_len > 0 && batch_kv_len < max_time,
                "Call batch_fork first and stay within max_time");
        for (int slot = 0; slot < batch_size; ++slot) {
            require(token_ids[slot] >= 0 && token_ids[slot] < vocab, "Invalid token id");
        }
        if (train.initialized) {
            train.lora_mid.reserve(size_t(batch_size) * train.rank);
        }
        if (batch_decode_graph &&
            (batch_graph_b != batch_size || batch_graph_lora != train.lora_enabled)) {
            invalidate_batch_decode_graph();
        }
        stage_inputs(token_ids, batch_size);
        check(cudaMemcpyAsync(pos_dev.p, &batch_kv_len, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (decode_graph_enabled) {
            if (batch_decode_graph) {
                check(cudaGraphLaunch(batch_decode_graph, stream));
            } else if (!batch_graph_warmed || batch_graph_b != batch_size) {
                launch_compute_batch(batch_size, 0, pos_dev.p);
                batch_graph_warmed = true;
                batch_graph_b = batch_size;
            } else {
                cudaGraph_t recorded = nullptr;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                try {
                    launch_compute_batch(batch_size, 0, pos_dev.p);
                } catch (...) {
                    cudaStreamEndCapture(stream, &recorded);
                    if (recorded) cudaGraphDestroy(recorded);
                    throw;
                }
                check(cudaStreamEndCapture(stream, &recorded));
                auto status = cudaGraphInstantiate(&batch_decode_graph, recorded, 0);
                cudaGraphDestroy(recorded);
                check(status);
                batch_graph_b = batch_size;
                batch_graph_lora = train.lora_enabled;
                check(cudaGraphLaunch(batch_decode_graph, stream));
            }
        } else {
            launch_compute_batch(batch_size, 0, pos_dev.p);
        }
        check(cudaMemcpyAsync(batch_logits_host, batch_logits_dev.p,
                              size_t(batch_size) * vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        ++batch_kv_len;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, batch_logits_host, size_t(batch_size) * vocab * sizeof(float));
    }

    void mtp_commit_internal(const int* accepted_draft_ids, int accepted, int draft_k) {
        require(accepted >= 0 && accepted <= draft_k, "Invalid MTP accepted count");
        if (accepted < draft_k && num_linear > 0) {
            check(cudaMemcpyAsync(all_conv_state.p,
                                  mtp.all_conv_snap.p + size_t(accepted) * all_conv_state.capacity,
                                  all_conv_state.capacity * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
            check(cudaMemcpyAsync(all_ssm_state.p,
                                  mtp.all_ssm_snap.p + size_t(accepted) * all_ssm_state.capacity,
                                  all_ssm_state.capacity * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        }
        kv_len += 1 + accepted;
        // Slot (n - 1) already holds the exact pair (cur_token, h_{n-1}) from draft step 0.
        mtp.kv_len += 1;
        if (accepted >= 1) {
            require(accepted_draft_ids != nullptr, "Missing accepted draft tokens for MTP commit");
            run_mtp_forward(accepted_draft_ids, mtp.verify_hidden.p, accepted, mtp.kv_len, nullptr);
            mtp.kv_len += accepted;
        }
        check(cudaMemcpyAsync(mtp.last_target_hidden.p,
                              mtp.verify_hidden.p + size_t(accepted) * h,
                              size_t(h) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        mtp.step_kv_len = 0;
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void mtp_draft_logits(int token_id, int step_idx, float* out_logits) {
        require(has_mtp(), "Qwen 3.5 MTP weights are not loaded");
        require(out_logits && kv_len > 0 && step_idx >= 0 && step_idx < kMaxMtpDraft,
                "Invalid MTP draft step");
        require(mtp.kv_len + step_idx < max_time, "MTP draft exceeds max_time");
        require(token_id >= 0 && token_id < vocab, "Invalid MTP draft token id");
        const float* hid_in = (step_idx == 0) ? mtp.last_target_hidden.p : mtp.step_hidden.p;
        run_mtp_forward(&token_id, hid_in, 1, mtp.kv_len + step_idx, mtp.step_hidden.p);
        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        linear(mtp.step_hidden.p, 1, head_mat, logits_dev.p);
        check(cudaMemcpyAsync(logits_host, logits_dev.p, size_t(vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::memcpy(out_logits, logits_host, size_t(vocab) * sizeof(float));
    }

    void verify_step_logits(const int* ids, int count, float* out_logits) {
        require(has_mtp(), "Qwen 3.5 MTP weights are not loaded");
        require(ids && out_logits && count >= 1 && count <= kMaxMtpVerify,
                "Invalid Qwen 3.5 verify count");
        require(kv_len > 0 && kv_len + count <= max_time, "Qwen 3.5 verify exceeds max_time");
        for (int i = 0; i < count; ++i) require(ids[i] >= 0 && ids[i] < vocab, "Invalid verify token id");
        stage_inputs(ids, count);
        launch_compute(count, kv_len, nullptr, false, count > 1);
        rms<false><<<count, threads, 0, stream>>>(
            x.p, final_norm.p, mtp.verify_hidden.p, nullptr, nullptr, nullptr, h, eps);
        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        linear(mtp.verify_hidden.p, count, head_mat, mtp.verify_logits.p);
        check(cudaMemcpyAsync(out_logits, mtp.verify_logits.p,
                              size_t(count) * size_t(vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void mtp_commit(const int* accepted_draft_ids, int accepted, int draft_k) {
        require(has_mtp(), "Qwen 3.5 MTP weights are not loaded");
        mtp_commit_internal(accepted_draft_ids, accepted, draft_k);
    }

    void mtp_step_greedy(int cur_token, int draft_k, int* out_draft_ids,
                         int* out_accepted, int* out_bonus_token) {
        require(has_mtp(), "Qwen 3.5 MTP weights are not loaded");
        require(out_draft_ids && out_accepted && out_bonus_token, "Invalid MTP output pointers");
        require(draft_k >= 1 && draft_k <= kMaxMtpDraft, "draft_k must be in 1..4 for Qwen 3.5 MTP");
        require(kv_len > 0 && kv_len + 1 + draft_k <= max_time, "Qwen 3.5 MTP exceeds max_time");
        require(cur_token >= 0 && cur_token < vocab, "Invalid cur_token");

        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        int prev_tok = cur_token;
        for (int s = 0; s < draft_k; ++s) {
            const float* hid_in = (s == 0) ? mtp.last_target_hidden.p : mtp.step_hidden.p;
            run_mtp_forward(&prev_tok, hid_in, 1, mtp.kv_len + s, mtp.step_hidden.p);
            linear(mtp.step_hidden.p, 1, head_mat, logits_dev.p);
            argmax_rows<<<1, threads, 0, stream>>>(logits_dev.p, mtp.verify_ids_dev.p, vocab);
            int drafted = 0;
            check(cudaMemcpyAsync(&drafted, mtp.verify_ids_dev.p, sizeof(int),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            out_draft_ids[s] = drafted;
            prev_tok = drafted;
        }

        int verify_ids[kMaxMtpVerify];
        verify_ids[0] = cur_token;
        for (int s = 0; s < draft_k; ++s) verify_ids[s + 1] = out_draft_ids[s];
        const int m = draft_k + 1;
        stage_inputs(verify_ids, m);
        launch_compute(m, kv_len, nullptr, false, true);
        rms<false><<<m, threads, 0, stream>>>(
            x.p, final_norm.p, mtp.verify_hidden.p, nullptr, nullptr, nullptr, h, eps);
        linear(mtp.verify_hidden.p, m, head_mat, mtp.verify_logits.p);
        argmax_rows<<<m, threads, 0, stream>>>(mtp.verify_logits.p, mtp.verify_ids_dev.p, vocab);
        check(cudaMemcpyAsync(mtp.verify_ids_host, mtp.verify_ids_dev.p,
                              size_t(m) * sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));

        int accepted = 0;
        for (int s = 0; s < draft_k; ++s) {
            if (mtp.verify_ids_host[s] == out_draft_ids[s]) ++accepted;
            else break;
        }
        int bonus = mtp.verify_ids_host[accepted];
        mtp_commit_internal(out_draft_ids, accepted, draft_k);
        *out_accepted = accepted;
        *out_bonus_token = bonus;
    }

    void ensure_train_buffers() {
        if (train.layer_ckpt.capacity > 0 || train.layer_ckpt_f32.capacity > 0) return;
        const size_t T = size_t(max_time);
        const size_t num_ckpts = (T + kDeltaCkpt - 1) / kDeltaCkpt;
        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        const bool fp32_train = !head_mat.codes.p && !head_mat.low.p;
        if (fp32_train) {
            train.layer_ckpt_f32.reserve(size_t(depth) * T * h);
        } else {
            train.layer_ckpt.reserve(size_t(depth) * T * h);
        }
        train.x.reserve(T * h);
        train.dx.reserve(T * h);
        train.layer_in.reserve(T * h);
        train.d_layer_in.reserve(T * h);
        train.final_h.reserve(T * h);
        train.d_final_h.reserve(T * h);
        train.norm_in.reserve(T * h);
        train.d_norm_in.reserve(T * h);
        train.delta.reserve(T * h);
        train.d_delta.reserve(T * h);
        train.q_raw.reserve(T * 2 * q_dim);
        train.dq_raw.reserve(T * 2 * q_dim);
        train.q_split.reserve(T * q_dim);
        train.dq_split.reserve(T * q_dim);
        train.gate_attn.reserve(T * q_dim);
        train.dgate_attn.reserve(T * q_dim);
        train.q_normed.reserve(T * q_dim);
        train.dq_normed.reserve(T * q_dim);
        train.q_rot.reserve(T * q_dim);
        train.dq_rot.reserve(T * q_dim);
        train.k_raw.reserve(T * kv_dim);
        train.dk_raw.reserve(T * kv_dim);
        train.k_normed.reserve(T * kv_dim);
        train.dk_normed.reserve(T * kv_dim);
        train.k_rot.reserve(T * kv_dim);
        train.dk_rot.reserve(T * kv_dim);
        train.v_buf.reserve(T * kv_dim);
        train.dv_buf.reserve(T * kv_dim);
        train.attn_raw.reserve(T * q_dim);
        train.d_attn_raw.reserve(T * q_dim);
        train.attn_out.reserve(T * q_dim);
        train.d_attn_out.reserve(T * q_dim);
        train.attn_lse.reserve(T * heads);
        train.attn_d.reserve(T * heads);
        if (num_linear > 0) {
            train.lin_qkv.reserve(T * conv_dim);
            train.d_lin_qkv.reserve(T * conv_dim);
            train.lin_qkv_act.reserve(T * conv_dim);
            train.d_qkv_act.reserve(T * conv_dim);
            train.lin_d_conv_u.reserve(T * conv_dim);
            train.lin_z.reserve(T * lin_val_dim);
            train.d_lin_z.reserve(T * lin_val_dim);
            train.lin_a.reserve(T * lin_v_heads);
            train.d_lin_a.reserve(T * lin_v_heads);
            train.lin_b.reserve(T * lin_v_heads);
            train.d_lin_b.reserve(T * lin_v_heads);
            train.lin_out.reserve(T * lin_val_dim);
            train.d_lin_out.reserve(T * lin_val_dim);
            train.lin_norm_out.reserve(T * lin_val_dim);
            train.d_lin_norm_out.reserve(T * lin_val_dim);
            train.delta_state.reserve(ssm_layer_elems);
            train.delta_ckpts.reserve(num_ckpts * ssm_layer_elems);
            train.delta_s_chunk.reserve(size_t(kDeltaCkpt + 1) * ssm_layer_elems);
            train.delta_ds.reserve(ssm_layer_elems);
        }
        train.mlp_gate.reserve(T * ff);
        train.d_mlp_gate.reserve(T * ff);
        train.mlp_up.reserve(T * ff);
        train.d_mlp_up.reserve(T * ff);
        train.mlp_act.reserve(T * ff);
        train.d_mlp_act.reserve(T * ff);
        train.chunk_logits.reserve(size_t(kLossChunk) * vocab);
        if (fp32_train) {
            train.chunk_dlogits_f32.reserve(size_t(kLossChunk) * vocab);
        } else {
            train.chunk_dlogits16.reserve(size_t(kLossChunk) * vocab);
        }
        train.chunk_labels_dev.reserve(kLossChunk);
        train.chunk_ref_logp.reserve(kLossChunk);
        train.chunk_old_logp.reserve(kLossChunk);
        train.chunk_loss.reserve(kLossChunk);
        train.chunk_kl.reserve(kLossChunk);
        train.chunk_clipped.reserve(kLossChunk);
        train.chunk_logp.reserve(kLossChunk);
        train.seg_ids_dev.reserve(T);
        train.positions_dev.reserve(T);
        train.dummy_vec_grad.reserve(size_t(std::max(h, d)));
        const int max_train_cols = std::max({h, ff, 2 * q_dim, conv_dim, lin_val_dim});
        tmp_in16.reserve(T * size_t(max_train_cols));
        token_ids_dev.reserve(T);
    }

    void init_lora(int rank, float alpha, int target_mask, uint64_t seed) {
        check_all_loaded();
        require(rank > 0 && rank <= 128 && std::isfinite(alpha) && alpha > 0.f,
                "Invalid Qwen 3.5 LoRA rank/alpha");
        invalidate_decode_graph();
        train.rank = rank;
        train.alpha = alpha;
        train.scale = alpha / float(rank);
        train.target_mask = target_mask;

        size_t offset = 0;
        auto add_slot = [&](Q35Lora& slot, int bit, int in_dim, int out_dim) {
            if (!(target_mask & (1 << bit))) {
                slot = Q35Lora{};
                return;
            }
            slot.in_dim = in_dim;
            slot.out_dim = out_dim;
            slot.offset_a = int(offset);
            offset += size_t(rank) * size_t(in_dim);
            slot.offset_b = int(offset);
            offset += size_t(out_dim) * size_t(rank);
        };
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            if (layer.is_linear) {
                add_slot(layer.lora_in_qkv, 7, h, conv_dim);
                add_slot(layer.lora_in_z, 8, h, lin_val_dim);
                add_slot(layer.lora_out, 9, lin_val_dim, h);
            } else {
                add_slot(layer.lora_q, 0, h, gated_q_proj ? (2 * q_dim) : q_dim);
                add_slot(layer.lora_k, 1, h, kv_dim);
                add_slot(layer.lora_v, 2, h, kv_dim);
                add_slot(layer.lora_o, 3, q_dim, h);
            }
            if (!is_moe) {
                add_slot(layer.lora_gate, 4, h, ff);
                add_slot(layer.lora_up, 5, h, ff);
                add_slot(layer.lora_down, 6, ff, h);
            } else if (has_shared_expert) {
                add_slot(layer.lora_gate, 4, h, shared_ff);
                add_slot(layer.lora_up, 5, h, shared_ff);
                add_slot(layer.lora_down, 6, shared_ff, h);
            } else {
                layer.lora_gate = Q35Lora{};
                layer.lora_up = Q35Lora{};
                layer.lora_down = Q35Lora{};
            }
        }
        require(offset > 0, "No Qwen 3.5 LoRA targets matched target_mask");
        train.lora_count = int(offset);
        train.lora_params.reserve(offset);
        train.lora_grads.reserve(offset);
        if (optim_mode == 1) {
            const size_t num_groups = (offset + 255) / 256;
            train.lora_m8.reserve(offset);
            train.lora_v8.reserve(offset);
            train.lora_m8_scale.reserve(num_groups);
            train.lora_v8_scale.reserve(num_groups);
        } else {
            train.lora_m.reserve(offset);
            train.lora_v.reserve(offset);
        }
        train.lora_step_dev.reserve(1);
        train.lora_scale_buf.reserve(2);
        train.lora_mid.reserve(size_t(Decoder::kMaxVerifyTokens) * size_t(rank));

        std::vector<float> host_init(offset, 0.f);
        uint64_t state = seed ? seed : 20261223ULL;
        auto next_unit = [&]() -> float {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            return float(state >> 40) / float(1u << 24) * 2.f - 1.f;
        };
        auto init_slot = [&](const Q35Lora& slot) {
            if (slot.offset_a < 0) return;
            float bound = std::sqrt(6.f / float(slot.in_dim));
            size_t count_a = size_t(rank) * size_t(slot.in_dim);
            for (size_t i = 0; i < count_a; ++i) {
                host_init[size_t(slot.offset_a) + i] = next_unit() * bound;
            }
        };
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            if (layer.is_linear) {
                init_slot(layer.lora_in_qkv);
                init_slot(layer.lora_in_z);
                init_slot(layer.lora_out);
            } else {
                init_slot(layer.lora_q);
                init_slot(layer.lora_k);
                init_slot(layer.lora_v);
                init_slot(layer.lora_o);
            }
            init_slot(layer.lora_gate);
            init_slot(layer.lora_up);
            init_slot(layer.lora_down);
        }
        check(cudaMemcpyAsync(train.lora_params.p, host_init.data(), offset * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(train.lora_grads.p, 0, offset * sizeof(float), stream));
        if (optim_mode == 1) {
            const size_t num_groups = (offset + 255) / 256;
            check(cudaMemsetAsync(train.lora_m8.p, 0, offset * sizeof(int8_t), stream));
            check(cudaMemsetAsync(train.lora_v8.p, 0, offset * sizeof(uint8_t), stream));
            check(cudaMemsetAsync(train.lora_m8_scale.p, 0, num_groups * sizeof(float), stream));
            check(cudaMemsetAsync(train.lora_v8_scale.p, 0, num_groups * sizeof(float), stream));
        } else {
            check(cudaMemsetAsync(train.lora_m.p, 0, offset * sizeof(float), stream));
            check(cudaMemsetAsync(train.lora_v.p, 0, offset * sizeof(float), stream));
        }
        check(cudaMemsetAsync(train.lora_step_dev.p, 0, sizeof(int), stream));
        train.lora_enabled = true;
        train.initialized = true;
        check(cudaStreamSynchronize(stream));
    }

    void set_lora_enabled(bool enabled) {
        if (train.lora_enabled != enabled) {
            invalidate_decode_graph();
            train.lora_enabled = enabled && train.initialized;
        }
    }

    void lora_slice(int offset, float* data, int count, int read) {
        require(train.initialized && data && offset >= 0 && count > 0 &&
                offset + count <= train.lora_count, "Invalid Qwen 3.5 lora_slice");
        if (read) {
            check(cudaMemcpyAsync(data, train.lora_params.p + offset, size_t(count) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        } else {
            check(cudaMemcpyAsync(train.lora_params.p + offset, data, size_t(count) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
        }
        check(cudaStreamSynchronize(stream));
    }

    void lora_grad_slice(int offset, float* data, int count) {
        require(train.initialized && data && offset >= 0 && count > 0 &&
                offset + count <= train.lora_count, "Invalid Qwen 3.5 lora_grad_slice");
        check(cudaMemcpyAsync(data, train.lora_grads.p + offset, size_t(count) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }

    void zero_grad() {
        if (train.initialized && train.lora_count > 0) {
            check(cudaMemsetAsync(train.lora_grads.p, 0, size_t(train.lora_count) * sizeof(float), stream));
            check(cudaStreamSynchronize(stream));
        }
    }

    void stage_train_inputs(const int* ids, int len) {
        if (host_embeddings) {
            for (int off = 0; off < len; off += prefill_chunk) {
                int m = std::min(prefill_chunk, len - off);
                stage_inputs_into(ids + off, m, train.x.p + size_t(off) * h);
            }
        } else {
            check(cudaMemcpyAsync(token_ids_dev.p, ids, size_t(len) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            if (embed_weight.codes.p) {
                gather_nf4<<<blocks(len * h), threads, 0, stream>>>(
                    token_ids_dev.p, embed_weight.codes.p, embed_weight.absmax.p,
                    train.x.p, len * h, h);
            } else if (embed_weight.low.p) {
                qwen35_gather_bf16<<<blocks(len * h), threads, 0, stream>>>(
                    token_ids_dev.p, embed_weight.low.p, train.x.p, len * h, h);
            } else {
                qwen35_gather_f32<<<blocks(len * h), threads, 0, stream>>>(
                    token_ids_dev.p, embed_weight.f32.p, train.x.p, len * h, h);
            }
        }
    }

    void train_layer_fwd(Layer& layer, int layer_idx, const float* in_x, float* out_x, int len,
                         bool save_ckpt_for_bwd,
                         const int* seg_ids_d = nullptr, const int* positions_d = nullptr) {
        const size_t attn_smem = size_t(16 + 8 * d) * sizeof(float);
        const size_t ssm_smem = size_t(2 * lin_kd + 16) * sizeof(float);
        if (out_x != in_x) {
            check(cudaMemcpyAsync(out_x, in_x, size_t(len) * h * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
        }
        rms<false><<<len, threads, 0, stream>>>(
            in_x, layer.in_norm.p, train.norm_in.p, nullptr, nullptr, nullptr, h, eps);
        if (qat_mode > 0) {
            launch_fake_quant_ste(train.norm_in.p, len * h, qat_mode, stream);
        }
        if (layer.is_linear) {
            linear_maybe_lora(train.norm_in.p, len, layer.in_proj_qkv, layer.lora_in_qkv, train.lin_qkv.p);
            linear_maybe_lora(train.norm_in.p, len, layer.in_proj_z, layer.lora_in_z, train.lin_z.p);
            linear(train.norm_in.p, len, layer.in_proj_a, train.lin_a.p);
            linear(train.norm_in.p, len, layer.in_proj_b, train.lin_b.p);
            check(cudaMemsetAsync(all_conv_state.p, 0, conv_layer_elems * sizeof(float), stream));
            qwen35_causal_conv1d_silu<<<blocks(conv_dim), threads, 0, stream>>>(
                train.lin_qkv.p, layer.conv_w.p, all_conv_state.p, train.lin_qkv_act.p, len, conv_dim,
                nullptr, 0, seg_ids_d);
            if (save_ckpt_for_bwd) {
                qwen35_gated_delta_net_fwd_ckpt<<<lin_v_heads, lin_vd, ssm_smem, stream>>>(
                    train.lin_qkv_act.p, train.lin_a.p, train.lin_b.p, layer.a_log.p, layer.dt_bias.p,
                    train.delta_state.p, train.lin_out.p, train.delta_ckpts.p, ssm_layer_elems, kDeltaCkpt,
                    len, lin_k_heads, lin_v_heads, lin_kd, lin_vd, seg_ids_d);
            } else {
                check(cudaMemsetAsync(train.delta_state.p, 0, ssm_layer_elems * sizeof(float), stream));
                qwen35_gated_delta_net<<<lin_v_heads, lin_vd, ssm_smem, stream>>>(
                    train.lin_qkv_act.p, train.lin_a.p, train.lin_b.p, layer.a_log.p, layer.dt_bias.p,
                    train.delta_state.p, train.lin_out.p, len, lin_k_heads, lin_v_heads, lin_kd, lin_vd,
                    nullptr, 0, seg_ids_d);
            }
            qwen35_rms_norm_gated<<<dim3(len, lin_v_heads), lin_vd, 0, stream>>>(
                train.lin_out.p, train.lin_z.p, layer.lin_norm.p, train.lin_norm_out.p,
                lin_v_heads, lin_vd, eps);
            linear_maybe_lora(train.lin_norm_out.p, len, layer.out_proj, layer.lora_out, train.delta.p);
        } else {
            if (gated_q_proj) {
                linear_maybe_lora(train.norm_in.p, len, layer.q_proj, layer.lora_q, train.q_raw.p);
                qwen35_split_q_gate<<<blocks(len * q_dim), threads, 0, stream>>>(
                    train.q_raw.p, train.q_split.p, train.gate_attn.p, len, heads, d);
            } else {
                linear_maybe_lora(train.norm_in.p, len, layer.q_proj, layer.lora_q, train.q_split.p);
                // Set large gate so sigmoid(gate) == 1.0 when non-gated Q is used during training.
                std::vector<float> big_gate(size_t(len) * size_t(q_dim), 40.f);
                check(cudaMemcpyAsync(train.gate_attn.p, big_gate.data(), big_gate.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
            }
            if (use_qk_norm) {
                rms_head<false><<<len * heads, 32, 0, stream>>>(
                    train.q_split.p, layer.q_norm.p, train.q_normed.p, nullptr, nullptr, nullptr,
                    len * heads, d, eps);
            } else {
                check(cudaMemcpyAsync(train.q_normed.p, train.q_split.p,
                                      size_t(len) * q_dim * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
            }
            qwen35_partial_rope<<<blocks(len * q_dim), threads, 0, stream>>>(
                train.q_normed.p, train.q_rot.p, rope.p, len, 0, heads, d, rotary_dim, nullptr, positions_d);
            linear_maybe_lora(train.norm_in.p, len, layer.k_proj, layer.lora_k, train.k_raw.p);
            if (use_qk_norm) {
                rms_head<false><<<len * kv_heads, 32, 0, stream>>>(
                    train.k_raw.p, layer.k_norm.p, train.k_normed.p, nullptr, nullptr, nullptr,
                    len * kv_heads, d, eps);
            } else {
                check(cudaMemcpyAsync(train.k_normed.p, train.k_raw.p,
                                      size_t(len) * kv_dim * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
            }
            qwen35_partial_rope<<<blocks(len * kv_dim), threads, 0, stream>>>(
                train.k_normed.p, train.k_rot.p, rope.p, len, 0, kv_heads, d, rotary_dim, nullptr, positions_d);
            linear_maybe_lora(train.norm_in.p, len, layer.v_proj, layer.lora_v, train.v_buf.p);
            qwen35_attn_fwd_train<<<dim3(len, heads), threads, attn_smem, stream>>>(
                train.q_rot.p, train.k_rot.p, train.v_buf.p, train.gate_attn.p,
                train.attn_raw.p, train.attn_out.p, train.attn_lse.p, len, heads, kv_heads, d, seg_ids_d);
            linear_maybe_lora(train.attn_out.p, len, layer.o_proj, layer.lora_o, train.delta.p);
        }
        qwen35_add_inplace<<<blocks(len * h), threads, 0, stream>>>(out_x, train.delta.p, len * h);
        rms<false><<<len, threads, 0, stream>>>(
            out_x, layer.post_norm.p, train.norm_in.p, nullptr, nullptr, nullptr, h, eps);
        if (qat_mode > 0) {
            launch_fake_quant_ste(train.norm_in.p, len * h, qat_mode, stream);
        }
        if (is_moe) {
            if (has_shared_expert) {
                linear_maybe_lora(train.norm_in.p, len, layer.shared_gate_proj, layer.lora_gate, train.mlp_gate.p);
                linear_maybe_lora(train.norm_in.p, len, layer.shared_up_proj, layer.lora_up, train.mlp_up.p);
                if (mlp_act_mode == 1) {
                    clamped_swiglu<false><<<blocks(len * shared_ff), threads, 0, stream>>>(
                        train.mlp_gate.p, train.mlp_up.p, train.mlp_act.p, nullptr, nullptr, nullptr, len * shared_ff);
                } else {
                    swiglu<false><<<blocks(len * shared_ff), threads, 0, stream>>>(
                        train.mlp_gate.p, train.mlp_up.p, train.mlp_act.p, nullptr, nullptr, nullptr, len * shared_ff);
                }
                linear_maybe_lora(train.mlp_act.p, len, layer.shared_down_proj, layer.lora_down, train.delta.p);
                linear(train.norm_in.p, len, layer.shared_gate_w, moe_shared_gate_logits.p);
                qwen35_sigmoid_scale_rows<<<blocks(len * h), threads, 0, stream>>>(
                    train.delta.p, moe_shared_gate_logits.p, len, h);
            } else {
                check(cudaMemsetAsync(train.delta.p, 0, size_t(len) * size_t(h) * sizeof(float), stream));
            }
            linear(train.norm_in.p, len, layer.router_w, moe_router_logits.p);
            qwen35_moe_router_topk<<<len, 256, size_t(num_experts) * sizeof(float), stream>>>(
                moe_router_logits.p, num_experts, top_k, moe_topk_ids_dev.p, moe_topk_w_dev.p);
            check(cudaMemcpyAsync(moe_topk_ids_host, moe_topk_ids_dev.p,
                                  size_t(len) * size_t(top_k) * sizeof(int),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(moe_topk_w_host, moe_topk_w_dev.p,
                                  size_t(len) * size_t(top_k) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            std::fill(moe_csr_count.begin(), moe_csr_count.end(), 0);
            for (int idx = 0; idx < len * top_k; ++idx) ++moe_csr_count[moe_topk_ids_host[idx]];
            moe_csr_offset[0] = 0;
            for (int e = 0; e < num_experts; ++e) {
                moe_csr_offset[e + 1] = moe_csr_offset[e] + moe_csr_count[e];
                moe_csr_cursor[e] = moe_csr_offset[e];
            }
            for (int t = 0; t < len; ++t) {
                for (int r = 0; r < top_k; ++r) {
                    int e = moe_topk_ids_host[size_t(t) * top_k + r];
                    int dst = moe_csr_cursor[e]++;
                    moe_group_idx_host[dst] = t;
                    moe_group_w_host[dst] = moe_topk_w_host[size_t(t) * top_k + r];
                }
            }
            check(cudaMemcpyAsync(moe_group_idx_dev.p, moe_group_idx_host,
                                  size_t(len * top_k) * sizeof(int), cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(moe_group_w_dev.p, moe_group_w_host,
                                  size_t(len * top_k) * sizeof(float), cudaMemcpyHostToDevice, stream));
            const int layer_base = layer_idx * num_experts;
            for (int e = 0; e < num_experts; ++e) {
                int k = moe_csr_count[e];
                if (k == 0) continue;
                int off = moe_csr_offset[e];
                unsigned char* slot_ptr = get_expert_slot_for_train(layer_base + e);
                qwen35_moe_gather_rows<<<blocks(k * h), threads, 0, stream>>>(
                    train.norm_in.p, moe_group_idx_dev.p + off, moe_gather_buf.p, k, h);
                linear_expert_slot(moe_gather_buf.p, k, slot_ptr, 0, moe_gate_buf.p);
                linear_expert_slot(moe_gather_buf.p, k, slot_ptr, 1, moe_up_buf.p);
                if (mlp_act_mode == 1) {
                    clamped_swiglu<false><<<blocks(k * moe_ff), threads, 0, stream>>>(
                        moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, k * moe_ff);
                } else {
                    swiglu<false><<<blocks(k * moe_ff), threads, 0, stream>>>(
                        moe_gate_buf.p, moe_up_buf.p, moe_act_buf.p, nullptr, nullptr, nullptr, k * moe_ff);
                }
                linear_expert_slot(moe_act_buf.p, k, slot_ptr, 2, moe_out_buf.p);
                qwen35_moe_scatter_add_rows<<<blocks(k * h), threads, 0, stream>>>(
                    moe_out_buf.p, moe_group_idx_dev.p + off, moe_group_w_dev.p + off, train.delta.p, k, h);
            }
        } else {
            linear_maybe_lora(train.norm_in.p, len, layer.gate_proj, layer.lora_gate, train.mlp_gate.p);
            linear_maybe_lora(train.norm_in.p, len, layer.up_proj, layer.lora_up, train.mlp_up.p);
            if (mlp_act_mode == 1) {
                clamped_swiglu<false><<<blocks(len * ff), threads, 0, stream>>>(
                    train.mlp_gate.p, train.mlp_up.p, train.mlp_act.p, nullptr, nullptr, nullptr, len * ff);
            } else {
                swiglu<false><<<blocks(len * ff), threads, 0, stream>>>(
                    train.mlp_gate.p, train.mlp_up.p, train.mlp_act.p, nullptr, nullptr, nullptr, len * ff);
            }
            linear_maybe_lora(train.mlp_act.p, len, layer.down_proj, layer.lora_down, train.delta.p);
        }
        qwen35_add_inplace<<<blocks(len * h), threads, 0, stream>>>(out_x, train.delta.p, len * h);
    }

    void train_layer_bwd(Layer& layer, int layer_idx, int len, const float* dy_in, float* dx_out,
                         const int* seg_ids_d = nullptr, const int* positions_d = nullptr) {
        // Recompute layer forward into train.* buffers (train.layer_in already holds input).
        const size_t dq_smem = size_t(8 + 8 * d) * sizeof(float);
        const size_t dkv_smem = size_t(16 * d) * sizeof(float);
        const size_t ssm_bwd_smem = size_t(4 * lin_kd + 16) * sizeof(float);

        train_layer_fwd(layer, layer_idx, train.layer_in.p, train.x.p, len, true, seg_ids_d, positions_d);
        check(cudaMemcpyAsync(dx_out, dy_in, size_t(len) * h * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream));
        const float neg_one = -1.f;
        check_blas(cublasSaxpy(blas, len * h, &neg_one, train.delta.p, 1, train.x.p, 1),
                   "qwen35_recover_mid_x", len * h, 1, 1);

        // 1. MLP or MoE backward: dy_in is grad w.r.t. layer output.
        check(cudaMemsetAsync(train.d_norm_in.p, 0, size_t(len) * h * sizeof(float), stream));
        if (is_moe) {
            if (has_shared_expert) {
                Buffer<float> dy_shared;
                dy_shared.reserve(size_t(len) * size_t(h));
                check(cudaMemcpyAsync(dy_shared.p, dy_in, size_t(len) * h * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
                qwen35_sigmoid_scale_rows<<<blocks(len * h), threads, 0, stream>>>(
                    dy_shared.p, moe_shared_gate_logits.p, len, h);
                check(cudaMemsetAsync(train.d_mlp_act.p, 0, size_t(len) * shared_ff * sizeof(float), stream));
                linear_bwd(train.mlp_act.p, dy_shared.p, len, layer.shared_down_proj, layer.lora_down, train.d_mlp_act.p);
                if (mlp_act_mode == 1) {
                    clamped_swiglu<true><<<blocks(len * shared_ff), threads, 0, stream>>>(
                        train.mlp_gate.p, train.mlp_up.p, nullptr,
                        train.d_mlp_gate.p, train.d_mlp_up.p, train.d_mlp_act.p, len * shared_ff);
                } else {
                    swiglu<true><<<blocks(len * shared_ff), threads, 0, stream>>>(
                        train.mlp_gate.p, train.mlp_up.p, nullptr,
                        train.d_mlp_gate.p, train.d_mlp_up.p, train.d_mlp_act.p, len * shared_ff);
                }
                linear_bwd(train.norm_in.p, train.d_mlp_gate.p, len, layer.shared_gate_proj, layer.lora_gate, train.d_norm_in.p);
                linear_bwd(train.norm_in.p, train.d_mlp_up.p, len, layer.shared_up_proj, layer.lora_up, train.d_norm_in.p);
            }
            const int layer_base = layer_idx * num_experts;
            Buffer<float> d_exp_act, d_exp_gate, d_exp_up, d_exp_in;
            d_exp_act.reserve(size_t(len * top_k) * size_t(moe_ff));
            d_exp_gate.reserve(size_t(len * top_k) * size_t(moe_ff));
            d_exp_up.reserve(size_t(len * top_k) * size_t(moe_ff));
            d_exp_in.reserve(size_t(len * top_k) * size_t(h));
            for (int e = 0; e < num_experts; ++e) {
                int k = moe_csr_count[e];
                if (k == 0) continue;
                int off = moe_csr_offset[e];
                unsigned char* slot_ptr = get_expert_slot_for_train(layer_base + e);
                qwen35_moe_gather_rows<<<blocks(k * h), threads, 0, stream>>>(
                    train.norm_in.p, moe_group_idx_dev.p + off, moe_gather_buf.p, k, h);
                linear_expert_slot(moe_gather_buf.p, k, slot_ptr, 0, moe_gate_buf.p);
                linear_expert_slot(moe_gather_buf.p, k, slot_ptr, 1, moe_up_buf.p);
                qwen35_moe_gather_scaled_rows<<<blocks(k * h), threads, 0, stream>>>(
                    dy_in, moe_group_idx_dev.p + off, moe_group_w_dev.p + off, moe_out_buf.p, k, h);
                check(cudaMemsetAsync(d_exp_act.p, 0, size_t(k) * moe_ff * sizeof(float), stream));
                linear_expert_slot_bwd(moe_out_buf.p, k, slot_ptr, 2, d_exp_act.p);
                if (mlp_act_mode == 1) {
                    clamped_swiglu<true><<<blocks(k * moe_ff), threads, 0, stream>>>(
                        moe_gate_buf.p, moe_up_buf.p, nullptr,
                        d_exp_gate.p, d_exp_up.p, d_exp_act.p, k * moe_ff);
                } else {
                    swiglu<true><<<blocks(k * moe_ff), threads, 0, stream>>>(
                        moe_gate_buf.p, moe_up_buf.p, nullptr,
                        d_exp_gate.p, d_exp_up.p, d_exp_act.p, k * moe_ff);
                }
                check(cudaMemsetAsync(d_exp_in.p, 0, size_t(k) * h * sizeof(float), stream));
                linear_expert_slot_bwd(d_exp_gate.p, k, slot_ptr, 0, d_exp_in.p);
                linear_expert_slot_bwd(d_exp_up.p, k, slot_ptr, 1, d_exp_in.p);
                qwen35_moe_scatter_add_unit_rows<<<blocks(k * h), threads, 0, stream>>>(
                    d_exp_in.p, moe_group_idx_dev.p + off, train.d_norm_in.p, k, h);
            }
        } else {
            check(cudaMemsetAsync(train.d_mlp_act.p, 0, size_t(len) * ff * sizeof(float), stream));
            linear_bwd(train.mlp_act.p, dy_in, len, layer.down_proj, layer.lora_down, train.d_mlp_act.p);
            if (mlp_act_mode == 1) {
                clamped_swiglu<true><<<blocks(len * ff), threads, 0, stream>>>(
                    train.mlp_gate.p, train.mlp_up.p, nullptr,
                    train.d_mlp_gate.p, train.d_mlp_up.p, train.d_mlp_act.p, len * ff);
            } else {
                swiglu<true><<<blocks(len * ff), threads, 0, stream>>>(
                    train.mlp_gate.p, train.mlp_up.p, nullptr,
                    train.d_mlp_gate.p, train.d_mlp_up.p, train.d_mlp_act.p, len * ff);
            }
            linear_bwd(train.norm_in.p, train.d_mlp_gate.p, len, layer.gate_proj, layer.lora_gate, train.d_norm_in.p);
            linear_bwd(train.norm_in.p, train.d_mlp_up.p, len, layer.up_proj, layer.lora_up, train.d_norm_in.p);
        }
        rms<true, float><<<len, threads, 0, stream>>>(
            train.x.p, layer.post_norm.p, nullptr, dx_out, nullptr, train.d_norm_in.p, h, eps);
        // dx_out now holds grad w.r.t. post-attention residual (mid_x).

        // Recompute pre-attention RMSNorm output into train.norm_in for attention/linear linear_bwd calls.
        rms<false><<<len, threads, 0, stream>>>(
            train.layer_in.p, layer.in_norm.p, train.norm_in.p, nullptr, nullptr, nullptr, h, eps);
        check(cudaMemsetAsync(train.d_norm_in.p, 0, size_t(len) * h * sizeof(float), stream));

        // 2. Attention or Gated DeltaNet backward.
        if (layer.is_linear) {
            check(cudaMemsetAsync(train.d_lin_norm_out.p, 0, size_t(len) * lin_val_dim * sizeof(float), stream));
            linear_bwd(train.lin_norm_out.p, dx_out, len, layer.out_proj, layer.lora_out, train.d_lin_norm_out.p);
            qwen35_rms_norm_gated_bwd<<<dim3(len, lin_v_heads), lin_vd, 0, stream>>>(
                train.lin_out.p, train.lin_z.p, layer.lin_norm.p, train.d_lin_norm_out.p,
                train.d_lin_out.p, train.d_lin_z.p, lin_v_heads, lin_vd, eps);
            check(cudaMemsetAsync(train.d_qkv_act.p, 0, size_t(len) * conv_dim * sizeof(float), stream));
            check(cudaMemsetAsync(train.delta_ds.p, 0, ssm_layer_elems * sizeof(float), stream));
            qwen35_gated_delta_net_bwd<<<lin_v_heads, lin_vd, ssm_bwd_smem, stream>>>(
                train.lin_qkv_act.p, train.lin_a.p, train.lin_b.p, layer.a_log.p, layer.dt_bias.p,
                train.delta_ckpts.p, train.d_lin_out.p, train.delta_s_chunk.p, train.delta_ds.p,
                train.d_qkv_act.p, train.d_lin_a.p, train.d_lin_b.p, ssm_layer_elems, kDeltaCkpt,
                len, lin_k_heads, lin_v_heads, lin_kd, lin_vd, seg_ids_d);
            qwen35_conv1d_silu_bwd_du<<<blocks(conv_dim), threads, 0, stream>>>(
                train.lin_qkv.p, layer.conv_w.p, train.d_qkv_act.p, train.lin_d_conv_u.p, len, conv_dim,
                seg_ids_d);
            qwen35_conv1d_silu_bwd_dx<<<blocks(len * conv_dim), threads, 0, stream>>>(
                train.lin_d_conv_u.p, layer.conv_w.p, train.d_lin_qkv.p, len, conv_dim, seg_ids_d);
            linear_bwd(train.norm_in.p, train.d_lin_qkv.p, len, layer.in_proj_qkv, layer.lora_in_qkv, train.d_norm_in.p);
            linear_bwd(train.norm_in.p, train.d_lin_z.p, len, layer.in_proj_z, layer.lora_in_z, train.d_norm_in.p);
            linear_bwd(train.norm_in.p, train.d_lin_a.p, len, layer.in_proj_a, Q35Lora{}, train.d_norm_in.p);
            linear_bwd(train.norm_in.p, train.d_lin_b.p, len, layer.in_proj_b, Q35Lora{}, train.d_norm_in.p);
        } else {
            check(cudaMemsetAsync(train.d_attn_out.p, 0, size_t(len) * q_dim * sizeof(float), stream));
            linear_bwd(train.attn_out.p, dx_out, len, layer.o_proj, layer.lora_o, train.d_attn_out.p);
            qwen35_attn_gate_bwd<<<blocks(len * q_dim), threads, 0, stream>>>(
                train.d_attn_out.p, train.attn_raw.p, train.gate_attn.p,
                train.d_attn_raw.p, train.dgate_attn.p, len * q_dim);
            qwen35_attn_dq<<<dim3(len, heads), threads, dq_smem, stream>>>(
                train.q_rot.p, train.k_rot.p, train.v_buf.p, train.attn_raw.p,
                train.attn_lse.p, train.d_attn_raw.p, train.dq_rot.p, train.attn_d.p,
                len, heads, kv_heads, d, seg_ids_d);
            qwen35_attn_dkv<<<dim3(len, kv_heads), threads, dkv_smem, stream>>>(
                train.q_rot.p, train.k_rot.p, train.v_buf.p, train.attn_lse.p,
                train.attn_d.p, train.d_attn_raw.p, train.dk_rot.p, train.dv_buf.p,
                len, heads, kv_heads, d, seg_ids_d);
            qwen35_partial_rope_bwd<<<blocks(len * q_dim), threads, 0, stream>>>(
                train.dq_rot.p, train.dq_normed.p, rope.p, len, 0, heads, d, rotary_dim, positions_d);
            qwen35_partial_rope_bwd<<<blocks(len * kv_dim), threads, 0, stream>>>(
                train.dk_rot.p, train.dk_normed.p, rope.p, len, 0, kv_heads, d, rotary_dim, positions_d);
            check(cudaMemsetAsync(train.dq_split.p, 0, size_t(len) * q_dim * sizeof(float), stream));
            check(cudaMemsetAsync(train.dk_raw.p, 0, size_t(len) * kv_dim * sizeof(float), stream));
            if (use_qk_norm) {
                rms_head<true, float><<<blocks(len * heads * 32), threads, 0, stream>>>(
                    train.q_split.p, layer.q_norm.p, nullptr, train.dq_split.p, nullptr, train.dq_normed.p,
                    len * heads, d, eps);
                rms_head<true, float><<<blocks(len * kv_heads * 32), threads, 0, stream>>>(
                    train.k_raw.p, layer.k_norm.p, nullptr, train.dk_raw.p, nullptr, train.dk_normed.p,
                    len * kv_heads, d, eps);
            } else {
                check(cudaMemcpyAsync(train.dq_split.p, train.dq_normed.p,
                                      size_t(len) * q_dim * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(train.dk_raw.p, train.dk_normed.p,
                                      size_t(len) * kv_dim * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
            }
            if (gated_q_proj) {
                qwen35_split_q_gate_bwd<<<blocks(len * q_dim), threads, 0, stream>>>(
                    train.dq_split.p, train.dgate_attn.p, train.dq_raw.p, len, heads, d);
                linear_bwd(train.norm_in.p, train.dq_raw.p, len, layer.q_proj, layer.lora_q, train.d_norm_in.p);
            } else {
                linear_bwd(train.norm_in.p, train.dq_split.p, len, layer.q_proj, layer.lora_q, train.d_norm_in.p);
            }
            linear_bwd(train.norm_in.p, train.dk_raw.p, len, layer.k_proj, layer.lora_k, train.d_norm_in.p);
            linear_bwd(train.norm_in.p, train.dv_buf.p, len, layer.v_proj, layer.lora_v, train.d_norm_in.p);
        }
        rms<true, float><<<len, threads, 0, stream>>>(
            train.layer_in.p, layer.in_norm.p, nullptr, dx_out, nullptr, train.d_norm_in.p, h, eps);
    }

    void chunk_lm_head_fwd(const float* h_in, int c, float* logits_out) {
        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        const float one = 1.f;
        const float zero = 0.f;
        if (head_mat.codes.p) {
            expand_w16.reserve(head_mat.numel());
            if (head_mat.marlin) {
                nf4::expand_marlin<<<dim3(head_mat.cols >> 7, head_mat.rows >> 3), 32, 0, stream>>>(
                    reinterpret_cast<const uint4*>(head_mat.codes.p), head_mat.absmax.p,
                    reinterpret_cast<__nv_bfloat162*>(expand_w16.p), head_mat.rows, head_mat.cols);
            } else {
                nf4::expand<<<blocks(int(head_mat.numel() / 8)), threads, 0, stream>>>(
                    reinterpret_cast<const unsigned*>(head_mat.codes.p), head_mat.absmax.p,
                    reinterpret_cast<uint4*>(expand_w16.p), int(head_mat.numel() / 8));
            }
            tmp_in16.reserve(size_t(c) * head_mat.cols);
            qwen35_f32_to_bf16_copy<<<blocks(c * head_mat.cols), threads, 0, stream>>>(
                h_in, tmp_in16.p, c * head_mat.cols);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    head_mat.rows, c, head_mat.cols, &one,
                                    expand_w16.p, CUDA_R_16BF, head_mat.cols,
                                    tmp_in16.p, CUDA_R_16BF, head_mat.cols,
                                    &zero, logits_out, CUDA_R_32F, head_mat.rows,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_chunk_head_nf4", head_mat.rows, c, head_mat.cols);
        } else if (head_mat.low.p) {
            tmp_in16.reserve(size_t(c) * head_mat.cols);
            qwen35_f32_to_bf16_copy<<<blocks(c * head_mat.cols), threads, 0, stream>>>(
                h_in, tmp_in16.p, c * head_mat.cols);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    head_mat.rows, c, head_mat.cols, &one,
                                    head_mat.low.p, CUDA_R_16BF, head_mat.cols,
                                    tmp_in16.p, CUDA_R_16BF, head_mat.cols,
                                    &zero, logits_out, CUDA_R_32F, head_mat.rows,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_chunk_head_bf16", head_mat.rows, c, head_mat.cols);
        } else {
            check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                   head_mat.rows, c, head_mat.cols, &one,
                                   head_mat.f32.p, head_mat.cols, h_in, head_mat.cols,
                                   &zero, logits_out, head_mat.rows),
                       "qwen35_chunk_head_f32", head_mat.rows, c, head_mat.cols);
        }
    }

    void chunk_lm_head_bwd(const BF* dlogits16, const float* dlogits_f32, int c, float* d_h_out) {
        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        const float one = 1.f;
        const float zero = 0.f;
        if (head_mat.codes.p) {
            // expand_w16 already holds expanded head_mat from chunk_lm_head_fwd.
            check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    head_mat.cols, c, head_mat.rows, &one,
                                    expand_w16.p, CUDA_R_16BF, head_mat.cols,
                                    dlogits16, CUDA_R_16BF, head_mat.rows,
                                    &zero, d_h_out, CUDA_R_32F, head_mat.cols,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_chunk_head_bwd_nf4", head_mat.cols, c, head_mat.rows);
        } else if (head_mat.low.p) {
            check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    head_mat.cols, c, head_mat.rows, &one,
                                    head_mat.low.p, CUDA_R_16BF, head_mat.cols,
                                    dlogits16, CUDA_R_16BF, head_mat.rows,
                                    &zero, d_h_out, CUDA_R_32F, head_mat.cols,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_chunk_head_bwd_bf16", head_mat.cols, c, head_mat.rows);
        } else {
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_mat.cols, c, head_mat.rows, &one,
                                   head_mat.f32.p, head_mat.cols, dlogits_f32, head_mat.rows,
                                   &zero, d_h_out, head_mat.cols),
                       "qwen35_chunk_head_bwd_f32", head_mat.cols, c, head_mat.rows);
        }
    }

    void run_train_backbone_bwd(int len, const int* seg_ids_d = nullptr,
                                const int* positions_d = nullptr) {
        check(cudaMemsetAsync(train.dx.p, 0, size_t(len) * h * sizeof(float), stream));
        rms<true, float><<<len, threads, 0, stream>>>(
            train.x.p, final_norm.p, nullptr, train.dx.p, nullptr, train.d_final_h.p, h, eps);
        const size_t ckpt_stride = size_t(max_time) * h;
        for (int l = depth - 1; l >= 0; --l) {
            enter_host_layer(l, -1);
            if (train.layer_ckpt_f32.p) {
                check(cudaMemcpyAsync(train.layer_in.p, train.layer_ckpt_f32.p + size_t(l) * ckpt_stride,
                                      size_t(len) * h * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else {
                qwen35_bf16_to_f32_copy<<<blocks(len * h), threads, 0, stream>>>(
                    train.layer_ckpt.p + size_t(l) * ckpt_stride, train.layer_in.p, len * h);
            }
            train_layer_bwd(*layers[l], l, len, train.dx.p, train.d_layer_in.p, seg_ids_d, positions_d);
            std::swap(train.dx.p, train.d_layer_in.p);
        }
    }

    void optim_state(float* m_buf, float* v_buf, int count, int* step_ptr, int read) {
        require(optim_mode == 0, "8-bit AdamW state cannot be accessed as FP32 moment buffer");
        require(train.initialized && m_buf && v_buf && step_ptr && count == train.lora_count,
                "Invalid Qwen 3.5 optim_state arguments");
        if (read) {
            check(cudaMemcpyAsync(m_buf, train.lora_m.p, size_t(count) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(v_buf, train.lora_v.p, size_t(count) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(step_ptr, train.lora_step_dev.p, sizeof(int),
                                  cudaMemcpyDeviceToHost, stream));
        } else {
            check(cudaMemcpyAsync(train.lora_m.p, m_buf, size_t(count) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(train.lora_v.p, v_buf, size_t(count) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(train.lora_step_dev.p, step_ptr, sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
        }
        check(cudaStreamSynchronize(stream));
    }

    void train_sft_step_packed(const int* inputs, const int* labels,
                               const int* seg_ids, const int* positions, int len,
                               float grad_scale, bool do_backward,
                               float* out_loss, int* out_valid_tokens) {
        require(train.initialized, "Qwen 3.5 LoRA not initialized");
        require(inputs && labels && out_loss && out_valid_tokens && len > 0 && len <= max_time,
                "Invalid Qwen 3.5 train_sft_step arguments");
        ensure_train_buffers();
        int valid = 0;
        for (int i = 0; i < len; ++i) {
            require(inputs[i] >= 0 && inputs[i] < vocab, "Invalid input token id");
            if (labels[i] >= 0) {
                require(labels[i] < vocab, "Invalid label token id");
                ++valid;
            }
            if (positions) {
                require(positions[i] >= 0 && positions[i] < max_time, "Invalid packed position");
            }
        }
        *out_valid_tokens = valid;
        if (valid == 0) {
            *out_loss = 0.f;
            return;
        }
        const int* seg_ids_d = nullptr;
        const int* positions_d = nullptr;
        if (seg_ids) {
            check(cudaMemcpyAsync(train.seg_ids_dev.p, seg_ids, size_t(len) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            seg_ids_d = train.seg_ids_dev.p;
        }
        if (positions) {
            check(cudaMemcpyAsync(train.positions_dev.p, positions, size_t(len) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            positions_d = train.positions_dev.p;
        }
        const float inv_norm = do_backward ? (grad_scale / float(valid)) : 0.f;
        stage_train_inputs(ids_or_ptr(inputs), len);
        const size_t ckpt_stride = size_t(max_time) * h;
        for (int l = 0; l < depth; ++l) {
            enter_host_layer(l, +1);
            if (do_backward) {
                if (train.layer_ckpt_f32.p) {
                    check(cudaMemcpyAsync(train.layer_ckpt_f32.p + size_t(l) * ckpt_stride, train.x.p,
                                          size_t(len) * h * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                } else {
                    qwen35_f32_to_bf16_copy<<<blocks(len * h), threads, 0, stream>>>(
                        train.x.p, train.layer_ckpt.p + size_t(l) * ckpt_stride, len * h);
                }
            }
            train_layer_fwd(*layers[l], l, train.x.p, train.x.p, len, false, seg_ids_d, positions_d);
        }
        rms<false><<<len, threads, 0, stream>>>(
            train.x.p, final_norm.p, train.final_h.p, nullptr, nullptr, nullptr, h, eps);

        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        const bool fp32_head = !head_mat.codes.p && !head_mat.low.p;
        double loss_sum = 0.0;
        std::vector<float> host_loss(kLossChunk);
        for (int off = 0; off < len; off += kLossChunk) {
            int c = std::min(kLossChunk, len - off);
            check(cudaMemcpyAsync(train.chunk_labels_dev.p, labels + off, size_t(c) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            chunk_lm_head_fwd(train.final_h.p + size_t(off) * h, c, train.chunk_logits.p);
            qwen35_ce_loss_grad<<<c, threads, 0, stream>>>(
                train.chunk_logits.p, train.chunk_labels_dev.p, inv_norm, vocab,
                (do_backward && !fp32_head) ? train.chunk_dlogits16.p : nullptr,
                (do_backward && fp32_head) ? train.chunk_dlogits_f32.p : nullptr,
                train.chunk_loss.p);
            check(cudaMemcpyAsync(host_loss.data(), train.chunk_loss.p, size_t(c) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            if (do_backward) {
                chunk_lm_head_bwd(train.chunk_dlogits16.p, train.chunk_dlogits_f32.p, c,
                                  train.d_final_h.p + size_t(off) * h);
            }
            check(cudaStreamSynchronize(stream));
            for (int i = 0; i < c; ++i) {
                if (labels[off + i] >= 0) loss_sum += double(host_loss[i]);
            }
        }
        if (do_backward) {
            run_train_backbone_bwd(len, seg_ids_d, positions_d);
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        *out_loss = float(loss_sum / double(valid));
    }

    void train_sft_step(const int* inputs, const int* labels, int len,
                        float grad_scale, bool do_backward,
                        float* out_loss, int* out_valid_tokens) {
        train_sft_step_packed(inputs, labels, nullptr, nullptr, len,
                              grad_scale, do_backward, out_loss, out_valid_tokens);
    }

    static const int* ids_or_ptr(const int* ptr) { return ptr; }

    void token_logprobs(const int* inputs, const int* labels, int len, float* out_logprobs) {
        check_all_loaded();
        require(inputs && labels && out_logprobs && len > 0 && len <= max_time,
                "Invalid Qwen 3.5 token_logprobs arguments");
        ensure_train_buffers();
        for (int i = 0; i < len; ++i) {
            require(inputs[i] >= 0 && inputs[i] < vocab, "Invalid input token id");
            require(labels[i] < vocab, "Invalid label token id");
        }
        stage_train_inputs(inputs, len);
        for (int l = 0; l < depth; ++l) {
            enter_host_layer(l, +1);
            train_layer_fwd(*layers[l], l, train.x.p, train.x.p, len, false);
        }
        rms<false><<<len, threads, 0, stream>>>(
            train.x.p, final_norm.p, train.final_h.p, nullptr, nullptr, nullptr, h, eps);
        for (int off = 0; off < len; off += kLossChunk) {
            int c = std::min(kLossChunk, len - off);
            check(cudaMemcpyAsync(train.chunk_labels_dev.p, labels + off, size_t(c) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            chunk_lm_head_fwd(train.final_h.p + size_t(off) * h, c, train.chunk_logits.p);
            qwen35_chunk_token_logprobs<<<c, threads, 0, stream>>>(
                train.chunk_logits.p, train.chunk_labels_dev.p, vocab, train.chunk_logp.p);
            check(cudaMemcpyAsync(out_logprobs + off, train.chunk_logp.p, size_t(c) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }

    void train_grpo_seq_v2(const int* inputs, const int* labels,
                           const float* ref_logp, const float* old_logp, int len,
                           float advantage, float clip_eps_low, float clip_eps_high,
                           int loss_mode, int is_sequence, float seq_log_ratio,
                           float beta, float inv_norm,
                           float* out_loss, float* out_kl, float* out_clipped) {
        require(train.initialized, "Qwen 3.5 LoRA not initialized");
        require(inputs && labels && len > 0 && len <= max_time,
                "Invalid Qwen 3.5 train_grpo_seq arguments");
        ensure_train_buffers();
        int valid = 0;
        for (int i = 0; i < len; ++i) {
            require(inputs[i] >= 0 && inputs[i] < vocab, "Invalid input token id");
            if (labels[i] >= 0) {
                require(labels[i] < vocab, "Invalid label token id");
                ++valid;
            }
        }
        if (valid == 0) {
            if (out_loss) *out_loss = 0.f;
            if (out_kl) *out_kl = 0.f;
            if (out_clipped) *out_clipped = 0.f;
            return;
        }
        stage_train_inputs(inputs, len);
        const size_t ckpt_stride = size_t(max_time) * h;
        for (int l = 0; l < depth; ++l) {
            enter_host_layer(l, +1);
            if (train.layer_ckpt_f32.p) {
                check(cudaMemcpyAsync(train.layer_ckpt_f32.p + size_t(l) * ckpt_stride, train.x.p,
                                      size_t(len) * h * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else {
                qwen35_f32_to_bf16_copy<<<blocks(len * h), threads, 0, stream>>>(
                    train.x.p, train.layer_ckpt.p + size_t(l) * ckpt_stride, len * h);
            }
            train_layer_fwd(*layers[l], l, train.x.p, train.x.p, len, false);
        }
        rms<false><<<len, threads, 0, stream>>>(
            train.x.p, final_norm.p, train.final_h.p, nullptr, nullptr, nullptr, h, eps);

        const Q35Matrix& head_mat = tied ? embed_weight : head_weight;
        const bool fp32_head = !head_mat.codes.p && !head_mat.low.p;
        double loss_sum = 0.0, kl_sum = 0.0, clip_sum = 0.0;
        std::vector<float> host_loss(kLossChunk), host_kl(kLossChunk), host_clip(kLossChunk);
        for (int off = 0; off < len; off += kLossChunk) {
            int c = std::min(kLossChunk, len - off);
            check(cudaMemcpyAsync(train.chunk_labels_dev.p, labels + off, size_t(c) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
            const float* ref_ptr = nullptr;
            const float* old_ptr = nullptr;
            if (ref_logp) {
                check(cudaMemcpyAsync(train.chunk_ref_logp.p, ref_logp + off, size_t(c) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                ref_ptr = train.chunk_ref_logp.p;
            }
            if (old_logp) {
                check(cudaMemcpyAsync(train.chunk_old_logp.p, old_logp + off, size_t(c) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                old_ptr = train.chunk_old_logp.p;
            }
            chunk_lm_head_fwd(train.final_h.p + size_t(off) * h, c, train.chunk_logits.p);
            grpo_loss_grad<<<c, threads, 0, stream>>>(
                train.chunk_logits.p, train.chunk_labels_dev.p, ref_ptr, old_ptr,
                advantage, clip_eps_low, clip_eps_high, loss_mode, is_sequence, seq_log_ratio,
                beta, inv_norm, vocab,
                fp32_head ? train.chunk_dlogits_f32.p : nullptr,
                fp32_head ? nullptr : train.chunk_dlogits16.p,
                train.chunk_loss.p, train.chunk_kl.p, train.chunk_clipped.p);
            check(cudaMemcpyAsync(host_loss.data(), train.chunk_loss.p, size_t(c) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(host_kl.data(), train.chunk_kl.p, size_t(c) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(host_clip.data(), train.chunk_clipped.p, size_t(c) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            chunk_lm_head_bwd(train.chunk_dlogits16.p, train.chunk_dlogits_f32.p, c,
                              train.d_final_h.p + size_t(off) * h);
            check(cudaStreamSynchronize(stream));
            for (int i = 0; i < c; ++i) {
                if (labels[off + i] >= 0) {
                    loss_sum += double(host_loss[i]);
                    kl_sum += double(host_kl[i]);
                    clip_sum += double(host_clip[i]);
                }
            }
        }
        run_train_backbone_bwd(len);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        if (out_loss) *out_loss = float(loss_sum / double(valid));
        if (out_kl) *out_kl = float(kl_sum / double(valid));
        if (out_clipped) *out_clipped = float(clip_sum / double(valid));
    }

    void optimizer_step(float lr, float wd, float clip, float* out_grad_norm) {
        require(train.initialized && train.lora_count > 0, "Qwen 3.5 LoRA not initialized");
        require(std::isfinite(lr) && lr > 0.f && std::isfinite(wd) && wd >= 0.f &&
                std::isfinite(clip) && clip >= 0.f, "Invalid Qwen 3.5 optimizer arguments");
        float norm = 0.f;
        check_blas(cublasSnrm2(blas, train.lora_count, train.lora_grads.p, 1, &norm),
                   "qwen35_grad_norm", train.lora_count, 1, 1);
        require(std::isfinite(norm), "Nonfinite Qwen 3.5 gradient norm");
        if (clip > 0.f && norm > clip) {
            const float factor = clip / norm;
            check_blas(cublasSscal(blas, train.lora_count, &factor, train.lora_grads.p, 1),
                       "qwen35_grad_clip", train.lora_count, 1, 1);
        }
        if (out_grad_norm) *out_grad_norm = norm;
        group_step<<<1, 1, 0, stream>>>(train.lora_step_dev.p, train.lora_scale_buf.p, lr);
        if (optim_mode == 1) {
            const int num_blocks = (train.lora_count + 255) / 256;
            adamw_8bit<<<num_blocks, 256, 0, stream>>>(
                train.lora_params.p, train.lora_grads.p,
                train.lora_m8.p, train.lora_v8.p,
                train.lora_m8_scale.p, train.lora_v8_scale.p,
                0, train.lora_count, train.lora_scale_buf.p, lr, wd);
        } else {
            adamw<<<blocks(train.lora_count), threads, 0, stream>>>(
                train.lora_params.p, train.lora_grads.p, train.lora_m.p, train.lora_v.p,
                0, train.lora_count, train.lora_scale_buf.p, lr, wd);
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }
};
