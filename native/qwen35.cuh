// SPDX-License-Identifier: MIT
// Native Qwen 3.5 Dense hybrid inference engine (Gated DeltaNet + partial-RoPE gated full attention).
#pragma once

struct Q35Matrix {
    int rows = 0;
    int cols = 0;
    bool loaded = false;
    bool marlin = false;
    Buffer<unsigned char> codes;
    Buffer<BF> absmax;
    Buffer<BF> low;
    Buffer<float> f32;

    size_t numel() const { return size_t(rows) * size_t(cols); }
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
                                    const int* pos_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * heads * d;
    if (i >= total) return;
    int j = i % d;
    if (j >= rotary_dim) {
        out[i] = in[i];
        return;
    }
    int row = i / (heads * d);
    int pos = (pos_dev ? *pos_dev : base_pos) + row;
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

// Multi-warp online-softmax causal GQA attention fused with sigmoid output gate.
// Supports arbitrary head_dim (including 256) with 256 threads (8 warps).
template<class T>
__global__ void qwen35_kv_attention_gated(const float* q, const T* k_cache, const T* v_cache,
                                          const float* gate, float* out,
                                          int base_pos, int max_time, int heads, int kv_heads, int d,
                                          const int* pos_dev) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int cur_pos = (pos_dev ? *pos_dev : base_pos) + q_row;
    const int end = cur_pos + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q + (size_t(q_row) * heads + head) * d;
    const float* g_ptr = gate + (size_t(q_row) * heads + head) * d;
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
        float global_sum = 0.f;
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
                float gate_val = g_ptr[col];
                float sig = 1.f / (1.f + expf(-gate_val));
                out_ptr[col] = total * inv_sum * sig;
            }
        }
    }
}

// Causal depthwise conv1d (kernel_size=4) + SiLU reading/updating conv_state [conv_dim, 3].
// When state_snap is non-null, writes post-token-t state for t in [0, m - 2] into snapshot slots.
__global__ void qwen35_causal_conv1d_silu(const float* in, const float* weight, float* state,
                                          float* out, int m, int conv_dim,
                                          float* state_snap = nullptr, size_t snap_stride = 0) {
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
        size_t offset = size_t(t) * conv_dim + ch;
        float cur = in[offset];
        float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        float sig = 1.f / (1.f + expf(-conv));
        out[offset] = conv * sig;
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (state_snap && t < m - 1) {
            float* snap = state_snap + size_t(t) * snap_stride + size_t(ch) * 3;
            snap[0] = s0;
            snap[1] = s1;
            snap[2] = s2;
        }
    }
    state[size_t(ch) * 3 + 0] = s0;
    state[size_t(ch) * 3 + 1] = s1;
    state[size_t(ch) * 3 + 2] = s2;
}

// Exact FP32 recurrent gated delta rule matching torch_recurrent_gated_delta_rule.
// Grid: (num_v_heads), Block: (head_v_dim) (128 threads for Qwen 3.5).
// State layout: [num_v_heads, head_k_dim, head_v_dim] so threads along j coalesce reads/writes.
// When state_snap is non-null, writes post-token-t state for t in [0, m - 2] into snapshot slots.
__global__ void qwen35_gated_delta_net(const float* qkv_act, const float* a_in, const float* b_in,
                                       const float* a_log, const float* dt_bias, float* state,
                                       float* out, int m, int num_k_heads, int num_v_heads,
                                       int head_k_dim, int head_v_dim,
                                       float* state_snap = nullptr, size_t snap_stride = 0) {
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
    float* state_h = state + size_t(hv) * size_t(head_k_dim) * size_t(head_v_dim) + j;

    for (int t = 0; t < m; ++t) {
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
        const size_t snap_base = size_t(hv) * size_t(head_k_dim) * size_t(head_v_dim) + j;
        for (int i = 0; i < head_k_dim; ++i) {
            float sval = fmaf(s_k[i], delta, state_h[size_t(i) * head_v_dim]);
            state_h[size_t(i) * head_v_dim] = sval;
            if (state_snap && t < m - 1) {
                state_snap[size_t(t) * snap_stride + snap_base + size_t(i) * head_v_dim] = sval;
            }
            acc = fmaf(sval, s_q[i], acc);
        }
        out[(size_t(t) * num_v_heads + hv) * head_v_dim + j] = acc;
        __syncthreads();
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

struct Qwen35Engine {
    static constexpr int kPrefillChunk = 64;
    static constexpr int kMaxMtpDraft = 4;
    static constexpr int kMaxMtpVerify = kMaxMtpDraft + 1;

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
    bool tied = false;
    bool use_nf4 = false;
    bool quantize_lm_head = false;
    bool host_embeddings = false;
    float eps = 1e-6f;
    int kv_len = 0;
    bool decode_graph_enabled = true;
    bool decode_warmed = false;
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
        Buffer<float> q_norm, k_norm;
        bool q_norm_loaded = false;
        bool k_norm_loaded = false;
        Buffer<BF> kv_k16, kv_v16;
        Buffer<float> kv_k32, kv_v32;

        // Linear attention (Gated DeltaNet)
        Q35Matrix in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj;
        Buffer<float> conv_w, a_log, dt_bias, lin_norm;
        bool conv_w_loaded = false;
        bool a_log_loaded = false;
        bool dt_bias_loaded = false;
        bool lin_norm_loaded = false;

        // SwiGLU MLP
        Q35Matrix gate_proj, up_proj, down_proj;
    };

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

    ~Qwen35Engine() {
        invalidate_decode_graph();
        if (logits_host) cudaFreeHost(logits_host);
        if (embed_stage_host_bf16) cudaFreeHost(embed_stage_host_bf16);
        if (embed_stage_host_f32) cudaFreeHost(embed_stage_host_f32);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    void invalidate_decode_graph() {
        if (decode_graph) {
            cudaGraphExecDestroy(decode_graph);
            decode_graph = nullptr;
        }
        decode_warmed = false;
    }

    static bool can_nf4(int rows, int cols) {
        return (rows % 8) == 0 && (cols % 128) == 0;
    }

    void alloc_matrix(Q35Matrix& mat, int rows, int cols, bool want_nf4) {
        mat.rows = rows;
        mat.cols = cols;
        size_t n = size_t(rows) * size_t(cols);
        if (want_nf4 && can_nf4(rows, cols)) {
            mat.codes.reserve(n / 2);
            mat.absmax.reserve(n / 64);
        } else if (use_nf4) {
            mat.low.reserve(n);
        } else {
            mat.f32.reserve(n);
        }
    }

    void init(const int* shape, const int* layer_is_linear, const float* rotary, float eps_val,
              int use_nf4_flag, int quant_head_flag, int host_emb_flag) {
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

        require(max_time >= 16 && depth >= 1 && d > 0 && d <= 256 && (d % 32) == 0,
                "Unsupported Qwen 3.5 dimensions");
        require(rotary_dim > 0 && rotary_dim <= d && (rotary_dim % 2) == 0,
                "Unsupported Qwen 3.5 rotary_dim");
        require(conv_k == 4 && lin_vd > 0 && lin_vd <= 256 && (lin_vd % 32) == 0 &&
                (lin_v_heads % lin_k_heads) == 0,
                "Unsupported Qwen 3.5 Gated DeltaNet dimensions");
        require(!host_embeddings || !tied, "host_embeddings requires untied lm_head for Qwen 3.5");

        const char* no_graph = std::getenv("SWAGE_NO_DECODE_GRAPH");
        decode_graph_enabled = !(no_graph && no_graph[0] == '1');

        check(cudaStreamCreate(&stream));
        check_blas(cublasCreate(&blas), "qwen35_cublas_create", 0, 0, 0);
        check_blas(cublasSetStream(blas, stream), "qwen35_cublas_stream", 0, 0, 0);

        if (host_embeddings) {
            if (use_nf4) {
                host_embed_bf16.resize(size_t(vocab) * h);
                host_embed_is_bf16 = true;
                check(cudaMallocHost(&embed_stage_host_bf16, size_t(kPrefillChunk) * h * sizeof(BF)));
                embed_stage_dev.reserve(size_t(kPrefillChunk) * h);
            } else {
                host_embed_f32.resize(size_t(vocab) * h);
                host_embed_is_bf16 = false;
                check(cudaMallocHost(&embed_stage_host_f32, size_t(kPrefillChunk) * h * sizeof(float)));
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
        for (int l = 0; l < depth; ++l) {
            auto layer = std::make_unique<Layer>();
            layer->is_linear = layer_is_linear[l] != 0;
            layer->in_norm.reserve(h);
            layer->post_norm.reserve(h);
            if (layer->is_linear) {
                layer->linear_idx = num_linear++;
                alloc_matrix(layer->in_proj_qkv, conv_dim, h, use_nf4);
                alloc_matrix(layer->in_proj_z, lin_val_dim, h, use_nf4);
                // Keep tiny gate projections dense for stability and alignment.
                alloc_matrix(layer->in_proj_b, lin_v_heads, h, false);
                alloc_matrix(layer->in_proj_a, lin_v_heads, h, false);
                alloc_matrix(layer->out_proj, h, lin_val_dim, use_nf4);
                layer->conv_w.reserve(size_t(conv_dim) * 4);
                layer->a_log.reserve(lin_v_heads);
                layer->dt_bias.reserve(lin_v_heads);
                layer->lin_norm.reserve(lin_vd);
            } else {
                alloc_matrix(layer->q_proj, 2 * q_dim, h, use_nf4);
                alloc_matrix(layer->k_proj, kv_dim, h, use_nf4);
                alloc_matrix(layer->v_proj, kv_dim, h, use_nf4);
                alloc_matrix(layer->o_proj, h, q_dim, use_nf4);
                layer->q_norm.reserve(d);
                layer->k_norm.reserve(d);
                size_t kv_elems = size_t(kv_heads) * max_time * d;
                if (use_nf4) {
                    layer->kv_k16.reserve(kv_elems);
                    layer->kv_v16.reserve(kv_elems);
                } else {
                    layer->kv_k32.reserve(kv_elems);
                    layer->kv_v32.reserve(kv_elems);
                }
            }
            alloc_matrix(layer->gate_proj, ff, h, use_nf4);
            alloc_matrix(layer->up_proj, ff, h, use_nf4);
            alloc_matrix(layer->down_proj, h, ff, use_nf4);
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
        token_ids_dev.reserve(kPrefillChunk);
        pos_dev.reserve(1);

        int cap_m = kPrefillChunk;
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
        if (use_nf4) {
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
        const size_t strip_bytes = size_t(4) * mat.cols;
        const size_t num_row_tiles = size_t(mat.rows >> 3);
        const size_t max_strips = std::min(num_row_tiles, (cap * sizeof(BF)) / strip_bytes);
        if (max_strips == 0) return;
        for (size_t rt_start = 0; rt_start < num_row_tiles; rt_start += max_strips) {
            const size_t rt_count = std::min(max_strips, num_row_tiles - rt_start);
            nf4::repack_to_marlin<<<dim3(mat.cols >> 7, int(rt_count)), 32, 0, stream>>>(
                mat.codes.p, reinterpret_cast<uint4*>(stage.p),
                int(rt_start), int(rt_count), mat.cols);
            check(cudaMemcpyAsync(mat.codes.p + rt_start * strip_bytes, stage.p,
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
        if (mat.codes.p) {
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
                    mat.codes.p + done / 2, mat.absmax.p + done / 64,
                    int(step / 2), invalid_flag.p);
            }
            int invalid = 0;
            check(cudaMemcpyAsync(&invalid, invalid_flag.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            require(!invalid, "Nonfinite Qwen 3.5 weight");
            if (allow_marlin) {
                repack_matrix_to_marlin(mat, stage, cap);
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
            upload_f32_vec(final_norm, final_norm_loaded, data, count, elem_bytes, true);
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
            upload_f32_vec(layer.in_norm, layer.in_norm_loaded, data, count, elem_bytes, true);
        } else if (sub == "post_attention_layernorm.weight") {
            upload_f32_vec(layer.post_norm, layer.post_norm_loaded, data, count, elem_bytes, true);
        } else if (sub == "mlp.gate_proj.weight") {
            upload_matrix(layer.gate_proj, data, count, elem_bytes);
        } else if (sub == "mlp.up_proj.weight") {
            upload_matrix(layer.up_proj, data, count, elem_bytes);
        } else if (sub == "mlp.down_proj.weight") {
            upload_matrix(layer.down_proj, data, count, elem_bytes);
        } else if (!layer.is_linear) {
            if (sub == "self_attn.q_proj.weight") upload_matrix(layer.q_proj, data, count, elem_bytes);
            else if (sub == "self_attn.k_proj.weight") upload_matrix(layer.k_proj, data, count, elem_bytes);
            else if (sub == "self_attn.v_proj.weight") upload_matrix(layer.v_proj, data, count, elem_bytes);
            else if (sub == "self_attn.o_proj.weight") upload_matrix(layer.o_proj, data, count, elem_bytes);
            else if (sub == "self_attn.q_norm.weight") upload_f32_vec(layer.q_norm, layer.q_norm_loaded, data, count, elem_bytes, true);
            else if (sub == "self_attn.k_norm.weight") upload_f32_vec(layer.k_norm, layer.k_norm_loaded, data, count, elem_bytes, true);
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

    void check_all_loaded() const {
        require(host_embeddings ? host_embed_loaded : embed_weight.loaded, "Missing Qwen 3.5 embed_tokens");
        require(tied || head_weight.loaded, "Missing Qwen 3.5 lm_head");
        require(final_norm_loaded, "Missing Qwen 3.5 final norm");
        for (int l = 0; l < depth; ++l) {
            const auto& layer = *layers[l];
            require(layer.in_norm_loaded && layer.post_norm_loaded, "Missing Qwen 3.5 layer norm");
            require(layer.gate_proj.loaded && layer.up_proj.loaded && layer.down_proj.loaded,
                    "Missing Qwen 3.5 MLP weight");
            if (layer.is_linear) {
                require(layer.in_proj_qkv.loaded && layer.in_proj_z.loaded && layer.in_proj_b.loaded &&
                        layer.in_proj_a.loaded && layer.out_proj.loaded && layer.conv_w_loaded &&
                        layer.a_log_loaded && layer.dt_bias_loaded && layer.lin_norm_loaded,
                        "Missing Qwen 3.5 linear_attn weight");
            } else {
                require(layer.q_proj.loaded && layer.k_proj.loaded && layer.v_proj.loaded &&
                        layer.o_proj.loaded && layer.q_norm_loaded && layer.k_norm_loaded,
                        "Missing Qwen 3.5 self_attn weight");
            }
        }
    }

    void linear(const float* in, int m, const Q35Matrix& mat, float* out) {
        const float one = 1.f;
        const float zero = 0.f;
        if (mat.codes.p) {
            if (mat.marlin && m == 1) {
                nf4::gemv_marlin<<<((mat.rows >> 3) + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint4*>(mat.codes.p), mat.absmax.p, in, out, mat.rows, mat.cols);
            } else if (mat.marlin && m >= 2 && m <= Decoder::kMaxVerifyTokens) {
                nf4::launch_gemm_marlin(
                    reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p, in, out, m, mat.rows, mat.cols,
                    stream, split_buf.p, split_buf.capacity);
            } else if (!mat.marlin && m == 1 && (mat.cols % 64) == 0) {
                const unsigned* packed = reinterpret_cast<const unsigned*>(mat.codes.p);
                if (mat.rows > 1024) {
                    nf4::gemv<8, true><<<(mat.rows + 31) / 32, 128, 0, stream>>>(
                        packed, mat.absmax.p, in, out, mat.rows, mat.cols);
                } else {
                    nf4::gemv<4, false><<<(mat.rows + 15) / 16, 128, 0, stream>>>(
                        packed, mat.absmax.p, in, out, mat.rows, mat.cols);
                }
            } else if (!mat.marlin && m >= 2 && m <= Decoder::kMaxVerifyTokens && (mat.cols % 64) == 0) {
                nf4::launch_gemm_small_m(
                    reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p,
                    in, out, m, mat.rows, mat.cols, stream);
            } else {
                expand_w16.reserve(mat.numel());
                if (mat.marlin) {
                    nf4::expand_marlin<<<dim3(mat.cols >> 7, mat.rows >> 3), 32, 0, stream>>>(
                        reinterpret_cast<const uint4*>(mat.codes.p), mat.absmax.p,
                        reinterpret_cast<__nv_bfloat162*>(expand_w16.p), mat.rows, mat.cols);
                } else {
                    nf4::expand<<<blocks(int(mat.numel() / 8)), threads, 0, stream>>>(
                        reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p,
                        reinterpret_cast<uint4*>(expand_w16.p), int(mat.numel() / 8));
                }
                qwen35_f32_to_bf16_copy<<<blocks(m * mat.cols), threads, 0, stream>>>(
                    in, tmp_in16.p, m * mat.cols);
                check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        mat.rows, m, mat.cols, &one,
                                        expand_w16.p, CUDA_R_16BF, mat.cols,
                                        tmp_in16.p, CUDA_R_16BF, mat.cols,
                                        &zero, out, CUDA_R_32F, mat.rows,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                           "qwen35_nf4_cublas", mat.rows, m, mat.cols);
            }
        } else if (mat.low.p) {
            qwen35_f32_to_bf16_copy<<<blocks(m * mat.cols), threads, 0, stream>>>(
                in, tmp_in16.p, m * mat.cols);
            check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    mat.rows, m, mat.cols, &one,
                                    mat.low.p, CUDA_R_16BF, mat.cols,
                                    tmp_in16.p, CUDA_R_16BF, mat.cols,
                                    &zero, out, CUDA_R_32F, mat.rows,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "qwen35_bf16_cublas", mat.rows, m, mat.cols);
        } else {
            check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                   mat.rows, m, mat.cols, &one,
                                   mat.f32.p, mat.cols, in, mat.cols,
                                   &zero, out, mat.rows),
                       "qwen35_f32_cublas", mat.rows, m, mat.cols);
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

    void run_mlp_block(Layer& layer, float* x_ptr, int m) {
        rms<false><<<m, threads, 0, stream>>>(
            x_ptr, layer.post_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
        linear(norm_buf.p, m, layer.gate_proj, mlp_gate.p);
        linear(norm_buf.p, m, layer.up_proj, mlp_up.p);
        swiglu<false><<<blocks(m * ff), threads, 0, stream>>>(
            mlp_gate.p, mlp_up.p, mlp_act.p, nullptr, nullptr, nullptr, m * ff);
        linear(mlp_act.p, m, layer.down_proj, delta_buf.p);
        qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x_ptr, delta_buf.p, m * h);
    }

    void run_full_attn_layer(Layer& layer, float* x_ptr, int m, int base_pos, const int* pdev) {
        const size_t attn_smem = size_t(16 + 8 * d) * sizeof(float);
        rms<false><<<m, threads, 0, stream>>>(
            x_ptr, layer.in_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
        linear(norm_buf.p, m, layer.q_proj, q_raw.p);
        qwen35_split_q_gate<<<blocks(m * q_dim), threads, 0, stream>>>(
            q_raw.p, q_buf.p, gate_attn.p, m, heads, d);
        rms_head<false><<<m * heads, 32, 0, stream>>>(
            q_buf.p, layer.q_norm.p, q_buf.p, nullptr, nullptr, nullptr, m * heads, d, eps);
        qwen35_partial_rope<<<blocks(m * q_dim), threads, 0, stream>>>(
            q_buf.p, q_rot.p, rope.p, m, base_pos, heads, d, rotary_dim, pdev);
        linear(norm_buf.p, m, layer.k_proj, k_buf.p);
        rms_head<false><<<m * kv_heads, 32, 0, stream>>>(
            k_buf.p, layer.k_norm.p, k_buf.p, nullptr, nullptr, nullptr, m * kv_heads, d, eps);
        qwen35_partial_rope<<<blocks(m * kv_dim), threads, 0, stream>>>(
            k_buf.p, k_rot.p, rope.p, m, base_pos, kv_heads, d, rotary_dim, pdev);
        linear(norm_buf.p, m, layer.v_proj, v_buf.p);
        if (use_nf4) {
            qwen35_kv_write<BF><<<blocks(m * kv_dim), threads, 0, stream>>>(
                k_rot.p, v_buf.p, layer.kv_k16.p, layer.kv_v16.p,
                m, base_pos, max_time, kv_heads, d, pdev);
            qwen35_kv_attention_gated<BF><<<dim3(m, heads), threads, attn_smem, stream>>>(
                q_rot.p, layer.kv_k16.p, layer.kv_v16.p, gate_attn.p, attn_out.p,
                base_pos, max_time, heads, kv_heads, d, pdev);
        } else {
            qwen35_kv_write<float><<<blocks(m * kv_dim), threads, 0, stream>>>(
                k_rot.p, v_buf.p, layer.kv_k32.p, layer.kv_v32.p,
                m, base_pos, max_time, kv_heads, d, pdev);
            qwen35_kv_attention_gated<float><<<dim3(m, heads), threads, attn_smem, stream>>>(
                q_rot.p, layer.kv_k32.p, layer.kv_v32.p, gate_attn.p, attn_out.p,
                base_pos, max_time, heads, kv_heads, d, pdev);
        }
        linear(attn_out.p, m, layer.o_proj, delta_buf.p);
        qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x_ptr, delta_buf.p, m * h);
        run_mlp_block(layer, x_ptr, m);
    }

    void launch_compute(int m, int base_pos, const int* pdev, bool emit_last_logits,
                        bool save_snaps = false) {
        const size_t ssm_smem = size_t(2 * lin_kd + 16) * sizeof(float);
        float* conv_snap_base = (save_snaps && num_linear > 0) ? mtp.all_conv_snap.p : nullptr;
        float* ssm_snap_base = (save_snaps && num_linear > 0) ? mtp.all_ssm_snap.p : nullptr;
        const size_t conv_snap_stride = all_conv_state.capacity;
        const size_t ssm_snap_stride = all_ssm_state.capacity;
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            if (layer.is_linear) {
                rms<false><<<m, threads, 0, stream>>>(
                    x.p, layer.in_norm.p, norm_buf.p, nullptr, nullptr, nullptr, h, eps);
                linear(norm_buf.p, m, layer.in_proj_qkv, lin_qkv.p);
                linear(norm_buf.p, m, layer.in_proj_z, lin_z.p);
                linear(norm_buf.p, m, layer.in_proj_a, lin_a.p);
                linear(norm_buf.p, m, layer.in_proj_b, lin_b.p);
                float* conv_state = layer_conv_state(layer.linear_idx);
                float* ssm_state = layer_ssm_state(layer.linear_idx);
                float* c_snap = conv_snap_base ? (conv_snap_base + size_t(layer.linear_idx) * conv_layer_elems) : nullptr;
                float* s_snap = ssm_snap_base ? (ssm_snap_base + size_t(layer.linear_idx) * ssm_layer_elems) : nullptr;
                qwen35_causal_conv1d_silu<<<blocks(conv_dim), threads, 0, stream>>>(
                    lin_qkv.p, layer.conv_w.p, conv_state, lin_qkv_act.p, m, conv_dim,
                    c_snap, conv_snap_stride);
                qwen35_gated_delta_net<<<lin_v_heads, lin_vd, ssm_smem, stream>>>(
                    lin_qkv_act.p, lin_a.p, lin_b.p, layer.a_log.p, layer.dt_bias.p,
                    ssm_state, lin_out.p, m, lin_k_heads, lin_v_heads, lin_kd, lin_vd,
                    s_snap, ssm_snap_stride);
                qwen35_rms_norm_gated<<<dim3(m, lin_v_heads), lin_vd, 0, stream>>>(
                    lin_out.p, lin_z.p, layer.lin_norm.p, lin_norm_out.p, lin_v_heads, lin_vd, eps);
                linear(lin_norm_out.p, m, layer.out_proj, delta_buf.p);
                qwen35_add_inplace<<<blocks(m * h), threads, 0, stream>>>(x.p, delta_buf.p, m * h);
                run_mlp_block(layer, x.p, m);
            } else {
                run_full_attn_layer(layer, x.p, m, base_pos, pdev);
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
        run_full_attn_layer(mtp.layer, mtp.mtp_x.p, m, base_pos, nullptr);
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
        for (int pos = 0; pos < count; pos += kPrefillChunk) {
            int m = std::min(kPrefillChunk, count - pos);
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
};
