// SPDX-License-Identifier: MIT
// Native DFlash block-diffusion speculative draft engine and LoRA trainer.
#pragma once

struct DFlashMatrix {
    int rows = 0;
    int cols = 0;
    bool loaded = false;
    bool marlin = false;
    Buffer<unsigned char> codes;
    Buffer<BF> absmax;
    Buffer<BF> low;
    Buffer<float> f32;

    float* lora_a = nullptr;
    float* lora_b = nullptr;
    float* lora_da = nullptr;
    float* lora_db = nullptr;
    bool has_lora = false;

    size_t numel() const { return size_t(rows) * size_t(cols); }
};

template<bool Back>
__global__ void dflash_rope_pos(const float* in, float* out, const float* rope,
                                const int* pos_ids, int n_rows, int heads, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * heads * d;
    if (i >= total) return;
    int j = i % d;
    int row = i / (heads * d);
    int pos = pos_ids[row];
    int half_d = d >> 1;
    int shift = j < half_d ? half_d : -half_d;
    int j_half = j < half_d ? j : j - half_d;
    float c = rope[pos * d + j_half];
    float s = rope[pos * d + j_half + half_d] * (shift > 0 ? -1.f : 1.f);
    out[i] = Back ? (c * in[i] - s * in[i + shift]) : (c * in[i] + s * in[i + shift]);
}

__global__ void dflash_ctx_k_unpack_bwd(const float* dk_cache, float* dk_norm_flat,
                                        const float* rope, int L, int kv, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * kv * d;
    if (i >= total) return;
    int j = i % d;
    int head = (i / d) % kv;
    int t = i / (kv * d);
    int half_d = d >> 1;
    int shift = j < half_d ? half_d : -half_d;
    int j_half = j < half_d ? j : j - half_d;
    float c = rope[t * d + j_half];
    float s = rope[t * d + j_half + half_d] * (shift > 0 ? -1.f : 1.f);
    size_t src = (size_t(head) * L + t) * d;
    dk_norm_flat[i] = c * dk_cache[src + j] - s * dk_cache[src + j + shift];
}

__global__ void dflash_ctx_v_unpack_bwd(const float* dv_cache, float* dv_flat,
                                        int L, int kv, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * kv * d;
    if (i >= total) return;
    int j = i % d;
    int head = (i / d) % kv;
    int t = i / (kv * d);
    dv_flat[i] = dv_cache[(size_t(head) * L + t) * d + j];
}

// Block-diffusion training attention forward.
// Query m*B + s attends to k_ctx[:, 0..anchors[m]-1, :] and k_noise[m*B..m*B+B-1, :, :].
// Grid: (M * B, heads), Block: 256 (8 warps), smem: (16 + 8 * d) floats.
__global__ void dflash_train_attn_fwd(const float* q_rot, const float* k_ctx, const float* v_ctx,
                                      const float* k_noise, const float* v_noise,
                                      const int* anchors, float* out, float* lse,
                                      int M, int B, int L, int heads, int kv, int d) {
    extern __shared__ float smem[];
    float* s_max = smem;
    float* s_sum = smem + 8;
    float* s_acc = smem + 16;

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int m = q_row / B;
    if (m >= M) return;
    const int anchor = anchors[m];
    const int kv_head = head / (heads / kv);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));

    const float* q_ptr = q_rot + (size_t(q_row) * heads + head) * d;
    const float* kc_base = k_ctx + size_t(kv_head) * L * d;
    const float* vc_base = v_ctx + size_t(kv_head) * L * d;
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

    for (int key = warp; key < anchor; key += 8) {
        const float* k_row = kc_base + size_t(key) * d;
        float dot = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dot += q_reg[e] * k_row[col];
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
        const float* v_row = vc_base + size_t(key) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) acc[e] = acc[e] * rescale + weight * v_row[col];
        }
    }

    for (int bk = warp; bk < B; bk += 8) {
        const int kn_row = m * B + bk;
        const float* k_row = k_noise + (size_t(kn_row) * kv + kv_head) * d;
        float dot = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) dot += q_reg[e] * k_row[col];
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
        const float* v_row = v_noise + (size_t(kn_row) * kv + kv_head) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) acc[e] = acc[e] * rescale + weight * v_row[col];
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
        if (!lane) lse[size_t(q_row) * heads + head] = global_max + logf(global_sum);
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

// Block-diffusion training attention backward.
// Grid: (M * B, heads), Block: 256 (8 warps), smem: (8 * d) floats.
__global__ void dflash_train_attn_bwd(const float* q_rot, const float* k_ctx, const float* v_ctx,
                                      const float* k_noise, const float* v_noise,
                                      const float* out, const float* dout, const float* lse,
                                      const int* anchors,
                                      float* dq_rot, float* dk_ctx, float* dv_ctx,
                                      float* dk_noise, float* dv_noise,
                                      int M, int B, int L, int heads, int kv, int d) {
    extern __shared__ float s_dq[];

    const int q_row = blockIdx.x;
    const int head = blockIdx.y;
    const int m = q_row / B;
    if (m >= M) return;
    const int anchor = anchors[m];
    const int kv_head = head / (heads / kv);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(float(d));

    const size_t q_off = (size_t(q_row) * heads + head) * d;
    const float lse_val = lse[size_t(q_row) * heads + head];
    const float* kc_base = k_ctx + size_t(kv_head) * L * d;
    const float* vc_base = v_ctx + size_t(kv_head) * L * d;
    float* dkc_base = dk_ctx + size_t(kv_head) * L * d;
    float* dvc_base = dv_ctx + size_t(kv_head) * L * d;

    const int elems = (d + 31) >> 5;
    float q_reg[8];
    float do_reg[8];
    float dq_reg[8];
    float delta = 0.f;
    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        if (col < d) {
            q_reg[e] = q_rot[q_off + col];
            do_reg[e] = dout[q_off + col];
            delta += do_reg[e] * out[q_off + col];
        } else {
            q_reg[e] = 0.f;
            do_reg[e] = 0.f;
        }
        dq_reg[e] = 0.f;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        delta += __shfl_xor_sync(0xffffffff, delta, offset);

    for (int key = warp; key < anchor; key += 8) {
        const float* k_row = kc_base + size_t(key) * d;
        const float* v_row = vc_base + size_t(key) * d;
        float dot_qk = 0.f;
        float dot_dv = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                dot_qk += q_reg[e] * k_row[col];
                dot_dv += do_reg[e] * v_row[col];
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_qk += __shfl_xor_sync(0xffffffff, dot_qk, offset);
            dot_dv += __shfl_xor_sync(0xffffffff, dot_dv, offset);
        }
        float p = expf(dot_qk * scale - lse_val);
        float ds = p * (dot_dv - delta) * scale;
        float* dk_row = dkc_base + size_t(key) * d;
        float* dv_row = dvc_base + size_t(key) * d;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                dq_reg[e] += ds * k_row[col];
                atomicAdd(dk_row + col, ds * q_reg[e]);
                atomicAdd(dv_row + col, p * do_reg[e]);
            }
        }
    }

    for (int bk = warp; bk < B; bk += 8) {
        const int kn_row = m * B + bk;
        const size_t kn_off = (size_t(kn_row) * kv + kv_head) * d;
        const float* k_row = k_noise + kn_off;
        const float* v_row = v_noise + kn_off;
        float dot_qk = 0.f;
        float dot_dv = 0.f;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                dot_qk += q_reg[e] * k_row[col];
                dot_dv += do_reg[e] * v_row[col];
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_qk += __shfl_xor_sync(0xffffffff, dot_qk, offset);
            dot_dv += __shfl_xor_sync(0xffffffff, dot_dv, offset);
        }
        float p = expf(dot_qk * scale - lse_val);
        float ds = p * (dot_dv - delta) * scale;
        float* dk_row = dk_noise + kn_off;
        float* dv_row = dv_noise + kn_off;
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                dq_reg[e] += ds * k_row[col];
                atomicAdd(dk_row + col, ds * q_reg[e]);
                atomicAdd(dv_row + col, p * do_reg[e]);
            }
        }
    }

    for (int e = 0; e < elems; ++e) {
        int col = lane + e * 32;
        if (col < d) s_dq[warp * d + col] = dq_reg[e];
    }
    __syncthreads();
    if (warp == 0) {
        for (int e = 0; e < elems; ++e) {
            int col = lane + e * 32;
            if (col < d) {
                float sum = 0.f;
                for (int w = 0; w < 8; ++w) sum += s_dq[w * d + col];
                dq_rot[q_off + col] = sum;
            }
        }
    }
}

__global__ void dflash_weighted_ce(const float* logits, const int* labels, const float* weights,
                                   float inv_weight_sum, float grad_scale, int vocab,
                                   float* dlogits, float* row_loss, int* row_correct) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];

    const int row = blockIdx.x;
    const int y = labels[row];
    const float w = weights[row];
    const float* lrow = logits + size_t(row) * vocab;
    float* drow = dlogits ? (dlogits + size_t(row) * vocab) : nullptr;
    if (y < 0 || w <= 0.f) {
        if (drow) for (int j = threadIdx.x; j < vocab; j += threads) drow[j] = 0.f;
        if (!threadIdx.x) {
            row_loss[row] = 0.f;
            row_correct[row] = 0;
        }
        return;
    }

    float best_val = -FLT_MAX;
    int best_idx = 0;
    for (int j = threadIdx.x; j < vocab; j += threads) {
        float v = lrow[j];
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
        if (!lane) {
            s_val[0] = best_val;
            s_idx[0] = best_idx;
        }
    }
    __syncthreads();
    const float hi = s_val[0];
    const int argmax_idx = s_idx[0];

    float z = 0.f;
    for (int j = threadIdx.x; j < vocab; j += threads) {
        float e = expf(lrow[j] - hi);
        if (drow) drow[j] = e;
        z += e;
    }
    z = reduce(z);
    if (!threadIdx.x) {
        row_loss[row] = w * (logf(z) + (hi - lrow[y]));
        row_correct[row] = int(argmax_idx == y);
    }
    if (drow) {
        const float factor = w * inv_weight_sum * grad_scale;
        const float inv_z = 1.f / z;
        for (int j = threadIdx.x; j < vocab; j += threads) {
            drow[j] = factor * (drow[j] * inv_z - float(j == y));
        }
    }
}

struct DFlashEngine {
    static constexpr int kCtxChunk = 64;
    static constexpr int kMaxB = Decoder::kMaxVerifyTokens;
    static constexpr int kHeadTile = 16;

    int max_time = 0;
    int cache_time = 0;
    int h = 0;
    int heads = 0;
    int kv = 0;
    int d = 0;
    int q_dim = 0;
    int ff = 0;
    int depth = 0;
    int num_tap = 0;
    int kv_len = 0;
    float eps = 1e-6f;
    bool use_nf4 = false;
    bool bf16 = false;
    bool finalized = false;

    DFlashMatrix fc;
    Buffer<float> hidden_norm;
    Buffer<float> final_norm;

    struct Layer {
        Buffer<float> in_norm;
        Buffer<float> q_norm;
        Buffer<float> k_norm;
        Buffer<float> post_norm;
        DFlashMatrix q_proj;
        DFlashMatrix k_proj;
        DFlashMatrix v_proj;
        DFlashMatrix o_proj;
        DFlashMatrix gate_proj;
        DFlashMatrix up_proj;
        DFlashMatrix down_proj;
    };
    std::vector<std::unique_ptr<Layer>> layers;

    // Optional LoRA state (trainable draft co-adaptation)
    int lora_rank = 0;
    float lora_scale = 1.f;
    int lora_target_mask = 0;
    int lora_count = 0;
    bool lora_enabled = true;
    Buffer<float> lora_params;
    Buffer<float> lora_grads;
    Buffer<float> lora_m;
    Buffer<float> lora_v;
    Buffer<int> lora_step_dev;
    Buffer<float> lora_scale_buf;
    Buffer<float> lora_mid;
    Buffer<float> lora_dmid;
    Buffer<BF> expand_w16;

    Buffer<float> rope;
    Buffer<BF> kv_k16;
    Buffer<BF> kv_v16;
    Buffer<float> kv_k32;
    Buffer<float> kv_v32;

    Buffer<float> ctx_f32;
    Buffer<float> ctx_h;
    Buffer<float> ctx_k;
    Buffer<float> ctx_v;

    Buffer<float> noise_x;
    Buffer<float> noise_norm;
    Buffer<float> noise_q;
    Buffer<float> noise_q_rot;
    Buffer<float> noise_k;
    Buffer<float> noise_v;
    Buffer<float> noise_gate;
    Buffer<float> noise_up;

    Buffer<BF> tmp_in16;
    Buffer<int> out_tokens_dev;
    Buffer<int> kv_pos_dev;
    int kv_pos_stage = 0;
    int* out_tokens_host = nullptr;
    cudaGraphExec_t step_graphs[kMaxB + 1]{};
    bool step_warmed[kMaxB + 1]{};
    bool step_graph_lora[kMaxB + 1]{};

    void invalidate_step_graphs() {
        for (int i = 0; i <= kMaxB; ++i) {
            if (step_graphs[i]) {
                cudaGraphExecDestroy(step_graphs[i]);
                step_graphs[i] = nullptr;
            }
            step_warmed[i] = false;
        }
    }

    struct TrainState {
        int cap_L = 0;
        int cap_N = 0;
        int cap_M = 0;
        int cap_vocab = 0;

        Buffer<float> ctx_f32;
        Buffer<float> ctx_fc_out;
        Buffer<float> ctx_h;
        Buffer<float> dctx_h;
        Buffer<float> dctx_fc_out;
        Buffer<float> dk_ctx_l;
        Buffer<float> dv_ctx_l;
        Buffer<float> dk_pre;
        Buffer<float> dv_flat;

        Buffer<int> anchors_dev;
        Buffer<int> noise_pos_dev;
        Buffer<int> labels_dev;
        Buffer<float> weights_dev;
        Buffer<float> row_loss_dev;
        Buffer<int> row_correct_dev;
        std::vector<int> noise_pos_host;
        std::vector<float> row_loss_host;
        std::vector<int> row_correct_host;

        Buffer<float> logits_tile;
        Buffer<float> dlogits_tile;
        Buffer<BF> head_in16;
        Buffer<BF> head_dy16;

        Buffer<float> ctx_k_pre;
        Buffer<float> k_ctx;
        Buffer<float> v_ctx;

        Buffer<float> x_in;
        Buffer<float> in_norm_out;
        Buffer<float> q_pre;
        Buffer<float> q_norm_out;
        Buffer<float> q_rot;
        Buffer<float> k_pre;
        Buffer<float> k_norm_out;
        Buffer<float> k_rot;
        Buffer<float> v_out;
        Buffer<float> attn_out;
        Buffer<float> attn_lse;
        Buffer<float> post_norm_out;
        Buffer<float> gate_out;
        Buffer<float> up_out;
        Buffer<float> swiglu_out;

        Buffer<float> final_norm_out;
        Buffer<float> post_attn_tmp;
        Buffer<float> dx;
        Buffer<float> dnorm;
        Buffer<float> dmlp_act;
        Buffer<float> dmlp_gate;
        Buffer<float> dmlp_up;
        Buffer<float> dq_rot;
        Buffer<float> dq_pre;
        Buffer<float> dk_rot;
        Buffer<float> dk_noise_pre;
        Buffer<float> dv_noise;
        Buffer<float> dattn_out;

        void ensure(int depth, int h, int q_dim, int kv, int d, int heads, int ff,
                    int num_tap, int L, int M, int B, int vocab) {
            const int N = M * B;
            const int kv_dim = kv * d;
            if (L > cap_L) {
                cap_L = std::max(L, 128);
                ctx_f32.reserve(size_t(cap_L) * num_tap * h);
                ctx_fc_out.reserve(size_t(cap_L) * h);
                ctx_h.reserve(size_t(cap_L) * h);
                dctx_h.reserve(size_t(cap_L) * h);
                dctx_fc_out.reserve(size_t(cap_L) * h);
                dk_ctx_l.reserve(size_t(kv) * cap_L * d);
                dv_ctx_l.reserve(size_t(kv) * cap_L * d);
                dk_pre.reserve(size_t(cap_L) * kv_dim);
                dv_flat.reserve(size_t(cap_L) * kv_dim);
                ctx_k_pre.reserve(size_t(depth) * cap_L * kv_dim);
                k_ctx.reserve(size_t(depth) * kv * cap_L * d);
                v_ctx.reserve(size_t(depth) * kv * cap_L * d);
            }
            if (M > cap_M) {
                cap_M = std::max(M, 32);
                anchors_dev.reserve(size_t(cap_M));
            }
            if (N > cap_N) {
                cap_N = std::max(N, 128);
                noise_pos_dev.reserve(size_t(cap_N));
                labels_dev.reserve(size_t(cap_N));
                weights_dev.reserve(size_t(cap_N));
                row_loss_dev.reserve(size_t(cap_N));
                row_correct_dev.reserve(size_t(cap_N));
                noise_pos_host.resize(cap_N);
                row_loss_host.resize(cap_N);
                row_correct_host.resize(cap_N);

                x_in.reserve(size_t(depth + 1) * cap_N * h);
                in_norm_out.reserve(size_t(depth) * cap_N * h);
                q_pre.reserve(size_t(depth) * cap_N * q_dim);
                q_norm_out.reserve(size_t(depth) * cap_N * q_dim);
                q_rot.reserve(size_t(depth) * cap_N * q_dim);
                k_pre.reserve(size_t(depth) * cap_N * kv_dim);
                k_norm_out.reserve(size_t(depth) * cap_N * kv_dim);
                k_rot.reserve(size_t(depth) * cap_N * kv_dim);
                v_out.reserve(size_t(depth) * cap_N * kv_dim);
                attn_out.reserve(size_t(depth) * cap_N * q_dim);
                attn_lse.reserve(size_t(depth) * cap_N * heads);
                post_norm_out.reserve(size_t(depth) * cap_N * h);
                gate_out.reserve(size_t(depth) * cap_N * ff);
                up_out.reserve(size_t(depth) * cap_N * ff);
                swiglu_out.reserve(size_t(depth) * cap_N * ff);

                final_norm_out.reserve(size_t(cap_N) * h);
                post_attn_tmp.reserve(size_t(cap_N) * h);
                dx.reserve(size_t(cap_N) * h);
                dnorm.reserve(size_t(cap_N) * h);
                dmlp_act.reserve(size_t(cap_N) * ff);
                dmlp_gate.reserve(size_t(cap_N) * ff);
                dmlp_up.reserve(size_t(cap_N) * ff);
                dq_rot.reserve(size_t(cap_N) * q_dim);
                dq_pre.reserve(size_t(cap_N) * q_dim);
                dk_rot.reserve(size_t(cap_N) * kv_dim);
                dk_noise_pre.reserve(size_t(cap_N) * kv_dim);
                dv_noise.reserve(size_t(cap_N) * kv_dim);
                dattn_out.reserve(size_t(cap_N) * q_dim);
            }
            if (vocab > cap_vocab) {
                cap_vocab = vocab;
                logits_tile.reserve(size_t(kHeadTile) * vocab);
                dlogits_tile.reserve(size_t(kHeadTile) * vocab);
                head_in16.reserve(size_t(kHeadTile) * h);
                head_dy16.reserve(size_t(kHeadTile) * vocab);
            }
        }
    };
    TrainState train;

    // Optional per-tensor loading flags for 1D norm vectors.
    bool hidden_norm_loaded = false;
    bool final_norm_loaded = false;
    std::vector<std::array<bool, 4>> layer_norm_loaded;

    ~DFlashEngine() {
        invalidate_step_graphs();
        if (out_tokens_host) {
            cudaFreeHost(out_tokens_host);
            out_tokens_host = nullptr;
        }
    }

    void alloc_matrix(DFlashMatrix& mat, int rows, int cols) {
        mat.rows = rows;
        mat.cols = cols;
        mat.loaded = false;
        mat.marlin = false;
        size_t n = size_t(rows) * size_t(cols);
        if (use_nf4 && (n % 64) == 0) {
            mat.codes.reserve(n / 2);
            mat.absmax.reserve(n / 64);
        } else if (bf16) {
            mat.low.reserve(n);
        } else {
            mat.f32.reserve(n);
        }
    }

    void init(Decoder& target, const int* shape, const float* rotary, float epsilon, bool nf4_flag) {
        // shape: [max_time, h, heads, kv, d, ff, depth, num_tap]
        require(shape && rotary, "Invalid DFlash init pointers");
        max_time = shape[0];
        h = shape[1];
        heads = shape[2];
        kv = shape[3];
        d = shape[4];
        ff = shape[5];
        depth = shape[6];
        num_tap = shape[7];
        eps = epsilon;
        bf16 = target.bf16;
        use_nf4 = nf4_flag && bf16;

        require(max_time >= 1 && max_time <= (1 << 20), "Invalid DFlash max_time");
        require(h >= 1 && h == target.h, "DFlash hidden_size must match target");
        require(heads >= 1 && kv >= 1 && (heads % kv) == 0, "Invalid DFlash head grouping");
        require(d >= 2 && d <= 256 && (d % 2) == 0, "Invalid DFlash head_dim");
        require(ff >= 1 && depth >= 1 && depth <= 64, "Invalid DFlash depth or ff");
        require(num_tap >= 1 && num_tap <= 16, "Invalid DFlash num_tap");
        require(num_tap == int(target.tap_layers.size()), "DFlash num_tap must match target tap layers");
        require(std::isfinite(eps) && eps > 0.f, "Invalid DFlash eps");
        require(int64_t(max_time) + kMaxB <= (1 << 20), "DFlash cache_time overflow");
        cache_time = max_time + kMaxB;
        q_dim = heads * d;

        alloc_matrix(fc, h, num_tap * h);
        hidden_norm.reserve(h);
        final_norm.reserve(h);
        layers.clear();
        layers.reserve(depth);
        layer_norm_loaded.assign(depth, {false, false, false, false});
        for (int l = 0; l < depth; ++l) {
            auto layer_ptr = std::make_unique<Layer>();
            auto& layer = *layer_ptr;
            layer.in_norm.reserve(h);
            layer.q_norm.reserve(d);
            layer.k_norm.reserve(d);
            layer.post_norm.reserve(h);
            alloc_matrix(layer.q_proj, q_dim, h);
            alloc_matrix(layer.k_proj, kv * d, h);
            alloc_matrix(layer.v_proj, kv * d, h);
            alloc_matrix(layer.o_proj, h, q_dim);
            alloc_matrix(layer.gate_proj, ff, h);
            alloc_matrix(layer.up_proj, ff, h);
            alloc_matrix(layer.down_proj, h, ff);
            layers.push_back(std::move(layer_ptr));
        }

        rope.reserve(size_t(cache_time) * d);
        check(cudaMemcpyAsync(rope.p, rotary, size_t(cache_time) * d * sizeof(float),
                              cudaMemcpyHostToDevice, target.stream));

        size_t cache_elems = size_t(depth) * kv * cache_time * d;
        if (bf16) {
            kv_k16.reserve(cache_elems);
            kv_v16.reserve(cache_elems);
        } else {
            kv_k32.reserve(cache_elems);
            kv_v32.reserve(cache_elems);
        }

        ctx_f32.reserve(size_t(kCtxChunk) * num_tap * h);
        ctx_h.reserve(size_t(kCtxChunk) * h);
        ctx_k.reserve(size_t(kCtxChunk) * kv * d);
        ctx_v.reserve(size_t(kCtxChunk) * kv * d);

        noise_x.reserve(size_t(kMaxB) * h);
        noise_norm.reserve(size_t(kMaxB) * h);
        noise_q.reserve(size_t(kMaxB) * q_dim);
        noise_q_rot.reserve(size_t(kMaxB) * q_dim);
        noise_k.reserve(size_t(kMaxB) * kv * d);
        noise_v.reserve(size_t(kMaxB) * kv * d);
        noise_gate.reserve(size_t(kMaxB) * ff);
        noise_up.reserve(size_t(kMaxB) * ff);

        size_t max_in_cols = size_t(std::max(num_tap * h, std::max(ff, q_dim)));
        tmp_in16.reserve(size_t(kCtxChunk) * max_in_cols);

        out_tokens_dev.reserve(kMaxB);
        kv_pos_dev.reserve(1);
        check(cudaMallocHost(&out_tokens_host, size_t(kMaxB) * sizeof(int)));
        check(cudaStreamSynchronize(target.stream));
    }

    void check_all_loaded() {
        if (finalized) return;
        require(fc.loaded && hidden_norm_loaded && final_norm_loaded, "Missing DFlash global tensor");
        for (int l = 0; l < depth; ++l) {
            const auto& layer = *layers[l];
            for (bool ok : layer_norm_loaded[l]) require(ok, "Missing DFlash layer norm");
            require(layer.q_proj.loaded && layer.k_proj.loaded && layer.v_proj.loaded &&
                    layer.o_proj.loaded && layer.gate_proj.loaded && layer.up_proj.loaded &&
                    layer.down_proj.loaded,
                    "Missing DFlash layer projection");
        }
        finalized = true;
    }

    static int gcd_int(int a, int b) {
        while (b) {
            int t = a % b;
            a = b;
            b = t;
        }
        return a > 0 ? a : 1;
    }

    void repack_matrix_to_marlin(Decoder& target, DFlashMatrix& mat, Buffer<BF>& stage, size_t cap) {
        if ((mat.rows % 8) != 0 || (mat.cols % 128) != 0) return;
        const size_t strip_bytes = size_t(4) * mat.cols;
        const size_t num_row_tiles = size_t(mat.rows >> 3);
        const size_t stage_bytes = cap * sizeof(BF);
        const size_t max_strips = std::min(num_row_tiles, stage_bytes / strip_bytes);
        if (max_strips == 0) return;
        auto s = target.stream;
        for (size_t rt_start = 0; rt_start < num_row_tiles; rt_start += max_strips) {
            const size_t rt_count = std::min(max_strips, num_row_tiles - rt_start);
            const size_t chunk_bytes = rt_count * strip_bytes;
            nf4::repack_to_marlin<<<dim3(mat.cols >> 7, int(rt_count)), 32, 0, s>>>(
                mat.codes.p, reinterpret_cast<uint4*>(stage.p),
                int(rt_start), int(rt_count), mat.cols);
            check(cudaMemcpyAsync(mat.codes.p + rt_start * strip_bytes, stage.p,
                                  chunk_bytes, cudaMemcpyDeviceToDevice, s));
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        mat.marlin = true;
    }

    void upload_matrix(Decoder& target, DFlashMatrix& mat, const void* data, int count, int elem_bytes) {
        require(data && size_t(count) == mat.numel(), "Unexpected DFlash matrix size");
        auto s = target.stream;
        if (mat.codes.p) {
            require(elem_bytes == int(sizeof(BF)), "DFlash NF4 loader expects BF16 source");
            const size_t total = size_t(count);
            constexpr size_t kMaxStage = 8 * 1024 * 1024;
            size_t cap = std::min(total, kMaxStage);
            cap = (cap / 64) * 64;
            require(cap >= 64, "Invalid DFlash NF4 stage size");
            Buffer<BF> stage;
            stage.reserve(cap);
            const BF* src = static_cast<const BF*>(data);
            require(target.tokens.capacity >= 1, "Target invalid flag buffer missing");
            check(cudaMemsetAsync(target.tokens.p, 0, sizeof(int), s));
            for (size_t done = 0; done < total; done += cap) {
                size_t step = std::min(total - done, cap);
                check(cudaMemcpyAsync(stage.p, src + done, step * sizeof(BF), cudaMemcpyHostToDevice, s));
                nf4::pack<<<blocks(int(step / 2)), threads, 0, s>>>(
                    reinterpret_cast<__nv_bfloat162*>(stage.p),
                    mat.codes.p + done / 2,
                    mat.absmax.p + done / 64,
                    int(step / 2),
                    target.tokens.p);
            }
            int invalid = 0;
            check(cudaMemcpyAsync(&invalid, target.tokens.p, sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            require(!invalid, "Nonfinite DFlash weight");
            repack_matrix_to_marlin(target, mat, stage, cap);
        } else if (mat.low.p) {
            require(elem_bytes == int(sizeof(BF)), "DFlash BF16 loader expects BF16 source");
            check(cudaMemcpyAsync(mat.low.p, data, size_t(count) * sizeof(BF), cudaMemcpyHostToDevice, s));
            check(cudaStreamSynchronize(s));
        } else {
            require(elem_bytes == int(sizeof(float)), "DFlash FP32 loader expects FP32 source");
            check(cudaMemcpyAsync(mat.f32.p, data, size_t(count) * sizeof(float), cudaMemcpyHostToDevice, s));
            check(cudaStreamSynchronize(s));
        }
        mat.loaded = true;
    }

    void upload_matrix_merged(Decoder& target, DFlashMatrix& mat, const void* data, int count,
                              int elem_bytes, const float* lora_a, const float* lora_b,
                              int rank, float scale) {
        if (!lora_a || !lora_b || rank <= 0) {
            upload_matrix(target, mat, data, count, elem_bytes);
            return;
        }
        require(data && size_t(count) == mat.numel(), "Unexpected DFlash matrix size");
        require(rank >= 1 && rank <= 256, "Invalid DFlash merge LoRA rank");
        require(std::isfinite(scale), "Nonfinite DFlash merge LoRA scale");
        require(elem_bytes == int(sizeof(BF)) || elem_bytes == int(sizeof(float)),
                "Unsupported DFlash merge weight dtype");

        const int rows = mat.rows;
        const int cols = mat.cols;
        const size_t a_count = size_t(rank) * size_t(cols);
        const size_t b_count = size_t(rows) * size_t(rank);
        for (size_t i = 0; i < a_count; ++i) require(std::isfinite(lora_a[i]), "Nonfinite DFlash lora_A");
        for (size_t i = 0; i < b_count; ++i) require(std::isfinite(lora_b[i]), "Nonfinite DFlash lora_B");

        auto s = target.stream;
        Buffer<float> a_dev, b_dev;
        a_dev.reserve(a_count);
        b_dev.reserve(b_count);
        check(cudaMemcpyAsync(a_dev.p, lora_a, a_count * sizeof(float), cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(b_dev.p, lora_b, b_count * sizeof(float), cudaMemcpyHostToDevice, s));

        const int row_align = mat.codes.p ? (64 / gcd_int(64, cols)) : 1;
        constexpr size_t kMaxStripElems = 8 * 1024 * 1024;
        int strip_rows = int(std::min(size_t(rows), std::max(size_t(row_align), kMaxStripElems / size_t(cols))));
        if (row_align > 1 && strip_rows < rows) {
            strip_rows = (strip_rows / row_align) * row_align;
            if (strip_rows < row_align) strip_rows = row_align;
        }
        strip_rows = std::min(strip_rows, rows);
        const size_t strip_cap = size_t(strip_rows) * size_t(cols);

        Buffer<float> stage_f32;
        stage_f32.reserve(strip_cap);
        Buffer<BF> stage_bf16;
        if (mat.codes.p || mat.low.p || elem_bytes == int(sizeof(BF))) {
            stage_bf16.reserve(strip_cap);
        }

        if (mat.codes.p) {
            require(target.tokens.capacity >= 1, "Target invalid flag buffer missing");
            check(cudaMemsetAsync(target.tokens.p, 0, sizeof(int), s));
        }

        const float alpha_s = scale, one_s = 1.f;
        for (int r0 = 0; r0 < rows; r0 += strip_rows) {
            const int rc = std::min(strip_rows, rows - r0);
            const size_t elem_off = size_t(r0) * size_t(cols);
            const size_t step = size_t(rc) * size_t(cols);
            if (elem_bytes == int(sizeof(BF))) {
                const BF* src = static_cast<const BF*>(data) + elem_off;
                check(cudaMemcpyAsync(stage_bf16.p, src, step * sizeof(BF), cudaMemcpyHostToDevice, s));
                bf16_to_f32<<<blocks(int(step)), threads, 0, s>>>(stage_bf16.p, stage_f32.p, int(step));
            } else {
                const float* src = static_cast<const float*>(data) + elem_off;
                check(cudaMemcpyAsync(stage_f32.p, src, step * sizeof(float), cudaMemcpyHostToDevice, s));
            }
            // Row-major W_strip[rc, cols] is col-major W_strip^T[cols, rc] += scale * A^T[cols, rank] @ B_strip^T[rank, rc].
            check_blas(cublasSgemm(target.blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   cols, rc, rank, &alpha_s,
                                   a_dev.p, cols,
                                   b_dev.p + size_t(r0) * rank, rank,
                                   &one_s, stage_f32.p, cols),
                       "dflash_merge_lora", cols, rc, rank);
            if (mat.codes.p) {
                target.cast(stage_f32.p, stage_bf16.p, int(step));
                nf4::pack<<<blocks(int(step / 2)), threads, 0, s>>>(
                    reinterpret_cast<__nv_bfloat162*>(stage_bf16.p),
                    mat.codes.p + elem_off / 2,
                    mat.absmax.p + elem_off / 64,
                    int(step / 2),
                    target.tokens.p);
            } else if (mat.low.p) {
                target.cast(stage_f32.p, mat.low.p + elem_off, int(step));
            } else {
                check(cudaMemcpyAsync(mat.f32.p + elem_off, stage_f32.p, step * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s));
            }
        }
        if (mat.codes.p) {
            int invalid = 0;
            check(cudaMemcpyAsync(&invalid, target.tokens.p, sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            require(!invalid, "Nonfinite merged DFlash weight");
            repack_matrix_to_marlin(target, mat, stage_bf16, stage_bf16.capacity);
        } else {
            check(cudaGetLastError());
            check(cudaStreamSynchronize(s));
        }
        mat.loaded = true;
    }

    void upload_norm(Decoder& target, Buffer<float>& dst, bool& loaded_flag,
                     const void* data, int count, int elem_bytes) {
        require(data && elem_bytes == int(sizeof(float)) && size_t(count) == dst.capacity,
                "Unexpected DFlash norm tensor");
        const float* vals = static_cast<const float*>(data);
        for (int i = 0; i < count; ++i) require(std::isfinite(vals[i]), "Nonfinite DFlash norm weight");
        check(cudaMemcpyAsync(dst.p, data, size_t(count) * sizeof(float), cudaMemcpyHostToDevice, target.stream));
        check(cudaStreamSynchronize(target.stream));
        loaded_flag = true;
    }

    void load_tensor_merged(Decoder& target, int idx, const void* data, int count, int elem_bytes,
                            const float* lora_a, const float* lora_b, int rank, float scale) {
        const int total_tensors = 3 + depth * 11;
        require(idx >= 0 && idx < total_tensors, "Invalid DFlash tensor index");
        finalized = false;
        const bool has_lora = lora_a || lora_b || rank > 0;
        if (idx == 0) {
            upload_matrix_merged(target, fc, data, count, elem_bytes, lora_a, lora_b, rank, scale);
            return;
        }
        if (idx == 1) {
            require(!has_lora, "DFlash norm tensor cannot merge LoRA");
            upload_norm(target, hidden_norm, hidden_norm_loaded, data, count, elem_bytes);
            return;
        }
        if (idx == 2 + depth * 11) {
            require(!has_lora, "DFlash norm tensor cannot merge LoRA");
            upload_norm(target, final_norm, final_norm_loaded, data, count, elem_bytes);
            return;
        }
        int rel = idx - 2;
        int l = rel / 11;
        int slot = rel % 11;
        auto& layer = *layers[l];
        auto& flags = layer_norm_loaded[l];
        switch (slot) {
            case 0: require(!has_lora, "DFlash norm tensor cannot merge LoRA"); upload_norm(target, layer.in_norm, flags[0], data, count, elem_bytes); break;
            case 1: upload_matrix_merged(target, layer.q_proj, data, count, elem_bytes, lora_a, lora_b, rank, scale); break;
            case 2: require(!has_lora, "DFlash norm tensor cannot merge LoRA"); upload_norm(target, layer.q_norm, flags[1], data, count, elem_bytes); break;
            case 3: upload_matrix_merged(target, layer.k_proj, data, count, elem_bytes, lora_a, lora_b, rank, scale); break;
            case 4: require(!has_lora, "DFlash norm tensor cannot merge LoRA"); upload_norm(target, layer.k_norm, flags[2], data, count, elem_bytes); break;
            case 5: upload_matrix_merged(target, layer.v_proj, data, count, elem_bytes, lora_a, lora_b, rank, scale); break;
            case 6: upload_matrix_merged(target, layer.o_proj, data, count, elem_bytes, lora_a, lora_b, rank, scale); break;
            case 7: require(!has_lora, "DFlash norm tensor cannot merge LoRA"); upload_norm(target, layer.post_norm, flags[3], data, count, elem_bytes); break;
            case 8: upload_matrix_merged(target, layer.gate_proj, data, count, elem_bytes, lora_a, lora_b, rank, scale); break;
            case 9: upload_matrix_merged(target, layer.up_proj, data, count, elem_bytes, lora_a, lora_b, rank, scale); break;
            case 10: upload_matrix_merged(target, layer.down_proj, data, count, elem_bytes, lora_a, lora_b, rank, scale); break;
            default: require(false, "Invalid DFlash tensor slot");
        }
    }

    void load_tensor(Decoder& target, int idx, const void* data, int count, int elem_bytes) {
        load_tensor_merged(target, idx, data, count, elem_bytes, nullptr, nullptr, 0, 0.f);
    }

    BF* expand_nf4_matrix(Decoder& target, const DFlashMatrix& mat) {
        size_t n = mat.numel();
        BF* dst = nullptr;
        if (target.weight16.p && n <= target.weight16.capacity) {
            dst = target.weight16.p;
        } else {
            expand_w16.reserve(n);
            dst = expand_w16.p;
        }
        auto s = target.stream;
        if (mat.marlin) {
            nf4::expand_marlin<<<dim3(mat.cols >> 7, mat.rows >> 3), 32, 0, s>>>(
                reinterpret_cast<const uint4*>(mat.codes.p), mat.absmax.p,
                reinterpret_cast<__nv_bfloat162*>(dst), mat.rows, mat.cols);
        } else {
            nf4::expand<<<blocks(int(n / 8)), threads, 0, s>>>(
                reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p,
                reinterpret_cast<uint4*>(dst), int(n / 8));
        }
        return dst;
    }

    void infer_matrix(Decoder& target, const float* in, int m, const DFlashMatrix& mat, float* out) {
        auto s = target.stream;
        if (mat.codes.p) {
            if (mat.marlin && m == 1) {
                nf4::gemv_marlin<<<((mat.rows >> 3) + 3) / 4, 128, 0, s>>>(
                    reinterpret_cast<const uint4*>(mat.codes.p), mat.absmax.p, in, out, mat.rows, mat.cols);
            } else if (mat.marlin && m >= 2 && m <= Decoder::kMaxVerifyTokens) {
                nf4::launch_gemm_marlin(
                    reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p, in, out, m, mat.rows, mat.cols, s,
                    target.kv_split_buf.p, target.kv_split_buf.capacity);
            } else if (!mat.marlin && m == 1 && (mat.cols % 64) == 0) {
                const unsigned* packed = reinterpret_cast<const unsigned*>(mat.codes.p);
                if (mat.rows > 1024)
                    nf4::gemv<8, true><<<(mat.rows + 31) / 32, 128, 0, s>>>(packed, mat.absmax.p, in, out, mat.rows, mat.cols);
                else
                    nf4::gemv<4, false><<<(mat.rows + 15) / 16, 128, 0, s>>>(packed, mat.absmax.p, in, out, mat.rows, mat.cols);
            } else if (!mat.marlin && m >= 2 && m <= Decoder::kMaxVerifyTokens && (mat.cols % 64) == 0) {
                nf4::launch_gemm_small_m(
                    reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p, in, out, m, mat.rows, mat.cols, s);
            } else {
                BF* expanded = expand_nf4_matrix(target, mat);
                tmp_in16.reserve(size_t(m) * mat.cols);
                target.mixed_impl(true, false, mat.rows, m, mat.cols, expanded,
                                  target.cast(in, tmp_in16.p, m * mat.cols), out);
            }
        } else if (mat.low.p) {
            tmp_in16.reserve(size_t(m) * mat.cols);
            target.mixed_impl(true, false, mat.rows, m, mat.cols, mat.low.p,
                              target.cast(in, tmp_in16.p, m * mat.cols), out);
        } else {
            target.gemm(true, false, mat.rows, m, mat.cols, mat.f32.p, const_cast<float*>(in), out);
        }
        if (mat.has_lora && lora_enabled) {
            lora_mid.reserve(size_t(m) * lora_rank);
            target.gemm(true, false, lora_rank, m, mat.cols, mat.lora_a, const_cast<float*>(in), lora_mid.p);
            target.gemm(true, false, mat.rows, m, lora_rank, mat.lora_b, lora_mid.p, out, true, 1, lora_scale);
        }
    }

    void linear_bwd(Decoder& target, const float* in, const float* dy, int m,
                    const DFlashMatrix& mat, float* dx, bool accum_dx, bool compute_dx = true) {
        if (mat.has_lora && lora_enabled) {
            lora_mid.reserve(size_t(m) * lora_rank);
            lora_dmid.reserve(size_t(m) * lora_rank);
            target.gemm(true, false, lora_rank, m, mat.cols, mat.lora_a, const_cast<float*>(in), lora_mid.p);
            target.gemm(false, true, lora_rank, mat.rows, m, lora_mid.p, const_cast<float*>(dy),
                        mat.lora_db, true, 1, lora_scale);
            target.gemm(false, false, lora_rank, m, mat.rows, mat.lora_b, const_cast<float*>(dy),
                        lora_dmid.p, false, 1, lora_scale);
            target.gemm(false, true, mat.cols, lora_rank, m, const_cast<float*>(in), lora_dmid.p,
                        mat.lora_da, true, 1, 1.f);
            if (compute_dx) {
                target.gemm(false, false, mat.cols, m, lora_rank, mat.lora_a, lora_dmid.p,
                            dx, accum_dx, 1, 1.f);
                accum_dx = true;
            }
        }
        if (!compute_dx) return;
        if (mat.codes.p) {
            BF* w16 = expand_nf4_matrix(target, mat);
            tmp_in16.reserve(size_t(m) * mat.rows);
            target.mixed_impl(false, false, mat.cols, m, mat.rows, w16,
                              target.cast(dy, tmp_in16.p, m * mat.rows), dx, accum_dx);
        } else if (mat.low.p) {
            tmp_in16.reserve(size_t(m) * mat.rows);
            target.mixed_impl(false, false, mat.cols, m, mat.rows, mat.low.p,
                              target.cast(dy, tmp_in16.p, m * mat.rows), dx, accum_dx);
        } else {
            target.gemm(false, false, mat.cols, m, mat.rows, mat.f32.p,
                        const_cast<float*>(dy), dx, accum_dx);
        }
    }

    void reset_lora_matrix(DFlashMatrix& mat) {
        mat.lora_a = nullptr;
        mat.lora_b = nullptr;
        mat.lora_da = nullptr;
        mat.lora_db = nullptr;
        mat.has_lora = false;
    }

    void init_lora(Decoder& target, int rank, float alpha, int target_mask) {
        check_all_loaded();
        require(rank >= 1 && rank <= 256, "Invalid DFlash LoRA rank");
        require(std::isfinite(alpha) && alpha > 0.f, "Invalid DFlash LoRA alpha");
        require(target_mask > 0 && (target_mask & ~0xff) == 0, "Invalid DFlash LoRA target mask");

        reset_lora_matrix(fc);
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            reset_lora_matrix(layer.q_proj);
            reset_lora_matrix(layer.k_proj);
            reset_lora_matrix(layer.v_proj);
            reset_lora_matrix(layer.o_proj);
            reset_lora_matrix(layer.gate_proj);
            reset_lora_matrix(layer.up_proj);
            reset_lora_matrix(layer.down_proj);
        }

        size_t total = 0;
        auto count_mat = [&](DFlashMatrix& mat, int bit) {
            if ((target_mask >> bit) & 1) {
                total += size_t(rank) * mat.cols + size_t(mat.rows) * rank;
            }
        };
        count_mat(fc, 7);
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            count_mat(layer.q_proj, 0);
            count_mat(layer.k_proj, 1);
            count_mat(layer.v_proj, 2);
            count_mat(layer.o_proj, 3);
            count_mat(layer.gate_proj, 4);
            count_mat(layer.up_proj, 5);
            count_mat(layer.down_proj, 6);
        }
        require(total > 0 && total < size_t(INT_MAX), "Invalid DFlash LoRA parameter count");

        lora_rank = rank;
        lora_scale = alpha / float(rank);
        lora_target_mask = target_mask;
        lora_count = int(total);
        lora_enabled = true;
        invalidate_step_graphs();

        lora_params.reserve(total);
        lora_grads.reserve(total);
        lora_m.reserve(total);
        lora_v.reserve(total);
        lora_step_dev.reserve(1);
        lora_scale_buf.reserve(2);
        auto s = target.stream;
        check(cudaMemsetAsync(lora_params.p, 0, total * sizeof(float), s));
        check(cudaMemsetAsync(lora_grads.p, 0, total * sizeof(float), s));
        check(cudaMemsetAsync(lora_m.p, 0, total * sizeof(float), s));
        check(cudaMemsetAsync(lora_v.p, 0, total * sizeof(float), s));
        check(cudaMemsetAsync(lora_step_dev.p, 0, sizeof(int), s));
        check(cudaMemsetAsync(lora_scale_buf.p, 0, 2 * sizeof(float), s));
        check(cudaStreamSynchronize(s));

        size_t cursor = 0;
        auto bind_mat = [&](DFlashMatrix& mat, int bit) {
            if (!((target_mask >> bit) & 1)) return;
            size_t a_n = size_t(rank) * mat.cols;
            size_t b_n = size_t(mat.rows) * rank;
            mat.lora_a = lora_params.p + cursor;
            mat.lora_da = lora_grads.p + cursor;
            cursor += a_n;
            mat.lora_b = lora_params.p + cursor;
            mat.lora_db = lora_grads.p + cursor;
            cursor += b_n;
            mat.has_lora = true;
        };
        bind_mat(fc, 7);
        for (int l = 0; l < depth; ++l) {
            auto& layer = *layers[l];
            bind_mat(layer.q_proj, 0);
            bind_mat(layer.k_proj, 1);
            bind_mat(layer.v_proj, 2);
            bind_mat(layer.o_proj, 3);
            bind_mat(layer.gate_proj, 4);
            bind_mat(layer.up_proj, 5);
            bind_mat(layer.down_proj, 6);
        }
        require(cursor == total, "DFlash LoRA binding mismatch");
    }

    void lora_slice(Decoder& target, int offset, float* data, int count, int read) {
        require(lora_count > 0 && data && offset >= 0 && count > 0 && offset <= lora_count - count,
                "Invalid DFlash LoRA slice");
        if (!read) {
            for (int i = 0; i < count; ++i)
                require(std::isfinite(data[i]), "Nonfinite DFlash LoRA weight");
        }
        auto s = target.stream;
        check(cudaMemcpyAsync(read ? data : lora_params.p + offset,
                              read ? lora_params.p + offset : data,
                              size_t(count) * sizeof(float),
                              read ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s));
        check(cudaStreamSynchronize(s));
    }

    void lora_grad_slice(Decoder& target, int offset, float* data, int count) {
        require(lora_count > 0 && data && offset >= 0 && count > 0 && offset <= lora_count - count,
                "Invalid DFlash LoRA grad slice");
        auto s = target.stream;
        check(cudaMemcpyAsync(data, lora_grads.p + offset, size_t(count) * sizeof(float),
                              cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
    }

    void zero_grad(Decoder& target) {
        require(lora_count > 0, "DFlash LoRA not initialized");
        check(cudaMemsetAsync(lora_grads.p, 0, size_t(lora_count) * sizeof(float), target.stream));
    }

    void train_step(Decoder& target, int ctx_len, const int* anchors, int num_anchors,
                    const int* block_ids, const int* labels, const float* weights,
                    int block_size, float grad_scale, bool do_backward,
                    float* out_loss, int* out_slot_correct, int* out_slot_total) {
        check_all_loaded();
        require(!do_backward || lora_count > 0, "DFlash LoRA must be initialized before backward");
        require(ctx_len >= 0 && ctx_len <= target.tap_last_rows, "Invalid DFlash train ctx_len");
        require(anchors && block_ids && labels && weights, "Invalid DFlash train pointers");
        require(num_anchors >= 1 && num_anchors <= 256, "Invalid DFlash num_anchors");
        require(block_size >= 2 && block_size <= kMaxB, "Invalid DFlash train block_size");
        require(std::isfinite(grad_scale), "Invalid DFlash grad_scale");
        require(out_loss && out_slot_correct && out_slot_total, "Invalid DFlash train output pointers");

        const int L = ctx_len;
        const int M = num_anchors;
        const int B = block_size;
        const int N = M * B;
        const int vocab = target.vocab;
        const int kv_dim = kv * d;
        const int tap_width = num_tap * h;
        for (int m = 0; m < M; ++m) {
            require(anchors[m] >= 0 && anchors[m] <= L, "DFlash anchor out of context bounds");
            require(anchors[m] + B <= cache_time, "DFlash anchor exceeds RoPE cache");
        }
        double weight_sum = 0.0;
        for (int i = 0; i < N; ++i) {
            require(block_ids[i] >= 0 && block_ids[i] < vocab, "Invalid DFlash train block token id");
            require(labels[i] == -100 || (labels[i] >= 0 && labels[i] < vocab), "Invalid DFlash train label");
            require(std::isfinite(weights[i]) && weights[i] >= 0.f, "Invalid DFlash train weight");
            if (labels[i] >= 0 && weights[i] > 0.f) weight_sum += double(weights[i]);
        }
        require(weight_sum > 0.0, "DFlash train step has zero supervised weight");
        const float inv_weight_sum = float(1.0 / weight_sum);

        train.ensure(depth, h, q_dim, kv, d, heads, ff, num_tap, std::max(L, 1), M, B, vocab);
        auto s = target.stream;

        for (int m = 0; m < M; ++m) {
            for (int slot = 0; slot < B; ++slot) {
                train.noise_pos_host[m * B + slot] = anchors[m] + slot;
            }
        }
        check(cudaMemcpyAsync(train.anchors_dev.p, anchors, size_t(M) * sizeof(int),
                              cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(train.noise_pos_dev.p, train.noise_pos_host.data(), size_t(N) * sizeof(int),
                              cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(train.labels_dev.p, labels, size_t(N) * sizeof(int),
                              cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(train.weights_dev.p, weights, size_t(N) * sizeof(float),
                              cudaMemcpyHostToDevice, s));

        // 1. Context forward
        const size_t s_ctx_k_pre = size_t(L) * kv_dim;
        const size_t s_ctx_kv = size_t(kv) * L * d;
        const size_t s_n_h = size_t(N) * h;
        const size_t s_n_q = size_t(N) * q_dim;
        const size_t s_n_kv = size_t(N) * kv_dim;
        const size_t s_n_heads = size_t(N) * heads;
        const size_t s_n_ff = size_t(N) * ff;

        if (L > 0) {
            bf16_to_f32<<<blocks(L * tap_width), threads, 0, s>>>(target.tap_buf.p, train.ctx_f32.p, L * tap_width);
            infer_matrix(target, train.ctx_f32.p, L, fc, train.ctx_fc_out.p);
            rms<false><<<L, threads, 0, s>>>(
                train.ctx_fc_out.p, hidden_norm.p, train.ctx_h.p, nullptr, nullptr, nullptr, h, eps);
            for (int l = 0; l < depth; ++l) {
                const auto& layer = *layers[l];
                float* ctx_k_pre_l = train.ctx_k_pre.p + size_t(l) * s_ctx_k_pre;
                float* k_ctx_l = train.k_ctx.p + size_t(l) * s_ctx_kv;
                float* v_ctx_l = train.v_ctx.p + size_t(l) * s_ctx_kv;
                infer_matrix(target, train.ctx_h.p, L, layer.k_proj, ctx_k_pre_l);
                rms_head<false><<<blocks(L * kv * 32), threads, 0, s>>>(
                    ctx_k_pre_l, layer.k_norm.p, train.dk_pre.p, nullptr, nullptr, nullptr, L * kv, d, eps);
                infer_matrix(target, train.ctx_h.p, L, layer.v_proj, train.dv_flat.p);
                kv_write_kv<float><<<blocks(L * kv_dim), threads, 0, s>>>(
                    train.dk_pre.p, train.dv_flat.p, k_ctx_l, v_ctx_l,
                    rope.p, L, 0, L, kv, d, nullptr);
            }
        }

        // 2. Noise forward
        target.embed_tokens_batch(block_ids, N, train.x_in.p);
        const size_t fwd_smem = size_t(16 + 8 * d) * sizeof(float);
        const size_t bwd_smem = size_t(8 * d) * sizeof(float);
        const int nh = N * heads;
        const int nkv = N * kv;
        const int n_h = N * h;
        const int n_ff = N * ff;
        for (int l = 0; l < depth; ++l) {
            const auto& layer = *layers[l];
            float* x_l = train.x_in.p + size_t(l) * s_n_h;
            float* x_next = train.x_in.p + size_t(l + 1) * s_n_h;
            float* in_norm_l = train.in_norm_out.p + size_t(l) * s_n_h;
            float* q_pre_l = train.q_pre.p + size_t(l) * s_n_q;
            float* q_norm_l = train.q_norm_out.p + size_t(l) * s_n_q;
            float* q_rot_l = train.q_rot.p + size_t(l) * s_n_q;
            float* k_pre_l = train.k_pre.p + size_t(l) * s_n_kv;
            float* k_norm_l = train.k_norm_out.p + size_t(l) * s_n_kv;
            float* k_rot_l = train.k_rot.p + size_t(l) * s_n_kv;
            float* v_l = train.v_out.p + size_t(l) * s_n_kv;
            float* attn_out_l = train.attn_out.p + size_t(l) * s_n_q;
            float* attn_lse_l = train.attn_lse.p + size_t(l) * s_n_heads;
            float* post_norm_l = train.post_norm_out.p + size_t(l) * s_n_h;
            float* gate_l = train.gate_out.p + size_t(l) * s_n_ff;
            float* up_l = train.up_out.p + size_t(l) * s_n_ff;
            float* swiglu_l = train.swiglu_out.p + size_t(l) * s_n_ff;
            float* k_ctx_l = train.k_ctx.p + size_t(l) * s_ctx_kv;
            float* v_ctx_l = train.v_ctx.p + size_t(l) * s_ctx_kv;

            rms<false><<<N, threads, 0, s>>>(
                x_l, layer.in_norm.p, in_norm_l, nullptr, nullptr, nullptr, h, eps);
            infer_matrix(target, in_norm_l, N, layer.q_proj, q_pre_l);
            rms_head<false><<<blocks(nh * 32), threads, 0, s>>>(
                q_pre_l, layer.q_norm.p, q_norm_l, nullptr, nullptr, nullptr, nh, d, eps);
            dflash_rope_pos<false><<<blocks(N * q_dim), threads, 0, s>>>(
                q_norm_l, q_rot_l, rope.p, train.noise_pos_dev.p, N, heads, d);

            infer_matrix(target, in_norm_l, N, layer.k_proj, k_pre_l);
            rms_head<false><<<blocks(nkv * 32), threads, 0, s>>>(
                k_pre_l, layer.k_norm.p, k_norm_l, nullptr, nullptr, nullptr, nkv, d, eps);
            dflash_rope_pos<false><<<blocks(N * kv_dim), threads, 0, s>>>(
                k_norm_l, k_rot_l, rope.p, train.noise_pos_dev.p, N, kv, d);

            infer_matrix(target, in_norm_l, N, layer.v_proj, v_l);

            dflash_train_attn_fwd<<<dim3(N, heads), threads, fwd_smem, s>>>(
                q_rot_l, k_ctx_l, v_ctx_l, k_rot_l, v_l,
                train.anchors_dev.p, attn_out_l, attn_lse_l,
                M, B, L, heads, kv, d);

            infer_matrix(target, attn_out_l, N, layer.o_proj, train.dnorm.p);
            add<<<blocks(n_h), threads, 0, s>>>(x_l, train.dnorm.p, train.dx.p, n_h);

            rms<false><<<N, threads, 0, s>>>(
                train.dx.p, layer.post_norm.p, post_norm_l, nullptr, nullptr, nullptr, h, eps);
            infer_matrix(target, post_norm_l, N, layer.gate_proj, gate_l);
            infer_matrix(target, post_norm_l, N, layer.up_proj, up_l);
            swiglu<false><<<blocks(n_ff), threads, 0, s>>>(
                gate_l, up_l, swiglu_l, nullptr, nullptr, nullptr, n_ff);
            infer_matrix(target, swiglu_l, N, layer.down_proj, train.dnorm.p);
            add<<<blocks(n_h), threads, 0, s>>>(train.dx.p, train.dnorm.p, x_next, n_h);
        }

        // 3. Final norm + tiled lm_head + weighted CE loss (+ lm_head backward)
        rms<false><<<N, threads, 0, s>>>(
            train.x_in.p + size_t(depth) * s_n_h, final_norm.p, train.final_norm_out.p,
            nullptr, nullptr, nullptr, h, eps);
        for (int off = 0; off < N; off += kHeadTile) {
            const int tc = std::min(kHeadTile, N - off);
            bool any_valid = false;
            for (int r = 0; r < tc; ++r) {
                if (labels[off + r] >= 0 && weights[off + r] > 0.f) {
                    any_valid = true;
                    break;
                }
            }
            if (!any_valid) {
                check(cudaMemsetAsync(train.row_loss_dev.p + off, 0, size_t(tc) * sizeof(float), s));
                check(cudaMemsetAsync(train.row_correct_dev.p + off, 0, size_t(tc) * sizeof(int), s));
                if (do_backward) {
                    check(cudaMemsetAsync(train.dnorm.p + size_t(off) * h, 0,
                                          size_t(tc) * h * sizeof(float), s));
                }
                continue;
            }
            target.lm_head_fwd_chunked(
                train.final_norm_out.p + size_t(off) * h, tc, train.logits_tile.p, train.head_in16);
            dflash_weighted_ce<<<tc, threads, 0, s>>>(
                train.logits_tile.p, train.labels_dev.p + off, train.weights_dev.p + off,
                inv_weight_sum, grad_scale, vocab,
                do_backward ? train.dlogits_tile.p : nullptr,
                train.row_loss_dev.p + off,
                train.row_correct_dev.p + off);
            if (do_backward) {
                target.lm_head_bwd_chunked(
                    train.dlogits_tile.p, tc, train.dnorm.p + size_t(off) * h, train.head_dy16);
            }
        }

        // 4. Backward through draft layers & context path
        if (do_backward) {
            check(cudaMemsetAsync(train.dx.p, 0, size_t(n_h) * sizeof(float), s));
            rms<true><<<N, threads, 0, s>>>(
                train.x_in.p + size_t(depth) * s_n_h, final_norm.p, static_cast<float*>(nullptr),
                train.dx.p, nullptr, train.dnorm.p, h, eps);
            if (L > 0) {
                check(cudaMemsetAsync(train.dctx_h.p, 0, size_t(L) * h * sizeof(float), s));
            }
            for (int l = depth - 1; l >= 0; --l) {
                const auto& layer = *layers[l];
                float* x_l = train.x_in.p + size_t(l) * s_n_h;
                float* in_norm_l = train.in_norm_out.p + size_t(l) * s_n_h;
                float* q_pre_l = train.q_pre.p + size_t(l) * s_n_q;
                float* q_rot_l = train.q_rot.p + size_t(l) * s_n_q;
                float* k_pre_l = train.k_pre.p + size_t(l) * s_n_kv;
                float* k_rot_l = train.k_rot.p + size_t(l) * s_n_kv;
                float* v_l = train.v_out.p + size_t(l) * s_n_kv;
                float* attn_out_l = train.attn_out.p + size_t(l) * s_n_q;
                float* attn_lse_l = train.attn_lse.p + size_t(l) * s_n_heads;
                float* post_norm_l = train.post_norm_out.p + size_t(l) * s_n_h;
                float* gate_l = train.gate_out.p + size_t(l) * s_n_ff;
                float* up_l = train.up_out.p + size_t(l) * s_n_ff;
                float* swiglu_l = train.swiglu_out.p + size_t(l) * s_n_ff;
                float* ctx_k_pre_l = train.ctx_k_pre.p + size_t(l) * s_ctx_k_pre;
                float* k_ctx_l = train.k_ctx.p + size_t(l) * s_ctx_kv;
                float* v_ctx_l = train.v_ctx.p + size_t(l) * s_ctx_kv;

                // MLP backward (train.dx holds d(x_next) = d(mlp_out) and d(post_attn_residual))
                linear_bwd(target, swiglu_l, train.dx.p, N,
                           layer.down_proj, train.dmlp_act.p, false, true);
                swiglu<true><<<blocks(n_ff), threads, 0, s>>>(
                    gate_l, up_l, nullptr,
                    train.dmlp_gate.p, train.dmlp_up.p, train.dmlp_act.p, n_ff);
                linear_bwd(target, post_norm_l, train.dmlp_gate.p, N,
                           layer.gate_proj, train.dnorm.p, false, true);
                linear_bwd(target, post_norm_l, train.dmlp_up.p, N,
                           layer.up_proj, train.dnorm.p, true, true);
                // Reconstruct post_attn_residual = x_in[l] + o_proj(attn_out[l]) into post_attn_tmp
                // to avoid storing an extra [depth, N, h] activation tensor.
                infer_matrix(target, attn_out_l, N, layer.o_proj, train.post_attn_tmp.p);
                add<<<blocks(n_h), threads, 0, s>>>(
                    x_l, train.post_attn_tmp.p, train.post_attn_tmp.p, n_h);
                rms<true><<<N, threads, 0, s>>>(
                    train.post_attn_tmp.p, layer.post_norm.p, static_cast<float*>(nullptr),
                    train.dx.p, nullptr, train.dnorm.p, h, eps);

                // Attention backward (train.dx holds d(post_attn_residual) = d(attn_out_proj))
                linear_bwd(target, attn_out_l, train.dx.p, N,
                           layer.o_proj, train.dattn_out.p, false, true);
                if (L > 0) {
                    check(cudaMemsetAsync(train.dk_ctx_l.p, 0, size_t(kv) * L * d * sizeof(float), s));
                    check(cudaMemsetAsync(train.dv_ctx_l.p, 0, size_t(kv) * L * d * sizeof(float), s));
                }
                check(cudaMemsetAsync(train.dk_rot.p, 0, size_t(N) * kv_dim * sizeof(float), s));
                check(cudaMemsetAsync(train.dv_noise.p, 0, size_t(N) * kv_dim * sizeof(float), s));
                dflash_train_attn_bwd<<<dim3(N, heads), threads, bwd_smem, s>>>(
                    q_rot_l, k_ctx_l, v_ctx_l, k_rot_l, v_l,
                    attn_out_l, train.dattn_out.p, attn_lse_l,
                    train.anchors_dev.p,
                    train.dq_rot.p, train.dk_ctx_l.p, train.dv_ctx_l.p,
                    train.dk_rot.p, train.dv_noise.p,
                    M, B, L, heads, kv, d);

                dflash_rope_pos<true><<<blocks(N * q_dim), threads, 0, s>>>(
                    train.dq_rot.p, train.dattn_out.p, rope.p, train.noise_pos_dev.p, N, heads, d);
                check(cudaMemsetAsync(train.dq_pre.p, 0, size_t(N) * q_dim * sizeof(float), s));
                rms_head<true><<<blocks(nh * 32), threads, 0, s>>>(
                    q_pre_l, layer.q_norm.p, static_cast<float*>(nullptr),
                    train.dq_pre.p, nullptr, train.dattn_out.p, nh, d, eps);

                dflash_rope_pos<true><<<blocks(N * kv_dim), threads, 0, s>>>(
                    train.dk_rot.p, train.dk_noise_pre.p, rope.p, train.noise_pos_dev.p, N, kv, d);
                check(cudaMemsetAsync(train.dk_rot.p, 0, size_t(N) * kv_dim * sizeof(float), s));
                rms_head<true><<<blocks(nkv * 32), threads, 0, s>>>(
                    k_pre_l, layer.k_norm.p, static_cast<float*>(nullptr),
                    train.dk_rot.p, nullptr, train.dk_noise_pre.p, nkv, d, eps);

                linear_bwd(target, in_norm_l, train.dq_pre.p, N,
                           layer.q_proj, train.dnorm.p, false, true);
                linear_bwd(target, in_norm_l, train.dk_rot.p, N,
                           layer.k_proj, train.dnorm.p, true, true);
                linear_bwd(target, in_norm_l, train.dv_noise.p, N,
                           layer.v_proj, train.dnorm.p, true, true);
                rms<true><<<N, threads, 0, s>>>(
                    x_l, layer.in_norm.p, static_cast<float*>(nullptr),
                    train.dx.p, nullptr, train.dnorm.p, h, eps);

                // Context K/V backward for layer l
                if (L > 0) {
                    dflash_ctx_k_unpack_bwd<<<blocks(L * kv_dim), threads, 0, s>>>(
                        train.dk_ctx_l.p, train.dv_flat.p, rope.p, L, kv, d);
                    check(cudaMemsetAsync(train.dk_pre.p, 0, size_t(L) * kv_dim * sizeof(float), s));
                    rms_head<true><<<blocks(L * kv * 32), threads, 0, s>>>(
                        ctx_k_pre_l, layer.k_norm.p, static_cast<float*>(nullptr),
                        train.dk_pre.p, nullptr, train.dv_flat.p, L * kv, d, eps);
                    linear_bwd(target, train.ctx_h.p, train.dk_pre.p, L,
                               layer.k_proj, train.dctx_h.p, true, true);

                    dflash_ctx_v_unpack_bwd<<<blocks(L * kv_dim), threads, 0, s>>>(
                        train.dv_ctx_l.p, train.dv_flat.p, L, kv, d);
                    linear_bwd(target, train.ctx_h.p, train.dv_flat.p, L,
                               layer.v_proj, train.dctx_h.p, true, true);
                }
            }
            if (L > 0 && fc.has_lora && lora_enabled) {
                check(cudaMemsetAsync(train.dctx_fc_out.p, 0, size_t(L) * h * sizeof(float), s));
                rms<true><<<L, threads, 0, s>>>(
                    train.ctx_fc_out.p, hidden_norm.p, static_cast<float*>(nullptr),
                    train.dctx_fc_out.p, nullptr, train.dctx_h.p, h, eps);
                linear_bwd(target, train.ctx_f32.p, train.dctx_fc_out.p, L,
                           fc, nullptr, false, false);
            }
        }

        check(cudaMemcpyAsync(train.row_loss_host.data(), train.row_loss_dev.p,
                              size_t(N) * sizeof(float), cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(train.row_correct_host.data(), train.row_correct_dev.p,
                              size_t(N) * sizeof(int), cudaMemcpyDeviceToHost, s));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));

        double total_weighted_loss = 0.0;
        std::fill_n(out_slot_correct, B - 1, 0);
        std::fill_n(out_slot_total, B - 1, 0);
        for (int i = 0; i < N; ++i) {
            if (labels[i] >= 0 && weights[i] > 0.f) {
                total_weighted_loss += double(train.row_loss_host[i]);
                int slot = i % B;
                if (slot >= 1) {
                    out_slot_total[slot - 1] += 1;
                    out_slot_correct[slot - 1] += train.row_correct_host[i];
                }
            }
        }
        *out_loss = float(total_weighted_loss / weight_sum);
    }

    void optimizer_step(Decoder& target, float lr, float wd, float clip, float* out_grad_norm) {
        require(lora_count > 0, "DFlash LoRA not initialized");
        require(std::isfinite(lr) && lr > 0.f && std::isfinite(wd) && wd >= 0.f &&
                std::isfinite(clip) && clip >= 0.f, "Invalid DFlash optimizer arguments");
        auto s = target.stream;
        float norm = 0.f;
        check(cublasSnrm2(target.blas, lora_count, lora_grads.p, 1, &norm));
        require(std::isfinite(norm), "Nonfinite DFlash gradient norm");
        if (clip > 0.f && norm > clip) {
            const float factor = clip / norm;
            check(cublasSscal(target.blas, lora_count, &factor, lora_grads.p, 1));
        }
        if (out_grad_norm) *out_grad_norm = norm;
        group_step<<<1, 1, 0, s>>>(lora_step_dev.p, lora_scale_buf.p, lr);
        adamw<<<blocks(lora_count), threads, 0, s>>>(
            lora_params.p, lora_grads.p, lora_m.p, lora_v.p,
            0, lora_count, lora_scale_buf.p, lr, wd);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
    }

    void reset() { kv_len = 0; }

    void ingest_ctx_locked(Decoder& target, int ctx_len) {
        require(ctx_len >= 0 && ctx_len <= target.tap_last_rows, "Invalid DFlash ctx_len");
        require(kv_len + ctx_len <= cache_time, "DFlash KV cache capacity exceeded");
        auto s = target.stream;
        const size_t layer_stride = size_t(kv) * cache_time * d;
        const int tap_width = num_tap * h;
        for (int off = 0; off < ctx_len; off += kCtxChunk) {
            const int c = std::min(kCtxChunk, ctx_len - off);
            const int ctx_elems = c * tap_width;
            bf16_to_f32<<<blocks(ctx_elems), threads, 0, s>>>(
                target.tap_buf.p + size_t(off) * tap_width, ctx_f32.p, ctx_elems);
            infer_matrix(target, ctx_f32.p, c, fc, ctx_h.p);
            rms<false><<<c, threads, 0, s>>>(ctx_h.p, hidden_norm.p, ctx_h.p, nullptr, nullptr, nullptr, h, eps);
            for (int l = 0; l < depth; ++l) {
                const auto& layer = *layers[l];
                infer_matrix(target, ctx_h.p, c, layer.k_proj, ctx_k.p);
                rms_head<false><<<blocks(c * kv * 32), threads, 0, s>>>(
                    ctx_k.p, layer.k_norm.p, ctx_k.p, nullptr, nullptr, nullptr, c * kv, d, eps);
                infer_matrix(target, ctx_h.p, c, layer.v_proj, ctx_v.p);
                if (bf16) {
                    kv_write_kv<BF><<<blocks(c * kv * d), threads, 0, s>>>(
                        ctx_k.p, ctx_v.p,
                        kv_k16.p + size_t(l) * layer_stride,
                        kv_v16.p + size_t(l) * layer_stride,
                        rope.p, c, kv_len + off, cache_time, kv, d, nullptr);
                } else {
                    kv_write_kv<float><<<blocks(c * kv * d), threads, 0, s>>>(
                        ctx_k.p, ctx_v.p,
                        kv_k32.p + size_t(l) * layer_stride,
                        kv_v32.p + size_t(l) * layer_stride,
                        rope.p, c, kv_len + off, cache_time, kv, d, nullptr);
                }
            }
        }
        kv_len += ctx_len;
    }

    void ingest_ctx(Decoder& target, int ctx_len) {
        check_all_loaded();
        ingest_ctx_locked(target, ctx_len);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(target.stream));
    }

    void prepare_step_buffers(Decoder& target, int B) {
        kv_pos_dev.reserve(1);
        out_tokens_dev.reserve(kMaxB);
        target.ensure_kv_buffers(std::max(B, 1), std::max(B, 1));
        target.ensure_marlin_weights();
        if (target.tokens.capacity < size_t(B)) {
            target.tokens.reserve(size_t(Decoder::kMaxVerifyTokens));
        }
        if (lora_enabled && lora_rank > 0) {
            lora_mid.reserve(size_t(B) * size_t(lora_rank));
        }
        size_t max_in_cols = size_t(std::max(h, std::max(ff, q_dim)));
        tmp_in16.reserve(size_t(std::max(B, 1)) * max_in_cols);
    }

    void launch_step_noise_and_head(Decoder& target, int B, bool greedy_argmax) {
        auto s = target.stream;
        const size_t layer_stride = size_t(kv) * cache_time * d;
        const int bh = B * h;
        const size_t smem_bytes = size_t(16 + 8 * d) * sizeof(float);
        const auto& embed_param = target.params.at(0);
        if (embed_param.tensor.codes) {
            gather_nf4<<<blocks(bh), threads, 0, s>>>(
                target.tokens.p, embed_param.tensor.codes, embed_param.tensor.absmax, noise_x.p, bh, h);
        } else if (embed_param.tensor.low) {
            gather_bf16<<<blocks(bh), threads, 0, s>>>(
                target.tokens.p, embed_param.tensor.low, noise_x.p, bh, h);
        } else {
            embed<false><<<blocks(bh), threads, 0, s>>>(
                target.tokens.p, embed_param.tensor.x, noise_x.p, bh, h);
        }
        for (int l = 0; l < depth; ++l) {
            const auto& layer = *layers[l];
            rms<false><<<B, threads, 0, s>>>(noise_x.p, layer.in_norm.p, noise_norm.p, nullptr, nullptr, nullptr, h, eps);
            infer_matrix(target, noise_norm.p, B, layer.q_proj, noise_q.p);
            rms_head<false><<<blocks(B * heads * 32), threads, 0, s>>>(
                noise_q.p, layer.q_norm.p, noise_q.p, nullptr, nullptr, nullptr, B * heads, d, eps);
            infer_matrix(target, noise_norm.p, B, layer.k_proj, noise_k.p);
            rms_head<false><<<blocks(B * kv * 32), threads, 0, s>>>(
                noise_k.p, layer.k_norm.p, noise_k.p, nullptr, nullptr, nullptr, B * kv, d, eps);
            infer_matrix(target, noise_norm.p, B, layer.v_proj, noise_v.p);

            kv_rotate_q<<<blocks(B * heads * d), threads, 0, s>>>(
                noise_q.p, noise_q_rot.p, rope.p, B, 0, heads, d, kv_pos_dev.p);
            if (bf16) {
                BF* k_layer = kv_k16.p + size_t(l) * layer_stride;
                BF* v_layer = kv_v16.p + size_t(l) * layer_stride;
                kv_write_kv<BF><<<blocks(B * kv * d), threads, 0, s>>>(
                    noise_k.p, noise_v.p, k_layer, v_layer, rope.p, B, 0, cache_time, kv, d, kv_pos_dev.p);
                kv_attention<BF, false><<<dim3(B, heads), threads, smem_bytes, s>>>(
                    noise_q_rot.p, k_layer, v_layer, noise_q.p, B, 0, cache_time, heads, kv, d, kv_pos_dev.p);
            } else {
                float* k_layer = kv_k32.p + size_t(l) * layer_stride;
                float* v_layer = kv_v32.p + size_t(l) * layer_stride;
                kv_write_kv<float><<<blocks(B * kv * d), threads, 0, s>>>(
                    noise_k.p, noise_v.p, k_layer, v_layer, rope.p, B, 0, cache_time, kv, d, kv_pos_dev.p);
                kv_attention<float, false><<<dim3(B, heads), threads, smem_bytes, s>>>(
                    noise_q_rot.p, k_layer, v_layer, noise_q.p, B, 0, cache_time, heads, kv, d, kv_pos_dev.p);
            }
            infer_matrix(target, noise_q.p, B, layer.o_proj, noise_norm.p);
            add_rms<<<B, threads, 0, s>>>(noise_x.p, noise_norm.p, layer.post_norm.p, noise_norm.p, h, eps);
            const bool can_fuse_mlp = (B >= 2 && B <= Decoder::kMaxVerifyTokens)
                && layer.gate_proj.codes.p && layer.gate_proj.marlin
                && layer.up_proj.codes.p && layer.up_proj.marlin
                && !(lora_enabled && (layer.gate_proj.has_lora || layer.up_proj.has_lora));
            if (can_fuse_mlp) {
                nf4::launch_gemm_marlin_gate_up_swiglu(
                    reinterpret_cast<const unsigned*>(layer.gate_proj.codes.p), layer.gate_proj.absmax.p,
                    reinterpret_cast<const unsigned*>(layer.up_proj.codes.p), layer.up_proj.absmax.p,
                    noise_norm.p, noise_gate.p, B, ff, h, s);
            } else {
                infer_matrix(target, noise_norm.p, B, layer.gate_proj, noise_gate.p);
                infer_matrix(target, noise_norm.p, B, layer.up_proj, noise_up.p);
                const int mlp_n = B * ff;
                swiglu<false><<<blocks(mlp_n), threads, 0, s>>>(
                    noise_gate.p, noise_up.p, noise_gate.p, nullptr, nullptr, nullptr, mlp_n);
            }
            infer_matrix(target, noise_gate.p, B, layer.down_proj, noise_norm.p);
            add<<<blocks(bh), threads, 0, s>>>(noise_x.p, noise_norm.p, noise_x.p, bh);
        }

        const int draft_n = B - 1;
        rms<false><<<draft_n, threads, 0, s>>>(
            noise_x.p + h, final_norm.p, noise_norm.p, nullptr, nullptr, nullptr, h, eps);
        const auto& head_param = target.params.at(target.tied_head ? 0 : target.params.size() - 1);
        target.infer_linear(noise_norm.p, draft_n, target.h, target.vocab, head_param, target.kv_logits.p);
        if (greedy_argmax) {
            argmax_rows<<<draft_n, threads, 0, s>>>(target.kv_logits.p, out_tokens_dev.p, target.vocab);
        }
    }

    void launch_step_greedy_graph(Decoder& target, int B) {
        auto s = target.stream;
        if (step_graphs[B] && step_graph_lora[B] != lora_enabled) {
            cudaGraphExecDestroy(step_graphs[B]);
            step_graphs[B] = nullptr;
            step_warmed[B] = false;
        }
        if (step_graphs[B]) {
            check(cudaGraphLaunch(step_graphs[B], s));
        } else if (!step_warmed[B]) {
            launch_step_noise_and_head(target, B, true);
            step_warmed[B] = true;
        } else {
            cudaGraph_t recorded = nullptr;
            check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            try {
                launch_step_noise_and_head(target, B, true);
            } catch (...) {
                cudaStreamEndCapture(s, &recorded);
                if (recorded) cudaGraphDestroy(recorded);
                throw;
            }
            check(cudaStreamEndCapture(s, &recorded));
            auto status = cudaGraphInstantiate(&step_graphs[B], recorded, 0);
            cudaGraphDestroy(recorded);
            check(status);
            step_graph_lora[B] = lora_enabled;
            check(cudaGraphLaunch(step_graphs[B], s));
        }
    }

    void step(Decoder& target, int ctx_len, const int* block_ids, int block_size,
              int* out_tokens, float* out_logits) {
        check_all_loaded();
        require(block_ids && block_size >= 2 && block_size <= kMaxB, "Invalid DFlash block_size");
        require(out_tokens || out_logits, "DFlash step requires an output buffer");
        require(ctx_len >= 0 && ctx_len <= target.tap_last_rows, "Invalid DFlash ctx_len");
        require(kv_len + ctx_len == target.kv_len, "DFlash KV length out of sync with target");
        require(target.kv_len + block_size <= cache_time, "DFlash KV cache capacity exceeded");
        for (int i = 0; i < block_size; ++i)
            require(block_ids[i] >= 0 && block_ids[i] < target.vocab, "Invalid DFlash block token id");

        auto s = target.stream;
        const int B = block_size;
        const int draft_n = B - 1;
        if (out_tokens && !out_logits && !target.params.at(0).tensor.host_table && target.decode_graph_enabled) {
            prepare_step_buffers(target, B);
            ingest_ctx_locked(target, ctx_len);
            kv_pos_stage = kv_len;
            check(cudaMemcpyAsync(target.tokens.p, block_ids, size_t(B) * sizeof(int),
                                  cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(kv_pos_dev.p, &kv_pos_stage, sizeof(int),
                                  cudaMemcpyHostToDevice, s));
            launch_step_greedy_graph(target, B);
            check(cudaMemcpyAsync(out_tokens_host, out_tokens_dev.p,
                                  size_t(draft_n) * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaGetLastError());
            check(cudaStreamSynchronize(s));
            std::memcpy(out_tokens, out_tokens_host, size_t(draft_n) * sizeof(int));
            return;
        }

        const size_t layer_stride = size_t(kv) * cache_time * d;

        // Phase 1: fill permanent K_ctx/V_ctx in bounded chunks for all layers.
        ingest_ctx_locked(target, ctx_len);

        // Phase 2: non-causal block-diffusion forward on the B noise tokens.
        const int start = kv_len;
        const int bh = B * h;
        const size_t smem_bytes = size_t(16 + 8 * d) * sizeof(float);
        target.embed_tokens_into(block_ids, B, noise_x.p);
        for (int l = 0; l < depth; ++l) {
            const auto& layer = *layers[l];
            rms<false><<<B, threads, 0, s>>>(noise_x.p, layer.in_norm.p, noise_norm.p, nullptr, nullptr, nullptr, h, eps);
            infer_matrix(target, noise_norm.p, B, layer.q_proj, noise_q.p);
            rms_head<false><<<blocks(B * heads * 32), threads, 0, s>>>(
                noise_q.p, layer.q_norm.p, noise_q.p, nullptr, nullptr, nullptr, B * heads, d, eps);
            infer_matrix(target, noise_norm.p, B, layer.k_proj, noise_k.p);
            rms_head<false><<<blocks(B * kv * 32), threads, 0, s>>>(
                noise_k.p, layer.k_norm.p, noise_k.p, nullptr, nullptr, nullptr, B * kv, d, eps);
            infer_matrix(target, noise_norm.p, B, layer.v_proj, noise_v.p);

            kv_rotate_q<<<blocks(B * heads * d), threads, 0, s>>>(
                noise_q.p, noise_q_rot.p, rope.p, B, start, heads, d, nullptr);
            if (bf16) {
                BF* k_layer = kv_k16.p + size_t(l) * layer_stride;
                BF* v_layer = kv_v16.p + size_t(l) * layer_stride;
                kv_write_kv<BF><<<blocks(B * kv * d), threads, 0, s>>>(
                    noise_k.p, noise_v.p, k_layer, v_layer, rope.p, B, start, cache_time, kv, d, nullptr);
                kv_attention<BF, false><<<dim3(B, heads), threads, smem_bytes, s>>>(
                    noise_q_rot.p, k_layer, v_layer, noise_q.p, B, start, cache_time, heads, kv, d, nullptr);
            } else {
                float* k_layer = kv_k32.p + size_t(l) * layer_stride;
                float* v_layer = kv_v32.p + size_t(l) * layer_stride;
                kv_write_kv<float><<<blocks(B * kv * d), threads, 0, s>>>(
                    noise_k.p, noise_v.p, k_layer, v_layer, rope.p, B, start, cache_time, kv, d, nullptr);
                kv_attention<float, false><<<dim3(B, heads), threads, smem_bytes, s>>>(
                    noise_q_rot.p, k_layer, v_layer, noise_q.p, B, start, cache_time, heads, kv, d, nullptr);
            }
            infer_matrix(target, noise_q.p, B, layer.o_proj, noise_norm.p);
            add<<<blocks(bh), threads, 0, s>>>(noise_x.p, noise_norm.p, noise_x.p, bh);

            rms<false><<<B, threads, 0, s>>>(noise_x.p, layer.post_norm.p, noise_norm.p, nullptr, nullptr, nullptr, h, eps);
            infer_matrix(target, noise_norm.p, B, layer.gate_proj, noise_gate.p);
            infer_matrix(target, noise_norm.p, B, layer.up_proj, noise_up.p);
            const int mlp_n = B * ff;
            swiglu<false><<<blocks(mlp_n), threads, 0, s>>>(
                noise_gate.p, noise_up.p, noise_gate.p, nullptr, nullptr, nullptr, mlp_n);
            infer_matrix(target, noise_gate.p, B, layer.down_proj, noise_norm.p);
            add<<<blocks(bh), threads, 0, s>>>(noise_x.p, noise_norm.p, noise_x.p, bh);
        }

        // Phase 3: final norm + shared target lm_head on rows 1..B-1.
        // Note: kv_len stays at `start`, discarding noise K/V at start..start+B-1.
        target.ensure_kv_buffers(std::max(draft_n, 1), std::max(draft_n, 1));
        rms<false><<<draft_n, threads, 0, s>>>(
            noise_x.p + h, final_norm.p, noise_norm.p, nullptr, nullptr, nullptr, h, eps);
        target.project_lm_head(noise_norm.p, draft_n, target.kv_logits.p);

        if (out_tokens) {
            argmax_rows<<<draft_n, threads, 0, s>>>(target.kv_logits.p, out_tokens_dev.p, target.vocab);
            check(cudaMemcpyAsync(out_tokens_host, out_tokens_dev.p,
                                  size_t(draft_n) * sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        if (out_logits) {
            check(cudaMemcpyAsync(target.kv_logits_host, target.kv_logits.p,
                                  size_t(draft_n) * size_t(target.vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, s));
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        if (out_tokens) std::memcpy(out_tokens, out_tokens_host, size_t(draft_n) * sizeof(int));
        if (out_logits) {
            std::memcpy(out_logits, target.kv_logits_host,
                        size_t(draft_n) * size_t(target.vocab) * sizeof(float));
        }
    }

    void draft_and_verify_greedy(Decoder& target, int ctx_len, int cur_token, int mask_token_id,
                                 int block_size, int* out_draft_tokens, int* out_verify_tokens) {
        check_all_loaded();
        require(out_draft_tokens && out_verify_tokens, "DFlash draft_and_verify_greedy requires outputs");
        require(target.batch == 1, "KV-cache generation requires batch=1");
        require(block_size >= 2 && block_size <= kMaxB, "Invalid DFlash block_size");
        require(ctx_len >= 0 && ctx_len <= target.tap_last_rows, "Invalid DFlash ctx_len");
        require(kv_len + ctx_len == target.kv_len, "DFlash KV length out of sync with target");
        require(target.kv_len > 0 && target.kv_len + block_size <= std::min(cache_time, target.time),
                "Call prefill first and stay within context length");
        require(cur_token >= 0 && cur_token < target.vocab, "Invalid cur_token");
        require(mask_token_id >= 0 && mask_token_id < target.vocab, "Invalid mask_token_id");

        int block_ids[kMaxB];
        block_ids[0] = cur_token;
        for (int i = 1; i < block_size; ++i) block_ids[i] = mask_token_id;
        const int draft_n = block_size - 1;

        if (!target.params.at(0).tensor.host_table && target.decode_graph_enabled) {
            auto s = target.stream;
            prepare_step_buffers(target, block_size);
            target.kv_verify_ids_dev.reserve(Decoder::kMaxVerifyTokens);
            if (!target.kv_verify_ids_host) {
                check(cudaMallocHost(&target.kv_verify_ids_host, size_t(Decoder::kMaxVerifyTokens) * sizeof(int)));
            }
            if (!target.tap_layers.empty()) {
                target.ensure_tap_buffer(block_size);
            }
            ingest_ctx_locked(target, ctx_len);
            kv_pos_stage = kv_len;
            check(cudaMemcpyAsync(target.tokens.p, block_ids, size_t(block_size) * sizeof(int),
                                  cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(kv_pos_dev.p, &kv_pos_stage, sizeof(int),
                                  cudaMemcpyHostToDevice, s));
            launch_step_greedy_graph(target, block_size);
            pack_verify_ids_kernel<<<1, 32, 0, s>>>(
                target.tokens.p, cur_token, out_tokens_dev.p, draft_n);
            if (!target.tap_layers.empty()) {
                target.zero_tap_offset_stage = 0;
                check(cudaMemcpyAsync(target.tap_row_offset_dev.p, &target.zero_tap_offset_stage,
                                      sizeof(int), cudaMemcpyHostToDevice, s));
                target.tap_last_rows = block_size;
            }
            check(cudaMemcpyAsync(target.kv_pos_dev.p, &target.kv_len, sizeof(int),
                                  cudaMemcpyHostToDevice, s));
            target.launch_verify_greedy_graph_or_eager(block_size);
            target.kv_len += block_size;
            check(cudaMemcpyAsync(out_tokens_host, out_tokens_dev.p,
                                  size_t(draft_n) * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaMemcpyAsync(target.kv_verify_ids_host, target.kv_verify_ids_dev.p,
                                  size_t(block_size) * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaGetLastError());
            check(cudaStreamSynchronize(s));
            std::memcpy(out_draft_tokens, out_tokens_host, size_t(draft_n) * sizeof(int));
            std::memcpy(out_verify_tokens, target.kv_verify_ids_host, size_t(block_size) * sizeof(int));
            return;
        }

        step(target, ctx_len, block_ids, block_size, out_draft_tokens, nullptr);
        int verify_ids[kMaxB];
        verify_ids[0] = cur_token;
        for (int i = 0; i < draft_n; ++i) verify_ids[1 + i] = out_draft_tokens[i];
        target.verify_step_greedy(verify_ids, block_size, out_verify_tokens);
    }
};
