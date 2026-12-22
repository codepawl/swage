// SPDX-License-Identifier: MIT
// Native DFlash block-diffusion speculative draft engine.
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

    size_t numel() const { return size_t(rows) * size_t(cols); }
};

struct DFlashEngine {
    static constexpr int kCtxChunk = 64;
    static constexpr int kMaxB = Decoder::kMaxVerifyTokens;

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
    int* out_tokens_host = nullptr;

    // Optional per-tensor loading flags for 1D norm vectors.
    bool hidden_norm_loaded = false;
    bool final_norm_loaded = false;
    std::vector<std::array<bool, 4>> layer_norm_loaded;

    ~DFlashEngine() {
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
            if ((mat.rows % 8) == 0 && (mat.cols % 128) == 0) {
                const size_t strip_bytes = size_t(4) * mat.cols;
                const size_t num_row_tiles = size_t(mat.rows >> 3);
                const size_t stage_bytes = cap * sizeof(BF);
                const size_t max_strips = std::min(num_row_tiles, stage_bytes / strip_bytes);
                if (max_strips > 0) {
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
            }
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

    void load_tensor(Decoder& target, int idx, const void* data, int count, int elem_bytes) {
        const int total_tensors = 3 + depth * 11;
        require(idx >= 0 && idx < total_tensors, "Invalid DFlash tensor index");
        finalized = false;
        if (idx == 0) {
            upload_matrix(target, fc, data, count, elem_bytes);
            return;
        }
        if (idx == 1) {
            upload_norm(target, hidden_norm, hidden_norm_loaded, data, count, elem_bytes);
            return;
        }
        if (idx == 2 + depth * 11) {
            upload_norm(target, final_norm, final_norm_loaded, data, count, elem_bytes);
            return;
        }
        int rel = idx - 2;
        int l = rel / 11;
        int slot = rel % 11;
        auto& layer = *layers[l];
        auto& flags = layer_norm_loaded[l];
        switch (slot) {
            case 0: upload_norm(target, layer.in_norm, flags[0], data, count, elem_bytes); break;
            case 1: upload_matrix(target, layer.q_proj, data, count, elem_bytes); break;
            case 2: upload_norm(target, layer.q_norm, flags[1], data, count, elem_bytes); break;
            case 3: upload_matrix(target, layer.k_proj, data, count, elem_bytes); break;
            case 4: upload_norm(target, layer.k_norm, flags[2], data, count, elem_bytes); break;
            case 5: upload_matrix(target, layer.v_proj, data, count, elem_bytes); break;
            case 6: upload_matrix(target, layer.o_proj, data, count, elem_bytes); break;
            case 7: upload_norm(target, layer.post_norm, flags[3], data, count, elem_bytes); break;
            case 8: upload_matrix(target, layer.gate_proj, data, count, elem_bytes); break;
            case 9: upload_matrix(target, layer.up_proj, data, count, elem_bytes); break;
            case 10: upload_matrix(target, layer.down_proj, data, count, elem_bytes); break;
            default: require(false, "Invalid DFlash tensor slot");
        }
    }

    void infer_matrix(Decoder& target, const float* in, int m, const DFlashMatrix& mat, float* out) {
        auto s = target.stream;
        if (mat.codes.p) {
            if (mat.marlin) {
                if (m == 1) {
                    nf4::gemv_marlin<<<((mat.rows >> 3) + 3) / 4, 128, 0, s>>>(
                        reinterpret_cast<const uint4*>(mat.codes.p), mat.absmax.p, in, out, mat.rows, mat.cols);
                    return;
                }
                nf4::launch_gemm_marlin(
                    reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p, in, out, m, mat.rows, mat.cols, s);
                return;
            }
            if (m == 1 && (mat.cols % 64) == 0) {
                const unsigned* packed = reinterpret_cast<const unsigned*>(mat.codes.p);
                if (mat.rows > 1024)
                    nf4::gemv<8, true><<<(mat.rows + 31) / 32, 128, 0, s>>>(packed, mat.absmax.p, in, out, mat.rows, mat.cols);
                else
                    nf4::gemv<4, false><<<(mat.rows + 15) / 16, 128, 0, s>>>(packed, mat.absmax.p, in, out, mat.rows, mat.cols);
                return;
            }
            if (m >= 2 && m <= Decoder::kMaxVerifyTokens && (mat.cols % 64) == 0) {
                nf4::launch_gemm_small_m(
                    reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p, in, out, m, mat.rows, mat.cols, s);
                return;
            }
            Buffer<BF> expanded;
            size_t n = mat.numel();
            expanded.reserve(n);
            nf4::expand<<<blocks(int(n / 8)), threads, 0, s>>>(
                reinterpret_cast<const unsigned*>(mat.codes.p), mat.absmax.p,
                reinterpret_cast<uint4*>(expanded.p), int(n / 8));
            target.mixed_impl(true, false, mat.rows, m, mat.cols, expanded.p,
                              target.cast(in, tmp_in16.p, m * mat.cols), out);
            return;
        }
        if (mat.low.p) {
            target.mixed_impl(true, false, mat.rows, m, mat.cols, mat.low.p,
                              target.cast(in, tmp_in16.p, m * mat.cols), out);
            return;
        }
        target.gemm(true, false, mat.rows, m, mat.cols, mat.f32.p, const_cast<float*>(in), out);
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
        const size_t layer_stride = size_t(kv) * cache_time * d;

        // Phase 1: fill permanent K_ctx/V_ctx in bounded chunks for all layers.
        ingest_ctx_locked(target, ctx_len);

        // Phase 2: non-causal block-diffusion forward on the B noise tokens.
        const int start = kv_len;
        const int B = block_size;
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
        const int draft_n = B - 1;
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
};
