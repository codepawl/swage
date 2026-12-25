//! Native Qwen 3.5 Dense hybrid model loader, CUDA wrapper, and reference parity tests.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_void, CString};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Value};

use crate::config::Qwen35Config;
use crate::ffi::{check_status, NativeLib};

fn compute_partial_rope(length: usize, rotary_dim: usize, theta: f64) -> Vec<f32> {
    let half_dim = rotary_dim / 2;
    let mut table = vec![0.0f32; length * rotary_dim];
    for pos in 0..length {
        let row = &mut table[pos * rotary_dim..(pos + 1) * rotary_dim];
        for pair in 0..half_dim {
            let exponent = -((pair * 2) as f64) / (rotary_dim as f64);
            let angle = (pos as f64) * theta.powf(exponent);
            row[pair] = angle.cos() as f32;
            row[pair + half_dim] = angle.sin() as f32;
        }
    }
    table
}

fn discover_shards(base_dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = base_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&index_path)?)
            .with_context(|| format!("Invalid JSON in {}", index_path.display()))?;
        let map = parsed
            .get("weight_map")
            .and_then(Value::as_object)
            .context("Missing weight_map in model.safetensors.index.json")?;
        let mut names = BTreeSet::new();
        for value in map.values() {
            let shard_name = value
                .as_str()
                .context("Invalid shard name in weight_map")?;
            names.insert(shard_name.to_string());
        }
        if names.is_empty() {
            bail!("Empty weight_map in {}", index_path.display());
        }
        return Ok(names.into_iter().map(|name| base_dir.join(name)).collect());
    }
    let single = base_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let mut shards = Vec::new();
    for entry in fs::read_dir(base_dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        if name.starts_with("model") && name.ends_with(".safetensors") && entry.path().is_file() {
            shards.push(entry.path());
        }
    }
    shards.sort();
    if shards.is_empty() {
        bail!("No safetensors shards found in {}", base_dir.display());
    }
    Ok(shards)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mant = frac;
        let mut shift = -14i32;
        while (mant & 0x0400) == 0 {
            mant <<= 1;
            shift -= 1;
        }
        mant &= 0x03ff;
        let f32_exp = ((shift + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (mant << 13));
    }
    if exp == 31 {
        let f32_exp = 0xffu32 << 23;
        return f32::from_bits(sign | f32_exp | (frac << 13));
    }
    let f32_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

pub fn resolve_qwen35_lora_targets(spec: Option<&str>) -> Result<(Vec<String>, i32)> {
    const ALL_NAMES: [(&str, i32); 10] = [
        ("q_proj", 0),
        ("k_proj", 1),
        ("v_proj", 2),
        ("o_proj", 3),
        ("gate_proj", 4),
        ("up_proj", 5),
        ("down_proj", 6),
        ("in_proj_qkv", 7),
        ("in_proj_z", 8),
        ("out_proj", 9),
    ];
    let normalized = spec.unwrap_or("all").trim().to_ascii_lowercase();
    let chosen: Vec<&str> = match normalized.as_str() {
        "" | "all" => vec![
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
        ],
        "qv" => vec!["q_proj", "v_proj", "in_proj_qkv", "out_proj"],
        "attn" => vec!["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
        "mlp" => vec!["gate_proj", "up_proj", "down_proj"],
        custom => custom
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .collect(),
    };
    if chosen.is_empty() {
        bail!("LoRA targets cannot be empty");
    }
    let mut mask = 0i32;
    let mut names = Vec::new();
    for item in chosen {
        let Some(&(_, bit)) = ALL_NAMES.iter().find(|&&(name, _)| name == item) else {
            bail!(
                "Unsupported Qwen 3.5 LoRA target `{item}` (use qv, attn, mlp, all, or explicit names)"
            );
        };
        if (mask & (1 << bit)) == 0 {
            mask |= 1 << bit;
            names.push(item.to_string());
        }
    }
    Ok((names, mask))
}

fn qwen35_lora_slots(
    config: &Qwen35Config,
    rank: usize,
    target_mask: i32,
) -> Vec<(String, usize, usize, usize, usize)> {
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let query_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let lin_key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
    let lin_val_dim = config.linear_num_value_heads * config.linear_value_head_dim;
    let conv_dim = 2 * lin_key_dim + lin_val_dim;
    let mut offset = 0usize;
    let mut slots = Vec::new();
    let mut push_slot = |prefix: String, bit: i32, in_dim: usize, out_dim: usize| {
        if (target_mask & (1 << bit)) == 0 {
            return;
        }
        let offset_a = offset;
        offset += rank * in_dim;
        let offset_b = offset;
        offset += out_dim * rank;
        slots.push((prefix, in_dim, out_dim, offset_a, offset_b));
    };
    for layer_index in 0..config.num_hidden_layers {
        let base = format!("base_model.model.model.language_model.layers.{layer_index}");
        if config.layer_is_linear[layer_index] {
            push_slot(format!("{base}.linear_attn.in_proj_qkv"), 7, hidden, conv_dim);
            push_slot(format!("{base}.linear_attn.in_proj_z"), 8, hidden, lin_val_dim);
            push_slot(format!("{base}.linear_attn.out_proj"), 9, lin_val_dim, hidden);
        } else {
            push_slot(format!("{base}.self_attn.q_proj"), 0, hidden, 2 * query_dim);
            push_slot(format!("{base}.self_attn.k_proj"), 1, hidden, kv_dim);
            push_slot(format!("{base}.self_attn.v_proj"), 2, hidden, kv_dim);
            push_slot(format!("{base}.self_attn.o_proj"), 3, query_dim, hidden);
        }
        push_slot(format!("{base}.mlp.gate_proj"), 4, hidden, intermediate);
        push_slot(format!("{base}.mlp.up_proj"), 5, hidden, intermediate);
        push_slot(format!("{base}.mlp.down_proj"), 6, intermediate, hidden);
    }
    slots
}

pub struct Qwen35Model {
    library: Arc<NativeLib>,
    handle: *mut c_void,
    pub vocab: usize,
    pub max_time: usize,
    pub quantize_lm_head: bool,
}

impl Drop for Qwen35Model {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Some(close_fn) = self.library.qwen35_close {
                unsafe {
                    close_fn(self.handle);
                }
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Qwen35Model {
    #[cfg(test)]
    pub fn load(
        base_dir: &Path,
        config: &Qwen35Config,
        max_time: usize,
        use_nf4: bool,
        quantize_lm_head: bool,
        host_embeddings: bool,
        load_mtp: bool,
        lib_override: Option<&Path>,
    ) -> Result<Self> {
        Self::load_with_offload(
            base_dir,
            config,
            max_time,
            use_nf4,
            quantize_lm_head,
            host_embeddings,
            load_mtp,
            0,
            lib_override,
        )
    }

    pub fn load_with_offload(
        base_dir: &Path,
        config: &Qwen35Config,
        max_time: usize,
        use_nf4: bool,
        quantize_lm_head: bool,
        host_embeddings: bool,
        load_mtp: bool,
        host_layers: usize,
        lib_override: Option<&Path>,
    ) -> Result<Self> {
        Self::load_with_moe_offload_inner(
            base_dir,
            config,
            max_time,
            use_nf4,
            quantize_lm_head,
            host_embeddings,
            load_mtp,
            host_layers,
            0,
            lib_override,
            true,
            false,
        )
    }

    pub fn load_with_moe_offload(
        base_dir: &Path,
        config: &Qwen35Config,
        max_time: usize,
        use_nf4: bool,
        quantize_lm_head: bool,
        host_embeddings: bool,
        load_mtp: bool,
        host_layers: usize,
        expert_cache_slots: usize,
        lib_override: Option<&Path>,
    ) -> Result<Self> {
        Self::load_with_moe_offload_inner(
            base_dir,
            config,
            max_time,
            use_nf4,
            quantize_lm_head,
            host_embeddings,
            load_mtp,
            host_layers,
            expert_cache_slots,
            lib_override,
            true,
            true,
        )
    }

    fn load_with_moe_offload_inner(
        base_dir: &Path,
        config: &Qwen35Config,
        max_time: usize,
        use_nf4: bool,
        quantize_lm_head: bool,
        host_embeddings: bool,
        load_mtp: bool,
        host_layers: usize,
        expert_cache_slots: usize,
        lib_override: Option<&Path>,
        use_batch_experts: bool,
        allow_native_ggml: bool,
    ) -> Result<Self> {
        let library = NativeLib::load(lib_override)?;
        let load_fn = library
            .qwen35_load_tensor
            .context("Rebuild the native library for Qwen 3.5 support")?;
        if host_embeddings && config.tie_word_embeddings {
            bail!("--host-embeddings for Qwen 3.5 requires untied lm_head");
        }
        if host_layers > config.num_hidden_layers {
            bail!(
                "--host-layers ({host_layers}) exceeds num_hidden_layers ({})",
                config.num_hidden_layers
            );
        }
        if host_layers > 0 && !use_nf4 {
            bail!("--host-layers for Qwen 3.5 requires NF4 mode");
        }
        let effective_quant_head = use_nf4 && quantize_lm_head;
        let shape: [i32; 15] = [
            max_time as i32,
            config.hidden_size as i32,
            config.intermediate_size as i32,
            config.num_hidden_layers as i32,
            config.vocab_size as i32,
            config.num_attention_heads as i32,
            config.num_key_value_heads as i32,
            config.head_dim as i32,
            config.rotary_dim as i32,
            config.linear_num_key_heads as i32,
            config.linear_num_value_heads as i32,
            config.linear_key_head_dim as i32,
            config.linear_value_head_dim as i32,
            config.linear_conv_kernel_dim as i32,
            i32::from(config.tie_word_embeddings),
        ];
        let layer_flags: Vec<i32> = config
            .layer_is_linear
            .iter()
            .map(|&flag| i32::from(flag))
            .collect();
        let rope = compute_partial_rope(max_time, config.rotary_dim, config.rope_theta);

        let mut handle: *mut c_void = std::ptr::null_mut();
        let needs_v4 = !config.gated_q_proj
            || !config.rms_unit_offset
            || (config.is_moe() && !config.has_shared_expert)
            || config.mlp_act_mode != 0
            || config.has_attn_sinks
            || !config.qk_norm
            || config.sliding_window > 0;
        if needs_v4 {
            let create_v4 = library
                .qwen35_create_v4
                .context("Rebuild the native library for Qwen3-MoE / gpt-oss support")?;
            let sliding_flags: Vec<i32> = config
                .layer_is_sliding
                .iter()
                .map(|&flag| i32::from(flag))
                .collect();
            let sliding_ptr = if sliding_flags.len() == config.num_hidden_layers {
                sliding_flags.as_ptr()
            } else {
                std::ptr::null()
            };
            unsafe {
                check_status(create_v4(
                    &mut handle,
                    shape.as_ptr(),
                    layer_flags.as_ptr(),
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    i32::from(use_nf4),
                    i32::from(effective_quant_head),
                    i32::from(host_embeddings),
                    host_layers as i32,
                    config.num_experts as i32,
                    config.num_experts_per_tok as i32,
                    config.moe_intermediate_size as i32,
                    config.shared_expert_intermediate_size as i32,
                    expert_cache_slots as i32,
                    i32::from(config.gated_q_proj),
                    i32::from(config.rms_unit_offset),
                    i32::from(config.has_shared_expert),
                    config.mlp_act_mode,
                    i32::from(config.has_attn_sinks),
                    i32::from(config.qk_norm),
                    config.sliding_window as i32,
                    sliding_ptr,
                ))?;
            }
        } else if config.is_moe() {
            let create_v3 = library
                .qwen35_create_v3
                .context("Rebuild the native library for Qwen 3.5 MoE support")?;
            unsafe {
                check_status(create_v3(
                    &mut handle,
                    shape.as_ptr(),
                    layer_flags.as_ptr(),
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    i32::from(use_nf4),
                    i32::from(effective_quant_head),
                    i32::from(host_embeddings),
                    host_layers as i32,
                    config.num_experts as i32,
                    config.num_experts_per_tok as i32,
                    config.moe_intermediate_size as i32,
                    config.shared_expert_intermediate_size as i32,
                    expert_cache_slots as i32,
                ))?;
            }
        } else if let Some(create_v2) = library.qwen35_create_v2 {
            unsafe {
                check_status(create_v2(
                    &mut handle,
                    shape.as_ptr(),
                    layer_flags.as_ptr(),
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    i32::from(use_nf4),
                    i32::from(effective_quant_head),
                    i32::from(host_embeddings),
                    host_layers as i32,
                ))?;
            }
        } else if host_layers > 0 {
            bail!("Rebuild the native library for Qwen 3.5 host_layers offload support");
        } else {
            let create_fn = library
                .qwen35_create
                .context("Rebuild the native library for Qwen 3.5 support")?;
            unsafe {
                check_status(create_fn(
                    &mut handle,
                    shape.as_ptr(),
                    layer_flags.as_ptr(),
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    i32::from(use_nf4),
                    i32::from(effective_quant_head),
                    i32::from(host_embeddings),
                ))?;
            }
        }
        let model = Self {
            library,
            handle,
            vocab: config.vocab_size,
            max_time,
            quantize_lm_head: effective_quant_head,
        };
        let load_expert_fn = model.library.qwen35_load_expert_tensor;
        let load_expert_batch_fn = if use_batch_experts {
            model.library.qwen35_load_expert_batch
        } else {
            None
        };
        const EXPERT_BATCH: usize = 32;

        if crate::gguf::is_gguf_path(base_dir) {
            let gguf_file = crate::gguf::GgufFile::open(base_dir)?;
            let arch = gguf_file.architecture()?.to_string();
            let q35_layout = crate::gguf::qwen35_head_layout_from_file(&gguf_file)?;
            let mut entries: Vec<(String, &crate::gguf::GgufTensorInfo)> =
                crate::gguf::hf_tensor_map(&gguf_file).into_iter().collect();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            for (hf_name, info) in entries {
                if hf_name.starts_with("model.visual.") || (!load_mtp && hf_name.starts_with("mtp.")) {
                    continue;
                }
                if config.is_moe() {
                    let proj_kind = if hf_name.ends_with(".mlp.experts.gate_proj") {
                        Some(0i32)
                    } else if hf_name.ends_with(".mlp.experts.up_proj") {
                        Some(1i32)
                    } else if hf_name.ends_with(".mlp.experts.down_proj") {
                        Some(2i32)
                    } else {
                        None
                    };
                    if let Some(kind) = proj_kind {
                        if load_expert_batch_fn.is_none() && load_expert_fn.is_none() {
                            bail!("Rebuild the native library for Qwen 3.5 MoE expert loading");
                        }
                        let after = hf_name
                            .strip_prefix("model.language_model.layers.")
                            .context("Malformed MoE expert layer name")?;
                        let (layer_str, _) =
                            after.split_once('.').context("Malformed MoE expert layer index")?;
                        let layer_idx: i32 = layer_str.parse()?;
                        let num_experts = config.num_experts;
                        let expected_slice_elems =
                            config.hidden_size * config.moe_intermediate_size;
                        let mut bf16_batch = Vec::<u8>::new();
                        let mut f32_batch = Vec::<f32>::new();
                        let mut start_expert = 0usize;
                        while start_expert < num_experts {
                            let batch_len = EXPERT_BATCH.min(num_experts - start_expert);
                            let worker_count = std::thread::available_parallelism()
                                .map(|count| count.get())
                                .unwrap_or(4)
                                .min(8)
                                .min(batch_len);
                            if use_nf4 {
                                let slice_bytes = expected_slice_elems * 2;
                                bf16_batch.resize(batch_len * slice_bytes, 0u8);
                                let per_worker = (batch_len + worker_count - 1) / worker_count;
                                let mut worker_results = Vec::with_capacity(worker_count);
                                std::thread::scope(|scope| {
                                    let mut handles = Vec::with_capacity(worker_count);
                                    for (chunk_index, chunk) in bf16_batch
                                        .chunks_mut(per_worker * slice_bytes)
                                        .enumerate()
                                    {
                                        let chunk_start = start_expert + chunk_index * per_worker;
                                        let gguf_ref = &gguf_file;
                                        let info_ref = info;
                                        handles.push(scope.spawn(move || -> Result<()> {
                                            for (local_idx, dst) in
                                                chunk.chunks_exact_mut(slice_bytes).enumerate()
                                            {
                                                let count = gguf_ref.dequantize_slice_into_bf16(
                                                    info_ref,
                                                    chunk_start + local_idx,
                                                    num_experts,
                                                    dst,
                                                )?;
                                                if count != expected_slice_elems {
                                                    bail!(
                                                        "Unexpected MoE GGUF expert slice size: {count} vs {expected_slice_elems}"
                                                    );
                                                }
                                            }
                                            Ok(())
                                        }));
                                    }
                                    for handle in handles {
                                        worker_results.push(
                                            handle
                                                .join()
                                                .map_err(|_| anyhow::anyhow!("MoE GGUF dequant worker panicked"))?,
                                        );
                                    }
                                    Ok::<(), anyhow::Error>(())
                                })?;
                                for result in worker_results {
                                    result?;
                                }
                                if let Some(batch_fn) = load_expert_batch_fn {
                                    unsafe {
                                        check_status(batch_fn(
                                            model.handle,
                                            layer_idx,
                                            kind,
                                            start_expert as i32,
                                            batch_len as i32,
                                            bf16_batch.as_ptr() as *const c_void,
                                            expected_slice_elems,
                                            2,
                                        ))?;
                                    }
                                } else {
                                    let exp_fn = load_expert_fn.unwrap();
                                    for local_idx in 0..batch_len {
                                        let slice_ptr = bf16_batch
                                            [local_idx * slice_bytes..(local_idx + 1) * slice_bytes]
                                            .as_ptr()
                                            as *const c_void;
                                        unsafe {
                                            check_status(exp_fn(
                                                model.handle,
                                                layer_idx,
                                                (start_expert + local_idx) as i32,
                                                kind,
                                                slice_ptr,
                                                expected_slice_elems,
                                                2,
                                            ))?;
                                        }
                                    }
                                }
                            } else {
                                f32_batch.resize(batch_len * expected_slice_elems, 0.0f32);
                                let per_worker = (batch_len + worker_count - 1) / worker_count;
                                let mut worker_results = Vec::with_capacity(worker_count);
                                std::thread::scope(|scope| {
                                    let mut handles = Vec::with_capacity(worker_count);
                                    for (chunk_index, chunk) in f32_batch
                                        .chunks_mut(per_worker * expected_slice_elems)
                                        .enumerate()
                                    {
                                        let chunk_start = start_expert + chunk_index * per_worker;
                                        let gguf_ref = &gguf_file;
                                        let info_ref = info;
                                        handles.push(scope.spawn(move || -> Result<()> {
                                            for (local_idx, dst) in chunk
                                                .chunks_exact_mut(expected_slice_elems)
                                                .enumerate()
                                            {
                                                let count = gguf_ref.dequantize_slice_into_f32(
                                                    info_ref,
                                                    chunk_start + local_idx,
                                                    num_experts,
                                                    dst,
                                                )?;
                                                if count != expected_slice_elems {
                                                    bail!(
                                                        "Unexpected MoE GGUF expert slice size: {count} vs {expected_slice_elems}"
                                                    );
                                                }
                                            }
                                            Ok(())
                                        }));
                                    }
                                    for handle in handles {
                                        worker_results.push(
                                            handle
                                                .join()
                                                .map_err(|_| anyhow::anyhow!("MoE GGUF dequant worker panicked"))?,
                                        );
                                    }
                                    Ok::<(), anyhow::Error>(())
                                })?;
                                for result in worker_results {
                                    result?;
                                }
                                if let Some(batch_fn) = load_expert_batch_fn {
                                    unsafe {
                                        check_status(batch_fn(
                                            model.handle,
                                            layer_idx,
                                            kind,
                                            start_expert as i32,
                                            batch_len as i32,
                                            f32_batch.as_ptr() as *const c_void,
                                            expected_slice_elems,
                                            4,
                                        ))?;
                                    }
                                } else {
                                    let exp_fn = load_expert_fn.unwrap();
                                    for local_idx in 0..batch_len {
                                        let slice_ptr = f32_batch[local_idx * expected_slice_elems
                                            ..(local_idx + 1) * expected_slice_elems]
                                            .as_ptr()
                                            as *const c_void;
                                        unsafe {
                                            check_status(exp_fn(
                                                model.handle,
                                                layer_idx,
                                                (start_expert + local_idx) as i32,
                                                kind,
                                                slice_ptr,
                                                expected_slice_elems,
                                                4,
                                            ))?;
                                        }
                                    }
                                }
                            }
                            start_expert += batch_len;
                        }
                        continue;
                    }
                }
                let shape = info.hf_shape();
                let rows = shape.first().copied().unwrap_or(0);
                let cols = shape.get(1).copied().unwrap_or(1);
                let cname = CString::new(hf_name.as_str())?;
                let is_ggml_native_type = matches!(
                    info.ggml_type,
                    crate::gguf::GGML_TYPE_Q8_0
                        | crate::gguf::GGML_TYPE_Q4_K
                        | crate::gguf::GGML_TYPE_Q6_K
                        | crate::gguf::GGML_TYPE_MXFP4
                );
                let is_supported_q35_ggml_name = hf_name.ends_with(".mlp.gate_proj.weight")
                    || hf_name.ends_with(".mlp.up_proj.weight")
                    || hf_name.ends_with(".mlp.down_proj.weight")
                    || hf_name.ends_with(".mlp.shared_expert.gate_proj.weight")
                    || hf_name.ends_with(".mlp.shared_expert.up_proj.weight")
                    || hf_name.ends_with(".mlp.shared_expert.down_proj.weight")
                    || hf_name.ends_with(".self_attn.q_proj.weight")
                    || hf_name.ends_with(".self_attn.k_proj.weight")
                    || hf_name.ends_with(".self_attn.v_proj.weight")
                    || hf_name.ends_with(".self_attn.o_proj.weight")
                    || (!config.tie_word_embeddings && hf_name == "lm_head.weight")
                    || (q35_layout.is_none()
                        && (hf_name.ends_with(".linear_attn.in_proj_qkv.weight")
                            || hf_name.ends_with(".linear_attn.in_proj_z.weight")
                            || hf_name.ends_with(".linear_attn.out_proj.weight")));
                if allow_native_ggml
                    && host_layers == 0
                    && info.dims.len() == 2
                    && is_ggml_native_type
                    && is_supported_q35_ggml_name
                {
                    if let Some(load_ggml_fn) = model.library.qwen35_load_ggml {
                        let (block_elems, _) = crate::gguf::ggml_type_geometry(info.ggml_type)?;
                        if cols % block_elems == 0 {
                            let raw_bytes = gguf_file.tensor_bytes(info)?;
                            unsafe {
                                check_status(load_ggml_fn(
                                    model.handle,
                                    cname.as_ptr(),
                                    info.ggml_type as i32,
                                    raw_bytes.as_ptr() as *const c_void,
                                    raw_bytes.len(),
                                ))?;
                            }
                            continue;
                        }
                    }
                }
                if info.dims.len() == 1 || hf_name.ends_with(".linear_attn.conv1d.weight") {
                    let mut values = gguf_file.dequantize_to_f32(info)?;
                    crate::gguf::transform_qwen35_gguf_f32(&arch, &hf_name, &mut values)?;
                    if let Some(ref layout) = q35_layout {
                        crate::gguf::unpermute_qwen35_v_heads_f32(
                            &hf_name, &mut values, rows, cols, layout,
                        )?;
                    }
                    unsafe {
                        check_status(load_fn(
                            model.handle,
                            cname.as_ptr(),
                            values.as_ptr() as *const c_void,
                            values.len(),
                            4,
                        ))?;
                    }
                } else if use_nf4 {
                    let mut bf16_bytes = gguf_file.dequantize_to_bf16(info)?;
                    if let Some(ref layout) = q35_layout {
                        crate::gguf::unpermute_qwen35_v_heads_bf16(
                            &hf_name,
                            &mut bf16_bytes,
                            rows,
                            cols,
                            layout,
                        )?;
                    }
                    unsafe {
                        check_status(load_fn(
                            model.handle,
                            cname.as_ptr(),
                            bf16_bytes.as_ptr() as *const c_void,
                            bf16_bytes.len() / 2,
                            2,
                        ))?;
                    }
                } else {
                    let mut values = gguf_file.dequantize_to_f32(info)?;
                    if let Some(ref layout) = q35_layout {
                        crate::gguf::unpermute_qwen35_v_heads_f32(
                            &hf_name, &mut values, rows, cols, layout,
                        )?;
                    }
                    unsafe {
                        check_status(load_fn(
                            model.handle,
                            cname.as_ptr(),
                            values.as_ptr() as *const c_void,
                            values.len(),
                            4,
                        ))?;
                    }
                }
            }
            return Ok(model);
        }

        let quant_config = crate::pack::read_quant_config(base_dir)?;
        let packed_set: BTreeSet<String> = quant_config
            .as_ref()
            .map(|quant| quant.packed_tensors.iter().cloned().collect())
            .unwrap_or_default();
        let mut pending_codes = BTreeMap::<String, Vec<u8>>::new();
        let mut pending_scales = BTreeMap::<String, Vec<u8>>::new();
        let shards = discover_shards(base_dir)?;
        let mut converted_buffer = Vec::<u8>::new();
        for shard_path in shards {
            let file = File::open(&shard_path)
                .with_context(|| format!("Failed to open {}", shard_path.display()))?;
            let mmap = unsafe { Mmap::map(&file)? };
            let tensors = SafeTensors::deserialize(&mmap)?;
            for name in tensors.names() {
                if name.starts_with("model.visual.") || (!load_mtp && name.starts_with("mtp.")) {
                    continue;
                }
                if !packed_set.is_empty() {
                    if let Some(base_name) = name.strip_suffix(".nf4_codes") {
                        if packed_set.contains(base_name) {
                            let view = tensors.tensor(name)?;
                            if view.dtype() != Dtype::U8 {
                                bail!("Expected U8 dtype for packed tensor `{name}`");
                            }
                            pending_codes.insert(base_name.to_string(), view.data().to_vec());
                            if pending_scales.contains_key(base_name) {
                                let codes = pending_codes.remove(base_name).unwrap();
                                let scales = pending_scales.remove(base_name).unwrap();
                                let bf16_bytes = crate::pack::dequantize_nf4_64_to_bf16(&codes, &scales)?;
                                let count = bf16_bytes.len() / 2;
                                let cname = CString::new(base_name)?;
                                unsafe {
                                    check_status(load_fn(
                                        model.handle,
                                        cname.as_ptr(),
                                        bf16_bytes.as_ptr() as *const c_void,
                                        count,
                                        2,
                                    ))?;
                                }
                            }
                            continue;
                        }
                    } else if let Some(base_name) = name.strip_suffix(".nf4_scales") {
                        if packed_set.contains(base_name) {
                            let view = tensors.tensor(name)?;
                            if view.dtype() != Dtype::BF16 {
                                bail!("Expected BF16 dtype for packed scales `{name}`");
                            }
                            pending_scales.insert(base_name.to_string(), view.data().to_vec());
                            if pending_codes.contains_key(base_name) {
                                let codes = pending_codes.remove(base_name).unwrap();
                                let scales = pending_scales.remove(base_name).unwrap();
                                let bf16_bytes = crate::pack::dequantize_nf4_64_to_bf16(&codes, &scales)?;
                                let count = bf16_bytes.len() / 2;
                                let cname = CString::new(base_name)?;
                                unsafe {
                                    check_status(load_fn(
                                        model.handle,
                                        cname.as_ptr(),
                                        bf16_bytes.as_ptr() as *const c_void,
                                        count,
                                        2,
                                    ))?;
                                }
                            }
                            continue;
                        }
                    }
                }
                let view = tensors.tensor(name)?;
                if config.is_moe()
                    && (name.ends_with(".mlp.experts.gate_up_proj")
                        || name.ends_with(".mlp.experts.down_proj"))
                {
                    if load_expert_batch_fn.is_none() && load_expert_fn.is_none() {
                        bail!("Rebuild the native library for Qwen 3.5 MoE expert loading");
                    }
                    let stripped = name
                        .strip_prefix("model.language_model.layers.")
                        .or_else(|| name.strip_prefix("model.layers."))
                        .or_else(|| name.strip_prefix("layers."))
                        .context("Malformed safetensors MoE layer name")?;
                    let (layer_str, _) = stripped
                        .split_once('.')
                        .context("Malformed safetensors MoE layer index")?;
                    let layer_idx: i32 = layer_str.parse()?;
                    let (elem_bytes, raw_bytes) = match view.dtype() {
                        Dtype::BF16 => (2usize, view.data()),
                        Dtype::F32 => (4usize, view.data()),
                        other => bail!("Unsupported MoE expert dtype {other:?} for `{name}`"),
                    };
                    let per_mat_elems = config.hidden_size * config.moe_intermediate_size;
                    let per_mat_bytes = per_mat_elems * elem_bytes;
                    if name.ends_with(".mlp.experts.gate_up_proj") {
                        let expected = config.num_experts * 2 * per_mat_bytes;
                        if raw_bytes.len() != expected {
                            bail!(
                                "Unexpected gate_up_proj size for `{name}`: {} vs {expected}",
                                raw_bytes.len()
                            );
                        }
                        if let Some(batch_fn) = load_expert_batch_fn {
                            let mut gate_batch = Vec::<u8>::with_capacity(
                                EXPERT_BATCH.min(config.num_experts) * per_mat_bytes,
                            );
                            let mut up_batch = Vec::<u8>::with_capacity(
                                EXPERT_BATCH.min(config.num_experts) * per_mat_bytes,
                            );
                            let mut start_expert = 0usize;
                            while start_expert < config.num_experts {
                                let batch_len = EXPERT_BATCH.min(config.num_experts - start_expert);
                                gate_batch.clear();
                                up_batch.clear();
                                for local_idx in 0..batch_len {
                                    let expert_idx = start_expert + local_idx;
                                    let base = expert_idx * 2 * per_mat_bytes;
                                    gate_batch.extend_from_slice(&raw_bytes[base..base + per_mat_bytes]);
                                    up_batch.extend_from_slice(
                                        &raw_bytes[base + per_mat_bytes..base + 2 * per_mat_bytes],
                                    );
                                }
                                unsafe {
                                    check_status(batch_fn(
                                        model.handle,
                                        layer_idx,
                                        0,
                                        start_expert as i32,
                                        batch_len as i32,
                                        gate_batch.as_ptr() as *const c_void,
                                        per_mat_elems,
                                        elem_bytes as i32,
                                    ))?;
                                    check_status(batch_fn(
                                        model.handle,
                                        layer_idx,
                                        1,
                                        start_expert as i32,
                                        batch_len as i32,
                                        up_batch.as_ptr() as *const c_void,
                                        per_mat_elems,
                                        elem_bytes as i32,
                                    ))?;
                                }
                                start_expert += batch_len;
                            }
                        } else {
                            let exp_fn = load_expert_fn
                                .context("Rebuild the native library for Qwen 3.5 MoE expert loading")?;
                            for expert_idx in 0..config.num_experts {
                                let base = expert_idx * 2 * per_mat_bytes;
                                unsafe {
                                    check_status(exp_fn(
                                        model.handle,
                                        layer_idx,
                                        expert_idx as i32,
                                        0,
                                        raw_bytes[base..base + per_mat_bytes].as_ptr() as *const c_void,
                                        per_mat_elems,
                                        elem_bytes as i32,
                                    ))?;
                                    check_status(exp_fn(
                                        model.handle,
                                        layer_idx,
                                        expert_idx as i32,
                                        1,
                                        raw_bytes[base + per_mat_bytes..base + 2 * per_mat_bytes]
                                            .as_ptr()
                                            as *const c_void,
                                        per_mat_elems,
                                        elem_bytes as i32,
                                    ))?;
                                }
                            }
                        }
                    } else {
                        let expected = config.num_experts * per_mat_bytes;
                        if raw_bytes.len() != expected {
                            bail!(
                                "Unexpected down_proj size for `{name}`: {} vs {expected}",
                                raw_bytes.len()
                            );
                        }
                        if let Some(batch_fn) = load_expert_batch_fn {
                            let mut start_expert = 0usize;
                            while start_expert < config.num_experts {
                                let batch_len = EXPERT_BATCH.min(config.num_experts - start_expert);
                                let start_byte = start_expert * per_mat_bytes;
                                let end_byte = start_byte + batch_len * per_mat_bytes;
                                unsafe {
                                    check_status(batch_fn(
                                        model.handle,
                                        layer_idx,
                                        2,
                                        start_expert as i32,
                                        batch_len as i32,
                                        raw_bytes[start_byte..end_byte].as_ptr() as *const c_void,
                                        per_mat_elems,
                                        elem_bytes as i32,
                                    ))?;
                                }
                                start_expert += batch_len;
                            }
                        } else {
                            let exp_fn = load_expert_fn
                                .context("Rebuild the native library for Qwen 3.5 MoE expert loading")?;
                            for expert_idx in 0..config.num_experts {
                                let base = expert_idx * per_mat_bytes;
                                unsafe {
                                    check_status(exp_fn(
                                        model.handle,
                                        layer_idx,
                                        expert_idx as i32,
                                        2,
                                        raw_bytes[base..base + per_mat_bytes].as_ptr() as *const c_void,
                                        per_mat_elems,
                                        elem_bytes as i32,
                                    ))?;
                                }
                            }
                        }
                    }
                    continue;
                }
                // Support per-expert safetensors layout used by Qwen3-MoE / Mixtral:
                // `model.layers.<L>.mlp.experts.<E>.{gate,up,down}_proj.weight`
                if config.is_moe() && name.contains(".mlp.experts.") && name.ends_with("_proj.weight") {
                    let exp_fn = load_expert_fn
                        .context("Rebuild the native library for MoE expert loading")?;
                    let stripped = name
                        .strip_prefix("model.language_model.layers.")
                        .or_else(|| name.strip_prefix("model.layers."))
                        .or_else(|| name.strip_prefix("layers."))
                        .context("Malformed safetensors MoE layer name")?;
                    let (layer_str, rest) = stripped
                        .split_once('.')
                        .context("Malformed safetensors MoE layer index")?;
                    let layer_idx: i32 = layer_str.parse()?;
                    let exp_rest = rest
                        .strip_prefix("mlp.experts.")
                        .context("Malformed safetensors MoE expert prefix")?;
                    let (expert_str, proj_suffix) = exp_rest
                        .split_once('.')
                        .context("Malformed safetensors MoE expert index")?;
                    let expert_idx: i32 = expert_str.parse()?;
                    let proj_kind = match proj_suffix {
                        "gate_proj.weight" => 0i32,
                        "up_proj.weight" => 1i32,
                        "down_proj.weight" => 2i32,
                        other => bail!("Unexpected MoE expert tensor suffix `{other}` in `{name}`"),
                    };
                    let elem_count: usize = view.shape().iter().product();
                    let (data_ptr, elem_bytes) = match view.dtype() {
                        Dtype::BF16 => (view.data().as_ptr() as *const c_void, 2i32),
                        Dtype::F32 => (view.data().as_ptr() as *const c_void, 4i32),
                        Dtype::F16 => {
                            let raw = view.data();
                            converted_buffer.clear();
                            converted_buffer.reserve(elem_count * 4);
                            for chunk in raw.chunks_exact(2) {
                                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                                converted_buffer.extend_from_slice(&f16_bits_to_f32(bits).to_le_bytes());
                            }
                            (converted_buffer.as_ptr() as *const c_void, 4i32)
                        }
                        other => bail!("Unsupported dtype {other:?} for MoE expert tensor `{name}`"),
                    };
                    unsafe {
                        check_status(exp_fn(
                            model.handle,
                            layer_idx,
                            expert_idx,
                            proj_kind,
                            data_ptr,
                            elem_count,
                            elem_bytes,
                        ))?;
                    }
                    continue;
                }
                let count: usize = view.shape().iter().product();
                let (data_ptr, elem_bytes) = match view.dtype() {
                    Dtype::BF16 => (view.data().as_ptr() as *const c_void, 2i32),
                    Dtype::F32 => (view.data().as_ptr() as *const c_void, 4i32),
                    Dtype::F16 => {
                        let raw = view.data();
                        converted_buffer.clear();
                        converted_buffer.reserve(count * 4);
                        for chunk in raw.chunks_exact(2) {
                            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                            let float_val = f16_bits_to_f32(bits);
                            converted_buffer.extend_from_slice(&float_val.to_le_bytes());
                        }
                        (converted_buffer.as_ptr() as *const c_void, 4i32)
                    }
                    other => bail!("Unsupported dtype {other:?} for Qwen 3.5 tensor `{name}`"),
                };
                let cname = CString::new(name.as_str())?;
                unsafe {
                    check_status(load_fn(model.handle, cname.as_ptr(), data_ptr, count, elem_bytes))?;
                }
            }
        }
        if !pending_codes.is_empty() || !pending_scales.is_empty() {
            bail!("Incomplete NF4 packed tensor pair in Qwen 3.5 checkpoint");
        }
        Ok(model)
    }

    pub fn moe_cache_stats(&self) -> Option<(u64, u64, usize)> {
        let stats_fn = self.library.qwen35_moe_cache_stats?;
        let mut hits: u64 = 0;
        let mut misses: u64 = 0;
        let mut slots: i32 = 0;
        unsafe {
            check_status(stats_fn(self.handle, &mut hits, &mut misses, &mut slots)).ok()?;
        }
        Some((hits, misses, slots.max(0) as usize))
    }

    pub fn prefill(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let prefill_fn = self
            .library
            .qwen35_prefill
            .context("Rebuild the native library for Qwen 3.5 support")?;
        if tokens.is_empty() || tokens.len() > self.max_time {
            bail!("Invalid Qwen 3.5 prefill length {}", tokens.len());
        }
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(prefill_fn(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                output.as_mut_ptr(),
            ))?;
        }
        if output.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 prefill logits");
        }
        Ok(output)
    }

    pub fn prefill_append(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let append_fn = self
            .library
            .qwen35_prefill_append
            .context("Rebuild the native library for Qwen 3.5 support")?;
        if tokens.is_empty() || self.kv_len() + tokens.len() > self.max_time {
            bail!("Invalid Qwen 3.5 prefill_append length");
        }
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(append_fn(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                output.as_mut_ptr(),
            ))?;
        }
        if output.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 prefill_append logits");
        }
        Ok(output)
    }

    pub fn decode_step(&self, token_id: i32) -> Result<Vec<f32>> {
        let decode_fn = self
            .library
            .qwen35_decode_step
            .context("Rebuild the native library for Qwen 3.5 support")?;
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(decode_fn(self.handle, token_id, output.as_mut_ptr()))?;
        }
        if output.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 decode logits");
        }
        Ok(output)
    }

    pub fn has_batch_decode(&self) -> bool {
        self.library.qwen35_batch_fork.is_some() && self.library.qwen35_decode_batch.is_some()
    }

    pub fn has_ragged_batch_decode(&self) -> bool {
        self.library.qwen35_batch_load_slot.is_some()
            && self.library.qwen35_batch_save_slot.is_some()
            && self.library.qwen35_decode_batch_ragged.is_some()
    }

    pub fn has_state_snapshot(&self) -> bool {
        self.library.qwen35_state_bytes.is_some()
            && self.library.qwen35_state_save.is_some()
            && self.library.qwen35_state_restore.is_some()
    }

    pub fn set_kv_quant(&self, mode: i32) -> Result<()> {
        let func = self
            .library
            .qwen35_set_kv_quant
            .context("Rebuild the native library for Qwen 3.5 q8_0 KV cache")?;
        unsafe {
            check_status(func(self.handle, mode))?;
        }
        Ok(())
    }

    pub fn set_optimizer_mode(&self, mode: i32) -> Result<()> {
        let func = self
            .library
            .qwen35_set_optimizer_mode
            .context("Rebuild the native library for Qwen 3.5 8-bit AdamW")?;
        unsafe {
            check_status(func(self.handle, mode))?;
        }
        Ok(())
    }

    pub fn set_cpu_moe_layers(&self, count: usize) -> Result<()> {
        let func = self
            .library
            .qwen35_set_cpu_moe_layers
            .context("Rebuild the native library for --n-cpu-moe hybrid MoE")?;
        unsafe {
            check_status(func(self.handle, count as i32))?;
        }
        Ok(())
    }

    pub fn set_qat_mode(&self, mode: i32) -> Result<()> {
        let func = self
            .library
            .qwen35_set_qat_mode
            .context("Rebuild the native library for QAT")?;
        unsafe {
            check_status(func(self.handle, mode))?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn hidden_state(&self, tokens: &[i32], hidden_size: usize) -> Result<Vec<f32>> {
        let func = self
            .library
            .qwen35_hidden_state
            .context("Rebuild the native library for Qwen 3.5 hidden states")?;
        let mut out = vec![0.0f32; tokens.len() * hidden_size];
        unsafe {
            check_status(func(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                out.as_mut_ptr(),
            ))?;
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn prefill_embeds(&self, embeds: &[f32], seq_len: usize, hidden_size: usize) -> Result<Vec<f32>> {
        let func = self
            .library
            .qwen35_prefill_embeds
            .context("Rebuild the native library for Qwen 3.5 multimodal prefill_embeds")?;
        if embeds.len() != seq_len * hidden_size {
            bail!(
                "prefill_embeds size mismatch: expected {}, got {}",
                seq_len * hidden_size,
                embeds.len()
            );
        }
        let mut logits = vec![0.0f32; self.vocab];
        unsafe {
            check_status(func(
                self.handle,
                embeds.as_ptr(),
                seq_len as i32,
                logits.as_mut_ptr(),
            ))?;
        }
        Ok(logits)
    }

    pub fn state_save(&self, include_mtp: bool) -> Result<(Vec<u8>, usize, usize)> {
        let bytes_fn = self
            .library
            .qwen35_state_bytes
            .context("Rebuild the native library for Qwen 3.5 state snapshots")?;
        let save_fn = self
            .library
            .qwen35_state_save
            .context("Rebuild the native library for Qwen 3.5 state snapshots")?;
        let cur_len = self.kv_len();
        if cur_len == 0 {
            bail!("Cannot save empty Qwen 3.5 state snapshot");
        }
        // Pass max_time as upper bound for mtp_len when querying exact byte size, or use cur_len
        // (mtp_len is always <= cur_len).
        let mut needed: usize = 0;
        unsafe {
            check_status(bytes_fn(
                self.handle,
                cur_len as i32,
                cur_len as i32,
                i32::from(include_mtp),
                &mut needed,
            ))?;
        }
        let mut snapshot_bytes = vec![0u8; needed];
        let mut saved_kv_len: i32 = 0;
        let mut saved_mtp_len: i32 = 0;
        unsafe {
            check_status(save_fn(
                self.handle,
                snapshot_bytes.as_mut_ptr() as *mut c_void,
                snapshot_bytes.len(),
                i32::from(include_mtp),
                &mut saved_kv_len,
                &mut saved_mtp_len,
            ))?;
        }
        let mut exact_bytes: usize = 0;
        unsafe {
            check_status(bytes_fn(
                self.handle,
                saved_kv_len,
                saved_mtp_len,
                i32::from(include_mtp),
                &mut exact_bytes,
            ))?;
        }
        snapshot_bytes.truncate(exact_bytes);
        Ok((
            snapshot_bytes,
            saved_kv_len.max(0) as usize,
            saved_mtp_len.max(0) as usize,
        ))
    }

    pub fn has_single_pass_snapshot(&self) -> bool {
        self.library.qwen35_state_bytes.is_some()
            && self.library.qwen35_prefill_snap.is_some()
            && self.library.qwen35_prefill_append_snap.is_some()
    }

    pub fn prefill_with_snapshot(
        &self,
        ids: &[i32],
        snap_rel_len: usize,
    ) -> Result<(Vec<f32>, Vec<u8>, usize)> {
        let bytes_fn = self
            .library
            .qwen35_state_bytes
            .context("Rebuild the native library for Qwen 3.5 state snapshots")?;
        let prefill_fn = self
            .library
            .qwen35_prefill_snap
            .context("Rebuild the native library for Qwen 3.5 single-pass prefill snapshot")?;
        if ids.is_empty() || snap_rel_len == 0 || snap_rel_len >= ids.len() {
            bail!("Invalid Qwen 3.5 prefill_with_snapshot args len={} snap_rel_len={snap_rel_len}", ids.len());
        }
        let mut needed: usize = 0;
        unsafe {
            check_status(bytes_fn(self.handle, snap_rel_len as i32, 0, 0, &mut needed))?;
        }
        let mut snapshot = vec![0u8; needed];
        let mut logits = vec![0.0f32; self.vocab];
        unsafe {
            check_status(prefill_fn(
                self.handle,
                ids.as_ptr(),
                ids.len() as i32,
                snap_rel_len as i32,
                snapshot.as_mut_ptr() as *mut c_void,
                snapshot.len(),
                logits.as_mut_ptr(),
            ))?;
        }
        if logits.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 prefill_with_snapshot logits");
        }
        Ok((logits, snapshot, snap_rel_len))
    }

    pub fn prefill_append_with_snapshot(
        &self,
        ids: &[i32],
        snap_rel_len: usize,
    ) -> Result<(Vec<f32>, Vec<u8>, usize)> {
        let bytes_fn = self
            .library
            .qwen35_state_bytes
            .context("Rebuild the native library for Qwen 3.5 state snapshots")?;
        let append_fn = self
            .library
            .qwen35_prefill_append_snap
            .context("Rebuild the native library for Qwen 3.5 single-pass append snapshot")?;
        if ids.is_empty() || snap_rel_len == 0 || snap_rel_len >= ids.len() {
            bail!("Invalid Qwen 3.5 prefill_append_with_snapshot args len={} snap_rel_len={snap_rel_len}", ids.len());
        }
        let snap_kv_len = self.kv_len() + snap_rel_len;
        let mut needed: usize = 0;
        unsafe {
            check_status(bytes_fn(self.handle, snap_kv_len as i32, 0, 0, &mut needed))?;
        }
        let mut snapshot = vec![0u8; needed];
        let mut logits = vec![0.0f32; self.vocab];
        unsafe {
            check_status(append_fn(
                self.handle,
                ids.as_ptr(),
                ids.len() as i32,
                snap_rel_len as i32,
                snapshot.as_mut_ptr() as *mut c_void,
                snapshot.len(),
                logits.as_mut_ptr(),
            ))?;
        }
        if logits.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 prefill_append_with_snapshot logits");
        }
        Ok((logits, snapshot, snap_kv_len))
    }

    pub fn state_restore(
        &self,
        bytes: &[u8],
        new_kv_len: usize,
        include_mtp: bool,
        new_mtp_kv_len: usize,
    ) -> Result<()> {
        let restore_fn = self
            .library
            .qwen35_state_restore
            .context("Rebuild the native library for Qwen 3.5 state snapshots")?;
        unsafe {
            check_status(restore_fn(
                self.handle,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                new_kv_len as i32,
                i32::from(include_mtp),
                new_mtp_kv_len as i32,
            ))?;
        }
        Ok(())
    }

    pub fn batch_load_slot(&self, slot: usize, batch_size: usize) -> Result<()> {
        let load_fn = self
            .library
            .qwen35_batch_load_slot
            .context("Rebuild the native library for Qwen 3.5 ragged batched decode")?;
        if !(1..=16).contains(&batch_size) || slot >= batch_size {
            bail!("Invalid Qwen 3.5 batch_load_slot args slot={slot} batch_size={batch_size}");
        }
        unsafe {
            check_status(load_fn(self.handle, slot as i32, batch_size as i32))?;
        }
        Ok(())
    }

    pub fn batch_save_slot(&self, slot: usize) -> Result<()> {
        let save_fn = self
            .library
            .qwen35_batch_save_slot
            .context("Rebuild the native library for Qwen 3.5 ragged batched decode")?;
        unsafe {
            check_status(save_fn(self.handle, slot as i32))?;
        }
        Ok(())
    }

    pub fn decode_batch_ragged(&self, token_ids: &[i32], slot_active: &[i32]) -> Result<Vec<f32>> {
        let decode_fn = self
            .library
            .qwen35_decode_batch_ragged
            .context("Rebuild the native library for Qwen 3.5 ragged batched decode")?;
        let batch_size = token_ids.len();
        if !(1..=16).contains(&batch_size) || slot_active.len() != batch_size {
            bail!(
                "Invalid Qwen 3.5 decode_batch_ragged args len={} active_len={}",
                batch_size,
                slot_active.len()
            );
        }
        let mut output = vec![0.0f32; batch_size * self.vocab];
        unsafe {
            check_status(decode_fn(
                self.handle,
                token_ids.as_ptr(),
                slot_active.as_ptr(),
                batch_size as i32,
                output.as_mut_ptr(),
            ))?;
        }
        for (slot, &active) in slot_active.iter().enumerate() {
            if active != 0 {
                let slice = &output[slot * self.vocab..(slot + 1) * self.vocab];
                if slice.iter().any(|entry| !entry.is_finite()) {
                    bail!("Nonfinite Qwen 3.5 ragged batched decode logits in slot {slot}");
                }
            }
        }
        Ok(output)
    }

    pub fn batch_fork(&self, batch_size: usize) -> Result<()> {
        let fork_fn = self
            .library
            .qwen35_batch_fork
            .context("Rebuild the native library for Qwen 3.5 batched decode support")?;
        if !(1..=16).contains(&batch_size) {
            bail!("Qwen 3.5 batch_fork size must be between 1 and 16, got {batch_size}");
        }
        unsafe {
            check_status(fork_fn(self.handle, batch_size as i32))?;
        }
        Ok(())
    }

    pub fn decode_batch(&self, token_ids: &[i32]) -> Result<Vec<f32>> {
        let decode_fn = self
            .library
            .qwen35_decode_batch
            .context("Rebuild the native library for Qwen 3.5 batched decode support")?;
        let batch_size = token_ids.len();
        if !(1..=16).contains(&batch_size) {
            bail!("Qwen 3.5 decode_batch size must be between 1 and 16, got {batch_size}");
        }
        let mut output = vec![0.0f32; batch_size * self.vocab];
        unsafe {
            check_status(decode_fn(
                self.handle,
                token_ids.as_ptr(),
                batch_size as i32,
                output.as_mut_ptr(),
            ))?;
        }
        if output.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 batched decode logits");
        }
        Ok(output)
    }

    pub fn kv_len(&self) -> usize {
        self.library
            .qwen35_kv_len
            .map(|len_fn| unsafe { len_fn(self.handle).max(0) as usize })
            .unwrap_or(0)
    }

    pub fn has_mtp(&self) -> bool {
        self.library
            .qwen35_has_mtp
            .map(|has_fn| unsafe { has_fn(self.handle) != 0 })
            .unwrap_or(false)
    }

    pub fn mtp_step_greedy(&self, cur_token: i32, draft_k: usize) -> Result<(Vec<i32>, usize, i32)> {
        let step_fn = self
            .library
            .qwen35_mtp_step_greedy
            .context("Rebuild the native library for Qwen 3.5 MTP support")?;
        if !(1..=4).contains(&draft_k) {
            bail!("Qwen 3.5 MTP draft_k must be between 1 and 4");
        }
        let mut draft_ids = vec![0i32; draft_k];
        let mut accepted = 0i32;
        let mut bonus = 0i32;
        unsafe {
            check_status(step_fn(
                self.handle,
                cur_token,
                draft_k as i32,
                draft_ids.as_mut_ptr(),
                &mut accepted,
                &mut bonus,
            ))?;
        }
        Ok((draft_ids, accepted.max(0) as usize, bonus))
    }

    pub fn mtp_draft_logits(&self, token_id: i32, step_idx: usize) -> Result<Vec<f32>> {
        let draft_fn = self
            .library
            .qwen35_mtp_draft_logits
            .context("Rebuild the native library for Qwen 3.5 MTP support")?;
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(draft_fn(
                self.handle,
                token_id,
                step_idx as i32,
                output.as_mut_ptr(),
            ))?;
        }
        if output.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 MTP draft logits");
        }
        Ok(output)
    }

    pub fn verify_step_logits(&self, ids: &[i32]) -> Result<Vec<f32>> {
        let verify_fn = self
            .library
            .qwen35_verify_step_logits
            .context("Rebuild the native library for Qwen 3.5 MTP support")?;
        if ids.is_empty() || ids.len() > 5 {
            bail!("Invalid Qwen 3.5 verify length {}", ids.len());
        }
        let mut output = vec![0.0f32; ids.len() * self.vocab];
        unsafe {
            check_status(verify_fn(
                self.handle,
                ids.as_ptr(),
                ids.len() as i32,
                output.as_mut_ptr(),
            ))?;
        }
        if output.iter().any(|entry| !entry.is_finite()) {
            bail!("Nonfinite Qwen 3.5 verify logits");
        }
        Ok(output)
    }

    pub fn mtp_commit(&self, accepted_draft_ids: &[i32], draft_k: usize) -> Result<()> {
        let commit_fn = self
            .library
            .qwen35_mtp_commit
            .context("Rebuild the native library for Qwen 3.5 MTP support")?;
        let draft_ptr = if accepted_draft_ids.is_empty() {
            std::ptr::null()
        } else {
            accepted_draft_ids.as_ptr()
        };
        unsafe {
            check_status(commit_fn(
                self.handle,
                draft_ptr,
                accepted_draft_ids.len() as i32,
                draft_k as i32,
            ))?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn reset(&self) -> Result<()> {
        let reset_fn = self
            .library
            .qwen35_reset
            .context("Rebuild the native library for Qwen 3.5 support")?;
        unsafe {
            check_status(reset_fn(self.handle))?;
        }
        Ok(())
    }

    pub fn init_lora(&self, rank: usize, alpha: f64, target_mask: i32, seed: u64) -> Result<()> {
        let init_fn = self
            .library
            .qwen35_init_lora
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        unsafe {
            check_status(init_fn(self.handle, rank as i32, alpha as f32, target_mask, seed))?;
        }
        Ok(())
    }

    pub fn set_lora_enabled(&self, enabled: bool) -> Result<()> {
        let toggle_fn = self
            .library
            .qwen35_set_lora_enabled
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        unsafe {
            check_status(toggle_fn(self.handle, i32::from(enabled)))?;
        }
        Ok(())
    }

    pub fn lora_count(&self) -> usize {
        self.library
            .qwen35_lora_count
            .map(|count_fn| unsafe { count_fn(self.handle).max(0) as usize })
            .unwrap_or(0)
    }

    pub fn read_lora_weights(&self) -> Result<Vec<f32>> {
        let slice_fn = self
            .library
            .qwen35_lora_slice
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        let count = self.lora_count();
        let mut weights = vec![0.0f32; count];
        unsafe {
            check_status(slice_fn(self.handle, 0, weights.as_mut_ptr(), count as i32, 1))?;
        }
        Ok(weights)
    }

    pub fn write_lora_weights(&self, weights: &[f32]) -> Result<()> {
        let slice_fn = self
            .library
            .qwen35_lora_slice
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        let expected = self.lora_count();
        if weights.len() != expected {
            bail!("Expected {expected} Qwen 3.5 LoRA weights, got {}", weights.len());
        }
        let mut copy = weights.to_vec();
        unsafe {
            check_status(slice_fn(self.handle, 0, copy.as_mut_ptr(), expected as i32, 0))?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn read_lora_grads(&self) -> Result<Vec<f32>> {
        let grad_fn = self
            .library
            .qwen35_lora_grad_slice
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        let count = self.lora_count();
        let mut grads = vec![0.0f32; count];
        unsafe {
            check_status(grad_fn(self.handle, 0, grads.as_mut_ptr(), count as i32))?;
        }
        Ok(grads)
    }

    pub fn zero_grad(&self) -> Result<()> {
        let zero_fn = self
            .library
            .qwen35_zero_grad
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        unsafe {
            check_status(zero_fn(self.handle))?;
        }
        Ok(())
    }

    pub fn read_lora_slice(&self, offset: usize, count: usize) -> Result<Vec<f32>> {
        let slice_fn = self
            .library
            .qwen35_lora_slice
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        let total = self.lora_count();
        if count == 0 || offset + count > total {
            bail!("Invalid Qwen 3.5 read_lora_slice ({offset}..+{count}, total={total})");
        }
        let mut weights = vec![0.0f32; count];
        unsafe {
            check_status(slice_fn(
                self.handle,
                offset as i32,
                weights.as_mut_ptr(),
                count as i32,
                1,
            ))?;
        }
        Ok(weights)
    }

    pub fn write_lora_slice(&self, offset: usize, weights: &[f32]) -> Result<()> {
        let slice_fn = self
            .library
            .qwen35_lora_slice
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        let total = self.lora_count();
        let count = weights.len();
        if count == 0 || offset + count > total {
            bail!("Invalid Qwen 3.5 write_lora_slice ({offset}..+{count}, total={total})");
        }
        let mut copy = weights.to_vec();
        unsafe {
            check_status(slice_fn(
                self.handle,
                offset as i32,
                copy.as_mut_ptr(),
                count as i32,
                0,
            ))?;
        }
        Ok(())
    }

    pub fn read_optim_state(&self) -> Result<(Vec<f32>, Vec<f32>, i32)> {
        let state_fn = self
            .library
            .qwen35_optim_state
            .context("Rebuild the native library for Qwen 3.5 resume support")?;
        let count = self.lora_count();
        let mut first_moment = vec![0.0f32; count];
        let mut second_moment = vec![0.0f32; count];
        let mut step = 0i32;
        unsafe {
            check_status(state_fn(
                self.handle,
                first_moment.as_mut_ptr(),
                second_moment.as_mut_ptr(),
                count as i32,
                &mut step,
                1,
            ))?;
        }
        Ok((first_moment, second_moment, step))
    }

    pub fn write_optim_state(&self, first_moment: &[f32], second_moment: &[f32], step: i32) -> Result<()> {
        let state_fn = self
            .library
            .qwen35_optim_state
            .context("Rebuild the native library for Qwen 3.5 resume support")?;
        let count = self.lora_count();
        if first_moment.len() != count || second_moment.len() != count {
            bail!(
                "Expected {count} Qwen 3.5 optimizer moments, got ({}, {})",
                first_moment.len(),
                second_moment.len()
            );
        }
        let mut first_copy = first_moment.to_vec();
        let mut second_copy = second_moment.to_vec();
        let mut step_copy = step;
        unsafe {
            check_status(state_fn(
                self.handle,
                first_copy.as_mut_ptr(),
                second_copy.as_mut_ptr(),
                count as i32,
                &mut step_copy,
                0,
            ))?;
        }
        Ok(())
    }

    pub fn train_sft_step(
        &self,
        inputs: &[i32],
        labels: &[i32],
        grad_scale: f32,
        do_backward: bool,
    ) -> Result<(f32, usize)> {
        let step_fn = self
            .library
            .qwen35_train_sft_step
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        if inputs.is_empty() || inputs.len() != labels.len() || inputs.len() > self.max_time {
            bail!("Invalid Qwen 3.5 train_sft_step lengths ({}, {})", inputs.len(), labels.len());
        }
        let mut loss = 0.0f32;
        let mut valid_tokens = 0i32;
        unsafe {
            check_status(step_fn(
                self.handle,
                inputs.as_ptr(),
                labels.as_ptr(),
                inputs.len() as i32,
                grad_scale,
                i32::from(do_backward),
                &mut loss,
                &mut valid_tokens,
            ))?;
        }
        Ok((loss, valid_tokens.max(0) as usize))
    }

    pub fn train_sft_step_packed(
        &self,
        inputs: &[i32],
        labels: &[i32],
        seg_ids: &[i32],
        positions: &[i32],
        grad_scale: f32,
        do_backward: bool,
    ) -> Result<(f32, usize)> {
        let step_fn = self
            .library
            .qwen35_train_sft_step_packed
            .context("Rebuild the native library for Qwen 3.5 packed SFT support")?;
        let length = inputs.len();
        if length == 0
            || labels.len() != length
            || seg_ids.len() != length
            || positions.len() != length
            || length > self.max_time
        {
            bail!(
                "Invalid Qwen 3.5 train_sft_step_packed lengths ({length}, {}, {}, {})",
                labels.len(),
                seg_ids.len(),
                positions.len()
            );
        }
        let mut loss = 0.0f32;
        let mut valid_tokens = 0i32;
        unsafe {
            check_status(step_fn(
                self.handle,
                inputs.as_ptr(),
                labels.as_ptr(),
                seg_ids.as_ptr(),
                positions.as_ptr(),
                length as i32,
                grad_scale,
                i32::from(do_backward),
                &mut loss,
                &mut valid_tokens,
            ))?;
        }
        Ok((loss, valid_tokens.max(0) as usize))
    }

    pub fn token_logprobs(&self, inputs: &[i32], labels: &[i32]) -> Result<Vec<f32>> {
        let logp_fn = self
            .library
            .qwen35_token_logprobs
            .context("Rebuild the native library for Qwen 3.5 GRPO support")?;
        if inputs.is_empty() || inputs.len() != labels.len() || inputs.len() > self.max_time {
            bail!("Invalid Qwen 3.5 token_logprobs lengths ({}, {})", inputs.len(), labels.len());
        }
        let mut out = vec![0.0f32; inputs.len()];
        unsafe {
            check_status(logp_fn(
                self.handle,
                inputs.as_ptr(),
                labels.as_ptr(),
                inputs.len() as i32,
                out.as_mut_ptr(),
            ))?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_grpo_seq_v2(
        &self,
        inputs: &[i32],
        labels: &[i32],
        ref_logp: Option<&[f32]>,
        old_logp: Option<&[f32]>,
        advantage: f32,
        clip_eps_low: f32,
        clip_eps_high: f32,
        loss_mode: i32,
        is_sequence: bool,
        seq_log_ratio: f32,
        beta: f32,
        inv_norm: f32,
    ) -> Result<(f32, f32, f32)> {
        let grpo_fn = self
            .library
            .qwen35_train_grpo_seq_v2
            .context("Rebuild the native library for Qwen 3.5 GRPO v2 support")?;
        if inputs.is_empty() || inputs.len() != labels.len() || inputs.len() > self.max_time {
            bail!("Invalid Qwen 3.5 train_grpo_seq_v2 lengths");
        }
        let ref_raw = ref_logp.map(|slice| slice.as_ptr()).unwrap_or(std::ptr::null());
        let old_raw = old_logp.map(|slice| slice.as_ptr()).unwrap_or(std::ptr::null());
        let mut loss = 0.0f32;
        let mut kl = 0.0f32;
        let mut clipped = 0.0f32;
        unsafe {
            check_status(grpo_fn(
                self.handle,
                inputs.as_ptr(),
                labels.as_ptr(),
                ref_raw,
                old_raw,
                inputs.len() as i32,
                advantage,
                clip_eps_low,
                clip_eps_high,
                loss_mode,
                i32::from(is_sequence),
                seq_log_ratio,
                beta,
                inv_norm,
                &mut loss,
                &mut kl,
                &mut clipped,
            ))?;
        }
        Ok((loss, kl, clipped))
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn train_grpo_seq(
        &self,
        inputs: &[i32],
        labels: &[i32],
        ref_logp: Option<&[f32]>,
        old_logp: Option<&[f32]>,
        advantage: f32,
        clip_eps: f32,
        beta: f32,
        inv_norm: f32,
    ) -> Result<(f32, f32, f32)> {
        let grpo_fn = self
            .library
            .qwen35_train_grpo_seq
            .context("Rebuild the native library for Qwen 3.5 GRPO support")?;
        if inputs.is_empty() || inputs.len() != labels.len() || inputs.len() > self.max_time {
            bail!("Invalid Qwen 3.5 train_grpo_seq lengths");
        }
        let ref_raw = ref_logp.map(|slice| slice.as_ptr()).unwrap_or(std::ptr::null());
        let old_raw = old_logp.map(|slice| slice.as_ptr()).unwrap_or(std::ptr::null());
        let mut loss = 0.0f32;
        let mut kl = 0.0f32;
        let mut clipped = 0.0f32;
        unsafe {
            check_status(grpo_fn(
                self.handle,
                inputs.as_ptr(),
                labels.as_ptr(),
                ref_raw,
                old_raw,
                inputs.len() as i32,
                advantage,
                clip_eps,
                beta,
                inv_norm,
                &mut loss,
                &mut kl,
                &mut clipped,
            ))?;
        }
        Ok((loss, kl, clipped))
    }

    pub fn optimizer_step(&self, lr: f32, wd: f32, clip: f32) -> Result<f32> {
        let opt_fn = self
            .library
            .qwen35_optimizer_step
            .context("Rebuild the native library for Qwen 3.5 QLoRA support")?;
        let mut grad_norm = 0.0f32;
        unsafe {
            check_status(opt_fn(self.handle, lr, wd, clip, &mut grad_norm))?;
        }
        Ok(grad_norm)
    }

    #[allow(dead_code)]
    pub fn save_lora_adapter(
        &self,
        adapter_dir: &Path,
        config: &Qwen35Config,
        base_id: &str,
        rank: usize,
        alpha: f64,
        target_names: &[String],
    ) -> Result<()> {
        self.save_lora_adapter_with_rslora(
            adapter_dir,
            config,
            base_id,
            rank,
            alpha,
            target_names,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save_lora_adapter_with_rslora(
        &self,
        adapter_dir: &Path,
        config: &Qwen35Config,
        base_id: &str,
        rank: usize,
        alpha: f64,
        target_names: &[String],
        use_rslora: bool,
    ) -> Result<()> {
        fs::create_dir_all(adapter_dir)?;
        let (_, mask) = resolve_qwen35_lora_targets(Some(&target_names.join(",")))?;
        let weights = self.read_lora_weights()?;
        let slots = qwen35_lora_slots(config, rank, mask);
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(slots.len() * 2);
        for (prefix, in_dim, out_dim, offset_a, offset_b) in slots {
            let count_a = rank * in_dim;
            let count_b = out_dim * rank;
            let mut bytes_a = Vec::with_capacity(count_a * 4);
            for &entry in &weights[offset_a..offset_a + count_a] {
                bytes_a.extend_from_slice(&entry.to_le_bytes());
            }
            let mut bytes_b = Vec::with_capacity(count_b * 4);
            for &entry in &weights[offset_b..offset_b + count_b] {
                bytes_b.extend_from_slice(&entry.to_le_bytes());
            }
            owned.push((format!("{prefix}.lora_A.weight"), vec![rank, in_dim], bytes_a));
            owned.push((format!("{prefix}.lora_B.weight"), vec![out_dim, rank], bytes_b));
        }
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape_vec, raw)| {
                Ok((
                    name.clone(),
                    TensorView::new(Dtype::F32, shape_vec.clone(), raw.as_slice())?,
                ))
            })
            .collect::<Result<_>>()?;
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )?;
        fs::write(adapter_dir.join("adapter_model.safetensors"), serialized)?;
        let adapter_cfg = json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base_id,
            "r": rank,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": target_names,
            "use_rslora": use_rslora,
        });
        fs::write(
            adapter_dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&adapter_cfg)?,
        )?;
        Ok(())
    }

    pub fn load_lora_adapter(
        &self,
        adapter_dir: &Path,
        config: &Qwen35Config,
    ) -> Result<(usize, f64, Vec<String>)> {
        let resolved_dir = if adapter_dir.join("adapter_model.safetensors").is_file() {
            adapter_dir.to_path_buf()
        } else if adapter_dir.join("best").join("adapter_model.safetensors").is_file() {
            adapter_dir.join("best")
        } else {
            bail!("Missing adapter_model.safetensors in {}", adapter_dir.display());
        };
        let cfg_text = fs::read_to_string(resolved_dir.join("adapter_config.json"))?;
        let parsed: Value = serde_json::from_str(&cfg_text)?;
        let rank = parsed["r"].as_u64().context("Missing `r` in adapter_config.json")? as usize;
        let alpha = parsed["lora_alpha"].as_f64().unwrap_or(rank as f64);
        let use_rslora = parsed
            .get("use_rslora")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let effective_alpha = if use_rslora {
            alpha * (rank as f64).sqrt()
        } else {
            alpha
        };
        let target_names: Vec<String> = parsed["target_modules"]
            .as_array()
            .context("Missing `target_modules` in adapter_config.json")?
            .iter()
            .filter_map(Value::as_str)
            .map(String::from)
            .collect();
        let (_, mask) = resolve_qwen35_lora_targets(Some(&target_names.join(",")))?;
        self.init_lora(rank, effective_alpha, mask, 0)?;

        let file = File::open(resolved_dir.join("adapter_model.safetensors"))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let tensors = SafeTensors::deserialize(&mmap)?;
        let slots = qwen35_lora_slots(config, rank, mask);
        let mut flat = vec![0.0f32; self.lora_count()];
        let read_f32 = |tensor_name: &str, expected: usize, dst: &mut [f32]| -> Result<()> {
            let view = tensors.tensor(tensor_name)?;
            let count: usize = view.shape().iter().product();
            if count != expected {
                bail!("Unexpected element count for `{tensor_name}`: {count} != {expected}");
            }
            match view.dtype() {
                Dtype::F32 => {
                    for (slot, chunk) in dst.iter_mut().zip(view.data().chunks_exact(4)) {
                        *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                }
                Dtype::BF16 => {
                    for (slot, chunk) in dst.iter_mut().zip(view.data().chunks_exact(2)) {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        *slot = f32::from_bits((bits as u32) << 16);
                    }
                }
                Dtype::F16 => {
                    for (slot, chunk) in dst.iter_mut().zip(view.data().chunks_exact(2)) {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        *slot = f16_bits_to_f32(bits);
                    }
                }
                other => bail!("Unsupported adapter dtype {other:?} for `{tensor_name}`"),
            }
            Ok(())
        };
        for (prefix, in_dim, out_dim, offset_a, offset_b) in slots {
            read_f32(
                &format!("{prefix}.lora_A.weight"),
                rank * in_dim,
                &mut flat[offset_a..offset_a + rank * in_dim],
            )?;
            read_f32(
                &format!("{prefix}.lora_B.weight"),
                out_dim * rank,
                &mut flat[offset_b..offset_b + out_dim * rank],
            )?;
        }
        self.write_lora_weights(&flat)?;
        Ok((rank, alpha, target_names))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::parse_qwen35_config;
    use safetensors::tensor::TensorView;
    use serde_json::json;

    #[test]
    fn qwen35_config_parses_08b_and_9b_layouts() {
        let config_08b = parse_qwen35_config(json!({
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 1024,
                "intermediate_size": 3584,
                "num_hidden_layers": 24,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262144,
                "eos_token_id": 248044,
                "tie_word_embeddings": true,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
                "rope_parameters": {
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25
                }
            }
        }))
        .unwrap();
        assert!(config_08b.tie_word_embeddings);
        assert_eq!(config_08b.rotary_dim, 64);
        assert_eq!(config_08b.layer_is_linear.len(), 24);
        assert!(config_08b.layer_is_linear[0]);
        assert!(!config_08b.layer_is_linear[3]);

        // 9B puts tie_word_embeddings: false only at the top level.
        let config_9b = parse_qwen35_config(json!({
            "model_type": "qwen3_5",
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262144,
                "eos_token_id": 248044,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "rope_parameters": {
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25
                }
            }
        }))
        .unwrap();
        assert!(!config_9b.tie_word_embeddings);
        assert_eq!(config_9b.linear_num_value_heads, 32);
        assert_eq!(config_9b.eos_token_id, Some(248044));
    }

    fn next_rand(state: &mut u64, scale: f32) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }

    fn ref_rmsnorm_zero_centered(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let len = input.len();
        let mean_sq: f32 = input.iter().map(|entry| entry * entry).sum::<f32>() / len as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        input
            .iter()
            .zip(weight.iter())
            .map(|(&val, &wt)| val * inv * (1.0 + wt))
            .collect()
    }

    fn ref_linear(input: &[f32], weight: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        for row_index in 0..rows {
            let mut sum = 0.0f32;
            let row = &weight[row_index * cols..(row_index + 1) * cols];
            for col_index in 0..cols {
                sum += input[col_index] * row[col_index];
            }
            out[row_index] = sum;
        }
        out
    }

    fn ref_silu(input_value: f32) -> f32 {
        input_value / (1.0 + (-input_value).exp())
    }

    #[test]
    fn qwen35_gpu_matches_fp32_reference_prefill_and_decode() {
        let hidden = 128usize;
        let intermediate = 256usize;
        let vocab = 64usize;
        let attn_heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let lin_k_heads = 2usize;
        let lin_v_heads = 4usize;
        let lin_kd = 128usize;
        let lin_vd = 128usize;
        let conv_k = 4usize;
        let q_dim = attn_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let key_dim = lin_k_heads * lin_kd;
        let val_dim = lin_v_heads * lin_vd;
        let conv_dim = 2 * key_dim + val_dim;
        let eps = 1e-6f32;
        let theta = 10000.0f64;

        let raw_cfg = json!({
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "num_hidden_layers": 4,
                "num_attention_heads": attn_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab,
                "rms_norm_eps": eps,
                "max_position_embeddings": 64,
                "eos_token_id": 0,
                "tie_word_embeddings": true,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": conv_k,
                "linear_key_head_dim": lin_kd,
                "linear_value_head_dim": lin_vd,
                "linear_num_key_heads": lin_k_heads,
                "linear_num_value_heads": lin_v_heads,
                "rope_parameters": {
                    "rope_theta": theta,
                    "partial_rotary_factor": 0.25
                }
            }
        });
        let parsed_cfg = parse_qwen35_config(raw_cfg).unwrap();

        let mut rng_state = 20261223u64;
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut weights_map = std::collections::BTreeMap::<String, Vec<f32>>::new();
        let mut push_vec = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
            let count: usize = shape.iter().product();
            let values: Vec<f32> = (0..count).map(|_| offset + next_rand(&mut rng_state, scale)).collect();
            let mut raw = Vec::with_capacity(count * 4);
            for value in &values {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            weights_map.insert(name.clone(), values);
            owned.push((name, shape, raw));
        };

        push_vec("model.language_model.embed_tokens.weight".into(), vec![vocab, hidden], 0.12, 0.0);
        for layer_idx in 0..4 {
            let prefix = format!("model.language_model.layers.{layer_idx}");
            push_vec(format!("{prefix}.input_layernorm.weight"), vec![hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.post_attention_layernorm.weight"), vec![hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.gate_proj.weight"), vec![intermediate, hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.up_proj.weight"), vec![intermediate, hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.down_proj.weight"), vec![hidden, intermediate], 0.08, 0.0);
            if layer_idx < 3 {
                push_vec(format!("{prefix}.linear_attn.in_proj_qkv.weight"), vec![conv_dim, hidden], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_z.weight"), vec![val_dim, hidden], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_b.weight"), vec![lin_v_heads, hidden], 0.15, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_a.weight"), vec![lin_v_heads, hidden], 0.15, 0.0);
                push_vec(format!("{prefix}.linear_attn.out_proj.weight"), vec![hidden, val_dim], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.conv1d.weight"), vec![conv_dim, 1, conv_k], 0.25, 0.0);
                push_vec(format!("{prefix}.linear_attn.A_log"), vec![lin_v_heads], 0.5, -1.0);
                push_vec(format!("{prefix}.linear_attn.dt_bias"), vec![lin_v_heads], 0.2, 0.1);
                push_vec(format!("{prefix}.linear_attn.norm.weight"), vec![lin_vd], 0.1, 1.0);
            } else {
                push_vec(format!("{prefix}.self_attn.q_proj.weight"), vec![2 * q_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.k_proj.weight"), vec![kv_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.v_proj.weight"), vec![kv_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.o_proj.weight"), vec![hidden, q_dim], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.q_norm.weight"), vec![head_dim], 0.08, 0.0);
                push_vec(format!("{prefix}.self_attn.k_norm.weight"), vec![head_dim], 0.08, 0.0);
            }
        }
        push_vec("model.language_model.norm.weight".into(), vec![hidden], 0.08, 0.0);
        // Include dummy visual and MTP tensors to verify loader skips them cleanly.
        push_vec("model.visual.dummy.weight".into(), vec![4, 4], 0.1, 0.0);
        push_vec("mtp.dummy.weight".into(), vec![4, 4], 0.1, 0.0);

        let temp_dir = std::env::temp_dir().join(format!("swage-qwen35-ref-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape_vec, raw)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::F32, shape_vec.clone(), raw.as_slice()).unwrap(),
                )
            })
            .collect();
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )
        .unwrap();
        fs::write(temp_dir.join("model.safetensors-00001-of-00001.safetensors"), serialized).unwrap();

        // Exact pure-Rust FP32 reference pass.
        let rope_table = compute_partial_rope(64, rotary_dim, theta);
        let sequence = vec![3i32, 7, 11, 19, 23, 29, 31, 37, 41];
        let mut conv_states = vec![vec![0.0f32; conv_dim * 3]; 3];
        let mut ssm_states = vec![vec![0.0f32; lin_v_heads * lin_kd * lin_vd]; 3];
        let mut k_cache: Vec<Vec<f32>> = Vec::new();
        let mut v_cache: Vec<Vec<f32>> = Vec::new();
        let mut ref_logits_seq: Vec<Vec<f32>> = Vec::new();

        for (pos, &tok) in sequence.iter().enumerate() {
            let embed = &weights_map["model.language_model.embed_tokens.weight"];
            let mut hidden_vec = embed[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
            for layer_idx in 0..4 {
                let prefix = format!("model.language_model.layers.{layer_idx}");
                let normed = ref_rmsnorm_zero_centered(
                    &hidden_vec,
                    &weights_map[&format!("{prefix}.input_layernorm.weight")],
                    eps,
                );
                let delta = if layer_idx < 3 {
                    let qkv_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_qkv.weight")], conv_dim, hidden);
                    let z_vec = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_z.weight")], val_dim, hidden);
                    let a_vec = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_a.weight")], lin_v_heads, hidden);
                    let b_vec = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_b.weight")], lin_v_heads, hidden);
                    let conv_w = &weights_map[&format!("{prefix}.linear_attn.conv1d.weight")];
                    let conv_state = &mut conv_states[layer_idx];
                    let mut qkv_act = vec![0.0f32; conv_dim];
                    for ch in 0..conv_dim {
                        let s0 = conv_state[ch * 3];
                        let s1 = conv_state[ch * 3 + 1];
                        let s2 = conv_state[ch * 3 + 2];
                        let current = qkv_raw[ch];
                        let conv_sum = s0 * conv_w[ch * 4] + s1 * conv_w[ch * 4 + 1] + s2 * conv_w[ch * 4 + 2] + current * conv_w[ch * 4 + 3];
                        qkv_act[ch] = ref_silu(conv_sum);
                        conv_state[ch * 3] = s1;
                        conv_state[ch * 3 + 1] = s2;
                        conv_state[ch * 3 + 2] = current;
                    }
                    let a_log = &weights_map[&format!("{prefix}.linear_attn.A_log")];
                    let dt_bias = &weights_map[&format!("{prefix}.linear_attn.dt_bias")];
                    let lin_norm_w = &weights_map[&format!("{prefix}.linear_attn.norm.weight")];
                    let ssm = &mut ssm_states[layer_idx];
                    let mut out_flat = vec![0.0f32; val_dim];
                    let group = lin_v_heads / lin_k_heads;
                    for hv in 0..lin_v_heads {
                        let hk = hv / group;
                        let q_slice = &qkv_act[hk * lin_kd..(hk + 1) * lin_kd];
                        let k_slice = &qkv_act[key_dim + hk * lin_kd..key_dim + (hk + 1) * lin_kd];
                        let v_slice = &qkv_act[2 * key_dim + hv * lin_vd..2 * key_dim + (hv + 1) * lin_vd];
                        let q_sq: f32 = q_slice.iter().map(|entry| entry * entry).sum();
                        let k_sq: f32 = k_slice.iter().map(|entry| entry * entry).sum();
                        let q_scale = 1.0 / ((q_sq + 1e-6).sqrt() * (lin_kd as f32).sqrt());
                        let k_scale = 1.0 / (k_sq + 1e-6).sqrt();
                        let q_norm: Vec<f32> = q_slice.iter().map(|entry| entry * q_scale).collect();
                        let k_norm: Vec<f32> = k_slice.iter().map(|entry| entry * k_scale).collect();
                        let xa = a_vec[hv] + dt_bias[hv];
                        let sp = if xa > 20.0 { xa } else { (1.0 + xa.exp()).ln() };
                        let decay = (-a_log[hv].exp() * sp).exp();
                        let beta = 1.0 / (1.0 + (-b_vec[hv]).exp());
                        let s_base = hv * lin_kd * lin_vd;
                        let mut head_out = vec![0.0f32; lin_vd];
                        for col in 0..lin_vd {
                            let mut kv_mem = 0.0f32;
                            for row in 0..lin_kd {
                                let sval = ssm[s_base + row * lin_vd + col] * decay;
                                ssm[s_base + row * lin_vd + col] = sval;
                                kv_mem += sval * k_norm[row];
                            }
                            let delta_v = (v_slice[col] - kv_mem) * beta;
                            let mut acc = 0.0f32;
                            for row in 0..lin_kd {
                                let sval = ssm[s_base + row * lin_vd + col] + k_norm[row] * delta_v;
                                ssm[s_base + row * lin_vd + col] = sval;
                                acc += sval * q_norm[row];
                            }
                            head_out[col] = acc;
                        }
                        let mean_sq: f32 = head_out.iter().map(|entry| entry * entry).sum::<f32>() / lin_vd as f32;
                        let inv = 1.0 / (mean_sq + eps).sqrt();
                        for col in 0..lin_vd {
                            out_flat[hv * lin_vd + col] =
                                head_out[col] * inv * lin_norm_w[col] * ref_silu(z_vec[hv * lin_vd + col]);
                        }
                    }
                    ref_linear(&out_flat, &weights_map[&format!("{prefix}.linear_attn.out_proj.weight")], hidden, val_dim)
                } else {
                    let q_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.self_attn.q_proj.weight")], 2 * q_dim, hidden);
                    let k_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.self_attn.k_proj.weight")], kv_dim, hidden);
                    let v_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.self_attn.v_proj.weight")], kv_dim, hidden);
                    let q_norm_w = &weights_map[&format!("{prefix}.self_attn.q_norm.weight")];
                    let k_norm_w = &weights_map[&format!("{prefix}.self_attn.k_norm.weight")];
                    let mut q_rot = vec![0.0f32; q_dim];
                    let mut gate_vec = vec![0.0f32; q_dim];
                    let half = rotary_dim / 2;
                    for head_idx in 0..attn_heads {
                        let q_part = &q_raw[head_idx * 2 * head_dim..head_idx * 2 * head_dim + head_dim];
                        let g_part = &q_raw[head_idx * 2 * head_dim + head_dim..(head_idx + 1) * 2 * head_dim];
                        let q_n = ref_rmsnorm_zero_centered(q_part, q_norm_w, eps);
                        gate_vec[head_idx * head_dim..(head_idx + 1) * head_dim].copy_from_slice(g_part);
                        for col in 0..head_dim {
                            if col < rotary_dim {
                                let shift = if col < half { half as isize } else { -(half as isize) };
                                let j_half = if col < half { col } else { col - half };
                                let cos_val = rope_table[pos * rotary_dim + j_half];
                                let sin_val = rope_table[pos * rotary_dim + j_half + half] * if shift > 0 { -1.0 } else { 1.0 };
                                q_rot[head_idx * head_dim + col] =
                                    cos_val * q_n[col] + sin_val * q_n[(col as isize + shift) as usize];
                            } else {
                                q_rot[head_idx * head_dim + col] = q_n[col];
                            }
                        }
                    }
                    let mut k_rot = vec![0.0f32; kv_dim];
                    for head_idx in 0..kv_heads {
                        let k_part = &k_raw[head_idx * head_dim..(head_idx + 1) * head_dim];
                        let k_n = ref_rmsnorm_zero_centered(k_part, k_norm_w, eps);
                        for col in 0..head_dim {
                            if col < rotary_dim {
                                let shift = if col < half { half as isize } else { -(half as isize) };
                                let j_half = if col < half { col } else { col - half };
                                let cos_val = rope_table[pos * rotary_dim + j_half];
                                let sin_val = rope_table[pos * rotary_dim + j_half + half] * if shift > 0 { -1.0 } else { 1.0 };
                                k_rot[head_idx * head_dim + col] =
                                    cos_val * k_n[col] + sin_val * k_n[(col as isize + shift) as usize];
                            } else {
                                k_rot[head_idx * head_dim + col] = k_n[col];
                            }
                        }
                    }
                    k_cache.push(k_rot);
                    v_cache.push(v_raw);
                    let scale = 1.0 / (head_dim as f32).sqrt();
                    let mut attn_out = vec![0.0f32; q_dim];
                    for head_idx in 0..attn_heads {
                        let kv_head = head_idx / (attn_heads / kv_heads);
                        let q_slice = &q_rot[head_idx * head_dim..(head_idx + 1) * head_dim];
                        let mut scores = Vec::with_capacity(k_cache.len());
                        let mut max_score = f32::NEG_INFINITY;
                        for key_idx in 0..k_cache.len() {
                            let k_slice = &k_cache[key_idx][kv_head * head_dim..(kv_head + 1) * head_dim];
                            let mut dot = 0.0f32;
                            for col in 0..head_dim {
                                dot += q_slice[col] * k_slice[col];
                            }
                            let score = dot * scale;
                            max_score = max_score.max(score);
                            scores.push(score);
                        }
                        let exps: Vec<f32> = scores.iter().map(|score| (score - max_score).exp()).collect();
                        let exp_sum: f32 = exps.iter().sum();
                        for col in 0..head_dim {
                            let mut weighted = 0.0f32;
                            for key_idx in 0..v_cache.len() {
                                weighted += (exps[key_idx] / exp_sum) * v_cache[key_idx][kv_head * head_dim + col];
                            }
                            let gate_val = gate_vec[head_idx * head_dim + col];
                            let sig = 1.0 / (1.0 + (-gate_val).exp());
                            attn_out[head_idx * head_dim + col] = weighted * sig;
                        }
                    }
                    ref_linear(&attn_out, &weights_map[&format!("{prefix}.self_attn.o_proj.weight")], hidden, q_dim)
                };
                for idx_h in 0..hidden {
                    hidden_vec[idx_h] += delta[idx_h];
                }
                let post_normed = ref_rmsnorm_zero_centered(
                    &hidden_vec,
                    &weights_map[&format!("{prefix}.post_attention_layernorm.weight")],
                    eps,
                );
                let gate_out = ref_linear(&post_normed, &weights_map[&format!("{prefix}.mlp.gate_proj.weight")], intermediate, hidden);
                let up_out = ref_linear(&post_normed, &weights_map[&format!("{prefix}.mlp.up_proj.weight")], intermediate, hidden);
                let act: Vec<f32> = gate_out.iter().zip(up_out.iter()).map(|(&g_val, &u_val)| ref_silu(g_val) * u_val).collect();
                let mlp_out = ref_linear(&act, &weights_map[&format!("{prefix}.mlp.down_proj.weight")], hidden, intermediate);
                for idx_h in 0..hidden {
                    hidden_vec[idx_h] += mlp_out[idx_h];
                }
            }
            let final_normed = ref_rmsnorm_zero_centered(&hidden_vec, &weights_map["model.language_model.norm.weight"], eps);
            ref_logits_seq.push(ref_linear(&final_normed, &weights_map["model.language_model.embed_tokens.weight"], vocab, hidden));
        }

        // Compare FP32 GPU prefill + 5 decode steps (exercises CUDA Graph!) + prefill_append.
        let model_fp32 = Qwen35Model::load(&temp_dir, &parsed_cfg, 64, false, false, false, false, None).unwrap();
        let prefill_logits = model_fp32.prefill(&sequence[..4]).unwrap();
        let max_prefill_err = prefill_logits
            .iter()
            .zip(ref_logits_seq[3].iter())
            .map(|(a_val, b_val)| (a_val - b_val).abs())
            .fold(0.0f32, f32::max);
        assert!(max_prefill_err < 2e-3, "prefill max_err={max_prefill_err}");

        for step_offset in 4..sequence.len() {
            let gpu_logits = model_fp32.decode_step(sequence[step_offset]).unwrap();
            let max_err = gpu_logits
                .iter()
                .zip(ref_logits_seq[step_offset].iter())
                .map(|(a_val, b_val)| (a_val - b_val).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 2e-3, "decode step {step_offset} max_err={max_err}");
        }

        // Verify reset + prefill_append matches full prefill.
        model_fp32.reset().unwrap();
        let _ = model_fp32.prefill(&sequence[..3]).unwrap();
        let append_logits = model_fp32.prefill_append(&sequence[3..6]).unwrap();
        let max_append_err = append_logits
            .iter()
            .zip(ref_logits_seq[5].iter())
            .map(|(a_val, b_val)| (a_val - b_val).abs())
            .fold(0.0f32, f32::max);
        assert!(max_append_err < 2e-3, "prefill_append max_err={max_append_err}");

        // Compare NF4+Marlin against FP32 reference.
        let model_nf4 = Qwen35Model::load(&temp_dir, &parsed_cfg, 64, true, true, false, false, None).unwrap();
        let nf4_prefill = model_nf4.prefill(&sequence[..4]).unwrap();
        let dot: f64 = nf4_prefill
            .iter()
            .zip(ref_logits_seq[3].iter())
            .map(|(&a_val, &b_val)| f64::from(a_val) * f64::from(b_val))
            .sum();
        let norm_a = nf4_prefill.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let norm_b = ref_logits_seq[3].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let cosine = dot / (norm_a * norm_b).max(1e-12);
        assert!(cosine > 0.80, "NF4 cosine too low: {cosine}");
        let nf4_step4 = model_nf4.decode_step(sequence[4]).unwrap();
        assert!(nf4_step4.iter().all(|entry| entry.is_finite()));
        model_nf4.reset().unwrap();
        let nf4_prefill5 = model_nf4.prefill(&sequence[..5]).unwrap();
        let nf4_self_diff = nf4_step4
            .iter()
            .zip(nf4_prefill5.iter())
            .map(|(a_val, b_val)| (a_val - b_val).abs())
            .fold(0.0f32, f32::max);
        assert!(
            nf4_self_diff < 5e-2,
            "NF4 prefill(5) vs prefill(4)+decode(1) mismatch: {nf4_self_diff}"
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn qwen35_mtp_gpu_reference_and_speculative_parity() {
        let hidden = 128usize;
        let intermediate = 256usize;
        let vocab = 64usize;
        let attn_heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let lin_k_heads = 2usize;
        let lin_v_heads = 4usize;
        let lin_kd = 128usize;
        let lin_vd = 128usize;
        let conv_k = 4usize;
        let q_dim = attn_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let key_dim = lin_k_heads * lin_kd;
        let val_dim = lin_v_heads * lin_vd;
        let conv_dim = 2 * key_dim + val_dim;
        let eps = 1e-6f32;
        let theta = 10000.0f64;

        let raw_cfg = json!({
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "num_hidden_layers": 4,
                "num_attention_heads": attn_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab,
                "rms_norm_eps": eps,
                "max_position_embeddings": 64,
                "eos_token_id": 0,
                "tie_word_embeddings": true,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": conv_k,
                "linear_key_head_dim": lin_kd,
                "linear_value_head_dim": lin_vd,
                "linear_num_key_heads": lin_k_heads,
                "linear_num_value_heads": lin_v_heads,
                "rope_parameters": {
                    "rope_theta": theta,
                    "partial_rotary_factor": 0.25
                }
            }
        });
        let parsed_cfg = parse_qwen35_config(raw_cfg).unwrap();

        let mut rng_state = 99887766u64;
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut weights_map = std::collections::BTreeMap::<String, Vec<f32>>::new();
        let mut push_vec = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
            let count: usize = shape.iter().product();
            let values: Vec<f32> = (0..count).map(|_| offset + next_rand(&mut rng_state, scale)).collect();
            let mut raw = Vec::with_capacity(count * 4);
            for value in &values {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            weights_map.insert(name.clone(), values);
            owned.push((name, shape, raw));
        };

        push_vec("model.language_model.embed_tokens.weight".into(), vec![vocab, hidden], 0.12, 0.0);
        for layer_idx in 0..4 {
            let prefix = format!("model.language_model.layers.{layer_idx}");
            push_vec(format!("{prefix}.input_layernorm.weight"), vec![hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.post_attention_layernorm.weight"), vec![hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.gate_proj.weight"), vec![intermediate, hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.up_proj.weight"), vec![intermediate, hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.down_proj.weight"), vec![hidden, intermediate], 0.08, 0.0);
            if layer_idx < 3 {
                push_vec(format!("{prefix}.linear_attn.in_proj_qkv.weight"), vec![conv_dim, hidden], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_z.weight"), vec![val_dim, hidden], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_b.weight"), vec![lin_v_heads, hidden], 0.15, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_a.weight"), vec![lin_v_heads, hidden], 0.15, 0.0);
                push_vec(format!("{prefix}.linear_attn.out_proj.weight"), vec![hidden, val_dim], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.conv1d.weight"), vec![conv_dim, 1, conv_k], 0.25, 0.0);
                push_vec(format!("{prefix}.linear_attn.A_log"), vec![lin_v_heads], 0.5, -1.0);
                push_vec(format!("{prefix}.linear_attn.dt_bias"), vec![lin_v_heads], 0.2, 0.1);
                push_vec(format!("{prefix}.linear_attn.norm.weight"), vec![lin_vd], 0.1, 1.0);
            } else {
                push_vec(format!("{prefix}.self_attn.q_proj.weight"), vec![2 * q_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.k_proj.weight"), vec![kv_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.v_proj.weight"), vec![kv_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.o_proj.weight"), vec![hidden, q_dim], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.q_norm.weight"), vec![head_dim], 0.08, 0.0);
                push_vec(format!("{prefix}.self_attn.k_norm.weight"), vec![head_dim], 0.08, 0.0);
            }
        }
        push_vec("model.language_model.norm.weight".into(), vec![hidden], 0.08, 0.0);
        // Full 15-tensor Qwen 3.5 MTP block.
        push_vec("mtp.pre_fc_norm_embedding.weight".into(), vec![hidden], 0.08, 0.0);
        push_vec("mtp.pre_fc_norm_hidden.weight".into(), vec![hidden], 0.08, 0.0);
        push_vec("mtp.fc.weight".into(), vec![hidden, 2 * hidden], 0.06, 0.0);
        push_vec("mtp.norm.weight".into(), vec![hidden], 0.08, 0.0);
        push_vec("mtp.layers.0.input_layernorm.weight".into(), vec![hidden], 0.08, 0.0);
        push_vec("mtp.layers.0.post_attention_layernorm.weight".into(), vec![hidden], 0.08, 0.0);
        push_vec("mtp.layers.0.self_attn.q_proj.weight".into(), vec![2 * q_dim, hidden], 0.06, 0.0);
        push_vec("mtp.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, hidden], 0.06, 0.0);
        push_vec("mtp.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, hidden], 0.06, 0.0);
        push_vec("mtp.layers.0.self_attn.o_proj.weight".into(), vec![hidden, q_dim], 0.06, 0.0);
        push_vec("mtp.layers.0.self_attn.q_norm.weight".into(), vec![head_dim], 0.08, 0.0);
        push_vec("mtp.layers.0.self_attn.k_norm.weight".into(), vec![head_dim], 0.08, 0.0);
        push_vec("mtp.layers.0.mlp.gate_proj.weight".into(), vec![intermediate, hidden], 0.08, 0.0);
        push_vec("mtp.layers.0.mlp.up_proj.weight".into(), vec![intermediate, hidden], 0.08, 0.0);
        push_vec("mtp.layers.0.mlp.down_proj.weight".into(), vec![hidden, intermediate], 0.08, 0.0);

        let temp_dir = std::env::temp_dir().join(format!("swage-qwen35-mtp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape_vec, raw)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::F32, shape_vec.clone(), raw.as_slice()).unwrap(),
                )
            })
            .collect();
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )
        .unwrap();
        fs::write(temp_dir.join("model.safetensors"), serialized).unwrap();

        let rope_table = compute_partial_rope(64, rotary_dim, theta);
        let run_full_attn_ref = |prefix: &str,
                                 input_vec: &[f32],
                                 pos: usize,
                                 k_cache: &mut Vec<Vec<f32>>,
                                 v_cache: &mut Vec<Vec<f32>>|
         -> Vec<f32> {
            let mut hidden_vec = input_vec.to_vec();
            let normed = ref_rmsnorm_zero_centered(
                &hidden_vec,
                &weights_map[&format!("{prefix}.input_layernorm.weight")],
                eps,
            );
            let q_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.self_attn.q_proj.weight")], 2 * q_dim, hidden);
            let k_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.self_attn.k_proj.weight")], kv_dim, hidden);
            let v_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.self_attn.v_proj.weight")], kv_dim, hidden);
            let q_norm_w = &weights_map[&format!("{prefix}.self_attn.q_norm.weight")];
            let k_norm_w = &weights_map[&format!("{prefix}.self_attn.k_norm.weight")];
            let half = rotary_dim / 2;
            let mut q_rot = vec![0.0f32; q_dim];
            let mut gate_vec = vec![0.0f32; q_dim];
            for head_idx in 0..attn_heads {
                let q_part = &q_raw[head_idx * 2 * head_dim..head_idx * 2 * head_dim + head_dim];
                let g_part = &q_raw[head_idx * 2 * head_dim + head_dim..(head_idx + 1) * 2 * head_dim];
                let q_n = ref_rmsnorm_zero_centered(q_part, q_norm_w, eps);
                gate_vec[head_idx * head_dim..(head_idx + 1) * head_dim].copy_from_slice(g_part);
                for col in 0..head_dim {
                    if col < rotary_dim {
                        let shift = if col < half { half as isize } else { -(half as isize) };
                        let j_half = if col < half { col } else { col - half };
                        let cos_val = rope_table[pos * rotary_dim + j_half];
                        let sin_val = rope_table[pos * rotary_dim + j_half + half] * if shift > 0 { -1.0 } else { 1.0 };
                        q_rot[head_idx * head_dim + col] =
                            cos_val * q_n[col] + sin_val * q_n[(col as isize + shift) as usize];
                    } else {
                        q_rot[head_idx * head_dim + col] = q_n[col];
                    }
                }
            }
            let mut k_rot = vec![0.0f32; kv_dim];
            for head_idx in 0..kv_heads {
                let k_part = &k_raw[head_idx * head_dim..(head_idx + 1) * head_dim];
                let k_n = ref_rmsnorm_zero_centered(k_part, k_norm_w, eps);
                for col in 0..head_dim {
                    if col < rotary_dim {
                        let shift = if col < half { half as isize } else { -(half as isize) };
                        let j_half = if col < half { col } else { col - half };
                        let cos_val = rope_table[pos * rotary_dim + j_half];
                        let sin_val = rope_table[pos * rotary_dim + j_half + half] * if shift > 0 { -1.0 } else { 1.0 };
                        k_rot[head_idx * head_dim + col] =
                            cos_val * k_n[col] + sin_val * k_n[(col as isize + shift) as usize];
                    } else {
                        k_rot[head_idx * head_dim + col] = k_n[col];
                    }
                }
            }
            if pos < k_cache.len() {
                k_cache[pos] = k_rot;
                v_cache[pos] = v_raw;
            } else {
                k_cache.push(k_rot);
                v_cache.push(v_raw);
            }
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut attn_out = vec![0.0f32; q_dim];
            for head_idx in 0..attn_heads {
                let kv_head = head_idx / (attn_heads / kv_heads);
                let q_slice = &q_rot[head_idx * head_dim..(head_idx + 1) * head_dim];
                let mut scores = Vec::with_capacity(pos + 1);
                let mut max_score = f32::NEG_INFINITY;
                for key_idx in 0..=pos {
                    let k_slice = &k_cache[key_idx][kv_head * head_dim..(kv_head + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for col in 0..head_dim {
                        dot += q_slice[col] * k_slice[col];
                    }
                    let score = dot * scale;
                    max_score = max_score.max(score);
                    scores.push(score);
                }
                let exps: Vec<f32> = scores.iter().map(|score| (score - max_score).exp()).collect();
                let exp_sum: f32 = exps.iter().sum();
                for col in 0..head_dim {
                    let mut weighted = 0.0f32;
                    for key_idx in 0..=pos {
                        weighted += (exps[key_idx] / exp_sum) * v_cache[key_idx][kv_head * head_dim + col];
                    }
                    let sig = 1.0 / (1.0 + (-gate_vec[head_idx * head_dim + col]).exp());
                    attn_out[head_idx * head_dim + col] = weighted * sig;
                }
            }
            let o_out = ref_linear(&attn_out, &weights_map[&format!("{prefix}.self_attn.o_proj.weight")], hidden, q_dim);
            for idx_h in 0..hidden {
                hidden_vec[idx_h] += o_out[idx_h];
            }
            let post_normed = ref_rmsnorm_zero_centered(
                &hidden_vec,
                &weights_map[&format!("{prefix}.post_attention_layernorm.weight")],
                eps,
            );
            let gate_out = ref_linear(&post_normed, &weights_map[&format!("{prefix}.mlp.gate_proj.weight")], intermediate, hidden);
            let up_out = ref_linear(&post_normed, &weights_map[&format!("{prefix}.mlp.up_proj.weight")], intermediate, hidden);
            let act: Vec<f32> = gate_out.iter().zip(up_out.iter()).map(|(&g_val, &u_val)| ref_silu(g_val) * u_val).collect();
            let mlp_out = ref_linear(&act, &weights_map[&format!("{prefix}.mlp.down_proj.weight")], hidden, intermediate);
            for idx_h in 0..hidden {
                hidden_vec[idx_h] += mlp_out[idx_h];
            }
            hidden_vec
        };

        // 1. Pure-Rust FP32 reference for prefill + 3-step MTP forward.
        let prompt = vec![3i32, 7, 11, 19];
        let mut conv_states = vec![vec![0.0f32; conv_dim * 3]; 3];
        let mut ssm_states = vec![vec![0.0f32; lin_v_heads * lin_kd * lin_vd]; 3];
        let mut k_cache: Vec<Vec<f32>> = Vec::new();
        let mut v_cache: Vec<Vec<f32>> = Vec::new();
        let mut target_hiddens: Vec<Vec<f32>> = Vec::new();
        let embed = &weights_map["model.language_model.embed_tokens.weight"];

        for (pos, &tok) in prompt.iter().enumerate() {
            let mut hidden_vec = embed[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
            for layer_idx in 0..4 {
                let prefix = format!("model.language_model.layers.{layer_idx}");
                if layer_idx < 3 {
                    let normed = ref_rmsnorm_zero_centered(
                        &hidden_vec,
                        &weights_map[&format!("{prefix}.input_layernorm.weight")],
                        eps,
                    );
                    let qkv_raw = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_qkv.weight")], conv_dim, hidden);
                    let z_vec = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_z.weight")], val_dim, hidden);
                    let a_vec = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_a.weight")], lin_v_heads, hidden);
                    let b_vec = ref_linear(&normed, &weights_map[&format!("{prefix}.linear_attn.in_proj_b.weight")], lin_v_heads, hidden);
                    let conv_w = &weights_map[&format!("{prefix}.linear_attn.conv1d.weight")];
                    let conv_state = &mut conv_states[layer_idx];
                    let mut qkv_act = vec![0.0f32; conv_dim];
                    for ch in 0..conv_dim {
                        let s0 = conv_state[ch * 3];
                        let s1 = conv_state[ch * 3 + 1];
                        let s2 = conv_state[ch * 3 + 2];
                        let current = qkv_raw[ch];
                        qkv_act[ch] = ref_silu(s0 * conv_w[ch * 4] + s1 * conv_w[ch * 4 + 1] + s2 * conv_w[ch * 4 + 2] + current * conv_w[ch * 4 + 3]);
                        conv_state[ch * 3] = s1;
                        conv_state[ch * 3 + 1] = s2;
                        conv_state[ch * 3 + 2] = current;
                    }
                    let a_log = &weights_map[&format!("{prefix}.linear_attn.A_log")];
                    let dt_bias = &weights_map[&format!("{prefix}.linear_attn.dt_bias")];
                    let lin_norm_w = &weights_map[&format!("{prefix}.linear_attn.norm.weight")];
                    let ssm = &mut ssm_states[layer_idx];
                    let mut out_flat = vec![0.0f32; val_dim];
                    let group = lin_v_heads / lin_k_heads;
                    for hv in 0..lin_v_heads {
                        let hk = hv / group;
                        let q_slice = &qkv_act[hk * lin_kd..(hk + 1) * lin_kd];
                        let k_slice = &qkv_act[key_dim + hk * lin_kd..key_dim + (hk + 1) * lin_kd];
                        let v_slice = &qkv_act[2 * key_dim + hv * lin_vd..2 * key_dim + (hv + 1) * lin_vd];
                        let q_sq: f32 = q_slice.iter().map(|entry| entry * entry).sum();
                        let k_sq: f32 = k_slice.iter().map(|entry| entry * entry).sum();
                        let q_scale = 1.0 / ((q_sq + 1e-6).sqrt() * (lin_kd as f32).sqrt());
                        let k_scale = 1.0 / (k_sq + 1e-6).sqrt();
                        let q_norm: Vec<f32> = q_slice.iter().map(|entry| entry * q_scale).collect();
                        let k_norm: Vec<f32> = k_slice.iter().map(|entry| entry * k_scale).collect();
                        let xa = a_vec[hv] + dt_bias[hv];
                        let sp = if xa > 20.0 { xa } else { (1.0 + xa.exp()).ln() };
                        let decay = (-a_log[hv].exp() * sp).exp();
                        let beta = 1.0 / (1.0 + (-b_vec[hv]).exp());
                        let s_base = hv * lin_kd * lin_vd;
                        let mut head_out = vec![0.0f32; lin_vd];
                        for col in 0..lin_vd {
                            let mut kv_mem = 0.0f32;
                            for row in 0..lin_kd {
                                let sval = ssm[s_base + row * lin_vd + col] * decay;
                                ssm[s_base + row * lin_vd + col] = sval;
                                kv_mem += sval * k_norm[row];
                            }
                            let delta_v = (v_slice[col] - kv_mem) * beta;
                            let mut acc = 0.0f32;
                            for row in 0..lin_kd {
                                let sval = ssm[s_base + row * lin_vd + col] + k_norm[row] * delta_v;
                                ssm[s_base + row * lin_vd + col] = sval;
                                acc += sval * q_norm[row];
                            }
                            head_out[col] = acc;
                        }
                        let mean_sq: f32 = head_out.iter().map(|entry| entry * entry).sum::<f32>() / lin_vd as f32;
                        let inv = 1.0 / (mean_sq + eps).sqrt();
                        for col in 0..lin_vd {
                            out_flat[hv * lin_vd + col] =
                                head_out[col] * inv * lin_norm_w[col] * ref_silu(z_vec[hv * lin_vd + col]);
                        }
                    }
                    let delta = ref_linear(&out_flat, &weights_map[&format!("{prefix}.linear_attn.out_proj.weight")], hidden, val_dim);
                    for idx_h in 0..hidden {
                        hidden_vec[idx_h] += delta[idx_h];
                    }
                    let post_normed = ref_rmsnorm_zero_centered(
                        &hidden_vec,
                        &weights_map[&format!("{prefix}.post_attention_layernorm.weight")],
                        eps,
                    );
                    let gate_out = ref_linear(&post_normed, &weights_map[&format!("{prefix}.mlp.gate_proj.weight")], intermediate, hidden);
                    let up_out = ref_linear(&post_normed, &weights_map[&format!("{prefix}.mlp.up_proj.weight")], intermediate, hidden);
                    let act: Vec<f32> = gate_out.iter().zip(up_out.iter()).map(|(&g_val, &u_val)| ref_silu(g_val) * u_val).collect();
                    let mlp_out = ref_linear(&act, &weights_map[&format!("{prefix}.mlp.down_proj.weight")], hidden, intermediate);
                    for idx_h in 0..hidden {
                        hidden_vec[idx_h] += mlp_out[idx_h];
                    }
                } else {
                    hidden_vec = run_full_attn_ref(&prefix, &hidden_vec, pos, &mut k_cache, &mut v_cache);
                }
            }
            target_hiddens.push(ref_rmsnorm_zero_centered(&hidden_vec, &weights_map["model.language_model.norm.weight"], eps));
        }

        let mut mtp_k_cache: Vec<Vec<f32>> = Vec::new();
        let mut mtp_v_cache: Vec<Vec<f32>> = Vec::new();
        let mut mtp_step_ref = |tok: i32, hid_in: &[f32], pos: usize| -> (Vec<f32>, Vec<f32>) {
            let emb_n = ref_rmsnorm_zero_centered(
                &embed[tok as usize * hidden..(tok as usize + 1) * hidden],
                &weights_map["mtp.pre_fc_norm_embedding.weight"],
                eps,
            );
            let hid_n = ref_rmsnorm_zero_centered(hid_in, &weights_map["mtp.pre_fc_norm_hidden.weight"], eps);
            let mut concat = Vec::with_capacity(2 * hidden);
            concat.extend_from_slice(&emb_n);
            concat.extend_from_slice(&hid_n);
            let fc_out = ref_linear(&concat, &weights_map["mtp.fc.weight"], hidden, 2 * hidden);
            let layer_out = run_full_attn_ref("mtp.layers.0", &fc_out, pos, &mut mtp_k_cache, &mut mtp_v_cache);
            let normed_out = ref_rmsnorm_zero_centered(&layer_out, &weights_map["mtp.norm.weight"], eps);
            let logits = ref_linear(&normed_out, embed, vocab, hidden);
            (normed_out, logits)
        };
        for p in 0..(prompt.len() - 1) {
            let _ = mtp_step_ref(prompt[p + 1], &target_hiddens[p], p);
        }

        let model_fp32 = Qwen35Model::load(&temp_dir, &parsed_cfg, 64, false, false, false, true, None).unwrap();
        assert!(model_fp32.has_mtp());
        let first_logits = model_fp32.prefill(&prompt).unwrap();
        let draft_tokens_seq = [13i32, 17, 21];
        let mut prev_h = target_hiddens[prompt.len() - 1].clone();
        for (step_idx, &dtok) in draft_tokens_seq.iter().enumerate() {
            let (next_h, ref_logits) = mtp_step_ref(dtok, &prev_h, prompt.len() - 1 + step_idx);
            let gpu_logits = model_fp32.mtp_draft_logits(dtok, step_idx).unwrap();
            let max_err = gpu_logits
                .iter()
                .zip(ref_logits.iter())
                .map(|(a_val, b_val)| (a_val - b_val).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 2e-3, "MTP draft step {step_idx} max_err={max_err}");
            prev_h = next_h;
        }

        // 2. Vanilla greedy sequence (16 tokens) from FP32 model.
        let argmax = |row: &[f32]| -> i32 {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as i32
        };
        let mut vanilla_tokens = Vec::new();
        let first_tok = argmax(&first_logits);
        vanilla_tokens.push(first_tok);
        let mut cur_tok = first_tok;
        for _ in 1..16 {
            let logits = model_fp32.decode_step(cur_tok).unwrap();
            let next_tok = argmax(&logits);
            vanilla_tokens.push(next_tok);
            cur_tok = next_tok;
        }

        // 3. MTP speculative greedy must match vanilla bit-for-bit across K = 1, 2, 3.
        for draft_k in [1usize, 2, 3] {
            let p_logits = model_fp32.prefill(&prompt).unwrap();
            let f_tok = argmax(&p_logits);
            let mut spec_tokens = vec![f_tok];
            let mut current_token = f_tok;
            while spec_tokens.len() < 16 {
                let rem = 16 - spec_tokens.len();
                if rem == 1 {
                    let logits = model_fp32.decode_step(current_token).unwrap();
                    spec_tokens.push(argmax(&logits));
                    break;
                }
                let k = draft_k.min(rem - 1);
                let (drafted, accepted, bonus) = model_fp32.mtp_step_greedy(current_token, k).unwrap();
                for &d_tok in &drafted[..accepted] {
                    spec_tokens.push(d_tok);
                }
                if spec_tokens.len() < 16 {
                    spec_tokens.push(bonus);
                }
                current_token = bonus;
            }
            assert_eq!(spec_tokens, vanilla_tokens, "MTP K={draft_k} diverged from vanilla greedy");
        }

        // 4. Multi-turn prefill_append + MTP must match full prefill + vanilla greedy.
        let _ = model_fp32.prefill(&prompt[..2]).unwrap();
        let append_logits = model_fp32.prefill_append(&prompt[2..]).unwrap();
        let mut mt_tokens = vec![argmax(&append_logits)];
        let mut current_token = mt_tokens[0];
        while mt_tokens.len() < 16 {
            let rem = 16 - mt_tokens.len();
            if rem == 1 {
                mt_tokens.push(argmax(&model_fp32.decode_step(current_token).unwrap()));
                break;
            }
            let k = 2usize.min(rem - 1);
            let (drafted, accepted, bonus) = model_fp32.mtp_step_greedy(current_token, k).unwrap();
            mt_tokens.extend_from_slice(&drafted[..accepted]);
            if mt_tokens.len() < 16 {
                mt_tokens.push(bonus);
            }
            current_token = bonus;
        }
        assert_eq!(mt_tokens, vanilla_tokens, "prefill_append + MTP diverged from vanilla greedy");

        // 5. Long-prompt (20 tokens) regression: verifies batched MTP prefill + rollback paths.
        let long_prompt: Vec<i32> = (0..20).map(|i| ((i * 7 + 3) % vocab) as i32).collect();
        let mut long_vanilla = vec![argmax(&model_fp32.prefill(&long_prompt).unwrap())];
        let mut long_current = long_vanilla[0];
        for _ in 1..16 {
            let next_tok = argmax(&model_fp32.decode_step(long_current).unwrap());
            long_vanilla.push(next_tok);
            long_current = next_tok;
        }
        let mut long_spec = vec![argmax(&model_fp32.prefill(&long_prompt).unwrap())];
        let mut long_spec_current = long_spec[0];
        let mut saw_rollback = false;
        while long_spec.len() < 16 {
            let rem = 16 - long_spec.len();
            if rem == 1 {
                long_spec.push(argmax(&model_fp32.decode_step(long_spec_current).unwrap()));
                break;
            }
            let k = 3usize.min(rem - 1);
            let (drafted, accepted, bonus) = model_fp32.mtp_step_greedy(long_spec_current, k).unwrap();
            if accepted < k {
                saw_rollback = true;
            }
            long_spec.extend_from_slice(&drafted[..accepted]);
            if long_spec.len() < 16 {
                long_spec.push(bonus);
            }
            long_spec_current = bonus;
        }
        assert!(saw_rollback, "expected at least one rejection rollback in long-prompt test");
        assert_eq!(long_spec, long_vanilla, "long-prompt MTP diverged from vanilla greedy");

        // 6. NF4+Marlin MTP smoke check (exact finite logits + rollback).
        let model_nf4 = Qwen35Model::load(&temp_dir, &parsed_cfg, 64, true, true, false, true, None).unwrap();
        assert!(model_nf4.has_mtp());
        let nf4_first = argmax(&model_nf4.prefill(&prompt).unwrap());
        let (nf4_draft, nf4_acc, nf4_bonus) = model_nf4.mtp_step_greedy(nf4_first, 2).unwrap();
        assert_eq!(nf4_draft.len(), 2);
        assert!(nf4_acc <= 2);
        assert!((0..vocab as i32).contains(&nf4_bonus));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    fn write_tiny_qwen35_dir(root: &Path, include_mtp: bool) -> Qwen35Config {
        let hidden = 128usize;
        let intermediate = 256usize;
        let vocab = 64usize;
        let attn_heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let lin_k_heads = 2usize;
        let lin_v_heads = 4usize;
        let lin_kd = 128usize;
        let lin_vd = 128usize;
        let conv_k = 4usize;
        let q_dim = attn_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let key_dim = lin_k_heads * lin_kd;
        let val_dim = lin_v_heads * lin_vd;
        let conv_dim = 2 * key_dim + val_dim;
        let raw_cfg = json!({
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "num_hidden_layers": 4,
                "num_attention_heads": attn_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 128,
                "eos_token_id": 0,
                "tie_word_embeddings": true,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": conv_k,
                "linear_key_head_dim": lin_kd,
                "linear_value_head_dim": lin_vd,
                "linear_num_key_heads": lin_k_heads,
                "linear_num_value_heads": lin_v_heads,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25
                }
            }
        });
        let _ = fs::remove_dir_all(root);
        fs::create_dir_all(root).unwrap();
        fs::write(root.join("config.json"), serde_json::to_string_pretty(&raw_cfg).unwrap()).unwrap();
        let parsed_cfg = parse_qwen35_config(raw_cfg).unwrap();
        let mut rng_state = 20261224u64;
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_vec = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
            let count: usize = shape.iter().product();
            let mut raw = Vec::with_capacity(count * 4);
            for _ in 0..count {
                let value = offset + next_rand(&mut rng_state, scale);
                raw.extend_from_slice(&value.to_le_bytes());
            }
            owned.push((name, shape, raw));
        };
        push_vec("model.language_model.embed_tokens.weight".into(), vec![vocab, hidden], 0.12, 0.0);
        for layer_index in 0..4 {
            let prefix = format!("model.language_model.layers.{layer_index}");
            push_vec(format!("{prefix}.input_layernorm.weight"), vec![hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.post_attention_layernorm.weight"), vec![hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.gate_proj.weight"), vec![intermediate, hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.up_proj.weight"), vec![intermediate, hidden], 0.08, 0.0);
            push_vec(format!("{prefix}.mlp.down_proj.weight"), vec![hidden, intermediate], 0.08, 0.0);
            if layer_index < 3 {
                push_vec(format!("{prefix}.linear_attn.in_proj_qkv.weight"), vec![conv_dim, hidden], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_z.weight"), vec![val_dim, hidden], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_b.weight"), vec![lin_v_heads, hidden], 0.15, 0.0);
                push_vec(format!("{prefix}.linear_attn.in_proj_a.weight"), vec![lin_v_heads, hidden], 0.15, 0.0);
                push_vec(format!("{prefix}.linear_attn.out_proj.weight"), vec![hidden, val_dim], 0.07, 0.0);
                push_vec(format!("{prefix}.linear_attn.conv1d.weight"), vec![conv_dim, 1, conv_k], 0.25, 0.0);
                push_vec(format!("{prefix}.linear_attn.A_log"), vec![lin_v_heads], 0.5, -1.0);
                push_vec(format!("{prefix}.linear_attn.dt_bias"), vec![lin_v_heads], 0.2, 0.1);
                push_vec(format!("{prefix}.linear_attn.norm.weight"), vec![lin_vd], 0.1, 1.0);
            } else {
                push_vec(format!("{prefix}.self_attn.q_proj.weight"), vec![2 * q_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.k_proj.weight"), vec![kv_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.v_proj.weight"), vec![kv_dim, hidden], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.o_proj.weight"), vec![hidden, q_dim], 0.06, 0.0);
                push_vec(format!("{prefix}.self_attn.q_norm.weight"), vec![head_dim], 0.08, 0.0);
                push_vec(format!("{prefix}.self_attn.k_norm.weight"), vec![head_dim], 0.08, 0.0);
            }
        }
        push_vec("model.language_model.norm.weight".into(), vec![hidden], 0.08, 0.0);
        if include_mtp {
            push_vec("mtp.pre_fc_norm_embedding.weight".into(), vec![hidden], 0.08, 0.0);
            push_vec("mtp.pre_fc_norm_hidden.weight".into(), vec![hidden], 0.08, 0.0);
            push_vec("mtp.fc.weight".into(), vec![hidden, 2 * hidden], 0.06, 0.0);
            push_vec("mtp.norm.weight".into(), vec![hidden], 0.08, 0.0);
            push_vec("mtp.layers.0.input_layernorm.weight".into(), vec![hidden], 0.08, 0.0);
            push_vec("mtp.layers.0.post_attention_layernorm.weight".into(), vec![hidden], 0.08, 0.0);
            push_vec("mtp.layers.0.self_attn.q_proj.weight".into(), vec![2 * q_dim, hidden], 0.06, 0.0);
            push_vec("mtp.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, hidden], 0.06, 0.0);
            push_vec("mtp.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, hidden], 0.06, 0.0);
            push_vec("mtp.layers.0.self_attn.o_proj.weight".into(), vec![hidden, q_dim], 0.06, 0.0);
            push_vec("mtp.layers.0.self_attn.q_norm.weight".into(), vec![head_dim], 0.08, 0.0);
            push_vec("mtp.layers.0.self_attn.k_norm.weight".into(), vec![head_dim], 0.08, 0.0);
            push_vec("mtp.layers.0.mlp.gate_proj.weight".into(), vec![intermediate, hidden], 0.08, 0.0);
            push_vec("mtp.layers.0.mlp.up_proj.weight".into(), vec![intermediate, hidden], 0.08, 0.0);
            push_vec("mtp.layers.0.mlp.down_proj.weight".into(), vec![hidden, intermediate], 0.08, 0.0);
        }
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape_vec, raw)| {
                (name.clone(), TensorView::new(Dtype::F32, shape_vec.clone(), raw.as_slice()).unwrap())
            })
            .collect();
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )
        .unwrap();
        fs::write(root.join("model.safetensors"), serialized).unwrap();
        let _ = rotary_dim;
        parsed_cfg
    }

    #[test]
    fn qwen35_qlora_finite_diff_gradient_parity() {
        let temp_dir = std::env::temp_dir().join(format!("swage-qwen35-fd-{}", std::process::id()));
        let config = write_tiny_qwen35_dir(&temp_dir, false);
        let (_, mask) = resolve_qwen35_lora_targets(Some("all")).unwrap();
        let model = Qwen35Model::load(&temp_dir, &config, 64, false, false, false, false, None).unwrap();
        let rank = 2usize;
        let alpha = 4.0f64;
        model.init_lora(rank, alpha, mask, 77).unwrap();

        // Give lora_B small nonzero values so both lora_A and lora_B gradients are nontrivial.
        let mut weights = model.read_lora_weights().unwrap();
        let slots = qwen35_lora_slots(&config, rank, mask);
        let mut rng_state = 1234567u64;
        for &(_, _, out_dim, _, offset_b) in &slots {
            for offset in 0..(out_dim * rank) {
                weights[offset_b + offset] = next_rand(&mut rng_state, 0.05);
            }
        }
        model.write_lora_weights(&weights).unwrap();

        let inputs = vec![2i32, 5, 11, 17, 23, 29];
        let labels = vec![-100i32, 11, 17, 23, 29, 31];
        let valid_count = 5.0f32;
        model.zero_grad().unwrap();
        let (_, valid) = model.train_sft_step(&inputs, &labels, 1.0, true).unwrap();
        assert_eq!(valid, 5);
        let analytic_sft = model.read_lora_grads().unwrap();

        let ref_logp = model.token_logprobs(&inputs, &labels).unwrap();
        let old_logp = ref_logp.iter().map(|&entry| entry - 0.05).collect::<Vec<_>>();
        model.zero_grad().unwrap();
        let _ = model
            .train_grpo_seq(&inputs, &labels, Some(&ref_logp), Some(&old_logp), 1.3, 0.2, 0.04, 1.0 / valid_count)
            .unwrap();
        let analytic_grpo = model.read_lora_grads().unwrap();

        let epsilon = 2e-3f32;
        // Probe one A and one B weight for EVERY one of the 10 target types (layers 0 and 3).
        let mut checked = 0usize;
        let mut failures = Vec::new();
        for (prefix, in_dim, out_dim, offset_a, offset_b) in &slots {
            let is_probe_layer = prefix.contains("layers.0.") || prefix.contains("layers.3.");
            if !is_probe_layer {
                continue;
            }
            for param_index in [offset_a + (in_dim / 3), offset_b + (out_dim / 2) * rank] {
                let original = weights[param_index];
                weights[param_index] = original + epsilon;
                model.write_lora_weights(&weights).unwrap();
                let (sft_plus, _) = model.train_sft_step(&inputs, &labels, 1.0, false).unwrap();
                let logp_plus = model.token_logprobs(&inputs, &labels).unwrap();

                weights[param_index] = original - epsilon;
                model.write_lora_weights(&weights).unwrap();
                let (sft_minus, _) = model.train_sft_step(&inputs, &labels, 1.0, false).unwrap();
                let logp_minus = model.token_logprobs(&inputs, &labels).unwrap();
                weights[param_index] = original;

                let num_sft = (sft_plus - sft_minus) / (2.0 * epsilon);
                let grad_sft = analytic_sft[param_index];
                let rel_sft = (num_sft - grad_sft).abs() / num_sft.abs().max(grad_sft.abs()).max(1e-4);
                if !(rel_sft < 5e-3 || (num_sft - grad_sft).abs() < 2e-4) {
                    failures.push(format!("SFT {prefix} idx={param_index}: a={grad_sft:.6} n={num_sft:.6} rel={rel_sft:.4}"));
                }

                let grpo_obj = |logps: &[f32]| -> f32 {
                    let mut sum = 0.0f32;
                    for i in 0..labels.len() {
                        if labels[i] < 0 {
                            continue;
                        }
                        let ratio = (logps[i] - old_logp[i]).clamp(-10.0, 10.0).exp();
                        let surr1 = ratio * 1.3;
                        let surr2 = ratio.clamp(0.8, 1.2) * 1.3;
                        let delta = (ref_logp[i] - logps[i]).clamp(-10.0, 10.0);
                        let kl = delta.exp() - delta - 1.0;
                        sum += -surr1.min(surr2) + 0.04 * kl;
                    }
                    sum / valid_count
                };
                let num_grpo = (grpo_obj(&logp_plus) - grpo_obj(&logp_minus)) / (2.0 * epsilon);
                let grad_grpo = analytic_grpo[param_index];
                let rel_grpo = (num_grpo - grad_grpo).abs() / num_grpo.abs().max(grad_grpo.abs()).max(1e-4);
                if !(rel_grpo < 5e-3 || (num_grpo - grad_grpo).abs() < 2e-4) {
                    failures.push(format!("GRPO {prefix} idx={param_index}: a={grad_grpo:.6} n={num_grpo:.6} rel={rel_grpo:.4}"));
                }
                checked += 1;
            }
        }
        assert!(failures.is_empty(), "gradient mismatches:\n{}", failures.join("\n"));
        assert!(checked >= 20, "expected >= 20 checked parameters across all 10 targets, got {checked}");
        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn qwen35_sft_train_save_reload_and_inference() {
        let temp_dir = std::env::temp_dir().join(format!("swage-qwen35-sft-{}", std::process::id()));
        let adapter_dir = temp_dir.join("adapter");
        let config = write_tiny_qwen35_dir(&temp_dir, false);
        let (target_names, mask) = resolve_qwen35_lora_targets(Some("all")).unwrap();
        let model = Qwen35Model::load(&temp_dir, &config, 96, true, true, false, false, None).unwrap();
        let prompt = vec![1i32, 3, 5, 7];
        let base_logits = model.prefill(&prompt).unwrap();

        model.init_lora(4, 8.0, mask, 42).unwrap();
        // Zero-initialized lora_B preserves base logits identically.
        let init_logits = model.prefill(&prompt).unwrap();
        let init_diff = base_logits
            .iter()
            .zip(init_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(init_diff < 1e-4, "zero lora_B changed base logits: {init_diff}");

        let inputs = vec![1i32, 3, 5, 7, 9, 11];
        let labels = vec![-100i32, -100, 5, 7, 9, 11];
        let (loss_start, _) = model.train_sft_step(&inputs, &labels, 1.0, false).unwrap();
        for _ in 0..8 {
            model.zero_grad().unwrap();
            let _ = model.train_sft_step(&inputs, &labels, 1.0, true).unwrap();
            let _ = model.optimizer_step(2e-2, 0.0, 1.0).unwrap();
        }
        let (loss_end, _) = model.train_sft_step(&inputs, &labels, 1.0, false).unwrap();
        assert!(loss_end < loss_start - 0.1, "expected SFT loss drop: {loss_start} -> {loss_end}");

        // Regression test: sequences longer than kPrefillChunk (64) must not overflow tmp_in16.
        let long_inputs: Vec<i32> = (0..72)
            .map(|token_pos| (token_pos % (config.vocab_size - 1) + 1) as i32)
            .collect();
        let long_labels: Vec<i32> = long_inputs.iter().map(|&tok| tok).collect();
        let (long_loss, long_valid) = model.train_sft_step(&long_inputs, &long_labels, 1.0, true).unwrap();
        assert_eq!(long_valid, 72);
        assert!(long_loss.is_finite(), "expected finite loss for m=72 sequence, got {long_loss}");

        let trained_logits = model.prefill(&prompt).unwrap();
        model.set_lora_enabled(false).unwrap();
        let ref_logits = model.prefill(&prompt).unwrap();
        let ref_diff = base_logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(ref_diff < 1e-4, "disabled LoRA diverged from base: {ref_diff}");
        model.set_lora_enabled(true).unwrap();

        model.save_lora_adapter(&adapter_dir, &config, "tiny-qwen35", 4, 8.0, &target_names).unwrap();
        let reloaded = Qwen35Model::load(&temp_dir, &config, 64, true, true, false, false, None).unwrap();
        let (rank, alpha, loaded_names) = reloaded.load_lora_adapter(&adapter_dir, &config).unwrap();
        assert_eq!(rank, 4);
        assert!((alpha - 8.0).abs() < 1e-6);
        assert_eq!(loaded_names, target_names);
        let reloaded_logits = reloaded.prefill(&prompt).unwrap();
        let reload_diff = trained_logits
            .iter()
            .zip(reloaded_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(reload_diff < 1e-4, "reloaded adapter mismatch: {reload_diff}");
        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn qwen35_grpo_end_to_end_tiny_with_mtp_and_reload() {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::Tokenizer;

        let root = std::env::temp_dir().join(format!("swage-qwen35-grpo-{}", std::process::id()));
        let model_dir = root.join("model");
        let output_dir = root.join("out");
        let config = write_tiny_qwen35_dir(&model_dir, true);

        let wordlevel = WordLevel::builder()
            .vocab(
                (0..config.vocab_size)
                    .map(|index| (format!("t{index}"), index as u32))
                    .collect(),
            )
            .unk_token("t0".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(wordlevel);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        tokenizer.save(model_dir.join("tokenizer.json"), false).unwrap();

        let train_jsonl = root.join("train.jsonl");
        let valid_jsonl = root.join("valid.jsonl");
        fs::write(
            &train_jsonl,
            "{\"prompt\":\"t1 t2\",\"answer\":\"t3\",\"verifier\":\"contains\",\"pattern\":\"t3\"}\n\
             {\"prompt\":\"t2 t3\",\"answer\":\"t4\",\"verifier\":\"contains\",\"pattern\":\"t4\"}\n",
        )
        .unwrap();
        fs::write(
            &valid_jsonl,
            "{\"prompt\":\"t1 t2\",\"answer\":\"t3\",\"verifier\":\"contains\",\"pattern\":\"t3\"}\n",
        )
        .unwrap();

        let report = crate::grpo::run_grpo(crate::grpo::GrpoArgs {
            base: model_dir.to_string_lossy().to_string(),
            train: train_jsonl,
            valid: Some(valid_jsonl),
            output: output_dir.clone(),
            adapter: None,
            draft_model: None,
            draft_adapter: None,
            draft_tokens: Some(2),
            verifier: "contains".into(),
            verifier_cmd: None,
            verifier_url: None,
            verifier_timeout_ms: 10_000,
            env_cmd: None,
            env_url: None,
            env_timeout_ms: 15_000,
            max_turns: None,
            max_turn_tokens: None,
            format_bonus: 0.0,
            steps: 4,
            prompts_per_step: 2,
            group_size: 4,
            resample_max_tries: 0,
            grpo_epochs: 1,
            max_new_tokens: 16,
            length: 32,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            beta: 0.04,
            clip_eps: 0.2,
            clip_eps_low: None,
            clip_eps_high: None,
            loss_type: "grpo".into(),
            is_level: "token".into(),
            rank: 2,
            alpha: Some(4.0),
            rslora: false,
            targets: Some("all".into()),
            lr: 1e-3,
            wd: 0.0,
            optim: "adamw".into(),
            qat: "none".into(),
            tensorboard_dir: None,
            wandb_project: None,
            wandb_run: None,
            max_grad_norm: 1.0,
            warmup_steps: 0,
            decay_steps: 0,
            lr_schedule: "linear".into(),
            min_lr_ratio: 0.1,
            stable_ratio: 0.7,
            eval_every: 2,
            seed: 19,
            nf4: true,
            fit: false,
            vram_gb: None,
            ram_gb: None,
            host_embeddings: false,
            stream_embeddings: false,
            host_layers: 0,
            host_checkpoints: false,
            checkpoint_blocks: true,
            checkpoint_layers: None,
            async_checkpoints: false,
            activation_storage: "bf16".into(),
            backend: "native".into(),
            chat: false,
            no_think: false,
            system: None,
            chat_template: "plain".into(),
            base_id: Some("tiny-qwen35".into()),
            revision: None,
            cache_dir: None,
            lib_override: None,
            jsonl: false,
        })
        .unwrap();
        assert!(report.ok);
        assert!(report.dflash_enabled);
        assert!(
            report.optimizer_steps >= 1,
            "expected at least one real GRPO optimizer step, got 0 (skipped={})",
            report.skipped_steps
        );
        assert!(output_dir.join("best").join("adapter_model.safetensors").is_file());
        let reload = Qwen35Model::load(&model_dir, &config, 32, true, true, false, true, None).unwrap();
        assert!(reload.has_mtp());
        let _ = reload.load_lora_adapter(&output_dir.join("best"), &config).unwrap();
        let logits = reload.prefill(&[1, 2]).unwrap();
        assert!(logits.iter().all(|entry| entry.is_finite()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_batch_decode_matches_single_sequence_parity() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-batch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let config = write_tiny_qwen35_dir(&root, false);
        let prompt = vec![1i32, 3, 5, 7];
        let trajectories = [
            vec![2i32, 4, 6, 8],
            vec![9i32, 11, 13, 15],
            vec![12i32, 1, 14, 3],
        ];
        for (use_nf4, with_lora, tolerance) in [
            (false, false, 1e-4f32),
            (false, true, 1e-4f32),
            (true, true, 5e-2f32),
        ] {
            let model = Qwen35Model::load(&root, &config, 32, use_nf4, false, false, false, None).unwrap();
            assert!(model.has_batch_decode());
            if with_lora {
                let (_, mask) = resolve_qwen35_lora_targets(Some("all")).unwrap();
                model.init_lora(4, 8.0, mask, 17).unwrap();
                model.set_lora_enabled(true).unwrap();
            }
            let _ = model.prefill(&prompt).unwrap();
            model.batch_fork(3).unwrap();
            let mut batch_outputs = Vec::with_capacity(4);
            for step in 0..4 {
                let step_tokens = [
                    trajectories[0][step],
                    trajectories[1][step],
                    trajectories[2][step],
                ];
                batch_outputs.push(model.decode_batch(&step_tokens).unwrap());
            }

            let vocab = config.vocab_size;
            let mut max_diff = 0.0f32;
            let mut dot = 0.0f64;
            let mut norm_single = 0.0f64;
            let mut norm_batch = 0.0f64;
            for slot in 0..3 {
                let _ = model.prefill(&prompt).unwrap();
                for step in 0..4 {
                    let single_logits = model.decode_step(trajectories[slot][step]).unwrap();
                    let batch_slice = &batch_outputs[step][slot * vocab..(slot + 1) * vocab];
                    for index in 0..vocab {
                        let single_value = single_logits[index];
                        let batch_value = batch_slice[index];
                        let diff = (single_value - batch_value).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                        dot += f64::from(single_value) * f64::from(batch_value);
                        norm_single += f64::from(single_value) * f64::from(single_value);
                        norm_batch += f64::from(batch_value) * f64::from(batch_value);
                    }
                }
            }
            let cosine = dot / (norm_single.sqrt() * norm_batch.sqrt()).max(1e-12);
            assert!(
                cosine > 0.999,
                "batch_decode cosine mismatch (nf4={use_nf4}, lora={with_lora}): cosine={cosine}"
            );
            assert!(
                max_diff < tolerance,
                "batch_decode mismatch (nf4={use_nf4}, lora={with_lora}): max_diff={max_diff} >= {tolerance}"
            );
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_packed_sft_matches_unpacked_gradients() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let config = write_tiny_qwen35_dir(&root, false);
        let model = Qwen35Model::load(&root, &config, 32, false, false, false, false, None).unwrap();
        let (_, mask) = resolve_qwen35_lora_targets(Some("all")).unwrap();
        model.init_lora(4, 8.0, mask, 23).unwrap();

        let seq_a_in = vec![1i32, 2, 3, 4, 5];
        let seq_a_lbl = vec![-100i32, 2, 3, 4, 6];
        let seq_b_in = vec![7i32, 8, 9, 10];
        let seq_b_lbl = vec![-100i32, 8, 9, 11];

        let mut packed_in = seq_a_in.clone();
        packed_in.extend_from_slice(&seq_b_in);
        let mut packed_lbl = seq_a_lbl.clone();
        packed_lbl.extend_from_slice(&seq_b_lbl);
        let mut seg_ids = vec![0i32; seq_a_in.len()];
        seg_ids.extend(std::iter::repeat_n(1i32, seq_b_in.len()));
        let mut positions: Vec<i32> = (0..seq_a_in.len() as i32).collect();
        positions.extend(0..seq_b_in.len() as i32);

        let valid_a = seq_a_lbl.iter().filter(|&&label| label >= 0).count() as f32;
        let valid_b = seq_b_lbl.iter().filter(|&&label| label >= 0).count() as f32;
        let total_valid = valid_a + valid_b;

        model.zero_grad().unwrap();
        let (loss_a, count_a) = model.train_sft_step(&seq_a_in, &seq_a_lbl, valid_a / total_valid, true).unwrap();
        let (loss_b, count_b) = model.train_sft_step(&seq_b_in, &seq_b_lbl, valid_b / total_valid, true).unwrap();
        assert_eq!(count_a + count_b, total_valid as usize);
        let expected_loss = (loss_a * valid_a + loss_b * valid_b) / total_valid;
        let expected_grads = model.read_lora_grads().unwrap();

        model.zero_grad().unwrap();
        let (packed_loss, packed_valid) =
            model.train_sft_step_packed(&packed_in, &packed_lbl, &seg_ids, &positions, 1.0, true).unwrap();
        let packed_grads = model.read_lora_grads().unwrap();

        assert_eq!(packed_valid, total_valid as usize);
        assert!(
            (packed_loss - expected_loss).abs() < 1e-4,
            "packed loss mismatch: packed={packed_loss} expected={expected_loss}"
        );
        let mut max_grad_diff = 0.0f32;
        for index in 0..expected_grads.len() {
            let diff = (packed_grads[index] - expected_grads[index]).abs();
            if diff > max_grad_diff {
                max_grad_diff = diff;
            }
        }
        assert!(
            max_grad_diff < 1e-4,
            "packed grad mismatch: max_grad_diff={max_grad_diff}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    fn write_tiny_wordlevel_tokenizer(dir: &Path, vocab_size: usize) {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::Tokenizer;

        let wordlevel = WordLevel::builder()
            .vocab(
                (0..vocab_size)
                    .map(|index| (format!("t{index}"), index as u32))
                    .collect(),
            )
            .unk_token("t0".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(wordlevel);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        tokenizer.save(dir.join("tokenizer.json"), false).unwrap();
    }

    fn default_tiny_train_args(
        model_dir: &Path,
        train_path: &Path,
        valid_path: &Path,
        out_dir: &Path,
    ) -> crate::train::TrainArgs {
        crate::train::TrainArgs {
            base: model_dir.to_string_lossy().to_string(),
            train: train_path.to_path_buf(),
            valid: valid_path.to_path_buf(),
            output: out_dir.to_path_buf(),
            scratch: false,
            host_layers: 0,
            host_checkpoints: false,
            fit: false,
            vram_gb: None,
            ram_gb: None,
            async_checkpoints: false,
            stream_embeddings: false,
            host_embeddings: false,
            nf4_cache: None,
            nf4: false,
            rank: 4,
            alpha: Some(8.0),
            rslora: false,
            targets: Some("all".into()),
            base_id: None,
            revision: None,
            cache_dir: None,
            resume: false,
            overwrite: true,
            bf16: true,
            kernel_cache: None,
            tune: false,
            no_tune: true,
            flash: false,
            backend: "native".into(),
            workspace_mib: None,
            activation_storage: "gpu".into(),
            checkpoint_blocks: false,
            checkpoint_layers: None,
            pack: false,
            dpo: false,
            beta: 0.2,
            chat_template: "plain".into(),
            no_think: false,
            diloco: None,
            diloco_sync_every: 1,
            diloco_fragments: 2,
            diloco_alpha: 0.5,
            diloco_quant: "fp32".into(),
            diloco_no_overlap: true,
            diloco_token: None,
            shard_index: -1,
            shard_count: 0,
            no_graph: true,
            accumulate_steps: 1,
            target_tokens_per_step: 0,
            max_grad_norm: 1.0,
            warmup_steps: 0,
            decay_steps: 0,
            lr_schedule: "linear".into(),
            min_lr_ratio: 0.1,
            stable_ratio: 0.7,
            checkpoint_every: 0,
            stop_after: 0,
            epochs: 2,
            length: 32,
            batch: 1,
            seed: 42,
            lr: 2e-2,
            wd: 0.0,
            optim: "adamw".into(),
            qat: "none".into(),
            tensorboard_dir: None,
            wandb_project: None,
            wandb_run: None,
            lib_override: None,
        }
    }

    #[test]
    fn qwen35_dpo_train_loss_drops() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-dpo-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("model");
        let out_dir = root.join("out");
        let config = write_tiny_qwen35_dir(&model_dir, false);
        write_tiny_wordlevel_tokenizer(&model_dir, config.vocab_size);
        let data_path = root.join("pairs.jsonl");
        fs::write(
            &data_path,
            "{\"prompt\":\"t1 t2\",\"chosen\":\" t3 t4 t5\",\"rejected\":\" t6 t7 t8\"}\n\
             {\"prompt\":\"t2 t3\",\"chosen\":\" t4 t5 t6\",\"rejected\":\" t9 t10 t11\"}\n",
        )
        .unwrap();

        let mut args = default_tiny_train_args(&model_dir, &data_path, &data_path, &out_dir);
        args.dpo = true;
        args.epochs = 4;
        args.lr = 1e-2;
        crate::train::run_training(args).unwrap();

        let summary: Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json")).unwrap())
                .unwrap();
        let initial_loss = summary["init_valid_loss"].as_f64().unwrap();
        let final_loss = summary["best_loss"].as_f64().unwrap();
        assert!(
            final_loss < initial_loss - 0.05,
            "expected Qwen 3.5 DPO loss drop: {initial_loss} -> {final_loss}"
        );
        assert!(out_dir.join("best").join("adapter_model.safetensors").is_file());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_sft_resume_matches_uninterrupted_training() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-resume-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("model");
        let uninterrupted_dir = root.join("uninterrupted");
        let resumed_dir = root.join("resumed");
        let config = write_tiny_qwen35_dir(&model_dir, false);
        write_tiny_wordlevel_tokenizer(&model_dir, config.vocab_size);
        let data_path = root.join("sft.jsonl");
        fs::write(
            &data_path,
            "{\"prompt\":\"t1 t2\",\"completion\":\" t3 t4 t5\"}\n\
             {\"prompt\":\"t2 t3\",\"completion\":\" t4 t5 t6\"}\n",
        )
        .unwrap();

        let mut full_args = default_tiny_train_args(&model_dir, &data_path, &data_path, &uninterrupted_dir);
        full_args.epochs = 2;
        full_args.lr = 5e-3;
        crate::train::run_training(full_args).unwrap();

        let mut part1_args = default_tiny_train_args(&model_dir, &data_path, &data_path, &resumed_dir);
        part1_args.epochs = 1;
        part1_args.lr = 5e-3;
        crate::train::run_training(part1_args).unwrap();
        assert!(resumed_dir.join("qwen35_checkpoint.json").is_file());
        assert!(resumed_dir.join("qwen35_checkpoint.bin").is_file());

        let mut part2_args = default_tiny_train_args(&model_dir, &data_path, &data_path, &resumed_dir);
        part2_args.epochs = 2;
        part2_args.lr = 5e-3;
        part2_args.resume = true;
        crate::train::run_training(part2_args).unwrap();

        let full_summary: Value =
            serde_json::from_str(&fs::read_to_string(uninterrupted_dir.join("summary.json")).unwrap())
                .unwrap();
        let resumed_summary: Value =
            serde_json::from_str(&fs::read_to_string(resumed_dir.join("summary.json")).unwrap())
                .unwrap();
        let full_loss = full_summary["best_loss"].as_f64().unwrap();
        let resumed_loss = resumed_summary["best_loss"].as_f64().unwrap();
        assert!(
            (full_loss - resumed_loss).abs() < 1e-4,
            "resume diverged: full={full_loss} resumed={resumed_loss}"
        );
        assert_eq!(full_summary["steps"], resumed_summary["steps"]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_diloco_two_workers_sync_cleanly() {
        use crate::diloco::{start_coordinator_background, CoordinatorConfig};

        let root = std::env::temp_dir().join(format!("swage-qwen35-diloco-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("model");
        let out_a = root.join("worker_a");
        let out_b = root.join("worker_b");
        let config = write_tiny_qwen35_dir(&model_dir, false);
        write_tiny_wordlevel_tokenizer(&model_dir, config.vocab_size);
        let data_path = root.join("sft.jsonl");
        fs::write(
            &data_path,
            "{\"prompt\":\"t1 t2\",\"completion\":\" t3 t4\"}\n\
             {\"prompt\":\"t2 t3\",\"completion\":\" t4 t5\"}\n\
             {\"prompt\":\"t3 t4\",\"completion\":\" t5 t6\"}\n\
             {\"prompt\":\"t4 t5\",\"completion\":\" t6 t7\"}\n",
        )
        .unwrap();

        let coord = start_coordinator_background(
            "127.0.0.1:0",
            CoordinatorConfig {
                expected_workers: 2,
                fragments: 2,
                outer_lr: 0.7,
                outer_momentum: 0.5,
                quorum: 2,
                staleness_decay: 0.0,
                token: None,
                quiet: true,
            },
        )
        .unwrap();
        let coord_url = coord.url();

        let mut args_a = default_tiny_train_args(&model_dir, &data_path, &data_path, &out_a);
        args_a.epochs = 1;
        args_a.diloco = Some(coord_url.clone());
        args_a.diloco_sync_every = 1;
        args_a.diloco_fragments = 2;

        let mut args_b = default_tiny_train_args(&model_dir, &data_path, &data_path, &out_b);
        args_b.epochs = 1;
        args_b.diloco = Some(coord_url);
        args_b.diloco_sync_every = 1;
        args_b.diloco_fragments = 2;

        let handle_a = std::thread::spawn(move || crate::train::run_training(args_a));
        let handle_b = std::thread::spawn(move || crate::train::run_training(args_b));
        handle_a.join().unwrap().unwrap();
        handle_b.join().unwrap().unwrap();
        coord.shutdown();

        let sum_a: Value =
            serde_json::from_str(&fs::read_to_string(out_a.join("summary.json")).unwrap()).unwrap();
        let sum_b: Value =
            serde_json::from_str(&fs::read_to_string(out_b.join("summary.json")).unwrap()).unwrap();
        assert_eq!(sum_a["ok"], true);
        assert_eq!(sum_b["ok"], true);
        assert!(sum_a["diloco"]["syncs"].as_u64().unwrap_or(0) >= 1);
        assert!(sum_b["diloco"]["syncs"].as_u64().unwrap_or(0) >= 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_state_snapshot_roundtrip_with_and_without_mtp_parity() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-snap-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("model");
        let config = write_tiny_qwen35_dir(&model_dir, true);

        let prompt_a = [1i32, 3, 5, 7, 9];
        let suffix_a = [11i32, 13];
        let prompt_b = [2i32, 4, 6, 8, 10, 12];

        for include_mtp in [false, true] {
            let model = Qwen35Model::load(
                &model_dir,
                &config,
                32,
                false,
                false,
                false,
                include_mtp,
                None,
            )
            .unwrap();
            let _ = model.prefill(&prompt_a).unwrap();
            let (snap_bytes, saved_kv, saved_mtp) = model.state_save(include_mtp).unwrap();
            assert_eq!(saved_kv, prompt_a.len());
            if include_mtp {
                assert!(saved_mtp > 0);
            } else {
                assert_eq!(saved_mtp, 0);
            }
            let expected_logits = model.prefill_append(&suffix_a).unwrap();
            let expected_decode = model.decode_step(4).unwrap();

            // Clobber GPU KV + DeltaNet + MTP state with unrelated prompt.
            let _ = model.prefill(&prompt_b).unwrap();

            model
                .state_restore(&snap_bytes, saved_kv, include_mtp, saved_mtp)
                .unwrap();
            assert_eq!(model.kv_len(), prompt_a.len());
            let restored_logits = model.prefill_append(&suffix_a).unwrap();
            let restored_decode = model.decode_step(4).unwrap();

            let max_append_diff = expected_logits
                .iter()
                .zip(restored_logits.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            let max_decode_diff = expected_decode
                .iter()
                .zip(restored_decode.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_append_diff < 1e-4 && max_decode_diff < 1e-4,
                "include_mtp={include_mtp} append_diff={max_append_diff} decode_diff={max_decode_diff}"
            );
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_decode_batch_ragged_variable_lengths_and_early_stop_parity() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-ragged-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("model");
        let config = write_tiny_qwen35_dir(&model_dir, false);
        let model = Qwen35Model::load(&model_dir, &config, 32, false, false, false, false, None)
            .unwrap();
        assert!(model.has_ragged_batch_decode());

        let prompt_0 = [1i32, 2, 3];
        let prompt_1 = [4i32, 5, 6, 7, 8, 9];
        let prompt_2 = [2i32, 5, 8, 11];
        let step1_tokens = [10i32, 12, 14];
        let step2_tokens = [15i32, 0, 17]; // slot 1 stopped early

        // Reference single-stream logits.
        let _ = model.prefill(&prompt_0).unwrap();
        let ref_s0_t1 = model.decode_step(step1_tokens[0]).unwrap();
        let ref_s0_t2 = model.decode_step(step2_tokens[0]).unwrap();

        let _ = model.prefill(&prompt_1).unwrap();
        let ref_s1_t1 = model.decode_step(step1_tokens[1]).unwrap();

        let _ = model.prefill(&prompt_2).unwrap();
        let ref_s2_t1 = model.decode_step(step1_tokens[2]).unwrap();
        let ref_s2_t2 = model.decode_step(step2_tokens[2]).unwrap();

        // Load variable-length prompts into batch slots.
        let _ = model.prefill(&prompt_0).unwrap();
        model.batch_load_slot(0, 3).unwrap();
        let _ = model.prefill(&prompt_1).unwrap();
        model.batch_load_slot(1, 3).unwrap();
        let _ = model.prefill(&prompt_2).unwrap();
        model.batch_load_slot(2, 3).unwrap();

        let vocab = model.vocab;
        let step1_logits = model.decode_batch_ragged(&step1_tokens, &[1, 1, 1]).unwrap();
        let step2_logits = model.decode_batch_ragged(&step2_tokens, &[1, 0, 1]).unwrap();

        let max_diff = |left: &[f32], right: &[f32]| -> f32 {
            left.iter()
                .zip(right.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(max_diff(&step1_logits[0..vocab], &ref_s0_t1) < 1e-4);
        assert!(max_diff(&step1_logits[vocab..2 * vocab], &ref_s1_t1) < 1e-4);
        assert!(max_diff(&step1_logits[2 * vocab..3 * vocab], &ref_s2_t1) < 1e-4);
        assert!(max_diff(&step2_logits[0..vocab], &ref_s0_t2) < 1e-4);
        assert!(max_diff(&step2_logits[2 * vocab..3 * vocab], &ref_s2_t2) < 1e-4);

        // Saving slot 1 back must preserve its exact early-stopped kv_len (6 + 1 = 7) and state.
        model.batch_save_slot(1).unwrap();
        assert_eq!(model.kv_len(), prompt_1.len() + 1);
        let ref_s1_next = {
            let _ = model.prefill(&prompt_1).unwrap();
            let _ = model.decode_step(step1_tokens[1]).unwrap();
            model.decode_step(19).unwrap()
        };
        model.batch_save_slot(1).unwrap();
        let saved_s1_next = model.decode_step(19).unwrap();
        assert!(max_diff(&ref_s1_next, &saved_s1_next) < 1e-4);

        let _ = fs::remove_dir_all(&root);
    }

    pub(crate) fn write_tiny_qwen35_dir_pub(root: &Path, include_mtp: bool) -> Qwen35Config {
        write_tiny_qwen35_dir(root, include_mtp)
    }

    pub(crate) fn write_tiny_wordlevel_tokenizer_pub(dir: &Path, vocab_size: usize) {
        write_tiny_wordlevel_tokenizer(dir, vocab_size);
    }

    #[test]
    fn qwen35_host_layers_matches_resident_gpu_parity() {
        let root = std::env::temp_dir().join(format!(
            "swage-qwen35-host-layers-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let config = write_tiny_qwen35_dir(&root, false);
        let resident =
            Qwen35Model::load_with_offload(&root, &config, 32, true, true, false, false, 0, None)
                .unwrap();
        let offloaded =
            Qwen35Model::load_with_offload(&root, &config, 32, true, true, false, false, 3, None)
                .unwrap();

        let prompt = [1i32, 2, 3, 4, 5];
        let r_prefill = resident.prefill(&prompt).unwrap();
        let o_prefill = offloaded.prefill(&prompt).unwrap();
        let prefill_diff = r_prefill
            .iter()
            .zip(o_prefill.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(prefill_diff < 1e-4, "prefill diff too high: {prefill_diff}");

        let r_dec = resident.decode_step(6).unwrap();
        let o_dec = offloaded.decode_step(6).unwrap();
        let dec_diff = r_dec
            .iter()
            .zip(o_dec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(dec_diff < 1e-4, "decode diff too high: {dec_diff}");

        let (_, mask) = resolve_qwen35_lora_targets(Some("qv")).unwrap();
        resident.init_lora(4, 8.0, mask, 99).unwrap();
        offloaded.init_lora(4, 8.0, mask, 99).unwrap();
        let inputs: Vec<i32> = (1..17).collect();
        let labels: Vec<i32> = (2..18).collect();
        let (r_loss, r_valid) = resident.train_sft_step(&inputs, &labels, 1.0, true).unwrap();
        let (o_loss, o_valid) = offloaded.train_sft_step(&inputs, &labels, 1.0, true).unwrap();
        assert_eq!(r_valid, o_valid);
        assert!(
            (r_loss - o_loss).abs() < 1e-4,
            "train loss diff too high: resident={r_loss} offloaded={o_loss}"
        );
        let r_grads = resident.read_lora_grads().unwrap();
        let o_grads = offloaded.read_lora_grads().unwrap();
        let grad_diff = r_grads
            .iter()
            .zip(o_grads.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(grad_diff < 1e-4, "train grad diff too high: {grad_diff}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_single_pass_prefill_snapshot_matches_two_pass_parity() {
        let root = std::env::temp_dir().join(format!(
            "swage-qwen35-single-snap-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let config = write_tiny_qwen35_dir(&root, false);
        let model =
            Qwen35Model::load(&root, &config, 64, false, false, false, false, None).unwrap();
        assert!(model.has_single_pass_snapshot());

        let prompt = [1i32, 3, 5, 7, 9, 11, 13, 15, 17];
        let split_len = 5usize;
        let suffix = [2i32, 4, 6];

        // Two-pass reference: prefill -> state_save -> prefill_append.
        let _ = model.prefill(&prompt[..split_len]).unwrap();
        let (ref_snap, ref_kv, _) = model.state_save(false).unwrap();
        assert_eq!(ref_kv, split_len);
        let ref_logits = model.prefill_append(&prompt[split_len..]).unwrap();
        model.state_restore(&ref_snap, ref_kv, false, 0).unwrap();
        let ref_after_restore = model.prefill_append(&suffix).unwrap();

        // Single-pass cold prefill_with_snapshot.
        let (single_logits, single_snap, single_kv) =
            model.prefill_with_snapshot(&prompt, split_len).unwrap();
        assert_eq!(single_kv, split_len);
        assert_eq!(model.kv_len(), prompt.len());
        let logit_diff = ref_logits
            .iter()
            .zip(single_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(logit_diff < 1e-4, "single-pass prefill logits diff={logit_diff}");

        model.state_restore(&single_snap, single_kv, false, 0).unwrap();
        let single_after_restore = model.prefill_append(&suffix).unwrap();
        let restore_diff = ref_after_restore
            .iter()
            .zip(single_after_restore.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(restore_diff < 1e-4, "single-pass restore diff={restore_diff}");

        // Single-pass append_with_snapshot starting from split_len.
        let extra = [19i32, 21, 23, 25, 27, 29];
        let extra_split = 3usize;
        model.state_restore(&ref_snap, ref_kv, false, 0).unwrap();
        let _ = model.prefill_append(&extra[..extra_split]).unwrap();
        let (ref_app_snap, ref_app_kv, _) = model.state_save(false).unwrap();
        let ref_app_logits = model.prefill_append(&extra[extra_split..]).unwrap();
        model.state_restore(&ref_app_snap, ref_app_kv, false, 0).unwrap();
        let ref_app_after = model.prefill_append(&suffix).unwrap();

        model.state_restore(&ref_snap, ref_kv, false, 0).unwrap();
        let (single_app_logits, single_app_snap, single_app_kv) =
            model.prefill_append_with_snapshot(&extra, extra_split).unwrap();
        assert_eq!(single_app_kv, split_len + extra_split);
        let app_diff = ref_app_logits
            .iter()
            .zip(single_app_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(app_diff < 1e-4, "single-pass append logits diff={app_diff}");

        model.state_restore(&single_app_snap, single_app_kv, false, 0).unwrap();
        let single_app_after = model.prefill_append(&suffix).unwrap();
        let app_restore_diff = ref_app_after
            .iter()
            .zip(single_app_after.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(app_restore_diff < 1e-4, "single-pass append restore diff={app_restore_diff}");

        let _ = fs::remove_dir_all(&root);
    }

    fn write_tiny_qwen35_moe_dir(
        root: &Path,
        hidden: usize,
        moe_ff: usize,
        shared_ff: usize,
        num_experts: usize,
        top_k: usize,
        use_bf16: bool,
    ) -> (Qwen35Config, BTreeMap<String, Vec<f32>>) {
        use rand::Rng;
        use rand::SeedableRng;
        use safetensors::serialize_to_file;

        fs::create_dir_all(root).unwrap();
        let vocab = 64usize;
        let depth = 2usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize;
        let rotary_dim = 16usize;
        let lin_k_heads = 2usize;
        let lin_v_heads = 4usize;
        let lin_kd = 32usize;
        let lin_vd = 32usize;
        let conv_k = 4usize;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let lin_key_dim = lin_k_heads * lin_kd;
        let lin_val_dim = lin_v_heads * lin_vd;
        let conv_dim = 2 * lin_key_dim + lin_val_dim;

        let raw_cfg = json!({
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": hidden,
                "num_hidden_layers": depth,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
                "linear_conv_kernel_dim": conv_k,
                "linear_num_key_heads": lin_k_heads,
                "linear_num_value_heads": lin_v_heads,
                "linear_key_head_dim": lin_kd,
                "linear_value_head_dim": lin_vd,
                "layer_types": ["linear_attention", "full_attention"],
                "num_experts": num_experts,
                "num_experts_per_tok": top_k,
                "moe_intermediate_size": moe_ff,
                "shared_expert_intermediate_size": shared_ff,
                "tie_word_embeddings": false
            }
        });
        fs::write(root.join("config.json"), serde_json::to_string_pretty(&raw_cfg).unwrap()).unwrap();
        let config = parse_qwen35_config(raw_cfg).unwrap();

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20261225);
        let mut weights = BTreeMap::<String, Vec<f32>>::new();
        let mut shapes = BTreeMap::<String, Vec<usize>>::new();
        let mut add = |name: String, shape: Vec<usize>, scale: f32| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|_| rng.gen_range(-scale..scale)).collect();
            weights.insert(name.clone(), vals);
            shapes.insert(name, shape);
        };
        let mut linear_norm_keys = Vec::new();

        add("model.language_model.embed_tokens.weight".into(), vec![vocab, hidden], 0.15);
        add("lm_head.weight".into(), vec![vocab, hidden], 0.15);
        add("model.language_model.norm.weight".into(), vec![hidden], 0.05);
        for layer_index in 0..depth {
            let prefix = format!("model.language_model.layers.{layer_index}");
            add(format!("{prefix}.input_layernorm.weight"), vec![hidden], 0.05);
            add(format!("{prefix}.post_attention_layernorm.weight"), vec![hidden], 0.05);
            if config.layer_is_linear[layer_index] {
                add(format!("{prefix}.linear_attn.in_proj_qkv.weight"), vec![conv_dim, hidden], 0.08);
                add(format!("{prefix}.linear_attn.in_proj_z.weight"), vec![lin_val_dim, hidden], 0.08);
                add(format!("{prefix}.linear_attn.in_proj_a.weight"), vec![lin_v_heads, hidden], 0.08);
                add(format!("{prefix}.linear_attn.in_proj_b.weight"), vec![lin_v_heads, hidden], 0.08);
                add(format!("{prefix}.linear_attn.out_proj.weight"), vec![hidden, lin_val_dim], 0.08);
                add(format!("{prefix}.linear_attn.conv1d.weight"), vec![conv_dim, conv_k], 0.1);
                add(format!("{prefix}.linear_attn.A_log"), vec![lin_v_heads], 0.3);
                add(format!("{prefix}.linear_attn.dt_bias"), vec![lin_v_heads], 0.1);
                linear_norm_keys.push(format!("{prefix}.linear_attn.norm.weight"));
            } else {
                add(format!("{prefix}.self_attn.q_proj.weight"), vec![2 * q_dim, hidden], 0.08);
                add(format!("{prefix}.self_attn.k_proj.weight"), vec![kv_dim, hidden], 0.08);
                add(format!("{prefix}.self_attn.v_proj.weight"), vec![kv_dim, hidden], 0.08);
                add(format!("{prefix}.self_attn.o_proj.weight"), vec![hidden, q_dim], 0.08);
                add(format!("{prefix}.self_attn.q_norm.weight"), vec![head_dim], 0.05);
                add(format!("{prefix}.self_attn.k_norm.weight"), vec![head_dim], 0.05);
            }
            add(format!("{prefix}.mlp.gate.weight"), vec![num_experts, hidden], 0.2);
            add(format!("{prefix}.mlp.shared_expert_gate.weight"), vec![1, hidden], 0.2);
            add(format!("{prefix}.mlp.shared_expert.gate_proj.weight"), vec![shared_ff, hidden], 0.08);
            add(format!("{prefix}.mlp.shared_expert.up_proj.weight"), vec![shared_ff, hidden], 0.08);
            add(format!("{prefix}.mlp.shared_expert.down_proj.weight"), vec![hidden, shared_ff], 0.08);
            add(format!("{prefix}.mlp.experts.gate_up_proj"), vec![num_experts, 2 * moe_ff, hidden], 0.08);
            add(format!("{prefix}.mlp.experts.down_proj"), vec![num_experts, hidden, moe_ff], 0.08);
        }
        drop(add);
        for key in linear_norm_keys {
            weights.insert(key.clone(), vec![1.0f32; lin_vd]);
            shapes.insert(key, vec![lin_vd]);
        }

        let mut buffers = BTreeMap::<String, Vec<u8>>::new();
        for (name, vals) in &weights {
            let bytes: Vec<u8> = if use_bf16 && name.contains("proj") && !name.contains("in_proj_a") && !name.contains("in_proj_b") {
                vals.iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                    .collect()
            } else {
                vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
            };
            buffers.insert(name.clone(), bytes);
        }
        let views: Vec<(String, TensorView<'_>)> = buffers
            .iter()
            .map(|(name, raw)| {
                let dtype = if use_bf16 && name.contains("proj") && !name.contains("in_proj_a") && !name.contains("in_proj_b") {
                    Dtype::BF16
                } else {
                    Dtype::F32
                };
                (name.clone(), TensorView::new(dtype, shapes[name].clone(), raw).unwrap())
            })
            .collect();
        serialize_to_file(views, &None, &root.join("model.safetensors")).unwrap();
        let _ = rotary_dim;
        (config, weights)
    }

    fn qwen35_moe_cpu_ref_forward(
        config: &Qwen35Config,
        weights: &BTreeMap<String, Vec<f32>>,
        tokens: &[i32],
    ) -> Vec<f32> {
        let h = config.hidden_size;
        let t = tokens.len();
        let vocab = config.vocab_size;
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0f32 / (sq + config.rms_norm_eps).sqrt();
            x.iter().zip(w.iter()).map(|(&xv, &wv)| xv * inv * (1.0 + wv)).collect()
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; rows];
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                out[r] = row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
            }
            out
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let rope = compute_partial_rope(t, config.rotary_dim, config.rope_theta);

        let emb = &weights["model.language_model.embed_tokens.weight"];
        let mut hidden: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&id| emb[id as usize * h..(id as usize + 1) * h].to_vec())
            .collect();

        for layer_index in 0..config.num_hidden_layers {
            let prefix = format!("model.language_model.layers.{layer_index}");
            let in_norm = &weights[&format!("{prefix}.input_layernorm.weight")];
            if config.layer_is_linear[layer_index] {
                let w_qkv = &weights[&format!("{prefix}.linear_attn.in_proj_qkv.weight")];
                let w_z = &weights[&format!("{prefix}.linear_attn.in_proj_z.weight")];
                let w_a = &weights[&format!("{prefix}.linear_attn.in_proj_a.weight")];
                let w_b = &weights[&format!("{prefix}.linear_attn.in_proj_b.weight")];
                let w_out = &weights[&format!("{prefix}.linear_attn.out_proj.weight")];
                let conv_w = &weights[&format!("{prefix}.linear_attn.conv1d.weight")];
                let a_log = &weights[&format!("{prefix}.linear_attn.A_log")];
                let dt_bias = &weights[&format!("{prefix}.linear_attn.dt_bias")];
                let lin_norm = &weights[&format!("{prefix}.linear_attn.norm.weight")];
                let lk = config.linear_num_key_heads;
                let lv = config.linear_num_value_heads;
                let kd = config.linear_key_head_dim;
                let vd = config.linear_value_head_dim;
                let key_dim = lk * kd;
                let val_dim = lv * vd;
                let conv_dim = 2 * key_dim + val_dim;
                let mut conv_state = vec![0.0f32; conv_dim * 3];
                let mut ssm_state = vec![0.0f32; lv * kd * vd];
                let mut next_h = Vec::with_capacity(t);
                for tok in 0..t {
                    let nx = rms(&hidden[tok], in_norm);
                    let raw_qkv = matvec(w_qkv, &nx, conv_dim, h);
                    let z = matvec(w_z, &nx, val_dim, h);
                    let a = matvec(w_a, &nx, lv, h);
                    let b = matvec(w_b, &nx, lv, h);
                    let mut qkv = vec![0.0f32; conv_dim];
                    for channel in 0..conv_dim {
                        let cw = &conv_w[channel * 4..(channel + 1) * 4];
                        let s0 = conv_state[channel * 3];
                        let s1 = conv_state[channel * 3 + 1];
                        let s2 = conv_state[channel * 3 + 2];
                        let raw_val = raw_qkv[channel];
                        conv_state[channel * 3] = s1;
                        conv_state[channel * 3 + 1] = s2;
                        conv_state[channel * 3 + 2] = raw_val;
                        qkv[channel] = silu(s0 * cw[0] + s1 * cw[1] + s2 * cw[2] + raw_val * cw[3]);
                    }
                    let mut lin_out = vec![0.0f32; val_dim];
                    let ratio = lv / lk;
                    let q_scale = 1.0f32 / (kd as f32).sqrt();
                    for hv in 0..lv {
                        let hk = hv / ratio;
                        let q_raw = &qkv[hk * kd..(hk + 1) * kd];
                        let k_raw = &qkv[key_dim + hk * kd..key_dim + (hk + 1) * kd];
                        let v_raw = &qkv[2 * key_dim + hv * vd..2 * key_dim + (hv + 1) * vd];
                        let qn = (q_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                        let kn = (k_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                        let query_vec: Vec<f32> = q_raw.iter().map(|v| v / qn * q_scale).collect();
                        let key_vec: Vec<f32> = k_raw.iter().map(|v| v / kn).collect();
                        let sp = (a[hv] + dt_bias[hv]).exp().ln_1p();
                        let decay = (-(a_log[hv].exp()) * sp).exp();
                        let beta = sigmoid(b[hv]);
                        let s_off = hv * kd * vd;
                        for j in 0..vd {
                            for i in 0..kd {
                                ssm_state[s_off + i * vd + j] *= decay;
                            }
                            let mut kv_mem = 0.0f32;
                            for i in 0..kd {
                                kv_mem += ssm_state[s_off + i * vd + j] * key_vec[i];
                            }
                            let delta = (v_raw[j] - kv_mem) * beta;
                            let mut out_j = 0.0f32;
                            for i in 0..kd {
                                let nv = ssm_state[s_off + i * vd + j] + key_vec[i] * delta;
                                ssm_state[s_off + i * vd + j] = nv;
                                out_j += nv * query_vec[i];
                            }
                            lin_out[hv * vd + j] = out_j;
                        }
                    }
                    let mut gated = vec![0.0f32; val_dim];
                    for hv in 0..lv {
                        let o_sl = &lin_out[hv * vd..(hv + 1) * vd];
                        let z_sl = &z[hv * vd..(hv + 1) * vd];
                        let sq = o_sl.iter().map(|v| v * v).sum::<f32>() / (vd as f32);
                        let inv = 1.0f32 / (sq + config.rms_norm_eps).sqrt();
                        for j in 0..vd {
                            gated[hv * vd + j] = o_sl[j] * inv * lin_norm[j] * silu(z_sl[j]);
                        }
                    }
                    let delta = matvec(w_out, &gated, h, val_dim);
                    next_h.push(hidden[tok].iter().zip(delta.iter()).map(|(a, b)| a + b).collect());
                }
                hidden = next_h;
            } else {
                let heads = config.num_attention_heads;
                let kv_heads = config.num_key_value_heads;
                let head_dim = config.head_dim;
                let rd = config.rotary_dim;
                let q_dim = heads * head_dim;
                let kv_dim = kv_heads * head_dim;
                let w_q = &weights[&format!("{prefix}.self_attn.q_proj.weight")];
                let w_k = &weights[&format!("{prefix}.self_attn.k_proj.weight")];
                let w_v = &weights[&format!("{prefix}.self_attn.v_proj.weight")];
                let w_o = &weights[&format!("{prefix}.self_attn.o_proj.weight")];
                let q_norm = &weights[&format!("{prefix}.self_attn.q_norm.weight")];
                let k_norm = &weights[&format!("{prefix}.self_attn.k_norm.weight")];
                let mut k_hist = Vec::with_capacity(t);
                let mut v_hist = Vec::with_capacity(t);
                let mut q_hist = Vec::with_capacity(t);
                let mut g_hist = Vec::with_capacity(t);
                let apply_rope = |vec: &[f32], pos: usize, n_heads: usize| -> Vec<f32> {
                    let mut out = vec.to_vec();
                    let half = rd / 2;
                    let cs = &rope[pos * rd..(pos + 1) * rd];
                    for hd in 0..n_heads {
                        let base = hd * head_dim;
                        for pair in 0..half {
                            let cos_val = cs[pair];
                            let sin_val = cs[half + pair];
                            let x0 = vec[base + pair];
                            let x1 = vec[base + half + pair];
                            out[base + pair] = x0 * cos_val - x1 * sin_val;
                            out[base + half + pair] = x1 * cos_val + x0 * sin_val;
                        }
                    }
                    out
                };
                for tok in 0..t {
                    let nx = rms(&hidden[tok], in_norm);
                    let qr = matvec(w_q, &nx, 2 * q_dim, h);
                    let mut query_buf = vec![0.0f32; q_dim];
                    let mut gate_buf = vec![0.0f32; q_dim];
                    for hd in 0..heads {
                        let base = hd * 2 * head_dim;
                        let normed = rms(&qr[base..base + head_dim], q_norm);
                        query_buf[hd * head_dim..(hd + 1) * head_dim].copy_from_slice(&normed);
                        gate_buf[hd * head_dim..(hd + 1) * head_dim]
                            .copy_from_slice(&qr[base + head_dim..base + 2 * head_dim]);
                    }
                    let kr_raw = matvec(w_k, &nx, kv_dim, h);
                    let mut key_buf = vec![0.0f32; kv_dim];
                    for hd in 0..kv_heads {
                        let normed = rms(&kr_raw[hd * head_dim..(hd + 1) * head_dim], k_norm);
                        key_buf[hd * head_dim..(hd + 1) * head_dim].copy_from_slice(&normed);
                    }
                    let val_buf = matvec(w_v, &nx, kv_dim, h);
                    q_hist.push(apply_rope(&query_buf, tok, heads));
                    k_hist.push(apply_rope(&key_buf, tok, kv_heads));
                    v_hist.push(val_buf);
                    g_hist.push(gate_buf);
                }
                let mut next_h = Vec::with_capacity(t);
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let group = heads / kv_heads;
                for tok in 0..t {
                    let mut attn_out = vec![0.0f32; q_dim];
                    for hd in 0..heads {
                        let kh = hd / group;
                        let q_sl = &q_hist[tok][hd * head_dim..(hd + 1) * head_dim];
                        let mut scores = vec![0.0f32; tok + 1];
                        let mut max_s = f32::NEG_INFINITY;
                        for s_pos in 0..=tok {
                            let k_sl = &k_hist[s_pos][kh * head_dim..(kh + 1) * head_dim];
                            let sc = q_sl.iter().zip(k_sl.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                            scores[s_pos] = sc;
                            max_s = max_s.max(sc);
                        }
                        let exps: Vec<f32> = scores.iter().map(|&score| (score - max_s).exp()).collect();
                        let denom: f32 = exps.iter().sum();
                        for j in 0..head_dim {
                            let mut acc = 0.0f32;
                            for s_pos in 0..=tok {
                                acc += (exps[s_pos] / denom) * v_hist[s_pos][kh * head_dim + j];
                            }
                            attn_out[hd * head_dim + j] = acc * sigmoid(g_hist[tok][hd * head_dim + j]);
                        }
                    }
                    let delta = matvec(w_o, &attn_out, h, q_dim);
                    next_h.push(hidden[tok].iter().zip(delta.iter()).map(|(a, b)| a + b).collect());
                }
                hidden = next_h;
            }

            // MoE block
            let post_norm = &weights[&format!("{prefix}.post_attention_layernorm.weight")];
            let router = &weights[&format!("{prefix}.mlp.gate.weight")];
            let sh_gate_w = &weights[&format!("{prefix}.mlp.shared_expert_gate.weight")];
            let sh_g = &weights[&format!("{prefix}.mlp.shared_expert.gate_proj.weight")];
            let sh_u = &weights[&format!("{prefix}.mlp.shared_expert.up_proj.weight")];
            let sh_d = &weights[&format!("{prefix}.mlp.shared_expert.down_proj.weight")];
            let exp_gu = &weights[&format!("{prefix}.mlp.experts.gate_up_proj")];
            let exp_d = &weights[&format!("{prefix}.mlp.experts.down_proj")];
            let n_exp = config.num_experts;
            let top_k = config.num_experts_per_tok;
            let mff = config.moe_intermediate_size;
            let sff = config.shared_expert_intermediate_size;

            for tok in 0..t {
                let nx = rms(&hidden[tok], post_norm);
                let sg = matvec(sh_g, &nx, sff, h);
                let su = matvec(sh_u, &nx, sff, h);
                let sact: Vec<f32> = sg.iter().zip(su.iter()).map(|(&a, &b)| silu(a) * b).collect();
                let mut delta = matvec(sh_d, &sact, h, sff);
                let sg_logit: f32 = sh_gate_w.iter().zip(nx.iter()).map(|(&a, &b)| a * b).sum();
                let sg_scale = sigmoid(sg_logit);
                for v in &mut delta {
                    *v *= sg_scale;
                }

                let r_logits = matvec(router, &nx, n_exp, h);
                let r_max = r_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut r_probs: Vec<f32> = r_logits.iter().map(|&v| (v - r_max).exp()).collect();
                let r_sum: f32 = r_probs.iter().sum();
                for v in &mut r_probs {
                    *v /= r_sum;
                }
                let mut picked = Vec::with_capacity(top_k);
                let mut w_sum = 0.0f32;
                for _ in 0..top_k {
                    let mut best_i = 0usize;
                    let mut best_p = -1.0f32;
                    for (idx, &pr) in r_probs.iter().enumerate() {
                        if pr > best_p {
                            best_p = pr;
                            best_i = idx;
                        }
                    }
                    picked.push((best_i, best_p));
                    w_sum += best_p;
                    r_probs[best_i] = -2.0;
                }
                for (e_idx, raw_w) in picked {
                    let rw = raw_w / w_sum;
                    let gu_base = e_idx * 2 * mff * h;
                    let g_mat = &exp_gu[gu_base..gu_base + mff * h];
                    let u_mat = &exp_gu[gu_base + mff * h..gu_base + 2 * mff * h];
                    let d_mat = &exp_d[e_idx * h * mff..(e_idx + 1) * h * mff];
                    let eg = matvec(g_mat, &nx, mff, h);
                    let eu = matvec(u_mat, &nx, mff, h);
                    let eact: Vec<f32> = eg.iter().zip(eu.iter()).map(|(&a, &b)| silu(a) * b).collect();
                    let eout = matvec(d_mat, &eact, h, mff);
                    for j in 0..h {
                        delta[j] += rw * eout[j];
                    }
                }
                for j in 0..h {
                    hidden[tok][j] += delta[j];
                }
            }
        }

        let final_norm = &weights["model.language_model.norm.weight"];
        let head = &weights["lm_head.weight"];
        let last_norm = rms(&hidden[t - 1], final_norm);
        matvec(head, &last_norm, vocab, h)
    }

    #[test]
    fn qwen35_moe_gpu_matches_fp32_reference_prefill_and_decode() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-moe-fp32-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (config, weights) = write_tiny_qwen35_moe_dir(&root, 128, 64, 64, 8, 2, false);

        let resident = Qwen35Model::load_with_moe_offload(
            &root, &config, 32, false, false, false, false, 0, 0, None,
        )
        .unwrap();
        let offloaded = Qwen35Model::load_with_moe_offload(
            &root, &config, 32, false, false, false, false, 0, 4, None,
        )
        .unwrap();

        let prompt = vec![1i32, 3, 5, 7, 9];
        let ref_prefill = qwen35_moe_cpu_ref_forward(&config, &weights, &prompt);
        let res_prefill = resident.prefill(&prompt).unwrap();
        let off_prefill = offloaded.prefill(&prompt).unwrap();

        let diff_res = ref_prefill
            .iter()
            .zip(res_prefill.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let diff_off = ref_prefill
            .iter()
            .zip(off_prefill.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_res < 1e-4, "MoE FP32 prefill resident vs ref diff={diff_res}");
        assert!(diff_off < 1e-4, "MoE FP32 prefill LRU offload vs ref diff={diff_off}");

        let mut full_seq = prompt.clone();
        for next_tok in [11i32, 13, 17] {
            full_seq.push(next_tok);
            let ref_dec = qwen35_moe_cpu_ref_forward(&config, &weights, &full_seq);
            let res_dec = resident.decode_step(next_tok).unwrap();
            let off_dec = offloaded.decode_step(next_tok).unwrap();
            let d_res = ref_dec
                .iter()
                .zip(res_dec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let d_off = ref_dec
                .iter()
                .zip(off_dec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(d_res < 1e-4, "MoE FP32 decode tok={next_tok} resident diff={d_res}");
            assert!(d_off < 1e-4, "MoE FP32 decode tok={next_tok} offload diff={d_off}");
        }
        let (hits, misses, slots) = offloaded.moe_cache_stats().unwrap();
        assert_eq!(slots, 4);
        assert!(hits + misses > 0 && misses > 0, "expected LRU misses: hits={hits} misses={misses}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_moe_nf4_resident_matches_lru_offload() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-moe-nf4-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (config, _weights) = write_tiny_qwen35_moe_dir(&root, 256, 128, 128, 8, 2, true);

        let resident = Qwen35Model::load_with_moe_offload(
            &root, &config, 32, true, true, true, false, 0, 0, None,
        )
        .unwrap();
        let offloaded = Qwen35Model::load_with_moe_offload(
            &root, &config, 32, true, true, true, false, 0, 4, None,
        )
        .unwrap();

        let prompt = vec![2i32, 4, 6, 8, 10, 12];
        let res_pre = resident.prefill(&prompt).unwrap();
        let off_pre = offloaded.prefill(&prompt).unwrap();
        let diff_pre = res_pre
            .iter()
            .zip(off_pre.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_pre < 1e-5, "MoE NF4 prefill resident vs LRU offload diff={diff_pre}");

        for next_tok in [14i32, 16, 18, 20] {
            let res_dec = resident.decode_step(next_tok).unwrap();
            let off_dec = offloaded.decode_step(next_tok).unwrap();
            let diff_dec = res_dec
                .iter()
                .zip(off_dec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_dec < 1e-5, "MoE NF4 decode tok={next_tok} diff={diff_dec}");
        }
        let (hits, misses, slots) = offloaded.moe_cache_stats().unwrap();
        assert_eq!(slots, 4);
        assert!(misses > 0, "expected evictions/misses: hits={hits} misses={misses}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_moe_batch_load_matches_single_load() {
        let root = std::env::temp_dir().join(format!("swage-qwen35-moe-batch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (config, _weights) = write_tiny_qwen35_moe_dir(&root, 256, 128, 128, 8, 2, true);

        for cache_slots in [0usize, 4usize] {
            let single = Qwen35Model::load_with_moe_offload_inner(
                &root, &config, 32, true, true, true, false, 0, cache_slots, None, false, false,
            )
            .unwrap();
            let batched = Qwen35Model::load_with_moe_offload_inner(
                &root, &config, 32, true, true, true, false, 0, cache_slots, None, true, false,
            )
            .unwrap();

            let prompt = vec![1i32, 3, 5, 7, 9, 11];
            let single_pre = single.prefill(&prompt).unwrap();
            let batched_pre = batched.prefill(&prompt).unwrap();
            let diff_pre = single_pre
                .iter()
                .zip(batched_pre.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_pre < 1e-5,
                "MoE batch vs single prefill cache_slots={cache_slots} diff={diff_pre}"
            );

            for next_tok in [13i32, 15, 17] {
                let single_dec = single.decode_step(next_tok).unwrap();
                let batched_dec = batched.decode_step(next_tok).unwrap();
                let diff_dec = single_dec
                    .iter()
                    .zip(batched_dec.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff_dec < 1e-5,
                    "MoE batch vs single decode cache_slots={cache_slots} tok={next_tok} diff={diff_dec}"
                );
            }
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn kv_cache_q8_0_parity_qwen35() {
        let root = std::env::temp_dir().join(format!("swage_q35_kvq8_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let config = write_tiny_qwen35_dir(&root, true);
        let prompt = vec![1i32, 3, 5, 7, 9, 11, 13, 15];

        let bf16_model = Qwen35Model::load(&root, &config, 32, true, false, false, false, None).unwrap();
        let q8_model = Qwen35Model::load(&root, &config, 32, true, false, false, false, None).unwrap();
        q8_model.set_kv_quant(1).unwrap();

        let ref_pre = bf16_model.prefill(&prompt).unwrap();
        let q8_pre = q8_model.prefill(&prompt).unwrap();
        let pre_diff = ref_pre
            .iter()
            .zip(&q8_pre)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(pre_diff < 0.2, "qwen35 q8_0 prefill max_diff={pre_diff}");

        let (bf16_snap, _, _) = bf16_model.state_save(false).unwrap();
        let (q8_snap, saved_kv, _) = q8_model.state_save(false).unwrap();
        assert_eq!(saved_kv, prompt.len());
        assert!(
            q8_snap.len() < bf16_snap.len(),
            "expected q8_0 state snapshot smaller than bf16 ({} vs {})",
            q8_snap.len(),
            bf16_snap.len()
        );

        let ref_dec = bf16_model.decode_step(17).unwrap();
        let q8_dec = q8_model.decode_step(17).unwrap();
        let dec_diff = ref_dec
            .iter()
            .zip(&q8_dec)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(dec_diff < 0.25, "qwen35 q8_0 decode max_diff={dec_diff}");

        q8_model.state_restore(&q8_snap, saved_kv, false, 0).unwrap();
        let restored = q8_model.decode_step(17).unwrap();
        let restore_diff = q8_dec
            .iter()
            .zip(&restored)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(restore_diff < 1e-5, "qwen35 q8_0 restore diff={restore_diff}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn phase5_qwen3_moe_gpt_oss_cpu_hybrid_and_moe_qlora_parity() {
        use safetensors::tensor::{serialize, TensorView};
        use safetensors::Dtype;
        use serde_json::json;

        let root = std::env::temp_dir().join(format!("swage_phase5_moe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let q3_dir = root.join("qwen3_moe");
        let gpt_dir = root.join("gpt_oss");
        fs::create_dir_all(&q3_dir).unwrap();
        fs::create_dir_all(&gpt_dir).unwrap();

        let hidden = 128usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let vocab = 64usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let moe_ff = 64usize;

        let make_vals = |len: usize, seed: f32, scale: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.137).sin()) * scale).collect()
        };
        let to_bytes = |values: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out
        };
        let write_dir = |dir: &Path, cfg: &serde_json::Value, mut tensors: Vec<(String, Vec<usize>, Vec<u8>)>| {
            fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg).unwrap()).unwrap();
            tensors.sort_by(|left, right| left.0.cmp(&right.0));
            let views: Vec<(&str, TensorView<'_>)> = tensors
                .iter()
                .map(|(name, shape, data)| (name.as_str(), TensorView::new(Dtype::F32, shape.clone(), data).unwrap()))
                .collect();
            fs::write(dir.join("model.safetensors"), serialize(views, &None).unwrap()).unwrap();
        };

        let build_moe_tensors = |include_qk_norm: bool, include_sinks: bool| -> Vec<(String, Vec<usize>, Vec<u8>)> {
            let mut tensors = vec![
                ("model.embed_tokens.weight".into(), vec![vocab, hidden], to_bytes(&make_vals(vocab * hidden, 1.0, 0.08))),
                ("model.norm.weight".into(), vec![hidden], to_bytes(&vec![1.0f32; hidden])),
            ];
            for layer in 0..2 {
                let prefix = format!("model.layers.{layer}");
                tensors.push((format!("{prefix}.input_layernorm.weight"), vec![hidden], to_bytes(&vec![1.0f32; hidden])));
                tensors.push((format!("{prefix}.post_attention_layernorm.weight"), vec![hidden], to_bytes(&vec![1.0f32; hidden])));
                tensors.push((format!("{prefix}.self_attn.q_proj.weight"), vec![q_dim, hidden], to_bytes(&make_vals(q_dim * hidden, 2.0 + layer as f32, 0.05))));
                tensors.push((format!("{prefix}.self_attn.k_proj.weight"), vec![kv_dim, hidden], to_bytes(&make_vals(kv_dim * hidden, 3.0 + layer as f32, 0.05))));
                tensors.push((format!("{prefix}.self_attn.v_proj.weight"), vec![kv_dim, hidden], to_bytes(&make_vals(kv_dim * hidden, 4.0 + layer as f32, 0.05))));
                tensors.push((format!("{prefix}.self_attn.o_proj.weight"), vec![hidden, q_dim], to_bytes(&make_vals(hidden * q_dim, 5.0 + layer as f32, 0.05))));
                if include_qk_norm {
                    tensors.push((format!("{prefix}.self_attn.q_norm.weight"), vec![head_dim], to_bytes(&vec![1.0f32; head_dim])));
                    tensors.push((format!("{prefix}.self_attn.k_norm.weight"), vec![head_dim], to_bytes(&vec![1.0f32; head_dim])));
                }
                if include_sinks {
                    tensors.push((format!("{prefix}.self_attn.sinks"), vec![heads], to_bytes(&vec![0.1f32, -0.2, 0.3, 0.0])));
                }
                tensors.push((format!("{prefix}.mlp.gate.weight"), vec![num_experts, hidden], to_bytes(&make_vals(num_experts * hidden, 6.0 + layer as f32, 0.08))));
                for expert in 0..num_experts {
                    tensors.push((format!("{prefix}.mlp.experts.{expert}.gate_proj.weight"), vec![moe_ff, hidden], to_bytes(&make_vals(moe_ff * hidden, 10.0 + expert as f32 + layer as f32 * 5.0, 0.04))));
                    tensors.push((format!("{prefix}.mlp.experts.{expert}.up_proj.weight"), vec![moe_ff, hidden], to_bytes(&make_vals(moe_ff * hidden, 20.0 + expert as f32 + layer as f32 * 5.0, 0.04))));
                    tensors.push((format!("{prefix}.mlp.experts.{expert}.down_proj.weight"), vec![hidden, moe_ff], to_bytes(&make_vals(hidden * moe_ff, 30.0 + expert as f32 + layer as f32 * 5.0, 0.04))));
                }
            }
            tensors
        };

        // 1. Qwen3-MoE (per-expert safetensors, non-gated Q, QK-norm, no shared expert).
        let q3_cfg_val = json!({
            "model_type": "qwen3_moe",
            "tie_word_embeddings": true,
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_ff
        });
        write_dir(&q3_dir, &q3_cfg_val, build_moe_tensors(true, false));
        let q3_cfg = crate::config::parse_qwen35_config(q3_cfg_val).unwrap();
        let q3_gpu = Qwen35Model::load_with_moe_offload(&q3_dir, &q3_cfg, 32, false, false, false, false, 0, 0, None).unwrap();
        let q3_hyb = Qwen35Model::load_with_moe_offload(&q3_dir, &q3_cfg, 32, false, false, false, false, 0, 4, None).unwrap();
        q3_hyb.set_cpu_moe_layers(2).unwrap();
        let pre_gpu = q3_gpu.prefill(&[1, 3, 5, 7]).unwrap();
        let pre_hyb = q3_hyb.prefill(&[1, 3, 5, 7]).unwrap();
        let hyb_diff = pre_gpu.iter().zip(&pre_hyb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(hyb_diff < 1e-4, "qwen3_moe CPU+GPU hybrid vs GPU diff={hyb_diff}");

        let dec_gpu = q3_gpu.decode_step(9).unwrap();
        let dec_hyb = q3_hyb.decode_step(9).unwrap();
        let hyb_dec_diff = dec_gpu.iter().zip(&dec_hyb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(hyb_dec_diff < 1e-4, "qwen3_moe CPU+GPU hybrid decode diff={hyb_dec_diff}");

        // 2. gpt-oss (clamped SwiGLU + attn sinks + alternating sliding window, no QK-norm).
        let gpt_cfg_val = json!({
            "model_type": "gpt_oss",
            "tie_word_embeddings": true,
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5,
            "num_local_experts": num_experts,
            "num_experts_per_tok": top_k,
            "intermediate_size": moe_ff,
            "sliding_window": 4
        });
        write_dir(&gpt_dir, &gpt_cfg_val, build_moe_tensors(false, true));
        let gpt_cfg = crate::config::parse_qwen35_config(gpt_cfg_val).unwrap();
        let gpt_model = Qwen35Model::load_with_moe_offload(&gpt_dir, &gpt_cfg, 32, false, false, false, false, 0, 0, None).unwrap();
        let gpt_pre = gpt_model.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
        let gpt_dec = gpt_model.decode_step(7).unwrap();
        assert!(gpt_pre.iter().all(|v| v.is_finite()) && gpt_dec.iter().all(|v| v.is_finite()));

        // 3. MoE QLoRA training convergence through routed experts + attention LoRA.
        let target_mask = resolve_qwen35_lora_targets(Some("q_proj,k_proj,v_proj,o_proj")).unwrap().1;
        q3_gpu.init_lora(4, 4.0, target_mask, 42).unwrap();
        let inputs: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let labels: Vec<i32> = vec![-100, 2, 3, 4, 5, 6, 7, 8];
        q3_gpu.zero_grad().unwrap();
        let (first_loss, valid) = q3_gpu.train_sft_step(&inputs, &labels, 1.0, true).unwrap();
        assert!(valid > 0 && first_loss.is_finite());
        q3_gpu.optimizer_step(5e-3, 0.0, 1.0).unwrap();
        let mut last_loss = first_loss;
        for _step in 2..=6 {
            q3_gpu.zero_grad().unwrap();
            let (loss, _) = q3_gpu.train_sft_step(&inputs, &labels, 1.0, true).unwrap();
            q3_gpu.optimizer_step(5e-3, 0.0, 1.0).unwrap();
            last_loss = loss;
        }
        assert!(last_loss.is_finite() && last_loss < first_loss, "MoE QLoRA SFT loss did not drop: {first_loss} -> {last_loss}");

        // 4. Verify hidden_state returns [count, hidden] finite values.
        let h_out = gpt_model.hidden_state(&[1, 2, 3], hidden).unwrap();
        assert_eq!(h_out.len(), 3 * hidden);
        assert!(h_out.iter().all(|v| v.is_finite()));

        let _ = fs::remove_dir_all(&root);
    }
}
