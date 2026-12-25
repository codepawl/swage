//! Exact NF4 memory planner and `--fit` auto-offload selector.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use anyhow::{bail, Result};
use serde::Serialize;

use crate::config::{is_default_targets, resolve_lora_targets, shape, ModelConfig, Qwen35Config};
use crate::ffi::{system_memory_bytes, NativeLib};
use crate::qwen35::resolve_qwen35_lora_targets;

#[derive(Debug, Clone, Serialize)]
pub struct RecommendedFlags {
    pub nf4: bool,
    pub bf16: bool,
    pub flash: bool,
    pub checkpoint_blocks: bool,
    pub checkpoint_layers: usize,
    pub kept_layers: usize,
    pub activation_storage: String,
    pub host_checkpoints: bool,
    pub async_checkpoints: bool,
    pub host_embeddings: bool,
    pub stream_embeddings: bool,
    pub host_layers: usize,
    pub targets: Vec<String>,
    pub rank: usize,
    pub batch: usize,
    pub length: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlanReport {
    pub assumptions: String,
    pub targets: Vec<String>,
    pub components_bytes: BTreeMap<String, u64>,
    pub estimated_bytes: u64,
    pub reserve_mib: i64,
    pub budget_bytes: u64,
    pub pinned_host_bytes: u64,
    pub pinned_embedding_bytes: u64,
    pub pinned_checkpoint_bytes: u64,
    pub pinned_code_bytes: u64,
    pub host_embedding_bytes: u64,
    pub total_host_bytes: u64,
    pub embedding_file_bytes: u64,
    pub cache_file_bytes: u64,
    pub trainable: u64,
    pub excludes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FitReport {
    #[serde(flatten)]
    pub plan: PlanReport,
    pub fits: bool,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: Option<u64>,
    pub recommended: RecommendedFlags,
    pub advice: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PlanOptions<'a> {
    pub targets: Option<&'a str>,
    pub host_embeddings: bool,
    pub host_checkpoints: bool,
    pub host_layers: usize,
    pub stream_embeddings: bool,
    pub async_checkpoints: bool,
    pub checkpoint_layers: Option<usize>,
    pub accumulate_steps: usize,
    pub dpo: bool,
    pub reserve_mib: i64,
}

pub fn detect_system_memory() -> Option<(u64, u64)> {
    system_memory_bytes()
}

pub fn reconcile_gpu_memory(
    cuda_mem: Option<(u64, u64)>,
    smi_mem: Option<(u64, u64)>,
) -> Option<(u64, u64)> {
    match (cuda_mem, smi_mem) {
        (Some((cuda_free, cuda_total)), Some((smi_free, smi_total))) => {
            let max_total = cuda_total.max(smi_total);
            let abs_diff = cuda_total.abs_diff(smi_total);
            if max_total > 0 && abs_diff.saturating_mul(20) <= max_total {
                Some((cuda_free.min(smi_free), cuda_total))
            } else {
                Some((cuda_free, cuda_total))
            }
        }
        (Some(cuda), None) => Some(cuda),
        (None, Some(smi)) => Some(smi),
        (None, None) => None,
    }
}

fn select_nvidia_smi_index() -> Option<usize> {
    let raw = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(value) => value.trim().to_string(),
        Err(_) => return Some(0),
    };
    if raw.is_empty() {
        return Some(0);
    }
    let first = raw.split(',').next()?.trim();
    if first.is_empty() {
        return Some(0);
    }
    first.parse::<usize>().ok()
}

pub fn nvidia_smi_gpu_memory() -> Option<(u64, u64)> {
    let index = select_nvidia_smi_index()?;
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().nth(index)?.trim();
    let (free_s, total_s) = line.split_once(',')?;
    let free_mib: u64 = free_s.trim().parse().ok()?;
    let total_mib: u64 = total_s.trim().parse().ok()?;
    Some((free_mib << 20, total_mib << 20))
}

pub fn detect_gpu_memory(lib_override: Option<&Path>) -> Option<(u64, u64)> {
    let cuda_mem = NativeLib::load(lib_override)
        .ok()
        .and_then(|lib| lib.gpu_memory_bytes());
    let smi_mem = nvidia_smi_gpu_memory();
    reconcile_gpu_memory(cuda_mem, smi_mem)
}

fn align_up_256(bytes: u64) -> u64 {
    (bytes + 255) & !255
}

fn qwen35_can_nf4(rows: usize, cols: usize) -> bool {
    rows % 8 == 0 && cols % 128 == 0
}

/// Returns `(aligned_code_bytes, scale_bytes)` for one Qwen 3.5 layer matching `qwen35.cuh`.
pub fn qwen35_layer_nf4_bytes(config: &Qwen35Config, is_linear: bool) -> (u64, u64) {
    let h = config.hidden_size;
    let ff = config.intermediate_size;
    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let lin_key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
    let lin_val_dim = config.linear_num_value_heads * config.linear_value_head_dim;
    let conv_dim = 2 * lin_key_dim + lin_val_dim;
    let mut code_cursor = 0u64;
    let mut scale_bytes = 0u64;
    let mut add = |rows: usize, cols: usize| {
        if qwen35_can_nf4(rows, cols) {
            let numel = (rows as u64) * (cols as u64);
            code_cursor = align_up_256(code_cursor) + numel / 2;
            scale_bytes += (numel / 64) * 2;
        }
    };
    if is_linear {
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
    (align_up_256(code_cursor), scale_bytes)
}

fn qwen35_layer_dense_bytes(config: &Qwen35Config, is_linear: bool) -> u64 {
    let h = config.hidden_size as u64;
    let head_dim = config.head_dim as u64;
    let lin_v_heads = config.linear_num_value_heads as u64;
    let lin_kd = config.linear_key_head_dim as u64;
    let lin_vd = config.linear_value_head_dim as u64;
    let conv_dim = 2 * (config.linear_num_key_heads as u64) * lin_kd + lin_v_heads * lin_vd;
    let mut bytes = 2 * h * 4;
    if is_linear {
        // in_proj_a and in_proj_b stay BF16; conv1d, a_log, dt_bias, and norm stay F32.
        bytes += 2 * lin_v_heads * h * 2;
        bytes += (conv_dim * 4 + 2 * lin_v_heads + lin_vd) * 4;
    } else {
        bytes += 2 * head_dim * 4;
    }
    if config.is_moe() {
        // Dense F32 router [num_experts, h] + shared_expert_gate [1, h] for routing precision.
        bytes += ((config.num_experts as u64) + 1) * h * 4;
    }
    bytes
}

/// Exact aligned byte footprint of one routed MoE expert (`gate`, `up`, `down`), matching `native/qwen35.cuh`.
pub fn qwen35_expert_slot_bytes(config: &Qwen35Config, use_nf4: bool) -> u64 {
    if !config.is_moe() {
        return 0;
    }
    let h = config.hidden_size;
    let moe_ff = config.moe_intermediate_size;
    let numel = (h as u64) * (moe_ff as u64);
    let mut cursor = 0u64;
    if use_nf4 && qwen35_can_nf4(moe_ff, h) && qwen35_can_nf4(h, moe_ff) {
        let code_bytes = numel / 2;
        let scale_bytes = (numel / 64) * 2;
        for _ in 0..3 {
            cursor = align_up_256(cursor) + code_bytes;
            cursor = align_up_256(cursor) + scale_bytes;
        }
    } else {
        let elem_bytes = if use_nf4 { 2u64 } else { 4u64 };
        let mat_bytes = numel * elem_bytes;
        for _ in 0..3 {
            cursor = align_up_256(cursor) + mat_bytes;
        }
    }
    align_up_256(cursor)
}

fn qwen35_max_matrix_numel(config: &Qwen35Config, quantize_lm_head: bool) -> u64 {
    let h = config.hidden_size as u64;
    let ff = config.intermediate_size as u64;
    let q_dim = (config.num_attention_heads * config.head_dim) as u64;
    let kv_dim = (config.num_key_value_heads * config.head_dim) as u64;
    let lin_key_dim = (config.linear_num_key_heads * config.linear_key_head_dim) as u64;
    let lin_val_dim = (config.linear_num_value_heads * config.linear_value_head_dim) as u64;
    let conv_dim = 2 * lin_key_dim + lin_val_dim;
    let mut max_numel = h * ff;
    if config.is_moe() {
        max_numel = max_numel.max(h * (config.moe_intermediate_size as u64));
    }
    max_numel = max_numel.max(h * 2 * q_dim);
    max_numel = max_numel.max(h * kv_dim);
    max_numel = max_numel.max(h * q_dim);
    max_numel = max_numel.max(h * conv_dim);
    max_numel = max_numel.max(h * lin_val_dim);
    if quantize_lm_head {
        max_numel = max_numel.max((config.vocab_size as u64) * h);
    }
    max_numel
}

/// Computes the VRAM hot-expert LRU cache slot count for Qwen 3.5 MoE inference.
/// Returns `0` when all `depth * num_experts` fit directly in GPU VRAM.
pub fn qwen35_inference_expert_cache_slots(
    config: &Qwen35Config,
    max_time: usize,
    use_nf4: bool,
    quantize_lm_head: bool,
    host_embeddings: bool,
    vram_free_bytes: u64,
    reserve_mib: u64,
) -> usize {
    if !config.is_moe() {
        return 0;
    }
    let depth = config.num_hidden_layers;
    let total_experts = depth * config.num_experts;
    let slot_bytes = qwen35_expert_slot_bytes(config, use_nf4);
    let total_expert_bytes = (total_experts as u64) * slot_bytes;
    let mut total_codes = 0u64;
    let mut total_scales = 0u64;
    let mut total_dense = (config.hidden_size as u64) * 4;
    let mut num_linear = 0u64;
    let mut num_full = 0u64;
    for &is_linear in &config.layer_is_linear {
        let (code_b, scale_b) = qwen35_layer_nf4_bytes(config, is_linear);
        total_codes += code_b;
        total_scales += scale_b;
        total_dense += qwen35_layer_dense_bytes(config, is_linear);
        if is_linear {
            num_linear += 1;
        } else {
            num_full += 1;
        }
    }
    let (tables_vram, _) =
        qwen35_table_vram_bytes(config, use_nf4, quantize_lm_head, host_embeddings);
    let kv_bytes =
        num_full * 2 * (config.num_key_value_heads as u64) * (max_time as u64) * (config.head_dim as u64) * 2;
    let lin_key_dim = (config.linear_num_key_heads * config.linear_key_head_dim) as u64;
    let lin_val_dim = (config.linear_num_value_heads * config.linear_value_head_dim) as u64;
    let conv_dim = 2 * lin_key_dim + lin_val_dim;
    let ssm_bytes = num_linear
        * (conv_dim * 3
            + (config.linear_num_value_heads as u64)
                * (config.linear_key_head_dim as u64)
                * (config.linear_value_head_dim as u64))
        * 4;
    let expand_bytes = qwen35_max_matrix_numel(config, false) * 2;
    let scratch_bytes = 256u64 << 20;
    let reserve_bytes = reserve_mib << 20;
    let resident =
        tables_vram + total_codes + total_scales + total_dense + kv_bytes + ssm_bytes + expand_bytes + scratch_bytes + reserve_bytes;
    if resident.saturating_add(total_expert_bytes) <= vram_free_bytes {
        return 0;
    }
    let avail = vram_free_bytes.saturating_sub(resident.saturating_add(slot_bytes));
    let min_slots = (config.num_experts_per_tok * 2).max(16).min(total_experts.saturating_sub(1));
    let fitted = (avail / slot_bytes.max(1)) as usize;
    fitted.clamp(min_slots.max(1), total_experts.saturating_sub(1).max(1))
}

fn qwen35_table_vram_bytes(
    config: &Qwen35Config,
    use_nf4: bool,
    quantize_lm_head: bool,
    host_embeddings: bool,
) -> (u64, u64) {
    let vh = (config.vocab_size as u64) * (config.hidden_size as u64);
    let nf4_table = if use_nf4 && qwen35_can_nf4(config.vocab_size, config.hidden_size) {
        vh / 2 + (vh / 64) * 2
    } else if use_nf4 {
        vh * 2
    } else {
        vh * 4
    };
    let dense_table = if use_nf4 { vh * 2 } else { vh * 4 };
    let embed_vram = if host_embeddings {
        0
    } else if config.tie_word_embeddings && quantize_lm_head {
        nf4_table
    } else {
        dense_table
    };
    let head_vram = if config.tie_word_embeddings {
        0
    } else if quantize_lm_head {
        nf4_table
    } else {
        dense_table
    };
    let host_embed_bytes = if host_embeddings { dense_table } else { 0 };
    (embed_vram + head_vram, host_embed_bytes)
}

/// Computes the minimum `host_layers` needed so Qwen 3.5 inference fits inside `vram_free_bytes`.
pub fn qwen35_inference_host_layers(
    config: &Qwen35Config,
    max_time: usize,
    use_nf4: bool,
    quantize_lm_head: bool,
    host_embeddings: bool,
    load_mtp: bool,
    vram_free_bytes: u64,
    reserve_mib: u64,
) -> usize {
    if !use_nf4 {
        return 0;
    }
    let depth = config.num_hidden_layers;
    let mut layer_codes = Vec::with_capacity(depth);
    let mut total_scales = 0u64;
    let mut total_dense = (config.hidden_size as u64) * 4;
    let mut num_linear = 0u64;
    let mut num_full = 0u64;
    for &is_linear in &config.layer_is_linear {
        let (code_b, scale_b) = qwen35_layer_nf4_bytes(config, is_linear);
        layer_codes.push(code_b);
        total_scales += scale_b;
        total_dense += qwen35_layer_dense_bytes(config, is_linear);
        if is_linear {
            num_linear += 1;
        } else {
            num_full += 1;
        }
    }
    let total_codes: u64 = layer_codes.iter().sum();
    let (tables_vram, _) =
        qwen35_table_vram_bytes(config, use_nf4, quantize_lm_head, host_embeddings);
    let kv_bytes =
        num_full * 2 * (config.num_key_value_heads as u64) * (max_time as u64) * (config.head_dim as u64) * 2;
    let lin_key_dim = (config.linear_num_key_heads * config.linear_key_head_dim) as u64;
    let lin_val_dim = (config.linear_num_value_heads * config.linear_value_head_dim) as u64;
    let conv_dim = 2 * lin_key_dim + lin_val_dim;
    let ssm_bytes = num_linear
        * (conv_dim * 3
            + (config.linear_num_value_heads as u64)
                * (config.linear_key_head_dim as u64)
                * (config.linear_value_head_dim as u64))
        * 4;
    let mtp_bytes = if load_mtp {
        let (mtp_c, mtp_s) = qwen35_layer_nf4_bytes(config, false);
        let h = config.hidden_size as u64;
        let fc_bytes = (2 * h * h) / 2 + (2 * h * h) / 64 * 2;
        mtp_c
            + mtp_s
            + fc_bytes
            + 2 * (config.num_key_value_heads as u64) * (max_time as u64) * (config.head_dim as u64) * 2
            + 4 * (conv_dim * 3 * num_linear + ssm_bytes / 4)
    } else {
        0
    };
    let expand_bytes = qwen35_max_matrix_numel(config, false) * 2;
    let scratch_bytes = 256u64 << 20;
    let reserve_bytes = reserve_mib << 20;
    let resident =
        tables_vram + total_scales + total_dense + kv_bytes + ssm_bytes + mtp_bytes + expand_bytes + scratch_bytes + reserve_bytes;
    if resident.saturating_add(total_codes) <= vram_free_bytes {
        return 0;
    }
    let mut prefix_max = 0u64;
    let mut prefix_sum = 0u64;
    for host_layers in 1..=depth {
        prefix_max = prefix_max.max(layer_codes[host_layers - 1]);
        prefix_sum += layer_codes[host_layers - 1];
        let vram_codes = total_codes - prefix_sum + 2 * prefix_max;
        if resident.saturating_add(vram_codes) <= vram_free_bytes {
            return host_layers;
        }
    }
    depth
}

pub fn plan_qwen35(
    config: &Qwen35Config,
    batch: usize,
    length: usize,
    rank: usize,
    opts: &PlanOptions<'_>,
) -> Result<PlanReport> {
    if batch != 1 {
        bail!("Qwen 3.5 planning currently supports --batch 1");
    }
    if opts.reserve_mib < 0 || opts.accumulate_steps < 1 {
        bail!("Use nonnegative reserve and positive accumulation");
    }
    if length == 0 || length > config.max_position_embeddings {
        bail!(
            "Invalid length {length} for Qwen 3.5 max_position_embeddings {}",
            config.max_position_embeddings
        );
    }
    let depth = config.num_hidden_layers;
    if opts.host_layers > depth {
        bail!("--host-layers ({}) exceeds num_hidden_layers ({depth})", opts.host_layers);
    }
    if opts.host_embeddings && config.tie_word_embeddings {
        bail!("Host embeddings require an untied lm_head for Qwen 3.5");
    }
    let (resolved_targets, _) = if rank > 0 {
        resolve_qwen35_lora_targets(opts.targets)?
    } else {
        (Vec::new(), 0)
    };
    let h = config.hidden_size as u64;
    let ff = config.intermediate_size as u64;
    let q_dim = (config.num_attention_heads * config.head_dim) as u64;
    let kv_dim = (config.num_key_value_heads * config.head_dim) as u64;
    let lin_key_dim = (config.linear_num_key_heads * config.linear_key_head_dim) as u64;
    let lin_val_dim = (config.linear_num_value_heads * config.linear_value_head_dim) as u64;
    let conv_dim = 2 * lin_key_dim + lin_val_dim;
    let mut layer_codes = Vec::with_capacity(depth);
    let mut total_scales = 0u64;
    let mut total_dense = h * 4;
    let mut trainable = 0u64;
    let mut num_linear = 0u64;
    let mut num_full = 0u64;
    let has_target = |name: &str| resolved_targets.iter().any(|item| item == name);
    for &is_linear in &config.layer_is_linear {
        let (code_b, scale_b) = qwen35_layer_nf4_bytes(config, is_linear);
        layer_codes.push(code_b);
        total_scales += scale_b;
        total_dense += qwen35_layer_dense_bytes(config, is_linear);
        if is_linear {
            num_linear += 1;
            if has_target("in_proj_qkv") {
                trainable += (rank as u64) * (h + conv_dim);
            }
            if has_target("in_proj_z") {
                trainable += (rank as u64) * (h + lin_val_dim);
            }
            if has_target("out_proj") {
                trainable += (rank as u64) * (lin_val_dim + h);
            }
        } else {
            num_full += 1;
            if has_target("q_proj") {
                trainable += (rank as u64) * (h + 2 * q_dim);
            }
            if has_target("k_proj") {
                trainable += (rank as u64) * (h + kv_dim);
            }
            if has_target("v_proj") {
                trainable += (rank as u64) * (h + kv_dim);
            }
            if has_target("o_proj") {
                trainable += (rank as u64) * (q_dim + h);
            }
        }
        if has_target("gate_proj") {
            trainable += (rank as u64) * (h + ff);
        }
        if has_target("up_proj") {
            trainable += (rank as u64) * (h + ff);
        }
        if has_target("down_proj") {
            trainable += (rank as u64) * (ff + h);
        }
    }
    let total_codes: u64 = layer_codes.iter().sum();
    let pinned_code_bytes: u64 = layer_codes[..opts.host_layers].iter().sum();
    let max_slot_bytes = layer_codes[..opts.host_layers].iter().copied().max().unwrap_or(0);
    let nf4_codes_vram = if opts.host_layers > 0 {
        total_codes - pinned_code_bytes + 2 * max_slot_bytes
    } else {
        total_codes
    };
    let nf4_vram = nf4_codes_vram + total_scales + total_dense;
    let total_experts = depth * config.num_experts;
    let expert_slot_bytes = qwen35_expert_slot_bytes(config, true);
    let total_expert_bytes = (total_experts as u64) * expert_slot_bytes;
    let (tables_vram, resident_host_embed) =
        qwen35_table_vram_bytes(config, true, config.is_moe(), opts.host_embeddings);
    let rows = length as u64;
    let checkpoints = if rank > 0 && !config.is_moe() {
        2 * (depth as u64) * rows * h
    } else {
        0
    };
    let kv_bytes = if num_full > 0 {
        num_full * 2 * (config.num_key_value_heads as u64) * rows * (config.head_dim as u64) * 2
    } else {
        0
    };
    let ssm_bytes = num_linear
        * (conv_dim * 3
            + (config.linear_num_value_heads as u64)
                * (config.linear_key_head_dim as u64)
                * (config.linear_value_head_dim as u64))
        * 4;
    let expand_bytes = qwen35_max_matrix_numel(config, false) * 2;
    let opt_bytes = if config.is_moe() { 0 } else { trainable * 16 };
    let max_train_cols = h.max(ff).max(2 * q_dim).max(conv_dim).max(lin_val_dim);
    let workspaces = if rank > 0 && !config.is_moe() {
        rows * (12 * h + 6 * ff + 4 * max_train_cols) + 64 * (config.vocab_size as u64) * 6
    } else {
        kv_bytes + ssm_bytes + (256u64 << 20)
    };
    let mut parts = BTreeMap::new();
    parts.insert("nf4".to_string(), nf4_vram);
    parts.insert("tables".to_string(), tables_vram);
    parts.insert("expanded".to_string(), expand_bytes);
    parts.insert("workspaces".to_string(), workspaces);
    let mut pinned_expert_bytes = 0u64;
    if config.is_moe() {
        // Reserve ~55% of remaining VRAM (or 0 slots placeholder inside plan_qwen35; auto_fit sizes exact slots).
        let base_est: u64 = parts.values().sum();
        let cache_slots = if opts.host_layers > 0 {
            let vram_est_slots = (opts.host_layers as u64).min(total_experts as u64);
            pinned_expert_bytes = total_expert_bytes;
            vram_est_slots
        } else {
            let _ = base_est;
            total_experts as u64
        };
        parts.insert("expert_cache".to_string(), cache_slots * expert_slot_bytes);
    }
    if rank > 0 && !config.is_moe() {
        parts.insert("checkpoints".to_string(), checkpoints);
        parts.insert("optimizer_and_adapters".to_string(), opt_bytes);
    }
    let estimated: u64 = parts.values().sum();
    let staging = if opts.host_embeddings {
        2 * rows.min(64) * h
    } else {
        0
    };
    let pinned_host_bytes = pinned_code_bytes + pinned_expert_bytes + staging;
    let total_host_bytes = pinned_host_bytes + resident_host_embed;
    let label = if config.is_moe() {
        "inference".to_string()
    } else if resolved_targets.is_empty() {
        "inference".to_string()
    } else {
        resolved_targets.join(", ")
    };
    let assumptions = if config.is_moe() {
        format!(
            "Qwen 3.5 MoE NF4-64 ({} experts, top-{}, {} shared_ff, {} moe_ff), Gated DeltaNet + head_dim={}",
            config.num_experts,
            config.num_experts_per_tok,
            config.shared_expert_intermediate_size,
            config.moe_intermediate_size,
            config.head_dim
        )
    } else {
        format!(
            "Qwen 3.5 Dense NF4-64 ({label}), Gated DeltaNet + head_dim={}, host_layers={}",
            config.head_dim, opts.host_layers
        )
    };
    Ok(PlanReport {
        assumptions,
        targets: if config.is_moe() { Vec::new() } else { resolved_targets },
        components_bytes: parts,
        estimated_bytes: estimated,
        reserve_mib: opts.reserve_mib,
        budget_bytes: estimated + (opts.reserve_mib as u64) * (1 << 20),
        pinned_host_bytes,
        pinned_embedding_bytes: staging,
        pinned_checkpoint_bytes: 0,
        pinned_code_bytes: pinned_code_bytes + pinned_expert_bytes,
        host_embedding_bytes: staging + resident_host_embed,
        total_host_bytes,
        embedding_file_bytes: 0,
        cache_file_bytes: total_codes + total_scales + total_expert_bytes,
        trainable: if config.is_moe() { 0 } else { trainable },
        excludes: vec![
            "allocator rounding".into(),
            "CUDA context".into(),
            "other applications".into(),
        ],
    })
}

pub fn auto_fit_qwen35(
    config: &Qwen35Config,
    batch: usize,
    length: usize,
    rank: usize,
    targets: Option<&str>,
    accumulate_steps: usize,
    dpo: bool,
    reserve_mib: i64,
    vram_bytes: Option<u64>,
    ram_bytes: Option<u64>,
    lib_override: Option<&Path>,
) -> Result<FitReport> {
    let vram = match vram_bytes {
        Some(value) => value,
        None => detect_gpu_memory(lib_override)
            .map(|(free, _)| free)
            .ok_or_else(|| {
                anyhow::anyhow!("Could not detect GPU memory. Pass --vram-gb explicitly.")
            })?,
    };
    let ram = ram_bytes.or_else(|| detect_system_memory().map(|(avail, _)| avail));
    if vram == 0 || ram == Some(0) {
        bail!("Memory budgets must be positive");
    }
    if config.is_moe() {
        let host_emb = !config.tie_word_embeddings;
        let cache_slots = qwen35_inference_expert_cache_slots(
            config,
            length,
            true,
            true,
            host_emb,
            vram,
            reserve_mib.max(0) as u64,
        );
        let slot_bytes = qwen35_expert_slot_bytes(config, true);
        let total_experts = config.num_hidden_layers * config.num_experts;
        let total_expert_bytes = (total_experts as u64) * slot_bytes;
        let mut candidate = plan_qwen35(
            config,
            1,
            length,
            0,
            &PlanOptions {
                targets: None,
                host_embeddings: host_emb,
                host_checkpoints: false,
                host_layers: 0,
                stream_embeddings: false,
                async_checkpoints: false,
                checkpoint_layers: None,
                accumulate_steps: 1,
                dpo: false,
                reserve_mib,
            },
        )?;
        let gpu_experts = if cache_slots == 0 {
            total_experts as u64
        } else {
            cache_slots as u64
        };
        let pinned_experts = if cache_slots == 0 {
            0
        } else {
            total_expert_bytes
        };
        let cache_vram = gpu_experts * slot_bytes;
        candidate.components_bytes.insert("expert_cache".to_string(), cache_vram);
        candidate.estimated_bytes = candidate.components_bytes.values().sum();
        candidate.budget_bytes = candidate.estimated_bytes + (reserve_mib as u64) * (1 << 20);
        candidate.pinned_code_bytes = pinned_experts;
        candidate.pinned_host_bytes = pinned_experts + candidate.pinned_embedding_bytes;
        candidate.total_host_bytes =
            candidate.pinned_host_bytes + (candidate.host_embedding_bytes - candidate.pinned_embedding_bytes);
        candidate.assumptions = format!(
            "Qwen 3.5 MoE NF4-64 inference ({} experts, top-{}, cache_slots={}), Gated DeltaNet + head_dim={}",
            config.num_experts,
            config.num_experts_per_tok,
            if cache_slots == 0 { total_experts } else { cache_slots },
            config.head_dim
        );
        let fits = within_budgets(&candidate, vram, ram);
        let recommended = RecommendedFlags {
            nf4: true,
            bf16: true,
            flash: true,
            checkpoint_blocks: false,
            checkpoint_layers: 0,
            kept_layers: config.num_hidden_layers,
            activation_storage: "gpu".into(),
            host_checkpoints: false,
            async_checkpoints: false,
            host_embeddings: host_emb,
            stream_embeddings: false,
            host_layers: 0,
            targets: Vec::new(),
            rank: 0,
            batch: 1,
            length,
        };
        let advice = if fits {
            None
        } else {
            Some("Qwen 3.5 MoE requires enough RAM for all pinned experts and ~2.5+ GB free VRAM.".into())
        };
        return Ok(FitReport {
            plan: candidate,
            fits,
            vram_budget_bytes: vram,
            ram_budget_bytes: ram,
            recommended,
            advice,
        });
    }
    let depth = config.num_hidden_layers;
    let mut best: Option<(PlanReport, bool, usize)> = None;
    let host_emb_choices_no_offload: &[bool] = if config.tie_word_embeddings {
        &[false]
    } else {
        &[false, true]
    };
    for &host_emb in host_emb_choices_no_offload {
        let candidate = plan_qwen35(
            config,
            batch,
            length,
            rank,
            &PlanOptions {
                targets,
                host_embeddings: host_emb,
                host_checkpoints: false,
                host_layers: 0,
                stream_embeddings: false,
                async_checkpoints: false,
                checkpoint_layers: None,
                accumulate_steps,
                dpo,
                reserve_mib,
            },
        )?;
        if within_budgets(&candidate, vram, ram) {
            best = Some((candidate, host_emb, 0));
            break;
        }
    }
    if best.is_none() {
        // Offload untied embeddings before streaming layers: row lookups move KB/token vs GB/token.
        let host_emb_choices_offload: &[bool] = if config.tie_word_embeddings {
            &[false]
        } else {
            &[true, false]
        };
        for &host_emb in host_emb_choices_offload {
            for host_layers in 3..=depth {
                let candidate = plan_qwen35(
                    config,
                    batch,
                    length,
                    rank,
                    &PlanOptions {
                        targets,
                        host_embeddings: host_emb,
                        host_checkpoints: false,
                        host_layers,
                        stream_embeddings: false,
                        async_checkpoints: false,
                        checkpoint_layers: None,
                        accumulate_steps,
                        dpo,
                        reserve_mib,
                    },
                )?;
                if within_budgets(&candidate, vram, ram) {
                    best = Some((candidate, host_emb, host_layers));
                    break;
                }
            }
            if best.is_some() {
                break;
            }
        }
    }
    if let Some((candidate, host_emb, host_layers)) = best {
        let recommended = RecommendedFlags {
            nf4: true,
            bf16: true,
            flash: true,
            checkpoint_blocks: rank > 0,
            checkpoint_layers: if rank > 0 { depth } else { 0 },
            kept_layers: if rank > 0 { 0 } else { depth },
            activation_storage: "bf16".into(),
            host_checkpoints: false,
            async_checkpoints: false,
            host_embeddings: host_emb,
            stream_embeddings: false,
            host_layers,
            targets: candidate.targets.clone(),
            rank,
            batch,
            length,
        };
        return Ok(FitReport {
            plan: candidate,
            fits: true,
            vram_budget_bytes: vram,
            ram_budget_bytes: ram,
            recommended,
            advice: None,
        });
    }
    let fallback_emb = !config.tie_word_embeddings;
    let fallback = plan_qwen35(
        config,
        batch,
        length,
        rank,
        &PlanOptions {
            targets,
            host_embeddings: fallback_emb,
            host_checkpoints: false,
            host_layers: depth,
            stream_embeddings: false,
            async_checkpoints: false,
            checkpoint_layers: None,
            accumulate_steps,
            dpo,
            reserve_mib,
        },
    )?;
    let recommended = RecommendedFlags {
        nf4: true,
        bf16: true,
        flash: true,
        checkpoint_blocks: rank > 0,
        checkpoint_layers: if rank > 0 { depth } else { 0 },
        kept_layers: if rank > 0 { 0 } else { depth },
        activation_storage: "bf16".into(),
        host_checkpoints: false,
        async_checkpoints: false,
        host_embeddings: fallback_emb,
        stream_embeddings: false,
        host_layers: depth,
        targets: fallback.targets.clone(),
        rank,
        batch,
        length,
    };
    Ok(FitReport {
        plan: fallback,
        fits: false,
        vram_budget_bytes: vram,
        ram_budget_bytes: ram,
        recommended,
        advice: Some(format!(
            "host_layers is maxed out ({depth}/{depth}) for Qwen 3.5. Try --length {} or increase available VRAM/RAM.",
            (length / 2).max(16)
        )),
    })
}

pub fn plan(
    config: &ModelConfig,
    batch: usize,
    length: usize,
    rank: usize,
    opts: &PlanOptions<'_>,
) -> Result<PlanReport> {
    let dims = shape(config, batch, length, rank)?;
    let width = dims.hidden;
    let heads = dims.heads;
    let hidden = dims.intermediate;
    let vocab = dims.vocab;
    let layers = dims.layers;
    let head_dim = dims.head_dim;
    let q_width = dims.q_dim() as u64;
    if rank == 0
        || width % 64 != 0
        || q_width % 64 != 0
        || !matches!(head_dim, 64 | 128)
        || opts.reserve_mib < 0
        || opts.accumulate_steps < 1
    {
        bail!("Use BF16 Flash LoRA dimensions, positive rank and accumulation, and nonnegative reserve");
    }
    if opts.dpo && batch != 1 {
        bail!("--dpo requires --batch 1 (use --accumulate-steps for larger groups)");
    }
    let resolved_targets = resolve_lora_targets(opts.targets, rank)?;
    let host_embeddings = opts.host_embeddings || opts.stream_embeddings;
    let ckpt_layers = opts.checkpoint_layers.unwrap_or(layers);
    if ckpt_layers > layers {
        bail!("Use 0 to depth checkpoint layers");
    }
    if host_embeddings && config.tie_word_embeddings {
        bail!("Host embeddings require an untied head");
    }
    if opts.host_checkpoints && layers < 3 {
        bail!("Offload requires at least three blocks");
    }
    if opts.host_checkpoints && ckpt_layers < layers {
        bail!("Host checkpoints require checkpointing all layers");
    }
    if opts.async_checkpoints && !opts.host_checkpoints {
        bail!("Use --host-checkpoints with --async-checkpoints");
    }
    if opts.host_layers != 0 && !(3..=layers).contains(&opts.host_layers) {
        bail!("Use 3 to depth host layers, or zero to keep codes on the GPU");
    }
    if opts.host_layers != 0 && ckpt_layers < layers {
        bail!("Host layers require checkpointing all layers");
    }
    let rows = (batch * length) as u64;
    let w = width as u64;
    let h = hidden as u64;
    let v = vocab as u64;
    let layer_count = layers as u64;
    let rank_u64 = rank as u64;
    let kv_width = dims.kv_dim() as u64;
    let attn_width = w.max(q_width);
    let projections = layer_count * w * (2 * q_width + 2 * kv_width + 3 * h);
    let mut trainable_sum = 0u64;
    for name in &resolved_targets {
        let (out_dim, in_dim) = match name.as_str() {
            "q_proj" => (q_width, w),
            "k_proj" => (kv_width, w),
            "v_proj" => (kv_width, w),
            "o_proj" => (w, q_width),
            "gate_proj" => (h, w),
            "up_proj" => (h, w),
            "down_proj" => (w, h),
            _ => unreachable!(),
        };
        trainable_sum += out_dim + in_dim;
    }
    let trainable = layer_count * rank_u64 * trainable_sum;
    let tables = if config.tie_word_embeddings || host_embeddings {
        1u64
    } else {
        2u64
    };
    let tile = rows.min(256) * v;
    let expansion = w * w.max(q_width).max(2 * h);
    let shared = (rows > 256 || (v >= w && tile % 128 == 0)) && 3 * tile <= expansion;
    let has_target = |name: &str| resolved_targets.iter().any(|t| t == name);
    let mlp_in_lora = has_target("gate_proj") || has_target("up_proj");

    let mut nf4 = projections / 2 + projections / 64 * 2;
    let cache_size = nf4 + 80;
    let layer_bytes = projections / (2 * layer_count);
    if opts.host_layers > 0 {
        nf4 -= (opts.host_layers as u64 - 2) * layer_bytes;
    }

    let mut workspaces =
        rows * (8 * h + 28 * attn_width + 8 * rank_u64 * resolved_targets.len() as u64);
    if has_target("o_proj") {
        workspaces += 4 * rows * q_width;
    }
    if host_embeddings {
        workspaces -= 2 * rows * w;
    }
    if h >= 2 * w && !mlp_in_lora {
        workspaces -= 4 * rows * w;
    }
    if mlp_in_lora {
        workspaces += 4 * rows * w;
    }
    let output_bytes = if shared {
        4 * v + 2 * rows * attn_width
    } else {
        4 * tile + 2 * (rows * attn_width).max(tile)
    };
    let checkpoints = 2
        * if opts.host_checkpoints {
            2
        } else {
            ckpt_layers as u64
        }
        * rows
        * w;
    let bytes_per_trainable = 16u64
        + if opts.accumulate_steps > 1 { 4 } else { 0 }
        + if opts.dpo { 4 } else { 0 };
    let opt_bytes = trainable * bytes_per_trainable;

    let mut parts = BTreeMap::new();
    parts.insert("nf4".to_string(), nf4);
    parts.insert("tables".to_string(), 2 * tables * v * w);
    parts.insert("optimizer_and_adapters".to_string(), opt_bytes);
    parts.insert("expanded".to_string(), 2 * expansion);
    parts.insert("checkpoints".to_string(), checkpoints);
    parts.insert("workspaces".to_string(), workspaces);
    parts.insert("output".to_string(), output_bytes);
    let has_qk_norm = matches!(
        config.model_type.as_str(),
        "qwen3" | "gemma3" | "gemma3_text" | "gemma4"
    );
    if has_qk_norm {
        parts.insert("query_key_norm".to_string(), 8 * rows * (q_width + kv_width));
    }
    if config.post_norms {
        parts.insert("gemma_post_norms".to_string(), 8 * layer_count * w);
    }
    if ckpt_layers < layers {
        let mut kept_layer_bytes = rows
            * (4 * h
                + 12 * w
                + 6 * q_width
                + 4 * kv_width
                + 4 * heads as u64
                + 4 * rank_u64 * resolved_targets.len() as u64);
        if has_target("o_proj") {
            kept_layer_bytes += 4 * rows * q_width;
        }
        if mlp_in_lora {
            kept_layer_bytes += 4 * rows * w;
        }
        if has_qk_norm {
            kept_layer_bytes += 4 * rows * (q_width + kv_width);
        }
        parts.insert(
            "kept_activations".to_string(),
            (layers - ckpt_layers) as u64 * kept_layer_bytes,
        );
    }

    let pinned = if opts.host_checkpoints {
        2 * (layer_count - 1 - u64::from(opts.async_checkpoints)) * rows * w
    } else {
        0
    };
    let staging = if host_embeddings {
        2 * rows.min(512) * w
    } else {
        0
    };
    let resident_host_embedding = if host_embeddings && !opts.stream_embeddings {
        2 * v * w
    } else {
        0
    };
    let pinned_code_bytes = opts.host_layers as u64 * layer_bytes;
    let pinned_host_bytes = pinned + pinned_code_bytes + staging;
    let total_host_bytes = pinned_host_bytes + resident_host_embedding;
    let estimated: u64 = parts.values().sum();
    let label = if is_default_targets(&resolved_targets) {
        "Q/V".to_string()
    } else {
        resolved_targets.join(", ")
    };

    let dpo_suffix = if opts.dpo { ", DPO gradient buffer" } else { "" };
    Ok(PlanReport {
        assumptions: format!(
            "NF4-64 {label} LoRA, BF16 block checkpoints, default attention workspace{dpo_suffix}"
        ),
        targets: resolved_targets,
        components_bytes: parts,
        estimated_bytes: estimated,
        reserve_mib: opts.reserve_mib,
        budget_bytes: estimated + (opts.reserve_mib as u64) * (1 << 20),
        pinned_host_bytes,
        pinned_embedding_bytes: staging,
        pinned_checkpoint_bytes: pinned,
        pinned_code_bytes,
        host_embedding_bytes: staging + resident_host_embedding,
        total_host_bytes,
        embedding_file_bytes: if opts.stream_embeddings {
            2 * v * w
        } else {
            0
        },
        cache_file_bytes: cache_size,
        trainable,
        excludes: vec![
            "allocator rounding".into(),
            "CUDA context".into(),
            "kernel probes".into(),
            "other applications".into(),
        ],
    })
}

fn within_budgets(candidate: &PlanReport, vram_bytes: u64, ram_bytes: Option<u64>) -> bool {
    if candidate.budget_bytes > vram_bytes {
        return false;
    }
    if let Some(ram) = ram_bytes {
        if candidate.total_host_bytes > ram {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct CandidateFlags {
    host_emb: bool,
    stream_emb: bool,
    host_ckpt: bool,
    async_ckpt: bool,
    host_layers: usize,
}

fn candidate_options(config: &ModelConfig) -> Vec<CandidateFlags> {
    let layers = config.num_hidden_layers;
    let untied = !config.tie_word_embeddings;
    let mut options = vec![CandidateFlags {
        host_emb: false,
        stream_emb: false,
        host_ckpt: false,
        async_ckpt: false,
        host_layers: 0,
    }];
    if untied {
        options.push(CandidateFlags {
            host_emb: true,
            stream_emb: false,
            host_ckpt: false,
            async_ckpt: false,
            host_layers: 0,
        });
        options.push(CandidateFlags {
            host_emb: true,
            stream_emb: true,
            host_ckpt: false,
            async_ckpt: false,
            host_layers: 0,
        });
    }
    if layers >= 3 {
        options.push(CandidateFlags {
            host_emb: false,
            stream_emb: false,
            host_ckpt: true,
            async_ckpt: true,
            host_layers: 0,
        });
        if untied {
            options.push(CandidateFlags {
                host_emb: true,
                stream_emb: false,
                host_ckpt: true,
                async_ckpt: true,
                host_layers: 0,
            });
            options.push(CandidateFlags {
                host_emb: true,
                stream_emb: true,
                host_ckpt: true,
                async_ckpt: true,
                host_layers: 0,
            });
        }
        for host_layers in 3..=layers {
            if untied {
                options.push(CandidateFlags {
                    host_emb: true,
                    stream_emb: false,
                    host_ckpt: true,
                    async_ckpt: true,
                    host_layers,
                });
                options.push(CandidateFlags {
                    host_emb: true,
                    stream_emb: true,
                    host_ckpt: true,
                    async_ckpt: true,
                    host_layers,
                });
            } else {
                options.push(CandidateFlags {
                    host_emb: false,
                    stream_emb: false,
                    host_ckpt: true,
                    async_ckpt: true,
                    host_layers,
                });
            }
        }
    }
    options
}

fn build_recommended(
    candidate: &PlanReport,
    batch: usize,
    length: usize,
    rank: usize,
    layers: usize,
    flags: CandidateFlags,
    checkpoint_layers: usize,
) -> RecommendedFlags {
    RecommendedFlags {
        nf4: true,
        bf16: true,
        flash: true,
        checkpoint_blocks: checkpoint_layers > 0,
        checkpoint_layers,
        kept_layers: layers - checkpoint_layers,
        activation_storage: if flags.host_ckpt {
            "bf16-host".into()
        } else if checkpoint_layers > 0 {
            "bf16".into()
        } else {
            "gpu".into()
        },
        host_checkpoints: flags.host_ckpt,
        async_checkpoints: flags.async_ckpt,
        host_embeddings: flags.host_emb,
        stream_embeddings: flags.stream_emb,
        host_layers: flags.host_layers,
        targets: candidate.targets.clone(),
        rank,
        batch,
        length,
    }
}

pub fn auto_fit(
    config: &ModelConfig,
    batch: usize,
    length: usize,
    rank: usize,
    targets: Option<&str>,
    accumulate_steps: usize,
    dpo: bool,
    reserve_mib: i64,
    vram_bytes: Option<u64>,
    ram_bytes: Option<u64>,
    lib_override: Option<&Path>,
) -> Result<FitReport> {
    let vram = match vram_bytes {
        Some(v) => v,
        None => detect_gpu_memory(lib_override)
            .map(|(free, _)| free)
            .ok_or_else(|| {
                anyhow::anyhow!("Could not detect GPU memory. Pass --vram-gb explicitly.")
            })?,
    };
    let ram = ram_bytes.or_else(|| detect_system_memory().map(|(avail, _)| avail));
    if vram == 0 || ram == Some(0) {
        bail!("Memory budgets must be positive");
    }
    let layers = config.num_hidden_layers;
    let options = candidate_options(config);
    let mut best: Option<(PlanReport, CandidateFlags, usize)> = None;
    for flags in options.iter().filter(|item| !item.host_ckpt) {
        for ckpt_layers in 0..=layers {
            let candidate = plan(
                config,
                batch,
                length,
                rank,
                &PlanOptions {
                    targets,
                    host_embeddings: flags.host_emb,
                    host_checkpoints: flags.host_ckpt,
                    host_layers: flags.host_layers,
                    stream_embeddings: flags.stream_emb,
                    async_checkpoints: flags.async_ckpt,
                    checkpoint_layers: Some(ckpt_layers),
                    accumulate_steps,
                    dpo,
                    reserve_mib,
                },
            )?;
            if within_budgets(&candidate, vram, ram) {
                let is_better = best
                    .as_ref()
                    .map(|(_, _, best_ckpt)| ckpt_layers < *best_ckpt)
                    .unwrap_or(true);
                if is_better {
                    best = Some((candidate, *flags, ckpt_layers));
                }
                break;
            }
        }
        if matches!(best.as_ref(), Some((_, _, 0))) {
            break;
        }
    }
    if best.is_none() {
        for flags in options.iter().filter(|item| item.host_ckpt) {
            let candidate = plan(
                config,
                batch,
                length,
                rank,
                &PlanOptions {
                    targets,
                    host_embeddings: flags.host_emb,
                    host_checkpoints: flags.host_ckpt,
                    host_layers: flags.host_layers,
                    stream_embeddings: flags.stream_emb,
                    async_checkpoints: flags.async_ckpt,
                    checkpoint_layers: Some(layers),
                    accumulate_steps,
                    dpo,
                    reserve_mib,
                },
            )?;
            if within_budgets(&candidate, vram, ram) {
                best = Some((candidate, *flags, layers));
                break;
            }
        }
    }
    if let Some((candidate, flags, ckpt_layers)) = best {
        let recommended =
            build_recommended(&candidate, batch, length, rank, layers, flags, ckpt_layers);
        return Ok(FitReport {
            plan: candidate,
            fits: true,
            vram_budget_bytes: vram,
            ram_budget_bytes: ram,
            recommended,
            advice: None,
        });
    }
    let fallback_flags = *options.last().unwrap();
    let fallback = plan(
        config,
        batch,
        length,
        rank,
        &PlanOptions {
            targets,
            host_embeddings: fallback_flags.host_emb,
            host_checkpoints: fallback_flags.host_ckpt,
            host_layers: fallback_flags.host_layers,
            stream_embeddings: fallback_flags.stream_emb,
            async_checkpoints: fallback_flags.async_ckpt,
            checkpoint_layers: Some(layers),
            accumulate_steps,
            dpo,
            reserve_mib,
        },
    )?;
    let mut suggested_length = None;
    let mut probe = length / 2;
    while probe >= 128 {
        let probe_plan = plan(
            config,
            batch,
            probe,
            rank,
            &PlanOptions {
                targets,
                host_embeddings: fallback_flags.host_emb,
                host_checkpoints: fallback_flags.host_ckpt,
                host_layers: fallback_flags.host_layers,
                stream_embeddings: fallback_flags.stream_emb,
                async_checkpoints: fallback_flags.async_ckpt,
                checkpoint_layers: Some(layers),
                accumulate_steps,
                dpo,
                reserve_mib,
            },
        )?;
        if within_budgets(&probe_plan, vram, ram) {
            suggested_length = Some(probe);
            break;
        }
        probe /= 2;
    }
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let advice = if let Some(suggested) = suggested_length {
        format!(
            "Configuration does not fit {:.2} GiB VRAM. Try --length {suggested} or reduce --batch.",
            vram as f64 / GIB
        )
    } else {
        let ram_text = match ram {
            Some(bytes) => format!(" and {:.2} GiB RAM", bytes as f64 / GIB),
            None => String::new(),
        };
        format!(
            "Configuration does not fit {:.2} GiB VRAM{ram_text}. Reduce --batch, --length, or --rank.",
            vram as f64 / GIB
        )
    };
    let recommended = build_recommended(&fallback, batch, length, rank, layers, fallback_flags, layers);
    Ok(FitReport {
        plan: fallback,
        fits: false,
        vram_budget_bytes: vram,
        ram_budget_bytes: ram,
        recommended,
        advice: Some(advice),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse_config;

    fn qwen2_7b() -> ModelConfig {
        parse_config(serde_json::json!({
            "model_type": "qwen2",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 3584,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "intermediate_size": 18944,
            "num_hidden_layers": 28,
            "vocab_size": 152064,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32768
        }))
        .unwrap()
    }

    #[test]
    fn auto_fit_qwen2_7b_8k_12gb() {
        let config = qwen2_7b();
        let report = auto_fit(
            &config,
            1,
            8192,
            4,
            Some("all"),
            1,
            false,
            512,
            Some(12_000_000_000),
            Some(32_000_000_000),
            None,
        )
        .unwrap();
        assert!(report.fits);
        assert!(report.recommended.nf4);
        assert!(report.plan.budget_bytes <= 12_000_000_000);
        assert!(report.plan.total_host_bytes <= 32_000_000_000);
        assert_eq!(report.recommended.targets.len(), 7);
    }

    #[test]
    fn auto_fit_reports_unfit_with_advice() {
        let config = qwen2_7b();
        let report = auto_fit(
            &config,
            1,
            8192,
            4,
            Some("all"),
            1,
            false,
            512,
            Some(1_000_000_000),
            Some(32_000_000_000),
            None,
        )
        .unwrap();
        assert!(!report.fits);
        assert!(report.advice.unwrap().contains("does not fit"));
    }

    #[test]
    fn auto_fit_uses_selective_checkpointing_when_headroom_exists() {
        let config = qwen2_7b();
        let roomy = auto_fit(
            &config,
            1,
            4096,
            4,
            Some("all"),
            1,
            false,
            512,
            Some(24_000_000_000),
            Some(32_000_000_000),
            None,
        )
        .unwrap();
        assert!(roomy.fits);
        assert!(roomy.recommended.checkpoint_layers < config.num_hidden_layers);
        assert_eq!(
            roomy.recommended.kept_layers,
            config.num_hidden_layers - roomy.recommended.checkpoint_layers
        );
        assert!(roomy.plan.budget_bytes <= 24_000_000_000);

        let mid_4k = auto_fit(
            &config,
            1,
            4096,
            4,
            Some("all"),
            1,
            false,
            512,
            Some(12_000_000_000),
            Some(32_000_000_000),
            None,
        )
        .unwrap();
        assert!(mid_4k.fits);
        assert!(mid_4k.recommended.host_embeddings);
        assert_eq!(mid_4k.recommended.kept_layers, 6);
        assert_eq!(mid_4k.recommended.checkpoint_layers, 22);

        let tight_8k = auto_fit(
            &config,
            1,
            8192,
            4,
            Some("all"),
            1,
            false,
            512,
            Some(12_000_000_000),
            Some(32_000_000_000),
            None,
        )
        .unwrap();
        assert!(tight_8k.fits);
        assert!(!tight_8k.recommended.host_embeddings);
        assert_eq!(tight_8k.recommended.kept_layers, 1);
        assert_eq!(
            tight_8k.recommended.kept_layers,
            config.num_hidden_layers - tight_8k.recommended.checkpoint_layers
        );

        let err = plan(
            &config,
            1,
            4096,
            4,
            &PlanOptions {
                targets: Some("all"),
                host_embeddings: false,
                host_checkpoints: true,
                host_layers: 0,
                stream_embeddings: false,
                async_checkpoints: false,
                checkpoint_layers: Some(14),
                accumulate_steps: 1,
                dpo: false,
                reserve_mib: 512,
            },
        );
        assert!(err.is_err());
    }

    #[test]
    fn auto_fit_accounts_for_dpo_gradient_buffer() {
        let config = qwen2_7b();
        let make_opts = |accumulate_steps, dpo| PlanOptions {
            targets: Some("all"),
            host_embeddings: false,
            host_checkpoints: false,
            host_layers: 0,
            stream_embeddings: false,
            async_checkpoints: false,
            checkpoint_layers: None,
            accumulate_steps,
            dpo,
            reserve_mib: 512,
        };
        let sft = plan(&config, 1, 8192, 16, &make_opts(1, false)).unwrap();
        let dpo_one = plan(&config, 1, 8192, 16, &make_opts(1, true)).unwrap();
        let dpo_two = plan(&config, 1, 8192, 16, &make_opts(2, true)).unwrap();
        assert_eq!(
            dpo_one.components_bytes["optimizer_and_adapters"]
                - sft.components_bytes["optimizer_and_adapters"],
            4 * sft.trainable
        );
        assert_eq!(
            dpo_two.components_bytes["optimizer_and_adapters"]
                - sft.components_bytes["optimizer_and_adapters"],
            8 * sft.trainable
        );
        assert!(dpo_one.assumptions.contains("DPO gradient buffer"));
        assert!(plan(&config, 2, 8192, 16, &make_opts(1, true)).is_err());

        let fit_dpo = auto_fit(
            &config,
            1,
            8192,
            16,
            Some("all"),
            1,
            true,
            512,
            Some(12_000_000_000),
            Some(32_000_000_000),
            None,
        )
        .unwrap();
        assert!(fit_dpo.fits);
        assert!(fit_dpo.plan.budget_bytes <= 12_000_000_000);
    }

    #[test]
    fn reconcile_gpu_memory_handles_wddm_linux_and_mismatches() {
        let mib = 1u64 << 20;
        let total = 12288 * mib;
        assert_eq!(
            reconcile_gpu_memory(Some((11248 * mib, total)), Some((10500 * mib, total))),
            Some((10500 * mib, total))
        );
        assert_eq!(
            reconcile_gpu_memory(Some((9000 * mib, total)), Some((10500 * mib, total))),
            Some((9000 * mib, total))
        );
        assert_eq!(
            reconcile_gpu_memory(Some((11248 * mib, total)), Some((20000 * mib, 24576 * mib))),
            Some((11248 * mib, total))
        );
        assert_eq!(
            reconcile_gpu_memory(Some((11248 * mib, total)), None),
            Some((11248 * mib, total))
        );
        assert_eq!(
            reconcile_gpu_memory(None, Some((10500 * mib, total))),
            Some((10500 * mib, total))
        );
        assert_eq!(reconcile_gpu_memory(None, None), None);
    }

    #[test]
    fn decoupled_head_dim_qwen3_06b_and_4b_plans() {
        let qwen3_06b = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "head_dim": 128,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 40960
        }))
        .unwrap();
        let qwen3_4b = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 2560,
            "head_dim": 128,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 9728,
            "num_hidden_layers": 36,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 40960
        }))
        .unwrap();
        for (model_config, q_width, kv_width) in [(&qwen3_06b, 2048u64, 1024u64), (&qwen3_4b, 4096u64, 1024u64)] {
            let hidden = model_config.hidden_size as u64;
            let intermediate = model_config.intermediate_size as u64;
            let layers = model_config.num_hidden_layers as u64;
            let report = plan(
                model_config,
                1,
                2048,
                4,
                &PlanOptions {
                    targets: Some("all"),
                    host_embeddings: false,
                    host_checkpoints: false,
                    host_layers: 0,
                    stream_embeddings: false,
                    async_checkpoints: false,
                    checkpoint_layers: None,
                    accumulate_steps: 1,
                    dpo: false,
                    reserve_mib: 512,
                },
            )
            .unwrap();
            let expected_trainable = layers
                * 4
                * (2 * (q_width + hidden)
                    + 2 * (kv_width + hidden)
                    + 3 * (intermediate + hidden));
            let expected_projections =
                layers * hidden * (2 * q_width + 2 * kv_width + 3 * intermediate);
            let expected_nf4 = expected_projections / 2 + expected_projections / 64 * 2;
            assert_eq!(report.trainable, expected_trainable);
            assert_eq!(report.components_bytes["nf4"], expected_nf4);
            assert_eq!(
                report.components_bytes["query_key_norm"],
                8 * 2048 * (q_width + kv_width)
            );
            let fit_report = auto_fit(
                model_config,
                1,
                2048,
                4,
                Some("all"),
                1,
                false,
                512,
                Some(12_000_000_000),
                Some(32_000_000_000),
                None,
            )
            .unwrap();
            assert!(fit_report.fits);
            assert!(fit_report.plan.budget_bytes <= 12_000_000_000);
        }
    }

    #[test]
    fn qwen35_27b_and_4b_plan_and_inference_host_layers() {
        let qwen35_27b = crate::config::parse_qwen35_config(serde_json::json!({
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 },
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "full_attention_interval": 4,
            "tie_word_embeddings": false
        }))
        .unwrap();
        let qwen35_4b = crate::config::parse_qwen35_config(serde_json::json!({
            "model_type": "qwen3_5_text",
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 },
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "full_attention_interval": 4,
            "tie_word_embeddings": true
        }))
        .unwrap();

        let fit_27b = auto_fit_qwen35(
            &qwen35_27b,
            1,
            4096,
            4,
            Some("all"),
            1,
            false,
            512,
            Some(12_000_000_000),
            Some(64_000_000_000),
            None,
        )
        .unwrap();
        assert!(fit_27b.fits);
        assert!(fit_27b.recommended.host_embeddings);
        assert!(fit_27b.recommended.host_layers > 0);
        assert!(fit_27b.plan.total_host_bytes < 64_000_000_000);

        let fit_4b = auto_fit_qwen35(
            &qwen35_4b,
            1,
            2048,
            4,
            Some("all"),
            1,
            false,
            512,
            Some(12_000_000_000),
            Some(32_000_000_000),
            None,
        )
        .unwrap();
        assert!(fit_4b.fits);
        assert_eq!(fit_4b.recommended.host_layers, 0);

        let inf_hl_27b = qwen35_inference_host_layers(
            &qwen35_27b,
            4096,
            true,
            true,
            true,
            false,
            11_500_000_000,
            512,
        );
        assert!(inf_hl_27b > 0 && inf_hl_27b <= 30, "got inf_hl_27b={inf_hl_27b}");

        let inf_hl_4b = qwen35_inference_host_layers(
            &qwen35_4b,
            4096,
            true,
            true,
            false,
            false,
            11_500_000_000,
            512,
        );
        assert_eq!(inf_hl_4b, 0);
    }

    #[test]
    fn qwen35_moe_35b_a3b_plan_fits_12gb_vram_64gb_ram() {
        let moe_cfg = crate::config::parse_qwen35_config(serde_json::json!({
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 },
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "full_attention_interval": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "tie_word_embeddings": false
            }
        }))
        .unwrap();
        assert!(moe_cfg.is_moe());
        let slot_bytes = qwen35_expert_slot_bytes(&moe_cfg, true);
        assert!(slot_bytes > 1_600_000 && slot_bytes < 1_800_000, "slot_bytes={slot_bytes}");

        let fit = auto_fit_qwen35(
            &moe_cfg,
            1,
            4096,
            0,
            None,
            1,
            false,
            1152,
            Some(11_000_000_000),
            Some(64_000_000_000),
            None,
        )
        .unwrap();
        assert!(fit.fits, "expected 35B-A3B fit: {fit:?}");
        assert!(fit.recommended.host_embeddings);
        assert!(fit.plan.pinned_code_bytes > 16_000_000_000);
        assert!(fit.plan.total_host_bytes < 25_000_000_000);
        assert!(fit.plan.budget_bytes <= 11_000_000_000);

        let slots = qwen35_inference_expert_cache_slots(
            &moe_cfg,
            4096,
            true,
            true,
            true,
            11_000_000_000,
            1152,
        );
        assert!(slots > 2000 && slots < 10_240, "slots={slots}");
    }
}
