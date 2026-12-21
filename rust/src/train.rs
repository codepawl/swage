//! Training loop, JSONL dataset reader, and resumable checkpointing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use crate::cache::{fingerprints, WeightSource};
use crate::config::{
    attention_budget, is_default_targets, read_config, resolve_lora_alpha, resolve_lora_targets,
    shape, validate_storage,
};
use crate::decoder::{
    read_safetensors_metadata, restore_checkpoint, save_checkpoint, Decoder, DecoderOptions,
};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;

pub struct TrainArgs {
    pub base: String,
    pub train: PathBuf,
    pub valid: PathBuf,
    pub output: PathBuf,
    pub scratch: bool,
    pub host_layers: usize,
    pub host_checkpoints: bool,
    pub fit: bool,
    pub vram_gb: Option<f64>,
    pub ram_gb: Option<f64>,
    pub async_checkpoints: bool,
    pub stream_embeddings: bool,
    pub host_embeddings: bool,
    pub nf4_cache: Option<PathBuf>,
    pub nf4: bool,
    pub rank: usize,
    pub alpha: Option<f64>,
    pub targets: Option<String>,
    pub base_id: Option<String>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub resume: bool,
    pub bf16: bool,
    pub kernel_cache: Option<PathBuf>,
    pub tune: bool,
    pub no_tune: bool,
    pub flash: bool,
    pub backend: String,
    pub workspace_mib: Option<i32>,
    pub activation_storage: String,
    pub checkpoint_blocks: bool,
    pub checkpoint_layers: Option<usize>,
    pub pack: bool,
    pub no_graph: bool,
    pub accumulate_steps: usize,
    pub target_tokens_per_step: usize,
    pub max_grad_norm: f32,
    pub warmup_steps: usize,
    pub decay_steps: usize,
    pub checkpoint_every: usize,
    pub stop_after: usize,
    pub epochs: usize,
    pub length: usize,
    pub batch: usize,
    pub seed: u64,
    pub lr: f32,
    pub wd: f32,
    pub lib_override: Option<PathBuf>,
}

pub fn read_records(
    path: &Path,
    tokenizer: &Tokenizer,
    eos: usize,
    length: usize,
) -> Result<Vec<(Vec<i32>, Vec<i32>)>> {
    let raw_content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read dataset {}", path.display()))?;
    let content = raw_content.strip_prefix('\u{feff}').unwrap_or(&raw_content);
    let mut rows = Vec::new();
    for (line_offset, raw_line) in content.lines().enumerate() {
        let line_number = line_offset + 1;
        if raw_line.trim().is_empty() {
            continue;
        }
        let parsed: Value = serde_json::from_str(raw_line)
            .with_context(|| format!("Invalid JSON at {}:{line_number}", path.display()))?;
        let Some(object) = parsed.as_object() else {
            bail!(
                "Expected an object at {}:{line_number}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        };
        let (mut token_ids, mask_prefix) = if object.len() == 1 && object.contains_key("text") {
            let text = object["text"]
                .as_str()
                .with_context(|| format!("Expected string text at line {line_number}"))?;
            let encoded = tokenizer
                .encode(text, false)
                .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?;
            let ids: Vec<i32> = encoded.get_ids().iter().map(|id| *id as i32).collect();
            if ids.is_empty() {
                bail!("Empty text at line {line_number}");
            }
            (ids, 0usize)
        } else if object.len() == 2
            && object.contains_key("prompt")
            && object.contains_key("completion")
        {
            let prompt = object["prompt"]
                .as_str()
                .with_context(|| format!("Expected string prompt at line {line_number}"))?;
            let completion = object["completion"]
                .as_str()
                .with_context(|| format!("Expected string completion at line {line_number}"))?;
            let prompt_ids: Vec<i32> = tokenizer
                .encode(prompt, false)
                .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?
                .get_ids()
                .iter()
                .map(|id| *id as i32)
                .collect();
            let answer_ids: Vec<i32> = tokenizer
                .encode(completion, false)
                .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?
                .get_ids()
                .iter()
                .map(|id| *id as i32)
                .collect();
            if prompt_ids.is_empty() || answer_ids.is_empty() {
                bail!("Empty prompt or completion at line {line_number}.");
            }
            let pair_length = prompt_ids.len() + answer_ids.len();
            if pair_length > length {
                bail!(
                    "Oversized prompt/completion pair at line {line_number} ({pair_length} tokens > --length {length}). Pass --length {pair_length} or larger."
                );
            }
            let prefix = prompt_ids.len() - 1;
            let mut combined = prompt_ids;
            combined.extend(answer_ids);
            (combined, prefix)
        } else {
            bail!(
                "Expected text or prompt and completion at {}:{line_number}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        };
        token_ids.push(eos as i32);
        let mut begin = 0usize;
        while begin + 1 < token_ids.len() {
            let end = (begin + length + 1).min(token_ids.len());
            let chunk = &token_ids[begin..end];
            let inputs = chunk[..chunk.len() - 1].to_vec();
            let mut labels = chunk[1..].to_vec();
            let mask_count = mask_prefix.min(labels.len());
            for label in labels.iter_mut().take(mask_count) {
                *label = -100;
            }
            rows.push((inputs, labels));
            begin += length;
        }
    }
    if rows.is_empty() {
        bail!(
            "Empty dataset {}",
            path.file_name().unwrap_or_default().to_string_lossy()
        );
    }
    Ok(rows)
}

#[derive(Debug, Clone)]
pub struct PackedRow {
    pub inputs: Vec<i32>,
    pub labels: Vec<i32>,
    pub positions: Vec<i32>,
    pub documents: Vec<i32>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PackStats {
    pub packed: bool,
    pub unpacked_rows: usize,
    pub packed_rows: usize,
    pub pack_ratio: f64,
    pub token_utilization: f64,
}

pub fn pack_records(rows: &[(Vec<i32>, Vec<i32>)], length: usize) -> (Vec<PackedRow>, PackStats) {
    let mut indexed: Vec<(usize, &(Vec<i32>, Vec<i32>))> = rows.iter().enumerate().collect();
    indexed.sort_by(|left, right| {
        right
            .1
             .0
            .len()
            .cmp(&left.1 .0.len())
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut bins: Vec<Vec<&(Vec<i32>, Vec<i32>)>> = Vec::new();
    let mut remaining: Vec<usize> = Vec::new();
    for (_, pair) in indexed {
        let size = pair.0.len();
        let mut best_index: Option<usize> = None;
        let mut best_left = length + 1;
        for (bin_index, &left) in remaining.iter().enumerate() {
            if left >= size && left < best_left {
                best_index = Some(bin_index);
                best_left = left;
            }
        }
        match best_index {
            Some(bin_index) => {
                bins[bin_index].push(pair);
                remaining[bin_index] -= size;
            }
            None => {
                bins.push(vec![pair]);
                remaining.push(length - size);
            }
        }
    }
    let mut packed_rows = Vec::with_capacity(bins.len());
    let mut total_tokens = 0usize;
    for items in bins {
        let mut inputs = Vec::with_capacity(length);
        let mut labels = Vec::with_capacity(length);
        let mut positions = Vec::with_capacity(length);
        let mut documents = Vec::with_capacity(length);
        for (document_index, (item_inputs, item_labels)) in items.into_iter().enumerate() {
            let item_len = item_inputs.len();
            inputs.extend_from_slice(item_inputs);
            labels.extend_from_slice(item_labels);
            for offset in 0..item_len {
                positions.push(offset as i32);
                documents.push(document_index as i32);
            }
            total_tokens += item_len;
        }
        packed_rows.push(PackedRow {
            inputs,
            labels,
            positions,
            documents,
        });
    }
    let capacity = packed_rows.len() * length;
    let stats = PackStats {
        packed: true,
        unpacked_rows: rows.len(),
        packed_rows: packed_rows.len(),
        pack_ratio: rows.len() as f64 / packed_rows.len() as f64,
        token_utilization: if capacity > 0 {
            total_tokens as f64 / capacity as f64
        } else {
            0.0
        },
    };
    (packed_rows, stats)
}

fn build_batch(
    rows: &[(Vec<i32>, Vec<i32>)],
    order: &[usize],
    batch: usize,
    length: usize,
) -> (Vec<i32>, Vec<i32>, usize) {
    let total_elems = batch * length;
    let mut inputs = vec![0i32; total_elems];
    let mut labels = vec![-100i32; total_elems];
    let mut supervised = 0usize;
    for (row_offset, &row_index) in order.iter().take(batch).enumerate() {
        let (row_inputs, row_labels) = &rows[row_index];
        let dest_start = row_offset * length;
        inputs[dest_start..dest_start + row_inputs.len()].copy_from_slice(row_inputs);
        labels[dest_start..dest_start + row_labels.len()].copy_from_slice(row_labels);
        supervised += row_labels.iter().filter(|label| **label != -100).count();
    }
    (inputs, labels, supervised)
}

fn build_packed_batch(
    rows: &[PackedRow],
    order: &[usize],
    batch: usize,
    length: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, usize) {
    let total_elems = batch * length;
    let mut inputs = vec![0i32; total_elems];
    let mut labels = vec![-100i32; total_elems];
    let mut positions = vec![0i32; total_elems];
    let mut documents = vec![0i32; total_elems];
    let mut supervised = 0usize;
    for (row_offset, &row_index) in order.iter().take(batch).enumerate() {
        let row = &rows[row_index];
        let dest_start = row_offset * length;
        let count = row.inputs.len();
        inputs[dest_start..dest_start + count].copy_from_slice(&row.inputs);
        labels[dest_start..dest_start + count].copy_from_slice(&row.labels);
        positions[dest_start..dest_start + count].copy_from_slice(&row.positions);
        documents[dest_start..dest_start + count].copy_from_slice(&row.documents);
        if count < length {
            let pad_doc = row.documents.last().copied().unwrap_or(0) + 1;
            for pad_slot in &mut documents[dest_start + count..dest_start + length] {
                *pad_slot = pad_doc;
            }
        }
        supervised += row.labels.iter().filter(|label| **label != -100).count();
    }
    (inputs, labels, positions, documents, supervised)
}

fn evaluate_packed_epoch(
    decoder: &mut Decoder,
    rows: &[PackedRow],
    batch: usize,
    length: usize,
) -> Result<f64> {
    let order: Vec<usize> = (0..rows.len()).collect();
    let mut total_loss = 0.0f64;
    let mut total_count = 0usize;
    let mut start = 0usize;
    while start < order.len() {
        let end = (start + batch).min(order.len());
        let (inputs, labels, positions, documents, count) =
            build_packed_batch(rows, &order[start..end], batch, length);
        total_loss +=
            (count as f64) * decoder.run_packed(&inputs, &labels, &positions, &documents, false)?;
        total_count += count;
        start = end;
    }
    Ok(total_loss / (total_count as f64))
}

fn evaluate_epoch(
    decoder: &mut Decoder,
    rows: &[(Vec<i32>, Vec<i32>)],
    batch: usize,
    length: usize,
) -> Result<f64> {
    let order: Vec<usize> = (0..rows.len()).collect();
    let mut total_loss = 0.0f64;
    let mut total_count = 0usize;
    let mut start = 0usize;
    while start < order.len() {
        let end = (start + batch).min(order.len());
        let (inputs, labels, count) = build_batch(rows, &order[start..end], batch, length);
        total_loss += (count as f64) * decoder.run(&inputs, &labels, false)?;
        total_count += count;
        start = end;
    }
    Ok(total_loss / (total_count as f64))
}

pub fn rate_at(lr: f32, warmup_steps: usize, decay_steps: usize, step: usize) -> f32 {
    if step <= warmup_steps && warmup_steps > 0 {
        return lr * (step as f32) / (warmup_steps as f32);
    }
    if decay_steps > 0 {
        let fraction = (((step.saturating_sub(warmup_steps)) as f64) / (decay_steps as f64)).min(1.0);
        return (f64::from(lr) * (1.0 - 0.9 * fraction)) as f32;
    }
    lr
}

#[derive(Clone)]
struct EpochProgress {
    position: usize,
    loss_sum: f64,
    labelled: usize,
    updates_in_epoch: usize,
}

fn canonical_json_string(map: &BTreeMap<String, Value>) -> Result<String> {
    serde_json::to_string(map).context("Failed to serialize canonical signature")
}

fn build_signature(
    args: &TrainArgs,
    files: &[String],
    workspace: i32,
    targets: &[String],
    alpha: f64,
    effective_ckpt: usize,
    depth: usize,
) -> BTreeMap<String, Value> {
    let mut signature = BTreeMap::new();
    signature.insert("batch".into(), json!(args.batch));
    signature.insert("files".into(), json!(files));
    signature.insert("graph".into(), json!(!args.no_graph));
    signature.insert("length".into(), json!(args.length));
    signature.insert("lr".into(), json!(args.lr));
    signature.insert("rank".into(), json!(args.rank));
    signature.insert("scratch".into(), json!(args.scratch));
    signature.insert("seed".into(), json!(args.seed));
    signature.insert("wd".into(), json!(args.wd));
    if args.nf4 {
        signature.insert("nf4".into(), json!(true));
    }
    if args.bf16 || args.flash {
        signature.insert("bf16".into(), json!(args.bf16));
        signature.insert("flash".into(), json!(args.flash));
        signature.insert("tune".into(), json!(args.tune));
    }
    if args.bf16 && args.flash {
        signature.insert("backend".into(), json!(args.backend));
        signature.insert("workspace_mib".into(), json!(workspace));
    }
    if args.checkpoint_blocks {
        signature.insert("checkpoint_blocks".into(), json!(true));
    }
    if effective_ckpt > 0 && effective_ckpt < depth {
        signature.insert("checkpoint_layers".into(), json!(effective_ckpt));
    }
    if matches!(args.activation_storage.as_str(), "bf16" | "bf16-host") {
        signature.insert("activation_storage".into(), json!("bf16"));
    }
    if args.accumulate_steps != 1
        || args.max_grad_norm != 0.0
        || args.warmup_steps != 0
        || args.decay_steps != 0
    {
        signature.insert("accumulate_steps".into(), json!(args.accumulate_steps));
        signature.insert("decay_steps".into(), json!(args.decay_steps));
        signature.insert("max_grad_norm".into(), json!(args.max_grad_norm));
        signature.insert("warmup_steps".into(), json!(args.warmup_steps));
    }
    if args.rank > 0 && !is_default_targets(targets) {
        signature.insert("lora_targets".into(), json!(targets));
    }
    if args.rank > 0 && alpha != args.rank as f64 {
        let alpha_val = if alpha.fract() == 0.0 {
            json!(alpha as i64)
        } else {
            json!(alpha)
        };
        signature.insert("lora_alpha".into(), alpha_val);
    }
    if args.pack {
        signature.insert("pack".into(), json!(true));
    }
    if args.target_tokens_per_step > 0 {
        signature.insert("target_tokens_per_step".into(), json!(args.target_tokens_per_step));
    }
    signature
}

pub fn run_training(mut args: TrainArgs) -> Result<()> {
    if args.accumulate_steps < 1
        || !args.max_grad_norm.is_finite()
        || args.max_grad_norm < 0.0
    {
        bail!("Use positive accumulation and nonnegative finite optimizer controls");
    }
    if args.target_tokens_per_step > 0 && args.accumulate_steps != 1 {
        bail!("Use either --target-tokens-per-step or --accumulate-steps, not both.");
    }
    if args.host_checkpoints {
        args.checkpoint_blocks = true;
        args.activation_storage = "bf16-host".into();
    }
    if args.fit {
        if args.scratch || args.rank == 0 {
            bail!("--fit requires a pretrained base and a positive --rank");
        }
        args.nf4 = true;
        args.bf16 = true;
        args.flash = true;
        args.checkpoint_blocks = true;
        if !args.no_tune {
            args.tune = true;
        }
    }
    if args.stream_embeddings {
        args.host_embeddings = true;
    }
    if args.host_embeddings && !args.nf4 {
        bail!("--host-embeddings requires --nf4");
    }
    if args.nf4_cache.is_some() && !args.nf4 {
        bail!("--nf4-cache requires --nf4");
    }
    if args.nf4 {
        if args.rank == 0 || args.scratch {
            bail!("--nf4 requires a pretrained base and a positive --rank");
        }
        args.bf16 = true;
        args.flash = true;
    }
    if args.epochs == 0 || args.length == 0 || args.batch == 0 {
        bail!("Use positive epochs, length and batch");
    }
    if args.tune && !(args.bf16 && args.rank > 0) {
        bail!("--tune requires --bf16 and a positive --rank");
    }
    if matches!(args.backend.as_str(), "cudnn" | "cutlass") && !(args.bf16 && args.flash) {
        bail!("A vendor backend requires --bf16 --flash");
    }
    if args.scratch && args.rank > 0 {
        bail!("Training from scratch requires full updates");
    }

    let base_path = if args.scratch {
        PathBuf::from(&args.base)
    } else {
        let (resolved, repo_id, _) = resolve_model(
            &args.base,
            args.revision.as_deref(),
            args.cache_dir.as_deref(),
            None,
        )?;
        if let Some(id) = repo_id {
            if args.base_id.is_none() {
                args.base_id = Some(id);
            }
        }
        resolved
    };

    let config = read_config(&base_path)?;
    let depth = config.num_hidden_layers;
    if let Some(ckpt_layers) = args.checkpoint_layers {
        if ckpt_layers > depth {
            bail!("Use 0 to depth checkpoint layers");
        }
        if (args.host_checkpoints || matches!(args.activation_storage.as_str(), "host" | "bf16-host"))
            && ckpt_layers < depth
        {
            bail!("Host checkpoints require checkpointing all layers");
        }
        if args.host_layers > 0 && ckpt_layers < depth {
            bail!("Host layers require checkpointing all layers");
        }
        args.checkpoint_blocks = ckpt_layers > 0;
        if ckpt_layers == 0 && args.activation_storage == "bf16" {
            args.activation_storage = "gpu".into();
        }
    }
    if args.fit {
        let vram_bytes = args.vram_gb.map(|value| (value * 1e9) as u64);
        let ram_bytes = args.ram_gb.map(|value| (value * 1e9) as u64);
        let planner_accumulate = if args.target_tokens_per_step > 0 {
            args.accumulate_steps.max(2)
        } else {
            args.accumulate_steps
        };
        let fit_report = auto_fit(
            &config,
            args.batch,
            args.length,
            args.rank,
            args.targets.as_deref(),
            planner_accumulate,
            512,
            vram_bytes,
            ram_bytes,
            args.lib_override.as_deref(),
        )?;
        if !fit_report.fits {
            bail!(
                "{}",
                fit_report
                    .advice
                    .unwrap_or_else(|| "Configuration does not fit available memory".into())
            );
        }
        let rec = &fit_report.recommended;
        match args.checkpoint_layers {
            None => {
                args.checkpoint_layers = Some(rec.checkpoint_layers);
                args.checkpoint_blocks = rec.checkpoint_blocks;
                args.activation_storage = rec.activation_storage.clone();
                args.host_checkpoints = rec.host_checkpoints;
            }
            Some(layers) if rec.host_checkpoints && layers == depth => {
                args.activation_storage = rec.activation_storage.clone();
                args.host_checkpoints = true;
            }
            Some(layers) => {
                args.host_checkpoints = args.host_checkpoints && layers == depth;
            }
        }
        let full_ckpt = args.checkpoint_layers == Some(depth);
        args.host_embeddings = args.host_embeddings || rec.host_embeddings;
        args.stream_embeddings = args.stream_embeddings || rec.stream_embeddings;
        args.async_checkpoints = args.async_checkpoints || (rec.async_checkpoints && full_ckpt);
        if args.host_layers == 0 && full_ckpt {
            args.host_layers = rec.host_layers;
        }
        println!(
            "{}",
            json!({
                "fit_plan": rec,
                "estimated_bytes": fit_report.plan.estimated_bytes,
                "budget_bytes": fit_report.plan.budget_bytes,
                "total_host_bytes": fit_report.plan.total_host_bytes,
            })
        );
        let applied_ckpt = args.checkpoint_layers.unwrap_or(depth);
        let fit_kept_layers = depth - applied_ckpt;
        let estimated_gb = fit_report.plan.estimated_bytes as f64 / 1e9;
        let vram_limit_gb = fit_report.vram_budget_bytes as f64 / 1e9;
        let mut offload_tags = Vec::new();
        if args.stream_embeddings {
            offload_tags.push("stream-embeddings".to_string());
        } else if args.host_embeddings {
            offload_tags.push("host-embeddings".to_string());
        }
        if args.host_checkpoints {
            offload_tags.push("host-checkpoints".to_string());
        }
        if args.host_layers > 0 {
            offload_tags.push(format!("{} host layers", args.host_layers));
        }
        let tag_suffix = if offload_tags.is_empty() {
            String::new()
        } else {
            format!(", {}", offload_tags.join(", "))
        };
        if fit_kept_layers > 0 {
            eprintln!(
                "[fit] {fit_kept_layers}/{depth} layers cached in VRAM ({applied_ckpt} checkpointed) to skip backward recompute ({estimated_gb:.2}/{vram_limit_gb:.2} GB VRAM{tag_suffix})."
            );
        } else {
            eprintln!(
                "[fit] All {depth} layers checkpointed to fit {vram_limit_gb:.2} GB VRAM ({estimated_gb:.2} GB est.{tag_suffix})."
            );
        }
    }

    let effective_ckpt = args
        .checkpoint_layers
        .unwrap_or(if args.checkpoint_blocks { depth } else { 0 });
    let dims = shape(&config, args.batch, args.length, args.rank)?;
    let targets = resolve_lora_targets(args.targets.as_deref(), args.rank)?;
    let alpha = resolve_lora_alpha(args.alpha, args.rank)?;
    let custom_targets = args.rank > 0 && !is_default_targets(&targets);
    let custom_alpha = args.rank > 0 && alpha != args.rank as f64;
    validate_storage(
        &args.activation_storage,
        args.bf16,
        args.flash,
        args.rank,
        args.checkpoint_blocks,
        dims.layers,
    )?;
    let head_dim = dims.hidden / dims.heads;
    if args.flash && !(head_dim == 64 || (args.bf16 && head_dim == 128)) {
        bail!("Flash attention requires head dimension 64 or BF16 with dimension 128");
    }
    let eos = config
        .eos_token_id
        .filter(|token| *token < config.vocab_size)
        .context("Expected one EOS token ID")?;
    let mut tokenizer = Tokenizer::from_file(base_path.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("Failed to load tokenizer.json: {err}"))?;
    let max_vocab_id = tokenizer.get_vocab(true).into_values().max().unwrap_or(0) as usize;
    if max_vocab_id >= config.vocab_size {
        bail!("Tokenizer emits IDs outside the model vocabulary");
    }
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);

    if args.pack && matches!(args.backend.as_str(), "cudnn" | "cutlass") {
        bail!("--pack requires the native or auto attention backend");
    }
    let train_rows = read_records(&args.train, &tokenizer, eos, args.length)?;
    let valid_rows = read_records(&args.valid, &tokenizer, eos, args.length)?;
    let (packed_train, packed_valid) = if args.pack {
        let (pt, train_stats) = pack_records(&train_rows, args.length);
        let (pv, valid_stats) = pack_records(&valid_rows, args.length);
        println!(
            "{}",
            json!({
                "train_packing": train_stats,
                "valid_packing": valid_stats,
            })
        );
        if args.target_tokens_per_step == 0 && train_stats.pack_ratio >= 2.0 {
            eprintln!(
                "[hint] --pack reduced steps/epoch by {:.1}x ({} -> {} rows). Pass --target-tokens-per-step {} to keep batch token budget fixed, or consider scaling --lr by ~{:.1}x.",
                train_stats.pack_ratio,
                train_stats.unpacked_rows,
                train_stats.packed_rows,
                args.length,
                train_stats.pack_ratio.sqrt(),
            );
        }
        (Some(pt), Some(pv))
    } else {
        if train_rows.len() >= 4 {
            let total_len: usize = train_rows.iter().map(|item| item.0.len()).sum();
            let average_len = total_len as f64 / train_rows.len() as f64;
            if average_len <= 0.6 * args.length as f64 {
                let padding_pct = (1.0 - average_len / args.length as f64) * 100.0;
                eprintln!(
                    "[hint] Training rows average {average_len:.0} tokens inside --length {} ({padding_pct:.0}% padding). Pass --pack for faster SFT training.",
                    args.length
                );
            }
        }
        (None, None)
    };
    let train_len = packed_train
        .as_ref()
        .map(Vec::len)
        .unwrap_or(train_rows.len());

    let weight_source = if args.scratch {
        None
    } else {
        Some(WeightSource::open(&base_path)?)
    };
    let base_hashes = match weight_source {
        Some(ref source) => source.hashes.clone(),
        None => fingerprints(&[base_path.join("config.json"), base_path.join("tokenizer.json")])?,
    };
    let dataset_hashes = fingerprints(&[args.train.clone(), args.valid.clone()])?;
    let mut signature_files = Vec::with_capacity(base_hashes.len() + dataset_hashes.len());
    signature_files.extend_from_slice(&base_hashes[..2]);
    signature_files.extend_from_slice(&dataset_hashes);
    signature_files.extend_from_slice(&base_hashes[2..]);

    let mut workspace = attention_budget(
        args.workspace_mib,
        &dims,
        args.nf4,
        args.checkpoint_blocks,
    )?;
    let mut signature_map = build_signature(
        &args,
        &signature_files,
        workspace,
        &targets,
        alpha,
        effective_ckpt,
        depth,
    );
    let mut signature = canonical_json_string(&signature_map)?;
    let checkpoint_path = args.output.join("last.safetensors");
    let mut step = 0usize;
    let mut history: Vec<Value> = Vec::new();
    let mut progress = EpochProgress {
        position: 0,
        loss_sum: 0.0,
        labelled: 0,
        updates_in_epoch: 0,
    };

    if args.resume {
        let meta = read_safetensors_metadata(&checkpoint_path)?;
        let saved_raw = meta
            .get("signature")
            .context("Checkpoint missing signature metadata")?;
        let mut saved_map: BTreeMap<String, Value> = serde_json::from_str(saved_raw)?;
        if saved_map.get("bf16").and_then(Value::as_bool) == Some(true)
            && saved_map.get("flash").and_then(Value::as_bool) == Some(true)
            && !saved_map.contains_key("backend")
        {
            saved_map.insert("backend".into(), json!("native"));
            saved_map.insert("workspace_mib".into(), json!(workspace));
        }
        if args.workspace_mib.is_none()
            && saved_map.contains_key("workspace_mib")
            && signature_map.contains_key("workspace_mib")
        {
            let saved_ws = saved_map["workspace_mib"].as_i64().unwrap_or(workspace as i64) as i32;
            workspace = attention_budget(Some(saved_ws), &dims, args.nf4, args.checkpoint_blocks)?;
            signature_map.insert("workspace_mib".into(), json!(workspace));
            signature = canonical_json_string(&signature_map)?;
        }
        if canonical_json_string(&saved_map)? != signature {
            bail!("Inputs or settings changed since checkpoint");
        }
        step = meta
            .get("step")
            .and_then(|text| text.parse().ok())
            .context("Invalid checkpoint step")?;
        history = serde_json::from_str(
            meta.get("history")
                .map(String::as_str)
                .unwrap_or("[]"),
        )?;
        if args.stop_after > 0 && args.stop_after <= step {
            bail!("Increase --stop-after beyond the saved optimizer step");
        }
        if let Some(prog_raw) = meta.get("progress") {
            let parsed: Value = serde_json::from_str(prog_raw)?;
            let position = parsed["position"].as_u64().unwrap_or(0) as usize;
            let labelled = parsed["labelled"].as_u64().unwrap_or(0) as usize;
            let loss_sum = parsed["loss_sum"].as_f64().unwrap_or(f64::NAN);
            let group_rows = args.batch * args.accumulate_steps;
            let completed = history
                .last()
                .and_then(|entry| entry.get("step"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let updates_in_epoch = parsed
                .get("updates_in_epoch")
                .and_then(Value::as_u64)
                .map(|value| value as usize);
            let valid_progress = if args.target_tokens_per_step > 0 {
                let count = updates_in_epoch.unwrap_or(0);
                position > 0
                    && position < train_len
                    && position % args.batch == 0
                    && count >= 1
                    && completed + count == step
                    && labelled > 0
                    && labelled <= position * args.length
                    && loss_sum.is_finite()
            } else {
                position > 0
                    && position < train_len
                    && position % group_rows == 0
                    && completed + position / group_rows == step
                    && labelled > 0
                    && labelled <= position * args.length
                    && loss_sum.is_finite()
            };
            if !valid_progress {
                bail!("Invalid checkpoint progress. Resume a complete saved update.");
            }
            progress = EpochProgress {
                position,
                loss_sum,
                labelled,
                updates_in_epoch: updates_in_epoch.unwrap_or(0),
            };
        }
        if args.epochs <= history.len() {
            bail!("Increase total epochs to resume");
        }
    } else {
        if args.output.exists() {
            bail!("Output directory already exists: {}", args.output.display());
        }
        fs::create_dir_all(&args.output)?;
    }

    let decoder_options = DecoderOptions {
        rank: args.rank,
        alpha: if args.rank > 0 { Some(alpha) } else { None },
        targets: if args.rank > 0 { Some(&targets) } else { None },
        base: if args.scratch {
            None
        } else {
            Some(base_path.as_path())
        },
        lr: args.lr,
        wd: args.wd,
        graph: !args.no_graph,
        seed: args.seed,
        step,
        adapter: None,
        bf16: args.bf16,
        flash: args.flash,
        checkpoint_blocks: args.checkpoint_blocks,
        checkpoint_layers: Some(effective_ckpt),
        backend: &args.backend,
        workspace_mib: Some(workspace),
        activation_storage: &args.activation_storage,
        kernel_cache: args.kernel_cache.as_deref(),
        nf4: args.nf4,
        host_embeddings: args.host_embeddings,
        stream_embeddings: args.stream_embeddings,
        nf4_cache: args.nf4_cache.as_deref(),
        host_layers: args.host_layers,
        async_checkpoints: args.async_checkpoints,
        packed: args.pack,
        lib_override: args.lib_override.as_deref(),
    };
    let mut decoder = Decoder::new(
        &config,
        args.batch,
        args.length,
        decoder_options,
        weight_source.as_ref(),
    )?;
    if let Some(ref source) = weight_source {
        source.verify(&base_path)?;
    }
    if let Some(ref attention) = decoder.attention {
        println!(
            "{}",
            json!({
                "attention": attention,
                "setup_s": decoder.setup_s,
                "profile": decoder.profile(),
                "activation_storage": args.activation_storage,
                "buffer_bytes": decoder.buffer_bytes,
            })
        );
    }
    if args.resume {
        restore_checkpoint(&checkpoint_path, &decoder)?;
    }
    if args.tune {
        let started = Instant::now();
        let plans = decoder.tune()?;
        println!(
            "{}",
            json!({
                "selected_plans": plans,
                "tuning_seconds": started.elapsed().as_secs_f64(),
                "profile": decoder.profile(),
            })
        );
    }
    let initial_valid_loss = if let Some(ref rows) = packed_valid {
        evaluate_packed_epoch(&mut decoder, rows, args.batch, args.length)?
    } else {
        evaluate_epoch(&mut decoder, &valid_rows, args.batch, args.length)?
    };
    println!(
        "{}",
        json!({
            "step": step,
            "trainable": decoder.trainable_count,
            "initial_valid_loss": initial_valid_loss,
        })
    );

    let mut best_loss = history
        .iter()
        .filter_map(|row| row.get("valid_loss").and_then(Value::as_f64))
        .fold(f64::INFINITY, f64::min);
    let base_label = args
        .base_id
        .clone()
        .unwrap_or_else(|| {
            base_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        });

    for epoch_index in (history.len() + 1)..=args.epochs {
        let mut order: Vec<usize> = (0..train_len).collect();
        let mut shuffle_rng = ChaCha8Rng::seed_from_u64(args.seed ^ (epoch_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        order.shuffle(&mut shuffle_rng);

        let mut position = progress.position;
        let mut loss_sum = progress.loss_sum;
        let mut labelled = progress.labelled;
        let mut updates_in_epoch = progress.updates_in_epoch;
        let mut stopped_early = false;

        while position < order.len() {
            let rate = rate_at(args.lr, args.warmup_steps, args.decay_steps, decoder.step + 1);
            let mut group_supervised = 0usize;
            let mut cursor = position;
            let target_budget = args.target_tokens_per_step;
            let (loss, group_count) = if let Some(ref rows) = packed_train {
                let mut group = Vec::new();
                while cursor < order.len() {
                    let end = (cursor + args.batch).min(order.len());
                    let (inputs, labels, positions, documents, count) =
                        build_packed_batch(rows, &order[cursor..end], args.batch, args.length);
                    group_supervised += count;
                    group.push((inputs, labels, positions, documents));
                    cursor = end;
                    if target_budget > 0 {
                        if group_supervised >= target_budget {
                            break;
                        }
                    } else if group.len() >= args.accumulate_steps {
                        break;
                    }
                }
                let step_loss = if target_budget == 0
                    && args.accumulate_steps == 1
                    && args.max_grad_norm == 0.0
                    && rate == args.lr
                {
                    let first = &group[0];
                    decoder.run_packed(&first.0, &first.1, &first.2, &first.3, true)?
                } else {
                    decoder.update_packed(&group, Some(rate), args.max_grad_norm)?
                };
                (step_loss, group.len())
            } else {
                let mut group = Vec::new();
                while cursor < order.len() {
                    let end = (cursor + args.batch).min(order.len());
                    let (inputs, labels, count) =
                        build_batch(&train_rows, &order[cursor..end], args.batch, args.length);
                    group_supervised += count;
                    group.push((inputs, labels));
                    cursor = end;
                    if target_budget > 0 {
                        if group_supervised >= target_budget {
                            break;
                        }
                    } else if group.len() >= args.accumulate_steps {
                        break;
                    }
                }
                let step_loss = if target_budget == 0
                    && args.accumulate_steps == 1
                    && args.max_grad_norm == 0.0
                    && rate == args.lr
                {
                    decoder.run(&group[0].0, &group[0].1, true)?
                } else {
                    decoder.update(&group, Some(rate), args.max_grad_norm)?
                };
                (step_loss, group.len())
            };
            updates_in_epoch += 1;
            labelled += group_supervised;
            loss_sum += (group_supervised as f64) * loss;
            position = (position + group_count * args.batch).min(train_len);
            if position < train_len {
                let stopping = args.stop_after > 0 && decoder.step == args.stop_after;
                let periodic =
                    args.checkpoint_every > 0 && decoder.step % args.checkpoint_every == 0;
                if stopping || periodic {
                    let current_progress = if target_budget > 0 {
                        json!({
                            "position": position,
                            "loss_sum": loss_sum,
                            "labelled": labelled,
                            "updates_in_epoch": updates_in_epoch,
                        })
                    } else {
                        json!({
                            "position": position,
                            "loss_sum": loss_sum,
                            "labelled": labelled,
                        })
                    };
                    save_checkpoint(
                        &checkpoint_path,
                        &decoder,
                        &signature,
                        &history,
                        Some(&current_progress),
                    )?;
                    println!(
                        "{}",
                        json!({
                            "step": decoder.step,
                            "epoch_rows": position,
                            "labelled_tokens": labelled,
                            "lr": rate,
                            "grad_norm": decoder.last_grad_norm,
                            "stopped": stopping,
                        })
                    );
                }
                if stopping {
                    stopped_early = true;
                    break;
                }
            }
        }
        if stopped_early {
            return Ok(());
        }
        progress = EpochProgress {
            position: 0,
            loss_sum: 0.0,
            labelled: 0,
            updates_in_epoch: 0,
        };
        let train_loss = loss_sum / (labelled as f64);
        let valid_loss = if let Some(ref rows) = packed_valid {
            evaluate_packed_epoch(&mut decoder, rows, args.batch, args.length)?
        } else {
            evaluate_epoch(&mut decoder, &valid_rows, args.batch, args.length)?
        };
        if valid_loss < best_loss {
            let best_dir = args.output.join("best");
            decoder.export(&best_dir, &config, &base_label)?;
            if args.rank == 0 {
                fs::copy(base_path.join("tokenizer.json"), best_dir.join("tokenizer.json"))?;
            }
            best_loss = valid_loss;
        }
        let mut row = json!({
            "epoch": epoch_index,
            "step": decoder.step,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "best_loss": best_loss,
        });
        if let Some(object) = row.as_object_mut() {
            if signature_map.contains_key("accumulate_steps") {
                object.insert(
                    "lr".into(),
                    json!(rate_at(args.lr, args.warmup_steps, args.decay_steps, decoder.step)),
                );
                object.insert("grad_norm".into(), json!(decoder.last_grad_norm));
                object.insert("accumulate_steps".into(), json!(args.accumulate_steps));
            }
            if args.nf4 {
                object.insert("nf4".into(), json!(true));
                object.insert("nf4_count".into(), json!(decoder.nf4_count));
                object.insert("host_embeddings".into(), json!(args.host_embeddings));
                object.insert("stream_embeddings".into(), json!(args.stream_embeddings));
                object.insert("host_layers".into(), json!(args.host_layers));
                object.insert("async_checkpoints".into(), json!(args.async_checkpoints));
            }
            if args.bf16 || args.flash {
                object.insert("bf16".into(), json!(args.bf16));
                object.insert("flash".into(), json!(args.flash));
                object.insert("tune".into(), json!(args.tune));
            }
            if custom_targets {
                object.insert("lora_targets".into(), json!(targets));
            }
            if custom_alpha {
                let alpha_json = if alpha.fract() == 0.0 {
                    json!(alpha as i64)
                } else {
                    json!(alpha)
                };
                object.insert("lora_alpha".into(), alpha_json);
            }
            if args.pack {
                object.insert("pack".into(), json!(true));
            }
            if effective_ckpt > 0 && effective_ckpt < depth {
                object.insert("checkpoint_layers".into(), json!(effective_ckpt));
            }
            if args.target_tokens_per_step > 0 {
                object.insert("target_tokens_per_step".into(), json!(args.target_tokens_per_step));
                object.insert(
                    "lr".into(),
                    json!(rate_at(args.lr, args.warmup_steps, args.decay_steps, decoder.step)),
                );
                object.insert("grad_norm".into(), json!(decoder.last_grad_norm));
            }
            if let Some(ref attention) = decoder.attention {
                object.insert("attention".into(), json!(attention));
                object.insert("activation_storage".into(), json!(args.activation_storage));
                object.insert("buffer_bytes".into(), json!(decoder.buffer_bytes));
                object.insert("profile".into(), json!(decoder.profile()));
            }
        }
        history.push(row.clone());
        save_checkpoint(&checkpoint_path, &decoder, &signature, &history, None)?;
        let temp_metrics = args.output.join("metrics.tmp");
        fs::write(&temp_metrics, serde_json::to_string_pretty(&history)?)?;
        fs::rename(&temp_metrics, args.output.join("metrics.json"))?;
        println!("{}", row);
        if args.stop_after > 0 && decoder.step == args.stop_after {
            return Ok(());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_schedule_warmup_and_decay() {
        assert!((rate_at(1e-3, 4, 10, 2) - 5e-4).abs() < 1e-7);
        assert!((rate_at(1e-3, 4, 10, 4) - 1e-3).abs() < 1e-7);
        assert!((rate_at(1e-3, 4, 10, 14) - 1e-4).abs() < 1e-7);
        assert!((rate_at(1e-3, 0, 0, 5) - 1e-3).abs() < 1e-7);
    }

    #[test]
    fn bfd_packing_resets_positions_and_isolates_tail() {
        let rows = vec![
            (vec![1, 2, 3, 4, 5], vec![2, 3, 4, 5, 0]),
            (vec![6, 7, 8], vec![7, 8, 0]),
            (vec![9, 10, 11, 12], vec![10, 11, 12, 0]),
            (vec![13, 14], vec![14, 0]),
        ];
        let (packed, stats) = pack_records(&rows, 8);
        assert_eq!(stats.unpacked_rows, 4);
        assert_eq!(stats.packed_rows, 2);
        // Sorted lengths: [5, 4, 3, 2] -> bin0: [5, 3] (8/8), bin1: [4, 2] (6/8)
        assert_eq!(packed[0].inputs, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(packed[0].positions, vec![0, 1, 2, 3, 4, 0, 1, 2]);
        assert_eq!(packed[0].documents, vec![0, 0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(packed[1].inputs, vec![9, 10, 11, 12, 13, 14]);
        assert_eq!(packed[1].positions, vec![0, 1, 2, 3, 0, 1]);
        assert_eq!(packed[1].documents, vec![0, 0, 0, 0, 1, 1]);

        let (_, _, positions, documents, supervised) = build_packed_batch(&packed, &[1], 1, 8);
        assert_eq!(positions, vec![0, 1, 2, 3, 0, 1, 0, 0]);
        assert_eq!(documents, vec![0, 0, 0, 0, 1, 1, 2, 2]);
        assert_eq!(supervised, 6);
    }

    #[test]
    fn dynamic_token_budget_groups_until_target() {
        let counts = [6usize, 5, 7, 4, 3];
        let budget = 10usize;
        let mut cursor = 0usize;
        let mut groups = Vec::new();
        while cursor < counts.len() {
            let mut sum = 0usize;
            let mut items = 0usize;
            while cursor < counts.len() {
                sum += counts[cursor];
                items += 1;
                cursor += 1;
                if sum >= budget {
                    break;
                }
            }
            groups.push((items, sum));
        }
        assert_eq!(groups, vec![(2, 11), (2, 11), (1, 3)]);
    }
}
