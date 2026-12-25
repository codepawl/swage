//! Training loop, JSONL dataset reader, and resumable checkpointing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use crate::cache::{fingerprints, WeightSource};
use crate::chat_template::{
    detect_chat_template, encode_chat_dpo_pair, encode_chat_sft_with_options,
};
use crate::config::{
    attention_budget, is_default_targets, is_qwen35_raw_config, parse_qwen35_config, read_config,
    read_config_value, resolve_lora_alpha, resolve_lora_targets, shape, validate_storage,
};
use crate::decoder::{
    read_safetensors_metadata, restore_checkpoint, save_checkpoint, Decoder, DecoderOptions,
};
use crate::diloco::{model_fingerprint, resolve_token, DilocoWorker};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;
use crate::qwen35::{resolve_qwen35_lora_targets, Qwen35Model};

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
    pub rslora: bool,
    pub targets: Option<String>,
    pub base_id: Option<String>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub resume: bool,
    pub overwrite: bool,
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
    pub dpo: bool,
    pub beta: f64,
    pub chat_template: String,
    pub no_think: bool,
    pub diloco: Option<String>,
    pub diloco_sync_every: usize,
    pub diloco_fragments: usize,
    pub diloco_alpha: f64,
    pub diloco_quant: String,
    pub diloco_no_overlap: bool,
    pub diloco_token: Option<String>,
    pub shard_index: i64,
    pub shard_count: usize,
    pub no_graph: bool,
    pub accumulate_steps: usize,
    pub target_tokens_per_step: usize,
    pub max_grad_norm: f64,
    pub warmup_steps: usize,
    pub decay_steps: usize,
    pub lr_schedule: String,
    pub min_lr_ratio: f64,
    pub stable_ratio: f64,
    pub checkpoint_every: usize,
    pub stop_after: usize,
    pub epochs: usize,
    pub length: usize,
    pub batch: usize,
    pub seed: u64,
    pub lr: f64,
    pub wd: f64,
    pub optim: String,
    pub qat: String,
    pub tensorboard_dir: Option<PathBuf>,
    pub wandb_project: Option<String>,
    pub wandb_run: Option<String>,
    pub lib_override: Option<PathBuf>,
}

pub type DpoPair = ((Vec<i32>, Vec<i32>), (Vec<i32>, Vec<i32>));

fn file_has_messages(path: &Path) -> Result<bool> {
    let raw_content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read dataset {}", path.display()))?;
    let content = raw_content.strip_prefix('\u{feff}').unwrap_or(&raw_content);
    for raw_line in content.lines() {
        if raw_line.trim().is_empty() {
            continue;
        }
        let Ok(parsed) = serde_json::from_str::<Value>(raw_line) else {
            continue;
        };
        if let Some(object) = parsed.as_object() {
            if object.contains_key("messages") {
                return Ok(true);
            }
            if object.get("prompt").is_some_and(Value::is_array) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub fn read_dpo_records(
    path: &Path,
    tokenizer: &Tokenizer,
    eos: usize,
    length: usize,
    template_name: &str,
) -> Result<Vec<DpoPair>> {
    let raw_content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read dataset {}", path.display()))?;
    let content = raw_content.strip_prefix('\u{feff}').unwrap_or(&raw_content);
    let mut pairs = Vec::new();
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
                path.display()
            );
        };
        if object.contains_key("messages")
            && object.contains_key("chosen")
            && object.contains_key("rejected")
        {
            pairs.push(encode_chat_dpo_pair(
                &object["messages"],
                &object["chosen"],
                &object["rejected"],
                tokenizer,
                eos,
                template_name,
                length,
                line_number,
            )?);
            continue;
        }
        if object.get("prompt").is_some_and(Value::is_array)
            && object.contains_key("chosen")
            && object.contains_key("rejected")
        {
            pairs.push(encode_chat_dpo_pair(
                &object["prompt"],
                &object["chosen"],
                &object["rejected"],
                tokenizer,
                eos,
                template_name,
                length,
                line_number,
            )?);
            continue;
        }
        if !object.contains_key("prompt")
            || !object.contains_key("chosen")
            || !object.contains_key("rejected")
        {
            bail!(
                "Expected prompt/chosen/rejected or messages/chosen/rejected at {}:{line_number}",
                path.display()
            );
        }
        let prompt = object["prompt"]
            .as_str()
            .with_context(|| format!("Expected string prompt at line {line_number}"))?;
        let chosen = object["chosen"]
            .as_str()
            .with_context(|| format!("Expected string chosen at line {line_number}"))?;
        let rejected = object["rejected"]
            .as_str()
            .with_context(|| format!("Expected string rejected at line {line_number}"))?;
        let encode = |text: &str| -> Result<Vec<i32>> {
            let encoded = tokenizer
                .encode(text, false)
                .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?;
            Ok(encoded.get_ids().iter().map(|id| *id as i32).collect())
        };
        let prompt_ids = encode(prompt)?;
        let chosen_ids = encode(chosen)?;
        let rejected_ids = encode(rejected)?;
        if prompt_ids.is_empty() || chosen_ids.is_empty() || rejected_ids.is_empty() {
            bail!("Empty prompt, chosen, or rejected at line {line_number}.");
        }
        let needed = (prompt_ids.len() + chosen_ids.len()).max(prompt_ids.len() + rejected_ids.len());
        if needed > length {
            bail!(
                "Oversized DPO pair at line {line_number} ({needed} tokens > --length {length}). Pass --length {needed} or larger."
            );
        }
        let prefix = prompt_ids.len() - 1;
        let build_branch = |answer_ids: &[i32]| -> (Vec<i32>, Vec<i32>) {
            let mut combined = prompt_ids.clone();
            combined.extend_from_slice(answer_ids);
            combined.push(eos as i32);
            let inputs = combined[..combined.len() - 1].to_vec();
            let mut labels = combined[1..].to_vec();
            for label in labels.iter_mut().take(prefix) {
                *label = -100;
            }
            (inputs, labels)
        };
        pairs.push((build_branch(&chosen_ids), build_branch(&rejected_ids)));
    }
    if pairs.is_empty() {
        bail!(
            "Empty DPO dataset {}",
            path.file_name().unwrap_or_default().to_string_lossy()
        );
    }
    Ok(pairs)
}

fn pad_dpo_pair(pair: &DpoPair, length: usize) -> DpoPair {
    let pad_branch = |branch: &(Vec<i32>, Vec<i32>)| -> (Vec<i32>, Vec<i32>) {
        let mut inputs = vec![0i32; length];
        let mut labels = vec![-100i32; length];
        let count = branch.0.len();
        inputs[..count].copy_from_slice(&branch.0);
        labels[..count].copy_from_slice(&branch.1);
        (inputs, labels)
    };
    (pad_branch(&pair.0), pad_branch(&pair.1))
}

fn compute_dpo_references(decoder: &Decoder, pairs: &[DpoPair], length: usize) -> Result<Vec<(f64, f64)>> {
    let mut refs = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let (chosen, rejected) = pad_dpo_pair(pair, length);
        let ref_w = decoder.logprob(&chosen.0, &chosen.1, false)?;
        let ref_l = decoder.logprob(&rejected.0, &rejected.1, false)?;
        refs.push((ref_w, ref_l));
    }
    Ok(refs)
}

fn evaluate_dpo(
    decoder: &Decoder,
    pairs: &[DpoPair],
    refs: &[(f64, f64)],
    length: usize,
    beta: f64,
) -> Result<(f64, f64, f64)> {
    let mut loss_sum = 0.0;
    let mut acc_sum = 0.0;
    let mut margin_sum = 0.0;
    for (pair, &(ref_w, ref_l)) in pairs.iter().zip(refs.iter()) {
        let (chosen, rejected) = pad_dpo_pair(pair, length);
        let pol_w = decoder.logprob(&chosen.0, &chosen.1, true)?;
        let pol_l = decoder.logprob(&rejected.0, &rejected.1, true)?;
        let margin = beta * ((pol_w - ref_w) - (pol_l - ref_l));
        let neg_margin = -margin;
        let pair_loss = if neg_margin > 0.0 {
            neg_margin + (-neg_margin).exp().ln_1p()
        } else {
            neg_margin.exp().ln_1p()
        };
        loss_sum += pair_loss;
        margin_sum += margin;
        if margin > 0.0 {
            acc_sum += 1.0;
        }
    }
    let total = pairs.len() as f64;
    Ok((loss_sum / total, acc_sum / total, margin_sum / total))
}

#[allow(dead_code)]
pub fn read_records(
    path: &Path,
    tokenizer: &Tokenizer,
    eos: usize,
    length: usize,
    template_name: &str,
) -> Result<Vec<(Vec<i32>, Vec<i32>)>> {
    read_records_with_options(path, tokenizer, eos, length, template_name, false)
}

pub fn read_records_with_options(
    path: &Path,
    tokenizer: &Tokenizer,
    eos: usize,
    length: usize,
    template_name: &str,
    no_think: bool,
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
                path.display()
            );
        };
        if object.contains_key("messages") {
            rows.push(encode_chat_sft_with_options(
                &object["messages"],
                tokenizer,
                eos,
                template_name,
                length,
                line_number,
                no_think,
            )?);
            continue;
        }
        let (mut token_ids, mask_prefix) = if object.contains_key("text") {
            let text = object["text"]
                .as_str()
                .with_context(|| format!("Expected string text at {}:{line_number}", path.display()))?;
            let encoded = tokenizer
                .encode(text, false)
                .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?;
            let ids: Vec<i32> = encoded.get_ids().iter().map(|id| *id as i32).collect();
            if ids.is_empty() {
                bail!("Empty text at {}:{line_number}", path.display());
            }
            (ids, 0usize)
        } else if object.contains_key("prompt") && object.contains_key("completion") {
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
                "Expected messages, text, or prompt and completion at {}:{line_number}",
                path.display()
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
        bail!("Empty dataset {}", path.display());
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

/// Deterministic SplitMix64 Fisher-Yates order shared byte-for-byte with Python.
pub fn epoch_order(seed: u64, epoch: usize, length: usize) -> Vec<usize> {
    let mut state = seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut order: Vec<usize> = (0..length).collect();
    for i in (1..length).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z % ((i + 1) as u64)) as usize;
        order.swap(i, j);
    }
    order
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LrSchedule {
    Linear,
    Cosine,
    Wsd,
}

impl LrSchedule {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "cosine" => Ok(Self::Cosine),
            "wsd" => Ok(Self::Wsd),
            other => bail!("Unsupported --lr-schedule `{other}` (expected linear, cosine, or wsd)"),
        }
    }
}

pub fn rate_at(lr: f64, warmup_steps: usize, decay_steps: usize, step: usize) -> f64 {
    rate_at_scheduled(lr, warmup_steps, decay_steps, step, LrSchedule::Linear, 0.1, 0.7)
}

pub fn rate_at_scheduled(
    lr: f64,
    warmup_steps: usize,
    decay_steps: usize,
    step: usize,
    schedule: LrSchedule,
    min_lr_ratio: f64,
    stable_ratio: f64,
) -> f64 {
    let floor = min_lr_ratio.clamp(0.0, 1.0);
    if step <= warmup_steps && warmup_steps > 0 {
        return lr * (step as f64) / (warmup_steps as f64);
    }
    if decay_steps == 0 {
        return lr;
    }
    let progress = (((step.saturating_sub(warmup_steps)) as f64) / (decay_steps as f64)).min(1.0);
    match schedule {
        LrSchedule::Linear => lr * (1.0 - (1.0 - floor) * progress),
        LrSchedule::Cosine => {
            lr * (floor + 0.5 * (1.0 - floor) * (1.0 + (std::f64::consts::PI * progress).cos()))
        }
        LrSchedule::Wsd => {
            let plateau = stable_ratio.clamp(0.0, 0.999);
            if progress <= plateau {
                lr
            } else {
                let decay_fraction = ((progress - plateau) / (1.0 - plateau)).min(1.0);
                lr * (1.0 - (1.0 - floor) * decay_fraction)
            }
        }
    }
}

fn signatures_match(saved: &BTreeMap<String, Value>, expected: &BTreeMap<String, Value>) -> bool {
    if saved == expected {
        return true;
    }
    if saved.len() != expected.len() {
        return false;
    }
    saved.iter().all(|(key, saved_value)| {
        let Some(expected_value) = expected.get(key) else {
            return false;
        };
        if saved_value == expected_value {
            return true;
        }
        if matches!(key.as_str(), "lr" | "wd" | "beta" | "max_grad_norm") {
            if let (Some(saved_float), Some(expected_float)) =
                (saved_value.as_f64(), expected_value.as_f64())
            {
                return (saved_float as f32) == (expected_float as f32);
            }
        }
        false
    })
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
    if args.dpo {
        signature.insert("dpo".into(), json!(true));
        signature.insert("beta".into(), json!(args.beta));
    }
    if !args.optim.eq_ignore_ascii_case("adamw") {
        signature.insert("optim".into(), json!(args.optim.to_ascii_lowercase()));
    }
    if !args.qat.eq_ignore_ascii_case("none") {
        signature.insert("qat".into(), json!(args.qat.to_ascii_lowercase()));
    }
    if args.rslora {
        signature.insert("rslora".into(), json!(true));
    }
    if !args.lr_schedule.eq_ignore_ascii_case("linear") {
        signature.insert("lr_schedule".into(), json!(args.lr_schedule.to_ascii_lowercase()));
        signature.insert("min_lr_ratio".into(), json!(args.min_lr_ratio));
        signature.insert("stable_ratio".into(), json!(args.stable_ratio));
    }
    signature
}

fn write_f32_arrays_atomic(path: &Path, arrays: &[&[f32]]) -> Result<()> {
    let temp_path = path.with_extension("tmp");
    let total_floats: usize = arrays.iter().map(|slice| slice.len()).sum();
    let mut bytes = Vec::with_capacity(total_floats * 4);
    for slice in arrays {
        for &value in *slice {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    fs::write(&temp_path, &bytes)?;
    fs::rename(&temp_path, path)?;
    Ok(())
}

fn read_f32_arrays(path: &Path, expected_len: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let bytes = fs::read(path)
        .with_context(|| format!("Failed to read Qwen 3.5 checkpoint {}", path.display()))?;
    let expected_bytes = expected_len * 3 * 4;
    if bytes.len() != expected_bytes {
        bail!(
            "Qwen 3.5 checkpoint size mismatch: expected {expected_bytes} bytes, got {}",
            bytes.len()
        );
    }
    let decode = |chunk_index: usize| -> Vec<f32> {
        let start = chunk_index * expected_len * 4;
        let end = start + expected_len * 4;
        bytes[start..end]
            .chunks_exact(4)
            .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
            .collect()
    };
    Ok((decode(0), decode(1), decode(2)))
}

fn qwen35_sum_logprob(model: &Qwen35Model, inputs: &[i32], labels: &[i32]) -> Result<(f64, usize)> {
    let per_token = model.token_logprobs(inputs, labels)?;
    let mut sum = 0.0f64;
    let mut valid = 0usize;
    for (&logp, &label) in per_token.iter().zip(labels.iter()) {
        if label >= 0 {
            sum += f64::from(logp);
            valid += 1;
        }
    }
    Ok((sum, valid))
}

fn qwen35_softplus_neg(margin: f64) -> f64 {
    if margin >= 0.0 {
        (1.0 + (-margin).exp()).ln()
    } else {
        -margin + (1.0 + margin.exp()).ln()
    }
}

fn qwen35_save_checkpoint(
    output_dir: &Path,
    model: &Qwen35Model,
    signature: &Value,
    completed_epoch: usize,
    global_step: usize,
    best_valid: f64,
    total_tokens: usize,
) -> Result<()> {
    let weights = model.read_lora_weights()?;
    let (first_moment, second_moment, optim_step, has_fp32_moments) = match model.read_optim_state() {
        Ok((first, second, step)) => (first, second, step, true),
        Err(error) if error.to_string().contains("8-bit AdamW") => {
            (vec![0.0f32; weights.len()], vec![0.0f32; weights.len()], global_step as i32, false)
        }
        Err(error) => return Err(error),
    };
    write_f32_arrays_atomic(
        &output_dir.join("qwen35_checkpoint.bin"),
        &[&weights, &first_moment, &second_moment],
    )?;
    let meta = json!({
        "signature": signature,
        "completed_epoch": completed_epoch,
        "global_step": global_step,
        "best_valid": best_valid,
        "total_tokens": total_tokens,
        "optim_step": optim_step,
        "lora_count": weights.len(),
        "fp32_moments_saved": has_fp32_moments,
    });
    let meta_path = output_dir.join("qwen35_checkpoint.json");
    let temp_meta = meta_path.with_extension("tmp");
    fs::write(&temp_meta, serde_json::to_string_pretty(&meta)?)?;
    fs::rename(&temp_meta, &meta_path)?;
    Ok(())
}

fn qwen35_build_groups(
    order: &[usize],
    token_counts: &[usize],
    accumulate: usize,
    target_tokens_per_step: usize,
) -> Vec<Vec<usize>> {
    if target_tokens_per_step == 0 {
        return order.chunks(accumulate).map(|chunk| chunk.to_vec()).collect();
    }
    let mut groups = Vec::new();
    let mut current = Vec::new();
    let mut budget = 0usize;
    for &row_index in order {
        current.push(row_index);
        budget += token_counts[row_index];
        if budget >= target_tokens_per_step {
            groups.push(std::mem::take(&mut current));
            budget = 0;
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

fn run_train_qwen35(args: TrainArgs, base_path: &Path, raw_cfg: Value) -> Result<()> {
    if args.dpo && args.pack {
        bail!("--dpo cannot be combined with --pack");
    }
    if args.diloco.is_some() && args.resume {
        bail!("--diloco cannot be combined with --resume yet");
    }
    if args.rank == 0 || args.scratch {
        bail!("Qwen 3.5 Dense training requires QLoRA/LoRA with a positive --rank");
    }
    match args.optim.to_ascii_lowercase().as_str() {
        "adamw" | "adamw8bit" => {}
        other => bail!("Unsupported --optim `{other}` (expected adamw or adamw8bit)"),
    }
    match args.qat.to_ascii_lowercase().as_str() {
        "none" | "int4" | "fp8" => {}
        other => bail!("Unsupported --qat mode `{other}` (expected none, int4, or fp8)"),
    }
    let _ = LrSchedule::parse(&args.lr_schedule)?;
    if !args.min_lr_ratio.is_finite() || !(0.0..=1.0).contains(&args.min_lr_ratio) {
        bail!("--min-lr-ratio must be finite in [0, 1]");
    }
    if !args.stable_ratio.is_finite() || !(0.0..1.0).contains(&args.stable_ratio) {
        bail!("--stable-ratio must be finite in [0, 1)");
    }
    if !args.resume && !args.overwrite {
        let has_existing_run = args.output.join("qwen35_checkpoint.json").is_file()
            || args.output.join("metrics.jsonl").is_file()
            || args.output.join("best").join("adapter_model.safetensors").is_file();
        if has_existing_run {
            bail!(
                "Output directory already contains a training run: {} (pass --resume or --overwrite)",
                args.output.display()
            );
        }
    }
    let config = parse_qwen35_config(raw_cfg)?;
    let (target_names, target_mask) = resolve_qwen35_lora_targets(args.targets.as_deref())?;
    let alpha = resolve_lora_alpha(args.alpha, args.rank)?;
    let use_nf4 = args.nf4 || args.fit;
    let auto_host_embed = args.fit
        && !config.tie_word_embeddings
        && config.vocab_size * config.hidden_size * 2 > 1_500_000_000;
    let use_host_embed = args.host_embeddings || auto_host_embed;
    let length = args.length.min(config.max_position_embeddings).max(16);
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let effective_host_layers = if args.host_layers > 0 {
        args.host_layers
    } else if args.fit && use_nf4 {
        let vram_bytes = args.vram_gb.map(|value| (value * GIB) as u64);
        let ram_bytes = args.ram_gb.map(|value| (value * GIB) as u64);
        crate::memory_plan::auto_fit_qwen35(
            &config,
            1,
            length,
            args.rank,
            args.targets.as_deref(),
            args.accumulate_steps.max(1),
            args.dpo,
            512,
            vram_bytes,
            ram_bytes,
            args.lib_override.as_deref(),
        )
        .map(|report| report.recommended.host_layers)
        .unwrap_or(0)
    } else {
        0
    };

    let mut tokenizer = crate::gguf::load_tokenizer_from_base(base_path)?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let primary_eos = config.eos_token_id.unwrap_or(0);
    let template_name =
        detect_chat_template(Some(base_path), "qwen3_5", &tokenizer, &args.chat_template)?;

    let preloaded_dpo = if args.dpo {
        let train_pairs = read_dpo_records(&args.train, &tokenizer, primary_eos, length, &template_name)?;
        let valid_pairs = read_dpo_records(&args.valid, &tokenizer, primary_eos, length, &template_name)?;
        if train_pairs.is_empty() || valid_pairs.is_empty() {
            bail!("DPO training and validation datasets must be non-empty");
        }
        Some((train_pairs, valid_pairs))
    } else {
        None
    };
    let preloaded_sft = if !args.dpo {
        let train_rows = read_records_with_options(
            &args.train,
            &tokenizer,
            primary_eos,
            length,
            &template_name,
            args.no_think,
        )?;
        let valid_rows = read_records_with_options(
            &args.valid,
            &tokenizer,
            primary_eos,
            length,
            &template_name,
            args.no_think,
        )?;
        if train_rows.is_empty() || valid_rows.is_empty() {
            bail!("Training and validation datasets must be non-empty");
        }
        Some((train_rows, valid_rows))
    } else {
        None
    };

    fs::create_dir_all(&args.output)?;
    let model = Qwen35Model::load_with_offload(
        base_path,
        &config,
        length,
        use_nf4,
        false,
        use_host_embed,
        false,
        effective_host_layers,
        args.lib_override.as_deref(),
    )?;
    if !args.qat.eq_ignore_ascii_case("none") {
        let qat_code = match args.qat.to_ascii_lowercase().as_str() {
            "int4" => 1,
            "fp8" => 2,
            other => bail!("Unsupported --qat mode `{other}` (expected none, int4, or fp8)"),
        };
        model.set_qat_mode(qat_code)?;
    }
    let effective_alpha = if args.rslora {
        alpha * (args.rank as f64).sqrt()
    } else {
        alpha
    };
    model.init_lora(args.rank, effective_alpha, target_mask, args.seed)?;
    if args.optim.eq_ignore_ascii_case("adamw8bit") {
        model.set_optimizer_mode(1)?;
    } else if !args.optim.eq_ignore_ascii_case("adamw") {
        bail!(
            "Unsupported --optim `{}` (expected adamw or adamw8bit)",
            args.optim
        );
    }
    let base_label = args.base_id.clone().unwrap_or_else(|| args.base.clone());
    let lora_count = model.lora_count();

    let mut diloco_worker: Option<DilocoWorker> = None;
    let mut shard_index = 0usize;
    let mut shard_count = 1usize;
    if let Some(ref coordinator_url) = args.diloco {
        let dims_vec = vec![
            config.hidden_size,
            config.num_hidden_layers,
            length,
            args.rank,
        ];
        let fingerprint = model_fingerprint(&dims_vec, &target_names, alpha);
        let mut worker = DilocoWorker::new(
            coordinator_url,
            args.diloco_sync_every,
            args.diloco_fragments,
            args.diloco_alpha,
            &args.diloco_quant,
            !args.diloco_no_overlap,
            resolve_token(args.diloco_token.as_deref()),
        )?;
        let (assigned_index, assigned_count) = worker.register(&model, &fingerprint)?;
        shard_index = if args.shard_index >= 0 {
            args.shard_index as usize
        } else {
            assigned_index
        };
        shard_count = if args.shard_count > 0 {
            args.shard_count
        } else {
            assigned_count
        };
        eprintln!(
            "[qwen35-diloco] Registered worker {}: shard {shard_index}/{shard_count}",
            worker.worker_id()
        );
        diloco_worker = Some(worker);
    }

    let signature = json!({
        "model_type": "qwen3_5",
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "length": length,
        "rank": args.rank,
        "alpha": alpha,
        "rslora": args.rslora,
        "targets": target_names,
        "lr": args.lr,
        "wd": args.wd,
        "optim": args.optim.to_ascii_lowercase(),
        "qat": args.qat.to_ascii_lowercase(),
        "lr_schedule": args.lr_schedule.to_ascii_lowercase(),
        "min_lr_ratio": args.min_lr_ratio,
        "stable_ratio": args.stable_ratio,
        "warmup_steps": args.warmup_steps,
        "decay_steps": args.decay_steps,
        "max_grad_norm": args.max_grad_norm,
        "no_think": args.no_think,
        "chat_template": template_name,
        "nf4": use_nf4,
        "pack": args.pack,
        "dpo": args.dpo,
        "beta": args.beta,
        "accumulate_steps": args.accumulate_steps.max(1),
        "target_tokens_per_step": args.target_tokens_per_step,
        "seed": args.seed,
        "train": args.train.to_string_lossy(),
        "valid": args.valid.to_string_lossy(),
    });

    let mut start_epoch = 0usize;
    let mut global_step = 0usize;
    let mut total_tokens = 0usize;
    let mut best_valid = f64::INFINITY;
    let meta_path = args.output.join("qwen35_checkpoint.json");
    let bin_path = args.output.join("qwen35_checkpoint.bin");
    if args.resume && meta_path.is_file() && bin_path.is_file() {
        let saved: Value = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        if saved.get("signature") != Some(&signature) {
            bail!("Saved Qwen 3.5 checkpoint signature does not match current arguments");
        }
        let saved_count = saved["lora_count"].as_u64().unwrap_or(0) as usize;
        if saved_count != lora_count {
            bail!("Saved Qwen 3.5 checkpoint lora_count ({saved_count}) != {lora_count}");
        }
        let (weights, first_moment, second_moment) = read_f32_arrays(&bin_path, lora_count)?;
        let optim_step = saved["optim_step"].as_i64().unwrap_or(0) as i32;
        let fp32_moments_saved = saved
            .get("fp32_moments_saved")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        model.write_lora_weights(&weights)?;
        if fp32_moments_saved && !args.optim.eq_ignore_ascii_case("adamw8bit") {
            model.write_optim_state(&first_moment, &second_moment, optim_step)?;
        } else {
            eprintln!(
                "[qwen35-train] Resumed LoRA weights (reinitializing {} optimizer state)",
                args.optim
            );
        }
        start_epoch = saved["completed_epoch"].as_u64().unwrap_or(0) as usize;
        global_step = saved["global_step"].as_u64().unwrap_or(0) as usize;
        best_valid = saved["best_valid"].as_f64().unwrap_or(f64::INFINITY);
        total_tokens = saved["total_tokens"].as_u64().unwrap_or(0) as usize;
        eprintln!(
            "[qwen35-train] Resumed from epoch {start_epoch}, global_step={global_step}, best_valid={best_valid:.4}"
        );
    }

    let accumulate = args.accumulate_steps.max(1);
    let started = Instant::now();
    let mut final_train_loss = 0.0f64;
    let mut last_step_loss = 0.0f64;
    let init_valid: f64;
    let mut telemetry = if args.tensorboard_dir.is_some() || args.wandb_project.is_some() {
        crate::telemetry::TelemetryLogger::open(
            args.tensorboard_dir.as_deref(),
            args.wandb_project.as_deref(),
            args.wandb_run.as_deref(),
            &args.output,
        )
        .ok()
    } else {
        None
    };

    if args.dpo {
        let (mut dpo_train, dpo_valid) = preloaded_dpo.expect("preloaded DPO datasets");
        if shard_count > 1 {
            let sharded: Vec<DpoPair> = dpo_train
                .iter()
                .enumerate()
                .filter(|(index, _)| index % shard_count == shard_index)
                .map(|(_, pair)| pair.clone())
                .collect();
            if !sharded.is_empty() {
                dpo_train = sharded;
            }
        }
        if dpo_train.is_empty() || dpo_valid.is_empty() {
            bail!("DPO training and validation datasets must be non-empty");
        }
        model.set_lora_enabled(false)?;
        let mut train_refs = Vec::with_capacity(dpo_train.len());
        for (chosen, rejected) in &dpo_train {
            let (chosen_ref, _) = qwen35_sum_logprob(&model, &chosen.0, &chosen.1)?;
            let (rejected_ref, _) = qwen35_sum_logprob(&model, &rejected.0, &rejected.1)?;
            train_refs.push((chosen_ref, rejected_ref));
        }
        let mut valid_refs = Vec::with_capacity(dpo_valid.len());
        for (chosen, rejected) in &dpo_valid {
            let (chosen_ref, _) = qwen35_sum_logprob(&model, &chosen.0, &chosen.1)?;
            let (rejected_ref, _) = qwen35_sum_logprob(&model, &rejected.0, &rejected.1)?;
            valid_refs.push((chosen_ref, rejected_ref));
        }
        model.set_lora_enabled(true)?;

        let eval_dpo = |active_model: &Qwen35Model| -> Result<(f64, f64)> {
            let mut loss_sum = 0.0f64;
            let mut wins = 0usize;
            for ((chosen, rejected), &(chosen_ref, rejected_ref)) in
                dpo_valid.iter().zip(valid_refs.iter())
            {
                let (chosen_pol, _) = qwen35_sum_logprob(active_model, &chosen.0, &chosen.1)?;
                let (rejected_pol, _) = qwen35_sum_logprob(active_model, &rejected.0, &rejected.1)?;
                let margin = args.beta * ((chosen_pol - chosen_ref) - (rejected_pol - rejected_ref));
                loss_sum += qwen35_softplus_neg(margin);
                if margin > 0.0 {
                    wins += 1;
                }
            }
            let count = dpo_valid.len() as f64;
            Ok((loss_sum / count, wins as f64 / count))
        };

        let (initial_loss, initial_acc) = eval_dpo(&model)?;
        init_valid = initial_loss;
        if start_epoch == 0 {
            best_valid = initial_loss;
        }
        eprintln!(
            "[qwen35-dpo] base={base_label} rank={} beta={} pairs={}/{} init valid_loss={initial_loss:.4} acc={:.1}%",
            args.rank,
            args.beta,
            dpo_train.len(),
            dpo_valid.len(),
            initial_acc * 100.0,
        );
        let dpo_steps_est =
            ((dpo_train.len() + accumulate - 1) / accumulate) * args.epochs.saturating_sub(start_epoch).max(1);
        let mut progress = crate::ui::StepProgress::new("DPO", dpo_steps_est);
        for epoch in start_epoch..args.epochs {
            let order = epoch_order(args.seed, epoch, dpo_train.len());
            let mut epoch_loss = 0.0f64;
            let mut epoch_pairs = 0usize;
            for chunk in order.chunks(accumulate) {
                model.zero_grad()?;
                let denom = chunk.len() as f64;
                let mut batch_loss = 0.0f64;
                let mut batch_tokens = 0usize;
                for &pair_index in chunk {
                    let (ref chosen, ref rejected) = dpo_train[pair_index];
                    let (chosen_ref, rejected_ref) = train_refs[pair_index];
                    let (chosen_pol, chosen_valid) = qwen35_sum_logprob(&model, &chosen.0, &chosen.1)?;
                    let (rejected_pol, rejected_valid) = qwen35_sum_logprob(&model, &rejected.0, &rejected.1)?;
                    if chosen_valid == 0 || rejected_valid == 0 {
                        continue;
                    }
                    let margin = args.beta * ((chosen_pol - chosen_ref) - (rejected_pol - rejected_ref));
                    let sigmoid_neg = 1.0 / (1.0 + margin.exp());
                    let coeff = args.beta * sigmoid_neg / denom;
                    let _ = model.train_sft_step(
                        &chosen.0,
                        &chosen.1,
                        (coeff * chosen_valid as f64) as f32,
                        true,
                    )?;
                    let _ = model.train_sft_step(
                        &rejected.0,
                        &rejected.1,
                        -(coeff * rejected_valid as f64) as f32,
                        true,
                    )?;
                    batch_loss += qwen35_softplus_neg(margin);
                    batch_tokens += chosen_valid + rejected_valid;
                }
                if batch_tokens > 0 {
                    let schedule = LrSchedule::parse(&args.lr_schedule)?;
                    let lr = rate_at_scheduled(
                        args.lr,
                        args.warmup_steps,
                        args.decay_steps,
                        global_step + 1,
                        schedule,
                        args.min_lr_ratio,
                        args.stable_ratio,
                    );
                    let _ = model.optimizer_step(lr as f32, args.wd as f32, args.max_grad_norm as f32)?;
                    global_step += 1;
                    total_tokens += batch_tokens;
                    epoch_loss += batch_loss;
                    epoch_pairs += chunk.len();
                    final_train_loss = batch_loss / denom;
                    last_step_loss = final_train_loss;
                    progress.update(
                        global_step,
                        &format!("ep {}/{}  loss {last_step_loss:.4}", epoch + 1, args.epochs),
                        crate::ui::StatusTone::Active,
                    );
                    if let Some(ref mut worker) = diloco_worker {
                        worker.after_step(&model, global_step)?;
                    }
                    if args.diloco.is_none()
                        && args.checkpoint_every > 0
                        && global_step % args.checkpoint_every == 0
                    {
                        qwen35_save_checkpoint(
                            &args.output,
                            &model,
                            &signature,
                            epoch,
                            global_step,
                            best_valid,
                            total_tokens,
                        )?;
                    }
                    if args.stop_after > 0 && global_step >= args.stop_after {
                        break;
                    }
                }
            }
            let train_loss = if epoch_pairs > 0 { epoch_loss / epoch_pairs as f64 } else { 0.0 };
            final_train_loss = train_loss;
            let (valid_loss, valid_acc) = eval_dpo(&model)?;
            let improved = valid_loss < best_valid;
            if improved {
                progress.set_status(crate::ui::StatusTone::Improved);
            }
            progress.log_line(&format!(
                "[qwen35-dpo] epoch {}/{} step {global_step} train_loss={train_loss:.4} valid_loss={valid_loss:.4} acc={:.1}%{}",
                epoch + 1,
                args.epochs,
                valid_acc * 100.0,
                if improved { " (best)" } else { "" },
            ));
            if improved {
                best_valid = valid_loss;
                model.save_lora_adapter_with_rslora(
                    &args.output.join("best"),
                    &config,
                    &base_label,
                    args.rank,
                    alpha,
                    &target_names,
                    args.rslora,
                )?;
            }
            let elapsed = started.elapsed().as_secs_f64();
            let tok_s = if elapsed > 0.0 {
                total_tokens as f64 / elapsed
            } else {
                0.0
            };
            crate::ui::append_metric_jsonl(
                &args.output,
                &json!({
                    "kind": "qwen35_dpo",
                    "epoch": epoch + 1,
                    "step": global_step,
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    "valid_acc": valid_acc,
                    "best_loss": best_valid,
                    "tokens_per_second": tok_s,
                    "ts_ms": crate::ui::unix_timestamp_ms(),
                }),
            );
            if let Some(ref mut logger) = telemetry {
                let _ = logger.log_scalars(
                    global_step as u64,
                    &[
                        ("train/loss", train_loss),
                        ("valid/loss", valid_loss),
                        ("valid/dpo_acc", valid_acc),
                        ("train/lr", args.lr),
                    ],
                );
            }
            if args.diloco.is_none() {
                qwen35_save_checkpoint(
                    &args.output,
                    &model,
                    &signature,
                    epoch + 1,
                    global_step,
                    best_valid,
                    total_tokens,
                )?;
            }
            if args.stop_after > 0 && global_step >= args.stop_after {
                break;
            }
        }
        progress.finish_summary(
            &format!("best valid_loss {best_valid:.4}  steps {global_step}"),
            crate::ui::StatusTone::Improved,
        );
    } else {
        let (mut train_rows, valid_rows) = preloaded_sft.expect("preloaded SFT datasets");
        if shard_count > 1 {
            let sharded: Vec<(Vec<i32>, Vec<i32>)> = train_rows
                .iter()
                .enumerate()
                .filter(|(index, _)| index % shard_count == shard_index)
                .map(|(_, row)| row.clone())
                .collect();
            if !sharded.is_empty() {
                train_rows = sharded;
            }
        }
        if train_rows.is_empty() || valid_rows.is_empty() {
            bail!("Training and validation datasets must be non-empty");
        }
        let (packed_train, packed_valid) = if args.pack {
            let (pt, train_stats) = pack_records(&train_rows, length);
            let (pv, _) = pack_records(&valid_rows, length);
            eprintln!(
                "[qwen35-pack] packed {} -> {} rows (ratio={:.2}x, util={:.1}%)",
                train_stats.unpacked_rows,
                train_stats.packed_rows,
                train_stats.pack_ratio,
                train_stats.token_utilization * 100.0,
            );
            (Some(pt), Some(pv))
        } else {
            (None, None)
        };
        let train_count = packed_train.as_ref().map(Vec::len).unwrap_or(train_rows.len());
        let token_counts: Vec<usize> = if let Some(ref packed) = packed_train {
            packed
                .iter()
                .map(|row| row.labels.iter().filter(|&&label| label >= 0).count())
                .collect()
        } else {
            train_rows
                .iter()
                .map(|(_, labels)| labels.iter().filter(|&&label| label >= 0).count())
                .collect()
        };
        eprintln!(
            "[qwen35-train] base={base_label} rank={} alpha={alpha} params={lora_count} nf4={use_nf4} pack={} host_emb={use_host_embed} targets={} train={train_count} valid={}",
            args.rank,
            args.pack,
            target_names.join(","),
            valid_rows.len(),
        );

        let eval_valid = |active_model: &Qwen35Model| -> Result<f64> {
            let mut loss_sum = 0.0f64;
            let mut weight_sum = 0usize;
            if let Some(ref packed) = packed_valid {
                for row in packed {
                    let (row_loss, valid_count) = active_model.train_sft_step_packed(
                        &row.inputs,
                        &row.labels,
                        &row.documents,
                        &row.positions,
                        1.0,
                        false,
                    )?;
                    loss_sum += row_loss as f64 * valid_count as f64;
                    weight_sum += valid_count;
                }
            } else {
                for (inputs, labels) in &valid_rows {
                    let (row_loss, valid_count) = active_model.train_sft_step(inputs, labels, 1.0, false)?;
                    loss_sum += row_loss as f64 * valid_count as f64;
                    weight_sum += valid_count;
                }
            }
            Ok(if weight_sum > 0 { loss_sum / weight_sum as f64 } else { 0.0 })
        };

        let initial_loss = eval_valid(&model)?;
        init_valid = initial_loss;
        if start_epoch == 0 {
            best_valid = initial_loss;
        }
        eprintln!("[qwen35-train] init valid_loss={initial_loss:.4}");

        let sft_steps_est =
            qwen35_build_groups(&epoch_order(args.seed, 0, train_count), &token_counts, accumulate, args.target_tokens_per_step).len().max(1)
                * args.epochs.saturating_sub(start_epoch).max(1);
        let mut progress = crate::ui::StepProgress::new("Training", sft_steps_est);
        for epoch in start_epoch..args.epochs {
            let order = epoch_order(args.seed, epoch, train_count);
            let groups = qwen35_build_groups(&order, &token_counts, accumulate, args.target_tokens_per_step);
            let mut epoch_loss_sum = 0.0f64;
            let mut epoch_tokens = 0usize;
            for chunk in groups {
                model.zero_grad()?;
                let group_scale = 1.0f32 / (chunk.len() as f32);
                let mut step_loss = 0.0f64;
                let mut step_tokens = 0usize;
                for row_index in chunk {
                    let (row_loss, valid_count) = if let Some(ref packed) = packed_train {
                        let row = &packed[row_index];
                        model.train_sft_step_packed(
                            &row.inputs,
                            &row.labels,
                            &row.documents,
                            &row.positions,
                            group_scale,
                            true,
                        )?
                    } else {
                        let (ref inputs, ref labels) = train_rows[row_index];
                        model.train_sft_step(inputs, labels, group_scale, true)?
                    };
                    step_loss += row_loss as f64 * valid_count as f64;
                    step_tokens += valid_count;
                }
                if step_tokens > 0 {
                    let schedule = LrSchedule::parse(&args.lr_schedule)?;
                    let lr = rate_at_scheduled(
                        args.lr,
                        args.warmup_steps,
                        args.decay_steps,
                        global_step + 1,
                        schedule,
                        args.min_lr_ratio,
                        args.stable_ratio,
                    );
                    let _ = model.optimizer_step(lr as f32, args.wd as f32, args.max_grad_norm as f32)?;
                    epoch_loss_sum += step_loss;
                    epoch_tokens += step_tokens;
                    total_tokens += step_tokens;
                    final_train_loss = step_loss / step_tokens as f64;
                    last_step_loss = final_train_loss;
                    global_step += 1;
                    let elapsed = started.elapsed().as_secs_f64();
                    let tok_s = if elapsed > 0.0 {
                        total_tokens as f64 / elapsed
                    } else {
                        0.0
                    };
                    progress.update(
                        global_step,
                        &format!(
                            "ep {}/{}  loss {last_step_loss:.4}  {tok_s:.1} tok/s",
                            epoch + 1,
                            args.epochs,
                        ),
                        crate::ui::StatusTone::Active,
                    );
                    if let Some(ref mut worker) = diloco_worker {
                        worker.after_step(&model, global_step)?;
                    }
                    if args.diloco.is_none()
                        && args.checkpoint_every > 0
                        && global_step % args.checkpoint_every == 0
                    {
                        qwen35_save_checkpoint(
                            &args.output,
                            &model,
                            &signature,
                            epoch,
                            global_step,
                            best_valid,
                            total_tokens,
                        )?;
                    }
                    if args.stop_after > 0 && global_step >= args.stop_after {
                        break;
                    }
                }
            }
            let train_loss = if epoch_tokens > 0 {
                epoch_loss_sum / epoch_tokens as f64
            } else {
                0.0
            };
            final_train_loss = train_loss;
            let valid_loss = eval_valid(&model)?;
            let elapsed = started.elapsed().as_secs_f64();
            let tok_s = if elapsed > 0.0 {
                total_tokens as f64 / elapsed
            } else {
                0.0
            };
            let improved = valid_loss < best_valid;
            if improved {
                progress.set_status(crate::ui::StatusTone::Improved);
            }
            progress.log_line(&format!(
                "[qwen35-train] epoch {}/{} step {global_step} train_loss={train_loss:.4} valid_loss={valid_loss:.4} tok/s={tok_s:.1}{}",
                epoch + 1,
                args.epochs,
                if improved { " (best)" } else { "" },
            ));
            if improved {
                best_valid = valid_loss;
                model.save_lora_adapter_with_rslora(
                    &args.output.join("best"),
                    &config,
                    &base_label,
                    args.rank,
                    alpha,
                    &target_names,
                    args.rslora,
                )?;
            }
            crate::ui::append_metric_jsonl(
                &args.output,
                &json!({
                    "kind": "qwen35_sft",
                    "epoch": epoch + 1,
                    "step": global_step,
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    "best_loss": best_valid,
                    "tokens_per_second": tok_s,
                    "ts_ms": crate::ui::unix_timestamp_ms(),
                }),
            );
            if let Some(ref mut logger) = telemetry {
                let _ = logger.log_scalars(
                    global_step as u64,
                    &[
                        ("train/loss", train_loss),
                        ("valid/loss", valid_loss),
                        ("train/lr", args.lr),
                    ],
                );
            }
            if args.diloco.is_none() {
                qwen35_save_checkpoint(
                    &args.output,
                    &model,
                    &signature,
                    epoch + 1,
                    global_step,
                    best_valid,
                    total_tokens,
                )?;
            }
        }
        progress.finish_summary(
            &format!("best valid_loss {best_valid:.4}  steps {global_step}"),
            crate::ui::StatusTone::Improved,
        );
    }

    let diloco_summary = match diloco_worker.as_mut() {
        Some(worker) => Some(worker.flush(&model, global_step)?),
        None => None,
    };
    if !args.output.join("best").join("adapter_model.safetensors").is_file() {
        model.save_lora_adapter_with_rslora(
            &args.output.join("best"),
            &config,
            &base_label,
            args.rank,
            alpha,
            &target_names,
            args.rslora,
        )?;
    }
    let elapsed = started.elapsed().as_secs_f64();
    let mut summary = json!({
        "ok": true,
        "model_type": "qwen3_5",
        "base": base_label,
        "rank": args.rank,
        "alpha": alpha,
        "lora_params": lora_count,
        "lora_targets": target_names,
        "nf4": use_nf4,
        "pack": args.pack,
        "dpo": args.dpo,
        "host_embeddings": use_host_embed,
        "epochs": args.epochs,
        "steps": global_step,
        "total_tokens": total_tokens,
        "seconds": elapsed,
        "tokens_per_second": if elapsed > 0.0 { total_tokens as f64 / elapsed } else { 0.0 },
        "init_valid_loss": init_valid,
        "train_loss": final_train_loss,
        "last_step_loss": last_step_loss,
        "best_loss": best_valid,
        "torch_imported": false,
    });
    if let Some(diloco_value) = diloco_summary {
        summary["diloco"] = diloco_value;
    }
    let summary_text = serde_json::to_string(&summary)?;
    fs::write(args.output.join("summary.json"), &summary_text)?;
    println!("{summary_text}");
    Ok(())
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
    if args.diloco.is_some() {
        if args.resume {
            bail!("--diloco cannot be combined with --resume yet");
        }
        if args.diloco_sync_every == 0 {
            bail!("--diloco-sync-every must be positive");
        }
        if args.diloco_fragments == 0 {
            bail!("--diloco-fragments must be positive");
        }
        if !args.diloco_alpha.is_finite() || args.diloco_alpha <= 0.0 || args.diloco_alpha > 1.0 {
            bail!("--diloco-alpha must lie in (0, 1]");
        }
        if !matches!(args.diloco_quant.as_str(), "bf16" | "fp32") {
            bail!("--diloco-quant must be bf16 or fp32");
        }
    }
    if args.shard_count > 0 && (args.shard_index < 0 || args.shard_index as usize >= args.shard_count) {
        bail!("--shard-index must satisfy 0 <= shard_index < shard_count");
    }
    if args.dpo {
        if args.rank == 0 || args.scratch {
            bail!("--dpo requires a pretrained base and a positive --rank");
        }
        if args.batch != 1 {
            bail!("--dpo requires --batch 1 (use --accumulate-steps for larger groups)");
        }
        if args.pack {
            bail!("--dpo does not support --pack");
        }
        if args.target_tokens_per_step > 0 {
            bail!("--dpo does not support --target-tokens-per-step");
        }
        if !(args.beta > 0.0 && args.beta.is_finite()) {
            bail!("--beta must be finite and positive");
        }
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

    let raw_cfg = read_config_value(&base_path)?;
    if is_qwen35_raw_config(&raw_cfg) {
        return run_train_qwen35(args, &base_path, raw_cfg);
    }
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
            args.dpo,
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
    let head_dim = dims.head_dim;
    if args.flash && !(head_dim == 64 || (args.bf16 && head_dim == 128)) {
        bail!("Flash attention requires head dimension 64 or BF16 with dimension 128");
    }
    let eos = config
        .eos_token_ids
        .first()
        .copied()
        .filter(|_| config.eos_token_ids.iter().all(|&token| token < config.vocab_size))
        .context("Expected one EOS token ID or a non-empty list of EOS token IDs")?;
    let mut tokenizer = crate::gguf::load_tokenizer_from_base(&base_path)?;
    let max_vocab_id = tokenizer.get_vocab(true).into_values().max().unwrap_or(0) as usize;
    if max_vocab_id >= config.vocab_size {
        bail!("Tokenizer emits IDs outside the model vocabulary");
    }
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);

    let resolved_template = detect_chat_template(
        Some(&base_path),
        &config.model_type,
        &tokenizer,
        &args.chat_template,
    )?;
    let used_chat = file_has_messages(&args.train)? || file_has_messages(&args.valid)?;
    if args.pack && matches!(args.backend.as_str(), "cudnn" | "cutlass") {
        bail!("--pack requires the native or auto attention backend");
    }
    let (dpo_train, dpo_valid) = if args.dpo {
        (
            read_dpo_records(&args.train, &tokenizer, eos, args.length, &resolved_template)?,
            read_dpo_records(&args.valid, &tokenizer, eos, args.length, &resolved_template)?,
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let (train_rows, valid_rows) = if args.dpo {
        (Vec::new(), Vec::new())
    } else {
        (
            read_records_with_options(
                &args.train,
                &tokenizer,
                eos,
                args.length,
                &resolved_template,
                args.no_think,
            )?,
            read_records_with_options(
                &args.valid,
                &tokenizer,
                eos,
                args.length,
                &resolved_template,
                args.no_think,
            )?,
        )
    };
    if used_chat {
        let train_count = if args.dpo { dpo_train.len() } else { train_rows.len() };
        let valid_count = if args.dpo { dpo_valid.len() } else { valid_rows.len() };
        eprintln!(
            "[chat] Formatted {train_count} train / {valid_count} valid conversations with template '{resolved_template}' (assistant-only loss masking)."
        );
    }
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
        if !args.dpo && train_rows.len() >= 4 {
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
    let train_len = if args.dpo {
        dpo_train.len()
    } else {
        packed_train
            .as_ref()
            .map(Vec::len)
            .unwrap_or(train_rows.len())
    };

    let weight_source = if args.scratch || crate::gguf::is_gguf_path(&base_path) {
        None
    } else {
        Some(WeightSource::open(&base_path)?)
    };
    let base_hashes = match weight_source {
        Some(ref source) => source.hashes.clone(),
        None if crate::gguf::is_gguf_path(&base_path) => {
            let digest = fingerprints(&[base_path.clone()])?;
            vec![digest[0].clone(), digest[0].clone()]
        }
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
    if args.chat_template != "auto" || used_chat {
        signature_map.insert("chat_template".into(), json!(resolved_template));
    }
    if args.no_think {
        signature_map.insert("no_think".into(), json!(true));
    }
    let mut signature = canonical_json_string(&signature_map)?;
    let checkpoint_path = args.output.join("last.safetensors");
    let mut step = 0usize;
    let mut history: Vec<Value> = Vec::new();
    let mut telemetry = if args.tensorboard_dir.is_some() || args.wandb_project.is_some() {
        crate::telemetry::TelemetryLogger::open(
            args.tensorboard_dir.as_deref(),
            args.wandb_project.as_deref(),
            args.wandb_run.as_deref(),
            &args.output,
        )
        .ok()
    } else {
        None
    };
    let mut progress = EpochProgress {
        position: 0,
        loss_sum: 0.0,
        labelled: 0,
        updates_in_epoch: 0,
    };

    let mut dpo_progress_extra: Option<(usize, f64, f64)> = None;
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
        if !signatures_match(&saved_map, &signature_map) {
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
            let valid_progress = if args.dpo {
                let pairs_seen = parsed.get("pairs").and_then(Value::as_u64).unwrap_or(0) as usize;
                let acc_sum = parsed
                    .get("reward_acc_sum")
                    .and_then(Value::as_f64)
                    .unwrap_or(f64::NAN);
                let margin_sum = parsed
                    .get("margin_sum")
                    .and_then(Value::as_f64)
                    .unwrap_or(f64::NAN);
                dpo_progress_extra = Some((pairs_seen, acc_sum, margin_sum));
                position > 0
                    && position < train_len
                    && position % group_rows == 0
                    && completed + position / group_rows == step
                    && pairs_seen == position
                    && loss_sum.is_finite()
                    && acc_sum.is_finite()
                    && margin_sum.is_finite()
            } else if args.target_tokens_per_step > 0 {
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
        if args.output.exists() && !args.overwrite {
            bail!(
                "Output directory already exists: {} (pass --resume or --overwrite)",
                args.output.display()
            );
        }
        fs::create_dir_all(&args.output)?;
    }

    let decoder_options = DecoderOptions {
        rank: args.rank,
        alpha: if args.rank > 0 { Some(alpha) } else { None },
        rslora: args.rslora,
        targets: if args.rank > 0 { Some(&targets) } else { None },
        base: if args.scratch {
            None
        } else {
            Some(base_path.as_path())
        },
        lr: args.lr as f32,
        wd: args.wd as f32,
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
        quantize_lm_head: false,
        kv_cache_quant: "bf16",
        optim_mode: &args.optim,
        lib_override: args.lib_override.as_deref(),
    };
    let mut decoder = Decoder::new(
        &config,
        args.batch,
        args.length,
        decoder_options,
        weight_source.as_ref(),
    )?;
    if !args.qat.eq_ignore_ascii_case("none") {
        let qat_code = match args.qat.to_ascii_lowercase().as_str() {
            "int4" => 1,
            "fp8" => 2,
            other => bail!("Unsupported --qat mode `{other}` (expected none, int4, or fp8)"),
        };
        decoder.set_qat_mode(qat_code)?;
    }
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
    let mut diloco_worker: Option<DilocoWorker> = None;
    let mut shard_index: usize = if args.shard_index >= 0 {
        args.shard_index as usize
    } else {
        0
    };
    let mut shard_count: usize = if args.shard_count > 0 {
        args.shard_count
    } else {
        1
    };
    if let Some(ref url) = args.diloco {
        let mut worker = DilocoWorker::new(
            url,
            args.diloco_sync_every,
            args.diloco_fragments,
            args.diloco_alpha,
            &args.diloco_quant,
            !args.diloco_no_overlap,
            resolve_token(args.diloco_token.as_deref()),
        )?;
        let mut dims_vec = dims.as_array().to_vec();
        if dims.q_dim() != dims.hidden {
            dims_vec.push(dims.head_dim);
        }
        let fingerprint = model_fingerprint(&dims_vec, &targets, alpha);
        let (auto_shard_index, auto_shard_count) = worker.register(&decoder, &fingerprint)?;
        if args.shard_count == 0 {
            shard_count = auto_shard_count;
            shard_index = if args.shard_index < 0 {
                auto_shard_index
            } else {
                (args.shard_index as usize) % shard_count
            };
        }
        if train_len < shard_count {
            bail!("Training dataset ({train_len} rows) is smaller than shard_count ({shard_count})");
        }
        eprintln!(
            "[diloco] Connected worker {} to {url}: shard {shard_index}/{shard_count}, fragments={}, sync_every={}, quant={}, overlap={}.",
            worker.worker_id(),
            worker.fragments(),
            args.diloco_sync_every,
            args.diloco_quant,
            if !args.diloco_no_overlap { "on" } else { "off" },
        );
        diloco_worker = Some(worker);
    }
    if args.dpo {
        let ref_started = Instant::now();
        let train_refs = compute_dpo_references(&decoder, &dpo_train, args.length)?;
        let valid_refs = compute_dpo_references(&decoder, &dpo_valid, args.length)?;
        eprintln!(
            "[dpo] Computed reference log-probs for {} train / {} valid pairs in {:.2}s (0 extra base VRAM).",
            dpo_train.len(),
            dpo_valid.len(),
            ref_started.elapsed().as_secs_f64(),
        );
        let (init_loss, init_acc, init_margin) =
            evaluate_dpo(&decoder, &dpo_valid, &valid_refs, args.length, args.beta)?;
        println!(
            "{}",
            json!({
                "step": step,
                "trainable": decoder.trainable_count,
                "initial_valid_loss": init_loss,
                "initial_valid_reward_acc": init_acc,
                "initial_valid_margin": init_margin,
            })
        );
        let mut best_loss = history
            .iter()
            .filter_map(|row| row.get("valid_loss").and_then(Value::as_f64))
            .fold(f64::INFINITY, f64::min);
        let base_label = args.base_id.clone().unwrap_or_else(|| {
            base_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        });
        let (mut dpo_pos, mut dpo_loss_sum, mut dpo_pairs, mut dpo_acc_sum, mut dpo_margin_sum) =
            if let Some((pairs_seen, acc_sum, margin_sum)) = dpo_progress_extra {
                (progress.position, progress.loss_sum, pairs_seen, acc_sum, margin_sum)
            } else {
                (0usize, 0.0f64, 0usize, 0.0f64, 0.0f64)
            };
        let dpo_steps_est = ((dpo_train.len() / shard_count.max(1)).max(1) + args.accumulate_steps - 1)
            / args.accumulate_steps
            * args.epochs.saturating_sub(history.len()).max(1);
        let mut progress = crate::ui::StepProgress::new("DPO", dpo_steps_est);
        let mut ui_step = 0usize;
        for epoch_index in (history.len() + 1)..=args.epochs {
            let mut order = epoch_order(args.seed, epoch_index, dpo_train.len());
            if shard_count > 1 {
                order = order
                    .into_iter()
                    .skip(shard_index)
                    .step_by(shard_count)
                    .collect();
            }
            while dpo_pos < order.len() {
                let end = (dpo_pos + args.accumulate_steps).min(order.len());
                let slice = &order[dpo_pos..end];
                let group_pairs: Vec<DpoPair> = slice
                    .iter()
                    .map(|&pair_index| pad_dpo_pair(&dpo_train[pair_index], args.length))
                    .collect();
                let group_refs: Vec<(f64, f64)> =
                    slice.iter().map(|&pair_index| train_refs[pair_index]).collect();
                let schedule = LrSchedule::parse(&args.lr_schedule)?;
            let rate = rate_at_scheduled(
                args.lr,
                args.warmup_steps,
                args.decay_steps,
                decoder.step + 1,
                schedule,
                args.min_lr_ratio,
                args.stable_ratio,
            );
                let stats = decoder.update_dpo_group(
                    &group_pairs,
                    &group_refs,
                    args.beta as f32,
                    Some(rate as f32),
                    args.max_grad_norm as f32,
                )?;
                ui_step += 1;
                progress.update(
                    ui_step,
                    &format!(
                        "ep {epoch_index}/{}  loss {:.4}  acc {:.0}%",
                        args.epochs,
                        stats.loss,
                        stats.accuracy * 100.0
                    ),
                    crate::ui::StatusTone::Active,
                );
                if let Some(ref mut worker) = diloco_worker {
                    worker.after_step(&decoder, decoder.step)?;
                }
                let group_size = slice.len();
                dpo_pairs += group_size;
                dpo_loss_sum += stats.loss * (group_size as f64);
                dpo_acc_sum += stats.accuracy * (group_size as f64);
                dpo_margin_sum += stats.margin * (group_size as f64);
                dpo_pos = end;
                if dpo_pos < order.len() {
                    let stopping = args.stop_after > 0 && decoder.step == args.stop_after;
                    if stopping || (args.checkpoint_every > 0 && decoder.step % args.checkpoint_every == 0) {
                        let current_progress = json!({
                            "position": dpo_pos,
                            "loss_sum": dpo_loss_sum,
                            "pairs": dpo_pairs,
                            "reward_acc_sum": dpo_acc_sum,
                            "margin_sum": dpo_margin_sum,
                        });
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
                                "epoch_rows": dpo_pos,
                                "pairs": dpo_pairs,
                                "lr": rate,
                                "grad_norm": stats.grad_norm,
                                "reward_acc": stats.accuracy,
                                "margin": stats.margin,
                                "stopped": stopping,
                            })
                        );
                    }
                    if stopping {
                        return Ok(());
                    }
                }
            }
            let train_loss = dpo_loss_sum / (dpo_pairs as f64);
            let train_acc = dpo_acc_sum / (dpo_pairs as f64);
            let train_margin = dpo_margin_sum / (dpo_pairs as f64);
            let diloco_summary = match diloco_worker.as_mut() {
                Some(worker) => Some(worker.flush(&decoder, decoder.step)?),
                None => None,
            };
            dpo_pos = 0;
            dpo_loss_sum = 0.0;
            dpo_pairs = 0;
            dpo_acc_sum = 0.0;
            dpo_margin_sum = 0.0;
            let (valid_loss, valid_acc, valid_margin) =
                evaluate_dpo(&decoder, &dpo_valid, &valid_refs, args.length, args.beta)?;
            if valid_loss < best_loss {
                let best_dir = args.output.join("best");
                decoder.export(&best_dir, &config, &base_label)?;
                best_loss = valid_loss;
            }
            let mut row = json!({
                "epoch": epoch_index,
                "step": decoder.step,
                "dpo": true,
                "beta": args.beta,
                "train_loss": train_loss,
                "train_reward_acc": train_acc,
                "train_margin": train_margin,
                "valid_loss": valid_loss,
                "valid_reward_acc": valid_acc,
                "valid_margin": valid_margin,
                "best_loss": best_loss,
            });
            if let Some(object) = row.as_object_mut() {
                if signature_map.contains_key("accumulate_steps") {
                    let row_schedule = LrSchedule::parse(&args.lr_schedule)?;
                    object.insert(
                        "lr".into(),
                        json!(rate_at_scheduled(
                            args.lr,
                            args.warmup_steps,
                            args.decay_steps,
                            decoder.step,
                            row_schedule,
                            args.min_lr_ratio,
                            args.stable_ratio,
                        )),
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
                if effective_ckpt > 0 && effective_ckpt < depth {
                    object.insert("checkpoint_layers".into(), json!(effective_ckpt));
                }
                if let Some(summary) = diloco_summary {
                    object.insert("diloco".into(), summary);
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
            let metrics_tmp = args.output.join("metrics.tmp");
            fs::write(&metrics_tmp, serde_json::to_string_pretty(&history)?)?;
            fs::rename(&metrics_tmp, args.output.join("metrics.json"))?;
            if let Some(ref mut logger) = telemetry {
                let mut scalars = Vec::new();
                if let Some(loss_val) = row.get("train_loss").and_then(Value::as_f64) {
                    scalars.push(("train/loss", loss_val));
                }
                if let Some(valid_val) = row.get("valid_loss").and_then(Value::as_f64) {
                    scalars.push(("valid/loss", valid_val));
                }
                scalars.push(("train/lr", args.lr));
                let _ = logger.log_scalars(decoder.step as u64, &scalars);
            }
            println!("{}", serde_json::to_string(&row)?);
            if args.stop_after > 0 && decoder.step == args.stop_after {
                progress.finish_summary(
                    &format!("stopped at step {}", decoder.step),
                    crate::ui::StatusTone::Warning,
                );
                return Ok(());
            }
        }
        progress.finish_summary(
            &format!("best valid_loss {best_loss:.4}  steps {}", decoder.step),
            crate::ui::StatusTone::Improved,
        );
        return Ok(());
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

    let mut sft_progress = crate::ui::StepProgress::new(
        "Training",
        args.epochs.saturating_sub(history.len()).max(1),
    );
    for epoch_index in (history.len() + 1)..=args.epochs {
        let mut order = epoch_order(args.seed, epoch_index, train_len);
        if shard_count > 1 {
            order = order
                .into_iter()
                .skip(shard_index)
                .step_by(shard_count)
                .collect();
        }
        let epoch_total = order.len();

        let mut position = progress.position;
        let mut loss_sum = progress.loss_sum;
        let mut labelled = progress.labelled;
        let mut updates_in_epoch = progress.updates_in_epoch;
        let mut stopped_early = false;

        while position < order.len() {
            let schedule = LrSchedule::parse(&args.lr_schedule)?;
            let rate = rate_at_scheduled(
                args.lr,
                args.warmup_steps,
                args.decay_steps,
                decoder.step + 1,
                schedule,
                args.min_lr_ratio,
                args.stable_ratio,
            );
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
                    decoder.update_packed(&group, Some(rate as f32), args.max_grad_norm as f32)?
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
                    decoder.update(&group, Some(rate as f32), args.max_grad_norm as f32)?
                };
                (step_loss, group.len())
            };
            if let Some(ref mut worker) = diloco_worker {
                worker.after_step(&decoder, decoder.step)?;
            }
            updates_in_epoch += 1;
            labelled += group_supervised;
            loss_sum += (group_supervised as f64) * loss;
            position = (position + group_count * args.batch).min(epoch_total);
            if position < epoch_total {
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
        let diloco_summary = match diloco_worker.as_mut() {
            Some(worker) => Some(worker.flush(&decoder, decoder.step)?),
            None => None,
        };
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
        let improved = valid_loss < best_loss;
        if improved {
            let best_dir = args.output.join("best");
            decoder.export(&best_dir, &config, &base_label)?;
            if args.rank == 0 {
                if crate::gguf::is_gguf_path(&base_path) {
                    let gguf_file = crate::gguf::GgufFile::open(&base_path)?;
                    let tok_json = crate::gguf::synthesize_tokenizer_json(&gguf_file)?;
                    fs::write(best_dir.join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;
                } else {
                    fs::copy(base_path.join("tokenizer.json"), best_dir.join("tokenizer.json"))?;
                }
            }
            best_loss = valid_loss;
        }
        sft_progress.update(
            epoch_index,
            &format!("ep {epoch_index}/{}  val {valid_loss:.4}", args.epochs),
            if improved {
                crate::ui::StatusTone::Improved
            } else {
                crate::ui::StatusTone::Active
            },
        );
        let mut row = json!({
            "epoch": epoch_index,
            "step": decoder.step,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "best_loss": best_loss,
        });
        if let Some(object) = row.as_object_mut() {
            if signature_map.contains_key("accumulate_steps") {
                let row_schedule = LrSchedule::parse(&args.lr_schedule)?;
                object.insert(
                    "lr".into(),
                    json!(rate_at_scheduled(
                        args.lr,
                        args.warmup_steps,
                        args.decay_steps,
                        decoder.step,
                        row_schedule,
                        args.min_lr_ratio,
                        args.stable_ratio,
                    )),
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
                let row_schedule = LrSchedule::parse(&args.lr_schedule)?;
                object.insert(
                    "lr".into(),
                    json!(rate_at_scheduled(
                        args.lr,
                        args.warmup_steps,
                        args.decay_steps,
                        decoder.step,
                        row_schedule,
                        args.min_lr_ratio,
                        args.stable_ratio,
                    )),
                );
                object.insert("grad_norm".into(), json!(decoder.last_grad_norm));
            }
            if let Some(summary) = diloco_summary {
                object.insert("diloco".into(), summary);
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
        if let Some(ref mut logger) = telemetry {
            let mut scalars = Vec::new();
            if let Some(loss_val) = row.get("loss").and_then(Value::as_f64) {
                scalars.push(("train/loss", loss_val));
            }
            if let Some(valid_val) = row.get("valid_loss").and_then(Value::as_f64) {
                scalars.push(("valid/loss", valid_val));
            }
            scalars.push(("train/lr", args.lr));
            let _ = logger.log_scalars(decoder.step as u64, &scalars);
        }
        println!("{}", row);
        if args.stop_after > 0 && decoder.step == args.stop_after {
            sft_progress.finish_summary(
                &format!("stopped at step {}", decoder.step),
                crate::ui::StatusTone::Warning,
            );
            return Ok(());
        }
    }
    sft_progress.finish_summary(
        &format!("best valid_loss {best_loss:.4}  steps {}", decoder.step),
        crate::ui::StatusTone::Improved,
    );
    let last_row_loss = history
        .last()
        .and_then(|entry| entry.get("train_loss"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let summary = json!({
        "ok": true,
        "model_type": config.model_type,
        "base": base_label,
        "rank": args.rank,
        "alpha": alpha,
        "nf4": args.nf4,
        "pack": args.pack,
        "dpo": false,
        "epochs": args.epochs,
        "steps": decoder.step,
        "train_loss": last_row_loss,
        "best_loss": best_loss,
        "torch_imported": false,
    });
    let _ = fs::write(args.output.join("summary.json"), serde_json::to_string(&summary)?);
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

        let cos_mid = rate_at_scheduled(1e-3, 2, 10, 7, LrSchedule::Cosine, 0.1, 0.7);
        assert!((cos_mid - 5.5e-4).abs() < 1e-7);
        let cos_end = rate_at_scheduled(1e-3, 2, 10, 12, LrSchedule::Cosine, 0.1, 0.7);
        assert!((cos_end - 1e-4).abs() < 1e-7);

        let wsd_plateau = rate_at_scheduled(1e-3, 2, 10, 8, LrSchedule::Wsd, 0.1, 0.7);
        assert!((wsd_plateau - 1e-3).abs() < 1e-7);
        let wsd_mid = rate_at_scheduled(1e-3, 2, 10, 11, LrSchedule::Wsd, 0.1, 0.7);
        assert!(wsd_mid < 1e-3 && wsd_mid > 1e-4);
        assert!(rate_at_scheduled(1e-3, 4, 10, 1, LrSchedule::Linear, 0.1, 0.7) > 0.0);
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

    #[test]
    fn dpo_records_masks_prompt_and_rejects_oversized() {
        let dir = std::env::temp_dir().join(format!("swage-dpo-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, Value> = (0..16)
            .map(|i| (format!("w{i}"), json!(i)))
            .collect();
        fs::write(
            &tok_path,
            serde_json::to_string(&json!({
                "version": "1.0",
                "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "w0" },
                "pre_tokenizer": { "type": "Whitespace" }
            }))
            .unwrap(),
        )
        .unwrap();
        let data_path = dir.join("pairs.jsonl");
        fs::write(
            &data_path,
            "{\"prompt\":\"w1 w2\",\"chosen\":\" w3 w4\",\"rejected\":\" w5 w6\"}\n",
        )
        .unwrap();
        let tokenizer = Tokenizer::from_file(&tok_path).unwrap();
        let pairs = read_dpo_records(&data_path, &tokenizer, 2, 16, "plain").unwrap();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].0 .1[0], -100);
        assert_eq!(pairs[0].1 .1[0], -100);
        assert!(pairs[0].0 .1[1..].iter().all(|&label| label != -100));
        let err = read_dpo_records(&data_path, &tokenizer, 2, 3, "plain").unwrap_err();
        assert!(err.to_string().contains("--length 4"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn epoch_order_matches_known_vectors() {
        assert_eq!(epoch_order(42, 1, 10), vec![2, 3, 9, 7, 5, 8, 6, 4, 0, 1]);
        assert_eq!(epoch_order(42, 2, 10), vec![0, 8, 1, 6, 4, 3, 5, 9, 2, 7]);
        assert!(epoch_order(42, 1, 0).is_empty());
        assert_eq!(epoch_order(42, 1, 1), vec![0]);
    }

    #[test]
    fn signatures_match_accepts_legacy_f32_rounding() {
        let mut expected = BTreeMap::new();
        expected.insert("lr".into(), json!(0.01_f64));
        expected.insert("wd".into(), json!(0.01_f64));
        expected.insert("beta".into(), json!(0.1_f64));
        expected.insert("rank".into(), json!(4));

        let mut legacy = expected.clone();
        legacy.insert("lr".into(), json!(f64::from(0.01_f32)));
        legacy.insert("wd".into(), json!(f64::from(0.01_f32)));
        legacy.insert("beta".into(), json!(f64::from(0.1_f32)));
        assert!(signatures_match(&legacy, &expected));

        let mut changed_lr = expected.clone();
        changed_lr.insert("lr".into(), json!(0.02_f64));
        assert!(!signatures_match(&changed_lr, &expected));

        let mut changed_beta = expected.clone();
        changed_beta.insert("beta".into(), json!(0.2_f64));
        assert!(!signatures_match(&changed_beta, &expected));
    }
}
