//! Native DFlash LoRA draft co-adaptation (`swage train-draft`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use crate::chat_template::{detect_chat_template, encode_chat_sft_with_options};
use crate::config::{parse_dflash_config, read_config};
use crate::decoder::{
    resolve_dflash_lora_targets, DFlashModel, Decoder, DecoderOptions,
};
use crate::generate::load_adapter_metadata;
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;
use crate::train::{epoch_order, rate_at};

pub struct TrainDraftArgs {
    pub base: String,
    pub draft_model: String,
    pub train: PathBuf,
    pub valid: PathBuf,
    pub output: PathBuf,
    pub adapter: Option<PathBuf>,
    pub rank: usize,
    pub alpha: Option<f64>,
    pub targets: String,
    pub epochs: usize,
    pub length: usize,
    pub block_size: usize,
    pub num_anchors: usize,
    pub gamma: f64,
    pub accumulate_steps: usize,
    pub lr: f64,
    pub wd: f64,
    pub max_grad_norm: f64,
    pub warmup_steps: usize,
    pub decay_steps: usize,
    pub seed: u64,
    pub no_think: bool,
    pub chat_template: String,
    pub nf4: bool,
    pub quantize_lm_head: bool,
    pub cache_dir: Option<PathBuf>,
    pub revision: Option<String>,
    pub backend: String,
    pub lib_override: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct DraftRecord {
    tokens: Vec<i32>,
    supervised: Vec<bool>,
}

fn read_draft_records(
    path: &Path,
    tokenizer: &Tokenizer,
    eos: usize,
    length: usize,
    template_name: &str,
    no_think: bool,
) -> Result<Vec<DraftRecord>> {
    let raw_content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read dataset {}", path.display()))?;
    let content = raw_content.strip_prefix('\u{feff}').unwrap_or(&raw_content);
    let mut records = Vec::new();
    for (line_offset, raw_line) in content.lines().enumerate() {
        let line_number = line_offset + 1;
        if raw_line.trim().is_empty() {
            continue;
        }
        let parsed: Value = serde_json::from_str(raw_line)
            .with_context(|| format!("Invalid JSON at {}:{line_number}", path.display()))?;
        let Some(object) = parsed.as_object() else {
            bail!("Expected JSON object at {}:{line_number}", path.display());
        };
        let (inputs, labels) = if object.len() == 1 && object.contains_key("messages") {
            encode_chat_sft_with_options(
                &object["messages"],
                tokenizer,
                eos,
                template_name,
                length,
                line_number,
                no_think,
            )?
        } else if object.len() == 1 && object.contains_key("text") {
            let text = object["text"]
                .as_str()
                .with_context(|| format!("Expected string text at line {line_number}"))?;
            let encoded = tokenizer
                .encode(text, false)
                .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?;
            let mut ids: Vec<i32> = encoded.get_ids().iter().map(|id| *id as i32).collect();
            if ids.len() < 2 {
                bail!("Text too short at line {line_number}");
            }
            ids.push(eos as i32);
            let max_end = ids.len().min(length + 1);
            let inputs = ids[..max_end - 1].to_vec();
            let labels = ids[1..max_end].to_vec();
            (inputs, labels)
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
                bail!("Empty prompt or completion at line {line_number}");
            }
            let prefix = prompt_ids.len() - 1;
            let mut combined = prompt_ids;
            combined.extend(answer_ids);
            combined.push(eos as i32);
            let max_end = combined.len().min(length + 1);
            let inputs = combined[..max_end - 1].to_vec();
            let mut labels = combined[1..max_end].to_vec();
            let mask_count = prefix.min(labels.len());
            for label in labels.iter_mut().take(mask_count) {
                *label = -100;
            }
            (inputs, labels)
        } else {
            bail!(
                "Expected messages, text, or prompt/completion at {}:{line_number}",
                path.display()
            );
        };
        if inputs.len() < 2 {
            continue;
        }
        let mut tokens = Vec::with_capacity(inputs.len() + 1);
        let mut supervised = Vec::with_capacity(inputs.len() + 1);
        tokens.push(inputs[0]);
        supervised.push(false);
        for index in 0..inputs.len() {
            let next_token = if labels[index] != -100 {
                labels[index]
            } else if index + 1 < inputs.len() {
                inputs[index + 1]
            } else {
                eos as i32
            };
            tokens.push(next_token);
            supervised.push(labels[index] != -100);
        }
        records.push(DraftRecord { tokens, supervised });
    }
    if records.is_empty() {
        bail!("Empty draft training dataset {}", path.display());
    }
    Ok(records)
}

struct BlockBatch {
    anchors: Vec<i32>,
    block_ids: Vec<i32>,
    labels: Vec<i32>,
    weights: Vec<f32>,
}

fn eligible_anchors(record: &DraftRecord, block_size: usize) -> Vec<usize> {
    let seq_len = record.tokens.len();
    if seq_len < 3 {
        return Vec::new();
    }
    let mut result = Vec::new();
    for anchor in 1..seq_len - 1 {
        let end = (anchor + block_size).min(seq_len);
        let has_supervised = (anchor + 1..end).any(|pos| record.supervised[pos]);
        if has_supervised {
            result.push(anchor);
        }
    }
    result
}

fn build_block_batch(
    record: &DraftRecord,
    block_size: usize,
    max_anchors: usize,
    mask_token_id: i32,
    gamma: f64,
    seed: u64,
    epoch: usize,
    row_index: usize,
) -> Option<BlockBatch> {
    let candidates = eligible_anchors(record, block_size);
    if candidates.is_empty() {
        return None;
    }
    let mut chosen = if candidates.len() <= max_anchors {
        candidates
    } else {
        let order = epoch_order(seed ^ (row_index as u64).wrapping_mul(0x517C_C1B7_2722_0A95), epoch, candidates.len());
        let mut selected: Vec<usize> = order[..max_anchors]
            .iter()
            .map(|&candidate_index| candidates[candidate_index])
            .collect();
        selected.sort_unstable();
        selected
    };
    if chosen.is_empty() {
        return None;
    }
    chosen.truncate(max_anchors);
    let num_anchors = chosen.len();
    let total = num_anchors * block_size;
    let mut anchors = Vec::with_capacity(num_anchors);
    let mut block_ids = vec![mask_token_id; total];
    let mut labels = vec![-100i32; total];
    let mut weights = vec![0.0f32; total];
    for (anchor_idx, &anchor_pos) in chosen.iter().enumerate() {
        anchors.push(anchor_pos as i32);
        let base = anchor_idx * block_size;
        block_ids[base] = record.tokens[anchor_pos];
        for slot in 1..block_size {
            let target_pos = anchor_pos + slot;
            if target_pos < record.tokens.len() && record.supervised[target_pos] {
                labels[base + slot] = record.tokens[target_pos];
                let slot_weight = (-(slot as f64 - 1.0) / gamma).exp() as f32;
                weights[base + slot] = slot_weight;
            }
        }
    }
    Some(BlockBatch {
        anchors,
        block_ids,
        labels,
        weights,
    })
}

fn expected_accept_length(slot_correct: &[i64], slot_total: &[i64]) -> (f64, Vec<f64>) {
    let mut accs = Vec::with_capacity(slot_correct.len());
    let mut surv = 1.0f64;
    let mut expected = 0.0f64;
    for (&correct, &total) in slot_correct.iter().zip(slot_total.iter()) {
        let rate = if total > 0 {
            correct as f64 / total as f64
        } else {
            0.0
        };
        accs.push(rate);
        surv *= rate;
        expected += surv;
    }
    (expected, accs)
}

#[derive(Debug, Clone)]
struct EvalStats {
    loss: f64,
    expected_accept: f64,
    slot_acc: Vec<f64>,
    rows: usize,
}

fn evaluate_draft(
    target: &Decoder,
    dflash: &DFlashModel,
    records: &[DraftRecord],
    block_size: usize,
    num_anchors: usize,
    gamma: f64,
    seed: u64,
) -> Result<EvalStats> {
    let mut loss_sum = 0.0f64;
    let mut rows = 0usize;
    let mut slot_correct = vec![0i64; block_size - 1];
    let mut slot_total = vec![0i64; block_size - 1];
    for (row_index, record) in records.iter().enumerate() {
        let Some(batch) = build_block_batch(
            record,
            block_size,
            num_anchors,
            dflash.mask_token_id,
            gamma,
            seed,
            0,
            row_index,
        ) else {
            continue;
        };
        let ctx_len = record.tokens.len() - 1;
        let _ = target.prefill(&record.tokens[..ctx_len])?;
        let (loss, correct, total) = dflash.train_step(
            target,
            ctx_len,
            &batch.anchors,
            &batch.block_ids,
            &batch.labels,
            &batch.weights,
            block_size,
            0.0,
            false,
        )?;
        loss_sum += loss as f64;
        rows += 1;
        for slot in 0..block_size - 1 {
            slot_correct[slot] += correct[slot] as i64;
            slot_total[slot] += total[slot] as i64;
        }
    }
    if rows == 0 {
        bail!("Validation set has no eligible DFlash anchors");
    }
    let (expected_accept, slot_acc) = expected_accept_length(&slot_correct, &slot_total);
    Ok(EvalStats {
        loss: loss_sum / rows as f64,
        expected_accept,
        slot_acc,
        rows,
    })
}

pub fn run_train_draft(args: TrainDraftArgs) -> Result<()> {
    if args.rank == 0 || args.rank > 256 {
        bail!("--rank must lie in 1..=256");
    }
    if !(2..=16).contains(&args.block_size) {
        bail!("--block-size must lie in 2..=16");
    }
    if args.num_anchors == 0 || args.num_anchors > 256 {
        bail!("--num-anchors must lie in 1..=256");
    }
    if args.accumulate_steps == 0 || args.epochs == 0 {
        bail!("--accumulate-steps and --epochs must be positive");
    }
    if !args.gamma.is_finite() || args.gamma <= 0.0 {
        bail!("--gamma must be finite and positive");
    }
    if !args.lr.is_finite() || args.lr <= 0.0 || !args.wd.is_finite() || args.wd < 0.0 {
        bail!("--lr must be positive and --wd nonnegative");
    }
    let alpha = args.alpha.unwrap_or((args.rank * 2) as f64);
    if !alpha.is_finite() || alpha <= 0.0 {
        bail!("--alpha must be finite and positive");
    }
    let draft_targets = resolve_dflash_lora_targets(Some(&args.targets))?;

    let (resolved_base, _, _) = resolve_model(
        &args.base,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    let (resolved_draft, _, _) = resolve_model(
        &args.draft_model,
        None,
        args.cache_dir.as_deref(),
        None,
    )?;
    let config = read_config(&resolved_base)?;
    let draft_config = read_config(&resolved_draft)?;
    if draft_config.vocab_size != config.vocab_size {
        bail!(
            "Draft vocab_size ({}) does not match target vocab_size ({})",
            draft_config.vocab_size,
            config.vocab_size
        );
    }
    let dflash_cfg = parse_dflash_config(&draft_config, &config)?
        .context("draft_model must be a DFlashDraftModel checkpoint")?;

    let mut tokenizer = Tokenizer::from_file(resolved_base.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("Failed to load tokenizer.json: {err}"))?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let template_name = detect_chat_template(
        Some(&resolved_base),
        config.raw["model_type"].as_str().unwrap_or("llama"),
        &tokenizer,
        &args.chat_template,
    )?;
    let primary_eos = config.eos_token_id.unwrap_or(0);

    let train_records = read_draft_records(
        &args.train,
        &tokenizer,
        primary_eos,
        args.length,
        &template_name,
        args.no_think,
    )?;
    let valid_records = read_draft_records(
        &args.valid,
        &tokenizer,
        primary_eos,
        args.length,
        &template_name,
        args.no_think,
    )?;
    let max_seq_len = train_records
        .iter()
        .chain(valid_records.iter())
        .map(|rec| rec.tokens.len())
        .max()
        .unwrap_or(32);
    let max_ctx = config
        .max_position_embeddings
        .min(draft_config.max_position_embeddings);
    let total_length = max_seq_len.max(64).min(max_ctx);

    let (adapter_weights, mut target_rank, mut target_alpha, mut target_modules) =
        match args.adapter {
            Some(ref path) => {
                let (weights, adapter_rank, adapter_alpha, adapter_targets) =
                    load_adapter_metadata(path)?;
                (
                    Some(weights),
                    adapter_rank,
                    Some(adapter_alpha),
                    Some(adapter_targets),
                )
            }
            None => (None, 0usize, None, None),
        };
    let nf4 = args.nf4;
    if nf4 && target_rank == 0 {
        target_rank = 1;
        target_alpha = Some(1.0);
        target_modules = Some(vec!["q_proj".into()]);
    }
    let dummy_lora = args.adapter.is_none() && target_rank > 0;
    let mut host_embeddings = false;
    let mut stream_embeddings = false;
    let mut host_layers = 0usize;
    let mut async_checkpoints = false;
    let mut activation_storage = if nf4 { "bf16" } else { "gpu" };
    if nf4 {
        let target_arg = target_modules.as_ref().map(|list| list.join(","));
        let plan_info = auto_fit(
            &config,
            1,
            total_length,
            target_rank,
            target_arg.as_deref(),
            1,
            false,
            512,
            None,
            None,
            args.lib_override.as_deref(),
        )?;
        if plan_info.fits {
            let rec = &plan_info.recommended;
            if rec.host_checkpoints {
                activation_storage = "bf16-host";
            }
            host_embeddings = rec.host_embeddings;
            stream_embeddings = rec.stream_embeddings;
            host_layers = rec.host_layers;
            async_checkpoints = rec.async_checkpoints;
        }
    }

    let started = Instant::now();
    let target = Decoder::new(
        &config,
        1,
        total_length,
        DecoderOptions {
            rank: target_rank,
            alpha: target_alpha,
            targets: target_modules.as_deref(),
            base: Some(&resolved_base),
            adapter: adapter_weights.as_deref(),
            bf16: nf4,
            flash: nf4,
            nf4,
            checkpoint_blocks: nf4,
            activation_storage,
            host_embeddings,
            stream_embeddings,
            host_layers,
            async_checkpoints,
            backend: &args.backend,
            graph: false,
            quantize_lm_head: nf4 && args.quantize_lm_head,
            lib_override: args.lib_override.as_deref(),
            ..Default::default()
        },
        None,
    )?;
    if dummy_lora {
        target.set_lora_enabled(false)?;
    }

    let use_draft_nf4 = nf4 && std::env::var("SWAGE_DFLASH_BF16").as_deref() != Ok("1");
    let mut dflash = DFlashModel::load(
        &target,
        &resolved_draft,
        &draft_config,
        &dflash_cfg,
        total_length,
        use_draft_nf4,
    )?;
    dflash.init_lora(&target, args.rank, alpha as f32, &draft_targets, args.seed)?;

    let trainable_count = dflash.lora_count();
    let vram_after_init = target.library.gpu_memory_bytes();
    let baseline = evaluate_draft(
        &target,
        &dflash,
        &valid_records,
        args.block_size,
        args.num_anchors,
        args.gamma,
        args.seed,
    )?;
    eprintln!(
        "{}",
        json!({
            "event": "baseline",
            "valid_loss": baseline.loss,
            "expected_accept": baseline.expected_accept,
            "slot_acc": baseline.slot_acc,
            "valid_rows": baseline.rows,
            "trainable_params": trainable_count,
            "block_size": args.block_size,
            "num_anchors": args.num_anchors,
            "rank": args.rank,
            "targets": draft_targets,
            "draft_nf4": use_draft_nf4,
        })
    );

    let mut best_loss = baseline.loss;
    let mut best_expected_accept = baseline.expected_accept;
    let mut best_weights = dflash.read_lora_all(&target)?;
    let mut global_step = 0usize;
    let mut min_free_bytes = vram_after_init.map(|(free, _)| free).unwrap_or(0);
    let total_vram_bytes = vram_after_init.map(|(_, total)| total).unwrap_or(0);
    let mut history: Vec<Value> = Vec::new();
    let total_steps_est =
        ((train_records.len() + args.accumulate_steps - 1) / args.accumulate_steps) * args.epochs;
    let decay_steps = if args.decay_steps > 0 {
        args.decay_steps
    } else {
        total_steps_est
    };
    let mut progress = crate::ui::StepProgress::new("Draft LoRA", total_steps_est);

    for epoch in 0..args.epochs {
        let epoch_started = Instant::now();
        let order = epoch_order(args.seed, epoch, train_records.len());
        let mut train_loss_sum = 0.0f64;
        let mut train_rows = 0usize;
        let mut accum_count = 0usize;
        let mut train_slot_correct = vec![0i64; args.block_size - 1];
        let mut train_slot_total = vec![0i64; args.block_size - 1];
        dflash.zero_grad(&target)?;

        for (step_idx, &row_index) in order.iter().enumerate() {
            let record = &train_records[row_index];
            let Some(batch) = build_block_batch(
                record,
                args.block_size,
                args.num_anchors,
                dflash.mask_token_id,
                args.gamma,
                args.seed,
                epoch + 1,
                row_index,
            ) else {
                continue;
            };
            let ctx_len = record.tokens.len() - 1;
            let _ = target.prefill(&record.tokens[..ctx_len])?;
            let remaining = order.len() - step_idx;
            let group_size = if accum_count == 0 {
                remaining.min(args.accumulate_steps)
            } else {
                args.accumulate_steps
            };
            let grad_scale = 1.0f32 / group_size as f32;
            let (loss, correct, total) = dflash.train_step(
                &target,
                ctx_len,
                &batch.anchors,
                &batch.block_ids,
                &batch.labels,
                &batch.weights,
                args.block_size,
                grad_scale,
                true,
            )?;
            train_loss_sum += loss as f64;
            train_rows += 1;
            accum_count += 1;
            for slot in 0..args.block_size - 1 {
                train_slot_correct[slot] += correct[slot] as i64;
                train_slot_total[slot] += total[slot] as i64;
            }
            if let Some((free, _)) = target.library.gpu_memory_bytes() {
                if min_free_bytes == 0 || free < min_free_bytes {
                    min_free_bytes = free;
                }
            }
            let is_last = step_idx + 1 == order.len();
            if accum_count >= args.accumulate_steps || is_last {
                global_step += 1;
                let lr_now = rate_at(args.lr, args.warmup_steps, decay_steps, global_step);
                let _grad_norm = dflash.optimizer_step(
                    &target,
                    lr_now as f32,
                    args.wd as f32,
                    args.max_grad_norm as f32,
                )?;
                dflash.zero_grad(&target)?;
                accum_count = 0;
                let mean_loss = train_loss_sum / train_rows.max(1) as f64;
                progress.update(
                    global_step,
                    &format!("ep {}/{}  loss {mean_loss:.4}", epoch + 1, args.epochs),
                    crate::ui::StatusTone::Active,
                );
            }
        }

        let (train_expected_accept, _) =
            expected_accept_length(&train_slot_correct, &train_slot_total);
        let valid = evaluate_draft(
            &target,
            &dflash,
            &valid_records,
            args.block_size,
            args.num_anchors,
            args.gamma,
            args.seed,
        )?;
        let improved = valid.expected_accept > best_expected_accept
            || ((valid.expected_accept - best_expected_accept).abs() < 1e-6
                && valid.loss < best_loss);
        if improved {
            best_loss = valid.loss;
            best_expected_accept = valid.expected_accept;
            best_weights = dflash.read_lora_all(&target)?;
        }
        let row = json!({
            "event": "epoch",
            "epoch": epoch + 1,
            "steps": global_step,
            "train_loss": train_loss_sum / train_rows.max(1) as f64,
            "train_expected_accept": train_expected_accept,
            "valid_loss": valid.loss,
            "valid_expected_accept": valid.expected_accept,
            "valid_slot_acc": valid.slot_acc,
            "seconds": epoch_started.elapsed().as_secs_f64(),
            "best": improved,
        });
        progress.update(
            global_step,
            &format!(
                "ep {}/{}  val {valid_loss:.4}  accept {accept:.2}",
                epoch + 1,
                args.epochs,
                valid_loss = valid.loss,
                accept = valid.expected_accept,
            ),
            if improved {
                crate::ui::StatusTone::Improved
            } else {
                crate::ui::StatusTone::Active
            },
        );
        progress.log_line(&row.to_string());
        history.push(row);
    }
    progress.finish_summary(
        &format!("best valid_loss {best_loss:.4}  expected_accept {best_expected_accept:.2}"),
        crate::ui::StatusTone::Improved,
    );

    dflash.write_lora_all(&target, &best_weights)?;
    dflash.save_lora_adapter(&target, &args.output, &args.draft_model, &args.base)?;

    let peak_vram_gb = if total_vram_bytes > min_free_bytes {
        (total_vram_bytes - min_free_bytes) as f64 / (1024.0 * 1024.0 * 1024.0)
    } else {
        0.0
    };
    let report = json!({
        "ok": true,
        "output": args.output,
        "trainable_params": trainable_count,
        "rank": args.rank,
        "alpha": alpha,
        "targets": draft_targets,
        "block_size": args.block_size,
        "num_anchors": args.num_anchors,
        "epochs": args.epochs,
        "steps": global_step,
        "baseline_valid_loss": baseline.loss,
        "baseline_expected_accept": baseline.expected_accept,
        "best_valid_loss": best_loss,
        "best_expected_accept": best_expected_accept,
        "seconds": started.elapsed().as_secs_f64(),
        "peak_vram_gb": peak_vram_gb,
        "history": history,
    });
    fs::write(
        args.output.join("metrics.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse_config;
    use crate::generate::{run_generation_turn};
    use crate::speculative::{DFlashDrafter, SamplingParams};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use safetensors::tensor::{Dtype, TensorView};

    fn write_tiny_dflash_checkpoint(
        dir: &Path,
        hidden_size: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
        depth: usize,
        vocab_size: usize,
        target_layer_ids: &[i32],
        block_size: usize,
        seed: u64,
    ) {
        let _ = fs::remove_dir_all(dir);
        fs::create_dir_all(dir).unwrap();
        let config_json = json!({
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": hidden_size,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate,
            "num_hidden_layers": depth,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0,
            "block_size": block_size,
            "mask_token_id": vocab_size - 1,
            "dflash_config": {
                "mask_token_id": vocab_size - 1,
                "target_layer_ids": target_layer_ids,
            }
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&config_json).unwrap(),
        )
        .unwrap();

        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let num_tap = target_layer_ids.len();
        let mut state = seed;
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let next_val = |rng_state: &mut u64, scale: f32| -> f32 {
            *rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((*rng_state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        };
        let push_mat = |rng_state: &mut u64,
                        storage: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                        name: String,
                        rows: usize,
                        cols: usize,
                        scale: f32| {
            let mut raw = Vec::with_capacity(rows * cols * 4);
            for _ in 0..(rows * cols) {
                raw.extend_from_slice(&next_val(rng_state, scale).to_le_bytes());
            }
            storage.push((name, vec![rows, cols], raw));
        };
        let push_norm = |rng_state: &mut u64,
                         storage: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                         name: String,
                         len: usize| {
            let mut raw = Vec::with_capacity(len * 4);
            for _ in 0..len {
                raw.extend_from_slice(&(1.0f32 + next_val(rng_state, 0.1)).to_le_bytes());
            }
            storage.push((name, vec![len], raw));
        };

        push_mat(&mut state, &mut owned, "fc.weight".into(), hidden_size, num_tap * hidden_size, 0.08);
        push_norm(&mut state, &mut owned, "hidden_norm.weight".into(), hidden_size);
        for layer in 0..depth {
            push_norm(&mut state, &mut owned, format!("layers.{layer}.input_layernorm.weight"), hidden_size);
            push_mat(&mut state, &mut owned, format!("layers.{layer}.self_attn.q_proj.weight"), q_dim, hidden_size, 0.08);
            push_norm(&mut state, &mut owned, format!("layers.{layer}.self_attn.q_norm.weight"), head_dim);
            push_mat(&mut state, &mut owned, format!("layers.{layer}.self_attn.k_proj.weight"), kv_dim, hidden_size, 0.08);
            push_norm(&mut state, &mut owned, format!("layers.{layer}.self_attn.k_norm.weight"), head_dim);
            push_mat(&mut state, &mut owned, format!("layers.{layer}.self_attn.v_proj.weight"), kv_dim, hidden_size, 0.08);
            push_mat(&mut state, &mut owned, format!("layers.{layer}.self_attn.o_proj.weight"), hidden_size, q_dim, 0.08);
            push_norm(&mut state, &mut owned, format!("layers.{layer}.post_attention_layernorm.weight"), hidden_size);
            push_mat(&mut state, &mut owned, format!("layers.{layer}.mlp.gate_proj.weight"), intermediate, hidden_size, 0.08);
            push_mat(&mut state, &mut owned, format!("layers.{layer}.mlp.up_proj.weight"), intermediate, hidden_size, 0.08);
            push_mat(&mut state, &mut owned, format!("layers.{layer}.mlp.down_proj.weight"), hidden_size, intermediate, 0.08);
        }
        push_norm(&mut state, &mut owned, "norm.weight".into(), hidden_size);
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape_vec, raw)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::F32, shape_vec.clone(), raw.as_slice()).unwrap(),
                )
            })
            .collect();
        let bytes = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    #[test]
    fn dflash_lora_finite_diff_gradient_parity() {
        let target_cfg = parse_config(json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0
        }))
        .unwrap();
        let pid = std::process::id();
        let target_dir = std::env::temp_dir().join(format!("swage-dflash-fd-tgt-{pid}"));
        let draft_dir = std::env::temp_dir().join(format!("swage-dflash-fd-dft-{pid}"));
        let _ = fs::remove_dir_all(&target_dir);
        let fp32 = Decoder::new(
            &target_cfg,
            1,
            32,
            DecoderOptions {
                graph: false,
                seed: 19,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        fp32.export(&target_dir, &target_cfg, "tiny-fd-target").unwrap();
        write_tiny_dflash_checkpoint(&draft_dir, 128, 2, 1, 64, 192, 1, 64, &[0, 1], 4, 77);
        let draft_cfg = read_config(&draft_dir).unwrap();
        let loaded_target_cfg = read_config(&target_dir).unwrap();
        let dflash_meta = parse_dflash_config(&draft_cfg, &loaded_target_cfg)
            .unwrap()
            .unwrap();

        let all_targets = resolve_dflash_lora_targets(Some("all")).unwrap();
        let anchors = vec![3i32, 5i32];
        let block_size = 4usize;
        let block_ids = vec![4i32, 63, 63, 63, 7, 63, 63, 63];
        let labels = vec![-100i32, 5, 6, 7, -100, 8, 9, 10];
        let weights = vec![0.0f32, 1.0, 0.7, 0.5, 0.0, 1.0, 0.7, 0.5];
        let prompt = vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];

        // Test FP32 strict finite-diff parity on every single LoRA target module (A and B matrices).
        let target_fp32 = Decoder::new(
            &loaded_target_cfg,
            1,
            32,
            DecoderOptions {
                base: Some(&target_dir),
                graph: false,
                seed: 19,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let mut dflash_fp32 = DFlashModel::load(
            &target_fp32,
            &draft_dir,
            &draft_cfg,
            &dflash_meta,
            32,
            false,
        )
        .unwrap();
        dflash_fp32
            .init_lora(&target_fp32, 2, 4.0, &all_targets, 123)
            .unwrap();
        // Perturb lora_B away from zero so lora_A also receives non-zero gradient!
        let mut params = dflash_fp32.read_lora_all(&target_fp32).unwrap();
        for (idx, value) in params.iter_mut().enumerate() {
            if *value == 0.0 {
                *value = (((idx * 37) % 19) as f32 - 9.0) * 0.015;
            }
        }
        dflash_fp32.write_lora_all(&target_fp32, &params).unwrap();

        let _ = target_fp32.prefill(&prompt).unwrap();
        dflash_fp32.zero_grad(&target_fp32).unwrap();
        let (base_loss, _, _) = dflash_fp32
            .train_step(
                &target_fp32,
                prompt.len(),
                &anchors,
                &block_ids,
                &labels,
                &weights,
                block_size,
                1.0,
                true,
            )
            .unwrap();
        assert!(base_loss.is_finite() && base_loss > 0.0);
        let analytic_grads = dflash_fp32.read_lora_grads(&target_fp32).unwrap();

        let eps = 2e-3f32;
        let mut worst_err = 0.0f32;
        for spec in &dflash_fp32.lora_specs {
            let probe = spec.offset + (spec.count / 3).min(spec.count - 1);
            let orig = params[probe];
            params[probe] = orig + eps;
            dflash_fp32.write_lora_all(&target_fp32, &params).unwrap();
            let (loss_plus, _, _) = dflash_fp32
                .train_step(
                    &target_fp32,
                    prompt.len(),
                    &anchors,
                    &block_ids,
                    &labels,
                    &weights,
                    block_size,
                    1.0,
                    false,
                )
                .unwrap();
            params[probe] = orig - eps;
            dflash_fp32.write_lora_all(&target_fp32, &params).unwrap();
            let (loss_minus, _, _) = dflash_fp32
                .train_step(
                    &target_fp32,
                    prompt.len(),
                    &anchors,
                    &block_ids,
                    &labels,
                    &weights,
                    block_size,
                    1.0,
                    false,
                )
                .unwrap();
            params[probe] = orig;
            let numerical = (loss_plus - loss_minus) / (2.0 * eps);
            let analytic = analytic_grads[probe];
            let err = (numerical - analytic).abs();
            let denom = 1.0f32.max(numerical.abs().max(analytic.abs()));
            worst_err = worst_err.max(err / denom);
            assert!(
                err / denom < 1e-2,
                "Gradient mismatch on {}[{}]: analytic={analytic} numerical={numerical} rel_err={}",
                spec.name,
                probe - spec.offset,
                err / denom
            );
        }

        // Also smoke-verify NF4+Marlin forward/backward produces finite gradients across all 8 targets.
        let tgt_lora = vec!["q_proj".to_string()];
        let target_nf4 = Decoder::new(
            &loaded_target_cfg,
            1,
            32,
            DecoderOptions {
                base: Some(&target_dir),
                rank: 1,
                alpha: Some(1.0),
                targets: Some(&tgt_lora),
                bf16: true,
                flash: true,
                nf4: true,
                checkpoint_blocks: true,
                activation_storage: "bf16",
                backend: "native",
                graph: false,
                quantize_lm_head: true,
                seed: 19,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        target_nf4.set_lora_enabled(false).unwrap();
        let mut dflash_nf4 = DFlashModel::load(
            &target_nf4,
            &draft_dir,
            &draft_cfg,
            &dflash_meta,
            32,
            true,
        )
        .unwrap();
        dflash_nf4
            .init_lora(&target_nf4, 2, 4.0, &all_targets, 123)
            .unwrap();
        let _ = target_nf4.prefill(&prompt).unwrap();
        dflash_nf4.zero_grad(&target_nf4).unwrap();
        let (nf4_loss, _, _) = dflash_nf4
            .train_step(
                &target_nf4,
                prompt.len(),
                &anchors,
                &block_ids,
                &labels,
                &weights,
                block_size,
                1.0,
                true,
            )
            .unwrap();
        assert!(nf4_loss.is_finite() && nf4_loss > 0.0);
        let nf4_grads = dflash_nf4.read_lora_grads(&target_nf4).unwrap();
        assert!(nf4_grads.iter().all(|value| value.is_finite()));
        assert!(nf4_grads.iter().any(|value| value.abs() > 1e-6));

        let _ = fs::remove_dir_all(&target_dir);
        let _ = fs::remove_dir_all(&draft_dir);
    }

    #[test]
    fn dflash_lora_train_save_reload_and_exact_speculative() {
        let target_cfg = parse_config(json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0
        }))
        .unwrap();
        let pid = std::process::id();
        let target_dir = std::env::temp_dir().join(format!("swage-dflash-sr-tgt-{pid}"));
        let draft_dir = std::env::temp_dir().join(format!("swage-dflash-sr-dft-{pid}"));
        let adapter_dir = std::env::temp_dir().join(format!("swage-dflash-sr-adp-{pid}"));
        let _ = fs::remove_dir_all(&target_dir);
        let _ = fs::remove_dir_all(&adapter_dir);
        let fp32 = Decoder::new(
            &target_cfg,
            1,
            48,
            DecoderOptions {
                graph: false,
                seed: 29,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        fp32.export(&target_dir, &target_cfg, "tiny-sr-target").unwrap();
        write_tiny_dflash_checkpoint(&draft_dir, 128, 2, 1, 64, 192, 1, 64, &[0, 1], 4, 88);
        let loaded_target_cfg = read_config(&target_dir).unwrap();
        let draft_cfg = read_config(&draft_dir).unwrap();
        let dflash_meta = parse_dflash_config(&draft_cfg, &loaded_target_cfg)
            .unwrap()
            .unwrap();
        let target = Decoder::new(
            &loaded_target_cfg,
            1,
            48,
            DecoderOptions {
                base: Some(&target_dir),
                graph: false,
                seed: 29,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let mut dflash = DFlashModel::load(
            &target,
            &draft_dir,
            &draft_cfg,
            &dflash_meta,
            48,
            false,
        )
        .unwrap();
        let targets = resolve_dflash_lora_targets(Some("all")).unwrap();
        dflash.init_lora(&target, 4, 8.0, &targets, 42).unwrap();

        let prompt = vec![2i32, 5, 9, 13, 17, 21, 25, 29, 33, 37];
        let anchors = vec![3i32, 5i32];
        let block_ids = vec![13i32, 63, 63, 63, 21, 63, 63, 63];
        let labels = vec![-100i32, 17, 21, 25, -100, 25, 29, 33];
        let weights = vec![0.0f32, 1.0, 0.8, 0.6, 0.0, 1.0, 0.8, 0.6];

        let _ = target.prefill(&prompt).unwrap();
        let (loss_start, _, _) = dflash
            .train_step(
                &target,
                prompt.len(),
                &anchors,
                &block_ids,
                &labels,
                &weights,
                4,
                1.0,
                false,
            )
            .unwrap();
        let mut loss_end = loss_start;
        let mut end_correct = Vec::new();
        let mut end_total = Vec::new();
        for _ in 0..45 {
            dflash.zero_grad(&target).unwrap();
            let (step_loss, slot_correct, slot_total) = dflash
                .train_step(
                    &target,
                    prompt.len(),
                    &anchors,
                    &block_ids,
                    &labels,
                    &weights,
                    4,
                    1.0,
                    true,
                )
                .unwrap();
            let _ = dflash.optimizer_step(&target, 5e-3, 0.0, 1.0).unwrap();
            loss_end = step_loss;
            end_correct = slot_correct;
            end_total = slot_total;
        }
        assert!(
            loss_end < loss_start * 0.6,
            "Expected DFlash LoRA loss to drop markedly: start={loss_start} end={loss_end}"
        );
        let correct_sum: i32 = end_correct.iter().sum();
        let total_sum: i32 = end_total.iter().sum();
        assert_eq!(
            correct_sum, total_sum,
            "Expected 100% greedy top-1 accuracy on supervised slots: {end_correct:?}/{end_total:?}"
        );
        dflash
            .save_lora_adapter(&target, &adapter_dir, "tiny-draft", "tiny-target")
            .unwrap();
        dflash.reset().unwrap();
        let pre_logits = dflash
            .step_logits(&target, prompt.len(), &[13, 63, 63, 63])
            .unwrap();

        let mut reloaded = DFlashModel::load_with_adapter(
            &target,
            &draft_dir,
            &draft_cfg,
            &dflash_meta,
            48,
            false,
            Some(&adapter_dir),
        )
        .unwrap();
        assert_eq!(reloaded.lora_count(), 0);
        let _ = target.prefill(&prompt).unwrap();
        let post_logits = reloaded
            .step_logits(&target, prompt.len(), &[13, 63, 63, 63])
            .unwrap();
        let max_diff = pre_logits
            .iter()
            .zip(post_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "reload logit diff={max_diff}");

        // Exact lossless greedy speculative decode vs vanilla target decode
        let dir = std::env::temp_dir().join(format!("swage-dflash-tok-{pid}.json"));
        let _ = fs::remove_file(&dir);
        let dummy_tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(
                    (0..64)
                        .map(|token_index| (format!("t{token_index}"), token_index as u32))
                        .collect(),
                )
                .unk_token("t0".into())
                .build()
                .unwrap(),
        );
        let sampling = SamplingParams::default();
        let mut rng_vanilla = ChaCha8Rng::seed_from_u64(1);
        let mut vanilla_ids = prompt.clone();
        let init_vanilla = target.prefill(&prompt).unwrap();
        let vanilla = run_generation_turn(
            &target,
            None,
            &dummy_tokenizer,
            init_vanilla,
            &mut vanilla_ids,
            12,
            48,
            3,
            sampling,
            &[],
            false,
            false,
            &mut rng_vanilla,
        )
        .unwrap();

        let mut rng_spec = ChaCha8Rng::seed_from_u64(1);
        let mut spec_ids = prompt.clone();
        reloaded.reset().unwrap();
        let init_spec = target.prefill(&prompt).unwrap();
        let mut drafter: Box<dyn crate::speculative::Drafter> = Box::new(DFlashDrafter::new(reloaded));
        drafter.prefill(&prompt).unwrap();
        let spec = run_generation_turn(
            &target,
            Some(&mut drafter),
            &dummy_tokenizer,
            init_spec,
            &mut spec_ids,
            12,
            48,
            3,
            sampling,
            &[],
            false,
            false,
            &mut rng_spec,
        )
        .unwrap();
        assert_eq!(vanilla.generated, spec.generated);

        let _ = fs::remove_dir_all(&target_dir);
        let _ = fs::remove_dir_all(&draft_dir);
        let _ = fs::remove_dir_all(&adapter_dir);
    }

    #[test]
    fn dflash_lora_merged_nf4_parity_and_zero_runtime_lora() {
        let target_cfg = parse_config(json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0
        }))
        .unwrap();
        let pid = std::process::id();
        let target_dir = std::env::temp_dir().join(format!("swage-dflash-mrg-tgt-{pid}"));
        let draft_dir = std::env::temp_dir().join(format!("swage-dflash-mrg-dft-{pid}"));
        let adapter_dir = std::env::temp_dir().join(format!("swage-dflash-mrg-adp-{pid}"));
        let _ = fs::remove_dir_all(&target_dir);
        let _ = fs::remove_dir_all(&draft_dir);
        let _ = fs::remove_dir_all(&adapter_dir);
        let fp32 = Decoder::new(
            &target_cfg,
            1,
            48,
            DecoderOptions {
                graph: false,
                seed: 31,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        fp32.export(&target_dir, &target_cfg, "tiny-mrg-target").unwrap();
        write_tiny_dflash_checkpoint(&draft_dir, 128, 2, 1, 64, 192, 1, 64, &[0, 1], 4, 91);
        let loaded_target_cfg = read_config(&target_dir).unwrap();
        let draft_cfg = read_config(&draft_dir).unwrap();
        let dflash_meta = parse_dflash_config(&draft_cfg, &loaded_target_cfg)
            .unwrap()
            .unwrap();
        let tgt_lora = vec!["q_proj".to_string()];
        let target = Decoder::new(
            &loaded_target_cfg,
            1,
            48,
            DecoderOptions {
                base: Some(&target_dir),
                rank: 1,
                alpha: Some(1.0),
                targets: Some(&tgt_lora),
                bf16: true,
                flash: true,
                nf4: true,
                checkpoint_blocks: true,
                activation_storage: "bf16",
                backend: "native",
                graph: false,
                quantize_lm_head: true,
                seed: 31,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        target.set_lora_enabled(false).unwrap();
        let mut dflash = DFlashModel::load(
            &target,
            &draft_dir,
            &draft_cfg,
            &dflash_meta,
            48,
            true,
        )
        .unwrap();
        let targets = resolve_dflash_lora_targets(Some("all")).unwrap();
        dflash.init_lora(&target, 4, 8.0, &targets, 42).unwrap();

        let prompt = vec![2i32, 5, 9, 13, 17, 21, 25, 29, 33, 37];
        let anchors = vec![3i32, 5i32];
        let block_ids = vec![13i32, 63, 63, 63, 21, 63, 63, 63];
        let labels = vec![-100i32, 17, 21, 25, -100, 25, 29, 33];
        let weights = vec![0.0f32, 1.0, 0.8, 0.6, 0.0, 1.0, 0.8, 0.6];

        let _ = target.prefill(&prompt).unwrap();
        for _ in 0..20 {
            dflash.zero_grad(&target).unwrap();
            let _ = dflash
                .train_step(
                    &target,
                    prompt.len(),
                    &anchors,
                    &block_ids,
                    &labels,
                    &weights,
                    4,
                    1.0,
                    true,
                )
                .unwrap();
            let _ = dflash.optimizer_step(&target, 8e-3, 0.0, 1.0).unwrap();
        }
        dflash
            .save_lora_adapter(&target, &adapter_dir, "tiny-draft", "tiny-target")
            .unwrap();

        let mut unmerged = DFlashModel::load(
            &target,
            &draft_dir,
            &draft_cfg,
            &dflash_meta,
            48,
            true,
        )
        .unwrap();
        unmerged.load_lora_adapter(&target, &adapter_dir).unwrap();
        assert!(unmerged.lora_count() > 0);
        let _ = target.prefill(&prompt).unwrap();
        unmerged.reset().unwrap();
        let unmerged_logits = unmerged
            .step_logits(&target, prompt.len(), &[13, 63, 63, 63])
            .unwrap();

        let mut merged = DFlashModel::load_with_adapter(
            &target,
            &draft_dir,
            &draft_cfg,
            &dflash_meta,
            48,
            true,
            Some(&adapter_dir),
        )
        .unwrap();
        assert_eq!(merged.lora_count(), 0);
        let _ = target.prefill(&prompt).unwrap();
        merged.reset().unwrap();
        let merged_logits = merged
            .step_logits(&target, prompt.len(), &[13, 63, 63, 63])
            .unwrap();

        let mut dot = 0.0f64;
        let mut norm_u = 0.0f64;
        let mut norm_m = 0.0f64;
        for (&u, &m) in unmerged_logits.iter().zip(merged_logits.iter()) {
            dot += (u as f64) * (m as f64);
            norm_u += (u as f64) * (u as f64);
            norm_m += (m as f64) * (m as f64);
        }
        let cosine = dot / (norm_u.sqrt() * norm_m.sqrt());
        assert!(
            cosine > 0.99,
            "Merged vs unmerged NF4 logit cosine too low: {cosine}"
        );
        let vocab = merged.vocab;
        for slot in 0..3 {
            let u_slice = &unmerged_logits[slot * vocab..(slot + 1) * vocab];
            let m_slice = &merged_logits[slot * vocab..(slot + 1) * vocab];
            let u_top = u_slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let m_top = m_slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(u_top, m_top, "Greedy top-1 mismatch at draft slot {slot}");
        }

        // Exact lossless greedy speculative decode parity vs vanilla target
        let dummy_tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(
                    (0..64)
                        .map(|token_index| (format!("t{token_index}"), token_index as u32))
                        .collect(),
                )
                .unk_token("t0".into())
                .build()
                .unwrap(),
        );
        let sampling = SamplingParams::default();
        let mut rng_vanilla = ChaCha8Rng::seed_from_u64(1);
        let mut vanilla_ids = prompt.clone();
        let init_vanilla = target.prefill(&prompt).unwrap();
        let vanilla = run_generation_turn(
            &target,
            None,
            &dummy_tokenizer,
            init_vanilla,
            &mut vanilla_ids,
            12,
            48,
            3,
            sampling,
            &[],
            false,
            false,
            &mut rng_vanilla,
        )
        .unwrap();

        let mut rng_spec = ChaCha8Rng::seed_from_u64(1);
        let mut spec_ids = prompt.clone();
        merged.reset().unwrap();
        let init_spec = target.prefill(&prompt).unwrap();
        let mut drafter: Box<dyn crate::speculative::Drafter> = Box::new(DFlashDrafter::new(merged));
        drafter.prefill(&prompt).unwrap();
        let spec = run_generation_turn(
            &target,
            Some(&mut drafter),
            &dummy_tokenizer,
            init_spec,
            &mut spec_ids,
            12,
            48,
            3,
            sampling,
            &[],
            false,
            false,
            &mut rng_spec,
        )
        .unwrap();
        assert_eq!(vanilla.generated, spec.generated);

        let _ = fs::remove_dir_all(&target_dir);
        let _ = fs::remove_dir_all(&draft_dir);
        let _ = fs::remove_dir_all(&adapter_dir);
    }
}
