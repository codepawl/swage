//! Greedy and sampled autoregressive generation with native CUDA and no PyTorch.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::chat_template::{detect_chat_template, encode_chat_prompt, turn_stop_token_id};
use crate::config::read_config;
use crate::decoder::{Decoder, DecoderOptions};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;

#[derive(Debug, Clone)]
pub struct GenerateArgs {
    pub base: String,
    pub prompt: String,
    pub adapter: Option<PathBuf>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub max_new_tokens: usize,
    pub length: Option<usize>,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub seed: u64,
    pub nf4: bool,
    pub bf16: bool,
    pub flash: bool,
    pub fit: bool,
    pub vram_gb: Option<f64>,
    pub ram_gb: Option<f64>,
    pub host_embeddings: bool,
    pub stream_embeddings: bool,
    pub host_layers: usize,
    pub host_checkpoints: bool,
    pub async_checkpoints: bool,
    pub backend: String,
    pub stop_on_eos: bool,
    pub stream: bool,
    pub chat: bool,
    pub system: Option<String>,
    pub chat_template: String,
    pub quantize_lm_head: bool,
    pub lib_override: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateReport {
    pub ok: bool,
    pub base: String,
    pub adapter: Option<String>,
    pub prompt: String,
    pub completion: String,
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub stop_reason: String,
    pub seconds: f64,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub decode_tokens_per_second: f64,
    pub tokens_per_second: f64,
    pub kv_cache: bool,
    pub decode_graph: bool,
    pub quantize_lm_head: bool,
    pub torch_imported: bool,
}

pub fn sample_next_token(
    logits: &[f32],
    temperature: f64,
    top_k: usize,
    top_p: f64,
    rng: &mut ChaCha8Rng,
) -> Result<usize> {
    if temperature < 0.0 || !temperature.is_finite() || !(top_p > 0.0 && top_p <= 1.0) {
        bail!("Use nonnegative temperature/top_k and 0 < top_p <= 1");
    }
    if logits.is_empty() || logits.iter().any(|score| !score.is_finite()) {
        bail!("Expected finite 1D logits");
    }
    if temperature == 0.0 {
        let mut best_index = 0usize;
        let mut best_value = f64::from(logits[0]);
        for (index, &score) in logits.iter().enumerate().skip(1) {
            let value = f64::from(score);
            if value > best_value {
                best_value = value;
                best_index = index;
            }
        }
        return Ok(best_index);
    }

    let mut pairs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(index, &score)| (index, f64::from(score) / temperature))
        .collect();
    pairs.sort_by(|left, right| right.1.total_cmp(&left.1));
    if top_k > 0 && top_k < pairs.len() {
        pairs.truncate(top_k);
    }
    let max_score = pairs[0].1;
    let mut weights: Vec<(usize, f64)> = pairs
        .into_iter()
        .map(|(index, score)| (index, (score - max_score).exp()))
        .collect();
    let total_weight: f64 = weights.iter().map(|(_, weight)| *weight).sum();
    for (_, weight) in &mut weights {
        *weight /= total_weight;
    }
    if top_p < 1.0 {
        let mut cumulative = 0.0f64;
        let mut keep = 0usize;
        for (_, weight) in &weights {
            cumulative += *weight;
            keep += 1;
            if cumulative >= top_p {
                break;
            }
        }
        weights.truncate(keep.max(1));
        let renorm: f64 = weights.iter().map(|(_, weight)| *weight).sum();
        for (_, weight) in &mut weights {
            *weight /= renorm;
        }
    }
    let threshold: f64 = rng.gen();
    let mut cumulative = 0.0f64;
    for &(index, weight) in &weights {
        cumulative += weight;
        if threshold <= cumulative {
            return Ok(index);
        }
    }
    Ok(weights.last().unwrap().0)
}

pub fn load_adapter_metadata(adapter_path: &Path) -> Result<(PathBuf, usize, f64, Vec<String>)> {
    let (config_path, weights_path) = if adapter_path.is_dir() {
        let direct_weights = adapter_path.join("adapter_model.safetensors");
        let direct_config = adapter_path.join("adapter_config.json");
        if direct_weights.is_file() {
            (direct_config, direct_weights)
        } else {
            let best_dir = adapter_path.join("best");
            let best_weights = best_dir.join("adapter_model.safetensors");
            let best_config = best_dir.join("adapter_config.json");
            if best_weights.is_file() {
                (best_config, best_weights)
            } else {
                bail!(
                    "Adapter weights not found: {} or {}",
                    direct_weights.display(),
                    best_weights.display()
                );
            }
        }
    } else {
        let parent = adapter_path.parent().unwrap_or_else(|| Path::new("."));
        (parent.join("adapter_config.json"), adapter_path.to_path_buf())
    };
    if !weights_path.is_file() {
        bail!("Adapter weights not found: {}", weights_path.display());
    }
    if !config_path.is_file() {
        bail!("Adapter config not found: {}", config_path.display());
    }
    let metadata: Value = serde_json::from_str(&fs::read_to_string(&config_path)?)?;
    let rank = metadata
        .get("r")
        .and_then(Value::as_u64)
        .context("Missing integer `r` in adapter_config.json")? as usize;
    let alpha = metadata
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .unwrap_or(rank as f64);
    let targets = match metadata.get("target_modules").and_then(Value::as_array) {
        Some(list) => list
            .iter()
            .filter_map(Value::as_str)
            .map(String::from)
            .collect(),
        None => vec!["q_proj".into(), "v_proj".into()],
    };
    Ok((weights_path, rank, alpha, targets))
}

pub fn generate_text(args: GenerateArgs) -> Result<GenerateReport> {
    if args.max_new_tokens == 0 {
        bail!("max_new_tokens must be positive");
    }
    if args.quantize_lm_head && !(args.nf4 || args.fit) {
        bail!("--quantize-lm-head requires --nf4 or --fit");
    }
    let (resolved_base, _, _) = resolve_model(
        &args.base,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    let config = read_config(&resolved_base)?;
    let mut tokenizer = Tokenizer::from_file(resolved_base.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("Failed to load tokenizer.json: {err}"))?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let mut stop_tokens: Vec<usize> = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    let use_chat = args.chat || args.system.is_some();
    let prompt_ids: Vec<i32> = if use_chat {
        let resolved_template = detect_chat_template(
            Some(&resolved_base),
            &config.raw["model_type"].as_str().unwrap_or("llama"),
            &tokenizer,
            &args.chat_template,
        )?;
        let mut messages = Vec::new();
        if let Some(ref system_text) = args.system {
            messages.push(serde_json::json!({"role": "system", "content": system_text}));
        }
        messages.push(serde_json::json!({"role": "user", "content": args.prompt}));
        if let Some(turn_stop) = turn_stop_token_id(&resolved_template, &tokenizer) {
            if !stop_tokens.contains(&turn_stop) {
                stop_tokens.push(turn_stop);
            }
        }
        encode_chat_prompt(&serde_json::Value::Array(messages), &tokenizer, primary_eos, &resolved_template)?
    } else {
        tokenizer
            .encode(args.prompt.as_str(), false)
            .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?
            .get_ids()
            .iter()
            .map(|id| *id as i32)
            .collect()
    };
    if prompt_ids.is_empty() {
        bail!("Prompt tokenized to zero tokens");
    }
    let total_length = args
        .length
        .unwrap_or_else(|| config.max_position_embeddings.min((prompt_ids.len() + args.max_new_tokens).max(32)));
    if prompt_ids.len() >= config.max_position_embeddings {
        bail!(
            "Prompt length {} exceeds model max_position_embeddings ({}). Shorten the prompt.",
            prompt_ids.len(),
            config.max_position_embeddings
        );
    }
    if prompt_ids.len() >= total_length {
        let suggested = config
            .max_position_embeddings
            .min(prompt_ids.len() + args.max_new_tokens);
        bail!(
            "Prompt length {} must be less than context length {total_length}. Pass --length {suggested} or shorten the prompt.",
            prompt_ids.len()
        );
    }

    let (adapter_weights, mut rank, mut alpha, mut targets) = match args.adapter {
        Some(ref path) => {
            let (weights, adapter_rank, adapter_alpha, adapter_targets) =
                load_adapter_metadata(path)?;
            (Some(weights), adapter_rank, Some(adapter_alpha), Some(adapter_targets))
        }
        None => (None, 0usize, None, None),
    };

    let mut nf4 = args.nf4;
    let mut bf16 = args.bf16;
    let mut flash = args.flash;
    let mut host_embeddings = args.host_embeddings;
    let mut stream_embeddings = args.stream_embeddings;
    let mut host_layers = args.host_layers;
    let mut async_checkpoints = args.async_checkpoints;
    let checkpoint_blocks;
    let activation_storage: String;

    if args.fit {
        nf4 = true;
        bf16 = true;
        flash = true;
        if rank == 0 {
            // Zero-initialized lora_B leaves base model logits unchanged.
            rank = 1;
            alpha = Some(1.0);
            targets = Some(vec!["q_proj".into()]);
        }
        let target_arg = targets.as_ref().map(|list| list.join(","));
        let vram_bytes = args.vram_gb.map(|value| (value * 1e9) as u64);
        let ram_bytes = args.ram_gb.map(|value| (value * 1e9) as u64);
        let plan_info = auto_fit(
            &config,
            1,
            total_length,
            rank,
            target_arg.as_deref(),
            1,
            false,
            512,
            vram_bytes,
            ram_bytes,
            args.lib_override.as_deref(),
        )?;
        if !plan_info.fits {
            bail!(
                "{}",
                plan_info
                    .advice
                    .unwrap_or_else(|| "Configuration does not fit available memory".into())
            );
        }
        let rec = &plan_info.recommended;
        // Inference never runs backward, so keep all blocks checkpointed to avoid allocating training activations.
        checkpoint_blocks = true;
        activation_storage = if rec.host_checkpoints {
            "bf16-host".into()
        } else {
            "bf16".into()
        };
        host_embeddings = host_embeddings || rec.host_embeddings;
        stream_embeddings = stream_embeddings || rec.stream_embeddings;
        if host_layers == 0 {
            host_layers = rec.host_layers;
        }
        async_checkpoints = async_checkpoints || rec.async_checkpoints;
    } else {
        if nf4 {
            bf16 = true;
            flash = true;
            if rank == 0 {
                rank = 1;
                alpha = Some(1.0);
                targets = Some(vec!["q_proj".into()]);
            }
        }
        checkpoint_blocks = nf4 || args.host_checkpoints;
        activation_storage = if args.host_checkpoints {
            "bf16-host".into()
        } else if bf16 && flash && rank > 0 && checkpoint_blocks {
            "bf16".into()
        } else {
            "gpu".into()
        };
    }

    let dummy_lora = args.adapter.is_none() && rank > 0;
    let limit = args.max_new_tokens.min(total_length - prompt_ids.len());
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut token_ids = prompt_ids.clone();
    let mut generated: Vec<u32> = Vec::new();
    let mut stop_reason = "length".to_string();

    let decoder = Decoder::new(
        &config,
        1,
        total_length,
        DecoderOptions {
            rank,
            alpha,
            targets: targets.as_deref(),
            base: Some(&resolved_base),
            adapter: adapter_weights.as_deref(),
            bf16,
            flash,
            nf4,
            checkpoint_blocks,
            activation_storage: &activation_storage,
            host_embeddings,
            stream_embeddings,
            host_layers,
            async_checkpoints,
            backend: &args.backend,
            graph: false,
            quantize_lm_head: args.quantize_lm_head,
            lib_override: args.lib_override.as_deref(),
            ..Default::default()
        },
        None,
    )?;
    if dummy_lora {
        decoder.set_lora_enabled(false)?;
    }

    let started = Instant::now();
    let prefill_started = Instant::now();
    let mut logits = decoder.prefill(&prompt_ids)?;
    let prefill_seconds = prefill_started.elapsed().as_secs_f64();
    let decode_started = Instant::now();
    let mut emitted_text = String::new();
    for step_index in 0..limit {
        let next_token = sample_next_token(
            &logits,
            args.temperature,
            args.top_k,
            args.top_p,
            &mut rng,
        )?;
        if args.stop_on_eos && stop_tokens.contains(&next_token) {
            stop_reason = "eos".into();
            break;
        }
        token_ids.push(next_token as i32);
        generated.push(next_token as u32);
        if args.stream {
            let decoded = tokenizer
                .decode(&generated, true)
                .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
            if let Some(delta) = decoded.strip_prefix(&emitted_text) {
                if !delta.is_empty() {
                    print!("{delta}");
                    let _ = io::stdout().flush();
                }
                emitted_text = decoded;
            }
        }
        if step_index + 1 < limit {
            logits = decoder.decode_step(next_token as i32)?;
        }
    }
    let decode_seconds = decode_started.elapsed().as_secs_f64();
    if args.stream {
        println!();
        let _ = io::stdout().flush();
    }
    let elapsed = started.elapsed().as_secs_f64();
    let completion = tokenizer
        .decode(&generated, true)
        .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
    let all_u32: Vec<u32> = token_ids.iter().map(|id| *id as u32).collect();
    let full_text = tokenizer
        .decode(&all_u32, true)
        .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
    Ok(GenerateReport {
        ok: true,
        base: args.base,
        adapter: args.adapter.map(|path| path.display().to_string()),
        prompt: args.prompt,
        completion,
        text: full_text,
        prompt_tokens: prompt_ids.len(),
        generated_tokens: generated.len(),
        stop_reason,
        seconds: elapsed,
        prefill_seconds,
        decode_seconds,
        decode_tokens_per_second: if decode_seconds > 0.0 {
            generated.len() as f64 / decode_seconds
        } else {
            0.0
        },
        tokens_per_second: if elapsed > 0.0 {
            generated.len() as f64 / elapsed
        } else {
            0.0
        },
        kv_cache: true,
        decode_graph: decoder.decode_graph_active(),
        quantize_lm_head: args.quantize_lm_head,
        torch_imported: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_sampled_next_token() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let logits = [0.1f32, 5.0, -2.0, 4.9];
        assert_eq!(sample_next_token(&logits, 0.0, 0, 1.0, &mut rng).unwrap(), 1);
        let sampled = sample_next_token(&logits, 0.8, 2, 0.9, &mut rng).unwrap();
        assert!(matches!(sampled, 1 | 3));
        assert!(sample_next_token(&logits, -1.0, 0, 1.0, &mut rng).is_err());
    }

    #[test]
    fn load_adapter_metadata_resolves_best_subdir() {
        let root = std::env::temp_dir().join(format!("swage-adapter-best-{}", std::process::id()));
        let best = root.join("best");
        fs::create_dir_all(&best).unwrap();
        fs::write(best.join("adapter_model.safetensors"), b"stub").unwrap();
        fs::write(
            best.join("adapter_config.json"),
            r#"{"r":16,"lora_alpha":32,"target_modules":["q_proj","v_proj"]}"#,
        )
        .unwrap();
        let (weights, rank, alpha, targets) = load_adapter_metadata(&root).unwrap();
        assert_eq!(weights, best.join("adapter_model.safetensors"));
        assert_eq!(rank, 16);
        assert_eq!(alpha, 32.0);
        assert_eq!(targets, vec!["q_proj", "v_proj"]);
        let _ = fs::remove_dir_all(&root);

        let missing = std::env::temp_dir().join(format!("swage-adapter-missing-{}", std::process::id()));
        fs::create_dir_all(&missing).unwrap();
        let err = load_adapter_metadata(&missing).unwrap_err().to_string();
        assert!(err.contains("adapter_model.safetensors"));
        assert!(err.contains("best"));
        let _ = fs::remove_dir_all(&missing);
    }
}
