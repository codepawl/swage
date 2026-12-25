//! Interactive multi-turn chat REPL keeping KV-cache and speculative drafter state alive.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;

use anyhow::{bail, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

use crate::chat_template::{
    detect_chat_template, encode_chat_prompt_with_options, encode_chat_turn_delta,
    turn_stop_token_id,
};
use crate::config::{
    is_qwen35_raw_config, parse_dflash_config, parse_qwen35_config, read_config,
    read_config_value, DFlashConfig,
};
use crate::decoder::{DFlashModel, Decoder, DecoderOptions};
use crate::generate::{load_adapter_metadata, run_generation_turn, run_qwen35_turn};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;
use crate::qwen35::Qwen35Model;
use crate::speculative::{DFlashDrafter, Drafter, ModelDrafter, SamplingParams, SuffixDrafter};

#[derive(Debug, Clone)]
pub struct ChatArgs {
    pub base: String,
    pub adapter: Option<PathBuf>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub length: usize,
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repeat_penalty: f64,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub seed: u64,
    pub nf4: bool,
    pub quantize_lm_head: bool,
    pub kv_cache_quant: String,
    pub cpu_moe_layers: usize,
    pub speculative: String,
    pub draft_model: Option<String>,
    pub draft_adapter: Option<PathBuf>,
    pub draft_tokens: Option<usize>,
    pub system: Option<String>,
    pub no_think: bool,
    pub chat_template: String,
    pub backend: String,
    pub host_embeddings: bool,
    pub host_layers: Option<usize>,
    pub lib_override: Option<PathBuf>,
}

fn run_chat_qwen35(args: ChatArgs, resolved_base: &std::path::Path, raw_cfg: serde_json::Value) -> Result<()> {
    let spec_mode = args.speculative.trim().to_ascii_lowercase();
    if args.draft_model.is_some() || !matches!(spec_mode.as_str(), "none" | "mtp") {
        bail!("Qwen 3.5 Dense chat supports --speculative none or --speculative mtp");
    }
    let use_mtp = spec_mode == "mtp";
    let effective_draft_tokens = if use_mtp {
        let value = args.draft_tokens.unwrap_or(2);
        if !(1..=4).contains(&value) {
            bail!("--draft-tokens must be between 1 and 4 for Qwen 3.5 MTP");
        }
        value
    } else {
        0
    };
    let sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
        min_p: args.min_p,
        presence_penalty: args.presence_penalty,
        frequency_penalty: args.frequency_penalty,
    };
    sampling.validate()?;
    let config = parse_qwen35_config(raw_cfg)?;
    if config.is_moe() && use_mtp {
        bail!("--speculative mtp is not yet supported for Qwen 3.5 MoE (Phase 1)");
    }
    let mut tokenizer = crate::gguf::load_tokenizer_from_base(resolved_base)?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let template_name =
        detect_chat_template(Some(resolved_base), "qwen3_5", &tokenizer, &args.chat_template)?;
    let mut stop_tokens = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    if let Some(turn_stop) = turn_stop_token_id(&template_name, &tokenizer) {
        if !stop_tokens.contains(&turn_stop) {
            stop_tokens.push(turn_stop);
        }
    }
    let total_length = args.length.min(config.max_position_embeddings).max(64);
    let auto_host_embed = !config.tie_word_embeddings
        && (config.is_moe() || config.vocab_size * config.hidden_size * 2 > 1_500_000_000);
    let use_host_embed = args.host_embeddings || auto_host_embed;
    let use_quant_head = args.nf4 && (args.quantize_lm_head || config.is_moe());
    let (effective_host_layers, expert_cache_slots) = if config.is_moe() {
        let slots = crate::memory_plan::detect_gpu_memory(args.lib_override.as_deref())
            .map(|(free, _)| {
                crate::memory_plan::qwen35_inference_expert_cache_slots(
                    &config,
                    total_length,
                    args.nf4,
                    use_quant_head,
                    use_host_embed,
                    free,
                    1152,
                )
            })
            .unwrap_or(0);
        eprintln!(
            "[qwen35-moe] host_embeddings={use_host_embed} expert_cache_slots={slots}/{}",
            config.num_hidden_layers * config.num_experts
        );
        (0, slots)
    } else {
        let hl = match args.host_layers {
            Some(value) => value,
            None if args.nf4 => crate::memory_plan::detect_gpu_memory(args.lib_override.as_deref())
                .map(|(free, _)| {
                    crate::memory_plan::qwen35_inference_host_layers(
                        &config,
                        total_length,
                        args.nf4,
                        use_quant_head,
                        use_host_embed,
                        use_mtp,
                        free,
                        1152,
                    )
                })
                .unwrap_or(0),
            None => 0,
        };
        if hl > 0 {
            eprintln!(
                "[qwen35] offload host_embeddings={use_host_embed} host_layers={hl}/{}",
                config.num_hidden_layers
            );
        }
        (hl, 0)
    };
    let model = Qwen35Model::load_with_moe_offload(
        resolved_base,
        &config,
        total_length,
        args.nf4,
        use_quant_head,
        use_host_embed,
        use_mtp,
        effective_host_layers,
        expert_cache_slots,
        args.lib_override.as_deref(),
    )?;
    if args.kv_cache_quant.eq_ignore_ascii_case("q8_0") {
        model.set_kv_quant(1)?;
    } else if !args.kv_cache_quant.eq_ignore_ascii_case("bf16") {
        bail!(
            "Unsupported --kv-cache-quant `{}` (expected bf16 or q8_0)",
            args.kv_cache_quant
        );
    }
    if config.is_moe() && args.cpu_moe_layers > 0 {
        model.set_cpu_moe_layers(args.cpu_moe_layers.min(config.num_hidden_layers))?;
    }
    if use_mtp && !model.has_mtp() {
        bail!("This Qwen 3.5 checkpoint does not contain complete built-in mtp.* tensors");
    }
    if let Some(ref adapter_path) = args.adapter {
        let _ = model.load_lora_adapter(adapter_path, &config)?;
    }
    let interactive = io::stdin().is_terminal();
    if crate::ui::ui_enabled() {
        crate::ui::print_chat_header(
            &args.base,
            "qwen3_5",
            &template_name,
            if use_mtp { "mtp" } else { "none" },
            total_length,
        );
    } else {
        eprintln!(
            "[chat] Ready ({}, model=qwen3_5, template={template_name}, spec={}, ctx={total_length}). Commands: /help, /reset, /stats, /quit, /exit",
            args.base,
            if use_mtp { "mtp" } else { "none" },
        );
    }
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut token_ids: Vec<i32> = Vec::new();
    let mut total_generated = 0usize;
    let mut total_decode_s = 0.0f64;
    let mut total_verify = 0usize;
    let mut total_accepted = 0usize;
    let mut turn_count = 0usize;
    let stdin = io::stdin();
    let mut handle = stdin.lock();
    let mut line = String::new();
    loop {
        if interactive {
            eprint!("\n> ");
            let _ = io::stderr().flush();
        }
        line.clear();
        if handle.read_line(&mut line)? == 0 {
            break;
        }
        let user_text = line.trim();
        if user_text.is_empty() {
            continue;
        }
        match user_text {
            "/quit" | "/exit" => break,
            "/help" => {
                eprintln!("[chat] Commands: /help, /reset, /stats, /quit, /exit");
                continue;
            }
            "/reset" => {
                model.reset()?;
                token_ids.clear();
                turn_count = 0;
                total_generated = 0;
                total_decode_s = 0.0;
                total_verify = 0;
                total_accepted = 0;
                eprintln!("[chat] Conversation, KV-cache, and Gated DeltaNet states reset.");
                continue;
            }
            "/stats" => {
                let avg_tps = if total_decode_s > 0.0 {
                    total_generated as f64 / total_decode_s
                } else {
                    0.0
                };
                if total_verify > 0 {
                    let avg_acc = total_accepted as f64 / total_verify as f64;
                    eprintln!(
                        "[stats] turns={turn_count} gen={total_generated} tok avg={avg_tps:.1} tok/s accept={avg_acc:.2}/{effective_draft_tokens} kv={}/{total_length}",
                        model.kv_len(),
                    );
                } else {
                    eprintln!(
                        "[stats] turns={turn_count} gen={total_generated} tok avg={avg_tps:.1} tok/s kv={}/{total_length}",
                        model.kv_len(),
                    );
                }
                continue;
            }
            cmd if cmd.starts_with('/') => {
                eprintln!("[chat] Unknown command `{cmd}`. Type /help for commands.");
                continue;
            }
            _ => {}
        }
        let initial_logits = if turn_count == 0 {
            let mut messages = Vec::new();
            if let Some(ref system_text) = args.system {
                messages.push(json!({"role": "system", "content": system_text}));
            }
            messages.push(json!({"role": "user", "content": user_text}));
            let prompt_ids = encode_chat_prompt_with_options(
                &serde_json::Value::Array(messages),
                &tokenizer,
                primary_eos,
                &template_name,
                args.no_think,
            )?;
            if prompt_ids.len() >= total_length {
                eprintln!("[chat] Prompt ({} tokens) exceeds context {total_length}.", prompt_ids.len());
                continue;
            }
            let out = model.prefill(&prompt_ids)?;
            token_ids = prompt_ids;
            out
        } else {
            let current_kv = model.kv_len();
            let mut delta_ids: Vec<i32> = if current_kv < token_ids.len() {
                token_ids[current_kv..].to_vec()
            } else {
                Vec::new()
            };
            let turn_delta = encode_chat_turn_delta(
                user_text,
                &tokenizer,
                primary_eos,
                &template_name,
                args.no_think,
                true,
            )?;
            delta_ids.extend_from_slice(&turn_delta);
            if current_kv + delta_ids.len() >= total_length {
                eprintln!("[chat] Context full. Run /reset to start a new conversation.");
                continue;
            }
            let out = model.prefill_append(&delta_ids)?;
            token_ids.extend_from_slice(&turn_delta);
            out
        };
        let remaining = total_length.saturating_sub(model.kv_len());
        let limit = args.max_new_tokens.min(remaining);
        if limit == 0 {
            eprintln!("[chat] Context full. Run /reset to continue.");
            continue;
        }
        let outcome = run_qwen35_turn(
            &model,
            &tokenizer,
            initial_logits,
            &mut token_ids,
            limit,
            total_length,
            use_mtp,
            effective_draft_tokens,
            sampling,
            &stop_tokens,
            true,
            true,
            &mut rng,
        )?;
        println!();
        let _ = io::stdout().flush();
        turn_count += 1;
        total_generated += outcome.generated.len();
        total_decode_s += outcome.decode_seconds;
        total_verify += outcome.verify_steps;
        total_accepted += outcome.total_accepted;
        let tps = if outcome.decode_seconds > 0.0 {
            outcome.generated.len() as f64 / outcome.decode_seconds
        } else {
            0.0
        };
        if outcome.verify_steps > 0 {
            let acc = outcome.total_accepted as f64 / outcome.verify_steps as f64;
            if crate::ui::ui_enabled() {
                crate::ui::print_chat_turn_footer(
                    outcome.generated.len(),
                    tps,
                    model.kv_len(),
                    total_length,
                    Some(&format!("accept {acc:.2}/{effective_draft_tokens}")),
                );
            } else {
                eprintln!(
                    "[{} tok | {tps:.1} tok/s | accept {acc:.2}/{effective_draft_tokens} | kv {}/{total_length}]",
                    outcome.generated.len(),
                    model.kv_len(),
                );
            }
        } else if crate::ui::ui_enabled() {
            crate::ui::print_chat_turn_footer(
                outcome.generated.len(),
                tps,
                model.kv_len(),
                total_length,
                None,
            );
        } else {
            eprintln!(
                "[{} tok | {tps:.1} tok/s | kv {}/{total_length}]",
                outcome.generated.len(),
                model.kv_len(),
            );
        }
    }
    Ok(())
}

pub fn run_chat(args: ChatArgs) -> Result<()> {
    let sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
        min_p: args.min_p,
        presence_penalty: args.presence_penalty,
        frequency_penalty: args.frequency_penalty,
    };
    sampling.validate()?;
    let mut resolved_speculative = match args.speculative.trim().to_ascii_lowercase().as_str() {
        "none" if args.draft_model.is_some() => "draft",
        "none" => "none",
        "suffix" => "suffix",
        "draft" => "draft",
        "dflash" => "dflash",
        "mtp" => "mtp",
        other => {
            bail!("Unsupported --speculative mode `{other}` (use none, suffix, draft, dflash, or mtp)")
        }
    };
    if matches!(resolved_speculative, "draft" | "dflash") && args.draft_model.is_none() {
        bail!("--speculative {resolved_speculative} requires --draft-model <path-or-hf-id>");
    }
    let (resolved_base, _, _) = resolve_model(
        &args.base,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    let raw_cfg = read_config_value(&resolved_base)?;
    if is_qwen35_raw_config(&raw_cfg) {
        return run_chat_qwen35(args, &resolved_base, raw_cfg);
    }
    if resolved_speculative == "mtp" {
        bail!("--speculative mtp is only supported for Qwen 3.5 Dense models with built-in mtp.* tensors");
    }
    let config = read_config(&resolved_base)?;
    let draft_resolved: Option<(PathBuf, crate::config::ModelConfig, Option<DFlashConfig>)> =
        if matches!(resolved_speculative, "draft" | "dflash") {
            let spec = args.draft_model.as_deref().unwrap();
            let (draft_path, _, _) = resolve_model(spec, None, args.cache_dir.as_deref(), None)?;
            let draft_config = read_config(&draft_path)?;
            if draft_config.vocab_size != config.vocab_size {
                bail!(
                    "Draft model vocab_size ({}) does not match target vocab_size ({})",
                    draft_config.vocab_size,
                    config.vocab_size
                );
            }
            let dflash_cfg = parse_dflash_config(&draft_config, &config)?;
            if resolved_speculative == "dflash" && dflash_cfg.is_none() {
                bail!("--speculative dflash requires a DFlashDraftModel checkpoint");
            }
            if dflash_cfg.is_some() {
                resolved_speculative = "dflash";
            }
            Some((draft_path, draft_config, dflash_cfg))
        } else {
            None
        };
    let effective_draft_tokens = match args.draft_tokens {
        Some(value) => value,
        None if resolved_speculative == "dflash" => 7,
        None => 5,
    };
    if resolved_speculative != "none" && !(1..=15).contains(&effective_draft_tokens) {
        bail!("--draft-tokens must be between 1 and 15");
    }

    let mut tokenizer = crate::gguf::load_tokenizer_from_base(&resolved_base)?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let template_name = detect_chat_template(
        Some(&resolved_base),
        config.raw["model_type"].as_str().unwrap_or("llama"),
        &tokenizer,
        &args.chat_template,
    )?;
    let mut stop_tokens = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    if let Some(turn_stop) = turn_stop_token_id(&template_name, &tokenizer) {
        if !stop_tokens.contains(&turn_stop) {
            stop_tokens.push(turn_stop);
        }
    }

    let max_ctx = match draft_resolved {
        Some((_, ref draft_config, _)) => config
            .max_position_embeddings
            .min(draft_config.max_position_embeddings),
        None => config.max_position_embeddings,
    };
    let total_length = args.length.min(max_ctx).max(64);
    let (adapter_weights, mut rank, mut alpha, mut targets) = match args.adapter {
        Some(ref path) => {
            let (weights, adapter_rank, adapter_alpha, adapter_targets) =
                load_adapter_metadata(path)?;
            (Some(weights), adapter_rank, Some(adapter_alpha), Some(adapter_targets))
        }
        None => (None, 0usize, None, None),
    };
    let nf4 = args.nf4;
    let bf16 = nf4;
    let flash = nf4;
    if nf4 && rank == 0 {
        rank = 1;
        alpha = Some(1.0);
        targets = Some(vec!["q_proj".into()]);
    }
    let dummy_lora = args.adapter.is_none() && rank > 0;
    let mut host_embeddings = args.host_embeddings;
    let mut stream_embeddings = false;
    let mut host_layers = args.host_layers.unwrap_or(0);
    let mut async_checkpoints = false;
    let mut activation_storage = if nf4 { "bf16" } else { "gpu" };
    if nf4 {
        let target_arg = targets.as_ref().map(|list| list.join(","));
        let plan_info = auto_fit(
            &config,
            1,
            total_length,
            rank,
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
            host_embeddings = args.host_embeddings || rec.host_embeddings;
            stream_embeddings = rec.stream_embeddings;
            host_layers = args.host_layers.unwrap_or(rec.host_layers);
            async_checkpoints = rec.async_checkpoints;
        }
    }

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
            checkpoint_blocks: nf4,
            activation_storage,
            host_embeddings,
            stream_embeddings,
            host_layers,
            async_checkpoints,
            backend: &args.backend,
            graph: false,
            quantize_lm_head: nf4 && args.quantize_lm_head,
            kv_cache_quant: &args.kv_cache_quant,
            lib_override: args.lib_override.as_deref(),
            ..Default::default()
        },
        None,
    )?;
    if dummy_lora {
        decoder.set_lora_enabled(false)?;
    }

    let mut drafter: Option<Box<dyn Drafter>> = match resolved_speculative {
        "suffix" => Some(Box::new(SuffixDrafter::default())),
        "dflash" => {
            let (draft_path, draft_config, dflash_cfg) = draft_resolved.unwrap();
            let dflash_cfg = dflash_cfg.unwrap();
            let use_nf4 = nf4 && std::env::var("SWAGE_DFLASH_BF16").as_deref() != Ok("1");
            let dflash_model = DFlashModel::load_with_adapter(
                &decoder,
                &draft_path,
                &draft_config,
                &dflash_cfg,
                total_length,
                use_nf4,
                args.draft_adapter.as_deref(),
            )?;
            Some(Box::new(DFlashDrafter::new(dflash_model)))
        }
        "draft" => {
            let (draft_path, draft_config, _) = draft_resolved.unwrap();
            let draft_targets = vec!["q_proj".to_string()];
            let draft_decoder = Decoder::new(
                &draft_config,
                1,
                total_length,
                DecoderOptions {
                    rank: 1,
                    alpha: Some(1.0),
                    targets: Some(&draft_targets),
                    base: Some(&draft_path),
                    bf16: true,
                    flash: true,
                    nf4: true,
                    checkpoint_blocks: true,
                    activation_storage: "bf16",
                    backend: &args.backend,
                    graph: false,
                    quantize_lm_head: args.quantize_lm_head,
                    lib_override: args.lib_override.as_deref(),
                    ..Default::default()
                },
                None,
            )?;
            draft_decoder.set_lora_enabled(false)?;
            Some(Box::new(ModelDrafter::new(draft_decoder)))
        }
        _ => None,
    };

    let interactive = io::stdin().is_terminal();
    let spec_label = drafter
        .as_ref()
        .map(|active| active.mode_name())
        .unwrap_or("none");
    if crate::ui::ui_enabled() {
        crate::ui::print_chat_header(
            &args.base,
            "decoder",
            &template_name,
            spec_label,
            total_length,
        );
    } else {
        eprintln!(
            "[chat] Ready ({}, template={}, spec={spec_label}, ctx={total_length}). Commands: /help, /reset, /stats, /quit, /exit",
            args.base,
            template_name,
        );
    }

    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut token_ids: Vec<i32> = Vec::new();
    let mut total_generated = 0usize;
    let mut total_decode_s = 0.0f64;
    let mut total_verify = 0usize;
    let mut total_accepted = 0usize;
    let mut total_fallback = 0usize;
    let mut turn_count = 0usize;
    let stdin = io::stdin();
    let mut handle = stdin.lock();
    let mut line = String::new();

    loop {
        if interactive {
            eprint!("\n> ");
            let _ = io::stderr().flush();
        }
        line.clear();
        let read_bytes = handle.read_line(&mut line)?;
        if read_bytes == 0 {
            break;
        }
        let user_text = line.trim();
        if user_text.is_empty() {
            continue;
        }
        match user_text {
            "/quit" | "/exit" => break,
            "/help" => {
                eprintln!("[chat] Commands: /help, /reset, /stats, /quit, /exit");
                continue;
            }
            "/reset" => {
                let _ = decoder.kv_truncate(0);
                token_ids.clear();
                turn_count = 0;
                total_generated = 0;
                total_decode_s = 0.0;
                total_verify = 0;
                total_accepted = 0;
                total_fallback = 0;
                eprintln!("[chat] Conversation and KV-cache reset.");
                continue;
            }
            "/stats" => {
                let avg_tps = if total_decode_s > 0.0 {
                    total_generated as f64 / total_decode_s
                } else {
                    0.0
                };
                if total_verify > 0 {
                    let avg_acc = total_accepted as f64 / total_verify as f64;
                    eprintln!(
                        "[stats] turns={turn_count} gen={total_generated} tok avg={avg_tps:.1} tok/s accept={avg_acc:.2}/{effective_draft_tokens} fallback={total_fallback} kv={}/{}",
                        decoder.kv_len(),
                        total_length,
                    );
                } else {
                    eprintln!(
                        "[stats] turns={turn_count} gen={total_generated} tok avg={avg_tps:.1} tok/s kv={}/{}",
                        decoder.kv_len(),
                        total_length,
                    );
                }
                continue;
            }
            cmd if cmd.starts_with('/') => {
                eprintln!("[chat] Unknown command `{cmd}`. Type /help for commands.");
                continue;
            }
            _ => {}
        }

        let initial_logits = if turn_count == 0 {
            let mut messages = Vec::new();
            if let Some(ref system_text) = args.system {
                messages.push(json!({"role": "system", "content": system_text}));
            }
            messages.push(json!({"role": "user", "content": user_text}));
            let prompt_ids = encode_chat_prompt_with_options(
                &serde_json::Value::Array(messages),
                &tokenizer,
                primary_eos,
                &template_name,
                args.no_think,
            )?;
            if prompt_ids.len() >= total_length {
                eprintln!(
                    "[chat] Prompt ({} tokens) exceeds context length {total_length}.",
                    prompt_ids.len()
                );
                continue;
            }
            let logits = decoder.prefill(&prompt_ids)?;
            if let Some(ref mut active_drafter) = drafter {
                active_drafter.prefill(&prompt_ids)?;
            }
            token_ids = prompt_ids;
            logits
        } else {
            let current_kv = decoder.kv_len();
            let mut delta_ids: Vec<i32> = if current_kv < token_ids.len() {
                token_ids[current_kv..].to_vec()
            } else {
                Vec::new()
            };
            let turn_delta = encode_chat_turn_delta(
                user_text,
                &tokenizer,
                primary_eos,
                &template_name,
                args.no_think,
                true,
            )?;
            delta_ids.extend_from_slice(&turn_delta);
            if current_kv + delta_ids.len() >= total_length {
                eprintln!(
                    "[chat] Context full ({}/{total_length}). Run /reset to start a new conversation.",
                    current_kv + delta_ids.len()
                );
                continue;
            }
            if let Some(ref mut active_drafter) = drafter {
                active_drafter.flush_before_target_append(&decoder)?;
            }
            let logits = decoder.prefill_append(&delta_ids)?;
            if let Some(ref mut active_drafter) = drafter {
                active_drafter.on_target_appended(&delta_ids)?;
            }
            token_ids.extend_from_slice(&turn_delta);
            logits
        };

        let remaining = total_length.saturating_sub(decoder.kv_len());
        let limit = args.max_new_tokens.min(remaining);
        if limit == 0 {
            eprintln!("[chat] Context full. Run /reset to continue.");
            continue;
        }
        let outcome = run_generation_turn(
            &decoder,
            drafter.as_mut(),
            &tokenizer,
            initial_logits,
            &mut token_ids,
            limit,
            total_length,
            effective_draft_tokens,
            sampling,
            &stop_tokens,
            true,
            true,
            &mut rng,
        )?;
        println!();
        let _ = io::stdout().flush();

        turn_count += 1;
        total_generated += outcome.generated.len();
        total_decode_s += outcome.decode_seconds;
        total_verify += outcome.verify_steps;
        total_accepted += outcome.total_accepted;
        total_fallback += outcome.fallback_decode_tokens;
        let tps = if outcome.decode_seconds > 0.0 {
            outcome.generated.len() as f64 / outcome.decode_seconds
        } else {
            0.0
        };
        if outcome.verify_steps > 0 {
            let acc = outcome.total_accepted as f64 / outcome.verify_steps as f64;
            if crate::ui::ui_enabled() {
                crate::ui::print_chat_turn_footer(
                    outcome.generated.len(),
                    tps,
                    decoder.kv_len(),
                    total_length,
                    Some(&format!(
                        "accept {acc:.2}/{effective_draft_tokens} fb {}",
                        outcome.fallback_decode_tokens
                    )),
                );
            } else {
                eprintln!(
                    "[{} tok | {tps:.1} tok/s | accept {acc:.2}/{effective_draft_tokens} | fb {} | kv {}/{total_length}]",
                    outcome.generated.len(),
                    outcome.fallback_decode_tokens,
                    decoder.kv_len(),
                );
            }
        } else if crate::ui::ui_enabled() {
            crate::ui::print_chat_turn_footer(
                outcome.generated.len(),
                tps,
                decoder.kv_len(),
                total_length,
                None,
            );
        } else {
            eprintln!(
                "[{} tok | {tps:.1} tok/s | kv {}/{total_length}]",
                outcome.generated.len(),
                decoder.kv_len(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn multiturn_prefill_append_with_dflash_matches_full_prefill() {
        use half::bf16;
        use safetensors::tensor::{Dtype, TensorView};

        let root = std::env::temp_dir().join(format!("swage-chat-mt-{}", std::process::id()));
        let draft_dir = root.join("draft");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&draft_dir).unwrap();

        let hidden_size = 256usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 128usize;
        let query_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let intermediate = 512usize;
        let vocab = 64usize;
        let target_layers = 4usize;
        let draft_layers = 2usize;
        let tap_ids = [1i32, 2i32];

        let target_config = crate::config::parse_config(json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": hidden_size,
            "head_dim": head_dim,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "intermediate_size": intermediate,
            "num_hidden_layers": target_layers,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "eos_token_id": 0,
        }))
        .unwrap();
        let exporter = Decoder::new(
            &target_config,
            1,
            128,
            DecoderOptions {
                seed: 55,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        exporter.export(&root, &target_config, "tiny-chat").unwrap();
        drop(exporter);
        let loaded_target_config = crate::config::read_config(&root).unwrap();

        let draft_config = crate::config::parse_config(json!({
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": hidden_size,
            "head_dim": head_dim,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "intermediate_size": intermediate,
            "num_hidden_layers": draft_layers,
            "num_target_layers": target_layers,
            "block_size": 4,
            "dflash_config": {
                "mask_token_id": 31,
                "target_layer_ids": tap_ids
            },
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "rope_theta": 10000.0
        }))
        .unwrap();
        let make_bf16 = |shape: Vec<usize>, seed: &mut u64| -> (Vec<usize>, Vec<u8>) {
            let count: usize = shape.iter().product();
            let mut raw = Vec::with_capacity(count * 2);
            for _ in 0..count {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let weight_val = (((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * 0.02;
                raw.extend_from_slice(&bf16::from_f32(weight_val).to_le_bytes());
            }
            (shape, raw)
        };
        let make_ones = |dim: usize| -> (Vec<usize>, Vec<u8>) {
            let mut raw = Vec::with_capacity(dim * 2);
            for _ in 0..dim {
                raw.extend_from_slice(&bf16::from_f32(1.0).to_le_bytes());
            }
            (vec![dim], raw)
        };
        let mut seed = 909u64;
        let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let (fc_shape, fc_raw) = make_bf16(vec![hidden_size, tap_ids.len() * hidden_size], &mut seed);
        entries.push(("fc.weight".into(), fc_shape, fc_raw));
        let (hn_shape, hn_raw) = make_ones(hidden_size);
        entries.push(("hidden_norm.weight".into(), hn_shape, hn_raw));
        for layer in 0..draft_layers {
            let (in_shape, in_raw) = make_ones(hidden_size);
            entries.push((format!("layers.{layer}.input_layernorm.weight"), in_shape, in_raw));
            for (name, shape) in [
                ("self_attn.q_proj.weight", vec![query_dim, hidden_size]),
                ("self_attn.k_proj.weight", vec![kv_dim, hidden_size]),
                ("self_attn.v_proj.weight", vec![kv_dim, hidden_size]),
                ("self_attn.o_proj.weight", vec![hidden_size, query_dim]),
                ("mlp.gate_proj.weight", vec![intermediate, hidden_size]),
                ("mlp.up_proj.weight", vec![intermediate, hidden_size]),
                ("mlp.down_proj.weight", vec![hidden_size, intermediate]),
            ] {
                let (mat_shape, mat_raw) = make_bf16(shape, &mut seed);
                entries.push((format!("layers.{layer}.{name}"), mat_shape, mat_raw));
            }
            for norm_name in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                let (norm_shape, norm_raw) = make_ones(head_dim);
                entries.push((format!("layers.{layer}.{norm_name}"), norm_shape, norm_raw));
            }
            let (post_shape, post_raw) = make_ones(hidden_size);
            entries.push((
                format!("layers.{layer}.post_attention_layernorm.weight"),
                post_shape,
                post_raw,
            ));
        }
        let (fn_shape, fn_raw) = make_ones(hidden_size);
        entries.push(("norm.weight".into(), fn_shape, fn_raw));
        let views: Vec<(String, TensorView<'_>)> = entries
            .iter()
            .map(|(name, shape, raw)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::BF16, shape.clone(), raw.as_slice()).unwrap(),
                )
            })
            .collect();
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )
        .unwrap();
        fs::write(draft_dir.join("model.safetensors"), serialized).unwrap();

        let targets = vec!["q_proj".to_string()];
        let decoder = Decoder::new(
            &loaded_target_config,
            1,
            128,
            DecoderOptions {
                rank: 1,
                alpha: Some(1.0),
                targets: Some(&targets),
                base: Some(&root),
                bf16: true,
                flash: true,
                nf4: true,
                checkpoint_blocks: true,
                activation_storage: "bf16",
                backend: "native",
                graph: false,
                quantize_lm_head: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        decoder.set_lora_enabled(false).unwrap();
        let dflash_cfg = parse_dflash_config(&draft_config, &target_config).unwrap().unwrap();
        let mut dflash = DFlashModel::load(&decoder, &draft_dir, &draft_config, &dflash_cfg, 128, true).unwrap();

        let turn1 = vec![2i32, 3, 4, 5];
        let turn2 = vec![6i32, 7, 8, 9, 10];
        let _ = decoder.prefill(&turn1).unwrap();
        dflash.reset().unwrap();
        let _ = dflash.step_greedy(&decoder, turn1.len(), &[11, 31, 31, 31]).unwrap();
        // Flush nothing pending, then append turn2 and draft again.
        let append_logits = decoder.prefill_append(&turn2).unwrap();
        let append_draft = dflash.step_greedy(&decoder, turn2.len(), &[12, 31, 31, 31]).unwrap();

        let mut full_prompt = turn1.clone();
        full_prompt.extend_from_slice(&turn2);
        let full_logits = decoder.prefill(&full_prompt).unwrap();
        dflash.reset().unwrap();
        let full_draft = dflash.step_greedy(&decoder, full_prompt.len(), &[12, 31, 31, 31]).unwrap();

        let max_diff = append_logits
            .iter()
            .zip(full_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 5e-2, "prefill_append diff={max_diff}");
        assert_eq!(append_draft, full_draft);

        let _ = fs::remove_dir_all(&root);
    }
}
