//! Greedy and sampled autoregressive generation with native CUDA and no PyTorch.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::chat_template::{
    detect_chat_template, encode_chat_prompt_with_options, turn_stop_token_id,
};
use crate::config::{
    is_qwen35_raw_config, parse_dflash_config, parse_qwen35_config, read_config,
    read_config_value, DFlashConfig,
};
use crate::decoder::{DFlashModel, Decoder, DecoderOptions};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;
use crate::qwen35::Qwen35Model;
use crate::speculative::{
    apply_sampling_penalties, sampling_sparse, verify_proposal, AdaptiveFallback, DFlashDrafter,
    DraftProposal, Drafter, ModelDrafter, SamplingParams, SuffixDrafter,
};
use crate::structured::{
    load_cli_response_format, StructuredConstraint, StructuredEngine,
};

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
    pub repeat_penalty: f64,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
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
    pub no_think: bool,
    pub system: Option<String>,
    pub chat_template: String,
    pub quantize_lm_head: bool,
    pub kv_cache_quant: String,
    pub cpu_moe_layers: usize,
    pub speculative: String,
    pub draft_model: Option<String>,
    pub draft_adapter: Option<PathBuf>,
    pub draft_tokens: Option<usize>,
    pub json_object: bool,
    pub json_schema: Option<String>,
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
    pub speculative_mode: Option<String>,
    pub draft_model: Option<String>,
    pub draft_tokens: usize,
    pub verify_steps: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub mean_accepted_tokens: f64,
    pub tokens_per_verify: f64,
    pub fallback_decode_tokens: usize,
    pub torch_imported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_cache_hits: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_cache_misses: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_cache_hit_rate: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct TopLogprobItem {
    pub token_id: u32,
    pub logprob: f32,
}

#[derive(Debug, Clone)]
pub struct TokenLogprobItem {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobItem>,
}

/// Compute exact log-softmax logprob for `chosen` plus the top `top_k` entries.
pub fn compute_token_logprob(logits: &[f32], chosen: usize, top_k: usize) -> TokenLogprobItem {
    if logits.is_empty() {
        return TokenLogprobItem {
            token_id: chosen as u32,
            logprob: f32::NEG_INFINITY,
            top_logprobs: Vec::new(),
        };
    }
    let mut max_logit = f32::NEG_INFINITY;
    for &value in logits {
        if value.is_finite() && value > max_logit {
            max_logit = value;
        }
    }
    let mut sum_exp = 0.0f64;
    for &value in logits {
        if value.is_finite() {
            sum_exp += f64::from(value - max_logit).exp();
        }
    }
    let log_z = f64::from(max_logit) + sum_exp.ln();
    let chosen_val = logits.get(chosen).copied().unwrap_or(f32::NEG_INFINITY);
    let chosen_logprob = if chosen_val.is_finite() {
        (f64::from(chosen_val) - log_z) as f32
    } else {
        f32::NEG_INFINITY
    };
    let mut top_logprobs = Vec::new();
    if top_k > 0 {
        let mut pairs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, &value)| value.is_finite())
            .map(|(idx, &value)| (idx, value))
            .collect();
        let keep = top_k.min(pairs.len());
        pairs.select_nth_unstable_by(keep.saturating_sub(1), |left, right| {
            right.1.total_cmp(&left.1).then_with(|| left.0.cmp(&right.0))
        });
        pairs.truncate(keep);
        pairs.sort_by(|left, right| right.1.total_cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        top_logprobs = pairs
            .into_iter()
            .map(|(idx, value)| TopLogprobItem {
                token_id: idx as u32,
                logprob: (f64::from(value) - log_z) as f32,
            })
            .collect();
    }
    TokenLogprobItem {
        token_id: chosen as u32,
        logprob: chosen_logprob,
        top_logprobs,
    }
}

#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub generated: Vec<u32>,
    pub completion: String,
    pub stop_reason: String,
    pub decode_seconds: f64,
    pub verify_steps: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub fallback_decode_tokens: usize,
    pub logprobs: Vec<TokenLogprobItem>,
}

#[cfg(test)]
pub fn sample_next_token(
    logits: &[f32],
    temperature: f64,
    top_k: usize,
    top_p: f64,
    rng: &mut ChaCha8Rng,
) -> Result<usize> {
    let sampling = SamplingParams {
        temperature,
        top_k,
        top_p,
        repeat_penalty: 1.0,
        ..SamplingParams::default()
    };
    Ok(sampling_sparse(logits, sampling)?.sample(rng))
}

pub fn sample_next_token_with_history(
    logits: &[f32],
    history: &[i32],
    sampling: SamplingParams,
    rng: &mut ChaCha8Rng,
) -> Result<usize> {
    if sampling.has_penalties() {
        let mut adjusted = logits.to_vec();
        apply_sampling_penalties(&mut adjusted, history, sampling);
        Ok(sampling_sparse(&adjusted, sampling)?.sample(rng))
    } else {
        Ok(sampling_sparse(logits, sampling)?.sample(rng))
    }
}

pub(crate) fn emit_decoded_delta<F>(
    tokenizer: &Tokenizer,
    generated: &[u32],
    emitted_text: &mut String,
    stop_strings: &[String],
    stop_reason: &mut String,
    on_delta: &mut F,
) -> Result<bool>
where
    F: FnMut(&str) -> Result<bool>,
{
    let decoded = tokenizer
        .decode(generated, true)
        .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
    if !stop_strings.is_empty() {
        let mut earliest_cut: Option<usize> = None;
        for stop_text in stop_strings {
            if stop_text.is_empty() {
                continue;
            }
            if let Some(position) = decoded.find(stop_text.as_str()) {
                earliest_cut = Some(match earliest_cut {
                    Some(previous) => previous.min(position),
                    None => position,
                });
            }
        }
        if let Some(cut_position) = earliest_cut {
            if cut_position > emitted_text.len()
                && decoded.is_char_boundary(emitted_text.len())
                && decoded.is_char_boundary(cut_position)
            {
                let delta = &decoded[emitted_text.len()..cut_position];
                if !delta.is_empty() {
                    let _ = on_delta(delta)?;
                }
            }
            *emitted_text = decoded[..cut_position].to_string();
            *stop_reason = "stop".into();
            return Ok(true);
        }
        let max_stop_bytes = stop_strings
            .iter()
            .map(|stop_text| stop_text.len())
            .max()
            .unwrap_or(0);
        let holdback = max_stop_bytes.saturating_sub(1);
        let mut safe_end = decoded.len().saturating_sub(holdback);
        while safe_end > emitted_text.len() && !decoded.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        if safe_end > emitted_text.len() && decoded.is_char_boundary(emitted_text.len()) {
            let delta = &decoded[emitted_text.len()..safe_end];
            if !delta.is_empty() && !on_delta(delta)? {
                *stop_reason = "client_disconnect".into();
                return Ok(true);
            }
            *emitted_text = decoded[..safe_end].to_string();
        }
        return Ok(false);
    }
    if let Some(delta) = decoded.strip_prefix(emitted_text.as_str()) {
        if !delta.is_empty() && !on_delta(delta)? {
            *stop_reason = "client_disconnect".into();
            return Ok(true);
        }
        *emitted_text = decoded;
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
pub fn run_generation_turn(
    decoder: &Decoder,
    drafter: Option<&mut Box<dyn Drafter>>,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome> {
    run_generation_turn_with_callback(
        decoder,
        drafter,
        tokenizer,
        initial_logits,
        token_ids,
        limit,
        total_length,
        draft_tokens,
        sampling,
        stop_tokens,
        stop_on_eos,
        stream,
        &[],
        |delta| {
            print!("{delta}");
            let _ = io::stdout().flush();
            Ok(true)
        },
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_generation_turn_with_callback<F>(
    decoder: &Decoder,
    drafter: Option<&mut Box<dyn Drafter>>,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    stop_strings: &[String],
    on_delta: F,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome>
where
    F: FnMut(&str) -> Result<bool>,
{
    run_generation_turn_with_constraint(
        decoder,
        drafter,
        tokenizer,
        initial_logits,
        token_ids,
        limit,
        total_length,
        draft_tokens,
        sampling,
        stop_tokens,
        stop_on_eos,
        stream,
        stop_strings,
        None,
        on_delta,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_generation_turn_with_constraint<F>(
    decoder: &Decoder,
    drafter: Option<&mut Box<dyn Drafter>>,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    stop_strings: &[String],
    constraint: Option<&mut StructuredConstraint>,
    on_delta: F,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome>
where
    F: FnMut(&str) -> Result<bool>,
{
    run_generation_turn_with_options(
        decoder,
        drafter,
        tokenizer,
        initial_logits,
        token_ids,
        limit,
        total_length,
        draft_tokens,
        sampling,
        stop_tokens,
        stop_on_eos,
        stream,
        stop_strings,
        constraint,
        None,
        on_delta,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_generation_turn_with_options<F>(
    decoder: &Decoder,
    drafter: Option<&mut Box<dyn Drafter>>,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    stop_strings: &[String],
    constraint: Option<&mut StructuredConstraint>,
    collect_top_logprobs: Option<usize>,
    mut on_delta: F,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome>
where
    F: FnMut(&str) -> Result<bool>,
{
    sampling.validate()?;
    let vocab_size = decoder.vocab;
    let mut generated: Vec<u32> = Vec::new();
    let mut logprobs: Vec<TokenLogprobItem> = Vec::new();
    let mut emitted_text = String::new();
    let mut stop_reason = "length".to_string();
    let mut verify_steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut fallback_decode_tokens = 0usize;
    let effective_drafter = if collect_top_logprobs.is_some() {
        None
    } else {
        drafter
    };

    let mut emit_token = |token_id: usize,
                          token_ids: &mut Vec<i32>,
                          generated: &mut Vec<u32>,
                          emitted_text: &mut String,
                          stop_reason: &mut String|
     -> Result<bool> {
        if stop_on_eos && stop_tokens.contains(&token_id) {
            *stop_reason = "eos".into();
            return Ok(true);
        }
        token_ids.push(token_id as i32);
        generated.push(token_id as u32);
        if stream || !stop_strings.is_empty() {
            if emit_decoded_delta(
                tokenizer,
                generated,
                emitted_text,
                stop_strings,
                stop_reason,
                &mut on_delta,
            )? {
                return Ok(true);
            }
        }
        Ok(generated.len() >= limit)
    };

    let decode_started = Instant::now();
    if let Some(active_constraint) = constraint {
        let mut logits = initial_logits;
        let mut active_drafter = effective_drafter;
        for step_index in 0..limit {
            let Some(next_token) = active_constraint.sample_next(
                &logits,
                token_ids,
                stop_tokens,
                sampling,
                rng,
            )?
            else {
                stop_reason = "eos".into();
                break;
            };
            if stop_on_eos
                && (stop_tokens.contains(&next_token) || active_constraint.is_eos_token(next_token))
            {
                stop_reason = "eos".into();
                break;
            }
            if let Some(top_k) = collect_top_logprobs {
                logprobs.push(compute_token_logprob(&logits, next_token, top_k));
            }
            let stopped = emit_token(
                next_token,
                token_ids,
                &mut generated,
                &mut emitted_text,
                &mut stop_reason,
            )?;
            let decoded_for_think = if active_constraint.waiting_for_close_think() {
                tokenizer
                    .decode(&generated, true)
                    .map_err(|error| anyhow::anyhow!("Decode error: {error}"))?
            } else {
                String::new()
            };
            let grammar_stopped = active_constraint.commit_token(next_token, &decoded_for_think)?;
            if grammar_stopped {
                if !stopped {
                    stop_reason = "eos".into();
                }
                break;
            }
            if stopped {
                break;
            }
            if step_index + 1 < limit && decoder.kv_len() < total_length {
                let uses_taps = active_drafter
                    .as_ref()
                    .map(|item| item.uses_target_taps())
                    .unwrap_or(false);
                logits = if uses_taps {
                    decoder.decode_step_append_tap(next_token as i32)?
                } else {
                    decoder.decode_step(next_token as i32)?
                };
                if let Some(ref mut item) = active_drafter {
                    item.on_fallback_token(next_token as i32)?;
                }
            }
        }
    } else if let Some(active_drafter) = effective_drafter {
        let mut fallback = AdaptiveFallback::new(active_drafter.supports_adaptive_fallback());
        let first_token =
            sample_next_token_with_history(&initial_logits, token_ids, sampling, rng)?;
        let mut stopped = emit_token(
            first_token,
            token_ids,
            &mut generated,
            &mut emitted_text,
            &mut stop_reason,
        )?;
        let mut cur_token = first_token as i32;

        while !stopped {
            let remaining = limit - generated.len();
            if remaining == 1 || decoder.kv_len() + 1 >= total_length {
                let final_logits = if active_drafter.uses_target_taps() {
                    decoder.decode_step_append_tap(cur_token)?
                } else {
                    decoder.decode_step(cur_token)?
                };
                let final_token =
                    sample_next_token_with_history(&final_logits, token_ids, sampling, rng)?;
                let _ = emit_token(
                    final_token,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
                active_drafter.on_fallback_token(cur_token)?;
                break;
            }

            if fallback.should_bypass() {
                let next_logits = if active_drafter.uses_target_taps() {
                    decoder.decode_step_append_tap(cur_token)?
                } else {
                    decoder.decode_step(cur_token)?
                };
                let next_token =
                    sample_next_token_with_history(&next_logits, token_ids, sampling, rng)?;
                active_drafter.on_fallback_token(cur_token)?;
                fallback.consume_bypass_token();
                stopped = emit_token(
                    next_token,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
                cur_token = next_token as i32;
                continue;
            }

            let max_k = draft_tokens
                .min(remaining - 1)
                .min(total_length.saturating_sub(decoder.kv_len() + 1));
            if max_k == 0 {
                let next_logits = if active_drafter.uses_target_taps() {
                    decoder.decode_step_append_tap(cur_token)?
                } else {
                    decoder.decode_step(cur_token)?
                };
                let next_token =
                    sample_next_token_with_history(&next_logits, token_ids, sampling, rng)?;
                active_drafter.on_fallback_token(cur_token)?;
                stopped = emit_token(
                    next_token,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
                cur_token = next_token as i32;
                continue;
            }
            let base_kv_len = decoder.kv_len();
            let greedy_no_penalty =
                sampling.is_greedy() && (sampling.repeat_penalty - 1.0).abs() <= 1e-6;
            let (drafted_tokens, accepted_count, bonus_token) = if greedy_no_penalty {
                if let Some((drafted, greedy_ids)) =
                    active_drafter.draft_and_verify_greedy(decoder, cur_token, max_k)?
                {
                    let mut accepted = 0usize;
                    for i in 0..drafted.len() {
                        if greedy_ids[i] == drafted[i] {
                            accepted += 1;
                        } else {
                            break;
                        }
                    }
                    (drafted, accepted, greedy_ids[accepted])
                } else {
                    let proposal = active_drafter.draft(decoder, token_ids, max_k, sampling, rng)?;
                    if proposal.tokens.is_empty() {
                        let next_logits = if active_drafter.uses_target_taps() {
                            decoder.decode_step_append_tap(cur_token)?
                        } else {
                            decoder.decode_step(cur_token)?
                        };
                        let next_token = sample_next_token_with_history(
                            &next_logits,
                            token_ids,
                            sampling,
                            rng,
                        )?;
                        active_drafter.on_fallback_token(cur_token)?;
                        stopped = emit_token(
                            next_token,
                            token_ids,
                            &mut generated,
                            &mut emitted_text,
                            &mut stop_reason,
                        )?;
                        cur_token = next_token as i32;
                        continue;
                    }
                    let drafted_count = proposal.tokens.len();
                    let mut verify_ids = Vec::with_capacity(drafted_count + 1);
                    verify_ids.push(cur_token);
                    verify_ids.extend_from_slice(&proposal.tokens);
                    let (accepted, bonus) = if decoder.has_verify_step_greedy() {
                        let greedy_ids = decoder.verify_step_greedy(&verify_ids)?;
                        let mut count = 0usize;
                        for i in 0..drafted_count {
                            if greedy_ids[i] == proposal.tokens[i] {
                                count += 1;
                            } else {
                                break;
                            }
                        }
                        (count, greedy_ids[count])
                    } else {
                        let all_logits = decoder.verify_step(&verify_ids)?;
                        verify_proposal(
                            &proposal,
                            &all_logits,
                            vocab_size,
                            token_ids,
                            sampling,
                            rng,
                        )?
                    };
                    (proposal.tokens, accepted, bonus)
                }
            } else {
                let proposal = active_drafter.draft(decoder, token_ids, max_k, sampling, rng)?;
                if proposal.tokens.is_empty() {
                    let next_logits = if active_drafter.uses_target_taps() {
                        decoder.decode_step_append_tap(cur_token)?
                    } else {
                        decoder.decode_step(cur_token)?
                    };
                    let next_token =
                        sample_next_token_with_history(&next_logits, token_ids, sampling, rng)?;
                    active_drafter.on_fallback_token(cur_token)?;
                    stopped = emit_token(
                        next_token,
                        token_ids,
                        &mut generated,
                        &mut emitted_text,
                        &mut stop_reason,
                    )?;
                    cur_token = next_token as i32;
                    continue;
                }
                let drafted_count = proposal.tokens.len();
                let mut verify_ids = Vec::with_capacity(drafted_count + 1);
                verify_ids.push(cur_token);
                verify_ids.extend_from_slice(&proposal.tokens);
                let all_logits = decoder.verify_step(&verify_ids)?;
                let (accepted, bonus) = verify_proposal(
                    &proposal,
                    &all_logits,
                    vocab_size,
                    token_ids,
                    sampling,
                    rng,
                )?;
                (proposal.tokens, accepted, bonus)
            };
            let drafted_count = drafted_tokens.len();
            verify_steps += 1;
            total_drafted += drafted_count;
            total_accepted += accepted_count;
            fallback.record_verify(accepted_count);

            for &accepted_id in &drafted_tokens[..accepted_count] {
                stopped = emit_token(
                    accepted_id as usize,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
                if stopped {
                    break;
                }
            }
            if !stopped {
                stopped = emit_token(
                    bonus_token as usize,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
            }
            decoder.kv_truncate(base_kv_len + 1 + accepted_count)?;
            active_drafter.on_accept(
                &drafted_tokens[..accepted_count],
                bonus_token,
                accepted_count,
                drafted_count,
                base_kv_len,
            )?;
            cur_token = bonus_token;
        }
        fallback_decode_tokens = fallback.total_fallback_tokens;
    } else {
        let mut logits = initial_logits;
        for step_index in 0..limit {
            let next_token = sample_next_token_with_history(&logits, token_ids, sampling, rng)?;
            let is_eos = stop_on_eos && stop_tokens.contains(&next_token);
            if !is_eos {
                if let Some(top_k) = collect_top_logprobs {
                    logprobs.push(compute_token_logprob(&logits, next_token, top_k));
                }
            }
            let stopped = emit_token(
                next_token,
                token_ids,
                &mut generated,
                &mut emitted_text,
                &mut stop_reason,
            )?;
            if stopped {
                break;
            }
            if step_index + 1 < limit && decoder.kv_len() < total_length {
                logits = decoder.decode_step(next_token as i32)?;
            }
        }
    }
    let decode_seconds = decode_started.elapsed().as_secs_f64();
    let completion = if stop_reason == "stop" {
        emitted_text
    } else {
        let full_text = tokenizer
            .decode(&generated, true)
            .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
        if stream
            && !stop_strings.is_empty()
            && stop_reason != "client_disconnect"
            && full_text.len() > emitted_text.len()
            && full_text.is_char_boundary(emitted_text.len())
        {
            let tail = &full_text[emitted_text.len()..];
            if !tail.is_empty() {
                let _ = on_delta(tail)?;
            }
        }
        full_text
    };
    Ok(TurnOutcome {
        generated,
        completion,
        stop_reason,
        decode_seconds,
        verify_steps,
        total_drafted,
        total_accepted,
        fallback_decode_tokens,
        logprobs,
    })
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
    let raw_alpha = metadata
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .unwrap_or(rank as f64);
    let use_rslora = metadata
        .get("use_rslora")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let alpha = if use_rslora && rank > 0 {
        raw_alpha * (rank as f64).sqrt()
    } else {
        raw_alpha
    };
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

#[allow(clippy::too_many_arguments)]
pub fn run_qwen35_turn(
    model: &Qwen35Model,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    use_mtp: bool,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome> {
    run_qwen35_turn_with_callback(
        model,
        tokenizer,
        initial_logits,
        token_ids,
        limit,
        total_length,
        use_mtp,
        draft_tokens,
        sampling,
        stop_tokens,
        stop_on_eos,
        stream,
        &[],
        |delta| {
            print!("{delta}");
            let _ = io::stdout().flush();
            Ok(true)
        },
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_qwen35_turn_with_callback<F>(
    model: &Qwen35Model,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    use_mtp: bool,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    stop_strings: &[String],
    on_delta: F,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome>
where
    F: FnMut(&str) -> Result<bool>,
{
    run_qwen35_turn_with_constraint(
        model,
        tokenizer,
        initial_logits,
        token_ids,
        limit,
        total_length,
        use_mtp,
        draft_tokens,
        sampling,
        stop_tokens,
        stop_on_eos,
        stream,
        stop_strings,
        None,
        on_delta,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_qwen35_turn_with_constraint<F>(
    model: &Qwen35Model,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    use_mtp: bool,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    stop_strings: &[String],
    constraint: Option<&mut StructuredConstraint>,
    on_delta: F,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome>
where
    F: FnMut(&str) -> Result<bool>,
{
    run_qwen35_turn_with_options(
        model,
        tokenizer,
        initial_logits,
        token_ids,
        limit,
        total_length,
        use_mtp,
        draft_tokens,
        sampling,
        stop_tokens,
        stop_on_eos,
        stream,
        stop_strings,
        constraint,
        None,
        on_delta,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_qwen35_turn_with_options<F>(
    model: &Qwen35Model,
    tokenizer: &Tokenizer,
    initial_logits: Vec<f32>,
    token_ids: &mut Vec<i32>,
    limit: usize,
    total_length: usize,
    use_mtp: bool,
    draft_tokens: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    stop_on_eos: bool,
    stream: bool,
    stop_strings: &[String],
    constraint: Option<&mut StructuredConstraint>,
    collect_top_logprobs: Option<usize>,
    mut on_delta: F,
    rng: &mut ChaCha8Rng,
) -> Result<TurnOutcome>
where
    F: FnMut(&str) -> Result<bool>,
{
    sampling.validate()?;
    let mut generated: Vec<u32> = Vec::new();
    let mut logprobs: Vec<TokenLogprobItem> = Vec::new();
    let mut emitted_text = String::new();
    let mut stop_reason = "length".to_string();
    let mut verify_steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let effective_mtp = use_mtp && collect_top_logprobs.is_none();

    let mut emit_token = |token_id: usize,
                          token_ids: &mut Vec<i32>,
                          generated: &mut Vec<u32>,
                          emitted_text: &mut String,
                          stop_reason: &mut String|
     -> Result<bool> {
        if stop_on_eos && stop_tokens.contains(&token_id) {
            *stop_reason = "eos".into();
            return Ok(true);
        }
        token_ids.push(token_id as i32);
        generated.push(token_id as u32);
        if stream || !stop_strings.is_empty() {
            if emit_decoded_delta(
                tokenizer,
                generated,
                emitted_text,
                stop_strings,
                stop_reason,
                &mut on_delta,
            )? {
                return Ok(true);
            }
        }
        Ok(generated.len() >= limit)
    };

    let decode_started = Instant::now();
    if let Some(active_constraint) = constraint {
        let mut logits = initial_logits;
        for step_index in 0..limit {
            let Some(next_token) = active_constraint.sample_next(
                &logits,
                token_ids,
                stop_tokens,
                sampling,
                rng,
            )?
            else {
                stop_reason = "eos".into();
                break;
            };
            if stop_on_eos
                && (stop_tokens.contains(&next_token) || active_constraint.is_eos_token(next_token))
            {
                stop_reason = "eos".into();
                break;
            }
            if let Some(top_k) = collect_top_logprobs {
                logprobs.push(compute_token_logprob(&logits, next_token, top_k));
            }
            let stopped = emit_token(
                next_token,
                token_ids,
                &mut generated,
                &mut emitted_text,
                &mut stop_reason,
            )?;
            let decoded_for_think = if active_constraint.waiting_for_close_think() {
                tokenizer
                    .decode(&generated, true)
                    .map_err(|error| anyhow::anyhow!("Decode error: {error}"))?
            } else {
                String::new()
            };
            let grammar_stopped = active_constraint.commit_token(next_token, &decoded_for_think)?;
            if grammar_stopped {
                if !stopped {
                    stop_reason = "eos".into();
                }
                break;
            }
            if stopped {
                break;
            }
            if step_index + 1 < limit && model.kv_len() < total_length {
                logits = model.decode_step(next_token as i32)?;
            }
        }
    } else if effective_mtp {
        let first_token =
            sample_next_token_with_history(&initial_logits, token_ids, sampling, rng)?;
        let mut stopped = emit_token(
            first_token,
            token_ids,
            &mut generated,
            &mut emitted_text,
            &mut stop_reason,
        )?;
        let mut current_token = first_token as i32;
        let greedy_no_penalty = sampling.is_greedy() && !sampling.has_penalties();

        while !stopped {
            let remaining = limit - generated.len();
            let room = total_length.saturating_sub(model.kv_len() + 1);
            if remaining == 1 || room == 0 {
                let final_logits = model.decode_step(current_token)?;
                let final_token =
                    sample_next_token_with_history(&final_logits, token_ids, sampling, rng)?;
                let _ = emit_token(
                    final_token,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
                break;
            }
            let max_k = draft_tokens.min(remaining - 1).min(room);
            let (drafted_tokens, accepted_count, bonus_token) = if greedy_no_penalty {
                model.mtp_step_greedy(current_token, max_k)?
            } else {
                let mut drafted = Vec::with_capacity(max_k);
                let mut draft_dists = Vec::with_capacity(max_k);
                let mut draft_history = token_ids.clone();
                let mut prev_token = current_token;
                for step_index in 0..max_k {
                    let draft_logits = model.mtp_draft_logits(prev_token, step_index)?;
                    let dist = if sampling.has_penalties() {
                        let mut adjusted = draft_logits;
                        apply_sampling_penalties(&mut adjusted, &draft_history, sampling);
                        sampling_sparse(&adjusted, sampling)?
                    } else {
                        sampling_sparse(&draft_logits, sampling)?
                    };
                    let next_draft = dist.sample(rng) as i32;
                    drafted.push(next_draft);
                    draft_dists.push(dist);
                    draft_history.push(next_draft);
                    prev_token = next_draft;
                }
                let proposal = DraftProposal {
                    tokens: drafted.clone(),
                    distributions: Some(draft_dists),
                };
                let mut verify_ids = Vec::with_capacity(max_k + 1);
                verify_ids.push(current_token);
                verify_ids.extend_from_slice(&drafted);
                let all_logits = model.verify_step_logits(&verify_ids)?;
                let (accepted, bonus) = verify_proposal(
                    &proposal,
                    &all_logits,
                    model.vocab,
                    token_ids,
                    sampling,
                    rng,
                )?;
                model.mtp_commit(&drafted[..accepted], max_k)?;
                (drafted, accepted, bonus)
            };
            verify_steps += 1;
            total_drafted += drafted_tokens.len();
            total_accepted += accepted_count;

            for &accepted_id in &drafted_tokens[..accepted_count] {
                stopped = emit_token(
                    accepted_id as usize,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
                if stopped {
                    break;
                }
            }
            if !stopped {
                stopped = emit_token(
                    bonus_token as usize,
                    token_ids,
                    &mut generated,
                    &mut emitted_text,
                    &mut stop_reason,
                )?;
            }
            current_token = bonus_token;
        }
    } else {
        let mut logits = initial_logits;
        for step_index in 0..limit {
            let next_token = sample_next_token_with_history(&logits, token_ids, sampling, rng)?;
            let is_eos = stop_on_eos && stop_tokens.contains(&next_token);
            if !is_eos {
                if let Some(top_k) = collect_top_logprobs {
                    logprobs.push(compute_token_logprob(&logits, next_token, top_k));
                }
            }
            let stopped = emit_token(
                next_token,
                token_ids,
                &mut generated,
                &mut emitted_text,
                &mut stop_reason,
            )?;
            if stopped {
                break;
            }
            if step_index + 1 < limit && model.kv_len() < total_length {
                logits = model.decode_step(next_token as i32)?;
            }
        }
    }
    let decode_seconds = decode_started.elapsed().as_secs_f64();
    let completion = if stop_reason == "stop" {
        emitted_text
    } else {
        let full_text = tokenizer
            .decode(&generated, true)
            .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
        if stream
            && !stop_strings.is_empty()
            && stop_reason != "client_disconnect"
            && full_text.len() > emitted_text.len()
            && full_text.is_char_boundary(emitted_text.len())
        {
            let tail = &full_text[emitted_text.len()..];
            if !tail.is_empty() {
                let _ = on_delta(tail)?;
            }
        }
        full_text
    };
    Ok(TurnOutcome {
        generated,
        completion,
        stop_reason,
        decode_seconds,
        verify_steps,
        total_drafted,
        total_accepted,
        fallback_decode_tokens: 0,
        logprobs,
    })
}

fn generate_qwen35(args: GenerateArgs, resolved_base: &Path, raw_cfg: Value) -> Result<GenerateReport> {
    let spec_mode = args.speculative.trim().to_ascii_lowercase();
    if args.draft_model.is_some() || !matches!(spec_mode.as_str(), "none" | "mtp") {
        bail!(
            "Qwen 3.5 Dense supports --speculative none or --speculative mtp (built-in MTP head)"
        );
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
    let config = parse_qwen35_config(raw_cfg)?;
    if config.is_moe() && use_mtp {
        bail!("--speculative mtp is not yet supported for Qwen 3.5 MoE (Phase 1)");
    }
    let mut tokenizer = crate::gguf::load_tokenizer_from_base(resolved_base)?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let mut stop_tokens = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    let use_chat = args.chat || args.system.is_some();
    let prompt_ids: Vec<i32> = if use_chat {
        let resolved_template = detect_chat_template(
            Some(resolved_base),
            "qwen3_5",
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
        encode_chat_prompt_with_options(
            &serde_json::Value::Array(messages),
            &tokenizer,
            primary_eos,
            &resolved_template,
            args.no_think,
        )?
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
    let spec_headroom = if use_mtp { effective_draft_tokens + 1 } else { 4 };
    let total_length = args.length.unwrap_or_else(|| {
        config
            .max_position_embeddings
            .min((prompt_ids.len() + args.max_new_tokens + spec_headroom).max(32))
    });
    if prompt_ids.len() >= total_length {
        bail!(
            "Prompt length {} must be less than context length {total_length}",
            prompt_ids.len()
        );
    }
    let use_nf4 = args.nf4 || args.fit;
    let use_quant_head = use_nf4 && (args.quantize_lm_head || config.is_moe());
    let auto_host_embed = use_nf4
        && !config.tie_word_embeddings
        && (config.is_moe() || config.vocab_size * config.hidden_size * 2 > 1_500_000_000);
    let use_host_embed = args.host_embeddings || auto_host_embed;
    let (effective_host_layers, expert_cache_slots) = if config.is_moe() {
        let free_vram = args
            .vram_gb
            .map(|gb| (gb * 1e9) as u64)
            .or_else(|| crate::memory_plan::detect_gpu_memory(args.lib_override.as_deref()).map(|(free, _)| free));
        let slots = free_vram
            .map(|vram| {
                crate::memory_plan::qwen35_inference_expert_cache_slots(
                    &config,
                    total_length,
                    use_nf4,
                    use_quant_head,
                    use_host_embed,
                    vram,
                    1152,
                )
            })
            .unwrap_or(0);
        let pinned_mb = if slots > 0 {
            (config.num_hidden_layers as u64)
                * (config.num_experts as u64)
                * crate::memory_plan::qwen35_expert_slot_bytes(&config, use_nf4)
                / (1 << 20)
        } else {
            0
        };
        eprintln!(
            "[qwen35-moe] host_embeddings={use_host_embed} expert_cache_slots={slots}/{} pinned_experts={pinned_mb}MiB",
            config.num_hidden_layers * config.num_experts
        );
        (0, slots)
    } else {
        let hl = if args.host_layers > 0 {
            args.host_layers
        } else if use_nf4 {
            let free_vram = args
                .vram_gb
                .map(|gb| (gb * 1e9) as u64)
                .or_else(|| crate::memory_plan::detect_gpu_memory(args.lib_override.as_deref()).map(|(free, _)| free));
            free_vram
                .map(|vram| {
                    crate::memory_plan::qwen35_inference_host_layers(
                        &config,
                        total_length,
                        use_nf4,
                        use_quant_head,
                        use_host_embed,
                        use_mtp,
                        vram,
                        1152,
                    )
                })
                .unwrap_or(0)
        } else {
            0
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
        use_nf4,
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

    let limit = args.max_new_tokens.min(total_length - prompt_ids.len());
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut token_ids = prompt_ids.clone();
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

    if args.no_think && !use_chat {
        eprintln!("[generate] Warning: --no-think has no effect without --chat; pass --chat to apply chat template");
    }
    let response_format = load_cli_response_format(args.json_object, args.json_schema.as_deref())?;
    let mut active_constraint = if response_format.is_constrained() {
        let engine = StructuredEngine::from_tokenizer(&tokenizer, config.vocab_size)?;
        let wait_for_close_think = use_chat && !args.no_think;
        if args.no_think && !use_chat {
            eprintln!("[generate] Warning: --no-think has no effect without --chat");
        }
        engine.create_constraint(&response_format, wait_for_close_think)?
    } else {
        None
    };

    let started = Instant::now();
    let prefill_started = Instant::now();
    let initial_logits = model.prefill(&prompt_ids)?;
    let prefill_seconds = prefill_started.elapsed().as_secs_f64();

    let outcome = run_qwen35_turn_with_constraint(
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
        args.stop_on_eos,
        args.stream,
        &[],
        active_constraint.as_mut(),
        |delta| {
            print!("{delta}");
            let _ = io::stdout().flush();
            Ok(true)
        },
        &mut rng,
    )?;
    if args.stream {
        println!();
        let _ = io::stdout().flush();
    }
    let elapsed = started.elapsed().as_secs_f64();
    let all_u32: Vec<u32> = token_ids.iter().map(|id| *id as u32).collect();
    let full_text = tokenizer
        .decode(&all_u32, true)
        .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
    let generated_len = outcome.generated.len();
    let mean_accepted_tokens = if outcome.verify_steps > 0 {
        outcome.total_accepted as f64 / outcome.verify_steps as f64
    } else {
        0.0
    };
    let tokens_per_verify = if outcome.verify_steps > 0 {
        (outcome.total_accepted + outcome.verify_steps) as f64 / outcome.verify_steps as f64
    } else {
        0.0
    };
    let (moe_cache_hits, moe_cache_misses, moe_cache_hit_rate) = if config.is_moe() {
        match model.moe_cache_stats() {
            Some((hits, misses, _)) => {
                let total = hits + misses;
                let rate = if total > 0 {
                    hits as f64 / total as f64
                } else {
                    0.0
                };
                (Some(hits), Some(misses), Some(rate))
            }
            None => (None, None, None),
        }
    } else {
        (None, None, None)
    };
    Ok(GenerateReport {
        ok: true,
        base: args.base,
        adapter: args.adapter.map(|path| path.to_string_lossy().to_string()),
        prompt: args.prompt,
        completion: outcome.completion,
        text: full_text,
        prompt_tokens: prompt_ids.len(),
        generated_tokens: generated_len,
        stop_reason: outcome.stop_reason,
        seconds: elapsed,
        prefill_seconds,
        decode_seconds: outcome.decode_seconds,
        decode_tokens_per_second: if outcome.decode_seconds > 0.0 {
            generated_len as f64 / outcome.decode_seconds
        } else {
            0.0
        },
        tokens_per_second: if elapsed > 0.0 {
            generated_len as f64 / elapsed
        } else {
            0.0
        },
        kv_cache: true,
        decode_graph: !use_mtp,
        quantize_lm_head: model.quantize_lm_head,
        speculative_mode: if use_mtp { Some("mtp".into()) } else { None },
        draft_model: None,
        draft_tokens: effective_draft_tokens,
        verify_steps: outcome.verify_steps,
        total_drafted: outcome.total_drafted,
        total_accepted: outcome.total_accepted,
        mean_accepted_tokens,
        tokens_per_verify,
        fallback_decode_tokens: 0,
        torch_imported: false,
        moe_cache_hits,
        moe_cache_misses,
        moe_cache_hit_rate,
    })
}

pub fn generate_text(args: GenerateArgs) -> Result<GenerateReport> {
    if args.max_new_tokens == 0 {
        bail!("max_new_tokens must be positive");
    }
    if args.quantize_lm_head && !(args.nf4 || args.fit) {
        bail!("--quantize-lm-head requires --nf4 or --fit");
    }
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
        return generate_qwen35(args, &resolved_base, raw_cfg);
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
        encode_chat_prompt_with_options(
            &serde_json::Value::Array(messages),
            &tokenizer,
            primary_eos,
            &resolved_template,
            args.no_think,
        )?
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
    let max_ctx = match draft_resolved {
        Some((_, ref draft_config, _)) => config
            .max_position_embeddings
            .min(draft_config.max_position_embeddings),
        None => config.max_position_embeddings,
    };
    let spec_headroom = if resolved_speculative != "none" {
        effective_draft_tokens + 1
    } else {
        0
    };
    let total_length = args.length.unwrap_or_else(|| {
        max_ctx.min((prompt_ids.len() + args.max_new_tokens + spec_headroom).max(32))
    });
    if prompt_ids.len() >= max_ctx {
        bail!(
            "Prompt length {} exceeds model max_position_embeddings ({max_ctx}). Shorten the prompt.",
            prompt_ids.len()
        );
    }
    if prompt_ids.len() >= total_length {
        let suggested = max_ctx.min(prompt_ids.len() + args.max_new_tokens + spec_headroom);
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

    if args.no_think && !use_chat {
        eprintln!("[generate] Warning: --no-think has no effect without --chat; pass --chat to apply chat template");
    }
    let response_format = load_cli_response_format(args.json_object, args.json_schema.as_deref())?;
    let mut active_constraint = if response_format.is_constrained() {
        let engine = StructuredEngine::from_tokenizer(&tokenizer, decoder.vocab)?;
        let wait_for_close_think = use_chat && !args.no_think;
        if args.no_think && !use_chat {
            eprintln!("[generate] Warning: --no-think has no effect without --chat");
        }
        engine.create_constraint(&response_format, wait_for_close_think)?
    } else {
        None
    };

    let started = Instant::now();
    let prefill_started = Instant::now();
    let logits = decoder.prefill(&prompt_ids)?;
    if let Some(ref mut active_drafter) = drafter {
        active_drafter.prefill(&prompt_ids)?;
    }
    let prefill_seconds = prefill_started.elapsed().as_secs_f64();
    let sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
        min_p: args.min_p,
        presence_penalty: args.presence_penalty,
        frequency_penalty: args.frequency_penalty,
    };

    let outcome = run_generation_turn_with_constraint(
        &decoder,
        drafter.as_mut(),
        &tokenizer,
        logits,
        &mut token_ids,
        limit,
        total_length,
        effective_draft_tokens,
        sampling,
        &stop_tokens,
        args.stop_on_eos,
        args.stream,
        &[],
        active_constraint.as_mut(),
        |delta| {
            print!("{delta}");
            let _ = io::stdout().flush();
            Ok(true)
        },
        &mut rng,
    )?;
    if args.stream {
        println!();
        let _ = io::stdout().flush();
    }
    let elapsed = started.elapsed().as_secs_f64();
    let all_u32: Vec<u32> = token_ids.iter().map(|id| *id as u32).collect();
    let full_text = tokenizer
        .decode(&all_u32, true)
        .map_err(|err| anyhow::anyhow!("Decode error: {err}"))?;
    let mean_accepted_tokens = if outcome.verify_steps > 0 {
        outcome.total_accepted as f64 / outcome.verify_steps as f64
    } else {
        0.0
    };
    let tokens_per_verify = if outcome.verify_steps > 0 {
        (outcome.total_accepted + outcome.verify_steps) as f64 / outcome.verify_steps as f64
    } else {
        0.0
    };
    Ok(GenerateReport {
        ok: true,
        base: args.base,
        adapter: args.adapter.map(|path| path.display().to_string()),
        prompt: args.prompt,
        completion: outcome.completion,
        text: full_text,
        prompt_tokens: prompt_ids.len(),
        generated_tokens: outcome.generated.len(),
        stop_reason: outcome.stop_reason,
        seconds: elapsed,
        prefill_seconds,
        decode_seconds: outcome.decode_seconds,
        decode_tokens_per_second: if outcome.decode_seconds > 0.0 {
            outcome.generated.len() as f64 / outcome.decode_seconds
        } else {
            0.0
        },
        tokens_per_second: if elapsed > 0.0 {
            outcome.generated.len() as f64 / elapsed
        } else {
            0.0
        },
        kv_cache: true,
        decode_graph: decoder.decode_graph_active(),
        quantize_lm_head: args.quantize_lm_head,
        speculative_mode: drafter.as_ref().map(|active| active.mode_name().to_string()),
        draft_model: args.draft_model,
        draft_tokens: if resolved_speculative == "none" {
            0
        } else {
            effective_draft_tokens
        },
        verify_steps: outcome.verify_steps,
        total_drafted: outcome.total_drafted,
        total_accepted: outcome.total_accepted,
        mean_accepted_tokens,
        tokens_per_verify,
        fallback_decode_tokens: outcome.fallback_decode_tokens,
        torch_imported: false,
        moe_cache_hits: None,
        moe_cache_misses: None,
        moe_cache_hit_rate: None,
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

    #[test]
    fn speculative_suffix_and_draft_match_vanilla_greedy() {
        let root = std::env::temp_dir().join(format!("swage-spec-parity-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let model_config = crate::config::parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 256,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 384,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 64,
            "eos_token_id": 0,
        }))
        .unwrap();
        let mut vocab = serde_json::Map::new();
        vocab.insert("<eos>".to_string(), serde_json::json!(0));
        for index in 1..64 {
            vocab.insert(format!("t{index}"), serde_json::json!(index));
        }
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "t1"
            },
            "pre_tokenizer": { "type": "Whitespace" },
            "decoder": { "type": "Sequence", "decoders": [] }
        });
        fs::write(root.join("tokenizer.json"), tokenizer_json.to_string()).unwrap();
        let exporter = Decoder::new(
            &model_config,
            1,
            64,
            DecoderOptions {
                seed: 31,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        exporter.export(&root, &model_config, "tiny-spec").unwrap();
        drop(exporter);

        let make_args = |speculative: &str, draft_model: Option<String>| GenerateArgs {
            base: root.display().to_string(),
            prompt: "t2 t3 t4 t5 t2 t3 t4".to_string(),
            adapter: None,
            revision: None,
            cache_dir: None,
            max_new_tokens: 16,
            length: Some(48),
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
            nf4: true,
            bf16: true,
            flash: true,
            fit: false,
            vram_gb: None,
            ram_gb: None,
            host_embeddings: false,
            stream_embeddings: false,
            host_layers: 0,
            host_checkpoints: false,
            async_checkpoints: false,
            backend: "native".to_string(),
            stop_on_eos: false,
            stream: false,
            chat: false,
            no_think: false,
            system: None,
            chat_template: "auto".to_string(),
            quantize_lm_head: true,
            kv_cache_quant: "bf16".to_string(),
            cpu_moe_layers: 0,
            speculative: speculative.to_string(),
            draft_model,
            draft_adapter: None,
            draft_tokens: Some(5),
            json_object: false,
            json_schema: None,
            lib_override: None,
        };

        let vanilla = generate_text(make_args("none", None)).unwrap();
        let suffix = generate_text(make_args("suffix", None)).unwrap();
        let self_draft =
            generate_text(make_args("draft", Some(root.display().to_string()))).unwrap();

        assert_eq!(suffix.completion, vanilla.completion);
        assert_eq!(suffix.speculative_mode.as_deref(), Some("suffix"));
        assert_eq!(self_draft.completion, vanilla.completion);
        assert_eq!(self_draft.speculative_mode.as_deref(), Some("draft"));
        assert!(self_draft.verify_steps > 0);
        assert_eq!(
            self_draft.total_accepted, self_draft.total_drafted,
            "self-draft must accept 100% of greedy tokens"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn speculative_dflash_matches_vanilla_greedy() {
        use half::bf16;
        use safetensors::tensor::{Dtype, TensorView};

        let root = std::env::temp_dir().join(format!("swage-dflash-parity-{}", std::process::id()));
        let draft_dir = root.join("draft");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&draft_dir).unwrap();

        let h = 256usize;
        let heads = 2usize;
        let kv = 1usize;
        let head_dim = 128usize;
        let q_dim = heads * head_dim;
        let kv_dim = kv * head_dim;
        let ff = 512usize;
        let vocab = 64usize;
        let target_layers = 4usize;
        let draft_layers = 2usize;
        let tap_ids = [1i32, 2i32];

        let target_config = crate::config::parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": h,
            "head_dim": head_dim,
            "num_attention_heads": heads,
            "num_key_value_heads": kv,
            "intermediate_size": ff,
            "num_hidden_layers": target_layers,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "eos_token_id": 0,
        }))
        .unwrap();
        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<eos>".to_string(), serde_json::json!(0));
        for index in 1..vocab {
            vocab_map.insert(format!("t{index}"), serde_json::json!(index));
        }
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": vocab_map, "unk_token": "t1" },
            "pre_tokenizer": { "type": "Whitespace" },
            "decoder": { "type": "Sequence", "decoders": [] }
        });
        fs::write(root.join("tokenizer.json"), tokenizer_json.to_string()).unwrap();
        let exporter = Decoder::new(
            &target_config,
            1,
            64,
            DecoderOptions {
                seed: 19,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        exporter.export(&root, &target_config, "tiny-dflash-target").unwrap();
        drop(exporter);

        let draft_config_json = serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": h,
            "head_dim": head_dim,
            "num_attention_heads": heads,
            "num_key_value_heads": kv,
            "intermediate_size": ff,
            "num_hidden_layers": draft_layers,
            "num_target_layers": target_layers,
            "block_size": 4,
            "dflash_config": {
                "mask_token_id": 31,
                "target_layer_ids": tap_ids
            },
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0
        });
        fs::write(draft_dir.join("config.json"), draft_config_json.to_string()).unwrap();

        let make_bf16 = |shape: Vec<usize>, scale: f32, seed: &mut u64| -> (Vec<usize>, Vec<u8>) {
            let count: usize = shape.iter().product();
            let mut raw = Vec::with_capacity(count * 2);
            for _ in 0..count {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
                raw.extend_from_slice(&bf16::from_f32(u * scale).to_le_bytes());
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
        let mut seed = 777u64;
        let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let (sh, raw) = make_bf16(vec![h, tap_ids.len() * h], 0.02, &mut seed);
        entries.push(("fc.weight".into(), sh, raw));
        let (sh, raw) = make_ones(h);
        entries.push(("hidden_norm.weight".into(), sh, raw));
        for layer in 0..draft_layers {
            let (sh, raw) = make_ones(h);
            entries.push((format!("layers.{layer}.input_layernorm.weight"), sh, raw));
            for (name, shape) in [
                ("self_attn.q_proj.weight", vec![q_dim, h]),
                ("self_attn.k_proj.weight", vec![kv_dim, h]),
                ("self_attn.v_proj.weight", vec![kv_dim, h]),
                ("self_attn.o_proj.weight", vec![h, q_dim]),
                ("mlp.gate_proj.weight", vec![ff, h]),
                ("mlp.up_proj.weight", vec![ff, h]),
                ("mlp.down_proj.weight", vec![h, ff]),
            ] {
                let (sh, raw) = make_bf16(shape, 0.02, &mut seed);
                entries.push((format!("layers.{layer}.{name}"), sh, raw));
            }
            for norm_name in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                let (sh, raw) = make_ones(head_dim);
                entries.push((format!("layers.{layer}.{norm_name}"), sh, raw));
            }
            let (sh, raw) = make_ones(h);
            entries.push((format!("layers.{layer}.post_attention_layernorm.weight"), sh, raw));
        }
        let (sh, raw) = make_ones(h);
        entries.push(("norm.weight".into(), sh, raw));
        let views: Vec<(String, TensorView<'_>)> = entries
            .iter()
            .map(|(name, sh, raw)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::BF16, sh.clone(), raw.as_slice()).unwrap(),
                )
            })
            .collect();
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(n, v)| (n.as_str(), v.clone())),
            &None,
        )
        .unwrap();
        fs::write(draft_dir.join("model.safetensors"), serialized).unwrap();

        let make_args = |speculative: &str, draft_model: Option<String>, temperature: f64| GenerateArgs {
            base: root.display().to_string(),
            prompt: "t2 t3 t4 t5 t6".to_string(),
            adapter: None,
            revision: None,
            cache_dir: None,
            max_new_tokens: 12,
            length: Some(48),
            temperature,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
            nf4: true,
            bf16: true,
            flash: true,
            fit: false,
            vram_gb: None,
            ram_gb: None,
            host_embeddings: false,
            stream_embeddings: false,
            host_layers: 0,
            host_checkpoints: false,
            async_checkpoints: false,
            backend: "native".to_string(),
            stop_on_eos: false,
            stream: false,
            chat: false,
            no_think: false,
            system: None,
            chat_template: "auto".to_string(),
            quantize_lm_head: true,
            kv_cache_quant: "bf16".to_string(),
            cpu_moe_layers: 0,
            speculative: speculative.to_string(),
            draft_model,
            draft_adapter: None,
            draft_tokens: Some(3),
            json_object: false,
            json_schema: None,
            lib_override: None,
        };

        let vanilla = generate_text(make_args("none", None, 0.0)).unwrap();
        let dflash =
            generate_text(make_args("dflash", Some(draft_dir.display().to_string()), 0.0)).unwrap();
        assert_eq!(dflash.completion, vanilla.completion);
        assert_eq!(dflash.speculative_mode.as_deref(), Some("dflash"));
        assert!(dflash.verify_steps > 0);
        // Verify eager (no CUDA Graph) fused draft_and_verify_greedy path too
        let eager_targets = vec!["q_proj".to_string()];
        let loaded_target_cfg = crate::config::read_config(&root).unwrap();
        let target_eager = Decoder::new(
            &loaded_target_cfg,
            1,
            48,
            DecoderOptions {
                base: Some(&root),
                rank: 1,
                alpha: Some(1.0),
                targets: Some(&eager_targets),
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
        target_eager.set_lora_enabled(false).unwrap();
        let draft_cfg = crate::config::read_config(&draft_dir).unwrap();
        let dflash_meta = crate::config::parse_dflash_config(&draft_cfg, &loaded_target_cfg)
            .unwrap()
            .unwrap();
        let mut eager_model =
            crate::decoder::DFlashModel::load(&target_eager, &draft_dir, &draft_cfg, &dflash_meta, 48, true)
                .unwrap();
        let prompt_ids = vec![1i32, 2, 3, 4, 5];
        let _ = target_eager.prefill(&prompt_ids).unwrap();
        let (d_out, v_out) = eager_model
            .draft_and_verify_greedy(&target_eager, prompt_ids.len(), 5, 4)
            .unwrap()
            .expect("fused dflash_draft_and_verify_greedy symbol must be present");
        assert_eq!(d_out.len(), 3);
        assert_eq!(v_out.len(), 4);
        let _ = target_eager.prefill(&prompt_ids).unwrap();
        eager_model.reset().unwrap();
        let d_sep = eager_model
            .step_greedy(&target_eager, prompt_ids.len(), &[5, 31, 31, 31])
            .unwrap();
        let mut verify_ids = vec![5i32];
        verify_ids.extend_from_slice(&d_sep);
        let v_sep = target_eager.verify_step_greedy(&verify_ids).unwrap();
        assert_eq!(d_out, d_sep);
        assert_eq!(v_out, v_sep);

        let dflash_sampled =
            generate_text(make_args("dflash", Some(draft_dir.display().to_string()), 0.8)).unwrap();
        assert_eq!(dflash_sampled.generated_tokens, 12);
        assert_eq!(dflash_sampled.speculative_mode.as_deref(), Some("dflash"));
        assert!(dflash_sampled.verify_steps > 0);

        let _ = fs::remove_dir_all(&root);
    }
}
