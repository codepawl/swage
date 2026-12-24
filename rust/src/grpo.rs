//! Native single-GPU on-policy GRPO RL trainer with optional DFlash rollouts.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use crate::chat_template::{
    detect_chat_template, encode_chat_prompt_with_options, turn_stop_token_id,
};
use crate::config::{
    is_qwen35_raw_config, parse_dflash_config, parse_qwen35_config, read_config,
    read_config_value, resolve_lora_alpha, resolve_lora_targets, validate_storage,
};
use crate::decoder::{DFlashModel, Decoder, DecoderOptions};
use crate::generate::{
    load_adapter_metadata, run_generation_turn, run_qwen35_turn, sample_next_token_with_history,
};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;
use crate::qwen35::{resolve_qwen35_lora_targets, Qwen35Model};
use crate::speculative::{DFlashDrafter, Drafter, SamplingParams};
use crate::train::{epoch_order, rate_at};

const VALID_VERIFIERS: [&str; 6] = ["math", "json", "exact", "contains", "cmd", "http"];

#[derive(Debug, Clone)]
pub struct ExternalVerifierConfig {
    pub command: Option<String>,
    pub url: Option<String>,
    pub timeout_ms: u64,
}

impl Default for ExternalVerifierConfig {
    fn default() -> Self {
        Self {
            command: None,
            url: None,
            timeout_ms: 10_000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GrpoArgs {
    pub base: String,
    pub train: PathBuf,
    pub valid: Option<PathBuf>,
    pub output: PathBuf,
    pub adapter: Option<PathBuf>,
    pub draft_model: Option<String>,
    pub draft_adapter: Option<PathBuf>,
    pub draft_tokens: Option<usize>,
    pub verifier: String,
    pub verifier_cmd: Option<String>,
    pub verifier_url: Option<String>,
    pub verifier_timeout_ms: u64,
    pub format_bonus: f32,
    pub steps: usize,
    pub prompts_per_step: usize,
    pub group_size: usize,
    pub resample_max_tries: usize,
    pub grpo_epochs: usize,
    pub max_new_tokens: usize,
    pub length: usize,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repeat_penalty: f64,
    pub beta: f64,
    pub clip_eps: f64,
    pub rank: usize,
    pub alpha: Option<f64>,
    pub targets: Option<String>,
    pub lr: f64,
    pub wd: f64,
    pub max_grad_norm: f64,
    pub warmup_steps: usize,
    pub decay_steps: usize,
    pub eval_every: usize,
    pub seed: u64,
    pub nf4: bool,
    pub fit: bool,
    pub vram_gb: Option<f64>,
    pub ram_gb: Option<f64>,
    pub host_embeddings: bool,
    pub stream_embeddings: bool,
    pub host_layers: usize,
    pub host_checkpoints: bool,
    pub checkpoint_blocks: bool,
    pub checkpoint_layers: Option<usize>,
    pub async_checkpoints: bool,
    pub activation_storage: String,
    pub backend: String,
    pub chat: bool,
    pub no_think: bool,
    pub system: Option<String>,
    pub chat_template: String,
    pub base_id: Option<String>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub lib_override: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct GrpoRecord {
    pub prompt_ids: Vec<i32>,
    pub prompt_text: String,
    pub answer: Option<String>,
    pub verifier: String,
    pub required_keys: Vec<String>,
    pub pattern: Option<String>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct GrpoReport {
    pub ok: bool,
    pub base: String,
    pub output: String,
    pub steps: usize,
    pub optimizer_steps: usize,
    pub skipped_steps: usize,
    pub resampled_groups: usize,
    pub initial_valid_reward: Option<f64>,
    pub initial_valid_pass_rate: Option<f64>,
    pub final_valid_reward: Option<f64>,
    pub final_valid_pass_rate: Option<f64>,
    pub best_valid_reward: Option<f64>,
    pub best_valid_pass_rate: Option<f64>,
    pub mean_rollout_tok_s: f64,
    pub dflash_enabled: bool,
    pub dflash_tokens_per_verify: f64,
    pub total_seconds: f64,
    pub torch_imported: bool,
    pub python_runtime: bool,
}

fn value_to_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

pub fn read_grpo_records(
    path: &Path,
    tokenizer: &Tokenizer,
    eos: usize,
    length: usize,
    template_name: &str,
    default_verifier: &str,
    chat: bool,
    no_think: bool,
    default_system: Option<&str>,
) -> Result<Vec<GrpoRecord>> {
    if !VALID_VERIFIERS.contains(&default_verifier) {
        bail!(
            "Unsupported --verifier '{default_verifier}'. Expected one of: {}",
            VALID_VERIFIERS.join(", ")
        );
    }
    let raw_content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read GRPO dataset {}", path.display()))?;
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
            bail!(
                "Expected a JSON object at {}:{line_number}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        };

        let (prompt_ids, prompt_text): (Vec<i32>, String) = if let Some(messages_val) = object.get("messages") {
            let Some(entries) = messages_val.as_array() else {
                bail!("Expected messages array at line {line_number}");
            };
            let has_system = entries
                .iter()
                .any(|entry| entry.get("role").and_then(Value::as_str) == Some("system"));
            let mut full_messages = Vec::with_capacity(entries.len() + 1);
            if !has_system {
                if let Some(sys_text) = default_system {
                    full_messages.push(json!({"role": "system", "content": sys_text}));
                }
            }
            full_messages.extend(entries.iter().cloned());
            let encoded = encode_chat_prompt_with_options(
                &Value::Array(full_messages.clone()),
                tokenizer,
                eos,
                template_name,
                no_think,
            )?;
            let last_user_text = entries
                .iter()
                .rev()
                .find(|entry| entry.get("role").and_then(Value::as_str) == Some("user"))
                .and_then(|entry| entry.get("content"))
                .map(value_to_string)
                .unwrap_or_else(|| serde_json::to_string(&Value::Array(full_messages)).unwrap_or_default());
            (encoded, last_user_text)
        } else if let Some(prompt_val) = object.get("prompt") {
            let Some(prompt_text) = prompt_val.as_str() else {
                bail!("Expected string prompt at line {line_number}");
            };
            let encoded = if chat || default_system.is_some() {
                let mut messages = Vec::new();
                if let Some(sys_text) = default_system {
                    messages.push(json!({"role": "system", "content": sys_text}));
                }
                messages.push(json!({"role": "user", "content": prompt_text}));
                encode_chat_prompt_with_options(
                    &Value::Array(messages),
                    tokenizer,
                    eos,
                    template_name,
                    no_think,
                )?
            } else {
                tokenizer
                    .encode(prompt_text, false)
                    .map_err(|err| anyhow::anyhow!("Tokenize error at line {line_number}: {err}"))?
                    .get_ids()
                    .iter()
                    .map(|id| *id as i32)
                    .collect()
            };
            (encoded, prompt_text.to_string())
        } else {
            bail!(
                "Expected `prompt` or `messages` at {}:{line_number}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        };

        if prompt_ids.is_empty() {
            bail!("Empty prompt at line {line_number}");
        }
        if prompt_ids.len() + 2 > length {
            bail!(
                "Prompt at line {line_number} has {} tokens, leaving no room inside --length {length}",
                prompt_ids.len()
            );
        }

        let verifier = match object.get("verifier") {
            Some(val) => {
                let name = val
                    .as_str()
                    .with_context(|| format!("Expected string verifier at line {line_number}"))?
                    .to_ascii_lowercase();
                if !VALID_VERIFIERS.contains(&name.as_str()) {
                    bail!("Unsupported verifier '{name}' at line {line_number}");
                }
                name
            }
            None => default_verifier.to_string(),
        };

        let answer = object.get("answer").map(value_to_string);
        let pattern = match object.get("pattern") {
            Some(val) => Some(
                val.as_str()
                    .with_context(|| format!("Expected string pattern at line {line_number}"))?
                    .to_string(),
            ),
            None => None,
        };
        let required_keys = match object.get("required_keys") {
            Some(val) => {
                let key_array = val
                    .as_array()
                    .with_context(|| format!("Expected array required_keys at line {line_number}"))?;
                let mut keys = Vec::with_capacity(key_array.len());
                for item in key_array {
                    let key = item.as_str().with_context(|| {
                        format!("Expected string key in required_keys at line {line_number}")
                    })?;
                    keys.push(key.to_string());
                }
                keys
            }
            None => Vec::new(),
        };

        let metadata = object.get("metadata").cloned().unwrap_or(Value::Null);

        records.push(GrpoRecord {
            prompt_ids,
            prompt_text,
            answer,
            verifier,
            required_keys,
            pattern,
            metadata,
        });
    }

    if records.is_empty() {
        bail!(
            "Empty GRPO dataset {}",
            path.file_name().unwrap_or_default().to_string_lossy()
        );
    }
    Ok(records)
}

fn extract_last_boxed(text: &str) -> Option<String> {
    let marker = "\\boxed{";
    let mut search_from = 0usize;
    let mut last_value = None;
    while let Some(rel_idx) = text[search_from..].find(marker) {
        let start = search_from + rel_idx + marker.len();
        let mut depth = 1usize;
        let mut end = None;
        for (offset, ch) in text[start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(start + offset);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(close_idx) = end {
            last_value = Some(text[start..close_idx].trim().to_string());
            search_from = close_idx + 1;
        } else {
            break;
        }
    }
    last_value
}

fn extract_after_label(text: &str, labels: &[&str]) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let mut best_pos: Option<(usize, usize)> = None;
    for label in labels {
        if let Some(pos) = lower.rfind(label) {
            let after = pos + label.len();
            if best_pos.is_none_or(|(prev, _)| pos > prev) {
                best_pos = Some((pos, after));
            }
        }
    }
    let (_, after) = best_pos?;
    let line = text[after..].lines().next().unwrap_or("").trim();
    if line.is_empty() {
        None
    } else {
        Some(line.to_string())
    }
}

fn extract_last_number(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    let mut last = None;
    while cursor < bytes.len() {
        let current_byte = bytes[cursor];
        let is_signed_digit = (current_byte == b'-' || current_byte == b'+')
            && cursor + 1 < bytes.len()
            && bytes[cursor + 1].is_ascii_digit()
            && (cursor == 0 || !bytes[cursor - 1].is_ascii_alphanumeric());
        if current_byte.is_ascii_digit() || is_signed_digit {
            let start = cursor;
            cursor += 1;
            while cursor < bytes.len() {
                let digit_byte = bytes[cursor];
                if digit_byte.is_ascii_digit()
                    || digit_byte == b','
                    || digit_byte == b'.'
                    || digit_byte == b'/'
                {
                    cursor += 1;
                } else {
                    break;
                }
            }
            let raw = text[start..cursor].trim_end_matches(&['.', ',', '/'][..]);
            if !raw.is_empty() {
                last = Some(raw.to_string());
            }
        } else {
            cursor += 1;
        }
    }
    last
}

fn normalize_math_answer(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('$')
        .and_then(|inner| inner.strip_suffix('$'))
        .unwrap_or(trimmed);
    let mut out = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        if ch == ',' || ch == '$' || ch.is_whitespace() {
            continue;
        }
        out.push(ch);
    }
    out.trim_end_matches('.').to_string()
}

fn parse_math_number(raw: &str) -> Option<f64> {
    let norm = normalize_math_answer(raw);
    if norm.is_empty() {
        return None;
    }
    if let Some((numerator_text, denominator_text)) = norm.split_once('/') {
        let numerator: f64 = numerator_text.parse().ok()?;
        let denominator: f64 = denominator_text.parse().ok()?;
        if denominator.abs() > 1e-12 && numerator.is_finite() && denominator.is_finite() {
            return Some(numerator / denominator);
        }
        return None;
    }
    let parsed_number: f64 = norm.parse().ok()?;
    if parsed_number.is_finite() {
        Some(parsed_number)
    } else {
        None
    }
}

fn extract_math_candidate(completion: &str) -> (Option<String>, bool) {
    if let Some(boxed) = extract_last_boxed(completion) {
        return (Some(boxed), true);
    }
    if let Some(after_hash) = completion.rsplit_once("####").map(|(_, tail)| tail) {
        let first_line = after_hash.lines().next().unwrap_or("").trim();
        if !first_line.is_empty() {
            return (Some(first_line.to_string()), true);
        }
    }
    if let Some(labeled) = extract_after_label(completion, &["final answer:", "answer:"]) {
        return (Some(labeled), true);
    }
    (extract_last_number(completion), false)
}

fn extract_json_candidate(completion: &str) -> String {
    let lower = completion.to_ascii_lowercase();
    if let Some(fence_pos) = lower.find("```json") {
        let body_start = fence_pos + "```json".len();
        if let Some(close_rel) = completion[body_start..].find("```") {
            return completion[body_start..body_start + close_rel].trim().to_string();
        }
    }
    let trimmed = completion.trim();
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        return trimmed.to_string();
    }
    let obj_span = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(a), Some(b)) if b > a => Some((a, b + 1)),
        _ => None,
    };
    let arr_span = match (trimmed.find('['), trimmed.rfind(']')) {
        (Some(a), Some(b)) if b > a => Some((a, b + 1)),
        _ => None,
    };
    match (obj_span, arr_span) {
        (Some((oa, ob)), Some((aa, ab))) => {
            if oa <= aa {
                trimmed[oa..ob].to_string()
            } else {
                trimmed[aa..ab].to_string()
            }
        }
        (Some((oa, ob)), None) => trimmed[oa..ob].to_string(),
        (None, Some((aa, ab))) => trimmed[aa..ab].to_string(),
        (None, None) => trimmed.to_string(),
    }
}

pub fn parse_verifier_output(raw_output: &str) -> Result<(f32, bool)> {
    let trimmed = raw_output.trim();
    if trimmed.is_empty() {
        bail!("External verifier returned empty output");
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
        match parsed {
            Value::Number(number) => {
                let reward = number
                    .as_f64()
                    .context("Verifier numeric reward out of range")? as f32;
                if !reward.is_finite() {
                    bail!("Verifier returned non-finite reward");
                }
                return Ok((reward, reward > 0.0));
            }
            Value::Bool(flag) => {
                return Ok((if flag { 1.0 } else { 0.0 }, flag));
            }
            Value::Object(map) => {
                let passed_opt = map.get("passed").and_then(Value::as_bool);
                let reward_opt = map
                    .get("reward")
                    .or_else(|| map.get("score"))
                    .and_then(Value::as_f64)
                    .map(|value| value as f32);
                let reward = match (reward_opt, passed_opt) {
                    (Some(value), _) => value,
                    (None, Some(flag)) => if flag { 1.0 } else { 0.0 },
                    (None, None) => bail!("Verifier JSON object missing `reward`, `score`, or `passed`"),
                };
                if !reward.is_finite() {
                    bail!("Verifier returned non-finite reward");
                }
                let passed = passed_opt.unwrap_or(reward > 0.0);
                return Ok((reward, passed));
            }
            _ => {}
        }
    }
    let last_line = trimmed.lines().last().unwrap_or(trimmed).trim();
    let reward: f32 = last_line
        .parse()
        .with_context(|| format!("Could not parse external verifier output `{last_line}`"))?;
    if !reward.is_finite() {
        bail!("Verifier returned non-finite reward");
    }
    Ok((reward, reward > 0.0))
}

fn build_verifier_payload(completion: &str, record: &GrpoRecord) -> Value {
    json!({
        "prompt": record.prompt_text,
        "completion": completion,
        "answer": record.answer,
        "verifier": record.verifier,
        "required_keys": record.required_keys,
        "pattern": record.pattern,
        "metadata": record.metadata,
    })
}

fn kill_process_tree(child: &mut std::process::Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub fn run_cmd_verifier(command: &str, payload: &Value, timeout_ms: u64) -> (f32, bool) {
    let body = match serde_json::to_vec(payload) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("[grpo-verifier] failed to serialize payload: {error}");
            return (0.0, false);
        }
    };
    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        let mut proc_cmd = Command::new("cmd");
        proc_cmd.arg("/C").raw_arg(command);
        proc_cmd
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut proc_cmd = Command::new("sh");
        proc_cmd.args(["-c", command]);
        proc_cmd
    };
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(proc_handle) => proc_handle,
        Err(error) => {
            eprintln!("[grpo-verifier] failed to spawn cmd verifier: {error}");
            return (0.0, false);
        }
    };

    if let Some(mut stdin_pipe) = child.stdin.take() {
        let _ = stdin_pipe.write_all(&body);
    }
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = thread::spawn(move || {
        let mut buffer = String::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_string(&mut buffer);
        }
        buffer
    });
    let stderr_reader = thread::spawn(move || {
        let mut buffer = String::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_string(&mut buffer);
        }
        buffer
    });

    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_process_tree(&mut child);
                    eprintln!("[grpo-verifier] cmd verifier timed out after {timeout_ms}ms");
                    break None;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => {
                eprintln!("[grpo-verifier] cmd verifier wait error: {error}");
                kill_process_tree(&mut child);
                break None;
            }
        }
    };

    let stdout_text = stdout_reader.join().unwrap_or_default();
    let stderr_text = stderr_reader.join().unwrap_or_default();
    let Some(status) = exit_status else {
        return (0.0, false);
    };
    if !status.success() {
        eprintln!(
            "[grpo-verifier] cmd verifier exited with status={status}: {}",
            stderr_text.trim()
        );
        return (0.0, false);
    }
    match parse_verifier_output(&stdout_text) {
        Ok(result) => result,
        Err(error) => {
            eprintln!("[grpo-verifier] invalid cmd verifier output: {error}");
            (0.0, false)
        }
    }
}

pub fn run_http_verifier(url: &str, payload: &Value, timeout_ms: u64) -> (f32, bool) {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_millis(timeout_ms.max(1)))
        .build();
    let response = match agent.post(url).send_json(payload.clone()) {
        Ok(resp) => resp,
        Err(error) => {
            eprintln!("[grpo-verifier] http verifier request failed: {error}");
            return (0.0, false);
        }
    };
    let text = match response.into_string() {
        Ok(body) => body,
        Err(error) => {
            eprintln!("[grpo-verifier] http verifier read failed: {error}");
            return (0.0, false);
        }
    };
    match parse_verifier_output(&text) {
        Ok(result) => result,
        Err(error) => {
            eprintln!("[grpo-verifier] invalid http verifier output: {error}");
            (0.0, false)
        }
    }
}

pub fn score_completion_with_external(
    completion: &str,
    record: &GrpoRecord,
    format_bonus: f32,
    external: &ExternalVerifierConfig,
) -> (f32, bool) {
    match record.verifier.as_str() {
        "cmd" => {
            let Some(ref command) = external.command else {
                eprintln!("[grpo-verifier] missing --verifier-cmd for cmd verifier");
                return (0.0, false);
            };
            let payload = build_verifier_payload(completion, record);
            run_cmd_verifier(command, &payload, external.timeout_ms)
        }
        "http" => {
            let Some(ref url) = external.url else {
                eprintln!("[grpo-verifier] missing --verifier-url for http verifier");
                return (0.0, false);
            };
            let payload = build_verifier_payload(completion, record);
            run_http_verifier(url, &payload, external.timeout_ms)
        }
        _ => score_completion(completion, record, format_bonus),
    }
}

fn validate_external_verifier_config(
    default_verifier: &str,
    train_records: &[GrpoRecord],
    valid_records: Option<&[GrpoRecord]>,
    external: &ExternalVerifierConfig,
) -> Result<()> {
    let uses_cmd = default_verifier == "cmd"
        || train_records.iter().any(|record| record.verifier == "cmd")
        || valid_records
            .map(|records| records.iter().any(|record| record.verifier == "cmd"))
            .unwrap_or(false);
    let uses_http = default_verifier == "http"
        || train_records.iter().any(|record| record.verifier == "http")
        || valid_records
            .map(|records| records.iter().any(|record| record.verifier == "http"))
            .unwrap_or(false);
    if uses_cmd && external.command.as_deref().unwrap_or("").trim().is_empty() {
        bail!("--verifier cmd requires a non-empty --verifier-cmd");
    }
    if uses_http && external.url.as_deref().unwrap_or("").trim().is_empty() {
        bail!("--verifier http requires a non-empty --verifier-url");
    }
    if (uses_cmd || uses_http) && external.timeout_ms == 0 {
        bail!("--verifier-timeout-ms must be greater than 0");
    }
    Ok(())
}

pub fn score_completion(completion: &str, record: &GrpoRecord, format_bonus: f32) -> (f32, bool) {
    match record.verifier.as_str() {
        "math" => {
            let Some(ref expected_raw) = record.answer else {
                return (0.0, false);
            };
            let (cand_opt, has_marker) = extract_math_candidate(completion);
            let matched = match cand_opt {
                Some(ref cand) => match (parse_math_number(cand), parse_math_number(expected_raw)) {
                    (Some(a), Some(b)) => (a - b).abs() <= 1e-6,
                    _ => normalize_math_answer(cand)
                        .eq_ignore_ascii_case(&normalize_math_answer(expected_raw)),
                },
                None => false,
            };
            let bonus = if format_bonus > 0.0 && has_marker {
                format_bonus
            } else {
                0.0
            };
            ((if matched { 1.0 } else { 0.0 }) + bonus, matched)
        }
        "json" => {
            let candidate = extract_json_candidate(completion);
            let Ok(parsed) = serde_json::from_str::<Value>(&candidate) else {
                return (0.0, false);
            };
            let key_fraction = if !record.required_keys.is_empty() {
                match parsed.as_object() {
                    Some(map) => {
                        let hits = record
                            .required_keys
                            .iter()
                            .filter(|key| map.contains_key(key.as_str()))
                            .count();
                        Some(hits as f32 / record.required_keys.len() as f32)
                    }
                    None => Some(0.0),
                }
            } else {
                None
            };
            if let Some(ref answer_raw) = record.answer {
                if let Ok(expected) = serde_json::from_str::<Value>(answer_raw) {
                    if parsed == expected {
                        return (1.0, true);
                    }
                    if let Some(frac) = key_fraction {
                        return (0.25 + 0.25 * frac, false);
                    }
                    return (0.5, false);
                }
            }
            if let Some(frac) = key_fraction {
                if (frac - 1.0).abs() < 1e-6 {
                    (1.0, true)
                } else if parsed.is_object() {
                    (0.5 + 0.5 * frac, false)
                } else {
                    (0.5, false)
                }
            } else {
                (1.0, true)
            }
        }
        "exact" => {
            let Some(ref expected) = record.answer else {
                return (0.0, false);
            };
            let matched = completion.trim() == expected.trim();
            (if matched { 1.0 } else { 0.0 }, matched)
        }
        "contains" => {
            let Some(needle) = record.pattern.as_deref().or(record.answer.as_deref()) else {
                return (0.0, false);
            };
            let matched = !needle.is_empty() && completion.contains(needle);
            (if matched { 1.0 } else { 0.0 }, matched)
        }
        _ => (0.0, false),
    }
}

pub fn compute_group_advantages(rewards: &[f32]) -> (Vec<f32>, bool) {
    if rewards.is_empty() {
        return (Vec::new(), true);
    }
    let count = rewards.len() as f64;
    let mean = rewards.iter().map(|&r| f64::from(r)).sum::<f64>() / count;
    let var = rewards
        .iter()
        .map(|&reward| {
            let delta = f64::from(reward) - mean;
            delta * delta
        })
        .sum::<f64>()
        / count;
    let std = var.sqrt();
    if std < 1e-6 || !std.is_finite() {
        return (vec![0.0; rewards.len()], true);
    }
    let advantages = rewards
        .iter()
        .map(|&r| ((f64::from(r) - mean) / std) as f32)
        .collect();
    (advantages, false)
}

pub fn build_grpo_sequence(
    prompt_ids: &[i32],
    completion_ids: &[i32],
    length: usize,
) -> Option<(Vec<i32>, Vec<i32>)> {
    if prompt_ids.is_empty() || completion_ids.is_empty() || prompt_ids.len() > length {
        return None;
    }
    let max_combined = length + 1;
    let mut combined = Vec::with_capacity((prompt_ids.len() + completion_ids.len()).min(max_combined));
    combined.extend_from_slice(prompt_ids);
    let remaining = max_combined.saturating_sub(combined.len());
    combined.extend_from_slice(&completion_ids[..completion_ids.len().min(remaining)]);
    if combined.len() <= prompt_ids.len() {
        return None;
    }
    let mut inputs = vec![0i32; length];
    let mut targets = vec![-100i32; length];
    let prompt_last = prompt_ids.len() - 1;
    let mut supervised = 0usize;
    for i in 0..(combined.len() - 1) {
        inputs[i] = combined[i];
        if i >= prompt_last {
            targets[i] = combined[i + 1];
            supervised += 1;
        }
    }
    if supervised == 0 {
        None
    } else {
        Some((inputs, targets))
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_grpo_valid(
    decoder: &Decoder,
    drafter: Option<&mut Box<dyn Drafter>>,
    tokenizer: &Tokenizer,
    records: &[GrpoRecord],
    max_new_tokens: usize,
    total_length: usize,
    draft_tokens: usize,
    repeat_penalty: f64,
    stop_tokens: &[usize],
    format_bonus: f32,
    external_verifier: &ExternalVerifierConfig,
    seed: u64,
) -> Result<(f64, f64)> {
    decoder.set_lora_enabled(true)?;
    let greedy = SamplingParams {
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        repeat_penalty,
    };
    let mut reward_sum = 0.0f64;
    let mut pass_sum = 0.0f64;
    let mut active_drafter = drafter;
    for (idx, rec) in records.iter().enumerate() {
        let mut token_ids = rec.prompt_ids.clone();
        let logits = decoder.prefill(&rec.prompt_ids)?;
        if let Some(ref mut d) = active_drafter {
            d.prefill(&rec.prompt_ids)?;
        }
        let limit = max_new_tokens.min(total_length - rec.prompt_ids.len());
        let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(idx as u64));
        let outcome = run_generation_turn(
            decoder,
            active_drafter.as_deref_mut(),
            tokenizer,
            logits,
            &mut token_ids,
            limit,
            total_length,
            draft_tokens,
            greedy,
            stop_tokens,
            true,
            false,
            &mut rng,
        )?;
        let (reward, passed) =
            score_completion_with_external(&outcome.completion, rec, format_bonus, external_verifier);
        reward_sum += f64::from(reward);
        if passed {
            pass_sum += 1.0;
        }
    }
    let count = records.len() as f64;
    Ok((reward_sum / count, pass_sum / count))
}

fn next_prompt_index(
    order: &mut Vec<usize>,
    cursor: &mut usize,
    epoch_index: &mut usize,
    seed: u64,
    dataset_len: usize,
) -> usize {
    if *cursor >= order.len() {
        *epoch_index += 1;
        *order = epoch_order(seed, *epoch_index, dataset_len);
        *cursor = 0;
    }
    let selected = order[*cursor];
    *cursor += 1;
    selected
}

struct BatchedRolloutResult {
    generated: Vec<u32>,
    completion: String,
    stop_reason: String,
}

#[allow(clippy::too_many_arguments)]
fn run_qwen35_batched_group_rollouts(
    model: &Qwen35Model,
    tokenizer: &Tokenizer,
    prompt_ids: &[i32],
    group_size: usize,
    limit: usize,
    total_length: usize,
    sampling: SamplingParams,
    stop_tokens: &[usize],
    primary_eos: usize,
    rng: &mut ChaCha8Rng,
) -> Result<(Vec<BatchedRolloutResult>, f64)> {
    sampling.validate()?;
    let decode_started = Instant::now();
    let initial_logits = model.prefill(prompt_ids)?;
    if limit == 0 {
        let empty = (0..group_size)
            .map(|_| BatchedRolloutResult {
                generated: Vec::new(),
                completion: String::new(),
                stop_reason: "length".to_string(),
            })
            .collect();
        return Ok((empty, decode_started.elapsed().as_secs_f64()));
    }
    model.batch_fork(group_size)?;
    let vocab_size = model.vocab;
    let mut histories: Vec<Vec<i32>> = vec![prompt_ids.to_vec(); group_size];
    let mut generated: Vec<Vec<u32>> = vec![Vec::new(); group_size];
    let mut stop_reasons: Vec<String> = vec!["length".to_string(); group_size];
    let mut finished: Vec<bool> = vec![false; group_size];
    let mut current_tokens: Vec<i32> = vec![primary_eos as i32; group_size];

    for slot in 0..group_size {
        let first_token =
            sample_next_token_with_history(&initial_logits, &histories[slot], sampling, rng)?;
        if stop_tokens.contains(&first_token) {
            stop_reasons[slot] = "eos".to_string();
            finished[slot] = true;
            current_tokens[slot] = primary_eos as i32;
        } else {
            histories[slot].push(first_token as i32);
            generated[slot].push(first_token as u32);
            current_tokens[slot] = first_token as i32;
        }
    }

    for step_index in 1..limit {
        if finished.iter().all(|done| *done) {
            break;
        }
        if prompt_ids.len() + step_index >= total_length {
            break;
        }
        let batch_logits = model.decode_batch(&current_tokens)?;
        for slot in 0..group_size {
            if finished[slot] {
                current_tokens[slot] = primary_eos as i32;
                continue;
            }
            let logits_slice = &batch_logits[slot * vocab_size..(slot + 1) * vocab_size];
            let next_token =
                sample_next_token_with_history(logits_slice, &histories[slot], sampling, rng)?;
            if stop_tokens.contains(&next_token) {
                stop_reasons[slot] = "eos".to_string();
                finished[slot] = true;
                current_tokens[slot] = primary_eos as i32;
            } else {
                histories[slot].push(next_token as i32);
                generated[slot].push(next_token as u32);
                current_tokens[slot] = next_token as i32;
            }
        }
    }

    let decode_seconds = decode_started.elapsed().as_secs_f64();
    let mut results = Vec::with_capacity(group_size);
    for slot in 0..group_size {
        let completion = tokenizer
            .decode(&generated[slot], true)
            .map_err(|error| anyhow::anyhow!("Decode error: {error}"))?;
        results.push(BatchedRolloutResult {
            generated: std::mem::take(&mut generated[slot]),
            completion,
            stop_reason: std::mem::take(&mut stop_reasons[slot]),
        });
    }
    Ok((results, decode_seconds))
}

fn run_grpo_qwen35(args: GrpoArgs, base_path: &Path, raw_cfg: Value) -> Result<GrpoReport> {
    let started_total = Instant::now();
    let config = parse_qwen35_config(raw_cfg)?;
    let base_label = args.base_id.clone().unwrap_or_else(|| args.base.clone());
    let (adapter_path_opt, rank, alpha, target_names, target_mask) = match args.adapter {
        Some(ref path) => {
            let resolved = if path.join("adapter_config.json").is_file() {
                path.clone()
            } else {
                path.join("best")
            };
            let parsed: Value = serde_json::from_str(&fs::read_to_string(resolved.join("adapter_config.json"))?)?;
            let adapter_rank = parsed["r"].as_u64().context("Missing `r` in adapter_config.json")? as usize;
            let adapter_alpha = parsed["lora_alpha"].as_f64().unwrap_or(adapter_rank as f64);
            let list: Vec<String> = parsed["target_modules"]
                .as_array()
                .context("Missing `target_modules` in adapter_config.json")?
                .iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect();
            let (_, mask) = resolve_qwen35_lora_targets(Some(&list.join(",")))?;
            (Some(resolved), adapter_rank, adapter_alpha, list, mask)
        }
        None => {
            if args.rank == 0 {
                bail!("GRPO requires a positive --rank or an existing --adapter");
            }
            let (names, mask) = resolve_qwen35_lora_targets(args.targets.as_deref())?;
            let alpha_val = resolve_lora_alpha(args.alpha, args.rank)?;
            (None, args.rank, alpha_val, names, mask)
        }
    };
    let use_nf4 = args.nf4 || args.fit;
    let auto_host_embed = args.fit
        && !config.tie_word_embeddings
        && config.vocab_size * config.hidden_size * 2 > 1_500_000_000;
    let use_host_embed = args.host_embeddings || auto_host_embed;
    let disable_mtp = args.draft_tokens == Some(0);
    let draft_k = if disable_mtp { 0 } else { args.draft_tokens.unwrap_or(2) };
    if !disable_mtp && !(1..=4).contains(&draft_k) {
        bail!("--draft-tokens must be 0 (disable MTP) or 1..=4 for Qwen 3.5 GRPO");
    }

    let mut tokenizer = Tokenizer::from_file(base_path.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("Failed to load tokenizer.json: {err}"))?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let mut stop_tokens = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    let template_name =
        detect_chat_template(Some(base_path), "qwen3_5", &tokenizer, &args.chat_template)?;
    let turn_stop = if args.chat || args.system.is_some() {
        turn_stop_token_id(&template_name, &tokenizer)
    } else {
        None
    };
    if let Some(stop_id) = turn_stop {
        if !stop_tokens.contains(&stop_id) {
            stop_tokens.push(stop_id);
        }
    }
    let stop_append_id = turn_stop.unwrap_or(primary_eos) as i32;

    let train_records = read_grpo_records(
        &args.train,
        &tokenizer,
        primary_eos,
        args.length,
        &template_name,
        &args.verifier,
        args.chat,
        args.no_think,
        args.system.as_deref(),
    )?;
    let valid_records = match args.valid {
        Some(ref path) => Some(read_grpo_records(
            path,
            &tokenizer,
            primary_eos,
            args.length,
            &template_name,
            &args.verifier,
            args.chat,
            args.no_think,
            args.system.as_deref(),
        )?),
        None => None,
    };

    let external_verifier = ExternalVerifierConfig {
        command: args.verifier_cmd.clone(),
        url: args.verifier_url.clone(),
        timeout_ms: args.verifier_timeout_ms,
    };
    validate_external_verifier_config(
        &args.verifier,
        &train_records,
        valid_records.as_deref(),
        &external_verifier,
    )?;

    let disable_batch_env =
        std::env::var("SWAGE_QWEN35_NO_BATCH_ROLLOUT").as_deref() == Ok("1");
    let use_batch_candidate =
        !disable_batch_env && args.group_size >= 2 && args.group_size <= 16;
    let load_mtp = !disable_mtp && (!use_batch_candidate || valid_records.is_some());

    let external_verifier = ExternalVerifierConfig {
        command: args.verifier_cmd.clone(),
        url: args.verifier_url.clone(),
        timeout_ms: args.verifier_timeout_ms,
    };
    validate_external_verifier_config(
        &args.verifier,
        &train_records,
        valid_records.as_deref(),
        &external_verifier,
    )?;

    fs::create_dir_all(&args.output)?;
    let model = Qwen35Model::load(
        base_path,
        &config,
        args.length,
        use_nf4,
        false,
        use_host_embed,
        load_mtp,
        args.lib_override.as_deref(),
    )?;
    let mtp_enabled = load_mtp && model.has_mtp();
    let use_batch_rollout = use_batch_candidate && model.has_batch_decode();
    if let Some(ref adapter_dir) = adapter_path_opt {
        let _ = model.load_lora_adapter(adapter_dir, &config)?;
    } else {
        model.init_lora(rank, alpha, target_mask, args.seed)?;
    }
    let rollout_mode = if use_batch_rollout {
        format!("batched(B={})", args.group_size)
    } else if mtp_enabled {
        format!("mtp(k={draft_k})")
    } else {
        "single".to_string()
    };
    eprintln!(
        "[qwen35-grpo] base={base_label} rank={rank} alpha={alpha} nf4={use_nf4} mtp={mtp_enabled} rollout_mode={rollout_mode} resample_max_tries={} params={}",
        args.resample_max_tries,
        model.lora_count(),
    );

    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let eval_greedy = |active_model: &Qwen35Model,
                       eval_rng: &mut ChaCha8Rng|
     -> Result<Option<(f64, f64)>> {
        let Some(ref records) = valid_records else {
            return Ok(None);
        };
        if records.is_empty() {
            return Ok(None);
        }
        let greedy = SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
        };
        let mut reward_sum = 0.0f64;
        let mut pass_sum = 0usize;
        for record in records {
            let initial_logits = active_model.prefill(&record.prompt_ids)?;
            let mut ids = record.prompt_ids.clone();
            let limit = args
                .max_new_tokens
                .min(args.length.saturating_sub(record.prompt_ids.len()));
            let outcome = run_qwen35_turn(
                active_model,
                &tokenizer,
                initial_logits,
                &mut ids,
                limit,
                args.length,
                mtp_enabled,
                draft_k,
                greedy,
                &stop_tokens,
                true,
                false,
                eval_rng,
            )?;
            let (reward, passed) = score_completion_with_external(
                &outcome.completion,
                record,
                args.format_bonus,
                &external_verifier,
            );
            reward_sum += reward as f64;
            if passed {
                pass_sum += 1;
            }
        }
        let total = records.len() as f64;
        Ok(Some((reward_sum / total, pass_sum as f64 / total)))
    };

    let init_eval = eval_greedy(&model, &mut rng)?;
    let (mut best_reward, mut best_pass) = init_eval.unwrap_or((f64::NEG_INFINITY, 0.0));
    if let Some((reward, pass_rate)) = init_eval {
        eprintln!(
            "[qwen35-grpo] init valid reward={reward:.4} pass={}/{}, ({:.1}%)",
            (pass_rate * valid_records.as_ref().unwrap().len() as f64).round() as usize,
            valid_records.as_ref().unwrap().len(),
            pass_rate * 100.0,
        );
    }

    let rollout_sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
    };
    let mut order_cursor = 0usize;
    let mut epoch_index = 0usize;
    let mut order = epoch_order(args.seed, epoch_index, train_records.len());
    let mut optimizer_steps = 0usize;
    let mut skipped_steps = 0usize;
    let mut resampled_groups = 0usize;
    let mut total_rollout_tokens = 0usize;
    let mut total_rollout_seconds = 0.0f64;
    let mut total_verify_steps = 0usize;
    let mut total_accepted = 0usize;
    let mut last_eval = init_eval;
    let mut progress = crate::ui::StepProgress::new("GRPO", args.steps);

    for step in 0..args.steps {
        let mut active_samples: Vec<(Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>, f32)> = Vec::new();
        let mut step_reward_sum = 0.0f64;
        let mut step_reward_count = 0usize;
        let mut step_pass_count = 0usize;
        let mut step_non_zero_groups = 0usize;
        let mut step_resampled = 0usize;

        for _ in 0..args.prompts_per_step {
            let mut chosen_group: Option<(Vec<(Vec<i32>, Vec<i32>)>, Vec<f32>)> = None;
            for attempt in 0..=args.resample_max_tries {
                let record_index = next_prompt_index(
                    &mut order,
                    &mut order_cursor,
                    &mut epoch_index,
                    args.seed,
                    train_records.len(),
                );
                let record = &train_records[record_index];
                let limit = args
                    .max_new_tokens
                    .min(args.length.saturating_sub(record.prompt_ids.len()));
                let mut group_seqs: Vec<(Vec<i32>, Vec<i32>)> = Vec::with_capacity(args.group_size);
                let mut group_rewards: Vec<f32> = Vec::with_capacity(args.group_size);
                let prompt_len = record.prompt_ids.len();

                if use_batch_rollout {
                    let (results, decode_seconds) = run_qwen35_batched_group_rollouts(
                        &model,
                        &tokenizer,
                        &record.prompt_ids,
                        args.group_size,
                        limit,
                        args.length,
                        rollout_sampling,
                        &stop_tokens,
                        primary_eos,
                        &mut rng,
                    )?;
                    total_rollout_seconds += decode_seconds;
                    for item in results {
                        total_rollout_tokens += item.generated.len();
                        let (reward, passed) = score_completion_with_external(
                            &item.completion,
                            record,
                            args.format_bonus,
                            &external_verifier,
                        );
                        step_reward_sum += reward as f64;
                        step_reward_count += 1;
                        if passed {
                            step_pass_count += 1;
                        }
                        group_rewards.push(reward);

                        let mut seq_tokens = record.prompt_ids.clone();
                        for &generated_id in &item.generated {
                            seq_tokens.push(generated_id as i32);
                        }
                        if item.stop_reason == "eos" && seq_tokens.len() < args.length {
                            seq_tokens.push(stop_append_id);
                        }
                        if seq_tokens.len() > prompt_len && seq_tokens.len() >= 2 {
                            let inputs = seq_tokens[..seq_tokens.len() - 1].to_vec();
                            let mut labels = vec![-100i32; inputs.len()];
                            for position in (prompt_len - 1)..inputs.len() {
                                labels[position] = seq_tokens[position + 1];
                            }
                            group_seqs.push((inputs, labels));
                        } else {
                            group_seqs.push((Vec::new(), Vec::new()));
                        }
                    }
                } else {
                    for _ in 0..args.group_size {
                        let initial_logits = model.prefill(&record.prompt_ids)?;
                        let mut ids = record.prompt_ids.clone();
                        let outcome = run_qwen35_turn(
                            &model,
                            &tokenizer,
                            initial_logits,
                            &mut ids,
                            limit,
                            args.length,
                            mtp_enabled,
                            draft_k,
                            rollout_sampling,
                            &stop_tokens,
                            true,
                            false,
                            &mut rng,
                        )?;
                        total_rollout_tokens += outcome.generated.len();
                        total_rollout_seconds += outcome.decode_seconds;
                        total_verify_steps += outcome.verify_steps;
                        total_accepted += outcome.total_accepted;

                        let (reward, passed) = score_completion_with_external(
                            &outcome.completion,
                            record,
                            args.format_bonus,
                            &external_verifier,
                        );
                        step_reward_sum += reward as f64;
                        step_reward_count += 1;
                        if passed {
                            step_pass_count += 1;
                        }
                        group_rewards.push(reward);

                        let mut seq_tokens = record.prompt_ids.clone();
                        for &generated_id in &outcome.generated {
                            seq_tokens.push(generated_id as i32);
                        }
                        if outcome.stop_reason == "eos" && seq_tokens.len() < args.length {
                            seq_tokens.push(stop_append_id);
                        }
                        if seq_tokens.len() > prompt_len && seq_tokens.len() >= 2 {
                            let inputs = seq_tokens[..seq_tokens.len() - 1].to_vec();
                            let mut labels = vec![-100i32; inputs.len()];
                            for position in (prompt_len - 1)..inputs.len() {
                                labels[position] = seq_tokens[position + 1];
                            }
                            group_seqs.push((inputs, labels));
                        } else {
                            group_seqs.push((Vec::new(), Vec::new()));
                        }
                    }
                }
                let (advantages, zero_variance) = compute_group_advantages(&group_rewards);
                if !zero_variance {
                    chosen_group = Some((group_seqs, advantages));
                    break;
                }
                if attempt < args.resample_max_tries {
                    resampled_groups += 1;
                    step_resampled += 1;
                }
            }
            let Some((group_seqs, advantages)) = chosen_group else {
                continue;
            };
            step_non_zero_groups += 1;
            for ((inputs, labels), advantage) in group_seqs.into_iter().zip(advantages) {
                if inputs.is_empty() || advantage.abs() <= 1e-6 {
                    continue;
                }
                let old_logp = model.token_logprobs(&inputs, &labels)?;
                let ref_logp = if args.beta > 0.0 {
                    model.set_lora_enabled(false)?;
                    let ref_lp = model.token_logprobs(&inputs, &labels)?;
                    model.set_lora_enabled(true)?;
                    ref_lp
                } else {
                    vec![0.0f32; inputs.len()]
                };
                active_samples.push((inputs, labels, ref_logp, old_logp, advantage));
            }
        }

        let mean_reward = if step_reward_count > 0 {
            step_reward_sum / step_reward_count as f64
        } else {
            0.0
        };
        let step_skipped = active_samples.is_empty();
        let mut step_mean_kl = 0.0f64;
        if step_skipped {
            skipped_steps += 1;
            let message = format!(
                "reward {mean_reward:.3}  pass {step_pass_count}/{step_reward_count}  skipped"
            );
            progress.update(step + 1, &message, crate::ui::StatusTone::Warning);
            if !progress.is_interactive() {
                eprintln!(
                    "[qwen35-grpo] step {}/{}: reward={mean_reward:.3} pass={step_pass_count}/{step_reward_count} resampled={step_resampled} (skipped zero-variance)",
                    step + 1,
                    args.steps,
                );
            }
        } else {
            let total_resp_tokens: usize = active_samples
                .iter()
                .map(|(_, labels, _, _, _)| labels.iter().filter(|&&label| label >= 0).count())
                .sum();
            let inv_norm = 1.0f32 / (total_resp_tokens.max(1) as f32);
            let lr = rate_at(args.lr, args.warmup_steps, args.decay_steps, step);
            let mut mean_kl = 0.0f64;
            let mut last_grad_norm = 0.0f32;
            for _ in 0..args.grpo_epochs {
                model.zero_grad()?;
                let mut kl_acc = 0.0f64;
                for (inputs, labels, ref_logp, old_logp, advantage) in &active_samples {
                    let (_, kl, _) = model.train_grpo_seq(
                        inputs,
                        labels,
                        if args.beta > 0.0 { Some(ref_logp.as_slice()) } else { None },
                        Some(old_logp.as_slice()),
                        *advantage,
                        args.clip_eps as f32,
                        args.beta as f32,
                        inv_norm,
                    )?;
                    kl_acc += kl as f64;
                }
                last_grad_norm =
                    model.optimizer_step(lr as f32, args.wd as f32, args.max_grad_norm as f32)?;
                mean_kl = kl_acc / active_samples.len() as f64;
                optimizer_steps += 1;
            }
            step_mean_kl = mean_kl;
            let rollout_tps = if total_rollout_seconds > 0.0 {
                total_rollout_tokens as f64 / total_rollout_seconds
            } else {
                0.0
            };
            let message = format!(
                "reward {mean_reward:.3}  pass {step_pass_count}/{step_reward_count}  {rollout_tps:.1} tok/s  kl {mean_kl:.4}"
            );
            progress.update(step + 1, &message, crate::ui::StatusTone::Active);
            if !progress.is_interactive() {
                eprintln!(
                    "[qwen35-grpo] step {}/{}: reward={mean_reward:.3} pass={step_pass_count}/{step_reward_count} groups={step_non_zero_groups} resampled={step_resampled} kl={mean_kl:.5} grad={last_grad_norm:.3} rollout={rollout_tps:.1} tok/s",
                    step + 1,
                    args.steps,
                );
            }
        }

        let mut step_valid_reward: Option<f64> = None;
        let mut step_valid_pass_rate: Option<f64> = None;
        if args.eval_every > 0 && ((step + 1) % args.eval_every == 0 || step + 1 == args.steps) {
            if let Some((reward, pass_rate)) = eval_greedy(&model, &mut rng)? {
                last_eval = Some((reward, pass_rate));
                step_valid_reward = Some(reward);
                step_valid_pass_rate = Some(pass_rate);
                let improved = reward > best_reward || (reward == best_reward && pass_rate >= best_pass);
                if improved {
                    progress.set_status(crate::ui::StatusTone::Improved);
                }
                progress.log_line(&format!(
                    "[qwen35-grpo] eval@{}: reward={reward:.4} pass={:.1}%{}",
                    step + 1,
                    pass_rate * 100.0,
                    if improved { " (best)" } else { "" },
                ));
                if improved {
                    best_reward = reward;
                    best_pass = pass_rate;
                    model.save_lora_adapter(
                        &args.output.join("best"),
                        &config,
                        &base_label,
                        rank,
                        alpha,
                        &target_names,
                    )?;
                }
            }
        }
        let step_pass_rate = if step_reward_count > 0 {
            step_pass_count as f64 / step_reward_count as f64
        } else {
            0.0
        };
        let step_rollout_tps = if total_rollout_seconds > 0.0 {
            total_rollout_tokens as f64 / total_rollout_seconds
        } else {
            0.0
        };
        crate::ui::append_metric_jsonl(
            &args.output,
            &json!({
                "kind": "grpo",
                "step": step + 1,
                "optimizer_steps": optimizer_steps,
                "skipped": step_skipped,
                "mean_reward": mean_reward,
                "pass_rate": step_pass_rate,
                "mean_kl": step_mean_kl,
                "rollout_tok_s": step_rollout_tps,
                "valid_reward": step_valid_reward,
                "valid_pass_rate": step_valid_pass_rate,
                "ts_ms": crate::ui::unix_timestamp_ms(),
            }),
        );
    }
    progress.finish_summary(
        &format!(
            "{optimizer_steps} opt / {skipped_steps} skipped  resampled {resampled_groups}"
        ),
        if optimizer_steps > 0 {
            crate::ui::StatusTone::Improved
        } else {
            crate::ui::StatusTone::Warning
        },
    );
    if !args.output.join("best").join("adapter_model.safetensors").is_file() {
        model.save_lora_adapter(
            &args.output.join("best"),
            &config,
            &base_label,
            rank,
            alpha,
            &target_names,
        )?;
    }

    let report = GrpoReport {
        ok: true,
        base: base_label,
        output: args.output.to_string_lossy().to_string(),
        steps: args.steps,
        optimizer_steps,
        skipped_steps,
        resampled_groups,
        initial_valid_reward: init_eval.map(|pair| pair.0),
        initial_valid_pass_rate: init_eval.map(|pair| pair.1),
        final_valid_reward: last_eval.map(|pair| pair.0),
        final_valid_pass_rate: last_eval.map(|pair| pair.1),
        best_valid_reward: if best_reward.is_finite() { Some(best_reward) } else { None },
        best_valid_pass_rate: if best_reward.is_finite() { Some(best_pass) } else { None },
        mean_rollout_tok_s: if total_rollout_seconds > 0.0 {
            total_rollout_tokens as f64 / total_rollout_seconds
        } else {
            0.0
        },
        dflash_enabled: mtp_enabled,
        dflash_tokens_per_verify: if total_verify_steps > 0 {
            (total_accepted + total_verify_steps) as f64 / total_verify_steps as f64
        } else {
            0.0
        },
        total_seconds: started_total.elapsed().as_secs_f64(),
        torch_imported: false,
        python_runtime: false,
    };
    fs::write(
        args.output.join("summary.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

pub fn run_grpo(mut args: GrpoArgs) -> Result<GrpoReport> {
    if args.steps == 0 || args.prompts_per_step == 0 || args.group_size < 2 || args.grpo_epochs == 0 {
        bail!("Use positive --steps, --prompts-per-step, --grpo-epochs, and --group-size >= 2");
    }
    if args.max_new_tokens == 0 || args.length < 16 {
        bail!("Use positive --max-new-tokens and --length >= 16");
    }
    if !args.beta.is_finite()
        || args.beta < 0.0
        || !args.clip_eps.is_finite()
        || args.clip_eps < 0.0
        || !args.lr.is_finite()
        || !(args.lr > 0.0)
        || !args.temperature.is_finite()
        || args.temperature < 0.0
        || !args.format_bonus.is_finite()
        || args.format_bonus < 0.0
    {
        bail!("Invalid GRPO hyperparameters");
    }
    if args.output.exists() {
        bail!("Output directory already exists: {}", args.output.display());
    }

    let started_total = Instant::now();
    let (base_path, repo_id, _) = resolve_model(
        &args.base,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    if args.base_id.is_none() {
        args.base_id = repo_id;
    }
    let base_label = args.base_id.clone().unwrap_or_else(|| {
        base_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string()
    });

    let raw_cfg = read_config_value(&base_path)?;
    if is_qwen35_raw_config(&raw_cfg) {
        return run_grpo_qwen35(args, &base_path, raw_cfg);
    }
    let config = read_config(&base_path)?;
    let depth = config.num_hidden_layers;
    let draft_resolved = if let Some(ref spec) = args.draft_model {
        let (draft_path, _, _) = resolve_model(spec, None, args.cache_dir.as_deref(), None)?;
        let draft_config = read_config(&draft_path)?;
        if draft_config.vocab_size != config.vocab_size {
            bail!(
                "Draft model vocab_size ({}) does not match target vocab_size ({})",
                draft_config.vocab_size,
                config.vocab_size
            );
        }
        let dflash_cfg = parse_dflash_config(&draft_config, &config)?
            .context("--draft-model for `swage grpo` requires a DFlashDraftModel checkpoint")?;
        Some((draft_path, draft_config, dflash_cfg))
    } else {
        None
    };
    let effective_draft_tokens = args.draft_tokens.unwrap_or(7);
    if draft_resolved.is_some() && !(1..=15).contains(&effective_draft_tokens) {
        bail!("--draft-tokens must be between 1 and 15");
    }

    let (adapter_weights, rank, alpha, targets) = match args.adapter {
        Some(ref path) => {
            let (weights, adapter_rank, adapter_alpha, adapter_targets) =
                load_adapter_metadata(path)?;
            (Some(weights), adapter_rank, adapter_alpha, adapter_targets)
        }
        None => {
            if args.rank == 0 {
                bail!("GRPO requires a positive --rank or an existing --adapter");
            }
            let targets = resolve_lora_targets(args.targets.as_deref(), args.rank)?;
            let alpha = resolve_lora_alpha(args.alpha, args.rank)?;
            (None, args.rank, alpha, targets)
        }
    };

    if args.host_checkpoints {
        args.checkpoint_blocks = true;
        args.activation_storage = "bf16-host".into();
    }
    if args.stream_embeddings {
        args.host_embeddings = true;
    }
    if args.fit {
        args.nf4 = true;
        args.checkpoint_blocks = true;
        let reserve_mib = if draft_resolved.is_some() { 1536 } else { 768 };
        let vram_bytes = args.vram_gb.map(|value| (value * 1e9) as u64);
        let ram_bytes = args.ram_gb.map(|value| (value * 1e9) as u64);
        let target_arg = targets.join(",");
        let fit_report = auto_fit(
            &config,
            1,
            args.length,
            rank,
            Some(&target_arg),
            1,
            false,
            reserve_mib,
            vram_bytes,
            ram_bytes,
            args.lib_override.as_deref(),
        )?;
        if !fit_report.fits {
            bail!(
                "{}",
                fit_report
                    .advice
                    .unwrap_or_else(|| "GRPO configuration does not fit available memory".into())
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
        eprintln!(
            "[grpo-fit] ckpt={}/{depth}, storage={}, host_emb={}, stream_emb={}, host_layers={}, est={:.2}/{:.2} GB",
            args.checkpoint_layers.unwrap_or(depth),
            args.activation_storage,
            args.host_embeddings,
            args.stream_embeddings,
            args.host_layers,
            fit_report.plan.estimated_bytes as f64 / 1e9,
            fit_report.vram_budget_bytes as f64 / 1e9,
        );
    }

    if let Some(ckpt_layers) = args.checkpoint_layers {
        if ckpt_layers > depth {
            bail!("--checkpoint-layers must be <= {depth}");
        }
        args.checkpoint_blocks = ckpt_layers > 0;
        if ckpt_layers == 0 && args.activation_storage == "bf16" {
            args.activation_storage = "gpu".into();
        }
    }
    let effective_ckpt = args
        .checkpoint_layers
        .unwrap_or(if args.checkpoint_blocks { depth } else { 0 });
    validate_storage(
        &args.activation_storage,
        true,
        true,
        rank,
        args.checkpoint_blocks,
        depth,
    )?;

    let mut tokenizer = Tokenizer::from_file(base_path.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("Failed to load tokenizer.json: {err}"))?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);

    let mut stop_tokens = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    let resolved_template = detect_chat_template(
        Some(&base_path),
        &config.model_type,
        &tokenizer,
        &args.chat_template,
    )?;
    let turn_stop = if args.chat || args.system.is_some() {
        turn_stop_token_id(&resolved_template, &tokenizer)
    } else {
        None
    };
    if let Some(stop_id) = turn_stop {
        if !stop_tokens.contains(&stop_id) {
            stop_tokens.push(stop_id);
        }
    }
    let stop_append_id = turn_stop.unwrap_or(primary_eos) as i32;

    let train_records = read_grpo_records(
        &args.train,
        &tokenizer,
        primary_eos,
        args.length,
        &resolved_template,
        &args.verifier,
        args.chat,
        args.no_think,
        args.system.as_deref(),
    )?;
    let valid_records = match args.valid {
        Some(ref path) => Some(read_grpo_records(
            path,
            &tokenizer,
            primary_eos,
            args.length,
            &resolved_template,
            &args.verifier,
            args.chat,
            args.no_think,
            args.system.as_deref(),
        )?),
        None => None,
    };

    let external_verifier = ExternalVerifierConfig {
        command: args.verifier_cmd.clone(),
        url: args.verifier_url.clone(),
        timeout_ms: args.verifier_timeout_ms,
    };
    validate_external_verifier_config(
        &args.verifier,
        &train_records,
        valid_records.as_deref(),
        &external_verifier,
    )?;

    fs::create_dir_all(&args.output)?;
    let mut decoder = Decoder::new(
        &config,
        1,
        args.length,
        DecoderOptions {
            rank,
            alpha: Some(alpha),
            targets: Some(&targets),
            base: Some(&base_path),
            adapter: adapter_weights.as_deref(),
            lr: args.lr as f32,
            wd: args.wd as f32,
            graph: false,
            seed: args.seed,
            bf16: true,
            flash: true,
            nf4: args.nf4,
            checkpoint_blocks: args.checkpoint_blocks,
            checkpoint_layers: Some(effective_ckpt),
            activation_storage: &args.activation_storage,
            host_embeddings: args.host_embeddings,
            stream_embeddings: args.stream_embeddings,
            host_layers: args.host_layers,
            async_checkpoints: args.async_checkpoints,
            backend: &args.backend,
            quantize_lm_head: false,
            lib_override: args.lib_override.as_deref(),
            ..Default::default()
        },
        None,
    )?;

    let dflash_enabled = draft_resolved.is_some();
    let mut drafter: Option<Box<dyn Drafter>> = if let Some((draft_path, draft_config, dflash_cfg)) = draft_resolved {
        let use_nf4 = args.nf4 && std::env::var("SWAGE_DFLASH_BF16").as_deref() != Ok("1");
        let model = DFlashModel::load_with_adapter(
            &decoder,
            &draft_path,
            &draft_config,
            &dflash_cfg,
            args.length,
            use_nf4,
            args.draft_adapter.as_deref(),
        )?;
        Some(Box::new(DFlashDrafter::new(model)))
    } else {
        None
    };

    let mut initial_valid_reward = None;
    let mut initial_valid_pass_rate = None;
    let mut final_valid_reward = None;
    let mut final_valid_pass_rate = None;
    let mut best_valid_reward = None;
    let mut best_valid_pass_rate = None;
    let mut best_score = f64::NEG_INFINITY;

    if let Some(ref val_recs) = valid_records {
        let (val_rew, val_pass) = evaluate_grpo_valid(
            &decoder,
            drafter.as_mut(),
            &tokenizer,
            val_recs,
            args.max_new_tokens,
            args.length,
            effective_draft_tokens,
            args.repeat_penalty,
            &stop_tokens,
            args.format_bonus,
            &external_verifier,
            args.seed.wrapping_add(1_000_000),
        )?;
        initial_valid_reward = Some(val_rew);
        initial_valid_pass_rate = Some(val_pass);
        final_valid_reward = Some(val_rew);
        final_valid_pass_rate = Some(val_pass);
        best_valid_reward = Some(val_rew);
        best_valid_pass_rate = Some(val_pass);
        best_score = val_rew;
        println!(
            "{}",
            json!({
                "event": "eval",
                "step": 0,
                "valid_reward": val_rew,
                "valid_pass_rate": val_pass,
                "valid_count": val_recs.len(),
                "best": true,
            })
        );
        decoder.export(&args.output.join("best"), &config, &base_label)?;
    }

    let sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
    };
    let mut epoch_idx = 1usize;
    let mut order = epoch_order(args.seed, epoch_idx, train_records.len());
    let mut cursor = 0usize;
    let mut optimizer_steps = 0usize;
    let mut skipped_steps = 0usize;
    let mut resampled_groups = 0usize;
    let mut total_gen_tokens = 0usize;
    let mut total_decode_seconds = 0.0f64;
    let mut total_verify_steps = 0usize;
    let mut total_accepted_tokens = 0usize;
    let mut progress = crate::ui::StepProgress::new("GRPO", args.steps);

    for step_idx in 1..=args.steps {
        let step_started = Instant::now();
        let mut step_seqs: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
        let mut step_advs: Vec<f32> = Vec::new();
        let mut step_reward_sum = 0.0f64;
        let mut step_pass_sum = 0.0f64;
        let mut step_rollout_count = 0usize;
        let mut zero_var_groups = 0usize;
        let mut step_resampled = 0usize;
        let mut step_gen_tokens = 0usize;
        let mut step_decode_seconds = 0.0f64;
        let mut step_verify_steps = 0usize;
        let mut step_accepted = 0usize;

        decoder.set_lora_enabled(true)?;
        for prompt_slot in 0..args.prompts_per_step {
            let mut chosen_group: Option<(&GrpoRecord, Vec<Vec<i32>>, Vec<f32>)> = None;
            for attempt in 0..=args.resample_max_tries {
                let record_index = next_prompt_index(
                    &mut order,
                    &mut cursor,
                    &mut epoch_idx,
                    args.seed,
                    train_records.len(),
                );
                let rec = &train_records[record_index];

                let mut rewards = Vec::with_capacity(args.group_size);
                let mut rollouts = Vec::with_capacity(args.group_size);
                let limit = args.max_new_tokens.min(args.length - rec.prompt_ids.len());

                for sample_slot in 0..args.group_size {
                    let mut token_ids = rec.prompt_ids.clone();
                    let logits = decoder.prefill(&rec.prompt_ids)?;
                    if let Some(ref mut d) = drafter {
                        d.prefill(&rec.prompt_ids)?;
                    }
                    let rollout_seed = args
                        .seed
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add((step_idx as u64) * 1009)
                        .wrapping_add((prompt_slot as u64) * 97)
                        .wrapping_add((attempt as u64) * 17)
                        .wrapping_add(sample_slot as u64);
                    let mut rng = ChaCha8Rng::seed_from_u64(rollout_seed);
                    let outcome = run_generation_turn(
                        &decoder,
                        drafter.as_mut(),
                        &tokenizer,
                        logits,
                        &mut token_ids,
                        limit,
                        args.length,
                        effective_draft_tokens,
                        sampling,
                        &stop_tokens,
                        true,
                        false,
                        &mut rng,
                    )?;
                    let (reward, passed) = score_completion_with_external(
                        &outcome.completion,
                        rec,
                        args.format_bonus,
                        &external_verifier,
                    );
                    rewards.push(reward);
                    step_reward_sum += f64::from(reward);
                    if passed {
                        step_pass_sum += 1.0;
                    }
                    step_rollout_count += 1;
                    step_gen_tokens += outcome.generated.len();
                    step_decode_seconds += outcome.decode_seconds;
                    step_verify_steps += outcome.verify_steps;
                    step_accepted += outcome.total_accepted;

                    let mut comp_ids: Vec<i32> = outcome.generated.iter().map(|&id| id as i32).collect();
                    if outcome.stop_reason == "eos" {
                        comp_ids.push(stop_append_id);
                    }
                    rollouts.push(comp_ids);
                }

                let (advs, zero_var) = compute_group_advantages(&rewards);
                if !zero_var {
                    chosen_group = Some((rec, rollouts, advs));
                    break;
                }
                if attempt < args.resample_max_tries {
                    resampled_groups += 1;
                    step_resampled += 1;
                } else {
                    zero_var_groups += 1;
                }
            }
            let Some((rec, rollouts, advs)) = chosen_group else {
                continue;
            };
            for (comp_ids, adv) in rollouts.into_iter().zip(advs.into_iter()) {
                if let Some(seq) = build_grpo_sequence(&rec.prompt_ids, &comp_ids, args.length) {
                    step_seqs.push(seq);
                    step_advs.push(adv);
                }
            }
        }

        total_gen_tokens += step_gen_tokens;
        total_decode_seconds += step_decode_seconds;
        total_verify_steps += step_verify_steps;
        total_accepted_tokens += step_accepted;

        let step_lr = rate_at(args.lr, args.warmup_steps, args.decay_steps, step_idx);
        let mut last_loss = 0.0f64;
        let mut last_kl = 0.0f64;
        let mut last_clip = 0.0f64;
        let mut last_abs_adv = 0.0f64;
        let mut last_grad_norm = 0.0f32;

        if step_seqs.is_empty() {
            skipped_steps += 1;
        } else {
            let ref_logprobs: Option<Vec<Vec<f32>>> = if args.beta > 0.0 {
                let mut refs = Vec::with_capacity(step_seqs.len());
                for (tokens, targets) in &step_seqs {
                    refs.push(decoder.token_logprobs(tokens, targets, false)?);
                }
                Some(refs)
            } else {
                None
            };
            let old_logprobs: Option<Vec<Vec<f32>>> = if args.grpo_epochs > 1 {
                let mut olds = Vec::with_capacity(step_seqs.len());
                for (tokens, targets) in &step_seqs {
                    olds.push(decoder.token_logprobs(tokens, targets, true)?);
                }
                Some(olds)
            } else {
                None
            };
            for _ in 0..args.grpo_epochs {
                let metrics = decoder.grpo_group(
                    &step_seqs,
                    ref_logprobs.as_deref(),
                    old_logprobs.as_deref(),
                    &step_advs,
                    args.beta as f32,
                    args.clip_eps as f32,
                    Some(step_lr as f32),
                    args.max_grad_norm as f32,
                    true,
                    None,
                )?;
                last_loss = metrics.loss;
                last_kl = metrics.mean_kl;
                last_clip = metrics.clip_fraction;
                last_abs_adv = metrics.mean_abs_advantage;
                last_grad_norm = metrics.grad_norm;
                optimizer_steps += 1;
            }
        }

        let mean_reward = step_reward_sum / step_rollout_count.max(1) as f64;
        let pass_rate = step_pass_sum / step_rollout_count.max(1) as f64;
        let rollout_tok_s = if step_decode_seconds > 0.0 {
            step_gen_tokens as f64 / step_decode_seconds
        } else {
            0.0
        };
        let step_tpv = if step_verify_steps > 0 {
            (step_accepted + step_verify_steps) as f64 / step_verify_steps as f64
        } else {
            0.0
        };
        let step_tone = if step_seqs.is_empty() {
            crate::ui::StatusTone::Warning
        } else {
            crate::ui::StatusTone::Active
        };
        progress.update(
            step_idx,
            &format!(
                "reward {mean_reward:.3}  pass {:.0}%  {rollout_tok_s:.1} tok/s",
                pass_rate * 100.0
            ),
            step_tone,
        );
        println!(
            "{}",
            json!({
                "event": "step",
                "step": step_idx,
                "mean_reward": mean_reward,
                "pass_rate": pass_rate,
                "zero_var_groups": zero_var_groups,
                "resampled_groups": step_resampled,
                "active_sequences": step_seqs.len(),
                "loss": last_loss,
                "mean_kl": last_kl,
                "clip_fraction": last_clip,
                "mean_abs_advantage": last_abs_adv,
                "grad_norm": last_grad_norm,
                "lr": step_lr,
                "rollout_tok_s": rollout_tok_s,
                "dflash_tokens_per_verify": step_tpv,
                "step_seconds": step_started.elapsed().as_secs_f64(),
            })
        );

        let should_eval = args.eval_every > 0 && (step_idx % args.eval_every == 0 || step_idx == args.steps);
        let mut step_valid_reward: Option<f64> = None;
        let mut step_valid_pass_rate: Option<f64> = None;
        if let Some(ref val_recs) = valid_records {
            if should_eval {
                let (val_rew, val_pass) = evaluate_grpo_valid(
                    &decoder,
                    drafter.as_mut(),
                    &tokenizer,
                    val_recs,
                    args.max_new_tokens,
                    args.length,
                    effective_draft_tokens,
                    args.repeat_penalty,
                    &stop_tokens,
                    args.format_bonus,
                    &external_verifier,
                    args.seed.wrapping_add(1_000_000),
                )?;
                final_valid_reward = Some(val_rew);
                final_valid_pass_rate = Some(val_pass);
                step_valid_reward = Some(val_rew);
                step_valid_pass_rate = Some(val_pass);
                let is_best = val_rew > best_score;
                if is_best {
                    best_score = val_rew;
                    best_valid_reward = Some(val_rew);
                    best_valid_pass_rate = Some(val_pass);
                    decoder.export(&args.output.join("best"), &config, &base_label)?;
                    progress.set_status(crate::ui::StatusTone::Improved);
                }
                println!(
                    "{}",
                    json!({
                        "event": "eval",
                        "step": step_idx,
                        "valid_reward": val_rew,
                        "valid_pass_rate": val_pass,
                        "valid_count": val_recs.len(),
                        "best": is_best,
                    })
                );
            }
        } else if mean_reward > best_score {
            best_score = mean_reward;
            decoder.export(&args.output.join("best"), &config, &base_label)?;
            progress.set_status(crate::ui::StatusTone::Improved);
        }
        crate::ui::append_metric_jsonl(
            &args.output,
            &json!({
                "kind": "grpo",
                "step": step_idx,
                "optimizer_steps": optimizer_steps,
                "skipped": step_seqs.is_empty(),
                "mean_reward": mean_reward,
                "pass_rate": pass_rate,
                "mean_kl": last_kl,
                "rollout_tok_s": rollout_tok_s,
                "valid_reward": step_valid_reward,
                "valid_pass_rate": step_valid_pass_rate,
                "ts_ms": crate::ui::unix_timestamp_ms(),
            }),
        );
    }
    progress.finish_summary(
        &format!(
            "{optimizer_steps} opt / {skipped_steps} skipped  resampled {resampled_groups}"
        ),
        if optimizer_steps > 0 {
            crate::ui::StatusTone::Improved
        } else {
            crate::ui::StatusTone::Warning
        },
    );

    decoder.export(&args.output, &config, &base_label)?;
    let mean_rollout_tok_s = if total_decode_seconds > 0.0 {
        total_gen_tokens as f64 / total_decode_seconds
    } else {
        0.0
    };
    let dflash_tokens_per_verify = if total_verify_steps > 0 {
        (total_accepted_tokens + total_verify_steps) as f64 / total_verify_steps as f64
    } else {
        0.0
    };
    let report = GrpoReport {
        ok: true,
        base: args.base,
        output: args.output.display().to_string(),
        steps: args.steps,
        optimizer_steps,
        skipped_steps,
        resampled_groups,
        initial_valid_reward,
        initial_valid_pass_rate,
        final_valid_reward,
        final_valid_pass_rate,
        best_valid_reward,
        best_valid_pass_rate,
        mean_rollout_tok_s,
        dflash_enabled,
        dflash_tokens_per_verify,
        total_seconds: started_total.elapsed().as_secs_f64(),
        torch_imported: false,
        python_runtime: false,
    };
    fs::write(
        args.output.join("summary.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse_config;
    use crate::generate::{generate_text, GenerateArgs};
    use safetensors::tensor::{Dtype, TensorView};

    fn make_record(verifier: &str, answer: Option<&str>, keys: &[&str], pattern: Option<&str>) -> GrpoRecord {
        GrpoRecord {
            prompt_ids: vec![1, 2, 3],
            prompt_text: "prompt".to_string(),
            answer: answer.map(String::from),
            verifier: verifier.to_string(),
            required_keys: keys.iter().map(|key_name| (*key_name).to_string()).collect(),
            pattern: pattern.map(String::from),
            metadata: Value::Null,
        }
    }

    #[test]
    fn grpo_verifiers_and_advantages() {
        // Math verifier: boxed, nested braces, ####, Answer:, fraction, format bonus.
        let math_rec = make_record("math", Some("42"), &[], None);
        assert_eq!(score_completion("Therefore \\boxed{42}.", &math_rec, 0.0), (1.0, true));
        assert_eq!(score_completion("Therefore \\boxed{42}.", &math_rec, 0.1), (1.1, true));
        assert_eq!(score_completion("Steps\n#### 42", &math_rec, 0.0), (1.0, true));
        assert_eq!(score_completion("Final Answer: $42.00$", &math_rec, 0.0), (1.0, true));
        assert_eq!(score_completion("So it is 42", &math_rec, 0.1), (1.0, true));
        assert_eq!(score_completion("Therefore \\boxed{41}", &math_rec, 0.1), (0.1, false));
        let frac_rec = make_record("math", Some("1/2"), &[], None);
        assert_eq!(score_completion("\\boxed{0.5}", &frac_rec, 0.0), (1.0, true));
        let nested_rec = make_record("math", Some("\\frac{1}{2}"), &[], None);
        assert_eq!(score_completion("\\boxed{\\frac{1}{2}}", &nested_rec, 0.0), (1.0, true));

        // JSON verifier: fenced block, exact match, required_keys partial/full, invalid.
        let json_keys = make_record("json", None, &["a", "b"], None);
        assert_eq!(score_completion("```json\n{\"a\": 1, \"b\": 2}\n```", &json_keys, 0.0), (1.0, true));
        assert_eq!(score_completion("{\"a\": 1}", &json_keys, 0.0), (0.75, false));
        assert_eq!(score_completion("not json", &json_keys, 0.0), (0.0, false));
        let json_exact = make_record("json", Some("{\"x\": 7}"), &["x"], None);
        assert_eq!(score_completion("{\"x\":7}", &json_exact, 0.0), (1.0, true));
        assert_eq!(score_completion("{\"x\":8}", &json_exact, 0.0), (0.5, false));
        let json_no_keys = make_record("json", Some("{\"x\": 7}"), &[], None);
        assert_eq!(score_completion("{\"x\":8}", &json_no_keys, 0.0), (0.5, false));

        // Exact & contains verifiers.
        let exact_rec = make_record("exact", Some("yes"), &[], None);
        assert_eq!(score_completion("  yes \n", &exact_rec, 0.0), (1.0, true));
        assert_eq!(score_completion("yes!", &exact_rec, 0.0), (0.0, false));
        let contains_rec = make_record("contains", None, &[], Some("OK-123"));
        assert_eq!(score_completion("Result: OK-123 done", &contains_rec, 0.0), (1.0, true));
        assert_eq!(score_completion("Result: NOPE", &contains_rec, 0.0), (0.0, false));

        // Group advantages: zero variance and normalized.
        let (zero_advs, is_zero) = compute_group_advantages(&[1.0, 1.0, 1.0, 1.0]);
        assert!(is_zero);
        assert!(zero_advs.iter().all(|&v| v == 0.0));
        let (advs, is_zero) = compute_group_advantages(&[0.0, 0.0, 1.0, 1.0]);
        assert!(!is_zero);
        assert!((advs[0] + 1.0).abs() < 1e-5);
        assert!((advs[2] - 1.0).abs() < 1e-5);

        // Sequence builder: prompt masked to -100, shifted response supervised.
        let (inputs, targets) = build_grpo_sequence(&[10, 11, 12], &[20, 21], 8).unwrap();
        assert_eq!(inputs, vec![10, 11, 12, 20, 0, 0, 0, 0]);
        assert_eq!(targets, vec![-100, -100, 20, 21, -100, -100, -100, -100]);
        assert!(build_grpo_sequence(&[10, 11], &[], 8).is_none());
    }

    fn write_tiny_dflash_checkpoint(dir: &Path, vocab_size: usize, block_size: usize, seed: u64) {
        let _ = fs::remove_dir_all(dir);
        fs::create_dir_all(dir).unwrap();
        let hidden = 128usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 64usize;
        let ff = 192usize;
        let target_layers = [0i32, 1i32];
        let draft_config_json = json!({
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": ff,
            "num_hidden_layers": 1,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0,
            "block_size": block_size,
            "mask_token_id": vocab_size - 1,
            "dflash_config": {
                "mask_token_id": vocab_size - 1,
                "target_layer_ids": target_layers,
            }
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&draft_config_json).unwrap(),
        )
        .unwrap();
        let mut state = seed;
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let next_val = |rng: &mut u64, scale: f32| -> f32 {
            *rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((*rng >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        };
        let push_mat = |rng: &mut u64, out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, rows: usize, cols: usize| {
            let mut raw = Vec::with_capacity(rows * cols * 4);
            for _ in 0..(rows * cols) {
                raw.extend_from_slice(&next_val(rng, 0.08).to_le_bytes());
            }
            out.push((name, vec![rows, cols], raw));
        };
        let push_norm = |rng: &mut u64, out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, len: usize| {
            let mut raw = Vec::with_capacity(len * 4);
            for _ in 0..len {
                raw.extend_from_slice(&(1.0f32 + next_val(rng, 0.1)).to_le_bytes());
            }
            out.push((name, vec![len], raw));
        };
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        push_mat(&mut state, &mut owned, "fc.weight".into(), hidden, target_layers.len() * hidden);
        push_norm(&mut state, &mut owned, "hidden_norm.weight".into(), hidden);
        push_norm(&mut state, &mut owned, "layers.0.input_layernorm.weight".into(), hidden);
        push_mat(&mut state, &mut owned, "layers.0.self_attn.q_proj.weight".into(), q_dim, hidden);
        push_norm(&mut state, &mut owned, "layers.0.self_attn.q_norm.weight".into(), head_dim);
        push_mat(&mut state, &mut owned, "layers.0.self_attn.k_proj.weight".into(), kv_dim, hidden);
        push_norm(&mut state, &mut owned, "layers.0.self_attn.k_norm.weight".into(), head_dim);
        push_mat(&mut state, &mut owned, "layers.0.self_attn.v_proj.weight".into(), kv_dim, hidden);
        push_mat(&mut state, &mut owned, "layers.0.self_attn.o_proj.weight".into(), hidden, q_dim);
        push_norm(&mut state, &mut owned, "layers.0.post_attention_layernorm.weight".into(), hidden);
        push_mat(&mut state, &mut owned, "layers.0.mlp.gate_proj.weight".into(), ff, hidden);
        push_mat(&mut state, &mut owned, "layers.0.mlp.up_proj.weight".into(), ff, hidden);
        push_mat(&mut state, &mut owned, "layers.0.mlp.down_proj.weight".into(), hidden, ff);
        push_norm(&mut state, &mut owned, "norm.weight".into(), hidden);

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
    fn grpo_end_to_end_tiny_with_dflash_and_adapter_reload() {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("swage-grpo-e2e-{pid}"));
        let base_dir = root.join("base");
        let draft_dir = root.join("draft");
        let out_dir = root.join("out");
        let train_path = root.join("train.jsonl");
        let valid_path = root.join("valid.jsonl");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&base_dir).unwrap();

        let vocab_size = 64usize;
        let model_cfg = parse_config(json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0,
            "eos_token_id": 0
        }))
        .unwrap();

        let mut vocab = serde_json::Map::new();
        vocab.insert("<eos>".to_string(), json!(0));
        for index in 1..vocab_size {
            vocab.insert(format!("t{index}"), json!(index));
        }
        let tokenizer_json = json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "t1"
            },
            "pre_tokenizer": { "type": "Whitespace" },
            "decoder": { "type": "Sequence", "decoders": [] }
        });
        fs::write(base_dir.join("tokenizer.json"), tokenizer_json.to_string()).unwrap();

        let exporter = Decoder::new(
            &model_cfg,
            1,
            48,
            DecoderOptions {
                seed: 23,
                graph: false,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        exporter.export(&base_dir, &model_cfg, "tiny-grpo-base").unwrap();
        drop(exporter);

        write_tiny_dflash_checkpoint(&draft_dir, vocab_size, 4, 71);
        let dataset_lines = [
            json!({"prompt": "t2 t3 t4", "pattern": "t5"}),
            json!({"prompt": "t6 t7 t8", "pattern": "t9"}),
        ]
        .iter()
        .map(|row| row.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(&train_path, &dataset_lines).unwrap();
        fs::write(&valid_path, &dataset_lines).unwrap();

        let report = run_grpo(GrpoArgs {
            base: base_dir.display().to_string(),
            train: train_path,
            valid: Some(valid_path),
            output: out_dir.clone(),
            adapter: None,
            draft_model: Some(draft_dir.display().to_string()),
            draft_adapter: None,
            draft_tokens: Some(3),
            verifier: "contains".to_string(),
            verifier_cmd: None,
            verifier_url: None,
            verifier_timeout_ms: 10_000,
            format_bonus: 0.0,
            steps: 3,
            prompts_per_step: 2,
            group_size: 4,
            resample_max_tries: 0,
            grpo_epochs: 2,
            max_new_tokens: 8,
            length: 32,
            temperature: 1.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            beta: 0.04,
            clip_eps: 0.2,
            rank: 4,
            alpha: Some(8.0),
            targets: None,
            lr: 5e-4,
            wd: 0.0,
            max_grad_norm: 1.0,
            warmup_steps: 0,
            decay_steps: 0,
            eval_every: 3,
            seed: 42,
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
            activation_storage: "bf16".to_string(),
            backend: "native".to_string(),
            chat: false,
            no_think: false,
            system: None,
            chat_template: "auto".to_string(),
            base_id: None,
            revision: None,
            cache_dir: None,
            lib_override: None,
        })
        .unwrap();

        assert!(report.ok);
        assert!(report.dflash_enabled);
        assert!(report.dflash_tokens_per_verify > 0.0);
        assert!(report.mean_rollout_tok_s > 0.0);
        assert!(report.initial_valid_reward.is_some());
        assert!(report.final_valid_reward.is_some());
        assert!(out_dir.join("adapter_model.safetensors").is_file());
        assert!(out_dir.join("adapter_config.json").is_file());
        assert!(out_dir.join("best").join("adapter_model.safetensors").is_file());
        let summary_path = out_dir.join("summary.json");
        assert!(summary_path.is_file());
        let summary_json: Value =
            serde_json::from_str(&fs::read_to_string(&summary_path).unwrap()).unwrap();
        assert_eq!(summary_json["ok"], true);

        let reloaded = generate_text(GenerateArgs {
            base: base_dir.display().to_string(),
            prompt: "t2 t3 t4".to_string(),
            adapter: Some(out_dir.join("best")),
            revision: None,
            cache_dir: None,
            max_new_tokens: 6,
            length: Some(32),
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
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
            speculative: "dflash".to_string(),
            draft_model: Some(draft_dir.display().to_string()),
            draft_adapter: None,
            draft_tokens: Some(3),
            json_object: false,
            json_schema: None,
            lib_override: None,
        })
        .unwrap();
        assert!(reloaded.ok);
        assert_eq!(reloaded.generated_tokens, 6);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dynamic_prompt_resampling_rescues_zero_variance_and_bounds_retries() {
        let mut order = epoch_order(7, 0, 4);
        let mut cursor = 0usize;
        let mut epoch_index = 0usize;
        let mut draws = 0usize;
        let mut rescued = false;
        for attempt in 0..=3 {
            let _picked = next_prompt_index(&mut order, &mut cursor, &mut epoch_index, 7, 4);
            draws += 1;
            let rewards = if attempt == 0 {
                vec![1.0, 1.0, 1.0, 1.0]
            } else {
                vec![0.0, 1.0, 0.0, 1.0]
            };
            let (_, zero_variance) = compute_group_advantages(&rewards);
            if !zero_variance {
                rescued = true;
                break;
            }
        }
        assert!(rescued);
        assert_eq!(draws, 2);

        let mut bounded_draws = 0usize;
        for _attempt in 0..=2 {
            let _picked = next_prompt_index(&mut order, &mut cursor, &mut epoch_index, 7, 4);
            bounded_draws += 1;
            let (_, zero_variance) = compute_group_advantages(&[0.0, 0.0, 0.0, 0.0]);
            assert!(zero_variance);
        }
        assert_eq!(bounded_draws, 3);
    }

    #[test]
    fn external_cmd_verifier_scores_json_float_and_timeout() {
        let json_rec = make_record("cmd", Some("42"), &[], None);
        let float_rec = make_record("cmd", Some("42"), &[], None);
        #[cfg(windows)]
        let (json_cmd, float_cmd, timeout_cmd) = (
            "echo {\"reward\": 0.75, \"passed\": true}",
            "echo 0.25",
            "ping -n 5 127.0.0.1 >nul",
        );
        #[cfg(not(windows))]
        let (json_cmd, float_cmd, timeout_cmd) = (
            "printf '{\"reward\": 0.75, \"passed\": true}'",
            "printf '0.25'",
            "sleep 5",
        );
        let json_cfg = ExternalVerifierConfig {
            command: Some(json_cmd.to_string()),
            url: None,
            timeout_ms: 5_000,
        };
        assert_eq!(
            score_completion_with_external("42", &json_rec, 0.0, &json_cfg),
            (0.75, true)
        );
        let float_cfg = ExternalVerifierConfig {
            command: Some(float_cmd.to_string()),
            url: None,
            timeout_ms: 5_000,
        };
        assert_eq!(
            score_completion_with_external("42", &float_rec, 0.0, &float_cfg),
            (0.25, true)
        );
        let timeout_cfg = ExternalVerifierConfig {
            command: Some(timeout_cmd.to_string()),
            url: None,
            timeout_ms: 150,
        };
        assert_eq!(
            score_completion_with_external("42", &json_rec, 0.0, &timeout_cfg),
            (0.0, false)
        );
    }

    #[test]
    fn external_http_verifier_scores_via_local_server() {
        use std::net::TcpListener;
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request_bytes = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let read_len = stream.read(&mut chunk).unwrap();
                if read_len == 0 {
                    break;
                }
                request_bytes.extend_from_slice(&chunk[..read_len]);
                let snapshot = String::from_utf8_lossy(&request_bytes);
                if let Some((headers, body)) = snapshot.split_once("\r\n\r\n") {
                    let content_length = headers
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            if name.trim().eq_ignore_ascii_case("content-length") {
                                value.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    if body.len() >= content_length {
                        break;
                    }
                }
            }
            let request_text = String::from_utf8_lossy(&request_bytes);
            assert!(request_text.contains("\"completion\":\"\\\\boxed{42}\"") || request_text.contains("42"));
            let body = "{\"reward\": 1.0, \"passed\": true}";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        let http_rec = make_record("http", Some("42"), &[], None);
        let http_cfg = ExternalVerifierConfig {
            command: None,
            url: Some(format!("http://127.0.0.1:{port}/verify")),
            timeout_ms: 5_000,
        };
        assert_eq!(
            score_completion_with_external("\\boxed{42}", &http_rec, 0.0, &http_cfg),
            (1.0, true)
        );
        server.join().unwrap();
    }
}
