//! Chat template detection, assistant-only loss masking, and DPO chat formatting.
//!
//! Mirrors `native/chat_template.py` token for token.

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value;
use tokenizers::Tokenizer;

pub const CHAT_TEMPLATES: [&str; 9] = [
    "auto", "jinja", "chatml", "llama3", "llama2", "gemma", "phi3", "mistral", "plain",
];

/// Evaluates a HuggingFace Jinja2 `chat_template` natively using `minijinja`.
#[allow(dead_code)]
pub fn render_jinja_chat_template(
    template_str: &str,
    messages: &Value,
    tools: Option<&Value>,
    add_generation_prompt: bool,
    enable_thinking: bool,
    bos_token: &str,
    eos_token: &str,
) -> Result<String> {
    let mut env = minijinja::Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.add_filter("tojson", |value: minijinja::Value| -> std::result::Result<String, minijinja::Error> {
        serde_json::to_string(&value).map_err(|error| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, error.to_string())
        })
    });
    env.add_function("raise_exception", |message: String| -> std::result::Result<String, minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
    });
    env.add_template("chat", template_str)
        .context("Failed to compile Jinja2 chat_template")?;
    let template = env.get_template("chat")?;
    let mut ctx_map = serde_json::Map::new();
    ctx_map.insert("messages".to_string(), messages.clone());
    ctx_map.insert("add_generation_prompt".to_string(), serde_json::json!(add_generation_prompt));
    ctx_map.insert("enable_thinking".to_string(), serde_json::json!(enable_thinking));
    ctx_map.insert("bos_token".to_string(), serde_json::json!(bos_token));
    ctx_map.insert("eos_token".to_string(), serde_json::json!(eos_token));
    if let Some(tool_list) = tools {
        ctx_map.insert("tools".to_string(), tool_list.clone());
    }
    let rendered = template
        .render(Value::Object(ctx_map))
        .context("Failed to render Jinja2 chat_template")?;
    Ok(rendered)
}

fn read_template_hint(base_dir: Option<&Path>) -> String {
    let Some(dir) = base_dir else {
        return String::new();
    };
    if crate::gguf::is_gguf_path(dir) {
        return crate::gguf::read_chat_template(dir).unwrap_or_default();
    }
    let path = dir.join("tokenizer_config.json");
    let Ok(raw_text) = fs::read_to_string(path) else {
        return String::new();
    };
    let Ok(payload) = serde_json::from_str::<Value>(&raw_text) else {
        return String::new();
    };
    match payload.get("chat_template") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| item.get("template").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

pub fn detect_chat_template(
    base_dir: Option<&Path>,
    model_type: &str,
    tokenizer: &Tokenizer,
    requested: &str,
) -> Result<String> {
    if !CHAT_TEMPLATES.contains(&requested) {
        bail!(
            "Unsupported chat template '{requested}'. Expected one of: {}.",
            CHAT_TEMPLATES.join(", ")
        );
    }
    if requested != "auto" {
        return Ok(requested.to_string());
    }
    let template_text = read_template_hint(base_dir);
    if (tokenizer.token_to_id("<|start_header_id|>").is_some()
        && tokenizer.token_to_id("<|eot_id|>").is_some())
        || template_text.contains("<|start_header_id|>")
    {
        return Ok("llama3".to_string());
    }
    if matches!(
        model_type,
        "qwen2" | "qwen3" | "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_moe"
    )
        || (tokenizer.token_to_id("<|im_start|>").is_some()
            && tokenizer.token_to_id("<|im_end|>").is_some())
        || template_text.contains("<|im_start|>")
    {
        return Ok("chatml".to_string());
    }
    if matches!(model_type, "gemma3" | "gemma3_text" | "gemma4")
        || tokenizer.token_to_id("<start_of_turn>").is_some()
        || template_text.contains("<start_of_turn>")
    {
        return Ok("gemma".to_string());
    }
    if model_type == "phi3"
        || (tokenizer.token_to_id("<|user|>").is_some()
            && tokenizer.token_to_id("<|end|>").is_some())
        || template_text.contains("<|user|>")
    {
        return Ok("phi3".to_string());
    }
    if matches!(
        model_type,
        "mistral" | "mistral3" | "ministral3" | "ministral"
    ) {
        return Ok("mistral".to_string());
    }
    if template_text.contains("[/INST]") {
        return Ok("llama2".to_string());
    }
    Ok("plain".to_string())
}

pub fn turn_stop_token_id(template_name: &str, tokenizer: &Tokenizer) -> Option<usize> {
    match template_name {
        "chatml" => tokenizer.token_to_id("<|im_end|>").map(|id| id as usize),
        "llama3" => tokenizer.token_to_id("<|eot_id|>").map(|id| id as usize),
        "gemma" => tokenizer.token_to_id("<end_of_turn>").map(|id| id as usize),
        "phi3" => tokenizer.token_to_id("<|end|>").map(|id| id as usize),
        "llama2" | "mistral" => tokenizer.token_to_id("</s>").map(|id| id as usize),
        _ => None,
    }
}

pub fn validate_messages(
    value: &Value,
    require_assistant: bool,
    line_number: usize,
) -> Result<Vec<(String, String)>> {
    let location = if line_number > 0 {
        format!(" at line {line_number}")
    } else {
        String::new()
    };
    let Some(entries) = value.as_array() else {
        bail!("Expected a non-empty messages list{location}");
    };
    if entries.is_empty() {
        bail!("Expected a non-empty messages list{location}");
    }
    let mut parsed = Vec::with_capacity(entries.len());
    let mut has_assistant = false;
    for entry in entries {
        let Some(object) = entry.as_object() else {
            bail!("Expected message object{location}");
        };
        let role = object
            .get("role")
            .and_then(Value::as_str)
            .with_context(|| format!("Expected role and string content{location}"))?;
        let content = object
            .get("content")
            .and_then(Value::as_str)
            .with_context(|| format!("Expected role and string content{location}"))?;
        if !matches!(role, "system" | "user" | "assistant") {
            bail!("Expected role in (system, user, assistant){location}");
        }
        if role == "assistant" {
            if content.is_empty() {
                bail!("Empty assistant message{location}");
            }
            has_assistant = true;
        }
        parsed.push((role.to_string(), content.to_string()));
    }
    if require_assistant && !has_assistant {
        bail!("Expected at least one assistant message{location}");
    }
    Ok(parsed)
}

fn encode_piece(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let encoded = tokenizer
        .encode(text, false)
        .map_err(|err| anyhow::anyhow!("Tokenize error: {err}"))?;
    Ok(encoded.get_ids().iter().map(|id| *id as i32).collect())
}

fn append_segment(
    all_ids: &mut Vec<i32>,
    supervised: &mut Vec<bool>,
    segment: &[i32],
    is_supervised: bool,
) {
    all_ids.extend_from_slice(segment);
    supervised.extend(std::iter::repeat_n(is_supervised, segment.len()));
}

fn format_turns(
    messages: &[(String, String)],
    tokenizer: &Tokenizer,
    eos: usize,
    template_name: &str,
    add_generation_prompt: bool,
    no_think: bool,
) -> Result<(Vec<i32>, Vec<bool>)> {
    let mut all_ids = Vec::new();
    let mut supervised = Vec::new();
    match template_name {
        "chatml" => {
            let turn_end_id = tokenizer
                .token_to_id("<|im_end|>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            let think_block = if no_think {
                if let (Some(open_id), Some(close_id)) = (
                    tokenizer.token_to_id("<think>"),
                    tokenizer.token_to_id("</think>"),
                ) {
                    let newlines = encode_piece(tokenizer, "\n\n")?;
                    let mut block = Vec::with_capacity(2 + newlines.len() * 2);
                    block.push(open_id as i32);
                    block.extend_from_slice(&newlines);
                    block.push(close_id as i32);
                    block.extend_from_slice(&newlines);
                    block
                } else {
                    encode_piece(tokenizer, "<think>\n\n</think>\n\n")?
                }
            } else {
                Vec::new()
            };
            for (role, content) in messages {
                let is_assistant = role == "assistant";
                let header = encode_piece(tokenizer, &format!("<|im_start|>{role}\n"))?;
                let body = encode_piece(tokenizer, content)?;
                let newline = encode_piece(tokenizer, "\n")?;
                append_segment(&mut all_ids, &mut supervised, &header, false);
                if is_assistant && !think_block.is_empty() && !content.trim_start().starts_with("<think>") {
                    append_segment(&mut all_ids, &mut supervised, &think_block, false);
                }
                append_segment(&mut all_ids, &mut supervised, &body, is_assistant);
                append_segment(&mut all_ids, &mut supervised, &[turn_end_id], is_assistant);
                append_segment(&mut all_ids, &mut supervised, &newline, false);
            }
            if add_generation_prompt {
                let prompt = encode_piece(tokenizer, "<|im_start|>assistant\n")?;
                append_segment(&mut all_ids, &mut supervised, &prompt, false);
            }
        }
        "llama3" => {
            if let Some(bos_id) = tokenizer.token_to_id("<|begin_of_text|>") {
                append_segment(&mut all_ids, &mut supervised, &[bos_id as i32], false);
            }
            let turn_end_id = tokenizer
                .token_to_id("<|eot_id|>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            for (role, content) in messages {
                let is_assistant = role == "assistant";
                let header = encode_piece(
                    tokenizer,
                    &format!("<|start_header_id|>{role}<|end_header_id|>\n\n"),
                )?;
                let body = encode_piece(tokenizer, content)?;
                append_segment(&mut all_ids, &mut supervised, &header, false);
                append_segment(&mut all_ids, &mut supervised, &body, is_assistant);
                append_segment(&mut all_ids, &mut supervised, &[turn_end_id], is_assistant);
            }
            if add_generation_prompt {
                let prompt = encode_piece(
                    tokenizer,
                    "<|start_header_id|>assistant<|end_header_id|>\n\n",
                )?;
                append_segment(&mut all_ids, &mut supervised, &prompt, false);
            }
        }
        "llama2" | "mistral" => {
            let bos_id = tokenizer.token_to_id("<s>").map(|id| id as i32);
            let turn_end_id = tokenizer
                .token_to_id("</s>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            let mut pending_system: Option<String> = None;
            for (role, content) in messages {
                match role.as_str() {
                    "system" => {
                        pending_system = Some(match pending_system.take() {
                            Some(existing) => format!("{existing}\n{content}"),
                            None => content.clone(),
                        });
                    }
                    "user" => {
                        if let Some(bos) = bos_id {
                            append_segment(&mut all_ids, &mut supervised, &[bos], false);
                        }
                        let header_text = if let Some(system_text) = pending_system.take() {
                            format!("[INST] <<SYS>>\n{system_text}\n<</SYS>>\n\n{content} [/INST] ")
                        } else {
                            format!("[INST] {content} [/INST] ")
                        };
                        let header = encode_piece(tokenizer, &header_text)?;
                        append_segment(&mut all_ids, &mut supervised, &header, false);
                    }
                    _ => {
                        let body = encode_piece(tokenizer, content)?;
                        append_segment(&mut all_ids, &mut supervised, &body, true);
                        append_segment(&mut all_ids, &mut supervised, &[turn_end_id], true);
                    }
                }
            }
        }
        "gemma" => {
            let turn_end_id = tokenizer
                .token_to_id("<end_of_turn>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            let mut pending_system: Option<String> = None;
            for (role, content) in messages {
                match role.as_str() {
                    "system" => {
                        pending_system = Some(match pending_system.take() {
                            Some(existing) => format!("{existing}\n{content}"),
                            None => content.clone(),
                        });
                    }
                    "user" => {
                        let text = if let Some(system_text) = pending_system.take() {
                            format!("{system_text}\n\n{content}")
                        } else {
                            content.clone()
                        };
                        let header = encode_piece(tokenizer, &format!("<start_of_turn>user\n{text}"))?;
                        append_segment(&mut all_ids, &mut supervised, &header, false);
                        append_segment(&mut all_ids, &mut supervised, &[turn_end_id], false);
                        let newline = encode_piece(tokenizer, "\n")?;
                        append_segment(&mut all_ids, &mut supervised, &newline, false);
                    }
                    _ => {
                        let header = encode_piece(tokenizer, "<start_of_turn>model\n")?;
                        let body = encode_piece(tokenizer, content)?;
                        append_segment(&mut all_ids, &mut supervised, &header, false);
                        append_segment(&mut all_ids, &mut supervised, &body, true);
                        append_segment(&mut all_ids, &mut supervised, &[turn_end_id], true);
                        let newline = encode_piece(tokenizer, "\n")?;
                        append_segment(&mut all_ids, &mut supervised, &newline, false);
                    }
                }
            }
            if add_generation_prompt {
                let prompt = encode_piece(tokenizer, "<start_of_turn>model\n")?;
                append_segment(&mut all_ids, &mut supervised, &prompt, false);
            }
        }
        "phi3" => {
            let turn_end_id = tokenizer
                .token_to_id("<|end|>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            for (role, content) in messages {
                let role_tag = match role.as_str() {
                    "system" => "<|system|>\n",
                    "user" => "<|user|>\n",
                    _ => "<|assistant|>\n",
                };
                let is_assistant = role == "assistant";
                let header = encode_piece(tokenizer, role_tag)?;
                let body = encode_piece(tokenizer, content)?;
                append_segment(&mut all_ids, &mut supervised, &header, false);
                append_segment(&mut all_ids, &mut supervised, &body, is_assistant);
                append_segment(&mut all_ids, &mut supervised, &[turn_end_id], is_assistant);
                let newline = encode_piece(tokenizer, "\n")?;
                append_segment(&mut all_ids, &mut supervised, &newline, false);
            }
            if add_generation_prompt {
                let prompt = encode_piece(tokenizer, "<|assistant|>\n")?;
                append_segment(&mut all_ids, &mut supervised, &prompt, false);
            }
        }
        "plain" => {
            for (role, content) in messages {
                let label = match role.as_str() {
                    "system" => "System",
                    "user" => "User",
                    _ => "Assistant",
                };
                let is_assistant = role == "assistant";
                let header = encode_piece(tokenizer, &format!("{label}: "))?;
                let body = encode_piece(tokenizer, content)?;
                append_segment(&mut all_ids, &mut supervised, &header, false);
                append_segment(&mut all_ids, &mut supervised, &body, is_assistant);
                if is_assistant {
                    append_segment(&mut all_ids, &mut supervised, &[eos as i32], true);
                } else {
                    let newline = encode_piece(tokenizer, "\n")?;
                    append_segment(&mut all_ids, &mut supervised, &newline, false);
                }
            }
            if add_generation_prompt {
                let prompt = encode_piece(tokenizer, "Assistant: ")?;
                append_segment(&mut all_ids, &mut supervised, &prompt, false);
            }
        }
        other => bail!("Unsupported chat template: {other}"),
    }
    Ok((all_ids, supervised))
}

#[allow(dead_code)]
pub fn encode_chat_sft(
    messages_value: &Value,
    tokenizer: &Tokenizer,
    eos: usize,
    template_name: &str,
    length: usize,
    line_number: usize,
) -> Result<(Vec<i32>, Vec<i32>)> {
    encode_chat_sft_with_options(
        messages_value,
        tokenizer,
        eos,
        template_name,
        length,
        line_number,
        false,
    )
}

pub fn encode_chat_sft_with_options(
    messages_value: &Value,
    tokenizer: &Tokenizer,
    eos: usize,
    template_name: &str,
    length: usize,
    line_number: usize,
    no_think: bool,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let parsed = validate_messages(messages_value, true, line_number)?;
    let (all_ids, supervised) =
        format_turns(&parsed, tokenizer, eos, template_name, false, no_think)?;
    if all_ids.len() < 2 {
        bail!("Empty chat conversation at line {line_number}");
    }
    let inputs = all_ids[..all_ids.len() - 1].to_vec();
    let labels: Vec<i32> = (1..all_ids.len())
        .map(|index| if supervised[index] { all_ids[index] } else { -100 })
        .collect();
    if inputs.len() > length {
        bail!(
            "Oversized chat conversation at line {line_number} ({} tokens > --length {length}). Pass --length {} or larger.",
            inputs.len(),
            inputs.len(),
        );
    }
    if !labels.iter().any(|&label| label != -100) {
        bail!("Chat conversation at line {line_number} has no supervised assistant tokens");
    }
    Ok((inputs, labels))
}

pub fn encode_chat_prompt(
    messages_value: &Value,
    tokenizer: &Tokenizer,
    eos: usize,
    template_name: &str,
) -> Result<Vec<i32>> {
    encode_chat_prompt_with_options(messages_value, tokenizer, eos, template_name, false)
}

pub fn encode_chat_prompt_with_options(
    messages_value: &Value,
    tokenizer: &Tokenizer,
    eos: usize,
    template_name: &str,
    no_think: bool,
) -> Result<Vec<i32>> {
    let parsed = validate_messages(messages_value, false, 0)?;
    let (mut all_ids, _) = format_turns(&parsed, tokenizer, eos, template_name, true, false)?;
    if no_think && template_name == "chatml" {
        if let (Some(open_id), Some(close_id)) = (
            tokenizer.token_to_id("<think>"),
            tokenizer.token_to_id("</think>"),
        ) {
            let newlines = encode_piece(tokenizer, "\n\n")?;
            all_ids.push(open_id as i32);
            all_ids.extend_from_slice(&newlines);
            all_ids.push(close_id as i32);
            all_ids.extend_from_slice(&newlines);
        } else {
            let block = encode_piece(tokenizer, "<think>\n\n</think>\n\n")?;
            all_ids.extend_from_slice(&block);
        }
    }
    if all_ids.is_empty() {
        bail!("Chat prompt tokenized to zero tokens");
    }
    Ok(all_ids)
}

/// Encode only the delta tokens for appending a new user turn to an active KV-cached chat.
/// When `append_turn_end` is true, closes the previous assistant turn first so the sequence
/// matches `encode_chat_prompt_with_options` on the full conversation token-for-token.
pub fn encode_chat_turn_delta(
    user_message: &str,
    tokenizer: &Tokenizer,
    eos: usize,
    template_name: &str,
    no_think: bool,
    append_turn_end: bool,
) -> Result<Vec<i32>> {
    let mut delta = Vec::new();
    match template_name {
        "chatml" => {
            if append_turn_end {
                let turn_end_id = tokenizer
                    .token_to_id("<|im_end|>")
                    .map(|id| id as i32)
                    .unwrap_or(eos as i32);
                delta.push(turn_end_id);
                delta.extend_from_slice(&encode_piece(tokenizer, "\n")?);
            }
            delta.extend_from_slice(&encode_piece(tokenizer, "<|im_start|>user\n")?);
            delta.extend_from_slice(&encode_piece(tokenizer, user_message)?);
            let turn_end_id = tokenizer
                .token_to_id("<|im_end|>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            delta.push(turn_end_id);
            delta.extend_from_slice(&encode_piece(tokenizer, "\n<|im_start|>assistant\n")?);
            if no_think {
                if let (Some(open_id), Some(close_id)) = (
                    tokenizer.token_to_id("<think>"),
                    tokenizer.token_to_id("</think>"),
                ) {
                    let newlines = encode_piece(tokenizer, "\n\n")?;
                    delta.push(open_id as i32);
                    delta.extend_from_slice(&newlines);
                    delta.push(close_id as i32);
                    delta.extend_from_slice(&newlines);
                } else {
                    delta.extend_from_slice(&encode_piece(tokenizer, "<think>\n\n</think>\n\n")?);
                }
            }
        }
        "llama3" => {
            if append_turn_end {
                let turn_end_id = tokenizer
                    .token_to_id("<|eot_id|>")
                    .map(|id| id as i32)
                    .unwrap_or(eos as i32);
                delta.push(turn_end_id);
            }
            delta.extend_from_slice(&encode_piece(
                tokenizer,
                "<|start_header_id|>user<|end_header_id|>\n\n",
            )?);
            delta.extend_from_slice(&encode_piece(tokenizer, user_message)?);
            let turn_end_id = tokenizer
                .token_to_id("<|eot_id|>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            delta.push(turn_end_id);
            delta.extend_from_slice(&encode_piece(
                tokenizer,
                "<|start_header_id|>assistant<|end_header_id|>\n\n",
            )?);
        }
        "llama2" | "mistral" => {
            if append_turn_end {
                let turn_end_id = tokenizer
                    .token_to_id("</s>")
                    .map(|id| id as i32)
                    .unwrap_or(eos as i32);
                delta.push(turn_end_id);
            }
            if let Some(bos_id) = tokenizer.token_to_id("<s>") {
                delta.push(bos_id as i32);
            }
            delta.extend_from_slice(&encode_piece(
                tokenizer,
                &format!("[INST] {user_message} [/INST] "),
            )?);
        }
        "gemma" => {
            let turn_end_id = tokenizer
                .token_to_id("<end_of_turn>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            if append_turn_end {
                delta.push(turn_end_id);
            }
            delta.extend_from_slice(&encode_piece(
                tokenizer,
                &format!("\n<start_of_turn>user\n{user_message}"),
            )?);
            delta.push(turn_end_id);
            delta.extend_from_slice(&encode_piece(tokenizer, "\n<start_of_turn>model\n")?);
        }
        "phi3" => {
            let turn_end_id = tokenizer
                .token_to_id("<|end|>")
                .map(|id| id as i32)
                .unwrap_or(eos as i32);
            if append_turn_end {
                delta.push(turn_end_id);
            }
            delta.extend_from_slice(&encode_piece(
                tokenizer,
                &format!("\n<|user|>\n{user_message}"),
            )?);
            delta.push(turn_end_id);
            delta.extend_from_slice(&encode_piece(tokenizer, "\n<|assistant|>\n")?);
        }
        "plain" => {
            if append_turn_end {
                delta.push(eos as i32);
            }
            delta.extend_from_slice(&encode_piece(tokenizer, &format!("User: {user_message}\nAssistant: "))?);
        }
        other => bail!("Unsupported chat template: {other}"),
    }
    Ok(delta)
}

fn extract_dpo_response_text(value: &Value, field_name: &str, line_number: usize) -> Result<String> {
    if let Some(text) = value.as_str() {
        if text.is_empty() {
            bail!("Empty {field_name} at line {line_number}.");
        }
        return Ok(text.to_string());
    }
    if let Some(items) = value.as_array() {
        if items.len() == 1 {
            if let Some(object) = items[0].as_object() {
                if object.get("role").and_then(Value::as_str) == Some("assistant") {
                    if let Some(content) = object.get("content").and_then(Value::as_str) {
                        if !content.is_empty() {
                            return Ok(content.to_string());
                        }
                    }
                }
            }
        }
    }
    bail!(
        "Expected non-empty string or single assistant message for {field_name} at line {line_number}."
    )
}

pub fn encode_chat_dpo_pair(
    prompt_messages: &Value,
    chosen_value: &Value,
    rejected_value: &Value,
    tokenizer: &Tokenizer,
    eos: usize,
    template_name: &str,
    length: usize,
    line_number: usize,
) -> Result<((Vec<i32>, Vec<i32>), (Vec<i32>, Vec<i32>))> {
    let prompt_ids = encode_chat_prompt(prompt_messages, tokenizer, eos, template_name)?;
    let chosen_text = extract_dpo_response_text(chosen_value, "chosen", line_number)?;
    let rejected_text = extract_dpo_response_text(rejected_value, "rejected", line_number)?;
    let turn_end_id = turn_stop_token_id(template_name, tokenizer).unwrap_or(eos) as i32;
    let chosen_ids = encode_piece(tokenizer, &chosen_text)?;
    let rejected_ids = encode_piece(tokenizer, &rejected_text)?;
    if chosen_ids.is_empty() || rejected_ids.is_empty() {
        bail!("Empty chosen or rejected at line {line_number}.");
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
        combined.push(turn_end_id);
        let inputs = combined[..combined.len() - 1].to_vec();
        let mut labels = combined[1..].to_vec();
        for label in labels.iter_mut().take(prefix) {
            *label = -100;
        }
        (inputs, labels)
    };
    Ok((build_branch(&chosen_ids), build_branch(&rejected_ids)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_word_tokenizer(extra_special: &[&str]) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0usize;
        for token in [
            "<unk>", "<s>", "</s>", "System:", "User:", "Assistant:", "hi", "hello", "bye",
            "ok", "yes", "no", "be", "brief", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>",
        ] {
            vocab.insert(token.to_string(), json!(next_id));
            next_id += 1;
        }
        let mut added = Vec::new();
        for token in extra_special {
            vocab.insert((*token).to_string(), json!(next_id));
            added.push(json!({
                "id": next_id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
            next_id += 1;
        }
        let spec = json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" },
            "pre_tokenizer": { "type": "Whitespace" },
            "added_tokens": added,
        });
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let temp_path = std::env::temp_dir().join(format!(
            "swage-chat-tok-{}-{unique}.json",
            std::process::id(),
        ));
        fs::write(&temp_path, serde_json::to_string(&spec).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(&temp_path).unwrap();
        let _ = fs::remove_file(&temp_path);
        tokenizer
    }

    #[test]
    fn detect_chat_template_covers_all_families() {
        let chatml_tok = make_word_tokenizer(&["<|im_start|>", "<|im_end|>"]);
        let llama3_tok = make_word_tokenizer(&[
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ]);
        let plain_tok = make_word_tokenizer(&[]);
        assert_eq!(detect_chat_template(None, "llama", &chatml_tok, "auto").unwrap(), "chatml");
        assert_eq!(detect_chat_template(None, "qwen2", &plain_tok, "auto").unwrap(), "chatml");
        assert_eq!(detect_chat_template(None, "llama", &llama3_tok, "auto").unwrap(), "llama3");
        assert_eq!(detect_chat_template(None, "llama", &plain_tok, "auto").unwrap(), "plain");

        let dir = std::env::temp_dir().join(format!("swage-llama2-cfg-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&json!({"chat_template": "[INST] {{ message }} [/INST]"})).unwrap(),
        )
        .unwrap();
        assert_eq!(detect_chat_template(Some(&dir), "llama", &plain_tok, "auto").unwrap(), "llama2");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multiturn_sft_only_supervises_assistant_tokens_and_end_markers() {
        let chatml_tok = make_word_tokenizer(&["<|im_start|>", "<|im_end|>"]);
        let messages = json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
            {"role": "assistant", "content": "ok"}
        ]);
        let im_end = chatml_tok.token_to_id("<|im_end|>").unwrap() as i32;
        let hello_id = chatml_tok.token_to_id("hello").unwrap() as i32;
        let ok_id = chatml_tok.token_to_id("ok").unwrap() as i32;
        let (inputs, labels) = encode_chat_sft(&messages, &chatml_tok, 2, "chatml", 64, 1).unwrap();
        assert_eq!(inputs.len(), labels.len());
        let active: Vec<i32> = labels.iter().copied().filter(|&id| id != -100).collect();
        assert_eq!(active, vec![hello_id, im_end, ok_id, im_end]);

        let llama3_tok = make_word_tokenizer(&[
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ]);
        let eot_id = llama3_tok.token_to_id("<|eot_id|>").unwrap() as i32;
        let (_, l3_labels) = encode_chat_sft(&messages, &llama3_tok, 2, "llama3", 64, 1).unwrap();
        let l3_active: Vec<i32> = l3_labels.iter().copied().filter(|&id| id != -100).collect();
        assert_eq!(l3_active, vec![hello_id, eot_id, ok_id, eot_id]);

        let plain_tok = make_word_tokenizer(&[]);
        let (_, l2_labels) = encode_chat_sft(&messages, &plain_tok, 2, "llama2", 64, 1).unwrap();
        let l2_active: Vec<i32> = l2_labels.iter().copied().filter(|&id| id != -100).collect();
        assert_eq!(l2_active, vec![hello_id, 2, ok_id, 2]);
        let (_, pl_labels) = encode_chat_sft(&messages, &plain_tok, 2, "plain", 64, 1).unwrap();
        let pl_active: Vec<i32> = pl_labels.iter().copied().filter(|&id| id != -100).collect();
        assert_eq!(pl_active, vec![hello_id, 2, ok_id, 2]);
    }

    #[test]
    fn chat_dpo_masks_prompt_and_supervises_response() {
        let chatml_tok = make_word_tokenizer(&["<|im_start|>", "<|im_end|>"]);
        let im_end = chatml_tok.token_to_id("<|im_end|>").unwrap() as i32;
        let yes_id = chatml_tok.token_to_id("yes").unwrap() as i32;
        let no_id = chatml_tok.token_to_id("no").unwrap() as i32;
        let prompt = json!([{"role": "user", "content": "hi"}]);
        let (chosen, rejected) = encode_chat_dpo_pair(
            &prompt,
            &json!("yes"),
            &json!([{"role": "assistant", "content": "no"}]),
            &chatml_tok,
            2,
            "chatml",
            32,
            1,
        )
        .unwrap();
        let c_active: Vec<i32> = chosen.1.iter().copied().filter(|&id| id != -100).collect();
        let r_active: Vec<i32> = rejected.1.iter().copied().filter(|&id| id != -100).collect();
        assert_eq!(c_active, vec![yes_id, im_end]);
        assert_eq!(r_active, vec![no_id, im_end]);
        assert_eq!(turn_stop_token_id("chatml", &chatml_tok), Some(im_end as usize));
    }

    #[test]
    fn chat_prompt_no_think_appends_empty_think_block() {
        let tok = make_word_tokenizer(&["<|im_start|>", "<|im_end|>", "<think>", "</think>"]);
        let open_think = tok.token_to_id("<think>").unwrap() as i32;
        let close_think = tok.token_to_id("</think>").unwrap() as i32;
        let messages = json!([{"role": "user", "content": "hi"}]);
        let normal = encode_chat_prompt(&messages, &tok, 2, "chatml").unwrap();
        let no_think = encode_chat_prompt_with_options(&messages, &tok, 2, "chatml", true).unwrap();
        assert!(no_think.starts_with(&normal));
        assert!(no_think[normal.len()..].contains(&open_think));
        assert!(no_think[normal.len()..].contains(&close_think));
        let open_pos = no_think[normal.len()..]
            .iter()
            .position(|&token_id| token_id == open_think)
            .unwrap();
        let close_pos = no_think[normal.len()..]
            .iter()
            .position(|&token_id| token_id == close_think)
            .unwrap();
        assert!(open_pos < close_pos);
    }

    #[test]
    fn chat_turn_delta_matches_full_multiturn_prompt() {
        let cases = [
            ("chatml", vec!["<|im_start|>", "<|im_end|>", "<think>", "</think>"]),
            ("llama3", vec!["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]),
            ("llama2", vec!["<s>", "</s>"]),
            ("plain", vec![]),
        ];
        for (template, specials) in cases {
            let tokenizer = make_word_tokenizer(&specials);
            let turn1 = json!([{"role": "user", "content": "hi"}]);
            let mut incremental =
                encode_chat_prompt_with_options(&turn1, &tokenizer, 2, template, false).unwrap();
            let reply_ids = encode_piece(&tokenizer, "ok").unwrap();
            incremental.extend_from_slice(&reply_ids);
            let delta = encode_chat_turn_delta(
                "bye",
                &tokenizer,
                2,
                template,
                template == "chatml",
                true,
            )
            .unwrap();
            incremental.extend_from_slice(&delta);

            let full_messages = json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "bye"}
            ]);
            let full = encode_chat_prompt_with_options(
                &full_messages,
                &tokenizer,
                2,
                template,
                template == "chatml",
            )
            .unwrap();
            assert_eq!(incremental, full, "template={template} delta mismatch");
        }
    }

    #[test]
    fn jinja_chat_template_renders_qwen_llama_gemma_and_mistral() {
        let messages = json!([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "2+2?"}
        ]);
        let qwen_tpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{% endif %}";
        let qwen_out = render_jinja_chat_template(qwen_tpl, &messages, None, true, false, "", "<|im_end|>").unwrap();
        assert!(qwen_out.contains("<|im_start|>system\nBe concise.<|im_end|>"));
        assert!(qwen_out.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let llama_tpl = "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}";
        let llama_out = render_jinja_chat_template(llama_tpl, &messages, None, true, true, "<|begin_of_text|>", "<|eot_id|>").unwrap();
        assert!(llama_out.starts_with("<|begin_of_text|><|start_header_id|>system"));
        assert!(llama_out.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        let gemma_tpl = "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m.role }}\n{{ m.content }}<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}";
        let gemma_out = render_jinja_chat_template(gemma_tpl, &messages, None, true, true, "<bos>", "<end_of_turn>").unwrap();
        assert!(gemma_out.starts_with("<bos><start_of_turn>system"));
        assert!(gemma_out.ends_with("<start_of_turn>model\n"));

        let mistral_tpl = "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% elif m.role == 'assistant' %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}";
        let mistral_out = render_jinja_chat_template(mistral_tpl, &messages, None, true, true, "<s>", "</s>").unwrap();
        assert!(mistral_out.contains("[INST] Hi [/INST]Hello</s>[INST] 2+2? [/INST]"));
    }

    #[test]
    fn phase7_builtin_templates_detect_and_format_gemma_phi3_and_mistral() {
        let gemma_tok = make_word_tokenizer(&["<start_of_turn>", "<end_of_turn>"]);
        let phi_tok = make_word_tokenizer(&["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]);
        let mistral_tok = make_word_tokenizer(&["<s>", "</s>"]);
        assert_eq!(detect_chat_template(None, "gemma4", &gemma_tok, "auto").unwrap(), "gemma");
        assert_eq!(detect_chat_template(None, "phi3", &phi_tok, "auto").unwrap(), "phi3");
        assert_eq!(detect_chat_template(None, "mistral3", &mistral_tok, "auto").unwrap(), "mistral");

        let messages = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"}
        ]);
        let (_, gemma_labels) = encode_chat_sft(&messages, &gemma_tok, 2, "gemma", 64, 1).unwrap();
        let (_, phi_labels) = encode_chat_sft(&messages, &phi_tok, 2, "phi3", 64, 1).unwrap();
        assert!(gemma_labels.iter().any(|&label| label != -100));
        assert!(phi_labels.iter().any(|&label| label != -100));
    }
}
