//! OpenAI Chat Completions schema, dual tool-call rendering/parsing (Qwen3.5 XML + Hermes JSON),
//! and SSE chunk filtering for `<think>` and `<tool_call>`.

use std::path::Path;

use anyhow::{bail, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

use crate::chat_template::encode_chat_prompt_with_options;

const QWEN35_TOOLS_SUFFIX: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

const HERMES_TOOLS_HEADER: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";

const HERMES_TOOLS_SUFFIX: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFormat {
    Qwen35Xml,
    HermesJson,
}

impl ToolFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen35Xml => "qwen35_xml",
            Self::HermesJson => "hermes_json",
        }
    }
}

pub fn detect_tool_format(base_dir: Option<&Path>, is_qwen35: bool) -> ToolFormat {
    if let Some(directory) = base_dir {
        if crate::gguf::is_gguf_path(directory) {
            if let Some(template_text) = crate::gguf::read_chat_template(directory) {
                if template_text.contains("<function=") {
                    return ToolFormat::Qwen35Xml;
                }
                if template_text.contains("<tool_call>") {
                    return ToolFormat::HermesJson;
                }
            }
        }
        let config_path = directory.join("tokenizer_config.json");
        if let Ok(raw_text) = std::fs::read_to_string(config_path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw_text) {
                if let Some(template_text) = parsed.get("chat_template").and_then(Value::as_str) {
                    if template_text.contains("<function=") {
                        return ToolFormat::Qwen35Xml;
                    }
                    if template_text.contains("<tool_call>") {
                        return ToolFormat::HermesJson;
                    }
                }
            }
        }
    }
    if is_qwen35 {
        ToolFormat::Qwen35Xml
    } else {
        ToolFormat::HermesJson
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(text) if !text.is_empty() => vec![text],
            Self::Single(_) => Vec::new(),
            Self::Multiple(items) => items.into_iter().filter(|text| !text.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    #[allow(dead_code)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub lora: Option<String>,
    pub messages: Vec<OpenAiMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
}

impl ChatCompletionRequest {
    pub fn resolved_enable_thinking(&self) -> Option<bool> {
        self.enable_thinking.or_else(|| {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|kwargs| kwargs.get("enable_thinking"))
                .and_then(Value::as_bool)
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub lora: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub logprobs: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub response_format: Option<Value>,
}

fn canonical_json_string(raw: Option<&Value>) -> String {
    match raw {
        Some(Value::String(text)) => serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|parsed| serde_json::to_string(&parsed).ok())
            .unwrap_or_else(|| text.clone()),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
        None => "{}".to_string(),
    }
}

pub fn canonicalize_tool_calls_key(tool_calls: &[Value]) -> Vec<(String, String)> {
    tool_calls
        .iter()
        .filter_map(|tool_call| {
            let function = tool_call.get("function").unwrap_or(tool_call);
            let name = function.get("name").and_then(Value::as_str)?.to_string();
            let canonical_args = canonical_json_string(function.get("arguments"));
            Some((name, canonical_args))
        })
        .collect()
}

pub fn canonicalize_parsed_tool_calls_key(tool_calls: &[ParsedToolCall]) -> Vec<(String, String)> {
    tool_calls
        .iter()
        .map(|call| {
            let value = Value::String(call.arguments.clone());
            (call.name.clone(), canonical_json_string(Some(&value)))
        })
        .collect()
}

pub fn extract_raw_tool_calls_span(raw_completion: &str) -> Option<String> {
    let start = raw_completion.find("<tool_call>")?;
    let end_rel = raw_completion[start..].rfind("</tool_call>")?;
    let end = start + end_rel + "</tool_call>".len();
    Some(raw_completion[start..end].to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ParsedToolCall {
    pub fn to_openai_value(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseDelta {
    pub content: String,
    pub reasoning_content: String,
}

pub fn extract_text_content(content: Option<&Value>) -> String {
    let Some(value) = content else {
        return String::new();
    };
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => {
            let mut joined = String::new();
            for item in items {
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    joined.push_str(text);
                }
            }
            joined
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Extracts `image_url.url` strings from OpenAI multipart chat message `content` arrays.
#[allow(dead_code)]
pub fn extract_image_urls(content: Option<&Value>) -> Vec<String> {
    let Some(Value::Array(items)) = content else {
        return Vec::new();
    };
    let mut urls = Vec::new();
    for item in items {
        if item.get("type").and_then(Value::as_str) == Some("image_url") {
            if let Some(url) = item
                .get("image_url")
                .and_then(|image_obj| image_obj.get("url"))
                .and_then(Value::as_str)
            {
                urls.push(url.to_string());
            } else if let Some(url) = item.get("image_url").and_then(Value::as_str) {
                urls.push(url.to_string());
            }
        }
    }
    urls
}

fn tool_choice_is_none(tool_choice: Option<&Value>) -> bool {
    matches!(tool_choice.and_then(Value::as_str), Some("none"))
}

fn parse_tool_arguments_object(raw_arguments: Option<&Value>) -> Map<String, Value> {
    let Some(value) = raw_arguments else {
        return Map::new();
    };
    match value {
        Value::Object(object) => object.clone(),
        Value::String(text) => serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|parsed| parsed.as_object().cloned())
            .unwrap_or_default(),
        _ => Map::new(),
    }
}

fn render_assistant_tool_call(tool_call: &Value, tool_format: ToolFormat) -> Option<String> {
    let function = tool_call.get("function").unwrap_or(tool_call);
    let name = function.get("name").and_then(Value::as_str)?;
    let raw_arguments = function.get("arguments");
    match tool_format {
        ToolFormat::Qwen35Xml => {
            let mut block = format!("<tool_call>\n<function={name}>\n");
            let arguments = parse_tool_arguments_object(raw_arguments);
            for (argument_name, argument_value) in arguments {
                let rendered_value = match argument_value {
                    Value::String(text) => text,
                    other => serde_json::to_string(&other).unwrap_or_default(),
                };
                block.push_str(&format!(
                    "<parameter={argument_name}>\n{rendered_value}\n</parameter>\n"
                ));
            }
            block.push_str("</function>\n</tool_call>");
            Some(block)
        }
        ToolFormat::HermesJson => {
            let arguments_text = match raw_arguments {
                Some(Value::String(text)) => text.clone(),
                Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                None => "{}".to_string(),
            };
            Some(format!(
                "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {arguments_text}}}\n</tool_call>"
            ))
        }
    }
}

fn build_tools_system_block(tools: &[Value], tool_format: ToolFormat) -> String {
    let mut rendered = match tool_format {
        ToolFormat::Qwen35Xml => {
            String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        }
        ToolFormat::HermesJson => String::from(HERMES_TOOLS_HEADER),
    };
    for tool in tools {
        let tool_json = serde_json::to_string(tool).unwrap_or_default();
        rendered.push('\n');
        rendered.push_str(&tool_json);
    }
    match tool_format {
        ToolFormat::Qwen35Xml => {
            rendered.push_str("\n</tools>");
            rendered.push_str(QWEN35_TOOLS_SUFFIX);
        }
        ToolFormat::HermesJson => {
            rendered.push_str(HERMES_TOOLS_SUFFIX);
        }
    }
    rendered
}

fn split_embedded_think(raw_content: &str) -> (String, String) {
    if let Some(close_position) = raw_content.find("</think>") {
        let before_close = &raw_content[..close_position];
        let reasoning = before_close
            .rsplit("<think>")
            .next()
            .unwrap_or(before_close)
            .trim()
            .to_string();
        let after_close = raw_content[close_position + "</think>".len()..]
            .trim_start_matches('\n')
            .to_string();
        (reasoning, after_close)
    } else {
        (String::new(), raw_content.to_string())
    }
}

#[cfg(test)]
pub fn render_chatml_prompt(
    messages: &[OpenAiMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    tool_format: ToolFormat,
    default_system: Option<&str>,
    no_think: bool,
) -> Result<(String, bool)> {
    render_chatml_prompt_with_override(
        messages,
        tools,
        tool_choice,
        tool_format,
        default_system,
        no_think,
        None,
    )
}

pub fn render_chatml_prompt_with_override(
    messages: &[OpenAiMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    tool_format: ToolFormat,
    default_system: Option<&str>,
    no_think: bool,
    raw_tool_turn_override: Option<&(Vec<(String, String)>, String)>,
) -> Result<(String, bool)> {
    if messages.is_empty() {
        bail!("messages must not be empty");
    }
    let active_tools = match tools {
        Some(list) if !list.is_empty() && !tool_choice_is_none(tool_choice) => list,
        _ => &[],
    };
    let mut normalized: Vec<(String, String, Option<String>, Vec<Value>)> =
        Vec::with_capacity(messages.len());
    for message in messages {
        let role = match message.role.trim().to_ascii_lowercase().as_str() {
            "developer" => "system".to_string(),
            other => other.to_string(),
        };
        let content = extract_text_content(message.content.as_ref());
        let tool_calls = message.tool_calls.clone().unwrap_or_default();
        normalized.push((role, content, message.reasoning_content.clone(), tool_calls));
    }

    let first_is_system = normalized
        .first()
        .map(|entry| entry.0 == "system")
        .unwrap_or(false);
    let system_text = if first_is_system {
        let existing = normalized[0].1.trim();
        if existing.is_empty() {
            default_system.unwrap_or("").trim().to_string()
        } else {
            existing.to_string()
        }
    } else {
        default_system.unwrap_or("").trim().to_string()
    };

    let mut prompt = String::new();
    if !active_tools.is_empty() {
        let tools_block = build_tools_system_block(active_tools, tool_format);
        prompt.push_str("<|im_start|>system\n");
        match tool_format {
            ToolFormat::Qwen35Xml => {
                prompt.push_str(&tools_block);
                if !system_text.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&system_text);
                }
            }
            ToolFormat::HermesJson => {
                if !system_text.is_empty() {
                    prompt.push_str(&system_text);
                    prompt.push_str("\n\n");
                }
                prompt.push_str(&tools_block);
            }
        }
        prompt.push_str("<|im_end|>\n");
    } else if !system_text.is_empty() {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(&system_text);
        prompt.push_str("<|im_end|>\n");
    }

    let mut last_query_index = normalized.len().saturating_sub(1);
    for (index, (role, content, _, _)) in normalized.iter().enumerate().rev() {
        let trimmed = content.trim();
        if role == "user"
            && !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>"))
        {
            last_query_index = index;
            break;
        }
    }

    for (index, (role, content, reasoning_opt, tool_calls)) in normalized.iter().enumerate() {
        match role.as_str() {
            "system" => {
                if index == 0 {
                    continue;
                }
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str(content);
                prompt.push_str("<|im_end|>\n");
            }
            "user" => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(content.trim());
                prompt.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let (reasoning, body) = match reasoning_opt {
                    Some(reasoning_text) => (reasoning_text.trim().to_string(), content.trim().to_string()),
                    None => {
                        let (parsed_reasoning, cleaned_body) = split_embedded_think(content.trim());
                        (parsed_reasoning, cleaned_body.trim().to_string())
                    }
                };
                if index > last_query_index && (tool_format == ToolFormat::Qwen35Xml || !reasoning.is_empty()) {
                    prompt.push_str("<|im_start|>assistant\n<think>\n");
                    prompt.push_str(&reasoning);
                    prompt.push_str("\n</think>\n\n");
                    prompt.push_str(&body);
                } else {
                    prompt.push_str("<|im_start|>assistant\n");
                    prompt.push_str(&body);
                }
                let override_match = if !tool_calls.is_empty() {
                    raw_tool_turn_override.and_then(|(saved_key, saved_span)| {
                        let current_key = canonicalize_tool_calls_key(tool_calls);
                        if !current_key.is_empty() && &current_key == saved_key {
                            Some(saved_span.as_str())
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };
                if let Some(raw_span) = override_match {
                    if !body.is_empty() {
                        prompt.push_str(match tool_format {
                            ToolFormat::Qwen35Xml => "\n\n",
                            ToolFormat::HermesJson => "\n",
                        });
                    }
                    prompt.push_str(raw_span);
                } else {
                    for (call_index, tool_call) in tool_calls.iter().enumerate() {
                        if let Some(rendered_call) = render_assistant_tool_call(tool_call, tool_format) {
                            if call_index == 0 {
                                if !body.is_empty() {
                                    prompt.push_str(match tool_format {
                                        ToolFormat::Qwen35Xml => "\n\n",
                                        ToolFormat::HermesJson => "\n",
                                    });
                                }
                            } else {
                                prompt.push('\n');
                            }
                            prompt.push_str(&rendered_call);
                        }
                    }
                }
                prompt.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = index > 0 && normalized[index - 1].0 == "tool";
                let next_is_tool = index + 1 < normalized.len() && normalized[index + 1].0 == "tool";
                if !prev_is_tool {
                    prompt.push_str("<|im_start|>user");
                }
                prompt.push_str("\n<tool_response>\n");
                prompt.push_str(content.trim());
                prompt.push_str("\n</tool_response>");
                if !next_is_tool {
                    prompt.push_str("<|im_end|>\n");
                }
            }
            other => bail!("Unsupported message role `{other}`"),
        }
    }

    prompt.push_str("<|im_start|>assistant\n");
    let expect_think_open = if no_think {
        prompt.push_str("<think>\n\n</think>\n\n");
        false
    } else if tool_format == ToolFormat::Qwen35Xml {
        prompt.push_str("<think>\n");
        true
    } else {
        false
    };
    Ok((prompt, expect_think_open))
}

#[allow(dead_code)]
pub fn encode_openai_prompt(
    messages: &[OpenAiMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    tool_format: ToolFormat,
    default_system: Option<&str>,
    template_name: &str,
    tokenizer: &Tokenizer,
    eos_token_id: usize,
    no_think: bool,
) -> Result<(Vec<i32>, bool)> {
    encode_openai_prompt_with_override(
        messages,
        tools,
        tool_choice,
        tool_format,
        default_system,
        template_name,
        tokenizer,
        eos_token_id,
        no_think,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_openai_prompt_with_override(
    messages: &[OpenAiMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    tool_format: ToolFormat,
    default_system: Option<&str>,
    template_name: &str,
    tokenizer: &Tokenizer,
    eos_token_id: usize,
    no_think: bool,
    raw_tool_turn_override: Option<&(Vec<(String, String)>, String)>,
) -> Result<(Vec<i32>, bool)> {
    if template_name == "chatml" {
        let (prompt_text, expect_think_open) = render_chatml_prompt_with_override(
            messages,
            tools,
            tool_choice,
            tool_format,
            default_system,
            no_think,
            raw_tool_turn_override,
        )?;
        let encoded = tokenizer
            .encode(prompt_text.as_str(), false)
            .map_err(|error| anyhow::anyhow!("Tokenize error: {error}"))?;
        let token_ids: Vec<i32> = encoded.get_ids().iter().map(|id| *id as i32).collect();
        if token_ids.is_empty() {
            bail!("Prompt tokenized to zero tokens");
        }
        return Ok((token_ids, expect_think_open));
    }

    let mut fallback_messages = Vec::new();
    let active_tools = match tools {
        Some(list) if !list.is_empty() && !tool_choice_is_none(tool_choice) => list,
        _ => &[],
    };
    let mut system_parts = Vec::new();
    if let Some(system_text) = default_system {
        if !system_text.trim().is_empty() {
            system_parts.push(system_text.trim().to_string());
        }
    }
    if !active_tools.is_empty() {
        system_parts.push(build_tools_system_block(active_tools, tool_format));
    }
    let mut system_emitted = false;
    for message in messages {
        let role = message.role.trim().to_ascii_lowercase();
        let text = extract_text_content(message.content.as_ref());
        match role.as_str() {
            "system" | "developer" => {
                if !text.trim().is_empty() {
                    system_parts.push(text.trim().to_string());
                }
            }
            "tool" => {
                if !system_emitted && !system_parts.is_empty() {
                    fallback_messages.push(json!({"role": "system", "content": system_parts.join("\n\n")}));
                    system_emitted = true;
                }
                fallback_messages.push(json!({"role": "user", "content": format!("<tool_response>\n{}\n</tool_response>", text.trim())}));
            }
            "assistant" => {
                if !system_emitted && !system_parts.is_empty() {
                    fallback_messages.push(json!({"role": "system", "content": system_parts.join("\n\n")}));
                    system_emitted = true;
                }
                let mut combined = text;
                if let Some(ref tool_calls) = message.tool_calls {
                    for tool_call in tool_calls {
                        if let Some(rendered_call) = render_assistant_tool_call(tool_call, tool_format) {
                            if !combined.is_empty() {
                                combined.push('\n');
                            }
                            combined.push_str(&rendered_call);
                        }
                    }
                }
                fallback_messages.push(json!({"role": "assistant", "content": combined}));
            }
            _ => {
                if !system_emitted && !system_parts.is_empty() {
                    fallback_messages.push(json!({"role": "system", "content": system_parts.join("\n\n")}));
                    system_emitted = true;
                }
                fallback_messages.push(json!({"role": "user", "content": text}));
            }
        }
    }
    let token_ids = encode_chat_prompt_with_options(
        &Value::Array(fallback_messages),
        tokenizer,
        eos_token_id,
        template_name,
        no_think,
    )?;
    Ok((token_ids, false))
}

fn parse_xml_tool_call(inner: &str) -> Option<(String, String)> {
    let function_start = inner.find("<function=")?;
    let after_prefix = &inner[function_start + "<function=".len()..];
    let name_end = after_prefix.find('>')?;
    let function_name = after_prefix[..name_end].trim().to_string();
    if function_name.is_empty() {
        return None;
    }
    let body_start = &after_prefix[name_end + 1..];
    let body = body_start
        .split("</function>")
        .next()
        .unwrap_or(body_start);
    let mut parameters = Map::new();
    let mut cursor = body;
    while let Some(param_start) = cursor.find("<parameter=") {
        let after_param = &cursor[param_start + "<parameter=".len()..];
        let Some(param_name_end) = after_param.find('>') else {
            break;
        };
        let param_name = after_param[..param_name_end].trim().to_string();
        let value_region = &after_param[param_name_end + 1..];
        let Some(value_end) = value_region.find("</parameter>") else {
            break;
        };
        let mut raw_value = &value_region[..value_end];
        if let Some(stripped) = raw_value.strip_prefix('\n') {
            raw_value = stripped;
        }
        if let Some(stripped) = raw_value.strip_suffix('\n') {
            raw_value = stripped;
        }
        let parsed_value = match serde_json::from_str::<Value>(raw_value) {
            Ok(json_val @ Value::Number(_))
            | Ok(json_val @ Value::Bool(_))
            | Ok(json_val @ Value::Null)
            | Ok(json_val @ Value::Array(_))
            | Ok(json_val @ Value::Object(_)) => json_val,
            _ => Value::String(raw_value.to_string()),
        };
        if !param_name.is_empty() {
            parameters.insert(param_name, parsed_value);
        }
        cursor = &value_region[value_end + "</parameter>".len()..];
    }
    let arguments = serde_json::to_string(&Value::Object(parameters)).unwrap_or_else(|_| "{}".to_string());
    Some((function_name, arguments))
}

fn parse_json_tool_call(inner: &str) -> Option<(String, String)> {
    let parsed = serde_json::from_str::<Value>(inner.trim()).ok()?;
    let name = parsed.get("name").and_then(Value::as_str)?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let arguments = match parsed.get("arguments") {
        Some(Value::String(text)) => text.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
        None => "{}".to_string(),
    };
    Some((name, arguments))
}

pub fn parse_assistant_output(
    raw_text: &str,
    expect_think_open: bool,
    request_tag: &str,
) -> ParsedAssistantOutput {
    let (reasoning_raw, remainder) = if expect_think_open {
        if let Some(close_position) = raw_text.find("</think>") {
            (
                raw_text[..close_position].trim().to_string(),
                raw_text[close_position + "</think>".len()..].to_string(),
            )
        } else {
            (raw_text.trim().to_string(), String::new())
        }
    } else if let Some(open_position) = raw_text.find("<think>") {
        let after_open = &raw_text[open_position + "<think>".len()..];
        if let Some(close_offset) = after_open.find("</think>") {
            let prefix = &raw_text[..open_position];
            let suffix = &after_open[close_offset + "</think>".len()..];
            (
                after_open[..close_offset].trim().to_string(),
                format!("{prefix}{suffix}"),
            )
        } else {
            (after_open.trim().to_string(), raw_text[..open_position].to_string())
        }
    } else {
        (String::new(), raw_text.to_string())
    };

    let mut visible = String::new();
    let mut tool_calls = Vec::new();
    let mut cursor = remainder.as_str();
    while let Some(open_position) = cursor.find("<tool_call>") {
        visible.push_str(&cursor[..open_position]);
        let after_open = &cursor[open_position + "<tool_call>".len()..];
        let Some(close_offset) = after_open.find("</tool_call>") else {
            visible.push_str(&cursor[open_position..]);
            cursor = "";
            break;
        };
        let inner = &after_open[..close_offset];
        let parsed_call = parse_xml_tool_call(inner).or_else(|| parse_json_tool_call(inner));
        if let Some((name, arguments)) = parsed_call {
            tool_calls.push(ParsedToolCall {
                id: format!("call_{request_tag}_{}", tool_calls.len()),
                name,
                arguments,
            });
        } else {
            visible.push_str(&cursor[open_position..open_position + "<tool_call>".len() + close_offset + "</tool_call>".len()]);
        }
        cursor = &after_open[close_offset + "</tool_call>".len()..];
    }
    visible.push_str(cursor);

    let trimmed_content = visible.trim().to_string();
    let content = if trimmed_content.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(trimmed_content)
    };
    let reasoning_content = if reasoning_raw.is_empty() {
        None
    } else {
        Some(reasoning_raw)
    };
    ParsedAssistantOutput {
        content,
        reasoning_content,
        tool_calls,
    }
}

fn partial_tag_holdback(text: &str, tags: &[&str]) -> usize {
    let mut hold = 0usize;
    for tag in tags {
        let max_check = text.len().min(tag.len().saturating_sub(1));
        for length in (1..=max_check).rev() {
            let start = text.len() - length;
            if text.is_char_boundary(start) && tag.starts_with(&text[start..]) {
                hold = hold.max(length);
                break;
            }
        }
    }
    hold
}

pub struct SseChunkFilter {
    buffer: String,
    in_think: bool,
    suppress_for_tool_call: bool,
}

impl SseChunkFilter {
    pub fn new(expect_think_open: bool) -> Self {
        Self {
            buffer: String::new(),
            in_think: expect_think_open,
            suppress_for_tool_call: false,
        }
    }

    pub fn push(&mut self, delta: &str) -> SseDelta {
        let mut output = SseDelta {
            content: String::new(),
            reasoning_content: String::new(),
        };
        if self.suppress_for_tool_call || delta.is_empty() {
            return output;
        }
        self.buffer.push_str(delta);
        loop {
            if self.in_think {
                if let Some(close_position) = self.buffer.find("</think>") {
                    output.reasoning_content.push_str(&self.buffer[..close_position]);
                    self.buffer.drain(..close_position + "</think>".len());
                    self.in_think = false;
                    let leading_newlines = self
                        .buffer
                        .bytes()
                        .take_while(|byte| *byte == b'\n')
                        .count();
                    if leading_newlines > 0 {
                        self.buffer.drain(..leading_newlines);
                    }
                    continue;
                }
                let hold = partial_tag_holdback(&self.buffer, &["</think>"]);
                let emit_end = self.buffer.len() - hold;
                if emit_end > 0 {
                    output.reasoning_content.push_str(&self.buffer[..emit_end]);
                    self.buffer.drain(..emit_end);
                }
                break;
            }
            let tool_position = self.buffer.find("<tool_call>");
            let think_position = self.buffer.find("<think>");
            match (tool_position, think_position) {
                (Some(tool_at), Some(think_at)) if tool_at < think_at => {
                    output.content.push_str(&self.buffer[..tool_at]);
                    self.buffer.clear();
                    self.suppress_for_tool_call = true;
                    break;
                }
                (Some(tool_at), None) => {
                    output.content.push_str(&self.buffer[..tool_at]);
                    self.buffer.clear();
                    self.suppress_for_tool_call = true;
                    break;
                }
                (_, Some(think_at)) => {
                    output.content.push_str(&self.buffer[..think_at]);
                    self.buffer.drain(..think_at + "<think>".len());
                    self.in_think = true;
                    continue;
                }
                (None, None) => {
                    let hold = partial_tag_holdback(&self.buffer, &["<tool_call>", "<think>"]);
                    let emit_end = self.buffer.len() - hold;
                    if emit_end > 0 {
                        output.content.push_str(&self.buffer[..emit_end]);
                        self.buffer.drain(..emit_end);
                    }
                    break;
                }
            }
        }
        output
    }

    pub fn flush(&mut self) -> SseDelta {
        let mut output = SseDelta {
            content: String::new(),
            reasoning_content: String::new(),
        };
        if !self.suppress_for_tool_call && !self.buffer.is_empty() {
            if self.in_think {
                output.reasoning_content.push_str(&self.buffer);
            } else {
                output.content.push_str(&self.buffer);
            }
            self.buffer.clear();
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen35_xml_tool_call_and_think_block() {
        let raw = "checking weather\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nHanoi\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=note>\nline one\nline two\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output(raw, true, "t1");
        assert_eq!(parsed.reasoning_content.as_deref(), Some("checking weather"));
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Hanoi");
        assert_eq!(args["days"], 3);
        assert_eq!(args["note"], "line one\nline two");
    }

    #[test]
    fn parses_hermes_json_tool_calls() {
        let raw = "<think>need tools</think>\n<tool_call>\n{\"name\": \"sum\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>\n<tool_call>\n{\"name\": \"ping\", \"arguments\": \"{\\\"host\\\":\\\"localhost\\\"}\"}\n</tool_call>";
        let parsed = parse_assistant_output(raw, false, "h1");
        assert_eq!(parsed.reasoning_content.as_deref(), Some("need tools"));
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].name, "sum");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"a\":1,\"b\":2}");
        assert_eq!(parsed.tool_calls[1].name, "ping");
        assert_eq!(parsed.tool_calls[1].arguments, "{\"host\":\"localhost\"}");
    }

    #[test]
    fn turn2_qwen35_prompt_preserves_turn1_prefix() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })];
        let turn1_messages = vec![OpenAiMessage {
            role: "user".to_string(),
            content: Some(json!("Weather in Hanoi?")),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let (turn1_prompt, expect_think) = render_chatml_prompt(
            &turn1_messages,
            Some(&tools),
            None,
            ToolFormat::Qwen35Xml,
            None,
            true,
        )
        .unwrap();
        assert!(!expect_think);
        let turn1_completion = "<tool_call>\n<function=get_weather>\n<parameter=city>\nHanoi\n</parameter>\n</function>\n</tool_call>";
        let mut turn2_messages = turn1_messages;
        turn2_messages.push(OpenAiMessage {
            role: "assistant".to_string(),
            content: None,
            reasoning_content: Some(String::new()),
            tool_calls: Some(vec![json!({
                "id": "call_0",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Hanoi\"}"}
            })]),
            tool_call_id: None,
            name: None,
        });
        turn2_messages.push(OpenAiMessage {
            role: "tool".to_string(),
            content: Some(json!("{\"temp_c\":28}")),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some("call_0".to_string()),
            name: None,
        });
        let (turn2_prompt, _) = render_chatml_prompt(
            &turn2_messages,
            Some(&tools),
            None,
            ToolFormat::Qwen35Xml,
            None,
            true,
        )
        .unwrap();
        let expected_prefix = format!("{turn1_prompt}{turn1_completion}<|im_end|>\n");
        assert!(
            turn2_prompt.starts_with(&expected_prefix),
            "turn2_prompt did not preserve turn1 prefix:\nEXPECTED:\n{expected_prefix}\nGOT:\n{turn2_prompt}"
        );
    }

    #[test]
    fn sse_filter_splits_think_and_suppresses_tool_call() {
        let mut filter = SseChunkFilter::new(true);
        let first = filter.push("plan</thi");
        assert_eq!(first.reasoning_content, "plan");
        assert_eq!(first.content, "");
        let second = filter.push("nk>\n\nHello <tool_");
        assert_eq!(second.reasoning_content, "");
        assert_eq!(second.content, "Hello ");
        let third = filter.push("call><function=test></function></tool_call>");
        assert_eq!(third.content, "");
        let fourth = filter.push("tail");
        assert_eq!(fourth.content, "");
        let flushed = filter.flush();
        assert_eq!(flushed.content, "");
    }

    #[test]
    fn turn2_qwen35_multiparam_tool_call_preserves_raw_order_via_override() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "unit": {"type": "string"},
                        "city": {"type": "string"}
                    }
                }
            }
        })];
        let turn1_messages = vec![OpenAiMessage {
            role: "user".to_string(),
            content: Some(json!("Weather in Hanoi in celsius?")),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let (turn1_prompt, _) = render_chatml_prompt(
            &turn1_messages,
            Some(&tools),
            None,
            ToolFormat::Qwen35Xml,
            None,
            true,
        )
        .unwrap();
        let raw_turn1 = "<tool_call>\n<function=get_weather>\n<parameter=unit>\ncelsius\n</parameter>\n<parameter=city>\nHanoi\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output(raw_turn1, false, "mp1");
        let saved_override = (
            canonicalize_parsed_tool_calls_key(&parsed.tool_calls),
            extract_raw_tool_calls_span(raw_turn1).unwrap(),
        );
        let mut turn2_messages = turn1_messages;
        turn2_messages.push(OpenAiMessage {
            role: "assistant".to_string(),
            content: None,
            reasoning_content: Some(String::new()),
            tool_calls: Some(vec![parsed.tool_calls[0].to_openai_value()]),
            tool_call_id: None,
            name: None,
        });
        turn2_messages.push(OpenAiMessage {
            role: "tool".to_string(),
            content: Some(json!("{\"temp\":28}")),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(parsed.tool_calls[0].id.clone()),
            name: None,
        });
        let (turn2_prompt, _) = render_chatml_prompt_with_override(
            &turn2_messages,
            Some(&tools),
            None,
            ToolFormat::Qwen35Xml,
            None,
            true,
            Some(&saved_override),
        )
        .unwrap();
        let expected_prefix = format!("{turn1_prompt}{raw_turn1}<|im_end|>\n");
        assert!(
            turn2_prompt.starts_with(&expected_prefix),
            "multi-param tool call lost raw order:\nEXPECTED:\n{expected_prefix}\nGOT:\n{turn2_prompt}"
        );
    }
}
