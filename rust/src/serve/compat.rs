//! Compatibility layers for Anthropic `/v1/messages`, OpenAI `/v1/responses`,
//! Prometheus `/metrics`, and `/tokenize` + `/detokenize`.

use serde::Deserialize;
use serde_json::{json, Value};

use crate::serve::openai::{
    ChatCompletionRequest, OpenAiMessage, ParsedAssistantOutput, StopParam,
};
use crate::serve::CompletionResult;

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub thinking: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub text: Option<Value>,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub add_special_tokens: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DetokenizeRequest {
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub skip_special_tokens: Option<bool>,
}

fn flatten_anthropic_system(system: Option<&Value>) -> Option<String> {
    let value = system?;
    match value {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Array(blocks) => {
            let mut parts = Vec::new();
            for block in blocks {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        parts.push(text.to_string());
                    }
                }
            }
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n"))
            }
        }
        _ => None,
    }
}

fn translate_anthropic_tools(tools: Option<&[Value]>) -> Option<Vec<Value>> {
    let list = tools?;
    let translated: Vec<Value> = list
        .iter()
        .filter_map(|tool| {
            let name = tool.get("name").and_then(Value::as_str)?;
            let description = tool
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let schema = tool
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                }
            }))
        })
        .collect();
    if translated.is_empty() {
        None
    } else {
        Some(translated)
    }
}

fn translate_anthropic_tool_choice(choice: Option<&Value>) -> Option<Value> {
    let value = choice?;
    match value.get("type").and_then(Value::as_str) {
        Some("none") => Some(json!("none")),
        Some("any") => Some(json!("required")),
        Some("auto") => Some(json!("auto")),
        Some("tool") => value.get("name").and_then(Value::as_str).map(|name| {
            json!({
                "type": "function",
                "function": {"name": name}
            })
        }),
        _ => None,
    }
}

pub fn anthropic_to_chat_request(request: &AnthropicMessagesRequest) -> ChatCompletionRequest {
    let mut messages: Vec<OpenAiMessage> = Vec::new();
    if let Some(system_text) = flatten_anthropic_system(request.system.as_ref()) {
        messages.push(OpenAiMessage {
            role: "system".to_string(),
            content: Some(Value::String(system_text)),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }
    for msg in &request.messages {
        match &msg.content {
            Value::String(text) => {
                messages.push(OpenAiMessage {
                    role: msg.role.clone(),
                    content: Some(Value::String(text.clone())),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                });
            }
            Value::Array(blocks) => {
                let mut text_parts: Vec<String> = Vec::new();
                let mut thinking_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                let mut tool_results: Vec<OpenAiMessage> = Vec::new();
                for block in blocks {
                    let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match block_type {
                        "text" => {
                            if let Some(text) = block.get("text").and_then(Value::as_str) {
                                text_parts.push(text.to_string());
                            }
                        }
                        "thinking" => {
                            if let Some(text) = block.get("thinking").and_then(Value::as_str) {
                                thinking_parts.push(text.to_string());
                            }
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("call_0")
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let args = block
                                .get("input")
                                .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
                                .unwrap_or_else(|| "{}".to_string());
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {"name": name, "arguments": args}
                            }));
                        }
                        "tool_result" => {
                            let id = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(String::from);
                            let content_text = match block.get("content") {
                                Some(Value::String(text)) => text.clone(),
                                Some(Value::Array(items)) => items
                                    .iter()
                                    .filter_map(|item| item.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                                Some(other) => serde_json::to_string(other).unwrap_or_default(),
                                None => String::new(),
                            };
                            tool_results.push(OpenAiMessage {
                                role: "tool".to_string(),
                                content: Some(Value::String(content_text)),
                                reasoning_content: None,
                                tool_calls: None,
                                tool_call_id: id,
                                name: None,
                            });
                        }
                        _ => {}
                    }
                }
                if !tool_results.is_empty() {
                    messages.extend(tool_results);
                }
                if !text_parts.is_empty() || !thinking_parts.is_empty() || !tool_calls.is_empty() {
                    messages.push(OpenAiMessage {
                        role: msg.role.clone(),
                        content: if text_parts.is_empty() {
                            None
                        } else {
                            Some(Value::String(text_parts.join("\n")))
                        },
                        reasoning_content: if thinking_parts.is_empty() {
                            None
                        } else {
                            Some(thinking_parts.join("\n"))
                        },
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(tool_calls)
                        },
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
            other => {
                messages.push(OpenAiMessage {
                    role: msg.role.clone(),
                    content: Some(other.clone()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                });
            }
        }
    }
    let enable_thinking = request.thinking.as_ref().and_then(|value| {
        match value.get("type").and_then(Value::as_str) {
            Some("enabled") => Some(true),
            Some("disabled") => Some(false),
            _ => None,
        }
    });
    let stop = request
        .stop_sequences
        .as_ref()
        .filter(|items| !items.is_empty())
        .map(|items| StopParam::Multiple(items.clone()));
    ChatCompletionRequest {
        model: request.model.clone(),
        lora: None,
        messages,
        tools: translate_anthropic_tools(request.tools.as_deref()),
        tool_choice: translate_anthropic_tool_choice(request.tool_choice.as_ref()),
        max_tokens: request.max_tokens,
        max_completion_tokens: None,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        repetition_penalty: None,
        min_p: None,
        presence_penalty: None,
        frequency_penalty: None,
        n: Some(1),
        logprobs: None,
        top_logprobs: None,
        stream: request.stream,
        stream_options: None,
        stop,
        seed: None,
        enable_thinking,
        chat_template_kwargs: None,
        response_format: None,
    }
}

pub fn map_anthropic_stop_reason(stop_reason: &str, has_tool_calls: bool) -> &'static str {
    if has_tool_calls {
        return "tool_use";
    }
    match stop_reason {
        "length" => "max_tokens",
        "stop" => "stop_sequence",
        _ => "end_turn",
    }
}

pub fn build_anthropic_content_blocks(parsed: &ParsedAssistantOutput) -> Vec<Value> {
    let mut blocks = Vec::new();
    if let Some(ref reasoning) = parsed.reasoning_content {
        if !reasoning.is_empty() {
            blocks.push(json!({
                "type": "thinking",
                "thinking": reasoning,
            }));
        }
    }
    if let Some(ref text) = parsed.content {
        if !text.is_empty() {
            blocks.push(json!({
                "type": "text",
                "text": text,
            }));
        }
    }
    for call in &parsed.tool_calls {
        let input = serde_json::from_str::<Value>(&call.arguments)
            .unwrap_or_else(|_| json!({"raw": call.arguments}));
        blocks.push(json!({
            "type": "tool_use",
            "id": call.id,
            "name": call.name,
            "input": input,
        }));
    }
    if blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": ""}));
    }
    blocks
}

pub fn build_anthropic_response(
    msg_id: &str,
    model_label: &str,
    parsed: &ParsedAssistantOutput,
    result: &CompletionResult,
) -> Value {
    let stop_reason = map_anthropic_stop_reason(&result.stop_reason, !parsed.tool_calls.is_empty());
    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_label,
        "content": build_anthropic_content_blocks(parsed),
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": result.prompt_tokens,
            "output_tokens": result.completion_tokens,
            "cache_read_input_tokens": result.cached_tokens,
        }
    })
}

pub fn responses_to_chat_request(request: &OpenAiResponsesRequest) -> ChatCompletionRequest {
    let mut messages: Vec<OpenAiMessage> = Vec::new();
    if let Some(ref instructions) = request.instructions {
        if !instructions.is_empty() {
            messages.push(OpenAiMessage {
                role: "system".to_string(),
                content: Some(Value::String(instructions.clone())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
    }
    match &request.input {
        Value::String(text) => {
            messages.push(OpenAiMessage {
                role: "user".to_string(),
                content: Some(Value::String(text.clone())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
        Value::Array(items) => {
            for item in items {
                let role = item
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    .to_string();
                let content = match item.get("content") {
                    Some(Value::String(text)) => Some(Value::String(text.clone())),
                    Some(Value::Array(parts)) => {
                        let joined: String = parts
                            .iter()
                            .filter_map(|part| part.get("text").and_then(Value::as_str))
                            .collect::<Vec<_>>()
                            .join("\n");
                        Some(Value::String(joined))
                    }
                    Some(other) => Some(other.clone()),
                    None => item
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|text| Value::String(text.to_string())),
                };
                if content.is_some() {
                    messages.push(OpenAiMessage {
                        role,
                        content,
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
        }
        other => {
            messages.push(OpenAiMessage {
                role: "user".to_string(),
                content: Some(other.clone()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
    }
    let response_format = request
        .text
        .as_ref()
        .and_then(|text_cfg| text_cfg.get("format"))
        .cloned();
    ChatCompletionRequest {
        model: request.model.clone(),
        lora: None,
        messages,
        tools: request.tools.clone(),
        tool_choice: request.tool_choice.clone(),
        max_tokens: request.max_output_tokens,
        max_completion_tokens: None,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: None,
        repetition_penalty: None,
        min_p: None,
        presence_penalty: None,
        frequency_penalty: None,
        n: Some(1),
        logprobs: None,
        top_logprobs: None,
        stream: request.stream,
        stream_options: None,
        stop: None,
        seed: request.seed,
        enable_thinking: None,
        chat_template_kwargs: None,
        response_format,
    }
}

pub fn build_openai_response_object(
    resp_id: &str,
    msg_id: &str,
    created_at: u64,
    model_label: &str,
    parsed: &ParsedAssistantOutput,
    result: &CompletionResult,
) -> Value {
    let output_text = parsed.content.clone().unwrap_or_default();
    let is_incomplete = result.stop_reason == "length";
    let status = if is_incomplete { "incomplete" } else { "completed" };
    let mut output_items: Vec<Value> = Vec::new();
    if let Some(ref reasoning) = parsed.reasoning_content {
        if !reasoning.is_empty() {
            output_items.push(json!({
                "id": format!("rs_{msg_id}"),
                "type": "reasoning",
                "status": status,
                "summary": [{
                    "type": "summary_text",
                    "text": reasoning,
                }]
            }));
        }
    }
    output_items.push(json!({
        "id": msg_id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [{
            "type": "output_text",
            "text": output_text,
            "annotations": [],
        }]
    }));
    for call in &parsed.tool_calls {
        output_items.push(json!({
            "id": format!("fc_{}", call.id),
            "type": "function_call",
            "call_id": call.id,
            "name": call.name,
            "arguments": call.arguments,
            "status": "completed",
        }));
    }
    let mut payload = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model_label,
        "output": output_items,
        "output_text": output_text,
        "usage": {
            "input_tokens": result.prompt_tokens,
            "output_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
            "input_tokens_details": {
                "cached_tokens": result.cached_tokens,
            }
        }
    });
    if is_incomplete {
        payload["incomplete_details"] = json!({"reason": "max_output_tokens"});
    }
    payload
}

pub struct PrometheusSnapshot<'a> {
    pub model_id: &'a str,
    pub total_requests: u64,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub prefix_cache_slots_used: usize,
    pub prefix_cache_ram_bytes: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_saves: u64,
    pub batched_requests: u64,
    pub paged_kv_pages_used: usize,
    pub gpu_radix_hits: u64,
    pub kv_len: usize,
    pub uptime_seconds: f64,
}

pub fn format_prometheus_metrics(snap: &PrometheusSnapshot<'_>) -> String {
    let model = snap.model_id.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        concat!(
            "# HELP swage_requests_total Total generation requests served.\n",
            "# TYPE swage_requests_total counter\n",
            "swage_requests_total{{model=\"{model}\"}} {total_req}\n",
            "# HELP swage_active_requests In-flight requests.\n",
            "# TYPE swage_active_requests gauge\n",
            "swage_active_requests{{model=\"{model}\"}} {active_req}\n",
            "# HELP swage_queued_requests Requests waiting for the GPU worker.\n",
            "# TYPE swage_queued_requests gauge\n",
            "swage_queued_requests{{model=\"{model}\"}} {queued_req}\n",
            "# HELP swage_prompt_tokens_total Total prompt tokens processed.\n",
            "# TYPE swage_prompt_tokens_total counter\n",
            "swage_prompt_tokens_total{{model=\"{model}\"}} {prompt_tok}\n",
            "# HELP swage_completion_tokens_total Total completion tokens generated.\n",
            "# TYPE swage_completion_tokens_total counter\n",
            "swage_completion_tokens_total{{model=\"{model}\"}} {comp_tok}\n",
            "# HELP swage_cached_tokens_total Total prompt tokens served from prefix cache.\n",
            "# TYPE swage_cached_tokens_total counter\n",
            "swage_cached_tokens_total{{model=\"{model}\"}} {cached_tok}\n",
            "# HELP swage_prefix_cache_slots_used Host-RAM prefix cache slots in use.\n",
            "# TYPE swage_prefix_cache_slots_used gauge\n",
            "swage_prefix_cache_slots_used{{model=\"{model}\"}} {pc_slots}\n",
            "# HELP swage_prefix_cache_ram_bytes Host-RAM bytes held by prefix cache.\n",
            "# TYPE swage_prefix_cache_ram_bytes gauge\n",
            "swage_prefix_cache_ram_bytes{{model=\"{model}\"}} {pc_bytes}\n",
            "# HELP swage_prefix_cache_hits_total Prefix cache hit counter.\n",
            "# TYPE swage_prefix_cache_hits_total counter\n",
            "swage_prefix_cache_hits_total{{model=\"{model}\"}} {pc_hits}\n",
            "# HELP swage_prefix_cache_saves_total Prefix cache save counter.\n",
            "# TYPE swage_prefix_cache_saves_total counter\n",
            "swage_prefix_cache_saves_total{{model=\"{model}\"}} {pc_saves}\n",
            "# HELP swage_batched_requests_total Requests processed through micro-batching.\n",
            "# TYPE swage_batched_requests_total counter\n",
            "swage_batched_requests_total{{model=\"{model}\"}} {batched}\n",
            "# HELP swage_paged_kv_pages_used Physical GPU paged KV blocks currently allocated.\n",
            "# TYPE swage_paged_kv_pages_used gauge\n",
            "swage_paged_kv_pages_used{{model=\"{model}\"}} {paged_used}\n",
            "# HELP swage_gpu_radix_hits_total Zero-copy GPU radix prefix cache hits.\n",
            "# TYPE swage_gpu_radix_hits_total counter\n",
            "swage_gpu_radix_hits_total{{model=\"{model}\"}} {radix_hits}\n",
            "# HELP swage_kv_len Current live KV length.\n",
            "# TYPE swage_kv_len gauge\n",
            "swage_kv_len{{model=\"{model}\"}} {kv_len}\n",
            "# HELP swage_uptime_seconds Server uptime in seconds.\n",
            "# TYPE swage_uptime_seconds gauge\n",
            "swage_uptime_seconds {uptime:.3}\n",
        ),
        model = model,
        total_req = snap.total_requests,
        active_req = snap.active_requests,
        queued_req = snap.queued_requests,
        prompt_tok = snap.prompt_tokens,
        comp_tok = snap.completion_tokens,
        cached_tok = snap.cached_tokens,
        pc_slots = snap.prefix_cache_slots_used,
        pc_bytes = snap.prefix_cache_ram_bytes,
        pc_hits = snap.prefix_cache_hits,
        pc_saves = snap.prefix_cache_saves,
        batched = snap.batched_requests,
        paged_used = snap.paged_kv_pages_used,
        radix_hits = snap.gpu_radix_hits,
        kv_len = snap.kv_len,
        uptime = snap.uptime_seconds,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::openai::ParsedToolCall;

    #[test]
    fn anthropic_request_translates_system_thinking_and_tools() {
        let request: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "qwen35",
            "max_tokens": 128,
            "system": [{"type": "text", "text": "Be terse."}],
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "tools": [{
                "name": "ping",
                "description": "Ping host",
                "input_schema": {"type": "object", "properties": {"host": {"type": "string"}}}
            }],
            "tool_choice": {"type": "tool", "name": "ping"},
            "messages": [
                {"role": "user", "content": "Check 127.0.0.1"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "ping", "input": {"host": "127.0.0.1"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}
                ]}
            ]
        }))
        .unwrap();
        let chat = anthropic_to_chat_request(&request);
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[0].role, "system");
        assert_eq!(chat.messages[3].role, "tool");
        assert_eq!(chat.resolved_enable_thinking(), Some(true));
        assert_eq!(chat.tools.as_ref().unwrap().len(), 1);
        assert_eq!(chat.tool_choice.unwrap()["function"]["name"], "ping");
    }

    #[test]
    fn anthropic_and_openai_responses_payloads_preserve_usage_and_tools() {
        let parsed = ParsedAssistantOutput {
            content: Some("done".to_string()),
            reasoning_content: Some("step".to_string()),
            tool_calls: vec![ParsedToolCall {
                id: "call_1".to_string(),
                name: "ping".to_string(),
                arguments: "{\"host\":\"localhost\"}".to_string(),
            }],
        };
        let result = CompletionResult {
            prompt_tokens: 12,
            cached_tokens: 4,
            completion_tokens: 5,
            raw_completion: "done".to_string(),
            stop_reason: "eos".to_string(),
            expect_think_open: false,
            decode_seconds: 0.25,
            logprobs: Vec::new(),
        };
        let anth = build_anthropic_response("msg_1", "m", &parsed, &result);
        assert_eq!(anth["stop_reason"], "tool_use");
        assert_eq!(anth["content"].as_array().unwrap().len(), 3);
        assert_eq!(anth["usage"]["cache_read_input_tokens"], 4);

        let oai = build_openai_response_object("resp_1", "msg_1", 100, "m", &parsed, &result);
        assert_eq!(oai["object"], "response");
        assert_eq!(oai["output_text"], "done");
        assert_eq!(oai["output"].as_array().unwrap().len(), 3);
        assert_eq!(oai["output"][0]["type"], "reasoning");
        assert_eq!(oai["usage"]["input_tokens_details"]["cached_tokens"], 4);
    }

    #[test]
    fn prometheus_snapshot_formats_counters_and_escapes_model() {
        let text = format_prometheus_metrics(&PrometheusSnapshot {
            model_id: "org/\"qwen\"",
            total_requests: 3,
            active_requests: 1,
            queued_requests: 0,
            prompt_tokens: 100,
            completion_tokens: 20,
            cached_tokens: 50,
            prefix_cache_slots_used: 2,
            prefix_cache_ram_bytes: 4096,
            prefix_cache_hits: 1,
            prefix_cache_saves: 2,
            batched_requests: 0,
            paged_kv_pages_used: 0,
            gpu_radix_hits: 0,
            kv_len: 120,
            uptime_seconds: 12.3456,
        });
        assert!(text.contains("swage_requests_total{model=\"org/\\\"qwen\\\"\"} 3"));
        assert!(text.contains("swage_cached_tokens_total{model=\"org/\\\"qwen\\\"\"} 50"));
        assert!(text.contains("swage_uptime_seconds 12.346"));
    }
}
