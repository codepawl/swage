//! OpenAI-compatible HTTP server (`swage serve`) with streaming SSE, dual tool-call support,
//! and KV / DeltaNet prefix cache reuse.

pub mod http;
pub mod openai;

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use crate::chat_template::{detect_chat_template, turn_stop_token_id};
use crate::config::{
    is_qwen35_raw_config, parse_dflash_config, parse_qwen35_config, read_config,
    read_config_value, DFlashConfig,
};
use crate::decoder::{DFlashModel, Decoder, DecoderOptions};
use crate::generate::{
    load_adapter_metadata, run_generation_turn_with_callback, run_qwen35_turn_with_callback,
};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;
use crate::qwen35::Qwen35Model;
use crate::serve::http::{
    check_bearer_auth, read_http_request, write_cors_preflight, write_json_response,
    write_openai_error, write_sse_data, write_sse_done, write_sse_headers, HttpRequest,
};
use crate::serve::openai::{
    detect_tool_format, encode_openai_prompt, parse_assistant_output, ChatCompletionRequest,
    SseChunkFilter, ToolFormat,
};
use crate::speculative::{DFlashDrafter, Drafter, ModelDrafter, SamplingParams, SuffixDrafter};

#[derive(Debug, Clone)]
pub struct ServeArgs {
    pub base: String,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub model_name: Option<String>,
    pub adapter: Option<PathBuf>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub length: usize,
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repeat_penalty: f64,
    pub seed: u64,
    pub nf4: bool,
    pub quantize_lm_head: bool,
    pub speculative: String,
    pub draft_model: Option<String>,
    pub draft_adapter: Option<PathBuf>,
    pub draft_tokens: Option<usize>,
    pub system: Option<String>,
    pub no_think: bool,
    pub chat_template: String,
    pub backend: String,
    pub lib_override: Option<PathBuf>,
}

pub struct CompletionResult {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub raw_completion: String,
    pub stop_reason: String,
    pub expect_think_open: bool,
    pub decode_seconds: f64,
}

pub trait ServeBackend {
    fn model_id(&self) -> &str;
    fn speculative_name(&self) -> &str;
    fn context_length(&self) -> usize;
    fn kv_len(&self) -> usize;
    fn health_details(&self) -> Value;
    fn expects_open_think(&self, _request: &ChatCompletionRequest) -> bool {
        false
    }
    fn complete(
        &mut self,
        request: &ChatCompletionRequest,
        request_tag: &str,
        on_delta: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> std::result::Result<CompletionResult, (u16, &'static str, String)>;
}

pub fn longest_common_prefix(cached: &[i32], prompt: &[i32]) -> usize {
    let limit = cached.len().min(prompt.len());
    let mut matched = 0usize;
    while matched < limit && cached[matched] == prompt[matched] {
        matched += 1;
    }
    matched
}

fn unix_timestamp_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn map_finish_reason(stop_reason: &str, has_tool_calls: bool) -> &'static str {
    if has_tool_calls {
        "tool_calls"
    } else if stop_reason == "length" {
        "length"
    } else {
        "stop"
    }
}

fn resolve_effective_api_key(explicit_key: Option<String>) -> Option<String> {
    explicit_key
        .or_else(|| std::env::var("SWAGE_API_KEY").ok())
        .filter(|value| !value.trim().is_empty())
}

fn handle_request<B: ServeBackend>(
    stream: &mut TcpStream,
    request: &HttpRequest,
    backend: &mut B,
    api_key: Option<&str>,
    created_at: u64,
    counter: &AtomicU64,
) -> Result<()> {
    if request.method == "OPTIONS" {
        return write_cors_preflight(stream);
    }

    if request.method == "GET" && request.path == "/health" {
        return write_json_response(stream, 200, "OK", &backend.health_details());
    }

    if request.path.starts_with("/v1/") && !check_bearer_auth(&request.headers, api_key) {
        return write_openai_error(
            stream,
            401,
            "Unauthorized",
            "Missing or invalid Bearer API key",
            "authentication_error",
        );
    }

    if request.method == "GET" && request.path == "/v1/models" {
        let payload = json!({
            "object": "list",
            "data": [{
                "id": backend.model_id(),
                "object": "model",
                "created": created_at,
                "owned_by": "swage",
            }]
        });
        return write_json_response(stream, 200, "OK", &payload);
    }

    if request.method == "POST" && request.path == "/v1/chat/completions" {
        let completion_request: ChatCompletionRequest = match serde_json::from_slice(&request.body) {
            Ok(parsed) => parsed,
            Err(error) => {
                return write_openai_error(
                    stream,
                    400,
                    "Bad Request",
                    &format!("Invalid JSON body: {error}"),
                    "invalid_request_error",
                );
            }
        };
        if completion_request.messages.is_empty() {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "messages must be a non-empty array",
                "invalid_request_error",
            );
        }

        let sequence = counter.fetch_add(1, Ordering::Relaxed);
        let request_tag = format!("{sequence}");
        let completion_id = format!("chatcmpl-swage-{sequence}");
        let model_label = completion_request
            .model
            .clone()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| backend.model_id().to_string());
        let is_streaming = completion_request.stream.unwrap_or(false);
        let include_usage = completion_request
            .stream_options
            .as_ref()
            .map(|options| options.include_usage)
            .unwrap_or(false);

        if is_streaming {
            write_sse_headers(stream)?;
            let role_chunk = json!({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_at,
                "model": model_label,
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": null,
                }]
            });
            let _ = write_sse_data(stream, &role_chunk)?;

            let mut filter = SseChunkFilter::new(backend.expects_open_think(&completion_request));
            let mut client_alive = true;
            let outcome = backend.complete(&completion_request, &request_tag, &mut |delta| {
                if !client_alive {
                    return Ok(false);
                }
                let filtered = filter.push(delta);
                if !filtered.reasoning_content.is_empty() {
                    let chunk = json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_at,
                        "model": model_label,
                        "choices": [{
                            "index": 0,
                            "delta": {"reasoning_content": filtered.reasoning_content},
                            "finish_reason": null,
                        }]
                    });
                    client_alive = write_sse_data(stream, &chunk)?;
                }
                if client_alive && !filtered.content.is_empty() {
                    let chunk = json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_at,
                        "model": model_label,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": filtered.content},
                            "finish_reason": null,
                        }]
                    });
                    client_alive = write_sse_data(stream, &chunk)?;
                }
                Ok(client_alive)
            });

            let result = match outcome {
                Ok(done) => done,
                Err((_, _, message)) => {
                    let error_payload = json!({
                        "error": {"message": message, "type": "server_error"}
                    });
                    let _ = write_sse_data(stream, &error_payload);
                    let _ = write_sse_done(stream);
                    return Ok(());
                }
            };

            if client_alive {
                let tail = filter.flush();
                if !tail.reasoning_content.is_empty() {
                    let chunk = json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_at,
                        "model": model_label,
                        "choices": [{
                            "index": 0,
                            "delta": {"reasoning_content": tail.reasoning_content},
                            "finish_reason": null,
                        }]
                    });
                    client_alive = write_sse_data(stream, &chunk)?;
                }
                if client_alive && !tail.content.is_empty() {
                    let chunk = json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_at,
                        "model": model_label,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": tail.content},
                            "finish_reason": null,
                        }]
                    });
                    client_alive = write_sse_data(stream, &chunk)?;
                }
            }

            let parsed = parse_assistant_output(
                &result.raw_completion,
                result.expect_think_open,
                &request_tag,
            );
            let finish_reason = map_finish_reason(&result.stop_reason, !parsed.tool_calls.is_empty());

            if client_alive && !parsed.tool_calls.is_empty() {
                let tool_deltas: Vec<Value> = parsed
                    .tool_calls
                    .iter()
                    .enumerate()
                    .map(|(call_index, call)| {
                        json!({
                            "index": call_index,
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            }
                        })
                    })
                    .collect();
                let tool_chunk = json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_at,
                    "model": model_label,
                    "choices": [{
                        "index": 0,
                        "delta": {"tool_calls": tool_deltas},
                        "finish_reason": null,
                    }]
                });
                client_alive = write_sse_data(stream, &tool_chunk)?;
            }

            if client_alive {
                let done_chunk = json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_at,
                    "model": model_label,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }]
                });
                client_alive = write_sse_data(stream, &done_chunk)?;
            }

            if client_alive && include_usage {
                let usage_chunk = json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_at,
                    "model": model_label,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": result.cached_tokens,
                        }
                    }
                });
                let _ = write_sse_data(stream, &usage_chunk)?;
            }
            let _ = write_sse_done(stream);
            let tokens_per_second = if result.decode_seconds > 0.0 {
                result.completion_tokens as f64 / result.decode_seconds
            } else {
                0.0
            };
            eprintln!(
                "[serve] POST /v1/chat/completions stream=true prompt={} cached={} gen={} tps={tokens_per_second:.1} finish={finish_reason}",
                result.prompt_tokens, result.cached_tokens, result.completion_tokens,
            );
            return Ok(());
        }

        let mut noop = |_: &str| Ok(true);
        let result = match backend.complete(&completion_request, &request_tag, &mut noop) {
            Ok(done) => done,
            Err((status_code, status_text, message)) => {
                return write_openai_error(
                    stream,
                    status_code,
                    status_text,
                    &message,
                    "invalid_request_error",
                );
            }
        };
        let parsed = parse_assistant_output(
            &result.raw_completion,
            result.expect_think_open,
            &request_tag,
        );
        let finish_reason = map_finish_reason(&result.stop_reason, !parsed.tool_calls.is_empty());
        let mut message = serde_json::Map::new();
        message.insert("role".to_string(), json!("assistant"));
        match parsed.content {
            Some(text) => {
                message.insert("content".to_string(), json!(text));
            }
            None => {
                message.insert("content".to_string(), Value::Null);
            }
        }
        if let Some(reasoning) = parsed.reasoning_content {
            message.insert("reasoning_content".to_string(), json!(reasoning));
        }
        if !parsed.tool_calls.is_empty() {
            let calls: Vec<Value> = parsed
                .tool_calls
                .iter()
                .map(|call| call.to_openai_value())
                .collect();
            message.insert("tool_calls".to_string(), Value::Array(calls));
        }

        let response = json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": created_at,
            "model": model_label,
            "choices": [{
                "index": 0,
                "message": Value::Object(message),
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": result.cached_tokens,
                }
            }
        });
        let tokens_per_second = if result.decode_seconds > 0.0 {
            result.completion_tokens as f64 / result.decode_seconds
        } else {
            0.0
        };
        eprintln!(
            "[serve] POST /v1/chat/completions stream=false prompt={} cached={} gen={} tps={tokens_per_second:.1} finish={finish_reason}",
            result.prompt_tokens, result.cached_tokens, result.completion_tokens,
        );
        return write_json_response(stream, 200, "OK", &response);
    }

    write_openai_error(
        stream,
        404,
        "Not Found",
        &format!("No route for {} {}", request.method, request.path),
        "invalid_request_error",
    )
}

pub fn serve_listener<B: ServeBackend>(
    listener: TcpListener,
    backend: &mut B,
    api_key: Option<&str>,
    max_requests: Option<usize>,
) -> Result<()> {
    let created_at = unix_timestamp_seconds();
    let counter = AtomicU64::new(1);
    let mut handled = 0usize;
    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(connection) => connection,
            Err(error) => {
                eprintln!("[serve] accept error: {error}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let parsed = match read_http_request(&mut stream) {
            Ok(Some(request)) => request,
            Ok(None) => continue,
            Err(error) => {
                let _ = write_openai_error(
                    &mut stream,
                    error.status_code,
                    error.status_text,
                    &error.message,
                    "invalid_request_error",
                );
                continue;
            }
        };
        if let Err(error) = handle_request(
            &mut stream,
            &parsed,
            backend,
            api_key,
            created_at,
            &counter,
        ) {
            eprintln!("[serve] request error: {error}");
        }
        let _ = stream.flush();
        handled += 1;
        if let Some(limit) = max_requests {
            if handled >= limit {
                break;
            }
        }
    }
    Ok(())
}

enum ServeModel {
    Qwen35 {
        model: Qwen35Model,
        use_mtp: bool,
        draft_tokens: usize,
    },
    Decoder {
        decoder: Decoder,
        drafter: Option<Box<dyn Drafter>>,
        draft_tokens: usize,
    },
}

struct LiveServeBackend {
    model: ServeModel,
    tokenizer: Tokenizer,
    model_id: String,
    template_name: String,
    tool_format: ToolFormat,
    backend_name: String,
    speculative_name: String,
    total_length: usize,
    primary_eos: usize,
    stop_tokens: Vec<usize>,
    default_system: Option<String>,
    default_no_think: bool,
    default_max_new_tokens: usize,
    default_sampling: SamplingParams,
    default_seed: u64,
    cached_token_ids: Vec<i32>,
}

impl ServeBackend for LiveServeBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn speculative_name(&self) -> &str {
        &self.speculative_name
    }

    fn context_length(&self) -> usize {
        self.total_length
    }

    fn kv_len(&self) -> usize {
        match &self.model {
            ServeModel::Qwen35 { model, .. } => model.kv_len(),
            ServeModel::Decoder { decoder, .. } => decoder.kv_len(),
        }
    }

    fn health_details(&self) -> Value {
        json!({
            "status": "ok",
            "model": self.model_id,
            "backend": self.backend_name,
            "template": self.template_name,
            "tool_format": self.tool_format.name(),
            "speculative": self.speculative_name,
            "context_length": self.total_length,
            "kv_len": self.kv_len(),
        })
    }

    fn expects_open_think(&self, request: &ChatCompletionRequest) -> bool {
        let no_think = match request.enable_thinking {
            Some(enabled) => !enabled,
            None => self.default_no_think,
        };
        self.template_name == "chatml" && !no_think && self.tool_format == ToolFormat::Qwen35Xml
    }

    fn complete(
        &mut self,
        request: &ChatCompletionRequest,
        _request_tag: &str,
        on_delta: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
        let sampling = SamplingParams {
            temperature: request.temperature.unwrap_or(self.default_sampling.temperature),
            top_k: request.top_k.unwrap_or(self.default_sampling.top_k),
            top_p: request.top_p.unwrap_or(self.default_sampling.top_p),
            repeat_penalty: request
                .repetition_penalty
                .unwrap_or(self.default_sampling.repeat_penalty),
        };
        if let Err(error) = sampling.validate() {
            return Err((400, "Bad Request", error.to_string()));
        }
        let no_think = match request.enable_thinking {
            Some(enabled) => !enabled,
            None => self.default_no_think,
        };
        let (prompt_ids, expect_think_open) = encode_openai_prompt(
            &request.messages,
            request.tools.as_deref(),
            request.tool_choice.as_ref(),
            self.tool_format,
            self.default_system.as_deref(),
            &self.template_name,
            &self.tokenizer,
            self.primary_eos,
            no_think,
        )
        .map_err(|error| (400, "Bad Request", error.to_string()))?;

        if prompt_ids.len() >= self.total_length {
            return Err((
                400,
                "Bad Request",
                format!(
                    "Prompt ({} tokens) exceeds context length {}",
                    prompt_ids.len(),
                    self.total_length
                ),
            ));
        }

        let stop_strings = request
            .stop
            .clone()
            .map(|stop| stop.into_vec())
            .unwrap_or_default();
        let requested_limit = request
            .max_completion_tokens
            .or(request.max_tokens)
            .unwrap_or(self.default_max_new_tokens);
        let mut rng = ChaCha8Rng::seed_from_u64(request.seed.unwrap_or(self.default_seed));
        let mut active_tokens = prompt_ids.clone();
        let is_streaming = request.stream.unwrap_or(false);

        let (turn_outcome, cached_tokens) = match &mut self.model {
            ServeModel::Qwen35 {
                model,
                use_mtp,
                draft_tokens,
            } => {
                let usable_kv = model.kv_len().min(self.cached_token_ids.len());
                let (initial_logits, cached) = if usable_kv > 0
                    && prompt_ids.len() > usable_kv
                    && prompt_ids[..usable_kv] == self.cached_token_ids[..usable_kv]
                {
                    let logits = model
                        .prefill_append(&prompt_ids[usable_kv..])
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    (logits, usable_kv)
                } else {
                    model
                        .reset()
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    let logits = model
                        .prefill(&prompt_ids)
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    (logits, 0)
                };
                let remaining = self.total_length.saturating_sub(model.kv_len());
                let limit = requested_limit.min(remaining);
                if limit == 0 {
                    return Err((400, "Bad Request", "Context window exhausted".to_string()));
                }
                let outcome = run_qwen35_turn_with_callback(
                    model,
                    &self.tokenizer,
                    initial_logits,
                    &mut active_tokens,
                    limit,
                    self.total_length,
                    *use_mtp,
                    *draft_tokens,
                    sampling,
                    &self.stop_tokens,
                    true,
                    is_streaming,
                    &stop_strings,
                    |delta| on_delta(delta),
                    &mut rng,
                )
                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                (outcome, cached)
            }
            ServeModel::Decoder {
                decoder,
                drafter,
                draft_tokens,
            } => {
                let usable_kv = decoder.kv_len().min(self.cached_token_ids.len());
                let common = longest_common_prefix(&self.cached_token_ids[..usable_kv], &prompt_ids);
                let (initial_logits, cached) = if common == usable_kv
                    && common > 0
                    && common < prompt_ids.len()
                {
                    if let Some(ref mut active_drafter) = drafter {
                        active_drafter
                            .flush_before_target_append(decoder)
                            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    }
                    let logits = decoder
                        .prefill_append(&prompt_ids[common..])
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    if let Some(ref mut active_drafter) = drafter {
                        active_drafter
                            .on_target_appended(&prompt_ids[common..])
                            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    }
                    (logits, common)
                } else if common > 0
                    && common < usable_kv
                    && common < prompt_ids.len()
                    && drafter
                        .as_ref()
                        .map(|active| !active.uses_target_taps() && active.mode_name() == "suffix")
                        .unwrap_or(true)
                {
                    decoder
                        .kv_truncate(common)
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    let logits = decoder
                        .prefill_append(&prompt_ids[common..])
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    (logits, common)
                } else {
                    let logits = decoder
                        .prefill(&prompt_ids)
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    if let Some(ref mut active_drafter) = drafter {
                        active_drafter
                            .prefill(&prompt_ids)
                            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    }
                    (logits, 0)
                };
                let remaining = self.total_length.saturating_sub(decoder.kv_len());
                let limit = requested_limit.min(remaining);
                if limit == 0 {
                    return Err((400, "Bad Request", "Context window exhausted".to_string()));
                }
                let outcome = run_generation_turn_with_callback(
                    decoder,
                    drafter.as_mut(),
                    &self.tokenizer,
                    initial_logits,
                    &mut active_tokens,
                    limit,
                    self.total_length,
                    *draft_tokens,
                    sampling,
                    &self.stop_tokens,
                    true,
                    is_streaming,
                    &stop_strings,
                    |delta| on_delta(delta),
                    &mut rng,
                )
                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                (outcome, cached)
            }
        };

        self.cached_token_ids = active_tokens;
        Ok(CompletionResult {
            prompt_tokens: prompt_ids.len(),
            cached_tokens,
            completion_tokens: turn_outcome.generated.len(),
            raw_completion: turn_outcome.completion,
            stop_reason: turn_outcome.stop_reason,
            expect_think_open,
            decode_seconds: turn_outcome.decode_seconds,
        })
    }
}

fn load_qwen35_backend(
    args: &ServeArgs,
    resolved_base: &Path,
    raw_config: Value,
    model_id: String,
    default_sampling: SamplingParams,
) -> Result<LiveServeBackend> {
    let spec_mode = args.speculative.trim().to_ascii_lowercase();
    if args.draft_model.is_some() || !matches!(spec_mode.as_str(), "none" | "mtp") {
        bail!("Qwen 3.5 Dense serve supports --speculative none or --speculative mtp");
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
    let config = parse_qwen35_config(raw_config)?;
    let mut tokenizer = Tokenizer::from_file(resolved_base.join("tokenizer.json"))
        .map_err(|error| anyhow::anyhow!("Failed to load tokenizer.json: {error}"))?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let template_name =
        detect_chat_template(Some(resolved_base), "qwen3_5", &tokenizer, &args.chat_template)?;
    let tool_format = detect_tool_format(Some(resolved_base), true);
    let mut stop_tokens = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    if let Some(turn_stop) = turn_stop_token_id(&template_name, &tokenizer) {
        if !stop_tokens.contains(&turn_stop) {
            stop_tokens.push(turn_stop);
        }
    }
    let total_length = args.length.min(config.max_position_embeddings).max(64);
    let auto_host_embed = !config.tie_word_embeddings
        && config.vocab_size * config.hidden_size * 2 > 1_500_000_000;
    let model = Qwen35Model::load(
        resolved_base,
        &config,
        total_length,
        args.nf4,
        args.nf4 && args.quantize_lm_head,
        auto_host_embed,
        use_mtp,
        args.lib_override.as_deref(),
    )?;
    if use_mtp && !model.has_mtp() {
        bail!("This Qwen 3.5 checkpoint does not contain complete built-in mtp.* tensors");
    }
    if let Some(ref adapter_path) = args.adapter {
        let _ = model.load_lora_adapter(adapter_path, &config)?;
    }
    Ok(LiveServeBackend {
        model: ServeModel::Qwen35 {
            model,
            use_mtp,
            draft_tokens: effective_draft_tokens,
        },
        tokenizer,
        model_id,
        template_name,
        tool_format,
        backend_name: "qwen3_5".to_string(),
        speculative_name: if use_mtp { "mtp".to_string() } else { "none".to_string() },
        total_length,
        primary_eos,
        stop_tokens,
        default_system: args.system.clone(),
        default_no_think: args.no_think,
        default_max_new_tokens: args.max_new_tokens,
        default_sampling,
        default_seed: args.seed,
        cached_token_ids: Vec::new(),
    })
}

fn load_decoder_backend(
    args: &ServeArgs,
    resolved_base: &Path,
    model_id: String,
    default_sampling: SamplingParams,
) -> Result<LiveServeBackend> {
    let mut resolved_speculative = match args.speculative.trim().to_ascii_lowercase().as_str() {
        "none" if args.draft_model.is_some() => "draft",
        "none" => "none",
        "suffix" => "suffix",
        "draft" => "draft",
        "dflash" => "dflash",
        "mtp" => bail!("--speculative mtp is only supported for Qwen 3.5 Dense models"),
        other => bail!("Unsupported --speculative mode `{other}`"),
    };
    if matches!(resolved_speculative, "draft" | "dflash") && args.draft_model.is_none() {
        bail!("--speculative {resolved_speculative} requires --draft-model <path-or-hf-id>");
    }
    let config = read_config(resolved_base)?;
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
            let dflash_config = parse_dflash_config(&draft_config, &config)?;
            if resolved_speculative == "dflash" && dflash_config.is_none() {
                bail!("--speculative dflash requires a DFlashDraftModel checkpoint");
            }
            if dflash_config.is_some() {
                resolved_speculative = "dflash";
            }
            Some((draft_path, draft_config, dflash_config))
        } else {
            None
        };
    let effective_draft_tokens = match resolved_speculative {
        "dflash" => {
            let block_size = draft_resolved
                .as_ref()
                .and_then(|(_, _, maybe_cfg)| maybe_cfg.as_ref())
                .map(|dflash_cfg| dflash_cfg.block_size)
                .unwrap_or(8);
            args.draft_tokens.unwrap_or(block_size.saturating_sub(1).max(1))
        }
        "suffix" | "draft" => args.draft_tokens.unwrap_or(4),
        _ => 0,
    };

    let mut tokenizer = Tokenizer::from_file(resolved_base.join("tokenizer.json"))
        .map_err(|error| anyhow::anyhow!("Failed to load tokenizer.json: {error}"))?;
    let _ = tokenizer.with_truncation(None);
    tokenizer.with_padding(None);
    let template_name = detect_chat_template(
        Some(resolved_base),
        &config.model_type,
        &tokenizer,
        &args.chat_template,
    )?;
    let tool_format = detect_tool_format(Some(resolved_base), false);
    let mut stop_tokens = config.eos_token_ids.clone();
    let primary_eos = config.eos_token_id.unwrap_or(0);
    if let Some(turn_stop) = turn_stop_token_id(&template_name, &tokenizer) {
        if !stop_tokens.contains(&turn_stop) {
            stop_tokens.push(turn_stop);
        }
    }

    let total_length = args.length.min(config.max_position_embeddings).max(64);
    let (adapter_weights, rank, alpha, targets, dummy_lora) = match &args.adapter {
        Some(adapter_path) => {
            let (weights, loaded_rank, loaded_alpha, loaded_targets) =
                load_adapter_metadata(adapter_path)?;
            (Some(weights), loaded_rank, Some(loaded_alpha), Some(loaded_targets), false)
        }
        None => (None, 1, Some(1.0), Some(vec!["q_proj".to_string()]), true),
    };

    let mut host_embeddings = false;
    let mut stream_embeddings = false;
    let mut host_layers = 0usize;
    let mut async_checkpoints = false;
    let mut activation_storage = if args.nf4 { "bf16" } else { "gpu" };
    if args.nf4 {
        let target_arg = targets.as_ref().map(|list| list.join(","));
        let fitted = auto_fit(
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
        );
        if let Ok(report) = fitted {
            if report.fits {
                let recommended = &report.recommended;
                if recommended.host_checkpoints {
                    activation_storage = "bf16-host";
                }
                host_embeddings = recommended.host_embeddings;
                stream_embeddings = recommended.stream_embeddings;
                host_layers = recommended.host_layers;
                async_checkpoints = recommended.async_checkpoints;
            }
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
            base: Some(resolved_base),
            adapter: adapter_weights.as_deref(),
            bf16: true,
            flash: true,
            nf4: args.nf4,
            checkpoint_blocks: args.nf4,
            activation_storage,
            host_embeddings,
            stream_embeddings,
            host_layers,
            async_checkpoints,
            backend: &args.backend,
            graph: false,
            quantize_lm_head: args.nf4 && args.quantize_lm_head,
            lib_override: args.lib_override.as_deref(),
            ..Default::default()
        },
        None,
    )?;
    if dummy_lora {
        decoder.set_lora_enabled(false)?;
    }

    let drafter: Option<Box<dyn Drafter>> = match resolved_speculative {
        "suffix" => Some(Box::new(SuffixDrafter::default())),
        "dflash" => {
            let (draft_path, draft_config, maybe_dflash) = draft_resolved.unwrap();
            let dflash_config = maybe_dflash.unwrap();
            let use_nf4 = args.nf4 && std::env::var("SWAGE_DFLASH_BF16").as_deref() != Ok("1");
            let dflash_model = DFlashModel::load_with_adapter(
                &decoder,
                &draft_path,
                &draft_config,
                &dflash_config,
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
    let speculative_name = drafter
        .as_ref()
        .map(|active| active.mode_name().to_string())
        .unwrap_or_else(|| "none".to_string());
    Ok(LiveServeBackend {
        model: ServeModel::Decoder {
            decoder,
            drafter,
            draft_tokens: effective_draft_tokens,
        },
        tokenizer,
        model_id,
        template_name,
        tool_format,
        backend_name: "decoder".to_string(),
        speculative_name,
        total_length,
        primary_eos,
        stop_tokens,
        default_system: args.system.clone(),
        default_no_think: args.no_think,
        default_max_new_tokens: args.max_new_tokens,
        default_sampling,
        default_seed: args.seed,
        cached_token_ids: Vec::new(),
    })
}

pub fn run_serve(args: ServeArgs) -> Result<()> {
    let default_sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
    };
    default_sampling.validate()?;
    let effective_api_key = resolve_effective_api_key(args.api_key.clone());
    let model_id = args
        .model_name
        .clone()
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| args.base.clone());
    let (resolved_base, _, _) = resolve_model(
        &args.base,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    let raw_config = read_config_value(&resolved_base)?;
    let mut backend = if is_qwen35_raw_config(&raw_config) {
        load_qwen35_backend(&args, &resolved_base, raw_config, model_id, default_sampling)?
    } else {
        load_decoder_backend(&args, &resolved_base, model_id, default_sampling)?
    };
    let bind_address = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&bind_address)?;
    eprintln!(
        "[serve] Listening on http://{bind_address}/v1 (model={}, template={}, tool_format={}, spec={}, ctx={}, auth={})",
        backend.model_id(),
        backend.template_name,
        backend.tool_format.name(),
        backend.speculative_name(),
        backend.context_length(),
        if effective_api_key.is_some() { "bearer" } else { "none" },
    );
    serve_listener(listener, &mut backend, effective_api_key.as_deref(), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::thread;

    struct MockBackend {
        model: String,
        cached_prompt: Vec<String>,
    }

    impl ServeBackend for MockBackend {
        fn model_id(&self) -> &str {
            &self.model
        }
        fn speculative_name(&self) -> &str {
            "none"
        }
        fn context_length(&self) -> usize {
            2048
        }
        fn kv_len(&self) -> usize {
            self.cached_prompt.len()
        }
        fn health_details(&self) -> Value {
            json!({"status": "ok", "model": self.model})
        }
        fn complete(
            &mut self,
            request: &ChatCompletionRequest,
            _request_tag: &str,
            on_delta: &mut dyn FnMut(&str) -> Result<bool>,
        ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
            let prompt_parts: Vec<String> = request
                .messages
                .iter()
                .map(|entry| entry.role.clone())
                .collect();
            let mut matched = 0usize;
            for (left, right) in self.cached_prompt.iter().zip(prompt_parts.iter()) {
                if left == right {
                    matched += 1;
                } else {
                    break;
                }
            }
            self.cached_prompt = prompt_parts.clone();
            let has_tools = request
                .tools
                .as_ref()
                .map(|list| !list.is_empty())
                .unwrap_or(false);
            let is_turn_two = request.messages.iter().any(|entry| entry.role == "tool");
            let raw_completion = if has_tools && !is_turn_two {
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nHanoi\n</parameter>\n</function>\n</tool_call>".to_string()
            } else {
                "It is 28C in Hanoi.".to_string()
            };
            if request.stream.unwrap_or(false) {
                let _ = on_delta("It is ").unwrap();
                let _ = on_delta("28C in Hanoi.").unwrap();
            }
            Ok(CompletionResult {
                prompt_tokens: prompt_parts.len() * 10,
                cached_tokens: matched * 10,
                completion_tokens: 6,
                raw_completion,
                stop_reason: "eos".to_string(),
                expect_think_open: false,
                decode_seconds: 0.1,
            })
        }
    }

    fn send_raw_http(port: u16, payload: &str) -> String {
        let mut client = TcpStream::connect(("127.0.0.1", port)).unwrap();
        client.write_all(payload.as_bytes()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn http_round_trip_covers_auth_cors_tools_sse_and_prefix_cache() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let mut backend = MockBackend {
                model: "test-model".to_string(),
                cached_prompt: Vec::new(),
            };
            serve_listener(listener, &mut backend, Some("secret-key"), Some(6)).unwrap();
        });

        let cors = send_raw_http(
            port,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(cors.starts_with("HTTP/1.1 204 No Content"));
        assert!(cors.contains("Access-Control-Allow-Origin: *"));

        let health = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"status\":\"ok\""));

        let unauth = send_raw_http(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        let models = send_raw_http(
            port,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\n\r\n",
        );
        assert!(models.starts_with("HTTP/1.1 200 OK"));
        assert!(models.contains("\"test-model\""));

        let turn1_body = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Weather in Hanoi?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        })
        .to_string();
        let turn1 = send_raw_http(
            port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{turn1_body}",
                turn1_body.len()
            ),
        );
        assert!(turn1.starts_with("HTTP/1.1 200 OK"));
        let (_, json_text) = turn1.split_once("\r\n\r\n").unwrap();
        let parsed_turn1: Value = serde_json::from_str(json_text).unwrap();
        assert_eq!(parsed_turn1["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            parsed_turn1["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(parsed_turn1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

        let turn2_body = json!({
            "model": "test-model",
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [
                {"role": "user", "content": "Weather in Hanoi?"},
                {"role": "assistant", "content": null, "tool_calls": parsed_turn1["choices"][0]["message"]["tool_calls"]},
                {"role": "tool", "tool_call_id": "call_1_0", "content": "{\"temp_c\":28}"}
            ]
        })
        .to_string();
        let turn2 = send_raw_http(
            port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{turn2_body}",
                turn2_body.len()
            ),
        );
        assert!(turn2.starts_with("HTTP/1.1 200 OK"));
        assert!(turn2.contains("text/event-stream"));
        assert!(turn2.contains("\"It is \""));
        assert!(turn2.contains("\"cached_tokens\":10"));
        assert!(turn2.contains("data: [DONE]"));

        server.join().unwrap();
    }
}
