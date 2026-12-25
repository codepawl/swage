//! OpenAI-compatible HTTP server (`swage serve`) with streaming SSE, dual tool-call support,
//! and KV / DeltaNet prefix cache reuse.

pub mod compat;
pub mod http;
pub mod openai;
pub mod phase6;
pub mod ui;

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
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
    emit_decoded_delta, load_adapter_metadata, run_generation_turn_with_options,
    run_qwen35_turn_with_options, sample_next_token_with_history, TokenLogprobItem,
};
use crate::hub::resolve_model;
use crate::memory_plan::auto_fit;
use crate::qwen35::Qwen35Model;
use crate::serve::compat::{
    anthropic_to_chat_request, build_anthropic_content_blocks, build_anthropic_response,
    build_openai_response_object, format_prometheus_metrics, map_anthropic_stop_reason,
    responses_to_chat_request, AnthropicMessagesRequest, DetokenizeRequest,
    OpenAiResponsesRequest, PrometheusSnapshot, TokenizeRequest,
};
use crate::serve::http::{
    check_anthropic_or_bearer_auth, check_bearer_auth, percent_decode, read_http_request,
    set_cors_origin, write_anthropic_error, write_cors_preflight, write_json_response,
    write_openai_error, write_sse_data, write_sse_done, write_sse_event, write_sse_headers,
    write_static_response, write_text_response, HttpRequest,
};
use crate::serve::openai::{
    canonicalize_parsed_tool_calls_key, detect_tool_format, encode_openai_prompt_with_override,
    extract_raw_tool_calls_span, parse_assistant_output, ChatCompletionRequest, SseChunkFilter,
    TextCompletionRequest, ToolFormat,
};
use crate::speculative::{DFlashDrafter, Drafter, ModelDrafter, SamplingParams, SuffixDrafter};
use crate::structured::{parse_response_format, ResponseFormatSpec, StructuredEngine};

#[derive(Debug, Clone)]
pub struct ServeArgs {
    pub base: String,
    pub host: String,
    pub port: u16,
    pub max_queue: usize,
    pub api_key: Option<String>,
    pub allow_unauthenticated: bool,
    pub cors_origin: Option<String>,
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
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub seed: u64,
    pub nf4: bool,
    pub quantize_lm_head: bool,
    pub kv_cache_quant: String,
    pub cpu_moe_layers: usize,
    pub paged_kv_pages: usize,
    pub prefill_chunk_tokens: usize,
    pub speculative: String,
    pub draft_model: Option<String>,
    pub draft_adapter: Option<PathBuf>,
    pub draft_tokens: Option<usize>,
    pub system: Option<String>,
    pub no_think: bool,
    pub chat_template: String,
    pub backend: String,
    pub no_ui: bool,
    pub runs_dir: Option<PathBuf>,
    pub prefix_cache_slots: usize,
    pub prefix_cache_ram_mb: usize,
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_cache_disk_gb: f64,
    pub adapter_specs: Vec<String>,
    pub adapters_dir: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub keep_alive: u64,
    pub mmproj: Option<PathBuf>,
    pub max_batch_size: usize,
    pub batch_wait_ms: u64,
    pub host_embeddings: bool,
    pub host_layers: Option<usize>,
    pub lib_override: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub ui_enabled: bool,
    pub runs_dir: Option<PathBuf>,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            ui_enabled: true,
            runs_dir: None,
        }
    }
}

pub struct CompletionResult {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub raw_completion: String,
    pub stop_reason: String,
    pub expect_think_open: bool,
    pub decode_seconds: f64,
    pub logprobs: Vec<Value>,
}

pub struct ServeLiveStats {
    pub prefix_cache_slots_used: usize,
    pub prefix_cache_ram_bytes: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_saves: u64,
    pub batched_requests: u64,
    pub paged_kv_pages_used: usize,
    pub gpu_radix_hits: u64,
}

pub enum BatchRequest {
    Chat {
        request: ChatCompletionRequest,
        request_tag: String,
        event_tx: mpsc::SyncSender<WorkerEvent>,
    },
    Text {
        request: TextCompletionRequest,
        request_tag: String,
        event_tx: mpsc::SyncSender<WorkerEvent>,
    },
}

pub trait ServeBackend {
    fn model_id(&self) -> &str;
    fn kv_len(&self) -> usize;
    fn health_details(&self) -> Value;
    fn list_models_json(&self, created_at: u64) -> Value {
        json!({
            "object": "list",
            "data": [{
                "id": self.model_id(),
                "object": "model",
                "created": created_at,
                "owned_by": "swage",
            }]
        })
    }
    fn on_idle_tick(&mut self) {}
    fn max_batch_size(&self) -> usize {
        1
    }
    fn batch_wait_ms(&self) -> u64 {
        0
    }
    fn live_stats(&self) -> ServeLiveStats {
        ServeLiveStats {
            prefix_cache_slots_used: 0,
            prefix_cache_ram_bytes: 0,
            prefix_cache_hits: 0,
            prefix_cache_saves: 0,
            batched_requests: 0,
            paged_kv_pages_used: 0,
            gpu_radix_hits: 0,
        }
    }
    fn expects_open_think(&self, _request: &ChatCompletionRequest) -> bool {
        false
    }
    fn tokenize_text(
        &self,
        _text: &str,
        _add_special_tokens: bool,
    ) -> std::result::Result<Vec<u32>, (u16, &'static str, String)> {
        Err((
            501,
            "Not Implemented",
            "Tokenization endpoint is not implemented for this backend".to_string(),
        ))
    }
    fn detokenize_ids(
        &self,
        _tokens: &[u32],
        _skip_special_tokens: bool,
    ) -> std::result::Result<String, (u16, &'static str, String)> {
        Err((
            501,
            "Not Implemented",
            "Detokenization endpoint is not implemented for this backend".to_string(),
        ))
    }
    fn hidden_embeddings(
        &mut self,
        _text: &str,
    ) -> std::result::Result<(Vec<f32>, usize), (u16, &'static str, String)> {
        Err((
            501,
            "Not Implemented",
            "Embeddings endpoint is not implemented for this backend".to_string(),
        ))
    }
    fn complete(
        &mut self,
        request: &ChatCompletionRequest,
        request_tag: &str,
        on_delta: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> std::result::Result<CompletionResult, (u16, &'static str, String)>;
    fn complete_text(
        &mut self,
        _request: &TextCompletionRequest,
        _request_tag: &str,
        _on_delta: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
        Err((
            501,
            "Not Implemented",
            "Text completions are not implemented for this backend".to_string(),
        ))
    }
    fn complete_batch(&mut self, items: Vec<BatchRequest>) {
        for item in items {
            match item {
                BatchRequest::Chat {
                    request,
                    request_tag,
                    event_tx,
                } => {
                    let expect_think_open = self.expects_open_think(&request);
                    let _ = event_tx.send(WorkerEvent::Started { expect_think_open });
                    let result = self.complete(&request, &request_tag, &mut |delta| {
                        Ok(event_tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                    });
                    let kv_len = self.kv_len();
                    let _ = event_tx.send(WorkerEvent::Done { result, kv_len });
                }
                BatchRequest::Text {
                    request,
                    request_tag,
                    event_tx,
                } => {
                    let _ = event_tx.send(WorkerEvent::Started {
                        expect_think_open: false,
                    });
                    let result = self.complete_text(&request, &request_tag, &mut |delta| {
                        Ok(event_tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                    });
                    let kv_len = self.kv_len();
                    let _ = event_tx.send(WorkerEvent::Done { result, kv_len });
                }
            }
        }
    }
}

struct ServerMeta {
    model_id: String,
    base_health: Value,
    kv_len: AtomicUsize,
    active_requests: AtomicUsize,
    queued_requests: AtomicUsize,
    total_requests: AtomicU64,
    total_prompt_tokens: AtomicU64,
    total_completion_tokens: AtomicU64,
    total_cached_tokens: AtomicU64,
    prefix_cache_slots_used: AtomicUsize,
    prefix_cache_ram_bytes: AtomicUsize,
    prefix_cache_hits: AtomicU64,
    prefix_cache_saves: AtomicU64,
    max_batch_size: usize,
    batched_requests: AtomicU64,
    paged_kv_pages_used: AtomicUsize,
    gpu_radix_hits: AtomicU64,
    started_at: std::time::Instant,
}

impl ServerMeta {
    fn from_backend<B: ServeBackend>(backend: &B) -> Self {
        let stats = backend.live_stats();
        Self {
            model_id: backend.model_id().to_string(),
            base_health: backend.health_details(),
            kv_len: AtomicUsize::new(backend.kv_len()),
            active_requests: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
            total_cached_tokens: AtomicU64::new(0),
            prefix_cache_slots_used: AtomicUsize::new(stats.prefix_cache_slots_used),
            prefix_cache_ram_bytes: AtomicUsize::new(stats.prefix_cache_ram_bytes),
            prefix_cache_hits: AtomicU64::new(stats.prefix_cache_hits),
            prefix_cache_saves: AtomicU64::new(stats.prefix_cache_saves),
            max_batch_size: backend.max_batch_size(),
            batched_requests: AtomicU64::new(stats.batched_requests),
            paged_kv_pages_used: AtomicUsize::new(stats.paged_kv_pages_used),
            gpu_radix_hits: AtomicU64::new(stats.gpu_radix_hits),
            started_at: std::time::Instant::now(),
        }
    }

    fn record_completion(&self, result: &CompletionResult) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_prompt_tokens
            .fetch_add(result.prompt_tokens as u64, Ordering::Relaxed);
        self.total_completion_tokens
            .fetch_add(result.completion_tokens as u64, Ordering::Relaxed);
        self.total_cached_tokens
            .fetch_add(result.cached_tokens as u64, Ordering::Relaxed);
    }

    fn prometheus_text(&self) -> String {
        format_prometheus_metrics(&PrometheusSnapshot {
            model_id: &self.model_id,
            total_requests: self.total_requests.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
            prompt_tokens: self.total_prompt_tokens.load(Ordering::Relaxed),
            completion_tokens: self.total_completion_tokens.load(Ordering::Relaxed),
            cached_tokens: self.total_cached_tokens.load(Ordering::Relaxed),
            prefix_cache_slots_used: self.prefix_cache_slots_used.load(Ordering::Relaxed),
            prefix_cache_ram_bytes: self.prefix_cache_ram_bytes.load(Ordering::Relaxed),
            prefix_cache_hits: self.prefix_cache_hits.load(Ordering::Relaxed),
            prefix_cache_saves: self.prefix_cache_saves.load(Ordering::Relaxed),
            batched_requests: self.batched_requests.load(Ordering::Relaxed),
            paged_kv_pages_used: self.paged_kv_pages_used.load(Ordering::Relaxed),
            gpu_radix_hits: self.gpu_radix_hits.load(Ordering::Relaxed),
            kv_len: self.kv_len.load(Ordering::Relaxed),
            uptime_seconds: self.started_at.elapsed().as_secs_f64(),
        })
    }

    fn sync_from_backend<B: ServeBackend>(&self, backend: &B) {
        let stats = backend.live_stats();
        self.kv_len.store(backend.kv_len(), Ordering::Relaxed);
        self.prefix_cache_slots_used
            .store(stats.prefix_cache_slots_used, Ordering::Relaxed);
        self.prefix_cache_ram_bytes
            .store(stats.prefix_cache_ram_bytes, Ordering::Relaxed);
        self.prefix_cache_hits
            .store(stats.prefix_cache_hits, Ordering::Relaxed);
        self.prefix_cache_saves
            .store(stats.prefix_cache_saves, Ordering::Relaxed);
        self.batched_requests
            .store(stats.batched_requests, Ordering::Relaxed);
        self.paged_kv_pages_used
            .store(stats.paged_kv_pages_used, Ordering::Relaxed);
        self.gpu_radix_hits
            .store(stats.gpu_radix_hits, Ordering::Relaxed);
    }

    fn health_json(&self) -> Value {
        let mut object = self
            .base_health
            .as_object()
            .cloned()
            .unwrap_or_default();
        object.insert(
            "kv_len".to_string(),
            json!(self.kv_len.load(Ordering::Relaxed)),
        );
        object.insert(
            "active_requests".to_string(),
            json!(self.active_requests.load(Ordering::Relaxed)),
        );
        object.insert(
            "queued_requests".to_string(),
            json!(self.queued_requests.load(Ordering::Relaxed)),
        );
        object.insert(
            "prefix_cache_slots_used".to_string(),
            json!(self.prefix_cache_slots_used.load(Ordering::Relaxed)),
        );
        object.insert(
            "prefix_cache_ram_bytes".to_string(),
            json!(self.prefix_cache_ram_bytes.load(Ordering::Relaxed)),
        );
        object.insert(
            "prefix_cache_hits".to_string(),
            json!(self.prefix_cache_hits.load(Ordering::Relaxed)),
        );
        object.insert(
            "prefix_cache_saves".to_string(),
            json!(self.prefix_cache_saves.load(Ordering::Relaxed)),
        );
        object.insert("max_batch_size".to_string(), json!(self.max_batch_size));
        object.insert(
            "batched_requests".to_string(),
            json!(self.batched_requests.load(Ordering::Relaxed)),
        );
        object.insert(
            "paged_kv_pages_used".to_string(),
            json!(self.paged_kv_pages_used.load(Ordering::Relaxed)),
        );
        object.insert(
            "gpu_radix_hits".to_string(),
            json!(self.gpu_radix_hits.load(Ordering::Relaxed)),
        );
        Value::Object(object)
    }
}

struct AtomicDecrementGuard<'a> {
    counter: &'a AtomicUsize,
    amount: usize,
    active: bool,
}

impl<'a> AtomicDecrementGuard<'a> {
    fn new_count(counter: &'a AtomicUsize, amount: usize) -> Self {
        Self {
            counter,
            amount,
            active: true,
        }
    }
}

impl Drop for AtomicDecrementGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.counter.fetch_sub(self.amount, Ordering::AcqRel);
        }
    }
}

fn try_acquire_queue_slot(queued: &AtomicUsize, max_queue: usize) -> bool {
    let mut current = queued.load(Ordering::Acquire);
    loop {
        if current >= max_queue {
            return false;
        }
        match queued.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

pub enum WorkerEvent {
    Started {
        expect_think_open: bool,
    },
    Delta(String),
    Done {
        result: std::result::Result<CompletionResult, (u16, &'static str, String)>,
        kv_len: usize,
    },
}

enum WorkerJob {
    Chat {
        request: ChatCompletionRequest,
        request_tag: String,
        event_tx: mpsc::SyncSender<WorkerEvent>,
    },
    Text {
        request: TextCompletionRequest,
        request_tag: String,
        event_tx: mpsc::SyncSender<WorkerEvent>,
    },
    Tokenize {
        text: String,
        add_special_tokens: bool,
        reply_tx: mpsc::SyncSender<std::result::Result<Vec<u32>, (u16, &'static str, String)>>,
    },
    Detokenize {
        tokens: Vec<u32>,
        skip_special_tokens: bool,
        reply_tx: mpsc::SyncSender<std::result::Result<String, (u16, &'static str, String)>>,
    },
    Embed {
        text: String,
        reply_tx: mpsc::SyncSender<std::result::Result<(Vec<f32>, usize), (u16, &'static str, String)>>,
    },
    ListModels {
        reply_tx: mpsc::SyncSender<Value>,
    },
    Shutdown,
}

struct SharedServeState {
    job_tx: mpsc::Sender<WorkerJob>,
    meta: Arc<ServerMeta>,
    api_key: Option<String>,
    max_queue: usize,
    ui_enabled: bool,
    runs_dir: Option<PathBuf>,
    created_at: u64,
    counter: AtomicU64,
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

fn find_listed_model(state: &SharedServeState, requested_id: &str) -> Option<Value> {
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if state.job_tx.send(WorkerJob::ListModels { reply_tx }).is_ok() {
        if let Ok(payload) = reply_rx.recv_timeout(Duration::from_secs(5)) {
            if let Some(entries) = payload.get("data").and_then(Value::as_array) {
                if let Some(found) = entries
                    .iter()
                    .find(|item| item.get("id").and_then(Value::as_str) == Some(requested_id))
                {
                    return Some(found.clone());
                }
                return None;
            }
        }
    }
    if requested_id == state.meta.model_id {
        return Some(json!({
            "id": state.meta.model_id,
            "object": "model",
            "created": state.created_at,
            "owned_by": "swage",
            "loaded": true,
            "active_adapter": "base",
        }));
    }
    None
}

fn validate_requested_model(
    state: &SharedServeState,
    requested_model: Option<&str>,
) -> std::result::Result<(), String> {
    let Some(raw_name) = requested_model else {
        return Ok(());
    };
    let trimmed = raw_name.trim();
    if trimmed.is_empty() || trimmed == state.meta.model_id {
        return Ok(());
    }
    if find_listed_model(state, trimmed).is_some() {
        return Ok(());
    }
    Err(format!("The model `{trimmed}` does not exist"))
}

fn validate_request_sampling(
    temperature: Option<f64>,
    top_k: Option<usize>,
    top_p: Option<f64>,
    min_p: Option<f64>,
    repeat_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
) -> std::result::Result<(), String> {
    let candidate = SamplingParams {
        temperature: temperature.unwrap_or(0.0),
        top_k: top_k.unwrap_or(1),
        top_p: top_p.unwrap_or(1.0),
        min_p: min_p.unwrap_or(0.0),
        repeat_penalty: repeat_penalty.unwrap_or(1.0),
        presence_penalty: presence_penalty.unwrap_or(0.0),
        frequency_penalty: frequency_penalty.unwrap_or(0.0),
    };
    candidate.validate().map_err(|error| error.to_string())
}

fn derive_default_model_id(raw_base: &str, resolved_base: &Path) -> String {
    let base_path = Path::new(raw_base);
    if base_path.exists() {
        if resolved_base.is_file() {
            if let Some(stem) = resolved_base.file_stem().and_then(|name| name.to_str()) {
                if !stem.trim().is_empty() {
                    return stem.to_string();
                }
            }
        }
        let folder_name = resolved_base
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        let looks_like_hash = folder_name.len() == 40
            && folder_name.bytes().all(|byte| byte.is_ascii_hexdigit());
        if looks_like_hash {
            if let Some(parent_name) = resolved_base
                .parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
            {
                return parent_name.replace("--", "/");
            }
        }
        if !folder_name.is_empty() {
            return folder_name.replace("--", "/");
        }
    }
    raw_base.to_string()
}

fn handle_request(
    stream: &mut TcpStream,
    request: &HttpRequest,
    state: &SharedServeState,
) -> Result<()> {
    let api_key = state.api_key.as_deref();
    let created_at = state.created_at;
    let counter = &state.counter;

    if request.method == "OPTIONS" {
        return write_cors_preflight(stream);
    }

    if request.method == "GET" && request.path == "/favicon.ico" {
        return write_static_response(stream, 204, "No Content", "image/x-icon", &[]);
    }

    if request.method == "GET" && request.path == "/health" {
        return write_json_response(stream, 200, "OK", &state.meta.health_json());
    }

    if request.method == "GET" && request.path == "/metrics" {
        if !check_bearer_auth(&request.headers, api_key) {
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid Bearer API key",
                "authentication_error",
            );
        }
        return write_text_response(
            stream,
            200,
            "OK",
            "text/plain; version=0.0.4; charset=utf-8",
            &state.meta.prometheus_text(),
        );
    }

    if request.method == "POST" && request.path == "/v1/embeddings" {
        if !check_bearer_auth(&request.headers, api_key) {
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid Bearer API key",
                "authentication_error",
            );
        }
        let body_val: Value = match serde_json::from_slice(&request.body) {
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
        let inputs: Vec<String> = match body_val.get("input") {
            Some(Value::String(text)) => vec![text.clone()],
            Some(Value::Array(items)) => {
                let mut parsed_inputs = Vec::with_capacity(items.len());
                for item in items {
                    let Some(text) = item.as_str() else {
                        return write_openai_error(
                            stream,
                            400,
                            "Bad Request",
                            "Every element of `input` array must be a string",
                            "invalid_request_error",
                        );
                    };
                    parsed_inputs.push(text.to_string());
                }
                parsed_inputs
            }
            _ => {
                return write_openai_error(
                    stream,
                    400,
                    "Bad Request",
                    "Expected `input` string or array of strings",
                    "invalid_request_error",
                );
            }
        };
        if inputs.is_empty() {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "`input` cannot be empty",
                "invalid_request_error",
            );
        }
        let mut data = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0usize;
        let input_count = inputs.len();
        for (index, text) in inputs.into_iter().enumerate() {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if state
                .job_tx
                .send(WorkerJob::Embed { text, reply_tx })
                .is_err()
            {
                return write_openai_error(
                    stream,
                    503,
                    "Service Unavailable",
                    "Server worker stopped",
                    "server_error",
                );
            }
            match reply_rx.recv() {
                Ok(Ok((embedding, token_count))) => {
                    total_tokens += token_count;
                    data.push(json!({
                        "object": "embedding",
                        "index": index,
                        "embedding": embedding,
                    }));
                }
                Ok(Err((status, reason, message))) => {
                    return write_openai_error(stream, status, reason, &message, "server_error");
                }
                Err(_) => {
                    return write_openai_error(
                        stream,
                        503,
                        "Service Unavailable",
                        "Embedding worker dropped response",
                        "server_error",
                    );
                }
            }
        }
        let payload = json!({
            "object": "list",
            "data": data,
            "model": state.meta.model_id,
            "usage": {
                "prompt_tokens": total_tokens,
                "total_tokens": total_tokens,
            }
        });
        eprintln!("[serve] POST /v1/embeddings inputs={input_count} tokens={total_tokens}");
        return write_json_response(stream, 200, "OK", &payload);
    }

    if request.method == "POST" && request.path == "/v1/rerank" {
        if !check_bearer_auth(&request.headers, api_key) {
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid Bearer API key",
                "authentication_error",
            );
        }
        let body_val: Value = match serde_json::from_slice(&request.body) {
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
        let Some(query) = body_val.get("query").and_then(Value::as_str) else {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "Missing `query` string",
                "invalid_request_error",
            );
        };
        let Some(doc_items) = body_val.get("documents").and_then(Value::as_array) else {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "Missing `documents` array",
                "invalid_request_error",
            );
        };
        let documents: Vec<String> = doc_items
            .iter()
            .filter_map(|item| {
                item.as_str()
                    .map(String::from)
                    .or_else(|| item.get("text").and_then(Value::as_str).map(String::from))
            })
            .collect();
        if documents.is_empty() {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "`documents` cannot be empty",
                "invalid_request_error",
            );
        }
        let top_n = body_val
            .get("top_n")
            .and_then(Value::as_u64)
            .map(|value| value as usize);
        let embed_one = |text: String| -> std::result::Result<(Vec<f32>, usize), (u16, &'static str, String)> {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            state
                .job_tx
                .send(WorkerJob::Embed { text, reply_tx })
                .map_err(|_| (503, "Service Unavailable", "Server worker stopped".to_string()))?;
            reply_rx
                .recv()
                .map_err(|_| (503, "Service Unavailable", "Embedding worker dropped response".to_string()))?
        };
        let (query_vec, mut total_tokens) = match embed_one(query.to_string()) {
            Ok(pair) => pair,
            Err((status, reason, message)) => {
                return write_openai_error(stream, status, reason, &message, "server_error");
            }
        };
        let mut doc_vecs = Vec::with_capacity(documents.len());
        for doc in &documents {
            match embed_one(doc.clone()) {
                Ok((vec_out, count)) => {
                    total_tokens += count;
                    doc_vecs.push(vec_out);
                }
                Err((status, reason, message)) => {
                    return write_openai_error(stream, status, reason, &message, "server_error");
                }
            }
        }
        let ranked = phase6::rank_documents(&query_vec, &doc_vecs, top_n);
        let results: Vec<Value> = ranked
            .into_iter()
            .map(|(doc_index, score)| {
                json!({
                    "index": doc_index,
                    "relevance_score": score,
                    "document": { "text": documents[doc_index] },
                })
            })
            .collect();
        let payload = json!({
            "model": state.meta.model_id,
            "results": results,
            "warning": "Reranking uses causal LM cosine similarity; use a dedicated reranker/bidirectional encoder for high-precision retrieval.",
            "usage": { "total_tokens": total_tokens },
        });
        eprintln!("[serve] POST /v1/rerank docs={} tokens={total_tokens}", documents.len());
        return write_json_response(stream, 200, "OK", &payload);
    }

    if request.method == "POST"
        && matches!(request.path.as_str(), "/tokenize" | "/v1/tokenize")
    {
        if !check_bearer_auth(&request.headers, api_key) {
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid Bearer API key",
                "authentication_error",
            );
        }
        let parsed: TokenizeRequest = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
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
        let Some(text) = parsed.content.or(parsed.text) else {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "Expected `content` or `text` string",
                "invalid_request_error",
            );
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if state
            .job_tx
            .send(WorkerJob::Tokenize {
                text,
                add_special_tokens: parsed.add_special_tokens.unwrap_or(false),
                reply_tx,
            })
            .is_err()
        {
            return write_openai_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker stopped",
                "server_error",
            );
        }
        return match reply_rx.recv() {
            Ok(Ok(tokens)) => {
                eprintln!("[serve] POST /tokenize count={}", tokens.len());
                write_json_response(
                    stream,
                    200,
                    "OK",
                    &json!({"tokens": tokens, "count": tokens.len()}),
                )
            }
            Ok(Err((code, status, message))) => {
                write_openai_error(stream, code, status, &message, "invalid_request_error")
            }
            Err(_) => write_openai_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker exited unexpectedly",
                "server_error",
            ),
        };
    }

    if request.method == "POST"
        && matches!(request.path.as_str(), "/detokenize" | "/v1/detokenize")
    {
        if !check_bearer_auth(&request.headers, api_key) {
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid Bearer API key",
                "authentication_error",
            );
        }
        let parsed: DetokenizeRequest = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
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
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if state
            .job_tx
            .send(WorkerJob::Detokenize {
                tokens: parsed.tokens,
                skip_special_tokens: parsed.skip_special_tokens.unwrap_or(true),
                reply_tx,
            })
            .is_err()
        {
            return write_openai_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker stopped",
                "server_error",
            );
        }
        return match reply_rx.recv() {
            Ok(Ok(text)) => {
                eprintln!("[serve] POST /detokenize chars={}", text.len());
                write_json_response(
                    stream,
                    200,
                    "OK",
                    &json!({"content": text, "text": text}),
                )
            }
            Ok(Err((code, status, message))) => {
                write_openai_error(stream, code, status, &message, "invalid_request_error")
            }
            Err(_) => write_openai_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker exited unexpectedly",
                "server_error",
            ),
        };
    }

    if state.ui_enabled && request.method == "GET" {
        match request.path.as_str() {
            "/" | "/index.html" => {
                return write_static_response(
                    stream,
                    200,
                    "OK",
                    "text/html; charset=utf-8",
                    ui::INDEX_HTML.as_bytes(),
                );
            }
            "/ui/app.css" => {
                return write_static_response(
                    stream,
                    200,
                    "OK",
                    "text/css; charset=utf-8",
                    ui::APP_CSS.as_bytes(),
                );
            }
            "/ui/app.js" => {
                return write_static_response(
                    stream,
                    200,
                    "OK",
                    "application/javascript; charset=utf-8",
                    ui::APP_JS.as_bytes(),
                );
            }
            _ => {}
        }
    }

    if request.method == "GET" && request.path == "/ui/runs" {
        if !check_bearer_auth(&request.headers, api_key) {
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid Bearer API key",
                "authentication_error",
            );
        }
        let payload = ui::list_runs(state.runs_dir.as_deref());
        return write_json_response(stream, 200, "OK", &payload);
    }

    if request.method == "GET" && request.path.starts_with("/ui/runs/") {
        if !check_bearer_auth(&request.headers, api_key) {
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid Bearer API key",
                "authentication_error",
            );
        }
        let requested_id = percent_decode(&request.path["/ui/runs/".len()..]);
        match ui::load_run(state.runs_dir.as_deref(), &requested_id) {
            Ok(Some(payload)) => return write_json_response(stream, 200, "OK", &payload),
            Ok(None) => {
                return write_openai_error(
                    stream,
                    404,
                    "Not Found",
                    &format!("Run `{requested_id}` not found"),
                    "invalid_request_error",
                );
            }
            Err((status_code, status_text, message)) => {
                return write_openai_error(
                    stream,
                    status_code,
                    status_text,
                    &message,
                    "invalid_request_error",
                );
            }
        }
    }

    if request.path.starts_with("/v1/") {
        let authorized = if request.path == "/v1/messages" {
            check_anthropic_or_bearer_auth(&request.headers, api_key)
        } else {
            check_bearer_auth(&request.headers, api_key)
        };
        if !authorized {
            if request.path == "/v1/messages" {
                return write_anthropic_error(
                    stream,
                    401,
                    "Unauthorized",
                    "Missing or invalid API key",
                    "authentication_error",
                );
            }
            return write_openai_error(
                stream,
                401,
                "Unauthorized",
                "Missing or invalid API key",
                "authentication_error",
            );
        }
    }

    if request.method == "POST" && request.path == "/v1/messages" {
        let anthropic_request: AnthropicMessagesRequest =
            match serde_json::from_slice(&request.body) {
                Ok(parsed) => parsed,
                Err(error) => {
                    return write_anthropic_error(
                        stream,
                        400,
                        "Bad Request",
                        &format!("Invalid JSON body: {error}"),
                        "invalid_request_error",
                    );
                }
            };
        if anthropic_request.messages.is_empty() {
            return write_anthropic_error(
                stream,
                400,
                "Bad Request",
                "messages must be a non-empty array",
                "invalid_request_error",
            );
        }
        let chat_request = anthropic_to_chat_request(&anthropic_request);
        if let Err(message) = validate_requested_model(state, chat_request.model.as_deref()) {
            return write_anthropic_error(stream, 404, "Not Found", &message, "not_found_error");
        }
        if let Err(message) = validate_request_sampling(
            chat_request.temperature,
            chat_request.top_k,
            chat_request.top_p,
            chat_request.min_p,
            chat_request.repetition_penalty,
            chat_request.presence_penalty,
            chat_request.frequency_penalty,
        ) {
            return write_anthropic_error(
                stream,
                400,
                "Bad Request",
                &message,
                "invalid_request_error",
            );
        }
        let is_streaming = chat_request.stream.unwrap_or(false);
        let model_label = chat_request
            .model
            .clone()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| state.meta.model_id.clone());
        let sequence = counter.fetch_add(1, Ordering::Relaxed);
        let msg_id = format!("msg_swage_{sequence}");
        let request_tag = format!("{sequence}");
        eprintln!("[serve] POST /v1/messages model={model_label} stream={is_streaming}");
        if !try_acquire_queue_slot(&state.meta.queued_requests, state.max_queue) {
            return write_anthropic_error(
                stream,
                503,
                "Service Unavailable",
                "Server request queue is full; try again shortly",
                "overloaded_error",
            );
        }
        let (event_tx, event_rx) = mpsc::sync_channel::<WorkerEvent>(64);
        if state
            .job_tx
            .send(WorkerJob::Chat {
                request: chat_request,
                request_tag: request_tag.clone(),
                event_tx,
            })
            .is_err()
        {
            state.meta.queued_requests.fetch_sub(1, Ordering::AcqRel);
            return write_anthropic_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker stopped",
                "api_error",
            );
        }
        if is_streaming {
            write_sse_headers(stream)?;
            let mut client_alive = write_sse_event(
                stream,
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model_label,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {"input_tokens": 0, "output_tokens": 0}
                    }
                }),
            )?;
            let mut filter = SseChunkFilter::new(false);
            let mut open_block: Option<(usize, &'static str)> = None;
            let mut next_block_index = 0usize;
            let mut done_result = None;
            let emit_block_delta = |stream_out: &mut TcpStream,
                                        kind: &'static str,
                                        text: &str,
                                        open_block_ref: &mut Option<(usize, &'static str)>,
                                        next_idx: &mut usize|
             -> Result<bool> {
                if text.is_empty() {
                    return Ok(true);
                }
                if open_block_ref.map(|(_, active)| active) != Some(kind) {
                    if let Some((prev_idx, _)) = open_block_ref.take() {
                        if !write_sse_event(
                            stream_out,
                            "content_block_stop",
                            &json!({"type": "content_block_stop", "index": prev_idx}),
                        )? {
                            return Ok(false);
                        }
                    }
                    let block_index = *next_idx;
                    *next_idx += 1;
                    let start_block = if kind == "thinking" {
                        json!({"type": "thinking", "thinking": ""})
                    } else {
                        json!({"type": "text", "text": ""})
                    };
                    if !write_sse_event(
                        stream_out,
                        "content_block_start",
                        &json!({"type": "content_block_start", "index": block_index, "content_block": start_block}),
                    )? {
                        return Ok(false);
                    }
                    *open_block_ref = Some((block_index, kind));
                }
                let (block_index, _) = open_block_ref.unwrap();
                let delta_obj = if kind == "thinking" {
                    json!({"type": "thinking_delta", "thinking": text})
                } else {
                    json!({"type": "text_delta", "text": text})
                };
                write_sse_event(
                    stream_out,
                    "content_block_delta",
                    &json!({"type": "content_block_delta", "index": block_index, "delta": delta_obj}),
                )
            };
            while let Ok(event) = event_rx.recv() {
                match event {
                    WorkerEvent::Started { expect_think_open } => {
                        filter = SseChunkFilter::new(expect_think_open);
                    }
                    WorkerEvent::Delta(delta) => {
                        if !client_alive {
                            continue;
                        }
                        let filtered = filter.push(&delta);
                        if !filtered.reasoning_content.is_empty() {
                            client_alive = emit_block_delta(
                                stream,
                                "thinking",
                                &filtered.reasoning_content,
                                &mut open_block,
                                &mut next_block_index,
                            )?;
                        }
                        if client_alive && !filtered.content.is_empty() {
                            client_alive = emit_block_delta(
                                stream,
                                "text",
                                &filtered.content,
                                &mut open_block,
                                &mut next_block_index,
                            )?;
                        }
                    }
                    WorkerEvent::Done { result, kv_len } => {
                        state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                        done_result = Some(result);
                        break;
                    }
                }
            }
            let result = match done_result {
                Some(Ok(done)) => {
                    state.meta.record_completion(&done);
                    done
                }
                Some(Err((_, _, message))) => {
                    let _ = write_sse_event(
                        stream,
                        "error",
                        &json!({"type": "error", "error": {"type": "api_error", "message": message}}),
                    );
                    return Ok(());
                }
                None => {
                    let _ = write_sse_event(
                        stream,
                        "error",
                        &json!({"type": "error", "error": {"type": "api_error", "message": "Inference worker exited unexpectedly"}}),
                    );
                    return Ok(());
                }
            };
            if client_alive {
                let tail = filter.flush();
                if !tail.reasoning_content.is_empty() {
                    client_alive = emit_block_delta(
                        stream,
                        "thinking",
                        &tail.reasoning_content,
                        &mut open_block,
                        &mut next_block_index,
                    )?;
                }
                if client_alive && !tail.content.is_empty() {
                    client_alive = emit_block_delta(
                        stream,
                        "text",
                        &tail.content,
                        &mut open_block,
                        &mut next_block_index,
                    )?;
                }
                if client_alive {
                    if let Some((prev_idx, _)) = open_block.take() {
                        client_alive = write_sse_event(
                            stream,
                            "content_block_stop",
                            &json!({"type": "content_block_stop", "index": prev_idx}),
                        )?;
                    }
                }
            }
            let parsed = parse_assistant_output(
                &result.raw_completion,
                result.expect_think_open,
                &request_tag,
            );
            if client_alive {
                for call in &parsed.tool_calls {
                    let block_index = next_block_index;
                    next_block_index += 1;
                    client_alive = write_sse_event(
                        stream,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "tool_use", "id": call.id, "name": call.name, "input": {}}
                        }),
                    )?;
                    if !client_alive {
                        break;
                    }
                    client_alive = write_sse_event(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "input_json_delta", "partial_json": call.arguments}
                        }),
                    )?;
                    if !client_alive {
                        break;
                    }
                    client_alive = write_sse_event(
                        stream,
                        "content_block_stop",
                        &json!({"type": "content_block_stop", "index": block_index}),
                    )?;
                    if !client_alive {
                        break;
                    }
                }
            }
            let stop_reason =
                map_anthropic_stop_reason(&result.stop_reason, !parsed.tool_calls.is_empty());
            if client_alive {
                client_alive = write_sse_event(
                    stream,
                    "message_delta",
                    &json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
                        "usage": {"output_tokens": result.completion_tokens}
                    }),
                )?;
            }
            if client_alive {
                let _ = write_sse_event(stream, "message_stop", &json!({"type": "message_stop"}));
            }
            return Ok(());
        }
        let mut done_result = None;
        while let Ok(event) = event_rx.recv() {
            if let WorkerEvent::Done { result, kv_len } = event {
                state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                done_result = Some(result);
                break;
            }
        }
        let result = match done_result {
            Some(Ok(done)) => {
                state.meta.record_completion(&done);
                done
            }
            Some(Err((code, status, message))) => {
                return write_openai_error(stream, code, status, &message, "invalid_request_error");
            }
            None => {
                return write_openai_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "Inference worker exited unexpectedly",
                    "server_error",
                );
            }
        };
        let parsed = parse_assistant_output(
            &result.raw_completion,
            result.expect_think_open,
            &request_tag,
        );
        let _ = build_anthropic_content_blocks(&parsed);
        let response = build_anthropic_response(&msg_id, &model_label, &parsed, &result);
        return write_json_response(stream, 200, "OK", &response);
    }

    if request.method == "POST" && request.path == "/v1/responses" {
        let responses_request: OpenAiResponsesRequest =
            match serde_json::from_slice(&request.body) {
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
        let chat_request = responses_to_chat_request(&responses_request);
        if let Err(message) = validate_requested_model(state, chat_request.model.as_deref()) {
            return write_openai_error(stream, 404, "Not Found", &message, "invalid_request_error");
        }
        if let Err(message) = validate_request_sampling(
            chat_request.temperature,
            chat_request.top_k,
            chat_request.top_p,
            chat_request.min_p,
            chat_request.repetition_penalty,
            chat_request.presence_penalty,
            chat_request.frequency_penalty,
        ) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                &message,
                "invalid_request_error",
            );
        }
        if let Err(error) = parse_response_format(chat_request.response_format.as_ref()) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                &error.to_string(),
                "invalid_request_error",
            );
        }
        let is_streaming = chat_request.stream.unwrap_or(false);
        let model_label = chat_request
            .model
            .clone()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| state.meta.model_id.clone());
        eprintln!("[serve] POST /v1/responses model={model_label} stream={is_streaming}");
        let sequence = counter.fetch_add(1, Ordering::Relaxed);
        let resp_id = format!("resp_swage_{sequence}");
        let msg_id = format!("msg_swage_{sequence}");
        let request_tag = format!("{sequence}");
        if !try_acquire_queue_slot(&state.meta.queued_requests, state.max_queue) {
            return write_openai_error(
                stream,
                503,
                "Service Unavailable",
                "Server request queue is full; try again shortly",
                "server_error",
            );
        }
        let (event_tx, event_rx) = mpsc::sync_channel::<WorkerEvent>(64);
        if state
            .job_tx
            .send(WorkerJob::Chat {
                request: chat_request,
                request_tag: request_tag.clone(),
                event_tx,
            })
            .is_err()
        {
            state.meta.queued_requests.fetch_sub(1, Ordering::AcqRel);
            return write_anthropic_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker stopped",
                "api_error",
            );
        }
        if is_streaming {
            write_sse_headers(stream)?;
            let mut client_alive = write_sse_event(
                stream,
                "response.created",
                &json!({
                    "type": "response.created",
                    "response": {"id": resp_id, "object": "response", "created_at": created_at, "status": "in_progress", "model": model_label}
                }),
            )?;
            if client_alive {
                client_alive = write_sse_event(
                    stream,
                    "response.output_item.added",
                    &json!({
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                    }),
                )?;
            }
            let mut filter = SseChunkFilter::new(false);
            let mut full_text = String::new();
            let mut done_result = None;
            while let Ok(event) = event_rx.recv() {
                match event {
                    WorkerEvent::Started { expect_think_open } => {
                        filter = SseChunkFilter::new(expect_think_open);
                    }
                    WorkerEvent::Delta(delta) => {
                        let filtered = filter.push(&delta);
                        if !filtered.content.is_empty() {
                            full_text.push_str(&filtered.content);
                            if client_alive {
                                client_alive = write_sse_event(
                                    stream,
                                    "response.output_text.delta",
                                    &json!({
                                        "type": "response.output_text.delta",
                                        "item_id": msg_id,
                                        "output_index": 0,
                                        "content_index": 0,
                                        "delta": filtered.content,
                                    }),
                                )?;
                            }
                        }
                    }
                    WorkerEvent::Done { result, kv_len } => {
                        state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                        done_result = Some(result);
                        break;
                    }
                }
            }
            let result = match done_result {
                Some(Ok(done)) => {
                    state.meta.record_completion(&done);
                    done
                }
                Some(Err((_, _, message))) => {
                    let _ = write_sse_event(
                        stream,
                        "error",
                        &json!({"type": "error", "message": message}),
                    );
                    return Ok(());
                }
                None => {
                    let _ = write_sse_event(
                        stream,
                        "error",
                        &json!({"type": "error", "message": "Inference worker exited unexpectedly"}),
                    );
                    return Ok(());
                }
            };
            let tail = filter.flush();
            if !tail.content.is_empty() {
                full_text.push_str(&tail.content);
                if client_alive {
                    client_alive = write_sse_event(
                        stream,
                        "response.output_text.delta",
                        &json!({
                            "type": "response.output_text.delta",
                            "item_id": msg_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": tail.content,
                        }),
                    )?;
                }
            }
            let parsed = parse_assistant_output(
                &result.raw_completion,
                result.expect_think_open,
                &request_tag,
            );
            let final_obj = build_openai_response_object(
                &resp_id,
                &msg_id,
                created_at,
                &model_label,
                &parsed,
                &result,
            );
            if client_alive {
                client_alive = write_sse_event(
                    stream,
                    "response.output_text.done",
                    &json!({
                        "type": "response.output_text.done",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "text": parsed.content.clone().unwrap_or(full_text),
                    }),
                )?;
            }
            if client_alive {
                let _ = write_sse_event(
                    stream,
                    "response.completed",
                    &json!({"type": "response.completed", "response": final_obj}),
                );
            }
            return Ok(());
        }
        let mut done_result = None;
        while let Ok(event) = event_rx.recv() {
            if let WorkerEvent::Done { result, kv_len } = event {
                state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                done_result = Some(result);
                break;
            }
        }
        let result = match done_result {
            Some(Ok(done)) => {
                state.meta.record_completion(&done);
                done
            }
            Some(Err((code, status, message))) => {
                return write_openai_error(stream, code, status, &message, "invalid_request_error");
            }
            None => {
                return write_openai_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "Inference worker exited unexpectedly",
                    "server_error",
                );
            }
        };
        let parsed = parse_assistant_output(
            &result.raw_completion,
            result.expect_think_open,
            &request_tag,
        );
        let response = build_openai_response_object(
            &resp_id,
            &msg_id,
            created_at,
            &model_label,
            &parsed,
            &result,
        );
        return write_json_response(stream, 200, "OK", &response);
    }

    if request.method == "GET" && request.path == "/v1/models" {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if state.job_tx.send(WorkerJob::ListModels { reply_tx }).is_ok() {
            if let Ok(payload) = reply_rx.recv_timeout(Duration::from_secs(5)) {
                return write_json_response(stream, 200, "OK", &payload);
            }
        }
        let payload = json!({
            "object": "list",
            "data": [{
                "id": state.meta.model_id,
                "object": "model",
                "created": created_at,
                "owned_by": "swage",
            }]
        });
        return write_json_response(stream, 200, "OK", &payload);
    }

    if request.method == "GET" && request.path.starts_with("/v1/models/") {
        let requested_id = percent_decode(&request.path["/v1/models/".len()..]);
        if let Some(payload) = find_listed_model(state, &requested_id) {
            return write_json_response(stream, 200, "OK", &payload);
        }
        return write_openai_error(
            stream,
            404,
            "Not Found",
            &format!("The model `{requested_id}` does not exist"),
            "invalid_request_error",
        );
    }

    if request.method == "POST" && request.path == "/v1/completions" {
        let completion_request: TextCompletionRequest = match serde_json::from_slice(&request.body) {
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
        if completion_request.prompt.is_empty() {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "prompt must be a non-empty string",
                "invalid_request_error",
            );
        }
        if let Err(error) = parse_response_format(completion_request.response_format.as_ref()) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                &error.to_string(),
                "invalid_request_error",
            );
        }
        if let Err(message) = validate_requested_model(state, completion_request.model.as_deref()) {
            return write_openai_error(stream, 404, "Not Found", &message, "invalid_request_error");
        }
        if let Err(message) = validate_request_sampling(
            completion_request.temperature,
            completion_request.top_k,
            completion_request.top_p,
            completion_request.min_p,
            completion_request.repetition_penalty,
            completion_request.presence_penalty,
            completion_request.frequency_penalty,
        ) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                &message,
                "invalid_request_error",
            );
        }
        let requested_n = completion_request.n.unwrap_or(1);
        if !(1..=16).contains(&requested_n) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "n must be between 1 and 16",
                "invalid_request_error",
            );
        }
        if completion_request.stream.unwrap_or(false) && requested_n > 1 {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "stream=true does not support n > 1 yet; set stream=false or n=1",
                "invalid_request_error",
            );
        }
        if completion_request.logprobs.unwrap_or(0) > 20 {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "logprobs must be between 0 and 20",
                "invalid_request_error",
            );
        }
        if !try_acquire_queue_slot(&state.meta.queued_requests, state.max_queue) {
            return write_openai_error(
                stream,
                503,
                "Service Unavailable",
                "Server request queue is full; try again shortly",
                "server_error",
            );
        }
        let sequence = counter.fetch_add(1, Ordering::Relaxed);
        let request_tag = format!("{sequence}");
        let completion_id = format!("cmpl-swage-{sequence}");
        let model_label = completion_request
            .model
            .clone()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| state.meta.model_id.clone());
        let is_streaming = completion_request.stream.unwrap_or(false);
        let include_usage = completion_request
            .stream_options
            .as_ref()
            .map(|options| options.include_usage)
            .unwrap_or(false);

        let extra_template = if requested_n > 1 {
            Some(completion_request.clone())
        } else {
            None
        };
        let (event_tx, event_rx) = mpsc::sync_channel::<WorkerEvent>(64);
        if state
            .job_tx
            .send(WorkerJob::Text {
                request: completion_request,
                request_tag,
                event_tx,
            })
            .is_err()
        {
            state.meta.queued_requests.fetch_sub(1, Ordering::AcqRel);
            return write_openai_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker stopped",
                "server_error",
            );
        }

        if is_streaming {
            write_sse_headers(stream)?;
            let mut client_alive = true;
            let mut done_result = None;
            while let Ok(event) = event_rx.recv() {
                match event {
                    WorkerEvent::Started { .. } => {}
                    WorkerEvent::Delta(delta) => {
                        if client_alive && !delta.is_empty() {
                            let chunk = json!({
                                "id": completion_id,
                                "object": "text_completion",
                                "created": created_at,
                                "model": model_label,
                                "choices": [{
                                    "index": 0,
                                    "text": delta,
                                    "logprobs": null,
                                    "finish_reason": null,
                                }]
                            });
                            client_alive = write_sse_data(stream, &chunk)?;
                        }
                    }
                    WorkerEvent::Done { result, kv_len } => {
                        state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                        done_result = Some(result);
                        break;
                    }
                }
            }
            let result = match done_result {
                Some(Ok(done)) => {
                    state.meta.record_completion(&done);
                    done
                }
                Some(Err((_, _, message))) => {
                    let error_payload = json!({
                        "error": {"message": message, "type": "server_error"}
                    });
                    let _ = write_sse_data(stream, &error_payload);
                    let _ = write_sse_done(stream);
                    return Ok(());
                }
                None => {
                    let error_payload = json!({
                        "error": {"message": "Inference worker exited unexpectedly", "type": "server_error"}
                    });
                    let _ = write_sse_data(stream, &error_payload);
                    let _ = write_sse_done(stream);
                    return Ok(());
                }
            };
            let finish_reason = map_finish_reason(&result.stop_reason, false);
            if client_alive {
                let done_chunk = json!({
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created_at,
                    "model": model_label,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "logprobs": null,
                        "finish_reason": finish_reason,
                    }]
                });
                client_alive = write_sse_data(stream, &done_chunk)?;
            }
            if client_alive && include_usage {
                let usage_chunk = json!({
                    "id": completion_id,
                    "object": "text_completion",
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
                "[serve] POST /v1/completions stream=true prompt={} cached={} gen={} tps={tokens_per_second:.1} finish={finish_reason}",
                result.prompt_tokens, result.cached_tokens, result.completion_tokens,
            );
            return Ok(());
        }

        let mut done_result = None;
        while let Ok(event) = event_rx.recv() {
            if let WorkerEvent::Done { result, kv_len } = event {
                state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                done_result = Some(result);
                break;
            }
        }
        let result = match done_result {
            Some(Ok(done)) => {
                state.meta.record_completion(&done);
                done
            }
            Some(Err((status_code, status_text, message))) => {
                return write_openai_error(
                    stream,
                    status_code,
                    status_text,
                    &message,
                    "invalid_request_error",
                );
            }
            None => {
                return write_openai_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "Inference worker exited unexpectedly",
                    "server_error",
                );
            }
        };
        let finish_reason = map_finish_reason(&result.stop_reason, false);
        let text_logprobs = if result.logprobs.is_empty() {
            Value::Null
        } else {
            let mut tokens = Vec::with_capacity(result.logprobs.len());
            let mut token_logprobs = Vec::with_capacity(result.logprobs.len());
            let mut top_logprobs_out = Vec::with_capacity(result.logprobs.len());
            let mut text_offsets = Vec::with_capacity(result.logprobs.len());
            let mut running_offset = 0usize;
            for item in &result.logprobs {
                let token_str = item.get("token").and_then(Value::as_str).unwrap_or("");
                tokens.push(json!(token_str));
                token_logprobs.push(item.get("logprob").cloned().unwrap_or(Value::Null));
                let mut top_map = serde_json::Map::new();
                if let Some(list) = item.get("top_logprobs").and_then(Value::as_array) {
                    for candidate in list {
                        if let Some(cand_tok) = candidate.get("token").and_then(Value::as_str) {
                            top_map.insert(
                                cand_tok.to_string(),
                                candidate.get("logprob").cloned().unwrap_or(Value::Null),
                            );
                        }
                    }
                }
                top_logprobs_out.push(Value::Object(top_map));
                text_offsets.push(json!(running_offset));
                running_offset += token_str.len();
            }
            json!({
                "tokens": tokens,
                "token_logprobs": token_logprobs,
                "top_logprobs": top_logprobs_out,
                "text_offset": text_offsets,
            })
        };
        let mut choices = vec![json!({
            "index": 0,
            "text": result.raw_completion,
            "logprobs": text_logprobs,
            "finish_reason": finish_reason,
        })];
        let mut total_completion_tokens = result.completion_tokens;
        if let Some(base_request) = extra_template {
            let base_seed = base_request.seed.unwrap_or(0);
            for extra_index in 1..requested_n {
                if !try_acquire_queue_slot(&state.meta.queued_requests, state.max_queue) {
                    break;
                }
                let mut extra_request = base_request.clone();
                extra_request.n = Some(1);
                extra_request.stream = Some(false);
                if base_request.seed.is_some() {
                    extra_request.seed = Some(base_seed.wrapping_add(extra_index as u64));
                }
                let extra_seq = counter.fetch_add(1, Ordering::Relaxed);
                let (extra_tx, extra_rx) = mpsc::sync_channel::<WorkerEvent>(16);
                if state
                    .job_tx
                    .send(WorkerJob::Text {
                        request: extra_request,
                        request_tag: format!("{extra_seq}"),
                        event_tx: extra_tx,
                    })
                    .is_err()
                {
                    state.meta.queued_requests.fetch_sub(1, Ordering::AcqRel);
                    break;
                }
                while let Ok(event) = extra_rx.recv() {
                    if let WorkerEvent::Done { result: extra_res, kv_len } = event {
                        state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                        if let Ok(done) = extra_res {
                            state.meta.record_completion(&done);
                            total_completion_tokens += done.completion_tokens;
                            let extra_finish = map_finish_reason(&done.stop_reason, false);
                            choices.push(json!({
                                "index": extra_index,
                                "text": done.raw_completion,
                                "logprobs": Value::Null,
                                "finish_reason": extra_finish,
                            }));
                        }
                        break;
                    }
                }
            }
        }
        let response = json!({
            "id": completion_id,
            "object": "text_completion",
            "created": created_at,
            "model": model_label,
            "choices": choices,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": result.prompt_tokens + total_completion_tokens,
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
            "[serve] POST /v1/completions stream=false prompt={} cached={} gen={} tps={tokens_per_second:.1} finish={finish_reason}",
            result.prompt_tokens, result.cached_tokens, result.completion_tokens,
        );
        return write_json_response(stream, 200, "OK", &response);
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
        if let Err(error) = parse_response_format(completion_request.response_format.as_ref()) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                &error.to_string(),
                "invalid_request_error",
            );
        }
        if let Err(message) = validate_requested_model(state, completion_request.model.as_deref()) {
            return write_openai_error(stream, 404, "Not Found", &message, "invalid_request_error");
        }
        if let Err(message) = validate_request_sampling(
            completion_request.temperature,
            completion_request.top_k,
            completion_request.top_p,
            completion_request.min_p,
            completion_request.repetition_penalty,
            completion_request.presence_penalty,
            completion_request.frequency_penalty,
        ) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                &message,
                "invalid_request_error",
            );
        }
        let requested_n = completion_request.n.unwrap_or(1);
        if !(1..=16).contains(&requested_n) {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "n must be between 1 and 16",
                "invalid_request_error",
            );
        }
        if completion_request.stream.unwrap_or(false) && requested_n > 1 {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "stream=true does not support n > 1 yet; set stream=false or n=1",
                "invalid_request_error",
            );
        }
        if completion_request.top_logprobs.unwrap_or(0) > 20 {
            return write_openai_error(
                stream,
                400,
                "Bad Request",
                "top_logprobs must be between 0 and 20",
                "invalid_request_error",
            );
        }
        if !try_acquire_queue_slot(&state.meta.queued_requests, state.max_queue) {
            return write_openai_error(
                stream,
                503,
                "Service Unavailable",
                "Server request queue is full; try again shortly",
                "server_error",
            );
        }

        let sequence = counter.fetch_add(1, Ordering::Relaxed);
        let request_tag = format!("{sequence}");
        let completion_id = format!("chatcmpl-swage-{sequence}");
        let model_label = completion_request
            .model
            .clone()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| state.meta.model_id.clone());
        let is_streaming = completion_request.stream.unwrap_or(false);
        let include_usage = completion_request
            .stream_options
            .as_ref()
            .map(|options| options.include_usage)
            .unwrap_or(false);

        let extra_template = if requested_n > 1 {
            Some(completion_request.clone())
        } else {
            None
        };
        let (event_tx, event_rx) = mpsc::sync_channel::<WorkerEvent>(64);
        if state
            .job_tx
            .send(WorkerJob::Chat {
                request: completion_request,
                request_tag: request_tag.clone(),
                event_tx,
            })
            .is_err()
        {
            state.meta.queued_requests.fetch_sub(1, Ordering::AcqRel);
            return write_openai_error(
                stream,
                500,
                "Internal Server Error",
                "Inference worker stopped",
                "server_error",
            );
        }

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
            let mut client_alive = write_sse_data(stream, &role_chunk)?;
            let mut filter = SseChunkFilter::new(false);
            let mut done_result = None;
            while let Ok(event) = event_rx.recv() {
                match event {
                    WorkerEvent::Started { expect_think_open } => {
                        filter = SseChunkFilter::new(expect_think_open);
                    }
                    WorkerEvent::Delta(delta) => {
                        if !client_alive {
                            continue;
                        }
                        let filtered = filter.push(&delta);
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
                    }
                    WorkerEvent::Done { result, kv_len } => {
                        state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                        done_result = Some(result);
                        break;
                    }
                }
            }
            let result = match done_result {
                Some(Ok(done)) => {
                    state.meta.record_completion(&done);
                    done
                }
                Some(Err((_, _, message))) => {
                    let error_payload = json!({
                        "error": {"message": message, "type": "server_error"}
                    });
                    let _ = write_sse_data(stream, &error_payload);
                    let _ = write_sse_done(stream);
                    return Ok(());
                }
                None => {
                    let error_payload = json!({
                        "error": {"message": "Inference worker exited unexpectedly", "type": "server_error"}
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

        let mut done_result = None;
        while let Ok(event) = event_rx.recv() {
            if let WorkerEvent::Done { result, kv_len } = event {
                state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                done_result = Some(result);
                break;
            }
        }
        let result = match done_result {
            Some(Ok(done)) => {
                state.meta.record_completion(&done);
                done
            }
            Some(Err((status_code, status_text, message))) => {
                return write_openai_error(
                    stream,
                    status_code,
                    status_text,
                    &message,
                    "invalid_request_error",
                );
            }
            None => {
                return write_openai_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "Inference worker exited unexpectedly",
                    "server_error",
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

        let choice_logprobs = if result.logprobs.is_empty() {
            Value::Null
        } else {
            json!({ "content": result.logprobs })
        };
        let mut choices = vec![json!({
            "index": 0,
            "message": Value::Object(message),
            "logprobs": choice_logprobs,
            "finish_reason": finish_reason,
        })];
        let mut total_completion_tokens = result.completion_tokens;
        if let Some(base_request) = extra_template {
            let base_seed = base_request.seed.unwrap_or(0);
            for extra_index in 1..requested_n {
                if !try_acquire_queue_slot(&state.meta.queued_requests, state.max_queue) {
                    break;
                }
                let mut extra_request = base_request.clone();
                extra_request.n = Some(1);
                extra_request.stream = Some(false);
                if base_request.seed.is_some() {
                    extra_request.seed = Some(base_seed.wrapping_add(extra_index as u64));
                }
                let extra_seq = counter.fetch_add(1, Ordering::Relaxed);
                let extra_tag = format!("{extra_seq}");
                let (extra_tx, extra_rx) = mpsc::sync_channel::<WorkerEvent>(16);
                if state
                    .job_tx
                    .send(WorkerJob::Chat {
                        request: extra_request,
                        request_tag: extra_tag.clone(),
                        event_tx: extra_tx,
                    })
                    .is_err()
                {
                    state.meta.queued_requests.fetch_sub(1, Ordering::AcqRel);
                    break;
                }
                while let Ok(event) = extra_rx.recv() {
                    if let WorkerEvent::Done { result: extra_res, kv_len } = event {
                        state.meta.kv_len.store(kv_len, Ordering::Relaxed);
                        if let Ok(done) = extra_res {
                            state.meta.record_completion(&done);
                            total_completion_tokens += done.completion_tokens;
                            let extra_parsed = parse_assistant_output(
                                &done.raw_completion,
                                done.expect_think_open,
                                &extra_tag,
                            );
                            let extra_finish = map_finish_reason(
                                &done.stop_reason,
                                !extra_parsed.tool_calls.is_empty(),
                            );
                            let mut extra_msg = serde_json::Map::new();
                            extra_msg.insert("role".to_string(), json!("assistant"));
                            extra_msg.insert(
                                "content".to_string(),
                                extra_parsed.content.map(|text| json!(text)).unwrap_or(Value::Null),
                            );
                            if let Some(reasoning) = extra_parsed.reasoning_content {
                                extra_msg.insert("reasoning_content".to_string(), json!(reasoning));
                            }
                            if !extra_parsed.tool_calls.is_empty() {
                                extra_msg.insert(
                                    "tool_calls".to_string(),
                                    Value::Array(
                                        extra_parsed
                                            .tool_calls
                                            .iter()
                                            .map(|call| call.to_openai_value())
                                            .collect(),
                                    ),
                                );
                            }
                            let extra_lp = if done.logprobs.is_empty() {
                                Value::Null
                            } else {
                                json!({ "content": done.logprobs })
                            };
                            choices.push(json!({
                                "index": extra_index,
                                "message": Value::Object(extra_msg),
                                "logprobs": extra_lp,
                                "finish_reason": extra_finish,
                            }));
                        }
                        break;
                    }
                }
            }
        }

        let response = json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": created_at,
            "model": model_label,
            "choices": choices,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": result.prompt_tokens + total_completion_tokens,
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

fn is_client_disconnect_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|io_err| {
            matches!(
                io_err.kind(),
                std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::UnexpectedEof
            )
        })
    })
}

#[cfg(test)]
pub fn serve_listener<B: ServeBackend + Send + 'static>(
    listener: TcpListener,
    backend: B,
    api_key: Option<&str>,
    max_queue: usize,
    max_requests: Option<usize>,
) -> Result<()> {
    serve_listener_with_factory(
        listener,
        move || Ok(backend),
        api_key,
        max_queue,
        max_requests,
        None,
    )
}

#[cfg(test)]
pub fn serve_listener_with_factory<B, F>(
    listener: TcpListener,
    factory: F,
    api_key: Option<&str>,
    max_queue: usize,
    max_requests: Option<usize>,
    on_ready: Option<Box<dyn FnOnce(&Value) + Send>>,
) -> Result<()>
where
    B: ServeBackend,
    F: FnOnce() -> Result<B> + Send + 'static,
{
    serve_listener_with_options(
        listener,
        factory,
        api_key,
        max_queue,
        max_requests,
        ServeOptions::default(),
        on_ready,
    )
}

pub fn serve_listener_with_options<B, F>(
    listener: TcpListener,
    factory: F,
    api_key: Option<&str>,
    max_queue: usize,
    max_requests: Option<usize>,
    options: ServeOptions,
    on_ready: Option<Box<dyn FnOnce(&Value) + Send>>,
) -> Result<()>
where
    B: ServeBackend,
    F: FnOnce() -> Result<B> + Send + 'static,
{
    let (job_tx, job_rx) = mpsc::channel::<WorkerJob>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<Arc<ServerMeta>>>(1);
    let gpu_worker = thread::spawn(move || {
        let mut backend = match factory() {
            Ok(loaded) => loaded,
            Err(error) => {
                let _ = ready_tx.send(Err(error));
                return;
            }
        };
        let meta = Arc::new(ServerMeta::from_backend(&backend));
        if ready_tx.send(Ok(Arc::clone(&meta))).is_err() {
            return;
        }
        let mut shutdown_pending = false;
        while !shutdown_pending {
            let first_job = match job_rx.recv_timeout(Duration::from_secs(1)) {
                Ok(job) => job,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    backend.on_idle_tick();
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let first_item = match first_job {
                WorkerJob::Shutdown => break,
                WorkerJob::ListModels { reply_tx } => {
                    let _ = reply_tx.send(backend.list_models_json(unix_timestamp_seconds()));
                    continue;
                }
                WorkerJob::Tokenize {
                    text,
                    add_special_tokens,
                    reply_tx,
                } => {
                    let _ = reply_tx.send(backend.tokenize_text(&text, add_special_tokens));
                    continue;
                }
                WorkerJob::Detokenize {
                    tokens,
                    skip_special_tokens,
                    reply_tx,
                } => {
                    let _ = reply_tx.send(backend.detokenize_ids(&tokens, skip_special_tokens));
                    continue;
                }
                WorkerJob::Embed { text, reply_tx } => {
                    let _ = reply_tx.send(backend.hidden_embeddings(&text));
                    continue;
                }
                WorkerJob::Chat {
                    request,
                    request_tag,
                    event_tx,
                } => BatchRequest::Chat {
                    request,
                    request_tag,
                    event_tx,
                },
                WorkerJob::Text {
                    request,
                    request_tag,
                    event_tx,
                } => BatchRequest::Text {
                    request,
                    request_tag,
                    event_tx,
                },
            };
            let max_batch = backend.max_batch_size().max(1);
            let mut pending_batch = Vec::with_capacity(max_batch);
            pending_batch.push(first_item);
            if max_batch > 1 {
                while pending_batch.len() < max_batch {
                    match job_rx.try_recv() {
                        Ok(WorkerJob::Shutdown) => {
                            shutdown_pending = true;
                            break;
                        }
                        Ok(WorkerJob::ListModels { reply_tx }) => {
                            let _ = reply_tx.send(backend.list_models_json(unix_timestamp_seconds()));
                            continue;
                        }
                        Ok(WorkerJob::Tokenize {
                            text,
                            add_special_tokens,
                            reply_tx,
                        }) => {
                            let _ = reply_tx.send(backend.tokenize_text(&text, add_special_tokens));
                            continue;
                        }
                        Ok(WorkerJob::Detokenize {
                            tokens,
                            skip_special_tokens,
                            reply_tx,
                        }) => {
                            let _ = reply_tx.send(backend.detokenize_ids(&tokens, skip_special_tokens));
                            continue;
                        }
                        Ok(WorkerJob::Embed { text, reply_tx }) => {
                            let _ = reply_tx.send(backend.hidden_embeddings(&text));
                            continue;
                        }
                        Ok(WorkerJob::Chat {
                            request,
                            request_tag,
                            event_tx,
                        }) => pending_batch.push(BatchRequest::Chat {
                            request,
                            request_tag,
                            event_tx,
                        }),
                        Ok(WorkerJob::Text {
                            request,
                            request_tag,
                            event_tx,
                        }) => pending_batch.push(BatchRequest::Text {
                            request,
                            request_tag,
                            event_tx,
                        }),
                        Err(_) => break,
                    }
                }
                let wait_ms = backend.batch_wait_ms();
                if !shutdown_pending && pending_batch.len() < max_batch && wait_ms > 0 {
                    let deadline =
                        std::time::Instant::now() + Duration::from_millis(wait_ms);
                    while pending_batch.len() < max_batch {
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            break;
                        }
                        match job_rx.recv_timeout(deadline - now) {
                            Ok(WorkerJob::Shutdown) => {
                                shutdown_pending = true;
                                break;
                            }
                            Ok(WorkerJob::ListModels { reply_tx }) => {
                                let _ = reply_tx.send(backend.list_models_json(unix_timestamp_seconds()));
                                continue;
                            }
                            Ok(WorkerJob::Tokenize {
                                text,
                                add_special_tokens,
                                reply_tx,
                            }) => {
                                let _ = reply_tx.send(backend.tokenize_text(&text, add_special_tokens));
                                continue;
                            }
                            Ok(WorkerJob::Detokenize {
                                tokens,
                                skip_special_tokens,
                                reply_tx,
                            }) => {
                                let _ = reply_tx.send(backend.detokenize_ids(&tokens, skip_special_tokens));
                                continue;
                            }
                            Ok(WorkerJob::Embed { text, reply_tx }) => {
                                let _ = reply_tx.send(backend.hidden_embeddings(&text));
                                continue;
                            }
                            Ok(WorkerJob::Chat {
                                request,
                                request_tag,
                                event_tx,
                            }) => pending_batch.push(BatchRequest::Chat {
                                request,
                                request_tag,
                                event_tx,
                            }),
                            Ok(WorkerJob::Text {
                                request,
                                request_tag,
                                event_tx,
                            }) => pending_batch.push(BatchRequest::Text {
                                request,
                                request_tag,
                                event_tx,
                            }),
                            Err(mpsc::RecvTimeoutError::Timeout) => break,
                            Err(mpsc::RecvTimeoutError::Disconnected) => {
                                shutdown_pending = true;
                                break;
                            }
                        }
                    }
                }
            }

            let count = pending_batch.len();
            meta.queued_requests.fetch_sub(count, Ordering::AcqRel);
            meta.active_requests.fetch_add(count, Ordering::AcqRel);
            let _active_guard = AtomicDecrementGuard::new_count(&meta.active_requests, count);
            if count == 1 {
                let single = pending_batch.pop().unwrap();
                match single {
                    BatchRequest::Chat {
                        request,
                        request_tag,
                        event_tx,
                    } => {
                        let expect_think_open = backend.expects_open_think(&request);
                        let _ = event_tx.send(WorkerEvent::Started { expect_think_open });
                        let result = backend.complete(&request, &request_tag, &mut |delta| {
                            Ok(event_tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                        });
                        let kv_len = backend.kv_len();
                        let _ = event_tx.send(WorkerEvent::Done { result, kv_len });
                    }
                    BatchRequest::Text {
                        request,
                        request_tag,
                        event_tx,
                    } => {
                        let _ = event_tx.send(WorkerEvent::Started {
                            expect_think_open: false,
                        });
                        let result =
                            backend.complete_text(&request, &request_tag, &mut |delta| {
                                Ok(event_tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                            });
                        let kv_len = backend.kv_len();
                        let _ = event_tx.send(WorkerEvent::Done { result, kv_len });
                    }
                }
            } else {
                backend.complete_batch(pending_batch);
            }
            meta.sync_from_backend(&backend);
        }
    });

    let meta = ready_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("Inference worker terminated during startup"))??;
    if let Some(callback) = on_ready {
        callback(&meta.health_json());
    }

    let state = Arc::new(SharedServeState {
        job_tx,
        meta,
        api_key: api_key.map(String::from),
        max_queue: max_queue.max(1),
        ui_enabled: options.ui_enabled,
        runs_dir: options.runs_dir,
        created_at: unix_timestamp_seconds(),
        counter: AtomicU64::new(1),
    });
    let mut handled = 0usize;
    let mut workers = Vec::new();
    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(connection) => connection,
            Err(error) => {
                eprintln!("[serve] accept error: {error}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let shared = Arc::clone(&state);
        let worker = thread::spawn(move || {
            let parsed = match read_http_request(&mut stream) {
                Ok(Some(request)) => request,
                Ok(None) => return,
                Err(error) => {
                    let _ = write_openai_error(
                        &mut stream,
                        error.status_code,
                        error.status_text,
                        &error.message,
                        "invalid_request_error",
                    );
                    return;
                }
            };
            if let Err(error) = handle_request(&mut stream, &parsed, &shared) {
                if !is_client_disconnect_error(&error) {
                    eprintln!("[serve] request error: {error}");
                }
            }
            let _ = stream.flush();
        });
        if max_requests.is_some() {
            workers.push(worker);
        }
        handled += 1;
        if let Some(limit) = max_requests {
            if handled >= limit {
                break;
            }
        }
    }
    for worker in workers {
        let _ = worker.join();
    }
    let _ = state.job_tx.send(WorkerJob::Shutdown);
    let _ = gpu_worker.join();
    Ok(())
}

enum ServeModel {
    Unloaded,
    Qwen35 {
        model: Qwen35Model,
        config: Box<crate::config::Qwen35Config>,
        use_mtp: bool,
        draft_tokens: usize,
    },
    Decoder {
        decoder: Decoder,
        drafter: Option<Box<dyn Drafter>>,
        draft_tokens: usize,
    },
}

fn resolve_prefix_cache_budget_bytes(ram_mb: usize) -> usize {
    let requested = ram_mb.saturating_mul(1024 * 1024);
    if requested == 0 {
        return 0;
    }
    if let Some((avail_bytes, _)) = crate::ffi::system_memory_bytes() {
        let quarter = (avail_bytes / 4) as usize;
        return requested.min(quarter);
    }
    requested
}

#[derive(Clone)]
struct PrefixCacheEntry {
    tokens: Vec<i32>,
    bytes: Vec<u8>,
    kv_len: usize,
    mtp_kv_len: usize,
    has_mtp: bool,
    last_used: u64,
}

struct PrefixCachePool {
    max_slots: usize,
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    hits: u64,
    saves: u64,
    entries: Vec<PrefixCacheEntry>,
    adapter_buckets: std::collections::BTreeMap<String, Vec<PrefixCacheEntry>>,
    disk_cache: Option<phase6::DiskPrefixCache>,
    adapter_tag: String,
}

impl PrefixCachePool {
    fn new(max_slots: usize, max_bytes: usize) -> Self {
        Self {
            max_slots,
            max_bytes,
            used_bytes: 0,
            clock: 0,
            hits: 0,
            saves: 0,
            entries: Vec::new(),
            adapter_buckets: std::collections::BTreeMap::new(),
            disk_cache: None,
            adapter_tag: "base".to_string(),
        }
    }

    fn switch_adapter_tag(&mut self, new_tag: &str) {
        if self.adapter_tag == new_tag {
            return;
        }
        let previous = std::mem::take(&mut self.entries);
        if !previous.is_empty() {
            self.adapter_buckets.insert(self.adapter_tag.clone(), previous);
        }
        self.adapter_tag = new_tag.to_string();
        self.entries = self.adapter_buckets.remove(new_tag).unwrap_or_default();
        self.used_bytes = self.entries.iter().map(|entry| entry.bytes.len()).sum();
    }

    fn clear_all(&mut self) {
        self.entries.clear();
        self.adapter_buckets.clear();
        self.used_bytes = 0;
    }

    fn with_disk_cache(mut self, disk_cache: Option<phase6::DiskPrefixCache>, adapter_tag: String) -> Self {
        self.disk_cache = disk_cache;
        self.adapter_tag = adapter_tag;
        self
    }

    fn enabled(&self) -> bool {
        self.max_slots > 0 && self.max_bytes > 0
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn insert_or_update(&mut self, mut entry: PrefixCacheEntry) {
        if !self.enabled() || entry.kv_len == 0 || entry.bytes.len() > self.max_bytes {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|existing| existing.tokens == entry.tokens)
        {
            if entry.has_mtp || !self.entries[pos].has_mtp {
                let removed = self.entries.swap_remove(pos);
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes.len());
            } else {
                self.entries[pos].last_used = self.tick();
                return;
            }
        }
        while self.entries.len() >= self.max_slots
            || self.used_bytes.saturating_add(entry.bytes.len()) > self.max_bytes
        {
            let Some((oldest_index, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, item)| item.last_used)
            else {
                break;
            };
            let evicted = self.entries.swap_remove(oldest_index);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.bytes.len());
        }
        if self.entries.len() < self.max_slots
            && self.used_bytes.saturating_add(entry.bytes.len()) <= self.max_bytes
        {
            if let Some(ref disk) = self.disk_cache {
                let _ = disk.save(
                    &self.adapter_tag,
                    &entry.tokens,
                    &entry.bytes,
                    entry.kv_len,
                    entry.mtp_kv_len,
                );
            }
            entry.last_used = self.tick();
            self.used_bytes = self.used_bytes.saturating_add(entry.bytes.len());
            self.entries.push(entry);
            self.saves = self.saves.saturating_add(1);
        }
    }

    fn find_best_exact_prefix(
        &mut self,
        prompt_ids: &[i32],
        require_mtp: bool,
    ) -> Option<PrefixCacheEntry> {
        let mut best: Option<(usize, usize)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            if require_mtp && !entry.has_mtp {
                continue;
            }
            let len = entry.tokens.len();
            if len == 0 || len >= prompt_ids.len() || len != entry.kv_len {
                continue;
            }
            if prompt_ids[..len] == entry.tokens[..]
                && best.is_none_or(|(_, best_len)| len > best_len)
            {
                best = Some((index, len));
            }
        }
        let (hit_index, _) = match best {
            Some(found) => found,
            None => {
                if let Some(ref disk) = self.disk_cache {
                    if let Ok(Some((loaded, _))) =
                        disk.load_best_prefix(&self.adapter_tag, prompt_ids, true)
                    {
                        if !require_mtp || loaded.aux_len > 0 {
                            let entry = PrefixCacheEntry {
                                tokens: loaded.tokens,
                                bytes: loaded.snapshot,
                                kv_len: loaded.kv_len,
                                mtp_kv_len: loaded.aux_len,
                                has_mtp: loaded.aux_len > 0,
                                last_used: self.tick(),
                            };
                            self.hits = self.hits.saturating_add(1);
                            return Some(entry);
                        }
                    }
                }
                return None;
            }
        };
        let now = self.tick();
        self.entries[hit_index].last_used = now;
        self.hits = self.hits.saturating_add(1);
        Some(self.entries[hit_index].clone())
    }

    fn find_best_common_prefix(
        &mut self,
        prompt_ids: &[i32],
    ) -> Option<(PrefixCacheEntry, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            let max_len = entry.kv_len.min(entry.tokens.len());
            let common = longest_common_prefix(&entry.tokens[..max_len], prompt_ids);
            if common == 0 || common >= prompt_ids.len() {
                continue;
            }
            if best.is_none_or(|(_, best_len)| common > best_len) {
                best = Some((index, common));
            }
        }
        let (hit_index, common) = match best {
            Some(found) => found,
            None => {
                if let Some(ref disk) = self.disk_cache {
                    if let Ok(Some((loaded, common))) =
                        disk.load_best_prefix(&self.adapter_tag, prompt_ids, false)
                    {
                        let entry = PrefixCacheEntry {
                            tokens: loaded.tokens,
                            bytes: loaded.snapshot,
                            kv_len: loaded.kv_len,
                            mtp_kv_len: loaded.aux_len,
                            has_mtp: loaded.aux_len > 0,
                            last_used: self.tick(),
                        };
                        self.hits = self.hits.saturating_add(1);
                        return Some((entry, common));
                    }
                }
                return None;
            }
        };
        let now = self.tick();
        self.entries[hit_index].last_used = now;
        self.hits = self.hits.saturating_add(1);
        Some((self.entries[hit_index].clone(), common))
    }
}

/// Block-level GPU Radix prefix page allocator for zero-copy VRAM prefix reuse on `Decoder`.
pub(crate) struct GpuRadixPageAllocator {
    max_pages: usize,
    page_size: usize,
    clock: u64,
    pub hits: u64,
    /// Maps `(parent_page_or_usize_max, block_tokens)` -> physical page id.
    block_map: std::collections::HashMap<(usize, Vec<i32>), usize>,
    page_key: Vec<Option<(usize, Vec<i32>)>>,
    page_children: Vec<usize>,
    page_last_used: Vec<u64>,
    page_allocated: Vec<bool>,
}

impl GpuRadixPageAllocator {
    pub fn reset(&mut self) {
        self.block_map.clear();
        self.page_key.fill(None);
        self.page_children.fill(0);
        self.page_last_used.fill(0);
        self.page_allocated.fill(false);
        self.clock = 0;
    }

    pub fn new(max_pages: usize, page_size: usize) -> Self {
        Self {
            max_pages,
            page_size,
            clock: 0,
            hits: 0,
            block_map: std::collections::HashMap::new(),
            page_key: vec![None; max_pages],
            page_children: vec![0; max_pages],
            page_last_used: vec![0; max_pages],
            page_allocated: vec![false; max_pages],
        }
    }

    pub fn used_pages(&self) -> usize {
        self.page_allocated.iter().filter(|flag| **flag).count()
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// Walks full `page_size`-token blocks from the root and returns reused physical pages + cached tokens.
    pub fn match_prefix(&mut self, tokens: &[i32]) -> (Vec<i32>, usize) {
        let mut matched = Vec::new();
        let mut parent = usize::MAX;
        let max_full_blocks = tokens.len().saturating_sub(1) / self.page_size;
        let now = self.tick();
        for block_index in 0..max_full_blocks {
            let start = block_index * self.page_size;
            let key = (parent, tokens[start..start + self.page_size].to_vec());
            let Some(&phys_page) = self.block_map.get(&key) else {
                break;
            };
            self.page_last_used[phys_page] = now;
            matched.push(phys_page as i32);
            parent = phys_page;
        }
        let cached_tokens = matched.len() * self.page_size;
        if cached_tokens > 0 {
            self.hits = self.hits.saturating_add(1);
        }
        (matched, cached_tokens)
    }

    fn alloc_one(&mut self, pinned: &[i32]) -> Result<usize> {
        let now = self.tick();
        if let Some(free_page) = self.page_allocated.iter().position(|flag| !*flag) {
            self.page_allocated[free_page] = true;
            self.page_last_used[free_page] = now;
            return Ok(free_page);
        }
        let mut victim: Option<(u64, usize)> = None;
        for page_index in 0..self.max_pages {
            if self.page_children[page_index] > 0 || pinned.contains(&(page_index as i32)) {
                continue;
            }
            let stamp = self.page_last_used[page_index];
            if victim.is_none_or(|(best_stamp, _)| stamp < best_stamp) {
                victim = Some((stamp, page_index));
            }
        }
        let (_, victim_page) = victim.ok_or_else(|| {
            anyhow::anyhow!("GPU paged KV block pool exhausted ({} pages)", self.max_pages)
        })?;
        if let Some(old_key) = self.page_key[victim_page].take() {
            self.block_map.remove(&old_key);
            if old_key.0 != usize::MAX {
                self.page_children[old_key.0] = self.page_children[old_key.0].saturating_sub(1);
            }
        }
        self.page_last_used[victim_page] = now;
        Ok(victim_page)
    }

    /// Extends `existing_pages` with freshly allocated/evicted pages covering `total_tokens`.
    pub fn allocate_suffix(&mut self, existing_pages: &[i32], total_tokens: usize) -> Result<Vec<i32>> {
        let needed_pages = (total_tokens + self.page_size - 1) / self.page_size;
        if needed_pages > self.max_pages {
            bail!(
                "Sequence needs {needed_pages} KV pages, pool only has {}",
                self.max_pages
            );
        }
        let mut table = existing_pages.to_vec();
        while table.len() < needed_pages {
            let page = self.alloc_one(&table)?;
            table.push(page as i32);
        }
        Ok(table)
    }

    /// Registers every complete `page_size`-token block in `tokens` into the GPU radix index.
    pub fn commit_blocks(&mut self, page_ids: &[i32], tokens: &[i32]) {
        let full_blocks = (tokens.len() / self.page_size).min(page_ids.len());
        let mut parent = usize::MAX;
        let now = self.tick();
        for block_index in 0..full_blocks {
            let phys_page = page_ids[block_index] as usize;
            let start = block_index * self.page_size;
            let key = (parent, tokens[start..start + self.page_size].to_vec());
            if let Some(existing_key) = self.page_key[phys_page].clone() {
                if existing_key != key {
                    self.block_map.remove(&existing_key);
                    if existing_key.0 != usize::MAX {
                        self.page_children[existing_key.0] =
                            self.page_children[existing_key.0].saturating_sub(1);
                    }
                    self.page_key[phys_page] = None;
                }
            }
            if self.page_key[phys_page].is_none() {
                if parent != usize::MAX {
                    self.page_children[parent] = self.page_children[parent].saturating_add(1);
                }
                self.block_map.insert(key.clone(), phys_page);
                self.page_key[phys_page] = Some(key);
            }
            self.page_last_used[phys_page] = now;
            parent = phys_page;
        }
    }
}

struct LiveServeBackend {
    model: ServeModel,
    tokenizer: Tokenizer,
    model_id: String,
    hidden_size: usize,
    template_name: String,
    tool_format: ToolFormat,
    backend_name: String,
    kv_cache_quant: String,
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
    live_has_mtp: bool,
    prefix_cache: PrefixCachePool,
    gpu_radix_pages: Option<GpuRadixPageAllocator>,
    prefill_chunk_tokens: usize,
    max_batch_size: usize,
    batch_wait_ms: u64,
    batched_requests: u64,
    last_tool_turn: Option<(Vec<(String, String)>, String)>,
    structured_engine: Option<StructuredEngine>,
    multi_lora: phase6::MultiLoraRegistry,
    model_router: phase6::ModelRouterState,
    active_adapter_tag: String,
    active_model_name: String,
    lora_loaded_tag: Option<String>,
    serve_args: Option<ServeArgs>,
    vision_projector: Option<crate::vision::VisionProjector>,
}

impl LiveServeBackend {
    fn model_vocab_size(&self) -> usize {
        match &self.model {
            ServeModel::Unloaded => 0,
            ServeModel::Qwen35 { model, .. } => model.vocab,
            ServeModel::Decoder { decoder, .. } => decoder.vocab,
        }
    }

    fn ensure_model_and_adapter(
        &mut self,
        requested_model: Option<&str>,
        requested_lora: Option<&str>,
    ) -> std::result::Result<(), (u16, &'static str, String)> {
        let now_epoch = unix_timestamp_seconds();
        // Step 1: JIT multi-model routing when --models-dir is configured.
        let requested_base = requested_model
            .map(|name| name.split_once(':').map(|(base, _)| base).unwrap_or(name));
        let target_model_name = if let Some(name) = requested_base {
            if self.model_router.models.contains_key(name) {
                Some(name.to_string())
            } else {
                None
            }
        } else {
            None
        };
        let needs_model_reload = matches!(self.model, ServeModel::Unloaded)
            || target_model_name
                .as_deref()
                .is_some_and(|name| name != self.active_model_name);
        if needs_model_reload {
            let reload_name = target_model_name
                .unwrap_or_else(|| self.active_model_name.clone());
            let reload_path = self
                .model_router
                .models
                .get(&reload_name)
                .cloned()
                .or_else(|| self.serve_args.as_ref().map(|args| PathBuf::from(&args.base)))
                .ok_or_else(|| {
                    (
                        404,
                        "Not Found",
                        format!("Model `{reload_name}` is not available for JIT loading"),
                    )
                })?;
            let Some(mut reload_args) = self.serve_args.clone() else {
                return Err((
                    503,
                    "Service Unavailable",
                    "Model is unloaded and no reload config is present".to_string(),
                ));
            };
            self.model = ServeModel::Unloaded;
            self.cached_token_ids.clear();
            self.prefix_cache.clear_all();
            self.gpu_radix_pages = None;
            reload_args.base = reload_path.display().to_string();
            let raw_config = read_config_value(&reload_path)
                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
            let default_sampling = self.default_sampling;
            let reloaded = if is_qwen35_raw_config(&raw_config) {
                load_qwen35_backend(
                    &reload_args,
                    &reload_path,
                    raw_config,
                    reload_name.clone(),
                    default_sampling,
                )
            } else {
                load_decoder_backend(&reload_args, &reload_path, reload_name.clone(), default_sampling)
            }
            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
            self.model = reloaded.model;
            self.tokenizer = reloaded.tokenizer;
            self.hidden_size = reloaded.hidden_size;
            self.template_name = reloaded.template_name;
            self.tool_format = reloaded.tool_format;
            self.backend_name = reloaded.backend_name;
            self.total_length = reloaded.total_length;
            self.primary_eos = reloaded.primary_eos;
            self.stop_tokens = reloaded.stop_tokens;
            self.gpu_radix_pages = reloaded.gpu_radix_pages;
            self.active_model_name = reload_name.clone();
            self.active_adapter_tag = reloaded.active_adapter_tag;
            self.lora_loaded_tag = reloaded.lora_loaded_tag;
            self.prefix_cache.switch_adapter_tag(&self.active_adapter_tag);
            eprintln!("[serve] JIT loaded model `{reload_name}`");
        }
        if !self.model_router.models.is_empty() {
            self.model_router.touch(&self.active_model_name, now_epoch);
        }

        // Step 2: Live per-request Multi-LoRA swapping.
        let resolved_lora = self
            .multi_lora
            .resolve(requested_model, requested_lora)
            .map(|(name, path)| (name.to_string(), path.to_path_buf()));
        let target_adapter_tag = resolved_lora
            .as_ref()
            .map(|(name, _)| name.clone())
            .unwrap_or_else(|| "base".to_string());
        if target_adapter_tag != self.active_adapter_tag {
            if let Some((ref name, ref path)) = resolved_lora {
                match &mut self.model {
                    ServeModel::Qwen35 { model, config, .. } => {
                        if self.lora_loaded_tag.as_deref() != Some(name.as_str()) {
                            model
                                .load_lora_adapter(path, config)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            self.lora_loaded_tag = Some(name.clone());
                        }
                        model
                            .set_lora_enabled(true)
                            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    }
                    ServeModel::Decoder { .. } => {
                        let Some(mut reload_args) = self.serve_args.clone() else {
                            return Err((
                                500,
                                "Internal Server Error",
                                "Decoder adapter swap requires serve_args".to_string(),
                            ));
                        };
                        reload_args.adapter = Some(path.clone());
                        let base_path = PathBuf::from(&reload_args.base);
                        let reloaded = load_decoder_backend(
                            &reload_args,
                            &base_path,
                            self.model_id.clone(),
                            self.default_sampling,
                        )
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        self.model = reloaded.model;
                        self.gpu_radix_pages = reloaded.gpu_radix_pages;
                        self.lora_loaded_tag = Some(name.clone());
                    }
                    ServeModel::Unloaded => {}
                }
                eprintln!("[serve] Active LoRA switched -> `{name}`");
            } else {
                match &mut self.model {
                    ServeModel::Qwen35 { model, .. } => {
                        if self.lora_loaded_tag.is_some() {
                            model
                                .set_lora_enabled(false)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        }
                    }
                    ServeModel::Decoder { decoder, .. } => {
                        if self.lora_loaded_tag.is_some() {
                            decoder
                                .set_lora_enabled(false)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        }
                    }
                    ServeModel::Unloaded => {}
                }
                eprintln!("[serve] Active LoRA switched -> `base`");
            }
            self.active_adapter_tag = target_adapter_tag.clone();
            self.prefix_cache.switch_adapter_tag(&target_adapter_tag);
            self.cached_token_ids.clear();
            if let Some(ref mut pages) = self.gpu_radix_pages {
                pages.reset();
            }
        }
        Ok(())
    }

    fn live_prefix_is_stale_chatml_think(&self, prompt_ids: &[i32]) -> bool {
        if self.template_name != "chatml" {
            return false;
        }
        let common = self
            .cached_token_ids
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(left, right)| left == right)
            .count();
        if common == 0 || common >= self.cached_token_ids.len() {
            return false;
        }
        let cached_tail = &self.cached_token_ids[common..];
        for marker in ["<think>\n\n</think>\n\n", "<think>\n"] {
            if let Ok(encoded) = self.tokenizer.encode(marker, false) {
                let marker_ids: Vec<i32> = encoded.get_ids().iter().map(|id| *id as i32).collect();
                if !marker_ids.is_empty() && cached_tail.starts_with(&marker_ids) {
                    return true;
                }
            }
        }
        false
    }

    fn reusable_prompt_prefix_len(&self, prompt_ids: &[i32]) -> usize {
        if self.template_name == "chatml" {
            for marker in ["<think>\n\n</think>\n\n", "<think>\n"] {
                if let Ok(encoded) = self.tokenizer.encode(marker, false) {
                    let suffix: Vec<i32> = encoded.get_ids().iter().map(|id| *id as i32).collect();
                    if !suffix.is_empty()
                        && prompt_ids.len() > suffix.len()
                        && prompt_ids.ends_with(&suffix)
                    {
                        return prompt_ids.len() - suffix.len();
                    }
                }
            }
        }
        prompt_ids.len()
    }

    fn ensure_constraint(
        &mut self,
        spec: &ResponseFormatSpec,
        wait_for_close_think: bool,
    ) -> std::result::Result<Option<crate::structured::StructuredConstraint>, (u16, &'static str, String)> {
        if !spec.is_constrained() {
            return Ok(None);
        }
        if self.structured_engine.is_none() {
            let vocab_size = self.model_vocab_size();
            let engine = StructuredEngine::from_tokenizer(&self.tokenizer, vocab_size)
                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
            self.structured_engine = Some(engine);
        }
        self.structured_engine
            .as_ref()
            .expect("structured_engine initialized")
            .create_constraint(spec, wait_for_close_think)
            .map_err(|error| (400, "Bad Request", error.to_string()))
    }

    fn format_token_logprobs(&self, items: &[TokenLogprobItem]) -> Vec<Value> {
        items
            .iter()
            .map(|item| {
                let token_text = self
                    .tokenizer
                    .decode(&[item.token_id], false)
                    .unwrap_or_default();
                let bytes: Vec<u8> = token_text.as_bytes().to_vec();
                let top_entries: Vec<Value> = item
                    .top_logprobs
                    .iter()
                    .map(|candidate| {
                        let cand_text = self
                            .tokenizer
                            .decode(&[candidate.token_id], false)
                            .unwrap_or_default();
                        let cand_bytes: Vec<u8> = cand_text.as_bytes().to_vec();
                        json!({
                            "token": cand_text,
                            "logprob": candidate.logprob,
                            "bytes": cand_bytes,
                        })
                    })
                    .collect();
                json!({
                    "token": token_text,
                    "logprob": item.logprob,
                    "bytes": bytes,
                    "top_logprobs": top_entries,
                })
            })
            .collect()
    }

    fn generate_with_prefix_cache(
        &mut self,
        prompt_ids: &[i32],
        sampling: SamplingParams,
        requested_limit: usize,
        stop_strings: &[String],
        seed: u64,
        is_streaming: bool,
        expect_think_open: bool,
        response_format: &ResponseFormatSpec,
        collect_top_logprobs: Option<usize>,
        on_delta: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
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
        let mut active_constraint = self.ensure_constraint(response_format, expect_think_open)?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut active_tokens = prompt_ids.to_vec();

        let reusable_len = self.reusable_prompt_prefix_len(prompt_ids);
        let stale_chatml_think = self.live_prefix_is_stale_chatml_think(prompt_ids);
        let (turn_outcome, cached_tokens) = match &mut self.model {
            ServeModel::Unloaded => {
                return Err((503, "Service Unavailable", "No model is currently loaded".to_string()));
            }
            ServeModel::Qwen35 {
                model,
                config: _,
                use_mtp,
                draft_tokens,
            } => {
                let usable_kv = model.kv_len().min(self.cached_token_ids.len());
                let mtp_ready = !*use_mtp || self.live_has_mtp;
                let (initial_logits, cached) = if usable_kv > 0
                    && mtp_ready
                    && prompt_ids.len() > usable_kv
                    && prompt_ids[..usable_kv] == self.cached_token_ids[..usable_kv]
                {
                    let logits = model
                        .prefill_append(&prompt_ids[usable_kv..])
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    (logits, usable_kv)
                } else {
                    if usable_kv > 0
                        && usable_kv == self.cached_token_ids.len()
                        && model.kv_len() == self.cached_token_ids.len()
                        && self.prefix_cache.enabled()
                        && model.has_state_snapshot()
                        && !stale_chatml_think
                    {
                        let save_mtp = *use_mtp && self.live_has_mtp;
                        if let Ok((bytes, saved_kv, saved_mtp)) = model.state_save(save_mtp) {
                            if saved_kv == self.cached_token_ids.len() {
                                self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                    tokens: self.cached_token_ids.clone(),
                                    bytes,
                                    kv_len: saved_kv,
                                    mtp_kv_len: saved_mtp,
                                    has_mtp: save_mtp,
                                    last_used: 0,
                                });
                            }
                        }
                    }
                    if self.prefix_cache.enabled() && model.has_state_snapshot() {
                        if let Some(entry) = self
                            .prefix_cache
                            .find_best_exact_prefix(prompt_ids, *use_mtp)
                        {
                            model
                                .state_restore(
                                    &entry.bytes,
                                    entry.kv_len,
                                    entry.has_mtp,
                                    entry.mtp_kv_len,
                                )
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            self.live_has_mtp = entry.has_mtp;
                            let logits = if reusable_len > entry.kv_len && reusable_len < prompt_ids.len() {
                                if !entry.has_mtp && model.has_single_pass_snapshot() {
                                    let (next_logits, bytes, saved_kv) = model
                                        .prefill_append_with_snapshot(
                                            &prompt_ids[entry.kv_len..],
                                            reusable_len - entry.kv_len,
                                        )
                                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                                    self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                        tokens: prompt_ids[..reusable_len].to_vec(),
                                        bytes,
                                        kv_len: saved_kv,
                                        mtp_kv_len: 0,
                                        has_mtp: false,
                                        last_used: 0,
                                    });
                                    next_logits
                                } else {
                                    let _ = model
                                        .prefill_append(&prompt_ids[entry.kv_len..reusable_len])
                                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                                    if model.kv_len() == reusable_len {
                                        if let Ok((bytes, saved_kv, saved_mtp)) = model.state_save(entry.has_mtp) {
                                            if saved_kv == reusable_len {
                                                self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                                    tokens: prompt_ids[..reusable_len].to_vec(),
                                                    bytes,
                                                    kv_len: saved_kv,
                                                    mtp_kv_len: saved_mtp,
                                                    has_mtp: entry.has_mtp,
                                                    last_used: 0,
                                                });
                                            }
                                        }
                                    }
                                    model
                                        .prefill_append(&prompt_ids[reusable_len..])
                                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?
                                }
                            } else {
                                let next_logits = model
                                    .prefill_append(&prompt_ids[entry.kv_len..])
                                    .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                                if model.kv_len() == prompt_ids.len() {
                                    if let Ok((bytes, saved_kv, saved_mtp)) = model.state_save(entry.has_mtp) {
                                        if saved_kv == prompt_ids.len() {
                                            self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                                tokens: prompt_ids.to_vec(),
                                                bytes,
                                                kv_len: saved_kv,
                                                mtp_kv_len: saved_mtp,
                                                has_mtp: entry.has_mtp,
                                                last_used: 0,
                                            });
                                        }
                                    }
                                }
                                next_logits
                            };
                            (logits, entry.kv_len)
                        } else {
                            model
                                .reset()
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            self.live_has_mtp = *use_mtp;
                            let logits = if reusable_len > 0 && reusable_len < prompt_ids.len() {
                                if !*use_mtp && model.has_single_pass_snapshot() {
                                    let (next_logits, bytes, saved_kv) = model
                                        .prefill_with_snapshot(prompt_ids, reusable_len)
                                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                                    self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                        tokens: prompt_ids[..reusable_len].to_vec(),
                                        bytes,
                                        kv_len: saved_kv,
                                        mtp_kv_len: 0,
                                        has_mtp: false,
                                        last_used: 0,
                                    });
                                    next_logits
                                } else {
                                    let _ = model
                                        .prefill(&prompt_ids[..reusable_len])
                                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                                    if model.kv_len() == reusable_len {
                                        if let Ok((bytes, saved_kv, saved_mtp)) = model.state_save(*use_mtp) {
                                            if saved_kv == reusable_len {
                                                self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                                    tokens: prompt_ids[..reusable_len].to_vec(),
                                                    bytes,
                                                    kv_len: saved_kv,
                                                    mtp_kv_len: saved_mtp,
                                                    has_mtp: *use_mtp,
                                                    last_used: 0,
                                                });
                                            }
                                        }
                                    }
                                    model
                                        .prefill_append(&prompt_ids[reusable_len..])
                                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?
                                }
                            } else {
                                let next_logits = model
                                    .prefill(prompt_ids)
                                    .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                                if model.kv_len() == prompt_ids.len() {
                                    if let Ok((bytes, saved_kv, saved_mtp)) = model.state_save(*use_mtp) {
                                        if saved_kv == prompt_ids.len() {
                                            self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                                tokens: prompt_ids.to_vec(),
                                                bytes,
                                                kv_len: saved_kv,
                                                mtp_kv_len: saved_mtp,
                                                has_mtp: *use_mtp,
                                                last_used: 0,
                                            });
                                        }
                                    }
                                }
                                next_logits
                            };
                            (logits, 0)
                        }
                    } else {
                        model
                            .reset()
                            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        self.live_has_mtp = *use_mtp;
                        let logits = model
                            .prefill(prompt_ids)
                            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        (logits, 0)
                    }
                };
                self.live_has_mtp = *use_mtp;
                let remaining = self.total_length.saturating_sub(model.kv_len());
                let limit = requested_limit.min(remaining);
                if limit == 0 {
                    return Err((400, "Bad Request", "Context window exhausted".to_string()));
                }
                let outcome = run_qwen35_turn_with_options(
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
                    stop_strings,
                    active_constraint.as_mut(),
                    collect_top_logprobs,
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
                let common = longest_common_prefix(&self.cached_token_ids[..usable_kv], prompt_ids);
                let snapshot_safe = drafter
                    .as_ref()
                    .map(|active| !active.uses_target_taps() && active.mode_name() == "suffix")
                    .unwrap_or(true);
                let remaining_cap = self.total_length;
                let (initial_logits, cached, active_paged_table) = if let Some(ref mut allocator) =
                    self.gpu_radix_pages
                {
                    let (matched_pages, matched_tokens) = allocator.match_prefix(prompt_ids);
                    let table = allocator
                        .allocate_suffix(&matched_pages, remaining_cap)
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    decoder
                        .paged_kv_set_table(&table, matched_tokens)
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    let suffix = &prompt_ids[matched_tokens..];
                    let chunk_step = self.prefill_chunk_tokens.max(64);
                    let mut last_logits = Vec::new();
                    let mut offset = 0usize;
                    while offset < suffix.len() {
                        let end = (offset + chunk_step).min(suffix.len());
                        let slice = &suffix[offset..end];
                        let logits = if matched_tokens == 0 && offset == 0 {
                            decoder.prefill(slice)
                        } else {
                            decoder.prefill_append(slice)
                        }
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        last_logits = logits;
                        offset = end;
                    }
                    (last_logits, matched_tokens, Some(table))
                } else if common == usable_kv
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
                    (logits, common, None)
                } else if common > 0
                    && common < usable_kv
                    && common < prompt_ids.len()
                    && snapshot_safe
                {
                    decoder
                        .kv_truncate(common)
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    let logits = decoder
                        .prefill_append(&prompt_ids[common..])
                        .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                    (logits, common, None)
                } else {
                    if usable_kv > 0
                        && snapshot_safe
                        && self.prefix_cache.enabled()
                        && decoder.has_kv_snapshot()
                    {
                        if let Ok((bytes, saved_kv)) = decoder.kv_snapshot_save() {
                            let snap_tokens = self.cached_token_ids[..usable_kv.min(saved_kv)].to_vec();
                            self.prefix_cache.insert_or_update(PrefixCacheEntry {
                                tokens: snap_tokens,
                                bytes,
                                kv_len: saved_kv,
                                mtp_kv_len: 0,
                                has_mtp: false,
                                last_used: 0,
                            });
                        }
                    }
                    if snapshot_safe && self.prefix_cache.enabled() && decoder.has_kv_snapshot() {
                        if let Some((entry, entry_common)) =
                            self.prefix_cache.find_best_common_prefix(prompt_ids)
                        {
                            decoder
                                .kv_snapshot_restore(&entry.bytes, entry.kv_len)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            if entry_common < entry.kv_len {
                                decoder
                                    .kv_truncate(entry_common)
                                    .map_err(|error| {
                                        (500, "Internal Server Error", error.to_string())
                                    })?;
                            }
                            let logits = decoder
                                .prefill_append(&prompt_ids[entry_common..])
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            (logits, entry_common, None)
                        } else {
                            let logits = decoder
                                .prefill(prompt_ids)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            if let Some(ref mut active_drafter) = drafter {
                                active_drafter
                                    .prefill(prompt_ids)
                                    .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            }
                            (logits, 0, None)
                        }
                    } else {
                        let logits = decoder
                            .prefill(prompt_ids)
                            .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        if let Some(ref mut active_drafter) = drafter {
                            active_drafter
                                .prefill(prompt_ids)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                        }
                        (logits, 0, None)
                    }
                };
                let remaining = self.total_length.saturating_sub(decoder.kv_len());
                let limit = requested_limit.min(remaining);
                if limit == 0 {
                    return Err((400, "Bad Request", "Context window exhausted".to_string()));
                }
                let outcome = run_generation_turn_with_options(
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
                    stop_strings,
                    active_constraint.as_mut(),
                    collect_top_logprobs,
                    |delta| on_delta(delta),
                    &mut rng,
                )
                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                if let (Some(ref mut allocator), Some(ref table)) =
                    (&mut self.gpu_radix_pages, &active_paged_table)
                {
                    allocator.commit_blocks(table, &active_tokens);
                }
                (outcome, cached)
            }
        };

        let formatted_logprobs = if collect_top_logprobs.is_some() {
            self.format_token_logprobs(&turn_outcome.logprobs)
        } else {
            Vec::new()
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
            logprobs: formatted_logprobs,
        })
    }
}

impl ServeBackend for LiveServeBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn kv_len(&self) -> usize {
        match &self.model {
            ServeModel::Unloaded => 0,
            ServeModel::Qwen35 { model, .. } => model.kv_len(),
            ServeModel::Decoder { decoder, .. } => decoder.kv_len(),
        }
    }

    fn list_models_json(&self, created_at: u64) -> Value {
        if !self.model_router.models.is_empty() {
            return self.model_router.models_json();
        }
        let mut data = vec![json!({
            "id": self.model_id,
            "object": "model",
            "created": created_at,
            "owned_by": "swage",
            "loaded": !matches!(self.model, ServeModel::Unloaded),
            "active_adapter": self.active_adapter_tag,
        })];
        for adapter_name in self.multi_lora.adapters.keys() {
            data.push(json!({
                "id": format!("{}:{adapter_name}", self.model_id),
                "object": "model",
                "created": created_at,
                "owned_by": "swage",
                "adapter": adapter_name,
            }));
        }
        json!({ "object": "list", "data": data })
    }

    fn on_idle_tick(&mut self) {
        if !self.model_router.models.is_empty()
            && !matches!(self.model, ServeModel::Unloaded)
            && self.model_router.should_evict(unix_timestamp_seconds(), None)
        {
            self.model = ServeModel::Unloaded;
            self.cached_token_ids.clear();
            self.prefix_cache.clear_all();
            self.gpu_radix_pages = None;
            eprintln!(
                "[serve] Evicted idle model `{}` (keep_alive expired)",
                self.active_model_name
            );
        }
    }

    fn max_batch_size(&self) -> usize {
        match &self.model {
            ServeModel::Qwen35 { model, .. } if model.has_ragged_batch_decode() => {
                self.max_batch_size.clamp(1, 8)
            }
            _ => 1,
        }
    }

    fn batch_wait_ms(&self) -> u64 {
        self.batch_wait_ms
    }

    fn live_stats(&self) -> ServeLiveStats {
        let (paged_kv_pages_used, gpu_radix_hits) = match &self.gpu_radix_pages {
            Some(allocator) => (allocator.used_pages(), allocator.hits),
            None => (0, 0),
        };
        ServeLiveStats {
            prefix_cache_slots_used: self.prefix_cache.entries.len(),
            prefix_cache_ram_bytes: self.prefix_cache.used_bytes,
            prefix_cache_hits: self.prefix_cache.hits,
            prefix_cache_saves: self.prefix_cache.saves,
            batched_requests: self.batched_requests,
            paged_kv_pages_used,
            gpu_radix_hits,
        }
    }

    fn health_details(&self) -> Value {
        json!({
            "status": "ok",
            "model": self.model_id,
            "backend": self.backend_name,
            "kv_cache_quant": self.kv_cache_quant,
            "paged_kv_enabled": self.gpu_radix_pages.is_some(),
            "paged_kv_pages_total": self.gpu_radix_pages.as_ref().map(|alloc| alloc.max_pages).unwrap_or(0),
            "prefill_chunk_tokens": self.prefill_chunk_tokens,
            "template": self.template_name,
            "tool_format": self.tool_format.name(),
            "speculative": self.speculative_name,
            "structured_outputs": true,
            "context_length": self.total_length,
            "kv_len": self.kv_len(),
            "thinking_default": !self.default_no_think,
            "default_temperature": self.default_sampling.temperature,
            "default_max_tokens": self.default_max_new_tokens,
            "default_top_k": self.default_sampling.top_k,
            "default_top_p": self.default_sampling.top_p,
            "prefix_cache_slots_max": self.prefix_cache.max_slots,
            "prefix_cache_ram_budget_bytes": self.prefix_cache.max_bytes,
        })
    }

    fn complete_batch(&mut self, items: Vec<BatchRequest>) {
        if !matches!(self.model, ServeModel::Qwen35 { .. }) || items.len() < 2 {
            for item in items {
                match item {
                    BatchRequest::Chat {
                        request,
                        request_tag,
                        event_tx,
                    } => {
                        let expect_think_open = self.expects_open_think(&request);
                        let _ = event_tx.send(WorkerEvent::Started { expect_think_open });
                        let result = self.complete(&request, &request_tag, &mut |delta| {
                            Ok(event_tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                        });
                        let kv_len = self.kv_len();
                        let _ = event_tx.send(WorkerEvent::Done { result, kv_len });
                    }
                    BatchRequest::Text {
                        request,
                        request_tag,
                        event_tx,
                    } => {
                        let _ = event_tx.send(WorkerEvent::Started {
                            expect_think_open: false,
                        });
                        let result =
                            self.complete_text(&request, &request_tag, &mut |delta| {
                                Ok(event_tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                            });
                        let kv_len = self.kv_len();
                        let _ = event_tx.send(WorkerEvent::Done { result, kv_len });
                    }
                }
            }
            return;
        }

        struct PreparedSlot {
            is_chat: bool,
            request_tag: String,
            event_tx: mpsc::SyncSender<WorkerEvent>,
            prompt_ids: Vec<i32>,
            cached_tokens: usize,
            active_tokens: Vec<i32>,
            generated: Vec<u32>,
            emitted_text: String,
            stop_reason: String,
            stop_strings: Vec<String>,
            sampling: SamplingParams,
            rng: ChaCha8Rng,
            limit: usize,
            is_streaming: bool,
            expect_think_open: bool,
            constraint: Option<crate::structured::StructuredConstraint>,
            done: bool,
            decode_seconds: f64,
            last_token: i32,
        }

        let mut slots: Vec<PreparedSlot> = Vec::with_capacity(items.len());
        for item in items {
            let (is_chat, request_tag, event_tx, prep) = match item {
                BatchRequest::Chat {
                    request,
                    request_tag,
                    event_tx,
                } => {
                    let expect_think_open = self.expects_open_think(&request);
                    let _ = event_tx.send(WorkerEvent::Started { expect_think_open });
                    let sampling = SamplingParams {
                        temperature: request.temperature.unwrap_or(self.default_sampling.temperature),
                        top_k: request.top_k.unwrap_or(self.default_sampling.top_k),
                        top_p: request.top_p.unwrap_or(self.default_sampling.top_p),
                        repeat_penalty: request
                            .repetition_penalty
                            .unwrap_or(self.default_sampling.repeat_penalty),
                        min_p: request.min_p.unwrap_or(self.default_sampling.min_p),
                        presence_penalty: request
                            .presence_penalty
                            .unwrap_or(self.default_sampling.presence_penalty),
                        frequency_penalty: request
                            .frequency_penalty
                            .unwrap_or(self.default_sampling.frequency_penalty),
                    };
                    let prep = (|| -> std::result::Result<_, (u16, &'static str, String)> {
                        sampling
                            .validate()
                            .map_err(|error| (400, "Bad Request", error.to_string()))?;
                        let response_format =
                            parse_response_format(request.response_format.as_ref())
                                .map_err(|error| (400, "Bad Request", error.to_string()))?;
                        let no_think = match request.resolved_enable_thinking() {
                            Some(enabled) => !enabled,
                            None if response_format.is_constrained() => true,
                            None => self.default_no_think,
                        };
                        let (prompt_ids, think_open) = encode_openai_prompt_with_override(
                            &request.messages,
                            request.tools.as_deref(),
                            request.tool_choice.as_ref(),
                            self.tool_format,
                            self.default_system.as_deref(),
                            &self.template_name,
                            &self.tokenizer,
                            self.primary_eos,
                            no_think,
                            self.last_tool_turn.as_ref(),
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
                        let constraint = self.ensure_constraint(&response_format, think_open)?;
                        let requested_limit = request
                            .max_completion_tokens
                            .or(request.max_tokens)
                            .unwrap_or(self.default_max_new_tokens);
                        let limit = requested_limit
                            .min(self.total_length.saturating_sub(prompt_ids.len()));
                        if limit == 0 {
                            return Err((
                                400,
                                "Bad Request",
                                "Context window exhausted".to_string(),
                            ));
                        }
                        Ok((
                            prompt_ids,
                            sampling,
                            limit,
                            request.stop.clone().map(|stop| stop.into_vec()).unwrap_or_default(),
                            request.seed.unwrap_or(self.default_seed),
                            request.stream.unwrap_or(false),
                            think_open,
                            constraint,
                        ))
                    })();
                    (true, request_tag, event_tx, prep)
                }
                BatchRequest::Text {
                    request,
                    request_tag,
                    event_tx,
                } => {
                    let _ = event_tx.send(WorkerEvent::Started {
                        expect_think_open: false,
                    });
                    let sampling = SamplingParams {
                        temperature: request.temperature.unwrap_or(self.default_sampling.temperature),
                        top_k: request.top_k.unwrap_or(self.default_sampling.top_k),
                        top_p: request.top_p.unwrap_or(self.default_sampling.top_p),
                        repeat_penalty: request
                            .repetition_penalty
                            .unwrap_or(self.default_sampling.repeat_penalty),
                        min_p: request.min_p.unwrap_or(self.default_sampling.min_p),
                        presence_penalty: request
                            .presence_penalty
                            .unwrap_or(self.default_sampling.presence_penalty),
                        frequency_penalty: request
                            .frequency_penalty
                            .unwrap_or(self.default_sampling.frequency_penalty),
                    };
                    let prep = (|| -> std::result::Result<_, (u16, &'static str, String)> {
                        sampling
                            .validate()
                            .map_err(|error| (400, "Bad Request", error.to_string()))?;
                        let encoded = self
                            .tokenizer
                            .encode(request.prompt.as_str(), false)
                            .map_err(|error| {
                                (400, "Bad Request", format!("Tokenize error: {error}"))
                            })?;
                        let prompt_ids: Vec<i32> =
                            encoded.get_ids().iter().map(|id| *id as i32).collect();
                        if prompt_ids.is_empty() {
                            return Err((
                                400,
                                "Bad Request",
                                "prompt tokenized to zero tokens".to_string(),
                            ));
                        }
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
                        let response_format =
                            parse_response_format(request.response_format.as_ref())
                                .map_err(|error| (400, "Bad Request", error.to_string()))?;
                        let constraint = self.ensure_constraint(&response_format, false)?;
                        let requested_limit =
                            request.max_tokens.unwrap_or(self.default_max_new_tokens);
                        let limit = requested_limit
                            .min(self.total_length.saturating_sub(prompt_ids.len()));
                        if limit == 0 {
                            return Err((
                                400,
                                "Bad Request",
                                "Context window exhausted".to_string(),
                            ));
                        }
                        Ok((
                            prompt_ids,
                            sampling,
                            limit,
                            request.stop.clone().map(|stop| stop.into_vec()).unwrap_or_default(),
                            request.seed.unwrap_or(self.default_seed),
                            request.stream.unwrap_or(false),
                            false,
                            constraint,
                        ))
                    })();
                    (false, request_tag, event_tx, prep)
                }
            };

            match prep {
                Ok((
                    prompt_ids,
                    sampling,
                    limit,
                    stop_strings,
                    seed,
                    is_streaming,
                    expect_think_open,
                    constraint,
                )) => {
                    let active_tokens = prompt_ids.clone();
                    slots.push(PreparedSlot {
                        is_chat,
                        request_tag,
                        event_tx,
                        prompt_ids,
                        cached_tokens: 0,
                        active_tokens,
                        generated: Vec::new(),
                        emitted_text: String::new(),
                        stop_reason: "length".to_string(),
                        stop_strings,
                        sampling,
                        rng: ChaCha8Rng::seed_from_u64(seed),
                        limit,
                        is_streaming,
                        expect_think_open,
                        constraint,
                        done: false,
                        decode_seconds: 0.0,
                        last_token: 0,
                    });
                }
                Err(error) => {
                    let _ = event_tx.send(WorkerEvent::Done {
                        result: Err(error),
                        kv_len: self.kv_len(),
                    });
                }
            }
        }

        if slots.is_empty() {
            return;
        }
        let batch_size = slots.len();
        let tokenizer = &self.tokenizer;
        let stop_tokens = &self.stop_tokens;
        let prefix_cache = &mut self.prefix_cache;
        let cached_token_ids = &mut self.cached_token_ids;
        let live_has_mtp = &mut self.live_has_mtp;
        let ServeModel::Qwen35 { model, use_mtp, .. } = &mut self.model else {
            return;
        };

        // Save the currently live GPU state before loading slot 0 (only when aligned with cached_token_ids).
        let outgoing_kv = model.kv_len().min(cached_token_ids.len());
        if outgoing_kv > 0
            && outgoing_kv == cached_token_ids.len()
            && model.kv_len() == cached_token_ids.len()
            && prefix_cache.enabled()
            && model.has_state_snapshot()
        {
            let save_mtp = *use_mtp && *live_has_mtp;
            if let Ok((bytes, saved_kv, saved_mtp)) = model.state_save(save_mtp) {
                if saved_kv == cached_token_ids.len() {
                    prefix_cache.insert_or_update(PrefixCacheEntry {
                        tokens: cached_token_ids.clone(),
                        bytes,
                        kv_len: saved_kv,
                        mtp_kv_len: saved_mtp,
                        has_mtp: save_mtp,
                        last_used: 0,
                    });
                }
            }
        }

        // Prefill each slot (reusing RAM prefix cache where possible), emit token 0, and load into batch slot.
        let mut init_error: Option<String> = None;
        for (slot_idx, slot) in slots.iter_mut().enumerate() {
            let initial_logits_res = if prefix_cache.enabled() && model.has_state_snapshot() {
                if let Some(entry) = prefix_cache.find_best_exact_prefix(&slot.prompt_ids, false) {
                    model
                        .state_restore(&entry.bytes, entry.kv_len, entry.has_mtp, entry.mtp_kv_len)
                        .and_then(|_| {
                            *live_has_mtp = entry.has_mtp;
                            slot.cached_tokens = entry.kv_len;
                            model.prefill_append(&slot.prompt_ids[entry.kv_len..])
                        })
                } else {
                    model.reset().and_then(|_| {
                        *live_has_mtp = false;
                        slot.cached_tokens = 0;
                        model.prefill(&slot.prompt_ids)
                    })
                }
            } else {
                model.reset().and_then(|_| {
                    *live_has_mtp = false;
                    slot.cached_tokens = 0;
                    model.prefill(&slot.prompt_ids)
                })
            };

            let initial_logits = match initial_logits_res {
                Ok(logits) => logits,
                Err(error) => {
                    init_error = Some(error.to_string());
                    slot.done = true;
                    break;
                }
            };
            if let Err(error) = model.batch_load_slot(slot_idx, batch_size) {
                init_error = Some(error.to_string());
                slot.done = true;
                break;
            }
            let sample_res = if let Some(ref mut constraint) = slot.constraint {
                constraint.sample_next(
                    &initial_logits,
                    &slot.active_tokens,
                    stop_tokens,
                    slot.sampling,
                    &mut slot.rng,
                )
            } else {
                sample_next_token_with_history(
                    &initial_logits,
                    &slot.active_tokens,
                    slot.sampling,
                    &mut slot.rng,
                )
                .map(Some)
            };
            match sample_res {
                Ok(Some(token_id)) => {
                    if stop_tokens.contains(&token_id)
                        || slot
                            .constraint
                            .as_ref()
                            .map(|constraint| constraint.is_eos_token(token_id))
                            .unwrap_or(false)
                    {
                        slot.stop_reason = "eos".to_string();
                        slot.done = true;
                    } else {
                        slot.last_token = token_id as i32;
                        slot.active_tokens.push(token_id as i32);
                        slot.generated.push(token_id as u32);
                        if slot.is_streaming || !slot.stop_strings.is_empty() {
                            let tx = &slot.event_tx;
                            match emit_decoded_delta(
                                tokenizer,
                                &slot.generated,
                                &mut slot.emitted_text,
                                &slot.stop_strings,
                                &mut slot.stop_reason,
                                &mut |delta| {
                                    Ok(tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                                },
                            ) {
                                Ok(stopped) if stopped => slot.done = true,
                                Err(_) => slot.done = true,
                                _ => {}
                            }
                        }
                        if let Some(ref mut constraint) = slot.constraint {
                            let decoded_think = if constraint.waiting_for_close_think() {
                                tokenizer.decode(&slot.generated, true).unwrap_or_default()
                            } else {
                                String::new()
                            };
                            if let Ok(true) = constraint.commit_token(token_id, &decoded_think) {
                                if !slot.done {
                                    slot.stop_reason = "eos".to_string();
                                }
                                slot.done = true;
                            }
                        }
                        if slot.generated.len() >= slot.limit
                            || slot.active_tokens.len() >= self.total_length
                        {
                            slot.done = true;
                        }
                    }
                }
                Ok(None) => {
                    slot.stop_reason = "eos".to_string();
                    slot.done = true;
                }
                Err(error) => {
                    init_error = Some(error.to_string());
                    slot.done = true;
                    break;
                }
            }
        }

        if let Some(err_message) = init_error {
            for slot in slots {
                let _ = slot.event_tx.send(WorkerEvent::Done {
                    result: Err((500, "Internal Server Error", err_message.clone())),
                    kv_len: model.kv_len(),
                });
            }
            return;
        }

        // Lockstep ragged micro-batched decode loop.
        let decode_started = std::time::Instant::now();
        let vocab_size = model.vocab;
        let mut step_tokens = vec![0i32; batch_size];
        let mut slot_active = vec![0i32; batch_size];
        loop {
            let mut any_active = false;
            for (slot_idx, slot) in slots.iter().enumerate() {
                if !slot.done {
                    step_tokens[slot_idx] = slot.last_token;
                    slot_active[slot_idx] = 1;
                    any_active = true;
                } else {
                    step_tokens[slot_idx] = 0;
                    slot_active[slot_idx] = 0;
                }
            }
            if !any_active {
                break;
            }
            let batch_logits = match model.decode_batch_ragged(&step_tokens, &slot_active) {
                Ok(logits) => logits,
                Err(error) => {
                    let message = error.to_string();
                    for slot in &mut slots {
                        if !slot.done {
                            slot.done = true;
                            slot.stop_reason = "error".to_string();
                        }
                    }
                    eprintln!("[serve] ragged batch decode error: {message}");
                    break;
                }
            };
            for (slot_idx, slot) in slots.iter_mut().enumerate() {
                if slot_active[slot_idx] == 0 {
                    continue;
                }
                let logits_slice =
                    &batch_logits[slot_idx * vocab_size..(slot_idx + 1) * vocab_size];
                let sample_res = if let Some(ref mut constraint) = slot.constraint {
                    constraint.sample_next(
                        logits_slice,
                        &slot.active_tokens,
                        stop_tokens,
                        slot.sampling,
                        &mut slot.rng,
                    )
                } else {
                    sample_next_token_with_history(
                        logits_slice,
                        &slot.active_tokens,
                        slot.sampling,
                        &mut slot.rng,
                    )
                    .map(Some)
                };
                match sample_res {
                    Ok(Some(token_id)) => {
                        if stop_tokens.contains(&token_id)
                            || slot
                                .constraint
                                .as_ref()
                                .map(|constraint| constraint.is_eos_token(token_id))
                                .unwrap_or(false)
                        {
                            slot.stop_reason = "eos".to_string();
                            slot.done = true;
                        } else {
                            slot.last_token = token_id as i32;
                            slot.active_tokens.push(token_id as i32);
                            slot.generated.push(token_id as u32);
                            if slot.is_streaming || !slot.stop_strings.is_empty() {
                                let tx = &slot.event_tx;
                                match emit_decoded_delta(
                                    tokenizer,
                                    &slot.generated,
                                    &mut slot.emitted_text,
                                    &slot.stop_strings,
                                    &mut slot.stop_reason,
                                    &mut |delta| {
                                        Ok(tx.send(WorkerEvent::Delta(delta.to_string())).is_ok())
                                    },
                                ) {
                                    Ok(stopped) if stopped => slot.done = true,
                                    Err(_) => slot.done = true,
                                    _ => {}
                                }
                            }
                            if let Some(ref mut constraint) = slot.constraint {
                                let decoded_think = if constraint.waiting_for_close_think() {
                                    tokenizer.decode(&slot.generated, true).unwrap_or_default()
                                } else {
                                    String::new()
                                };
                                if let Ok(true) =
                                    constraint.commit_token(token_id, &decoded_think)
                                {
                                    if !slot.done {
                                        slot.stop_reason = "eos".to_string();
                                    }
                                    slot.done = true;
                                }
                            }
                            if slot.generated.len() >= slot.limit
                                || slot.active_tokens.len() >= self.total_length
                            {
                                slot.done = true;
                            }
                        }
                        if slot.done {
                            slot.decode_seconds = decode_started.elapsed().as_secs_f64();
                        }
                    }
                    Ok(None) => {
                        slot.stop_reason = "eos".to_string();
                        slot.done = true;
                        slot.decode_seconds = decode_started.elapsed().as_secs_f64();
                    }
                    Err(_) => {
                        slot.done = true;
                        slot.stop_reason = "error".to_string();
                        slot.decode_seconds = decode_started.elapsed().as_secs_f64();
                    }
                }
            }
        }

        let total_decode = decode_started.elapsed().as_secs_f64();
        let mut last_saved_tokens = Vec::new();
        for (slot_idx, mut slot) in slots.into_iter().enumerate() {
            if slot.decode_seconds == 0.0 {
                slot.decode_seconds = total_decode;
            }
            if model.batch_save_slot(slot_idx).is_ok() {
                let saved_len = model.kv_len().min(slot.active_tokens.len());
                *live_has_mtp = false;
                last_saved_tokens = slot.active_tokens[..saved_len].to_vec();
                if slot_idx + 1 < batch_size
                    && saved_len > 0
                    && prefix_cache.enabled()
                    && model.has_state_snapshot()
                {
                    if let Ok((bytes, snap_kv, _)) = model.state_save(false) {
                        prefix_cache.insert_or_update(PrefixCacheEntry {
                            tokens: last_saved_tokens[..snap_kv.min(last_saved_tokens.len())].to_vec(),
                            bytes,
                            kv_len: snap_kv,
                            mtp_kv_len: 0,
                            has_mtp: false,
                            last_used: 0,
                        });
                    }
                }
            }
            let raw_completion = if !slot.stop_strings.is_empty() {
                slot.emitted_text.clone()
            } else {
                tokenizer
                    .decode(&slot.generated, true)
                    .unwrap_or_default()
            };
            if slot.is_chat {
                let parsed = parse_assistant_output(
                    &raw_completion,
                    slot.expect_think_open,
                    &slot.request_tag,
                );
                if !parsed.tool_calls.is_empty() {
                    if let Some(raw_span) = extract_raw_tool_calls_span(&raw_completion) {
                        let key = canonicalize_parsed_tool_calls_key(&parsed.tool_calls);
                        if !key.is_empty() {
                            self.last_tool_turn = Some((key, raw_span));
                        }
                    }
                }
            }
            let result = CompletionResult {
                prompt_tokens: slot.prompt_ids.len(),
                cached_tokens: slot.cached_tokens,
                completion_tokens: slot.generated.len(),
                raw_completion,
                stop_reason: slot.stop_reason,
                expect_think_open: slot.expect_think_open,
                decode_seconds: slot.decode_seconds,
                logprobs: Vec::new(),
            };
            let _ = slot.event_tx.send(WorkerEvent::Done {
                result: Ok(result),
                kv_len: model.kv_len(),
            });
            self.batched_requests = self.batched_requests.saturating_add(1);
        }
        if !last_saved_tokens.is_empty() {
            *cached_token_ids = last_saved_tokens;
        }
    }

    fn expects_open_think(&self, request: &ChatCompletionRequest) -> bool {
        let requested_think = request.resolved_enable_thinking();
        let constrained = parse_response_format(request.response_format.as_ref())
            .map(|spec| spec.is_constrained())
            .unwrap_or(false);
        let no_think = match requested_think {
            Some(enabled) => !enabled,
            None if constrained => true,
            None => self.default_no_think,
        };
        self.template_name == "chatml" && !no_think && self.tool_format == ToolFormat::Qwen35Xml
    }

    fn tokenize_text(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> std::result::Result<Vec<u32>, (u16, &'static str, String)> {
        let encoded = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|error| (400, "Bad Request", format!("Tokenize error: {error}")))?;
        Ok(encoded.get_ids().to_vec())
    }

    fn detokenize_ids(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> std::result::Result<String, (u16, &'static str, String)> {
        self.tokenizer
            .decode(tokens, skip_special_tokens)
            .map_err(|error| (400, "Bad Request", format!("Detokenize error: {error}")))
    }

    fn hidden_embeddings(
        &mut self,
        text: &str,
    ) -> std::result::Result<(Vec<f32>, usize), (u16, &'static str, String)> {
        self.ensure_model_and_adapter(None, None)?;
        let encoded = self
            .tokenizer
            .encode(text, true)
            .map_err(|error| (400, "Bad Request", format!("Tokenize error: {error}")))?;
        let token_ids: Vec<i32> = encoded
            .get_ids()
            .iter()
            .take(self.total_length)
            .map(|&id| id as i32)
            .collect();
        if token_ids.is_empty() {
            return Err((400, "Bad Request", "Input tokenized to 0 tokens".to_string()));
        }
        let hidden = match &mut self.model {
            ServeModel::Unloaded => {
                return Err((503, "Service Unavailable", "No model loaded".to_string()));
            }
            ServeModel::Qwen35 { model, .. } => model
                .hidden_state(&token_ids, self.hidden_size)
                .map_err(|error| (500, "Internal Server Error", error.to_string()))?,
            ServeModel::Decoder { decoder, .. } => decoder
                .hidden_state(&token_ids)
                .map_err(|error| (500, "Internal Server Error", error.to_string()))?,
        };
        let pooled = phase6::mean_pool_and_l2_normalize(&hidden, token_ids.len(), self.hidden_size);
        self.cached_token_ids.clear();
        Ok((pooled, token_ids.len()))
    }

    fn complete(
        &mut self,
        request: &ChatCompletionRequest,
        request_tag: &str,
        on_delta: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
        self.ensure_model_and_adapter(request.model.as_deref(), request.lora.as_deref())?;
        let sampling = SamplingParams {
            temperature: request.temperature.unwrap_or(self.default_sampling.temperature),
            top_k: request.top_k.unwrap_or(self.default_sampling.top_k),
            top_p: request.top_p.unwrap_or(self.default_sampling.top_p),
            repeat_penalty: request
                .repetition_penalty
                .unwrap_or(self.default_sampling.repeat_penalty),
            min_p: request.min_p.unwrap_or(self.default_sampling.min_p),
            presence_penalty: request
                .presence_penalty
                .unwrap_or(self.default_sampling.presence_penalty),
            frequency_penalty: request
                .frequency_penalty
                .unwrap_or(self.default_sampling.frequency_penalty),
        };
        if let Err(error) = sampling.validate() {
            return Err((400, "Bad Request", error.to_string()));
        }
        let collect_top_logprobs = if request.logprobs.unwrap_or(false) || request.top_logprobs.is_some() {
            let count = request.top_logprobs.unwrap_or(0);
            if count > 20 {
                return Err((
                    400,
                    "Bad Request",
                    "top_logprobs must be between 0 and 20".to_string(),
                ));
            }
            Some(count)
        } else {
            None
        };
        let response_format = parse_response_format(request.response_format.as_ref())
            .map_err(|error| (400, "Bad Request", error.to_string()))?;
        let image_urls: Vec<String> = request
            .messages
            .iter()
            .flat_map(|message| crate::serve::openai::extract_image_urls(message.content.as_ref()))
            .collect();
        if !image_urls.is_empty() {
            if let Some(ref projector) = self.vision_projector {
                let mut combined_embeds = Vec::new();
                let native_lib = crate::ffi::NativeLib::load(
                    self.serve_args.as_ref().and_then(|args| args.lib_override.as_deref()),
                )
                .ok();
                for url in &image_urls {
                    let image_rgb = crate::vision::decode_image_source(url)
                        .map_err(|error| (400, "Bad Request", format!("Image decode error: {error}")))?;
                    let encoded = projector.encode_rgb_with_backend(
                        &image_rgb,
                        native_lib.as_deref(),
                    );
                    combined_embeds.extend_from_slice(&encoded);
                }
                let vision_tokens = combined_embeds.len() / self.hidden_size.max(1);
                if vision_tokens > 0 && vision_tokens < self.total_length {
                    match &mut self.model {
                        ServeModel::Decoder { decoder, .. } => {
                            let _ = decoder
                                .prefill_embeds(&combined_embeds, vision_tokens)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            self.cached_token_ids.clear();
                        }
                        ServeModel::Qwen35 { model, .. } => {
                            let _ = model
                                .prefill_embeds(&combined_embeds, vision_tokens, self.hidden_size)
                                .map_err(|error| (500, "Internal Server Error", error.to_string()))?;
                            self.cached_token_ids.clear();
                        }
                        ServeModel::Unloaded => {}
                    }
                    eprintln!("[serve] Encoded {} image(s) -> {vision_tokens} visual tokens", image_urls.len());
                }
            }
        }
        let no_think = match request.resolved_enable_thinking() {
            Some(enabled) => !enabled,
            None if response_format.is_constrained() => true,
            None => self.default_no_think,
        };
        let (prompt_ids, expect_think_open) = encode_openai_prompt_with_override(
            &request.messages,
            request.tools.as_deref(),
            request.tool_choice.as_ref(),
            self.tool_format,
            self.default_system.as_deref(),
            &self.template_name,
            &self.tokenizer,
            self.primary_eos,
            no_think,
            self.last_tool_turn.as_ref(),
        )
        .map_err(|error| (400, "Bad Request", error.to_string()))?;

        let stop_strings = request
            .stop
            .clone()
            .map(|stop| stop.into_vec())
            .unwrap_or_default();
        let requested_limit = request
            .max_completion_tokens
            .or(request.max_tokens)
            .unwrap_or(self.default_max_new_tokens);
        let result = self.generate_with_prefix_cache(
            &prompt_ids,
            sampling,
            requested_limit,
            &stop_strings,
            request.seed.unwrap_or(self.default_seed),
            request.stream.unwrap_or(false),
            expect_think_open,
            &response_format,
            collect_top_logprobs,
            on_delta,
        )?;
        let parsed = parse_assistant_output(
            &result.raw_completion,
            result.expect_think_open,
            request_tag,
        );
        if !parsed.tool_calls.is_empty() {
            if let Some(raw_span) = extract_raw_tool_calls_span(&result.raw_completion) {
                let key = canonicalize_parsed_tool_calls_key(&parsed.tool_calls);
                if !key.is_empty() {
                    self.last_tool_turn = Some((key, raw_span));
                }
            }
        }
        Ok(result)
    }

    fn complete_text(
        &mut self,
        request: &TextCompletionRequest,
        _request_tag: &str,
        on_delta: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
        self.ensure_model_and_adapter(request.model.as_deref(), request.lora.as_deref())?;
        let sampling = SamplingParams {
            temperature: request.temperature.unwrap_or(self.default_sampling.temperature),
            top_k: request.top_k.unwrap_or(self.default_sampling.top_k),
            top_p: request.top_p.unwrap_or(self.default_sampling.top_p),
            repeat_penalty: request
                .repetition_penalty
                .unwrap_or(self.default_sampling.repeat_penalty),
            min_p: request.min_p.unwrap_or(self.default_sampling.min_p),
            presence_penalty: request
                .presence_penalty
                .unwrap_or(self.default_sampling.presence_penalty),
            frequency_penalty: request
                .frequency_penalty
                .unwrap_or(self.default_sampling.frequency_penalty),
        };
        if let Err(error) = sampling.validate() {
            return Err((400, "Bad Request", error.to_string()));
        }
        let collect_top_logprobs = match request.logprobs {
            Some(count) if count > 20 => {
                return Err((
                    400,
                    "Bad Request",
                    "logprobs must be between 0 and 20".to_string(),
                ));
            }
            Some(count) => Some(count),
            None => None,
        };
        let encoded = self
            .tokenizer
            .encode(request.prompt.as_str(), false)
            .map_err(|error| (400, "Bad Request", format!("Tokenize error: {error}")))?;
        let prompt_ids: Vec<i32> = encoded.get_ids().iter().map(|id| *id as i32).collect();
        if prompt_ids.is_empty() {
            return Err((400, "Bad Request", "prompt tokenized to zero tokens".to_string()));
        }
        let response_format = parse_response_format(request.response_format.as_ref())
            .map_err(|error| (400, "Bad Request", error.to_string()))?;
        let stop_strings = request
            .stop
            .clone()
            .map(|stop| stop.into_vec())
            .unwrap_or_default();
        let requested_limit = request.max_tokens.unwrap_or(self.default_max_new_tokens);
        self.generate_with_prefix_cache(
            &prompt_ids,
            sampling,
            requested_limit,
            &stop_strings,
            request.seed.unwrap_or(self.default_seed),
            request.stream.unwrap_or(false),
            false,
            &response_format,
            collect_top_logprobs,
            on_delta,
        )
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
    if config.is_moe() && use_mtp {
        bail!("--speculative mtp is not yet supported for Qwen 3.5 MoE (Phase 1)");
    }
    let mut tokenizer = crate::gguf::load_tokenizer_from_base(resolved_base)?;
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
        let pinned_mb = if slots > 0 {
            (config.num_hidden_layers as u64)
                * (config.num_experts as u64)
                * crate::memory_plan::qwen35_expert_slot_bytes(&config, args.nf4)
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
    let disk_cache = if let Some(ref cache_dir) = args.prefix_cache_dir {
        let max_disk_bytes = (args.prefix_cache_disk_gb.max(0.0) * 1e9) as u64;
        Some(phase6::DiskPrefixCache::open(
            cache_dir.clone(),
            max_disk_bytes,
            &model_id,
            &args.kv_cache_quant,
        )?)
    } else {
        None
    };
    let multi_lora = phase6::MultiLoraRegistry::from_cli(&args.adapter_specs, args.adapters_dir.as_deref())?;
    let lora_loaded_tag = args
        .adapter
        .as_ref()
        .and_then(|path| path.file_name().and_then(|os_str| os_str.to_str()))
        .map(String::from);
    let mut model_router = phase6::ModelRouterState::scan_models_dir(args.models_dir.as_deref(), args.keep_alive)?;
    let active_model_name = resolved_base
        .file_name()
        .and_then(|os_str| os_str.to_str())
        .unwrap_or(&model_id)
        .to_string();
    if !model_router.models.is_empty() {
        model_router.touch(&active_model_name, unix_timestamp_seconds());
    }
    let vision_projector = match args.mmproj.as_ref() {
        Some(path) => Some(crate::vision::VisionProjector::load_mmproj_gguf(path, config.hidden_size)?),
        None => None,
    };
    let adapter_tag = lora_loaded_tag.clone().unwrap_or_else(|| "base".to_string());
    Ok(LiveServeBackend {
        model: ServeModel::Qwen35 {
            model,
            config: Box::new(config.clone()),
            use_mtp,
            draft_tokens: effective_draft_tokens,
        },
        tokenizer,
        model_id,
        hidden_size: config.hidden_size,
        template_name,
        tool_format,
        backend_name: "qwen3_5".to_string(),
        kv_cache_quant: args.kv_cache_quant.to_ascii_lowercase(),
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
        live_has_mtp: use_mtp,
        prefix_cache: PrefixCachePool::new(
            args.prefix_cache_slots,
            resolve_prefix_cache_budget_bytes(args.prefix_cache_ram_mb),
        )
        .with_disk_cache(disk_cache, adapter_tag.clone()),
        gpu_radix_pages: None,
        prefill_chunk_tokens: args.prefill_chunk_tokens.max(64),
        max_batch_size: if config.is_moe() {
            1
        } else {
            args.max_batch_size.clamp(1, 8)
        },
        batch_wait_ms: args.batch_wait_ms,
        batched_requests: 0,
        last_tool_turn: None,
        structured_engine: None,
        multi_lora,
        model_router,
        active_adapter_tag: adapter_tag,
        active_model_name,
        lora_loaded_tag,
        serve_args: Some(args.clone()),
        vision_projector,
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

    let mut tokenizer = crate::gguf::load_tokenizer_from_base(resolved_base)?;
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

    let mut host_embeddings = args.host_embeddings;
    let mut stream_embeddings = false;
    let mut host_layers = args.host_layers.unwrap_or(0);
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
                host_embeddings = args.host_embeddings || recommended.host_embeddings;
                stream_embeddings = recommended.stream_embeddings;
                host_layers = args.host_layers.unwrap_or(recommended.host_layers);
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
            kv_cache_quant: &args.kv_cache_quant,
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
    let gpu_radix_pages = if args.paged_kv_pages > 0 && decoder.has_paged_kv() && drafter.is_none() {
        let page_size = 16usize;
        decoder.paged_kv_init(args.paged_kv_pages, page_size)?;
        Some(GpuRadixPageAllocator::new(args.paged_kv_pages, page_size))
    } else {
        None
    };
    let disk_cache = if let Some(ref cache_dir) = args.prefix_cache_dir {
        let max_disk_bytes = (args.prefix_cache_disk_gb.max(0.0) * 1e9) as u64;
        Some(phase6::DiskPrefixCache::open(
            cache_dir.clone(),
            max_disk_bytes,
            &model_id,
            &args.kv_cache_quant,
        )?)
    } else {
        None
    };
    let multi_lora = phase6::MultiLoraRegistry::from_cli(&args.adapter_specs, args.adapters_dir.as_deref())?;
    let lora_loaded_tag = args
        .adapter
        .as_ref()
        .and_then(|path| path.file_name().and_then(|os_str| os_str.to_str()))
        .map(String::from);
    let mut model_router = phase6::ModelRouterState::scan_models_dir(args.models_dir.as_deref(), args.keep_alive)?;
    let active_model_name = resolved_base
        .file_name()
        .and_then(|os_str| os_str.to_str())
        .unwrap_or(&model_id)
        .to_string();
    if !model_router.models.is_empty() {
        model_router.touch(&active_model_name, unix_timestamp_seconds());
    }
    let vision_projector = match args.mmproj.as_ref() {
        Some(path) => Some(crate::vision::VisionProjector::load_mmproj_gguf(path, config.hidden_size)?),
        None => None,
    };
    let adapter_tag = lora_loaded_tag.clone().unwrap_or_else(|| "base".to_string());
    Ok(LiveServeBackend {
        model: ServeModel::Decoder {
            decoder,
            drafter,
            draft_tokens: effective_draft_tokens,
        },
        tokenizer,
        model_id,
        hidden_size: config.hidden_size,
        template_name,
        tool_format,
        backend_name: "decoder".to_string(),
        kv_cache_quant: args.kv_cache_quant.to_ascii_lowercase(),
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
        live_has_mtp: false,
        prefix_cache: PrefixCachePool::new(
            args.prefix_cache_slots,
            resolve_prefix_cache_budget_bytes(args.prefix_cache_ram_mb),
        )
        .with_disk_cache(disk_cache, adapter_tag.clone()),
        gpu_radix_pages,
        prefill_chunk_tokens: args.prefill_chunk_tokens.max(64),
        max_batch_size: 1,
        batch_wait_ms: 0,
        batched_requests: 0,
        last_tool_turn: None,
        structured_engine: None,
        multi_lora,
        model_router,
        active_adapter_tag: adapter_tag,
        active_model_name,
        lora_loaded_tag,
        serve_args: Some(args.clone()),
        vision_projector,
    })
}

pub(crate) fn resolve_serve_quantize_lm_head(
    nf4: bool,
    has_adapter: bool,
    no_quantize_lm_head: bool,
    force_quantize_lm_head: bool,
) -> bool {
    if !nf4 || no_quantize_lm_head {
        false
    } else if force_quantize_lm_head {
        true
    } else {
        !has_adapter
    }
}

pub fn run_serve(args: ServeArgs) -> Result<()> {
    let default_sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repeat_penalty: args.repeat_penalty,
        min_p: args.min_p,
        presence_penalty: args.presence_penalty,
        frequency_penalty: args.frequency_penalty,
    };
    default_sampling.validate()?;
    let effective_api_key = resolve_effective_api_key(args.api_key.clone());
    set_cors_origin(args.cors_origin.clone());
    let (resolved_base, _, _) = resolve_model(
        &args.base,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    let model_id = args
        .model_name
        .clone()
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| derive_default_model_id(&args.base, &resolved_base));
    let raw_config = read_config_value(&resolved_base)?;
    let bind_address = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&bind_address)
        .with_context(|| format!("Failed to bind server at `{bind_address}`"))?;
    let local_ip = listener.local_addr()?.ip();
    if !local_ip.is_loopback() && effective_api_key.is_none() && !args.allow_unauthenticated {
        bail!(
            "Refusing to bind non-loopback host `{}` without --api-key (or SWAGE_API_KEY). Pass --allow-unauthenticated to override.",
            args.host
        );
    }
    let max_queue = args.max_queue.max(1);
    let auth_label = if effective_api_key.is_some() {
        "bearer"
    } else {
        "none"
    };
    let bind_label = bind_address.clone();
    let ui_enabled = !args.no_ui;
    let runs_dir = args.runs_dir.clone();
    let on_ready = Box::new(move |health: &Value| {
        if crate::ui::ui_enabled() {
            crate::ui::print_serve_header(
                &bind_label,
                health["model"].as_str().unwrap_or(""),
                health["template"].as_str().unwrap_or(""),
                health["tool_format"].as_str().unwrap_or(""),
                health["speculative"].as_str().unwrap_or(""),
                health["context_length"].as_u64().unwrap_or(0) as usize,
                max_queue,
                auth_label,
                ui_enabled,
            );
        } else {
            let web_note = if ui_enabled {
                format!(", web=http://{bind_label}/")
            } else {
                String::new()
            };
            eprintln!(
                "[serve] Listening on http://{bind_label}/v1 (model={}, template={}, tool_format={}, spec={}, ctx={}, max_queue={max_queue}, auth={auth_label}{web_note})",
                health["model"].as_str().unwrap_or(""),
                health["template"].as_str().unwrap_or(""),
                health["tool_format"].as_str().unwrap_or(""),
                health["speculative"].as_str().unwrap_or(""),
                health["context_length"].as_u64().unwrap_or(0),
            );
        }
    });
    serve_listener_with_options(
        listener,
        move || {
            if is_qwen35_raw_config(&raw_config) {
                load_qwen35_backend(&args, &resolved_base, raw_config, model_id, default_sampling)
            } else {
                load_decoder_backend(&args, &resolved_base, model_id, default_sampling)
            }
        },
        effective_api_key.as_deref(),
        max_queue,
        None,
        ServeOptions {
            ui_enabled,
            runs_dir,
        },
        Some(on_ready),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Read;
    use std::thread;

    struct MockBackend {
        model: String,
        cached_prompt: Vec<String>,
        delay_ms: u64,
    }

    impl ServeBackend for MockBackend {
        fn model_id(&self) -> &str {
            &self.model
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
            if self.delay_ms > 0 {
                thread::sleep(Duration::from_millis(self.delay_ms));
            }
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
                logprobs: Vec::new(),
            })
        }

        fn complete_text(
            &mut self,
            request: &TextCompletionRequest,
            _request_tag: &str,
            on_delta: &mut dyn FnMut(&str) -> Result<bool>,
        ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
            if self.delay_ms > 0 {
                thread::sleep(Duration::from_millis(self.delay_ms));
            }
            let prompt_parts: Vec<String> = request
                .prompt
                .split_whitespace()
                .map(String::from)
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
            if request.stream.unwrap_or(false) {
                let _ = on_delta("hello ").unwrap();
                let _ = on_delta("world").unwrap();
            }
            Ok(CompletionResult {
                prompt_tokens: prompt_parts.len(),
                cached_tokens: matched,
                completion_tokens: 2,
                raw_completion: "hello world".to_string(),
                stop_reason: "eos".to_string(),
                expect_think_open: false,
                decode_seconds: 0.05,
                logprobs: Vec::new(),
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
            let backend = MockBackend {
                model: "test-model".to_string(),
                cached_prompt: Vec::new(),
                delay_ms: 0,
            };
            serve_listener(listener, backend, Some("secret-key"), 4, Some(10)).unwrap();
        });

        let cors = send_raw_http(
            port,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(cors.starts_with("HTTP/1.1 204 No Content"));
        assert!(!cors.contains("Access-Control-Allow-Origin"));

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

        let model_ok = send_raw_http(
            port,
            "GET /v1/models/test-model HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\n\r\n",
        );
        assert!(model_ok.starts_with("HTTP/1.1 200 OK"));
        assert!(model_ok.contains("\"id\":\"test-model\""));

        let model_missing = send_raw_http(
            port,
            "GET /v1/models/unknown-model HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\n\r\n",
        );
        assert!(model_missing.starts_with("HTTP/1.1 404 Not Found"));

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

        let comp1_body = json!({
            "model": "test-model",
            "prompt": "alpha beta",
        })
        .to_string();
        let comp1 = send_raw_http(
            port,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{comp1_body}",
                comp1_body.len()
            ),
        );
        assert!(comp1.starts_with("HTTP/1.1 200 OK"));
        assert!(comp1.contains("\"object\":\"text_completion\""));
        assert!(comp1.contains("\"hello world\""));

        let comp2_body = json!({
            "model": "test-model",
            "prompt": "alpha beta gamma",
            "stream": true,
            "stream_options": {"include_usage": true},
        })
        .to_string();
        let comp2 = send_raw_http(
            port,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{comp2_body}",
                comp2_body.len()
            ),
        );
        assert!(comp2.starts_with("HTTP/1.1 200 OK"));
        assert!(comp2.contains("text/event-stream"));
        assert!(comp2.contains("\"hello \""));
        assert!(comp2.contains("\"cached_tokens\":2"));
        assert!(comp2.contains("data: [DONE]"));

        server.join().unwrap();
    }

    #[test]
    fn health_responds_fast_while_generation_blocks_backend() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let backend = MockBackend {
                model: "slow-model".to_string(),
                cached_prompt: Vec::new(),
                delay_ms: 400,
            };
            serve_listener(listener, backend, None, 1, Some(2)).unwrap();
        });

        let slow_client = thread::spawn(move || {
            let body = json!({
                "model": "slow-model",
                "prompt": "hello",
            })
            .to_string();
            send_raw_http(
                port,
                &format!(
                    "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        });

        thread::sleep(Duration::from_millis(80));
        let health_started = std::time::Instant::now();
        let health = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let health_elapsed = health_started.elapsed();
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"active_requests\":1"), "unexpected health: {health}");
        assert!(
            health_elapsed < Duration::from_millis(200),
            "health blocked behind GPU generation: {health_elapsed:?}"
        );

        let slow_response = slow_client.join().unwrap();
        assert!(slow_response.starts_with("HTTP/1.1 200 OK"));
        server.join().unwrap();
    }

    #[test]
    fn queue_full_returns_503_when_saturated() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let backend = MockBackend {
                model: "busy-model".to_string(),
                cached_prompt: Vec::new(),
                delay_ms: 300,
            };
            serve_listener(listener, backend, None, 1, Some(3)).unwrap();
        });

        let send_completion = move || {
            let body = json!({
                "model": "busy-model",
                "prompt": "work",
            })
            .to_string();
            send_raw_http(
                port,
                &format!(
                    "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };

        let first = thread::spawn(send_completion);
        thread::sleep(Duration::from_millis(50));
        let second = thread::spawn(send_completion);
        thread::sleep(Duration::from_millis(50));
        let third = send_completion();
        assert!(
            third.starts_with("HTTP/1.1 503 Service Unavailable"),
            "expected 503 when queue is full, got: {third}"
        );
        assert!(first.join().unwrap().starts_with("HTTP/1.1 200 OK"));
        assert!(second.join().unwrap().starts_with("HTTP/1.1 200 OK"));
        server.join().unwrap();
    }

    #[test]
    fn embedded_web_ui_and_no_ui_flag_work() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let backend = MockBackend {
                model: "ui-model".to_string(),
                cached_prompt: Vec::new(),
                delay_ms: 0,
            };
            serve_listener_with_options(
                listener,
                move || Ok(backend),
                None,
                2,
                Some(3),
                ServeOptions {
                    ui_enabled: true,
                    runs_dir: None,
                },
                None,
            )
            .unwrap();
        });

        let html = send_raw_http(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(html.starts_with("HTTP/1.1 200 OK"));
        assert!(html.contains("Content-Type: text/html; charset=utf-8"));
        assert!(html.contains("Content-Security-Policy: default-src 'self'"));
        assert!(html.contains("swage console"));

        let css = send_raw_http(port, "GET /ui/app.css HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(css.starts_with("HTTP/1.1 200 OK"));
        assert!(css.contains("Content-Type: text/css; charset=utf-8"));

        let script = send_raw_http(port, "GET /ui/app.js HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(script.starts_with("HTTP/1.1 200 OK"));
        assert!(script.contains("Content-Type: application/javascript; charset=utf-8"));
        server.join().unwrap();

        let off_listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let off_port = off_listener.local_addr().unwrap().port();
        let off_server = thread::spawn(move || {
            let backend = MockBackend {
                model: "ui-off".to_string(),
                cached_prompt: Vec::new(),
                delay_ms: 0,
            };
            serve_listener_with_options(
                off_listener,
                move || Ok(backend),
                None,
                2,
                Some(2),
                ServeOptions {
                    ui_enabled: false,
                    runs_dir: None,
                },
                None,
            )
            .unwrap();
        });
        let missing_html = send_raw_http(off_port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(missing_html.starts_with("HTTP/1.1 404 Not Found"));
        let missing_js = send_raw_http(off_port, "GET /ui/app.js HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(missing_js.starts_with("HTTP/1.1 404 Not Found"));
        off_server.join().unwrap();
    }

    #[test]
    fn runs_api_lists_normalizes_authenticates_and_blocks_traversal() {
        let root = std::env::temp_dir().join(format!("swage-runs-api-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let grpo_dir = root.join("grpo_math");
        let sft_dir = root.join("sft_json");
        let draft_dir = root.join("dflash_adapt");
        std::fs::create_dir_all(&grpo_dir).unwrap();
        std::fs::create_dir_all(&sft_dir).unwrap();
        std::fs::create_dir_all(&draft_dir).unwrap();

        std::fs::write(
            grpo_dir.join("metrics.jsonl"),
            concat!(
                "{\"kind\":\"grpo\",\"step\":1,\"mean_reward\":0.25,\"pass_rate\":0.2,\"mean_kl\":0.01,\"rollout_tok_s\":110.5}\n",
                "{\"kind\":\"grpo\",\"step\":2,\"valid_reward\":0.65,\"valid_pass_rate\":0.6,\"mean_kl\":0.02,\"rollout_tok_s\":118.2}\n"
            ),
        )
        .unwrap();
        std::fs::write(
            grpo_dir.join("summary.json"),
            "{\"best_valid_reward\":0.65,\"best_valid_pass_rate\":0.6,\"steps\":2}",
        )
        .unwrap();
        std::fs::write(
            sft_dir.join("metrics.json"),
            "[{\"step\":1,\"train_loss\":2.1,\"valid_loss\":1.9},{\"step\":2,\"train_loss\":1.1,\"valid_loss\":1.2}]",
        )
        .unwrap();
        std::fs::write(
            draft_dir.join("metrics.json"),
            "{\"best_valid_loss\":2.7,\"best_expected_accept\":1.35,\"history\":[{\"epoch\":1,\"valid_loss\":3.5,\"expected_accept\":0.9},{\"epoch\":2,\"valid_loss\":2.7,\"expected_accept\":1.35}]}",
        )
        .unwrap();

        let runs_root = root.clone();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let backend = MockBackend {
                model: "runs-model".to_string(),
                cached_prompt: Vec::new(),
                delay_ms: 0,
            };
            serve_listener_with_options(
                listener,
                move || Ok(backend),
                Some("runs-secret"),
                2,
                Some(6),
                ServeOptions {
                    ui_enabled: true,
                    runs_dir: Some(runs_root),
                },
                None,
            )
            .unwrap();
        });

        let unauth = send_raw_http(port, "GET /ui/runs HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        let list_raw = send_raw_http(
            port,
            "GET /ui/runs HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer runs-secret\r\n\r\n",
        );
        assert!(list_raw.starts_with("HTTP/1.1 200 OK"));
        let (_, list_body) = list_raw.split_once("\r\n\r\n").unwrap();
        let list_json: Value = serde_json::from_str(list_body).unwrap();
        assert_eq!(list_json["enabled"], true);
        assert_eq!(list_json["runs"].as_array().unwrap().len(), 3);

        let grpo_raw = send_raw_http(
            port,
            "GET /ui/runs/grpo_math HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer runs-secret\r\n\r\n",
        );
        assert!(grpo_raw.starts_with("HTTP/1.1 200 OK"));
        let (_, grpo_body) = grpo_raw.split_once("\r\n\r\n").unwrap();
        let grpo_json: Value = serde_json::from_str(grpo_body).unwrap();
        assert_eq!(grpo_json["kind"], "grpo");
        assert_eq!(grpo_json["points"].as_array().unwrap().len(), 2);

        let sft_raw = send_raw_http(
            port,
            "GET /ui/runs/sft_json HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer runs-secret\r\n\r\n",
        );
        assert!(sft_raw.starts_with("HTTP/1.1 200 OK"));
        let (_, sft_body) = sft_raw.split_once("\r\n\r\n").unwrap();
        let sft_json: Value = serde_json::from_str(sft_body).unwrap();
        assert_eq!(sft_json["kind"], "sft");
        assert_eq!(sft_json["points"][1]["valid_loss"], 1.2);

        let draft_raw = send_raw_http(
            port,
            "GET /ui/runs/dflash_adapt HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer runs-secret\r\n\r\n",
        );
        assert!(draft_raw.starts_with("HTTP/1.1 200 OK"));
        let (_, draft_body) = draft_raw.split_once("\r\n\r\n").unwrap();
        let draft_json: Value = serde_json::from_str(draft_body).unwrap();
        assert_eq!(draft_json["kind"], "draft");
        assert_eq!(draft_json["points"][1]["accept"], 1.35);

        let traversal = send_raw_http(
            port,
            "GET /ui/runs/..%2fsecret HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer runs-secret\r\n\r\n",
        );
        assert!(traversal.starts_with("HTTP/1.1 400 Bad Request"));

        server.join().unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn response_format_validation_accepts_valid_and_rejects_invalid() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let backend = MockBackend {
                model: "schema-model".to_string(),
                cached_prompt: Vec::new(),
                delay_ms: 0,
            };
            serve_listener(listener, backend, None, 2, Some(3)).unwrap();
        });

        let bad_body = json!({
            "model": "schema-model",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "unsupported_format"}
        })
        .to_string();
        let bad_response = send_raw_http(
            port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{bad_body}",
                bad_body.len()
            ),
        );
        assert!(bad_response.starts_with("HTTP/1.1 400 Bad Request"));

        let missing_schema_body = json!({
            "model": "schema-model",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema"}
        })
        .to_string();
        let missing_schema = send_raw_http(
            port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{missing_schema_body}",
                missing_schema_body.len()
            ),
        );
        assert!(missing_schema.starts_with("HTTP/1.1 400 Bad Request"));

        let valid_body = json!({
            "model": "schema-model",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            }
        })
        .to_string();
        let valid_response = send_raw_http(
            port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{valid_body}",
                valid_body.len()
            ),
        );
        assert!(valid_response.starts_with("HTTP/1.1 200 OK"));
        server.join().unwrap();
    }

    #[test]
    fn prefix_cache_pool_lru_and_ram_budget_eviction() {
        let mut pool = PrefixCachePool::new(2, 16);
        pool.insert_or_update(PrefixCacheEntry {
            tokens: vec![1, 2, 3],
            bytes: vec![0u8; 8],
            kv_len: 3,
            mtp_kv_len: 0,
            has_mtp: false,
            last_used: 0,
        });
        pool.insert_or_update(PrefixCacheEntry {
            tokens: vec![4, 5],
            bytes: vec![0u8; 8],
            kv_len: 2,
            mtp_kv_len: 0,
            has_mtp: false,
            last_used: 0,
        });
        assert_eq!(pool.entries.len(), 2);
        assert_eq!(pool.used_bytes, 16);

        // Touch [1, 2, 3] so [4, 5] becomes least recently used.
        assert!(pool.find_best_exact_prefix(&[1, 2, 3, 9], false).is_some());
        assert_eq!(pool.hits, 1);

        // Inserting [7, 8] must evict [4, 5], keeping [1, 2, 3].
        pool.insert_or_update(PrefixCacheEntry {
            tokens: vec![7, 8],
            bytes: vec![0u8; 8],
            kv_len: 2,
            mtp_kv_len: 0,
            has_mtp: false,
            last_used: 0,
        });
        assert!(pool.find_best_exact_prefix(&[1, 2, 3, 9], false).is_some());
        assert!(pool.find_best_exact_prefix(&[4, 5, 9], false).is_none());

        // Entry larger than max_bytes is skipped without evicting existing entries.
        pool.insert_or_update(PrefixCacheEntry {
            tokens: vec![9, 9],
            bytes: vec![0u8; 32],
            kv_len: 2,
            mtp_kv_len: 0,
            has_mtp: false,
            last_used: 0,
        });
        assert_eq!(pool.entries.len(), 2);
    }

    #[test]
    fn phase8_prefix_cache_adapter_buckets_isolate_and_preserve_hits() {
        let mut pool = PrefixCachePool::new(4, 1024);
        pool.insert_or_update(PrefixCacheEntry {
            tokens: vec![1, 2, 3],
            bytes: vec![10u8; 8],
            kv_len: 3,
            mtp_kv_len: 0,
            has_mtp: false,
            last_used: 0,
        });
        pool.switch_adapter_tag("coder");
        assert!(pool.find_best_exact_prefix(&[1, 2, 3, 4], false).is_none());
        pool.insert_or_update(PrefixCacheEntry {
            tokens: vec![1, 2, 3],
            bytes: vec![20u8; 8],
            kv_len: 3,
            mtp_kv_len: 0,
            has_mtp: false,
            last_used: 0,
        });
        pool.switch_adapter_tag("base");
        let base_hit = pool.find_best_exact_prefix(&[1, 2, 3, 4], false).unwrap();
        assert_eq!(base_hit.bytes[0], 10);
        pool.switch_adapter_tag("coder");
        let coder_hit = pool.find_best_exact_prefix(&[1, 2, 3, 4], false).unwrap();
        assert_eq!(coder_hit.bytes[0], 20);
        pool.clear_all();
        assert_eq!(pool.used_bytes, 0);
        assert!(pool.entries.is_empty());
    }

    #[test]
    fn serve_interleaved_root_and_subcalls_reuses_host_ram_prefix_cache() {
        let root = std::env::temp_dir().join(format!("swage-serve-rlm-cache-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("model");
        fs::create_dir_all(&model_dir).unwrap();
        let config = crate::qwen35::tests::write_tiny_qwen35_dir_pub(&model_dir, false);
        crate::qwen35::tests::write_tiny_wordlevel_tokenizer_pub(&model_dir, config.vocab_size);
        let raw_config = read_config_value(&model_dir).unwrap();
        let serve_args = ServeArgs {
            base: model_dir.to_string_lossy().to_string(),
            host: "127.0.0.1".into(),
            port: 0,
            max_queue: 8,
            api_key: None,
            allow_unauthenticated: false,
            cors_origin: None,
            model_name: Some("tiny-q35".into()),
            adapter: None,
            revision: None,
            cache_dir: None,
            length: 64,
            max_new_tokens: 4,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 7,
            nf4: false,
            quantize_lm_head: false,
            kv_cache_quant: "bf16".into(),
            cpu_moe_layers: 0,
            paged_kv_pages: 0,
            prefill_chunk_tokens: 512,
            speculative: "none".into(),
            draft_model: None,
            draft_adapter: None,
            draft_tokens: None,
            system: None,
            no_think: true,
            chat_template: "plain".into(),
            backend: "native".into(),
            no_ui: true,
            runs_dir: None,
            prefix_cache_slots: 4,
            prefix_cache_ram_mb: 64,
            prefix_cache_dir: None,
            prefix_cache_disk_gb: 0.0,
            adapter_specs: Vec::new(),
            adapters_dir: None,
            models_dir: None,
            keep_alive: 0,
            mmproj: None,
            max_batch_size: 1,
            batch_wait_ms: 0,
            host_embeddings: false,
            host_layers: None,
            lib_override: None,
        };
        let mut backend = load_qwen35_backend(
            &serve_args,
            &model_dir,
            raw_config,
            "tiny-q35".into(),
            SamplingParams {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                repeat_penalty: 1.0,
                ..SamplingParams::default()
            },
        )
        .unwrap();

        let noop_delta = &mut |_delta: &str| Ok(true);
        let root_req_1: TextCompletionRequest = serde_json::from_value(json!({
            "prompt": "t1 t2 t3 t4",
            "max_tokens": 2,
            "temperature": 0.0
        }))
        .unwrap();
        let sub_req: TextCompletionRequest = serde_json::from_value(json!({
            "prompt": "t9 t10 t11",
            "max_tokens": 2,
            "temperature": 0.0
        }))
        .unwrap();

        let res_1 = backend.complete_text(&root_req_1, "r1", noop_delta).unwrap();
        let _ = backend.complete_text(&sub_req, "sub", noop_delta).unwrap();
        // Turn 2 extends Turn 1 prompt + Turn 1 completion (real multi-turn RLM pattern).
        let root_prompt_2 = format!("t1 t2 t3 t4 {} t5 t6", res_1.raw_completion.trim());
        let root_req_2: TextCompletionRequest = serde_json::from_value(json!({
            "prompt": root_prompt_2,
            "max_tokens": 2,
            "temperature": 0.0
        }))
        .unwrap();
        let res_2 = backend.complete_text(&root_req_2, "r2", noop_delta).unwrap();
        assert!(
            res_2.cached_tokens >= 4,
            "expected root turn 2 to hit host-RAM prefix cache, got cached_tokens={}",
            res_2.cached_tokens
        );
        let stats = backend.live_stats();
        assert!(stats.prefix_cache_hits >= 1);
        assert!(stats.prefix_cache_saves >= 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn serve_concurrent_requests_trigger_micro_batching() {
        struct BatchCountingBackend {
            batched: usize,
        }
        impl ServeBackend for BatchCountingBackend {
            fn model_id(&self) -> &str {
                "mock-batch"
            }
            fn kv_len(&self) -> usize {
                0
            }
            fn max_batch_size(&self) -> usize {
                4
            }
            fn batch_wait_ms(&self) -> u64 {
                120
            }
            fn live_stats(&self) -> ServeLiveStats {
                ServeLiveStats {
                    prefix_cache_slots_used: 0,
                    prefix_cache_ram_bytes: 0,
                    prefix_cache_hits: 0,
                    prefix_cache_saves: 0,
                    batched_requests: self.batched as u64,
                    paged_kv_pages_used: 0,
                    gpu_radix_hits: 0,
                }
            }
            fn health_details(&self) -> Value {
                json!({"status": "ok", "model": "mock-batch"})
            }
            fn complete(
                &mut self,
                _request: &ChatCompletionRequest,
                _request_tag: &str,
                _on_delta: &mut dyn FnMut(&str) -> Result<bool>,
            ) -> std::result::Result<CompletionResult, (u16, &'static str, String)> {
                Ok(CompletionResult {
                    prompt_tokens: 4,
                    cached_tokens: 0,
                    completion_tokens: 2,
                    raw_completion: "single".into(),
                    stop_reason: "eos".into(),
                    expect_think_open: false,
                    decode_seconds: 0.01,
                    logprobs: Vec::new(),
                })
            }
            fn complete_batch(&mut self, items: Vec<BatchRequest>) {
                self.batched += items.len();
                for item in items {
                    if let BatchRequest::Chat { event_tx, .. } = item {
                        let _ = event_tx.send(WorkerEvent::Started {
                            expect_think_open: false,
                        });
                        let _ = event_tx.send(WorkerEvent::Done {
                            result: Ok(CompletionResult {
                                prompt_tokens: 4,
                                cached_tokens: 0,
                                completion_tokens: 2,
                                raw_completion: "batched".into(),
                                stop_reason: "eos".into(),
                                expect_think_open: false,
                                decode_seconds: 0.01,
                                logprobs: Vec::new(),
                            }),
                            kv_len: 6,
                        });
                    }
                }
            }
        }

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            serve_listener(
                listener,
                BatchCountingBackend { batched: 0 },
                None,
                8,
                Some(4),
            )
            .unwrap();
        });
        thread::sleep(Duration::from_millis(30));

        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false
        })
        .to_string();
        let raw_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let client_a = thread::spawn({
            let payload = raw_req.clone();
            move || send_raw_http(port, &payload)
        });
        let client_b = thread::spawn({
            let payload = raw_req.clone();
            move || send_raw_http(port, &payload)
        });
        let client_c = thread::spawn(move || send_raw_http(port, &raw_req));
        for handle in [client_a, client_b, client_c] {
            let reply = handle.join().unwrap();
            assert!(reply.contains("batched"), "expected batched response, got {reply}");
        }
        let health = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"batched_requests\":3") || health.contains("\"batched_requests\":2"));
        server.join().unwrap();
    }

    #[test]
    fn resolve_serve_quantize_lm_head_keeps_bf16_for_adapters_by_default() {
        assert!(resolve_serve_quantize_lm_head(true, false, false, false));
        assert!(!resolve_serve_quantize_lm_head(false, false, false, false));
        assert!(!resolve_serve_quantize_lm_head(true, false, true, false));
        assert!(!resolve_serve_quantize_lm_head(true, true, false, false));
        assert!(resolve_serve_quantize_lm_head(true, true, false, true));
        assert!(!resolve_serve_quantize_lm_head(false, true, false, true));
    }

    #[test]
    fn client_disconnect_errors_are_classified_cleanly() {
        for kind in [
            std::io::ErrorKind::ConnectionAborted,
            std::io::ErrorKind::ConnectionReset,
            std::io::ErrorKind::BrokenPipe,
            std::io::ErrorKind::UnexpectedEof,
        ] {
            let err: anyhow::Error = std::io::Error::new(kind, "peer gone").into();
            assert!(is_client_disconnect_error(&err.context("writing response")));
        }
        let invalid: anyhow::Error =
            std::io::Error::new(std::io::ErrorKind::InvalidData, "bad frame").into();
        assert!(!is_client_disconnect_error(&invalid));
        assert!(!is_client_disconnect_error(&anyhow::anyhow!("internal failure")));
    }

    #[test]
    fn compat_endpoints_messages_responses_metrics_tokenize_and_multi_n_work() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            serve_listener(
                listener,
                MockBackend {
                    model: "mock".to_string(),
                    cached_prompt: Vec::new(),
                    delay_ms: 0,
                },
                Some("secret-key"),
                8,
                Some(9),
            )
            .unwrap();
        });

        let anth_body = json!({
            "model": "mock",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let anth_req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            anth_body.len(),
            anth_body
        );
        let anth_reply = send_raw_http(port, &anth_req);
        assert!(anth_reply.starts_with("HTTP/1.1 200 OK"), "{anth_reply}");
        assert!(anth_reply.contains("\"type\":\"message\""), "{anth_reply}");

        let anth_sse_body = json!({
            "model": "mock",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let anth_sse_req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            anth_sse_body.len(),
            anth_sse_body
        );
        let anth_sse = send_raw_http(port, &anth_sse_req);
        assert!(anth_sse.contains("event: message_start"), "{anth_sse}");
        assert!(anth_sse.contains("event: content_block_delta"), "{anth_sse}");
        assert!(anth_sse.contains("event: message_stop"), "{anth_sse}");

        let resp_body = json!({
            "model": "mock",
            "input": "hello"
        })
        .to_string();
        let resp_req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            resp_body.len(),
            resp_body
        );
        let resp_reply = send_raw_http(port, &resp_req);
        assert!(resp_reply.contains("\"object\":\"response\""), "{resp_reply}");

        let multi_body = json!({
            "model": "mock",
            "n": 2,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let multi_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            multi_body.len(),
            multi_body
        );
        let multi_reply = send_raw_http(port, &multi_req);
        assert!(multi_reply.contains("\"index\":0"), "{multi_reply}");
        assert!(multi_reply.contains("\"index\":1"), "{multi_reply}");

        let bad_auth = send_raw_http(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(bad_auth.starts_with("HTTP/1.1 401"), "{bad_auth}");

        let metrics = send_raw_http(
            port,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\n\r\n",
        );
        assert!(metrics.starts_with("HTTP/1.1 200 OK"), "{metrics}");
        assert!(metrics.contains("swage_requests_total"), "{metrics}");

        let tok_body = json!({"content": "hi"}).to_string();
        let tok_req = format!(
            "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            tok_body.len(),
            tok_body
        );
        let tok_reply = send_raw_http(port, &tok_req);
        assert!(tok_reply.starts_with("HTTP/1.1 501"), "{tok_reply}");

        let emb_body = json!({"input": ["hello", "world"]}).to_string();
        let emb_req = format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            emb_body.len(),
            emb_body
        );
        let emb_reply = send_raw_http(port, &emb_req);
        assert!(emb_reply.starts_with("HTTP/1.1 501"), "{emb_reply}");

        let rerank_body = json!({"query": "rust", "documents": ["a", "b"]}).to_string();
        let rerank_req = format!(
            "POST /v1/rerank HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rerank_body.len(),
            rerank_body
        );
        let rerank_reply = send_raw_http(port, &rerank_req);
        assert!(rerank_reply.starts_with("HTTP/1.1 501"), "{rerank_reply}");

        server.join().unwrap();
    }
}
