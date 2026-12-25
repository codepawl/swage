//! Streaming DiLoCo coordinator and asynchronous worker over LAN or Tailscale.
//!
//! Uses only std::net + ureq + half + sha2 so zero new crates are added.
//! Wire-compatible with `native/diloco.py`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use half::bf16;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::decoder::Decoder;
use crate::qwen35::Qwen35Model;

pub trait TrainableParamStore {
    fn trainable_count(&self) -> usize;
    fn read_trainable_slice(&self, offset: usize, count: usize) -> Result<Vec<f32>>;
    fn write_trainable_slice(&self, offset: usize, data: &[f32]) -> Result<()>;
}

impl TrainableParamStore for Decoder {
    fn trainable_count(&self) -> usize {
        self.trainable_count
    }

    fn read_trainable_slice(&self, offset: usize, count: usize) -> Result<Vec<f32>> {
        Decoder::read_trainable_slice(self, offset, count)
    }

    fn write_trainable_slice(&self, offset: usize, data: &[f32]) -> Result<()> {
        Decoder::write_trainable_slice(self, offset, data)
    }
}

impl TrainableParamStore for Qwen35Model {
    fn trainable_count(&self) -> usize {
        self.lora_count()
    }

    fn read_trainable_slice(&self, offset: usize, count: usize) -> Result<Vec<f32>> {
        self.read_lora_slice(offset, count)
    }

    fn write_trainable_slice(&self, offset: usize, data: &[f32]) -> Result<()> {
        self.write_lora_slice(offset, data)
    }
}

const MAX_BODY_BYTES: usize = 256 * 1024 * 1024;

pub fn fragment_range(trainable_count: usize, fragments: usize, index: usize) -> Result<(usize, usize)> {
    if fragments == 0 || index >= fragments || trainable_count < fragments {
        bail!("Invalid fragment partition arguments");
    }
    let base = trainable_count / fragments;
    let remainder = trainable_count % fragments;
    let offset = index * base + index.min(remainder);
    let length = base + usize::from(index < remainder);
    Ok((offset, length))
}

pub fn trigger_fragment(step: usize, sync_every: usize, fragments: usize) -> Option<usize> {
    if step == 0 || sync_every == 0 || fragments == 0 {
        return None;
    }
    if sync_every < fragments {
        if step % sync_every != 0 {
            return None;
        }
        return Some(((step / sync_every) - 1) % fragments);
    }
    let cycle_position = ((step - 1) % sync_every) + 1;
    (0..fragments).find(|&fragment_index| ((fragment_index + 1) * sync_every) / fragments == cycle_position)
}

#[derive(Serialize)]
struct FingerprintPayload<'a> {
    alpha: f64,
    dims: &'a [usize],
    targets: &'a [String],
}

pub fn model_fingerprint(dims: &[usize], targets: &[String], alpha: f64) -> String {
    let payload = FingerprintPayload {
        alpha,
        dims,
        targets,
    };
    let canonical = serde_json::to_string(&payload).expect("valid fingerprint payload");
    let digest = Sha256::digest(canonical.as_bytes());
    hex::encode(digest)
}

pub fn encode_tensor(values: &[f32], quant: &str) -> Result<Vec<u8>> {
    if values.iter().any(|value| !value.is_finite()) {
        bail!("Nonfinite tensor cannot be transferred");
    }
    match quant {
        "bf16" => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &value in values {
                out.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
            Ok(out)
        }
        "fp32" => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("Unsupported DiLoCo quantization: {other}"),
    }
}

pub fn decode_tensor(raw: &[u8], count: usize, quant: &str) -> Result<Vec<f32>> {
    let decoded = match quant {
        "bf16" => {
            let expected = count * 2;
            if raw.len() != expected {
                bail!("Expected {expected} bf16 bytes, got {}", raw.len());
            }
            raw.chunks_exact(2)
                .map(|bytes| bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
                .collect::<Vec<f32>>()
        }
        "fp32" => {
            let expected = count * 4;
            if raw.len() != expected {
                bail!("Expected {expected} fp32 bytes, got {}", raw.len());
            }
            raw.chunks_exact(4)
                .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect::<Vec<f32>>()
        }
        other => bail!("Unsupported DiLoCo quantization: {other}"),
    };
    if decoded.iter().any(|value| !value.is_finite()) {
        bail!("Received nonfinite tensor values");
    }
    Ok(decoded)
}

pub fn resolve_token(explicit: Option<&str>) -> Option<String> {
    if let Some(token) = explicit {
        if !token.is_empty() {
            return Some(token.to_string());
        }
    }
    env::var("SWAGE_DILOCO_TOKEN")
        .ok()
        .filter(|value| !value.is_empty())
}

fn constant_time_eq(left: &str, right: &str) -> bool {
    let left_bytes = left.as_bytes();
    let right_bytes = right.as_bytes();
    if left_bytes.len() != right_bytes.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&lhs, &rhs) in left_bytes.iter().zip(right_bytes.iter()) {
        diff |= lhs ^ rhs;
    }
    diff == 0
}

fn tokens_match(provided: Option<&str>, expected: Option<&str>) -> bool {
    let Some(expected_token) = expected else {
        return true;
    };
    let Some(provided_token) = provided else {
        return false;
    };
    constant_time_eq(provided_token, expected_token)
}

#[derive(Debug, Clone)]
pub struct CoordinatorConfig {
    pub expected_workers: usize,
    pub fragments: usize,
    pub outer_lr: f64,
    pub outer_momentum: f64,
    pub quorum: usize,
    pub staleness_decay: f64,
    pub token: Option<String>,
    pub quiet: bool,
}

#[derive(Debug)]
struct ProtocolError {
    status: u16,
    message: String,
}

impl ProtocolError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

struct WorkerRecord {
    syncs: usize,
}

struct RoundState {
    round_id: usize,
    pending: Vec<(f32, Vec<f32>)>,
    completed: BTreeMap<usize, (Vec<f32>, usize)>,
}

struct FragmentRound {
    state: Mutex<RoundState>,
    ready: Condvar,
}

impl FragmentRound {
    fn new() -> Self {
        Self {
            state: Mutex::new(RoundState {
                round_id: 0,
                pending: Vec::new(),
                completed: BTreeMap::new(),
            }),
            ready: Condvar::new(),
        }
    }
}

struct InnerState {
    theta: Option<Vec<f32>>,
    momentum: Vec<f32>,
    trainable_count: usize,
    fingerprint: String,
    fragments: usize,
    versions: Vec<usize>,
    rounds: Vec<Arc<FragmentRound>>,
    workers: Vec<WorkerRecord>,
    total_syncs: usize,
    total_bytes_in: usize,
    total_bytes_out: usize,
}

pub struct DilocoState {
    config: CoordinatorConfig,
    inner: Mutex<InnerState>,
}

impl DilocoState {
    pub fn new(config: CoordinatorConfig) -> Result<Self> {
        if config.expected_workers == 0 {
            bail!("expected_workers must be positive");
        }
        if !config.outer_lr.is_finite() || config.outer_lr <= 0.0 {
            bail!("outer_lr must be finite and positive");
        }
        if !config.outer_momentum.is_finite() || !(0.0..1.0).contains(&config.outer_momentum) {
            bail!("outer_momentum must lie in [0, 1)");
        }
        if config.quorum == 0 {
            bail!("quorum must be positive");
        }
        if !config.staleness_decay.is_finite() || config.staleness_decay < 0.0 {
            bail!("staleness_decay must be finite and nonnegative");
        }
        Ok(Self {
            config,
            inner: Mutex::new(InnerState {
                theta: None,
                momentum: Vec::new(),
                trainable_count: 0,
                fingerprint: String::new(),
                fragments: 0,
                versions: Vec::new(),
                rounds: Vec::new(),
                workers: Vec::new(),
                total_syncs: 0,
                total_bytes_in: 0,
                total_bytes_out: 0,
            }),
        })
    }

    fn apply_nesterov_locked(
        &self,
        inner: &mut InnerState,
        fragment_index: usize,
        gradient: &[f32],
    ) -> Result<(Vec<f32>, usize), ProtocolError> {
        let (offset, length) = fragment_range(inner.trainable_count, inner.fragments, fragment_index)
            .map_err(|err| ProtocolError::new(400, err.to_string()))?;
        let outer_lr = self.config.outer_lr as f32;
        let outer_momentum = self.config.outer_momentum as f32;
        let momentum_slice = &mut inner.momentum[offset..offset + length];
        let theta_slice = &mut inner.theta.as_mut().unwrap()[offset..offset + length];
        for ((theta_val, mom_val), &grad_val) in theta_slice
            .iter_mut()
            .zip(momentum_slice.iter_mut())
            .zip(gradient.iter())
        {
            *mom_val = outer_momentum * (*mom_val) + grad_val;
            *theta_val -= outer_lr * (grad_val + outer_momentum * (*mom_val));
            if !theta_val.is_finite() {
                return Err(ProtocolError::new(
                    400,
                    "Outer Nesterov update produced nonfinite weights",
                ));
            }
        }
        inner.versions[fragment_index] += 1;
        inner.total_syncs += 1;
        Ok((theta_slice.to_vec(), inner.versions[fragment_index]))
    }

    fn register(
        &self,
        trainable_count: usize,
        fingerprint: &str,
        requested_fragments: usize,
        initial: Vec<f32>,
    ) -> Result<(usize, usize, usize, usize, Vec<usize>, Vec<f32>), ProtocolError> {
        if trainable_count == 0 || initial.len() != trainable_count {
            return Err(ProtocolError::new(400, "Invalid initial trainable weight shape"));
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.theta.is_none() {
            let chosen_fragments = if self.config.fragments > 0 {
                self.config.fragments.min(trainable_count).max(1)
            } else {
                requested_fragments.min(trainable_count).max(1)
            };
            inner.trainable_count = trainable_count;
            inner.fingerprint = fingerprint.to_string();
            inner.fragments = chosen_fragments;
            inner.momentum = vec![0.0f32; trainable_count];
            inner.theta = Some(initial);
            inner.versions = vec![0usize; chosen_fragments];
            inner.rounds = (0..chosen_fragments)
                .map(|_| Arc::new(FragmentRound::new()))
                .collect();
        } else {
            if trainable_count != inner.trainable_count {
                return Err(ProtocolError::new(
                    409,
                    format!(
                        "Trainable parameter mismatch: worker={trainable_count}, coordinator={}",
                        inner.trainable_count
                    ),
                ));
            }
            if fingerprint != inner.fingerprint {
                return Err(ProtocolError::new(409, "Model fingerprint mismatch with coordinator"));
            }
        }
        let worker_id = inner.workers.len();
        let shard_count = self.config.expected_workers.max(1);
        let shard_index = worker_id % shard_count;
        inner.workers.push(WorkerRecord { syncs: 0 });
        Ok((
            worker_id,
            shard_index,
            shard_count,
            inner.fragments,
            inner.versions.clone(),
            inner.theta.clone().unwrap(),
        ))
    }

    fn apply_sync(
        &self,
        worker_id: usize,
        fragment_index: usize,
        base_version: usize,
        delta: Vec<f32>,
        bytes_in: usize,
        quant: &str,
    ) -> Result<(Vec<f32>, usize, usize, f64, usize), ProtocolError> {
        let (expected_length, fragment_round, fragments) = {
            let inner = self.inner.lock().unwrap();
            if worker_id >= inner.workers.len() {
                return Err(ProtocolError::new(400, format!("Unknown worker_id {worker_id}")));
            }
            if fragment_index >= inner.fragments {
                return Err(ProtocolError::new(
                    400,
                    format!("Invalid fragment index {fragment_index}"),
                ));
            }
            let (_, length) = fragment_range(inner.trainable_count, inner.fragments, fragment_index)
                .map_err(|err| ProtocolError::new(400, err.to_string()))?;
            (length, inner.rounds[fragment_index].clone(), inner.fragments)
        };
        if delta.len() != expected_length || delta.iter().any(|value| !value.is_finite()) {
            return Err(ProtocolError::new(400, "Invalid or nonfinite fragment delta"));
        }
        let bytes_out = expected_length * if quant == "bf16" { 2 } else { 4 };
        if self.config.quorum <= 1 {
            let mut inner = self.inner.lock().unwrap();
            let staleness = inner.versions[fragment_index].saturating_sub(base_version);
            let weight = (1.0 / (1.0 + self.config.staleness_decay * staleness as f64)) as f32;
            let gradient: Vec<f32> = delta.iter().map(|&value| value * weight).collect();
            let (updated, new_version) =
                self.apply_nesterov_locked(&mut inner, fragment_index, &gradient)?;
            inner.workers[worker_id].syncs += 1;
            inner.total_bytes_in += bytes_in;
            inner.total_bytes_out += bytes_out;
            return Ok((updated, new_version, staleness, 0.0, fragments));
        }

        let started = Instant::now();
        let mut round = fragment_round.state.lock().unwrap();
        let my_round = round.round_id;
        let (staleness, weight) = {
            let mut inner = self.inner.lock().unwrap();
            let stale = inner.versions[fragment_index].saturating_sub(base_version);
            let factor = (1.0 / (1.0 + self.config.staleness_decay * stale as f64)) as f32;
            inner.workers[worker_id].syncs += 1;
            inner.total_bytes_in += bytes_in;
            inner.total_bytes_out += bytes_out;
            (stale, factor)
        };
        round.pending.push((weight, delta));
        let (updated, new_version) = if round.pending.len() >= self.config.quorum {
            let total_weight: f32 = round.pending.iter().map(|(factor, _)| *factor).sum();
            let mut combined = vec![0.0f32; expected_length];
            for (factor, slice) in round.pending.drain(..) {
                let scale = factor / total_weight;
                for (dst, &src) in combined.iter_mut().zip(slice.iter()) {
                    *dst += src * scale;
                }
            }
            let result = {
                let mut inner = self.inner.lock().unwrap();
                self.apply_nesterov_locked(&mut inner, fragment_index, &combined)?
            };
            round.completed.insert(my_round, result.clone());
            round.round_id += 1;
            if round.completed.len() > 16 {
                let oldest = round.round_id.saturating_sub(17);
                round.completed.remove(&oldest);
            }
            fragment_round.ready.notify_all();
            result
        } else {
            loop {
                if let Some(result) = round.completed.get(&my_round) {
                    break result.clone();
                }
                let (next_round, _) = fragment_round
                    .ready
                    .wait_timeout(round, Duration::from_secs(30))
                    .unwrap();
                round = next_round;
            }
        };
        let wait_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok((updated, new_version, staleness, wait_ms, fragments))
    }

    fn health(&self) -> Value {
        let inner = self.inner.lock().unwrap();
        json!({
            "ok": true,
            "workers": inner.workers.len(),
            "expected_workers": self.config.expected_workers,
            "trainable_count": inner.trainable_count,
            "fragments": inner.fragments,
            "quorum": self.config.quorum,
            "outer_lr": self.config.outer_lr,
            "outer_momentum": self.config.outer_momentum,
            "versions": inner.versions,
            "total_syncs": inner.total_syncs,
            "total_bytes_in": inner.total_bytes_in,
            "total_bytes_out": inner.total_bytes_out,
        })
    }
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let bytes_read = reader.read_line(&mut request_line)?;
    if bytes_read == 0 {
        return Ok(None);
    }
    let mut parts = request_line.trim_end().split_whitespace();
    let method = parts.next().context("Missing HTTP method")?.to_string();
    let path = parts.next().context("Missing HTTP path")?.to_string();
    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    if content_length > MAX_BODY_BYTES {
        bail!("Request body exceeds maximum size");
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        409 => "Conflict",
        _ => "Internal Server Error",
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) -> Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        status_text(status),
        body.len(),
    );
    for (name, value) in extra_headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn write_json_response(stream: &mut TcpStream, status: u16, payload: Value) -> Result<()> {
    let body = serde_json::to_vec(&payload)?;
    write_http_response(stream, status, "application/json", &[], &body)
}

fn header_usize(headers: &HashMap<String, String>, name: &str) -> Result<usize, ProtocolError> {
    let raw = headers
        .get(name)
        .ok_or_else(|| ProtocolError::new(400, format!("Missing header {name}")))?;
    raw.parse::<usize>()
        .map_err(|_| ProtocolError::new(400, format!("Invalid integer header {name}")))
}

fn handle_connection(
    mut stream: TcpStream,
    state: Arc<DilocoState>,
    stop_flag: Arc<AtomicBool>,
) {
    let Ok(Some(request)) = read_http_request(&mut stream) else {
        return;
    };
    let provided_token = request.headers.get("x-swage-token").map(String::as_str);
    if !tokens_match(provided_token, state.config.token.as_deref()) {
        let _ = write_json_response(&mut stream, 401, json!({"ok": false, "error": "Unauthorized"}));
        return;
    }
    let result: Result<(), ProtocolError> = (|| {
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/health") => {
                let _ = write_json_response(&mut stream, 200, state.health());
                Ok(())
            }
            ("POST", "/shutdown") => {
                if state.config.token.is_none() {
                    let is_loopback = stream
                        .peer_addr()
                        .map(|addr| addr.ip().is_loopback())
                        .unwrap_or(false);
                    if !is_loopback {
                        let _ = write_json_response(
                            &mut stream,
                            403,
                            json!({"ok": false, "error": "Unauthenticated /shutdown is restricted to loopback"}),
                        );
                        return Ok(());
                    }
                }
                stop_flag.store(true, Ordering::SeqCst);
                let _ = write_json_response(&mut stream, 200, json!({"ok": true, "stopping": true}));
                Ok(())
            }
            ("POST", "/register") => {
                let worker_name = request
                    .headers
                    .get("x-swage-worker")
                    .map(String::as_str)
                    .unwrap_or("worker");
                let trainable_count = header_usize(&request.headers, "x-swage-trainable")?;
                let fingerprint = request
                    .headers
                    .get("x-swage-fingerprint")
                    .ok_or_else(|| ProtocolError::new(400, "Missing header x-swage-fingerprint"))?;
                let requested_fragments = request
                    .headers
                    .get("x-swage-fragments")
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(4);
                let quant = request
                    .headers
                    .get("x-swage-quant")
                    .map(|value| value.to_ascii_lowercase())
                    .unwrap_or_else(|| "bf16".to_string());
                let initial = decode_tensor(&request.body, trainable_count, &quant)
                    .map_err(|err| ProtocolError::new(400, err.to_string()))?;
                let (worker_id, shard_index, shard_count, fragments, versions, theta) =
                    state.register(trainable_count, fingerprint, requested_fragments, initial)?;
                let response_body = encode_tensor(&theta, &quant)
                    .map_err(|err| ProtocolError::new(400, err.to_string()))?;
                if !state.config.quiet {
                    eprintln!(
                        "[diloco] Worker {worker_id} ({worker_name}) registered: shard {shard_index}/{shard_count}, {trainable_count} params, {fragments} fragments."
                    );
                }
                let versions_text = versions
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = write_http_response(
                    &mut stream,
                    200,
                    "application/octet-stream",
                    &[
                        ("X-Swage-Worker-Id", worker_id.to_string()),
                        ("X-Swage-Shard-Index", shard_index.to_string()),
                        ("X-Swage-Shard-Count", shard_count.to_string()),
                        ("X-Swage-Fragments", fragments.to_string()),
                        ("X-Swage-Versions", versions_text),
                        ("X-Swage-Quant", quant),
                    ],
                    &response_body,
                );
                Ok(())
            }
            ("POST", "/sync") => {
                let worker_id = header_usize(&request.headers, "x-swage-worker-id")?;
                let fragment_index = header_usize(&request.headers, "x-swage-fragment")?;
                let base_version = header_usize(&request.headers, "x-swage-base-version")?;
                let quant = request
                    .headers
                    .get("x-swage-quant")
                    .map(|value| value.to_ascii_lowercase())
                    .unwrap_or_else(|| "bf16".to_string());
                let expected_length = {
                    let inner = state.inner.lock().unwrap();
                    if inner.theta.is_none() || fragment_index >= inner.fragments {
                        return Err(ProtocolError::new(400, "Invalid fragment index"));
                    }
                    fragment_range(inner.trainable_count, inner.fragments, fragment_index)
                        .map_err(|err| ProtocolError::new(400, err.to_string()))?
                        .1
                };
                let delta = decode_tensor(&request.body, expected_length, &quant)
                    .map_err(|err| ProtocolError::new(400, err.to_string()))?;
                let (updated, new_version, staleness, wait_ms, total_fragments) = state.apply_sync(
                    worker_id,
                    fragment_index,
                    base_version,
                    delta,
                    request.body.len(),
                    &quant,
                )?;
                let response_body = encode_tensor(&updated, &quant)
                    .map_err(|err| ProtocolError::new(400, err.to_string()))?;
                if !state.config.quiet {
                    eprintln!(
                        "[diloco] sync w={worker_id} frag={fragment_index}/{total_fragments} v={base_version}->{new_version} stale={staleness} bytes={}/{} wait={wait_ms:.1}ms",
                        request.body.len(),
                        response_body.len(),
                    );
                }
                let _ = write_http_response(
                    &mut stream,
                    200,
                    "application/octet-stream",
                    &[
                        ("X-Swage-Fragment", fragment_index.to_string()),
                        ("X-Swage-Version", new_version.to_string()),
                        ("X-Swage-Staleness", staleness.to_string()),
                        ("X-Swage-Wait-Ms", format!("{wait_ms:.3}")),
                        ("X-Swage-Quant", quant),
                    ],
                    &response_body,
                );
                Ok(())
            }
            _ => {
                let _ = write_json_response(&mut stream, 404, json!({"ok": false, "error": "Not found"}));
                Ok(())
            }
        }
    })();
    if let Err(error) = result {
        let _ = write_json_response(
            &mut stream,
            error.status,
            json!({"ok": false, "error": error.message}),
        );
    }
}

pub struct CoordinatorHandle {
    address: std::net::SocketAddr,
    stop_flag: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl CoordinatorHandle {
    pub fn url(&self) -> String {
        format!("http://{}", self.address)
    }

    pub fn shutdown(mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.address);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

pub fn start_coordinator_background(
    bind: &str,
    config: CoordinatorConfig,
) -> Result<CoordinatorHandle> {
    let listener = TcpListener::bind(bind)
        .with_context(|| format!("Failed to bind DiLoCo coordinator at {bind}"))?;
    let address = listener.local_addr()?;
    listener.set_nonblocking(true)?;
    let state = Arc::new(DilocoState::new(config)?);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let thread_stop = stop_flag.clone();
    let join = thread::spawn(move || {
        while !thread_stop.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let worker_state = state.clone();
                    let worker_stop = thread_stop.clone();
                    thread::spawn(move || handle_connection(stream, worker_state, worker_stop));
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });
    Ok(CoordinatorHandle {
        address,
        stop_flag,
        join: Some(join),
    })
}

pub fn serve_coordinator(
    bind: &str,
    config: CoordinatorConfig,
    allow_unauthenticated: bool,
) -> Result<()> {
    let state = Arc::new(DilocoState::new(config)?);
    let listener = TcpListener::bind(bind)
        .with_context(|| format!("Failed to bind DiLoCo coordinator at {bind}"))?;
    let address = listener.local_addr()?;
    if !address.ip().is_loopback() && state.config.token.is_none() && !allow_unauthenticated {
        bail!(
            "Refusing to bind DiLoCo coordinator on non-loopback address `{bind}` without --token (or SWAGE_DILOCO_TOKEN). Pass --allow-unauthenticated to override."
        );
    }
    listener.set_nonblocking(true)?;
    let auth_state = if state.config.token.is_some() { "on" } else { "off" };
    eprintln!(
        "[diloco] Coordinator listening on http://{address} (workers={}, fragments={}, quorum={}, outer_lr={}, outer_momentum={}, auth={auth_state}).",
        state.config.expected_workers,
        state.config.fragments,
        state.config.quorum,
        state.config.outer_lr,
        state.config.outer_momentum,
    );
    eprintln!(
        "[diloco] Start workers with: swage train <base> <train> <valid> <out> --fit --rank 16 --diloco http://{address}"
    );
    let stop_flag = Arc::new(AtomicBool::new(false));
    while !stop_flag.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let worker_state = state.clone();
                let worker_stop = stop_flag.clone();
                thread::spawn(move || handle_connection(stream, worker_state, worker_stop));
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

struct SyncJob {
    fragment_index: usize,
    base_version: usize,
    delta: Vec<f32>,
    steps: usize,
    submitted_step: usize,
}

struct SyncResponse {
    updated_global: Vec<f32>,
    new_version: usize,
    bytes_sent: usize,
    bytes_recv: usize,
    elapsed_ms: f64,
}

struct SyncOutcome {
    fragment_index: usize,
    submitted_step: usize,
    result: Result<SyncResponse>,
}

pub struct DilocoWorker {
    url: String,
    sync_every: usize,
    requested_fragments: usize,
    alpha: f64,
    quant: String,
    overlap: bool,
    token: Option<String>,
    worker_name: String,
    agent: ureq::Agent,
    worker_id: usize,
    shard_index: usize,
    shard_count: usize,
    trainable_count: usize,
    fragments: usize,
    anchors: Vec<Vec<f32>>,
    versions: Vec<usize>,
    last_sync_step: Vec<usize>,
    in_flight: HashSet<usize>,
    job_tx: Option<Sender<Option<SyncJob>>>,
    result_rx: Option<Receiver<SyncOutcome>>,
    io_thread: Option<JoinHandle<()>>,
    syncs: usize,
    bytes_sent: usize,
    bytes_recv: usize,
    total_sync_ms: f64,
    overlap_saved_ms: f64,
}

fn post_sync_request(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    worker_id: usize,
    trainable_count: usize,
    fragments: usize,
    quant: &str,
    job: &SyncJob,
) -> Result<SyncResponse> {
    let payload = encode_tensor(&job.delta, quant)?;
    let started = Instant::now();
    let mut request = agent
        .post(&format!("{url}/sync"))
        .set("Content-Type", "application/octet-stream")
        .set("X-Swage-Worker-Id", &worker_id.to_string())
        .set("X-Swage-Fragment", &job.fragment_index.to_string())
        .set("X-Swage-Base-Version", &job.base_version.to_string())
        .set("X-Swage-Steps", &job.steps.to_string())
        .set("X-Swage-Quant", quant);
    if let Some(secret) = token {
        request = request.set("X-Swage-Token", secret);
    }
    let response = request
        .send_bytes(&payload)
        .map_err(|err| anyhow::anyhow!("DiLoCo coordinator /sync failed: {err}"))?;
    let new_version: usize = response
        .header("X-Swage-Version")
        .context("Missing X-Swage-Version header")?
        .parse()?;
    let mut response_body = Vec::new();
    response.into_reader().read_to_end(&mut response_body)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let (_, expected_length) = fragment_range(trainable_count, fragments, job.fragment_index)?;
    let updated_global = decode_tensor(&response_body, expected_length, quant)?;
    Ok(SyncResponse {
        updated_global,
        new_version,
        bytes_sent: payload.len(),
        bytes_recv: response_body.len(),
        elapsed_ms,
    })
}

impl DilocoWorker {
    pub fn new(
        url: &str,
        sync_every: usize,
        fragments: usize,
        alpha: f64,
        quant: &str,
        overlap: bool,
        token: Option<String>,
    ) -> Result<Self> {
        if sync_every == 0 {
            bail!("--diloco-sync-every must be positive");
        }
        if fragments == 0 {
            bail!("--diloco-fragments must be positive");
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
            bail!("--diloco-alpha must lie in (0, 1]");
        }
        if !matches!(quant, "bf16" | "fp32") {
            bail!("--diloco-quant must be bf16 or fp32");
        }
        let worker_name = env::var("COMPUTERNAME")
            .or_else(|_| env::var("HOSTNAME"))
            .unwrap_or_else(|_| "worker".to_string());
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(120))
            .build();
        Ok(Self {
            url: url.trim_end_matches('/').to_string(),
            sync_every,
            requested_fragments: fragments,
            alpha,
            quant: quant.to_string(),
            overlap,
            token: token.filter(|value| !value.is_empty()),
            worker_name,
            agent,
            worker_id: 0,
            shard_index: 0,
            shard_count: 1,
            trainable_count: 0,
            fragments: 1,
            anchors: Vec::new(),
            versions: Vec::new(),
            last_sync_step: Vec::new(),
            in_flight: HashSet::new(),
            job_tx: None,
            result_rx: None,
            io_thread: None,
            syncs: 0,
            bytes_sent: 0,
            bytes_recv: 0,
            total_sync_ms: 0.0,
            overlap_saved_ms: 0.0,
        })
    }

    pub fn register<M: TrainableParamStore>(
        &mut self,
        model: &M,
        fingerprint: &str,
    ) -> Result<(usize, usize)> {
        self.trainable_count = model.trainable_count();
        let initial = model.read_trainable_slice(0, self.trainable_count)?;
        let payload = encode_tensor(&initial, &self.quant)?;
        let mut request = self
            .agent
            .post(&format!("{}/register", self.url))
            .set("Content-Type", "application/octet-stream")
            .set("X-Swage-Worker", &self.worker_name)
            .set("X-Swage-Trainable", &self.trainable_count.to_string())
            .set("X-Swage-Fingerprint", fingerprint)
            .set("X-Swage-Fragments", &self.requested_fragments.to_string())
            .set("X-Swage-Quant", &self.quant);
        if let Some(ref secret) = self.token {
            request = request.set("X-Swage-Token", secret);
        }
        let response = request
            .send_bytes(&payload)
            .map_err(|err| anyhow::anyhow!("DiLoCo coordinator /register failed: {err}"))?;
        self.worker_id = response
            .header("X-Swage-Worker-Id")
            .context("Missing X-Swage-Worker-Id")?
            .parse()?;
        self.shard_index = response
            .header("X-Swage-Shard-Index")
            .context("Missing X-Swage-Shard-Index")?
            .parse()?;
        self.shard_count = response
            .header("X-Swage-Shard-Count")
            .context("Missing X-Swage-Shard-Count")?
            .parse()?;
        let coordinator_fragments: usize = response
            .header("X-Swage-Fragments")
            .context("Missing X-Swage-Fragments")?
            .parse()?;
        self.fragments = coordinator_fragments.min(self.trainable_count).max(1);
        let versions_header = response.header("X-Swage-Versions").unwrap_or("");
        let parsed_versions: Vec<usize> = versions_header
            .split(',')
            .filter(|part| !part.is_empty())
            .filter_map(|part| part.parse::<usize>().ok())
            .collect();
        self.versions = if parsed_versions.len() == self.fragments {
            parsed_versions
        } else {
            vec![0usize; self.fragments]
        };
        let mut response_body = Vec::new();
        response.into_reader().read_to_end(&mut response_body)?;
        let canonical = decode_tensor(&response_body, self.trainable_count, &self.quant)?;
        model.write_trainable_slice(0, &canonical)?;
        self.anchors.clear();
        for fragment_index in 0..self.fragments {
            let (offset, length) =
                fragment_range(self.trainable_count, self.fragments, fragment_index)?;
            self.anchors
                .push(canonical[offset..offset + length].to_vec());
        }
        self.last_sync_step = vec![0usize; self.fragments];
        self.bytes_sent += payload.len();
        self.bytes_recv += response_body.len();
        if self.overlap && self.io_thread.is_none() {
            let (job_tx, job_rx) = mpsc::channel::<Option<SyncJob>>();
            let (result_tx, result_rx) = mpsc::channel::<SyncOutcome>();
            let agent = self.agent.clone();
            let url = self.url.clone();
            let token = self.token.clone();
            let worker_id = self.worker_id;
            let trainable_count = self.trainable_count;
            let fragments = self.fragments;
            let quant = self.quant.clone();
            let join = thread::spawn(move || {
                while let Ok(Some(job)) = job_rx.recv() {
                    let result = post_sync_request(
                        &agent,
                        &url,
                        token.as_deref(),
                        worker_id,
                        trainable_count,
                        fragments,
                        &quant,
                        &job,
                    );
                    let _ = result_tx.send(SyncOutcome {
                        fragment_index: job.fragment_index,
                        submitted_step: job.submitted_step,
                        result,
                    });
                }
            });
            self.job_tx = Some(job_tx);
            self.result_rx = Some(result_rx);
            self.io_thread = Some(join);
        }
        Ok((self.shard_index, self.shard_count))
    }

    pub fn worker_id(&self) -> usize {
        self.worker_id
    }

    pub fn fragments(&self) -> usize {
        self.fragments
    }

    fn apply_outcome<M: TrainableParamStore>(
        &mut self,
        model: &M,
        current_step: usize,
        outcome: SyncOutcome,
    ) -> Result<()> {
        let fragment_index = outcome.fragment_index;
        self.in_flight.remove(&fragment_index);
        let response = outcome.result?;
        let (offset, length) =
            fragment_range(self.trainable_count, self.fragments, fragment_index)?;
        let overlapped = current_step > outcome.submitted_step;
        if overlapped && self.alpha < 1.0 {
            let current_slice = model.read_trainable_slice(offset, length)?;
            let alpha = self.alpha as f32;
            let one_minus = 1.0 - alpha;
            let blended: Vec<f32> = current_slice
                .iter()
                .zip(response.updated_global.iter())
                .map(|(&local_val, &global_val)| one_minus * local_val + alpha * global_val)
                .collect();
            model.write_trainable_slice(offset, &blended)?;
        } else {
            model.write_trainable_slice(offset, &response.updated_global)?;
        }
        self.anchors[fragment_index] = response.updated_global;
        self.versions[fragment_index] = response.new_version;
        self.syncs += 1;
        self.bytes_sent += response.bytes_sent;
        self.bytes_recv += response.bytes_recv;
        self.total_sync_ms += response.elapsed_ms;
        if overlapped {
            self.overlap_saved_ms += response.elapsed_ms;
        }
        Ok(())
    }

    fn harvest_ready<M: TrainableParamStore>(
        &mut self,
        model: &M,
        current_step: usize,
    ) -> Result<()> {
        loop {
            let maybe_outcome = match self.result_rx.as_ref() {
                Some(rx) => rx.try_recv().ok(),
                None => return Ok(()),
            };
            let Some(outcome) = maybe_outcome else {
                return Ok(());
            };
            self.apply_outcome(model, current_step, outcome)?;
        }
    }

    fn wait_one<M: TrainableParamStore>(&mut self, model: &M, current_step: usize) -> Result<()> {
        let outcome = self
            .result_rx
            .as_ref()
            .context("Background result channel missing")?
            .recv()
            .context("Background sync thread stopped unexpectedly")?;
        self.apply_outcome(model, current_step, outcome)
    }

    pub fn after_step<M: TrainableParamStore>(
        &mut self,
        model: &M,
        local_step: usize,
    ) -> Result<()> {
        self.harvest_ready(model, local_step)?;
        let Some(fragment_index) = trigger_fragment(local_step, self.sync_every, self.fragments)
        else {
            return Ok(());
        };
        while self.in_flight.contains(&fragment_index) {
            self.wait_one(model, local_step)?;
        }
        let (offset, length) =
            fragment_range(self.trainable_count, self.fragments, fragment_index)?;
        let local_slice = model.read_trainable_slice(offset, length)?;
        let delta: Vec<f32> = self.anchors[fragment_index]
            .iter()
            .zip(local_slice.iter())
            .map(|(&anchor_val, &local_val)| anchor_val - local_val)
            .collect();
        let steps = local_step.saturating_sub(self.last_sync_step[fragment_index]).max(1);
        self.last_sync_step[fragment_index] = local_step;
        let job = SyncJob {
            fragment_index,
            base_version: self.versions[fragment_index],
            delta,
            steps,
            submitted_step: local_step,
        };
        if self.overlap {
            self.in_flight.insert(fragment_index);
            self.job_tx
                .as_ref()
                .context("Background job channel missing")?
                .send(Some(job))
                .context("Background sync thread stopped unexpectedly")?;
        } else {
            let result = post_sync_request(
                &self.agent,
                &self.url,
                self.token.as_deref(),
                self.worker_id,
                self.trainable_count,
                self.fragments,
                &self.quant,
                &job,
            );
            self.apply_outcome(
                model,
                local_step,
                SyncOutcome {
                    fragment_index,
                    submitted_step: local_step,
                    result,
                },
            )?;
        }
        Ok(())
    }

    pub fn flush<M: TrainableParamStore>(&mut self, model: &M, current_step: usize) -> Result<Value> {
        while !self.in_flight.is_empty() {
            self.wait_one(model, current_step)?;
        }
        Ok(self.summary())
    }

    pub fn summary(&self) -> Value {
        json!({
            "worker_id": self.worker_id,
            "shard_index": self.shard_index,
            "shard_count": self.shard_count,
            "fragments": self.fragments,
            "quant": self.quant,
            "overlap": self.overlap,
            "syncs": self.syncs,
            "bytes_sent": self.bytes_sent,
            "bytes_recv": self.bytes_recv,
            "total_sync_ms": (self.total_sync_ms * 1000.0).round() / 1000.0,
            "overlap_saved_ms": (self.overlap_saved_ms * 1000.0).round() / 1000.0,
        })
    }
}

impl Drop for DilocoWorker {
    fn drop(&mut self) {
        if let Some(tx) = self.job_tx.take() {
            let _ = tx.send(None);
        }
        if let Some(handle) = self.io_thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragment_ranges_and_schedule_match_python() {
        assert_eq!(fragment_range(10, 4, 0).unwrap(), (0, 3));
        assert_eq!(fragment_range(10, 4, 1).unwrap(), (3, 3));
        assert_eq!(fragment_range(10, 4, 2).unwrap(), (6, 2));
        assert_eq!(fragment_range(10, 4, 3).unwrap(), (8, 2));
        let hits: Vec<(usize, usize)> = (1..=16)
            .filter_map(|step| trigger_fragment(step, 8, 4).map(|frag| (step, frag)))
            .collect();
        assert_eq!(
            hits,
            vec![(2, 0), (4, 1), (6, 2), (8, 3), (10, 0), (12, 1), (14, 2), (16, 3)]
        );
        let round_robin_1: Vec<(usize, usize)> = (1..=6)
            .filter_map(|step| trigger_fragment(step, 1, 4).map(|frag| (step, frag)))
            .collect();
        assert_eq!(
            round_robin_1,
            vec![(1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 1)]
        );
        let round_robin_2: Vec<(usize, usize)> = (1..=8)
            .filter_map(|step| trigger_fragment(step, 2, 4).map(|frag| (step, frag)))
            .collect();
        assert_eq!(round_robin_2, vec![(2, 0), (4, 1), (6, 2), (8, 3)]);
        let fingerprint = model_fingerprint(
            &[1, 16, 128, 2, 1, 256, 64, 4, 2],
            &["q_proj".into(), "v_proj".into()],
            4.0,
        );
        assert_eq!(
            fingerprint,
            "f94dfc5efe44517702e247e66b27f1426d30361cce6ed0913e66b2e2091a1868"
        );
    }

    #[test]
    fn bf16_wire_roundtrip_and_outer_nesterov_math() {
        let values = vec![1.0f32, -0.5, 0.25, 3.125];
        let encoded_bf16 = encode_tensor(&values, "bf16").unwrap();
        let encoded_fp32 = encode_tensor(&values, "fp32").unwrap();
        assert_eq!(encoded_bf16.len() * 2, encoded_fp32.len());
        let decoded = decode_tensor(&encoded_bf16, values.len(), "bf16").unwrap();
        assert_eq!(decoded, values);

        let state = DilocoState::new(CoordinatorConfig {
            expected_workers: 2,
            fragments: 2,
            outer_lr: 0.7,
            outer_momentum: 0.9,
            quorum: 1,
            staleness_decay: 1.0,
            token: None,
            quiet: true,
        })
        .unwrap();
        let (worker_id, shard_index, shard_count, fragments, versions, _) =
            state.register(4, "fp", 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!((worker_id, shard_index, shard_count, fragments, versions), (0, 0, 2, 2, vec![0, 0]));
        // Step 1 on fragment 0 with delta=[1.0, 0.0], base_version=0 (staleness=0, weight=1.0):
        // m = 0 + 1 = 1, theta = 1 - 0.7 * (1 + 0.9 * 1) = -0.33
        let (updated, version, staleness, _, _) =
            state.apply_sync(0, 0, 0, vec![1.0, 0.0], 4, "bf16").unwrap();
        assert_eq!((version, staleness), (1, 0));
        assert!((updated[0] - (-0.33)).abs() < 1e-5);
        assert!((updated[1] - 2.0).abs() < 1e-5);
        // Step 2 stale (base_version=0 vs current 1 -> weight=0.5):
        let (_, version_two, staleness_two, _, _) =
            state.apply_sync(0, 0, 0, vec![1.0, 0.0], 4, "bf16").unwrap();
        assert_eq!((version_two, staleness_two), (2, 1));
    }

    #[test]
    fn coordinator_http_register_sync_quorum_auth_and_nan_rejection() {
        let handle = start_coordinator_background(
            "127.0.0.1:0",
            CoordinatorConfig {
                expected_workers: 2,
                fragments: 2,
                outer_lr: 0.5,
                outer_momentum: 0.5,
                quorum: 2,
                staleness_decay: 0.0,
                token: Some("secret-lan".to_string()),
                quiet: true,
            },
        )
        .unwrap();
        let url = handle.url();
        let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).build();

        // Missing token rejected with 401.
        let unauth = agent.get(&format!("{url}/health")).call();
        assert_eq!(unauth.unwrap_err().into_response().unwrap().status(), 401);

        let health: Value = agent
            .get(&format!("{url}/health"))
            .set("X-Swage-Token", "secret-lan")
            .call()
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(health["ok"], true);

        let init_payload = encode_tensor(&[1.0, 2.0, 3.0, 4.0], "bf16").unwrap();
        for expected_id in 0..2 {
            let resp = agent
                .post(&format!("{url}/register"))
                .set("X-Swage-Token", "secret-lan")
                .set("X-Swage-Worker", &format!("w{expected_id}"))
                .set("X-Swage-Trainable", "4")
                .set("X-Swage-Fingerprint", "same-fp")
                .set("X-Swage-Fragments", "2")
                .set("X-Swage-Quant", "bf16")
                .send_bytes(&init_payload)
                .unwrap();
            assert_eq!(resp.header("X-Swage-Worker-Id").unwrap(), expected_id.to_string());
            assert_eq!(resp.header("X-Swage-Shard-Index").unwrap(), expected_id.to_string());
        }

        // Fingerprint mismatch rejected with 409.
        let mismatch = agent
            .post(&format!("{url}/register"))
            .set("X-Swage-Token", "secret-lan")
            .set("X-Swage-Trainable", "4")
            .set("X-Swage-Fingerprint", "wrong-fp")
            .set("X-Swage-Quant", "bf16")
            .send_bytes(&init_payload);
        assert_eq!(mismatch.unwrap_err().into_response().unwrap().status(), 409);

        // NaN payload rejected with 400.
        let nan_bytes: Vec<u8> = [f32::NAN, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let bad = agent
            .post(&format!("{url}/sync"))
            .set("X-Swage-Token", "secret-lan")
            .set("X-Swage-Worker-Id", "0")
            .set("X-Swage-Fragment", "0")
            .set("X-Swage-Base-Version", "0")
            .set("X-Swage-Quant", "fp32")
            .send_bytes(&nan_bytes);
        assert_eq!(bad.unwrap_err().into_response().unwrap().status(), 400);

        // Quorum=2 concurrent BF16 sync releases both workers with identical updated slice.
        let mut threads = Vec::new();
        for (worker_id, delta_val) in [(0usize, 1.0f32), (1usize, 3.0f32)] {
            let thread_agent = agent.clone();
            let thread_url = url.clone();
            threads.push(thread::spawn(move || {
                let job = SyncJob {
                    fragment_index: 0,
                    base_version: 0,
                    delta: vec![delta_val, 0.0],
                    steps: 1,
                    submitted_step: 1,
                };
                post_sync_request(
                    &thread_agent,
                    &thread_url,
                    Some("secret-lan"),
                    worker_id,
                    4,
                    2,
                    "bf16",
                    &job,
                )
                .unwrap()
            }));
        }
        let first = threads.remove(0).join().unwrap();
        let second = threads.remove(0).join().unwrap();
        assert_eq!(first.new_version, 1);
        assert_eq!(second.new_version, 1);
        assert_eq!(first.updated_global, second.updated_global);
        // Mean delta=[2.0, 0.0], m=2.0, theta[0]=1.0 - 0.5*(2.0 + 0.5*2.0) = -0.5
        assert!((first.updated_global[0] - (-0.5)).abs() < 1e-4);

        handle.shutdown();
    }
}
