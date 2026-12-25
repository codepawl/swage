//! Unified zero-Python CLI (`swage`) wrapping the native CUDA C ABI.

mod cache;
mod chat;
mod chat_template;
mod config;
mod cuda_runtime;
mod decoder;
mod diloco;
mod export_gguf;
mod ffi;
mod generate;
mod gguf;
mod grpo;
mod hub;
mod memory_plan;
mod merge;
mod multi_gpu;
mod pack;
mod qwen35;
mod serve;
mod speculative;
mod structured;
mod telemetry;
mod train;
mod train_draft;
mod ui;
mod vision;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use serde_json::json;

use crate::cache::default_kernel_cache_dir;
use crate::chat::{run_chat, ChatArgs};
use crate::config::parse_config;
use crate::decoder::{Decoder, DecoderOptions};
use crate::diloco::{resolve_token, serve_coordinator, CoordinatorConfig};
use crate::export_gguf::{run_export_gguf, ExportGgufArgs};
use crate::ffi::NativeLib;
use crate::generate::{generate_text, GenerateArgs};
use crate::grpo::{run_grpo, GrpoArgs};
use crate::hub::{download_model, fetch_config_value};
use crate::memory_plan::{auto_fit, plan, PlanOptions};
use crate::merge::{run_merge, MergeArgs};
use crate::serve::{run_serve, ServeArgs};
use crate::train::{run_training, TrainArgs};
use crate::train_draft::{run_train_draft, TrainDraftArgs};

#[derive(Parser)]
#[command(name = "swage", version, about = "Native CUDA QLoRA trainer and generator without Python or PyTorch")]
struct Cli {
    /// Override path to swage_native.dll or libswage_native.so
    #[arg(long, global = true)]
    lib: Option<PathBuf>,
    /// Select CUDA GPU device index (0, 1, ...)
    #[arg(long, global = true)]
    device: Option<i32>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run one NF4 update and print a JSON report
    Doctor {
        /// Force raw JSON output even on an interactive terminal
        #[arg(long)]
        json: bool,
    },
    /// Download and cache a HuggingFace safetensors or GGUF (org/repo:quant) model
    Download {
        repo_id: String,
        #[arg(long, default_value = "main")]
        revision: String,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Pre-pack a safetensors or GGUF model into NF4-64 safetensors for train and inference
    Pack(PackCmd),
    /// Merge a PEFT/swage LoRA or rsLoRA adapter into standalone BF16/FP16/FP32 safetensors
    Merge(MergeCmd),
    /// Export a safetensors or packed NF4 model (optionally with LoRA adapter) to GGUF v3
    ExportGguf(ExportGgufCmd),
    /// Estimate NF4 memory for a local model config or HuggingFace repo ID
    Plan(PlanCmd),
    /// Train a local decoder or HuggingFace repo ID
    Train(TrainCmd),
    /// Co-adapt a DFlash draft model with LoRA against a frozen (or QLoRA-adapted) target
    TrainDraft(TrainDraftCmd),
    /// Run native on-policy GRPO RL with verifiable rewards and optional DFlash rollouts
    Grpo(GrpoCmd),
    /// Run a Streaming DiLoCo coordinator over LAN or Tailscale
    Coordinator(CoordinatorCmd),
    /// Generate text from a base model or LoRA adapter without PyTorch
    Generate(GenerateCmd),
    /// Interactive multi-turn chat REPL keeping KV-cache alive
    Chat(ChatCmd),
    /// Run an OpenAI-compatible HTTP server with streaming SSE, tool calls, and prefix cache reuse
    Serve(ServeCmd),
}

#[derive(Args)]
struct ExportGgufCmd {
    /// Source model directory or HuggingFace repo ID (safetensors or swage_nf4_v1)
    model: String,
    /// Destination .gguf output path
    output: PathBuf,
    /// Quantization format: f16, q8_0, or q4_k_m (aliases: q4_k, q4km, q4_km)
    #[arg(long, default_value = "q8_0")]
    quant: String,
    /// Optional LoRA/rsLoRA adapter directory to fold before quantizing
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// HuggingFace revision or commit SHA
    #[arg(long)]
    revision: Option<String>,
    /// Custom cache directory for downloaded models
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Overwrite destination .gguf if it already exists
    #[arg(long)]
    overwrite: bool,
    /// Force raw JSON output on stdout and JSON error format on stderr
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct MergeCmd {
    /// Base model local folder, packed NF4 folder, or HuggingFace repo ID
    model: String,
    /// Output directory (optional positional alternative to --output)
    #[arg(conflicts_with = "output_flag")]
    output_pos: Option<PathBuf>,
    /// Path to LoRA adapter directory containing adapter_config.json and adapter_model.safetensors
    #[arg(long)]
    adapter: PathBuf,
    /// Output directory for merged safetensors checkpoint
    #[arg(long = "output", conflicts_with = "output_pos")]
    output_flag: Option<PathBuf>,
    /// Output tensor dtype: bf16, f16, or f32
    #[arg(long, default_value = "bf16")]
    dtype: String,
    /// Maximum shard size in GiB before splitting into model-00001-of-0000N.safetensors
    #[arg(long, default_value_t = 4.5)]
    max_shard_gb: f64,
    /// HuggingFace revision or commit SHA
    #[arg(long)]
    revision: Option<String>,
    /// Custom cache directory for downloaded models
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Overwrite existing non-empty output directory
    #[arg(long)]
    overwrite: bool,
    /// Force raw JSON output on stdout and JSON error format on stderr
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct PackCmd {
    /// Source model directory or HuggingFace repo ID
    base: String,
    /// Destination directory for packed NF4-64 checkpoint
    output: PathBuf,
    /// HuggingFace revision or commit SHA
    #[arg(long)]
    revision: Option<String>,
    /// Custom cache directory for downloaded models
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Maximum shard size in GiB
    #[arg(long, default_value_t = 4.0)]
    max_shard_gb: f64,
    /// Accepted for parity with other commands (pack always prints JSON)
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct PlanCmd {
    /// Local model path, cached repo dir, .gguf file, or HuggingFace repo ID
    base: String,
    /// HuggingFace revision or commit SHA
    #[arg(long)]
    revision: Option<String>,
    /// Custom cache directory for downloaded models
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Micro-batch size
    #[arg(long, default_value_t = 1)]
    batch: usize,
    /// Sequence length in tokens
    #[arg(long, default_value_t = 2048)]
    length: usize,
    /// LoRA rank (0 estimates inference)
    #[arg(long, default_value_t = 4)]
    rank: usize,
    /// LoRA targets: qv, attn, mlp, all, or comma-separated module names (defaults: qv on Decoder, all on Qwen 3.5)
    #[arg(long)]
    targets: Option<String>,
    /// Auto-fit memory plan against GPU VRAM and host RAM (auto-enabled when --vram-gb or --ram-gb is set)
    #[arg(long, conflicts_with = "no_fit")]
    fit: bool,
    /// Disable automatic --fit when --vram-gb or --ram-gb is provided
    #[arg(long, conflicts_with = "fit")]
    no_fit: bool,
    /// GPU VRAM budget in binary GiB (1024^3 bytes)
    #[arg(long, allow_hyphen_values = true)]
    vram_gb: Option<f64>,
    /// Host RAM budget in binary GiB (1024^3 bytes)
    #[arg(long, allow_hyphen_values = true)]
    ram_gb: Option<f64>,
    /// Number of transformer layers streamed from pinned host RAM
    #[arg(long, default_value_t = 0)]
    host_layers: usize,
    /// Overlap checkpoint transfers with host RAM
    #[arg(long)]
    async_checkpoints: bool,
    /// Keep embedding table in host RAM
    #[arg(long)]
    host_embeddings: bool,
    /// Stream frozen embedding rows on demand
    #[arg(long)]
    stream_embeddings: bool,
    /// Offload activation checkpoints to pinned host RAM
    #[arg(long)]
    host_checkpoints: bool,
    /// Number of layers to checkpoint activations for
    #[arg(long)]
    checkpoint_layers: Option<usize>,
    /// Gradient accumulation steps
    #[arg(long, default_value_t = 1)]
    accumulate_steps: usize,
    /// Estimate Direct Preference Optimization (DPO) memory
    #[arg(long)]
    dpo: bool,
    /// VRAM headroom reserved in MiB
    #[arg(long, default_value_t = 512, allow_hyphen_values = true)]
    reserve_mib: i64,
    /// Comma-separated CUDA GPU IDs for layer-split planning (e.g. 0,1)
    #[arg(long)]
    devices: Option<String>,
    /// Comma-separated layer-split ratios matching --devices (e.g. 0.5,0.5)
    #[arg(long, allow_hyphen_values = true)]
    tensor_split: Option<String>,
    /// Force raw JSON output even on an interactive terminal
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct TrainDraftCmd {
    base: String,
    draft_model: String,
    train: PathBuf,
    valid: PathBuf,
    output: PathBuf,
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long, default_value_t = 8)]
    rank: usize,
    #[arg(long)]
    alpha: Option<f64>,
    #[arg(long, default_value = "all")]
    targets: String,
    #[arg(long, default_value_t = 3)]
    epochs: usize,
    #[arg(long, default_value_t = 512)]
    length: usize,
    #[arg(long, default_value_t = 8)]
    block_size: usize,
    #[arg(long, default_value_t = 16)]
    num_anchors: usize,
    #[arg(long, default_value_t = 7.0)]
    gamma: f64,
    #[arg(long, default_value_t = 4)]
    accumulate_steps: usize,
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    #[arg(long, default_value_t = 0.01)]
    wd: f64,
    #[arg(long, default_value_t = 1.0)]
    max_grad_norm: f64,
    #[arg(long, default_value_t = 0)]
    warmup_steps: usize,
    #[arg(long, default_value_t = 0)]
    decay_steps: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    no_think: bool,
    #[arg(long, default_value = "auto")]
    chat_template: String,
    /// Enable NF4-64 quantization (default ON for train-draft)
    #[arg(long, conflicts_with = "no_nf4")]
    nf4: bool,
    /// Disable NF4-64 quantization (keep BF16 weights)
    #[arg(long, conflicts_with = "nf4")]
    no_nf4: bool,
    /// Keep lm_head in BF16 instead of NF4
    #[arg(long)]
    no_quantize_lm_head: bool,
    /// Custom cache directory for downloaded models
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// HuggingFace revision or commit SHA
    #[arg(long)]
    revision: Option<String>,
    /// Attention backend: auto, native, cudnn, or cutlass
    #[arg(long, default_value = "auto")]
    backend: String,
}

#[derive(Args)]
struct GrpoCmd {
    base: String,
    train: PathBuf,
    output: PathBuf,
    #[arg(long)]
    valid: Option<PathBuf>,
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long)]
    draft_model: Option<String>,
    #[arg(long)]
    draft_adapter: Option<PathBuf>,
    #[arg(long)]
    draft_tokens: Option<usize>,
    #[arg(long, default_value = "math")]
    verifier: String,
    /// Shell command for --verifier cmd (receives JSON on stdin, prints reward JSON or float)
    #[arg(long)]
    verifier_cmd: Option<String>,
    /// HTTP endpoint for --verifier http (POST JSON, returns reward JSON or float)
    #[arg(long)]
    verifier_url: Option<String>,
    /// Timeout in milliseconds for external cmd/http verifiers
    #[arg(long, default_value_t = 10_000)]
    verifier_timeout_ms: u64,
    /// Optional external environment step command for multi-turn GRPO rollouts
    #[arg(long)]
    env_cmd: Option<String>,
    /// Optional external HTTP POST environment step endpoint for multi-turn GRPO rollouts
    #[arg(long)]
    env_url: Option<String>,
    /// Timeout in milliseconds for external multi-turn environment step calls
    #[arg(long, default_value_t = 15_000)]
    env_timeout_ms: u64,
    /// Maximum turns per rollout (defaults to 4 when --env-cmd/--env-url is set, else 1)
    #[arg(long)]
    max_turns: Option<usize>,
    /// Maximum tokens generated per turn in multi-turn GRPO (defaults to --max-new-tokens)
    #[arg(long)]
    max_turn_tokens: Option<usize>,
    #[arg(long, default_value_t = 0.0)]
    format_bonus: f32,
    #[arg(long, default_value_t = 20)]
    steps: usize,
    #[arg(long, default_value_t = 2)]
    prompts_per_step: usize,
    #[arg(long, default_value_t = 4)]
    group_size: usize,
    /// Extra prompt attempts per slot when a group hits zero reward variance (0 disables)
    #[arg(long, default_value_t = 3)]
    resample_max_tries: usize,
    #[arg(long, default_value_t = 1)]
    grpo_epochs: usize,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = 512)]
    length: usize,
    /// Sampling temperature (>= 0; 0 enables greedy decoding)
    #[arg(long, default_value_t = 0.7, allow_hyphen_values = true)]
    temperature: f64,
    /// Top-K sampling cutoff
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Nucleus sampling cumulative probability (0..=1]
    #[arg(long, default_value_t = 0.95, allow_hyphen_values = true)]
    top_p: f64,
    /// Repetition penalty (> 1.0 penalizes repetition; 1.0 disables)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    repeat_penalty: f64,
    /// KL penalty coefficient against reference model
    #[arg(long, default_value_t = 0.04, allow_hyphen_values = true)]
    beta: f64,
    /// Symmetric PPO/GRPO clip epsilon
    #[arg(long, default_value_t = 0.2, allow_hyphen_values = true)]
    clip_eps: f64,
    /// Asymmetric lower clip epsilon (DAPO)
    #[arg(long, allow_hyphen_values = true)]
    clip_eps_low: Option<f64>,
    /// Asymmetric upper clip epsilon (DAPO)
    #[arg(long, allow_hyphen_values = true)]
    clip_eps_high: Option<f64>,
    /// Policy loss type: grpo, dr_grpo, or cispo
    #[arg(long, default_value = "grpo")]
    loss_type: String,
    /// Importance sampling level: token or sequence (GSPO)
    #[arg(long, default_value = "token")]
    is_level: String,
    /// LoRA rank
    #[arg(long, default_value_t = 8)]
    rank: usize,
    /// LoRA alpha (defaults to --rank)
    #[arg(long, allow_hyphen_values = true)]
    alpha: Option<f64>,
    /// Use Rank-Stabilized LoRA scaling (alpha / sqrt(rank))
    #[arg(long)]
    rslora: bool,
    /// LoRA targets: qv, attn, mlp, all, or comma-separated module names
    #[arg(long)]
    targets: Option<String>,
    /// Learning rate
    #[arg(long, default_value_t = 1e-5, allow_hyphen_values = true)]
    lr: f64,
    /// Weight decay
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    wd: f64,
    /// Optimizer state format: adamw or adamw8bit
    #[arg(long, default_value = "adamw")]
    optim: String,
    /// Quantization-Aware Training fake-quant mode: none, int4, or fp8
    #[arg(long, default_value = "none")]
    qat: String,
    /// Optional directory to write TensorBoard TFRecord scalar events
    #[arg(long)]
    tensorboard_dir: Option<PathBuf>,
    /// Optional W&B project name (writes local JSONL/summary and posts when WANDB_API_KEY is set)
    #[arg(long)]
    wandb_project: Option<String>,
    /// Optional W&B run name
    #[arg(long)]
    wandb_run: Option<String>,
    /// Maximum gradient norm for clipping (0 disables)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    max_grad_norm: f64,
    /// Linear warmup steps
    #[arg(long, default_value_t = 0)]
    warmup_steps: usize,
    /// LR decay duration in steps (0 keeps LR constant after warmup)
    #[arg(long, default_value_t = 0)]
    decay_steps: usize,
    /// Learning rate schedule: linear, cosine, or wsd
    #[arg(long, default_value = "linear")]
    lr_schedule: String,
    /// Minimum LR ratio at end of decay (0..=1)
    #[arg(long, default_value_t = 0.1, allow_hyphen_values = true)]
    min_lr_ratio: f64,
    /// Stable plateau fraction for WSD schedule (0..1)
    #[arg(long, default_value_t = 0.7, allow_hyphen_values = true)]
    stable_ratio: f64,
    /// Run validation every N steps
    #[arg(long, default_value_t = 5)]
    eval_every: usize,
    /// Random seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Enable NF4-64 quantization (default ON for grpo)
    #[arg(long, conflicts_with = "no_nf4")]
    nf4: bool,
    /// Disable NF4-64 quantization (keep BF16 weights)
    #[arg(long, conflicts_with = "nf4")]
    no_nf4: bool,
    /// Auto-fit memory plan to available GPU VRAM and host RAM
    #[arg(long)]
    fit: bool,
    /// GPU VRAM budget in binary GiB (1024^3 bytes)
    #[arg(long, allow_hyphen_values = true)]
    vram_gb: Option<f64>,
    /// Host RAM budget in binary GiB (1024^3 bytes)
    #[arg(long, allow_hyphen_values = true)]
    ram_gb: Option<f64>,
    /// Keep embedding table in host RAM
    #[arg(long)]
    host_embeddings: bool,
    /// Stream frozen embedding rows on demand
    #[arg(long)]
    stream_embeddings: bool,
    /// Number of transformer layers streamed from pinned host RAM
    #[arg(long, default_value_t = 0)]
    host_layers: usize,
    /// Offload activation checkpoints to pinned host RAM
    #[arg(long)]
    host_checkpoints: bool,
    /// Enable activation checkpointing per block
    #[arg(long)]
    checkpoint_blocks: bool,
    /// Number of layers to checkpoint activations for
    #[arg(long)]
    checkpoint_layers: Option<usize>,
    /// Overlap checkpoint transfers with host RAM
    #[arg(long)]
    async_checkpoints: bool,
    /// Activation storage mode: gpu, bf16, or bf16-host
    #[arg(long, default_value = "bf16")]
    activation_storage: String,
    /// Attention backend: auto, native, cudnn, or cutlass
    #[arg(long, default_value = "auto")]
    backend: String,
    /// Apply chat template to prompts
    #[arg(long)]
    chat: bool,
    /// Disable thinking mode by inserting an empty <think></think> block
    #[arg(long)]
    no_think: bool,
    /// Optional default system prompt
    #[arg(long)]
    system: Option<String>,
    /// Chat template: auto, chatml, llama3, llama2, gemma, phi3, mistral, jinja, or plain
    #[arg(long, default_value = "auto")]
    chat_template: String,
    /// Override base_model_name_or_path saved in adapter_config.json
    #[arg(long)]
    base_id: Option<String>,
    /// HuggingFace revision or commit SHA
    #[arg(long)]
    revision: Option<String>,
    /// Custom cache directory for downloaded models
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Stream per-step and eval NDJSON events to stdout
    #[arg(long)]
    jsonl: bool,
    /// Force single summary JSON object on stdout and JSON errors on stderr
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct CoordinatorCmd {
    /// Host:port to bind the DiLoCo coordinator
    #[arg(long, default_value = "127.0.0.1:7842")]
    bind: String,
    /// Expected number of participating workers
    #[arg(long, default_value_t = 1)]
    workers: usize,
    /// Number of parameter fragments for Streaming DiLoCo
    #[arg(long, default_value_t = 4)]
    fragments: usize,
    /// Outer optimizer learning rate
    #[arg(long, default_value_t = 0.7, allow_hyphen_values = true)]
    outer_lr: f64,
    /// Outer Nesterov momentum
    #[arg(long, default_value_t = 0.9, allow_hyphen_values = true)]
    outer_momentum: f64,
    /// Minimum workers required per sync round
    #[arg(long, default_value_t = 1)]
    quorum: usize,
    /// Staleness weighting decay factor
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    staleness_decay: f64,
    /// Shared secret token (falls back to SWAGE_DILOCO_TOKEN)
    #[arg(long)]
    token: Option<String>,
    /// Allow binding a non-loopback address without --token
    #[arg(long)]
    allow_unauthenticated: bool,
}

#[derive(Args)]
struct TrainCmd {
    base: String,
    train: PathBuf,
    valid: PathBuf,
    output: PathBuf,
    #[arg(long)]
    scratch: bool,
    #[arg(long, default_value_t = 0)]
    host_layers: usize,
    #[arg(long)]
    host_checkpoints: bool,
    #[arg(long)]
    fit: bool,
    #[arg(long)]
    vram_gb: Option<f64>,
    #[arg(long)]
    ram_gb: Option<f64>,
    #[arg(long)]
    async_checkpoints: bool,
    #[arg(long)]
    stream_embeddings: bool,
    #[arg(long)]
    host_embeddings: bool,
    #[arg(long)]
    nf4_cache: Option<PathBuf>,
    /// Enable NF4-64 quantization (default OFF for train unless --fit is set)
    #[arg(long, conflicts_with = "no_nf4")]
    nf4: bool,
    /// Disable NF4-64 quantization (keep BF16/FP32 weights)
    #[arg(long, conflicts_with = "nf4")]
    no_nf4: bool,
    /// LoRA rank (0 runs full fine-tuning on Decoder models)
    #[arg(long, default_value_t = 0)]
    rank: usize,
    /// LoRA alpha (defaults to --rank)
    #[arg(long, allow_hyphen_values = true)]
    alpha: Option<f64>,
    /// Use Rank-Stabilized LoRA scaling (alpha / sqrt(rank))
    #[arg(long)]
    rslora: bool,
    /// LoRA targets: qv, attn, mlp, all, or comma-separated module names (defaults: qv on Decoder, all on Qwen 3.5)
    #[arg(long)]
    targets: Option<String>,
    /// Override base_model_name_or_path saved in adapter_config.json
    #[arg(long)]
    base_id: Option<String>,
    /// HuggingFace revision or commit SHA
    #[arg(long)]
    revision: Option<String>,
    /// Custom cache directory for downloaded models
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Resume training from an existing checkpoint in <OUTPUT>
    #[arg(long)]
    resume: bool,
    /// Overwrite an existing training run directory without resuming
    #[arg(long, conflicts_with = "resume")]
    overwrite: bool,
    #[arg(long)]
    bf16: bool,
    #[arg(long, conflicts_with = "no_kernel_cache")]
    kernel_cache: Option<PathBuf>,
    #[arg(long)]
    no_kernel_cache: bool,
    #[arg(long)]
    tune: bool,
    #[arg(long, conflicts_with = "tune")]
    no_tune: bool,
    #[arg(long)]
    flash: bool,
    #[arg(long, default_value = "auto")]
    backend: String,
    #[arg(long)]
    workspace_mib: Option<i32>,
    #[arg(long, default_value = "gpu")]
    activation_storage: String,
    #[arg(long)]
    checkpoint_blocks: bool,
    #[arg(long)]
    checkpoint_layers: Option<usize>,
    #[arg(long)]
    pack: bool,
    #[arg(long)]
    dpo: bool,
    #[arg(long, default_value_t = 0.1)]
    beta: f64,
    #[arg(long, default_value = "auto")]
    chat_template: String,
    #[arg(long)]
    diloco: Option<String>,
    #[arg(long, default_value_t = 50)]
    diloco_sync_every: usize,
    #[arg(long, default_value_t = 4)]
    diloco_fragments: usize,
    #[arg(long, default_value_t = 0.5)]
    diloco_alpha: f64,
    #[arg(long, default_value = "bf16")]
    diloco_quant: String,
    #[arg(long)]
    diloco_no_overlap: bool,
    #[arg(long)]
    diloco_token: Option<String>,
    #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
    shard_index: i64,
    #[arg(long, default_value_t = 0)]
    shard_count: usize,
    #[arg(long)]
    no_graph: bool,
    #[arg(long, default_value_t = 1)]
    accumulate_steps: usize,
    #[arg(long, default_value_t = 0)]
    target_tokens_per_step: usize,
    #[arg(long, default_value_t = 0.0)]
    max_grad_norm: f64,
    #[arg(long, default_value_t = 0)]
    warmup_steps: usize,
    #[arg(long, default_value_t = 0)]
    decay_steps: usize,
    /// Learning rate schedule: linear, cosine, or wsd
    #[arg(long, default_value = "linear")]
    lr_schedule: String,
    /// Minimum LR ratio at the end of decay (0..=1)
    #[arg(long, default_value_t = 0.1)]
    min_lr_ratio: f64,
    /// Stable plateau fraction for WSD schedule (0..1)
    #[arg(long, default_value_t = 0.7)]
    stable_ratio: f64,
    #[arg(long, default_value_t = 0)]
    checkpoint_every: usize,
    #[arg(long, default_value_t = 0)]
    stop_after: usize,
    #[arg(long, default_value_t = 1)]
    epochs: usize,
    #[arg(long, default_value_t = 64)]
    length: usize,
    #[arg(long, default_value_t = 1)]
    batch: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 1e-5)]
    lr: f64,
    #[arg(long, default_value_t = 0.01)]
    wd: f64,
    /// Optimizer state format: adamw or adamw8bit
    #[arg(long, default_value = "adamw")]
    optim: String,
    /// Quantization-Aware Training fake-quant mode: none, int4, or fp8
    #[arg(long, default_value = "none")]
    qat: String,
    /// Optional directory to write TensorBoard TFRecord scalar events
    #[arg(long)]
    tensorboard_dir: Option<PathBuf>,
    /// Optional W&B project name (writes local JSONL/summary and posts when WANDB_API_KEY is set)
    #[arg(long)]
    wandb_project: Option<String>,
    /// Optional W&B run name
    #[arg(long)]
    wandb_run: Option<String>,
    /// Comma-separated CUDA GPU IDs to launch multi-worker training (e.g. 0,1)
    #[arg(long)]
    devices: Option<String>,
    /// Multi-GPU sync mode: diloco or exact-ddp
    #[arg(long, default_value = "diloco")]
    sync_mode: String,
    /// Insert empty <think></think> block before assistant responses for Qwen3 chatml SFT
    #[arg(long)]
    no_think: bool,
}

#[derive(Args)]
struct GenerateCmd {
    base: String,
    prompt: String,
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long)]
    revision: Option<String>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 64)]
    max_new_tokens: usize,
    #[arg(long)]
    length: Option<usize>,
    /// Sampling temperature (>= 0; 0 enables greedy decoding)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    temperature: f64,
    /// Top-K sampling cutoff
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Nucleus sampling cumulative probability (0..=1]
    #[arg(long, default_value_t = 0.95, allow_hyphen_values = true)]
    top_p: f64,
    /// Repetition penalty (> 1.0 penalizes repetition; 1.0 disables)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    repeat_penalty: f64,
    /// Min-P sampling threshold relative to the top token probability (0 disables)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    min_p: f64,
    /// OpenAI-style presence penalty (-2.0..=2.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    presence_penalty: f64,
    /// OpenAI-style frequency penalty (-2.0..=2.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    frequency_penalty: f64,
    /// Random seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Enable NF4-64 quantization (default OFF for generate unless --fit is set)
    #[arg(long, conflicts_with = "no_nf4")]
    nf4: bool,
    /// Disable NF4-64 quantization (keep BF16/FP32 weights)
    #[arg(long, conflicts_with = "nf4")]
    no_nf4: bool,
    /// Quantize lm_head to NF4 during inference to speed up decode and save VRAM
    #[arg(long)]
    quantize_lm_head: bool,
    /// KV-cache quantization format: bf16 or q8_0
    #[arg(long, default_value = "bf16")]
    kv_cache_quant: String,
    /// Number of trailing MoE layers executed directly on CPU pinned RAM (zero PCIe weight copy)
    #[arg(long, default_value_t = 0)]
    n_cpu_moe: usize,
    /// Speculative decoding mode: none, suffix, draft, dflash, or mtp (Qwen 3.5 built-in)
    #[arg(long, default_value = "none")]
    speculative: String,
    /// Draft model local path or HuggingFace repo ID for speculative decoding
    #[arg(long)]
    draft_model: Option<String>,
    /// Optional DFlash LoRA draft adapter directory produced by `swage train-draft`
    #[arg(long)]
    draft_adapter: Option<PathBuf>,
    /// Number of speculative draft tokens per verification pass (1..=15; defaults to 7 for dflash, 2 for mtp, 5 otherwise)
    #[arg(long)]
    draft_tokens: Option<usize>,
    #[arg(long)]
    bf16: bool,
    #[arg(long)]
    flash: bool,
    #[arg(long)]
    fit: bool,
    #[arg(long)]
    vram_gb: Option<f64>,
    #[arg(long)]
    ram_gb: Option<f64>,
    #[arg(long)]
    host_embeddings: bool,
    #[arg(long)]
    stream_embeddings: bool,
    #[arg(long, default_value_t = 0)]
    host_layers: usize,
    /// Host-RAM offload flag (auto-computed with --fit)
    #[arg(long)]
    host_checkpoints: bool,
    /// Overlap checkpoint transfers with host RAM
    #[arg(long)]
    async_checkpoints: bool,
    #[arg(long, default_value = "auto")]
    backend: String,
    #[arg(long)]
    no_stop_on_eos: bool,
    #[arg(long)]
    chat: bool,
    /// Disable Qwen3 thinking mode in chat prompts by appending an empty <think></think> block
    #[arg(long)]
    no_think: bool,
    #[arg(long)]
    system: Option<String>,
    #[arg(long, default_value = "auto")]
    chat_template: String,
    /// Constrain output to a valid JSON object
    #[arg(long)]
    json_object: bool,
    /// Constrain output to a JSON schema (inline JSON string or path to a schema file)
    #[arg(long)]
    json_schema: Option<String>,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct ChatCmd {
    base: String,
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long)]
    revision: Option<String>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 4096)]
    length: usize,
    #[arg(long, default_value_t = 512)]
    max_new_tokens: usize,
    /// Sampling temperature (>= 0; 0 enables greedy decoding)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    temperature: f64,
    /// Top-K sampling cutoff
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Nucleus sampling cumulative probability (0..=1]
    #[arg(long, default_value_t = 0.95, allow_hyphen_values = true)]
    top_p: f64,
    /// Repetition penalty (> 1.0 penalizes repetition; 1.0 disables)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    repeat_penalty: f64,
    /// Min-P sampling threshold relative to top token probability (0 disables)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    min_p: f64,
    /// OpenAI-style presence penalty (-2.0..=2.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    presence_penalty: f64,
    /// OpenAI-style frequency penalty (-2.0..=2.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    frequency_penalty: f64,
    /// Random seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Enable NF4-64 quantization (default ON for chat)
    #[arg(long, conflicts_with = "no_nf4")]
    nf4: bool,
    /// Disable NF4-64 quantization (keep BF16 weights)
    #[arg(long, conflicts_with = "nf4")]
    no_nf4: bool,
    #[arg(long)]
    no_quantize_lm_head: bool,
    /// KV-cache quantization format: bf16 or q8_0
    #[arg(long, default_value = "bf16")]
    kv_cache_quant: String,
    /// Number of trailing MoE layers executed directly on CPU pinned RAM (zero PCIe weight copy)
    #[arg(long, default_value_t = 0)]
    n_cpu_moe: usize,
    #[arg(long, default_value = "none")]
    speculative: String,
    #[arg(long)]
    draft_model: Option<String>,
    #[arg(long)]
    draft_adapter: Option<PathBuf>,
    #[arg(long)]
    draft_tokens: Option<usize>,
    #[arg(long)]
    system: Option<String>,
    #[arg(long)]
    no_think: bool,
    #[arg(long, default_value = "auto")]
    chat_template: String,
    #[arg(long, default_value = "auto")]
    backend: String,
    #[arg(long)]
    host_embeddings: bool,
    #[arg(long)]
    host_layers: Option<usize>,
}

#[derive(Args)]
struct ServeCmd {
    base: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Maximum waiting generation requests before returning HTTP 503
    #[arg(long, default_value_t = 8)]
    max_queue: usize,
    /// Require Bearer auth for /v1/* endpoints (falls back to SWAGE_API_KEY env var)
    #[arg(long)]
    api_key: Option<String>,
    /// Allow binding a non-loopback --host without --api-key
    #[arg(long)]
    allow_unauthenticated: bool,
    /// Optional Access-Control-Allow-Origin value (disabled by default for security)
    #[arg(long)]
    cors_origin: Option<String>,
    /// Override the model ID returned by /v1/models and chat completions
    #[arg(long)]
    model_name: Option<String>,
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long)]
    revision: Option<String>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 4096)]
    length: usize,
    #[arg(long, default_value_t = 512)]
    max_new_tokens: usize,
    /// Sampling temperature (>= 0; 0 enables greedy decoding)
    #[arg(long, default_value_t = 0.7, allow_hyphen_values = true)]
    temperature: f64,
    /// Top-K sampling cutoff
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Nucleus sampling cumulative probability (0..=1]
    #[arg(long, default_value_t = 0.95, allow_hyphen_values = true)]
    top_p: f64,
    /// Repetition penalty (> 1.0 penalizes repetition; 1.0 disables)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    repeat_penalty: f64,
    /// Min-P sampling threshold relative to top token probability (0 disables)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    min_p: f64,
    /// OpenAI-style presence penalty (-2.0..=2.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    presence_penalty: f64,
    /// OpenAI-style frequency penalty (-2.0..=2.0)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    frequency_penalty: f64,
    /// Random seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Enable NF4-64 quantization (default ON for serve)
    #[arg(long, conflicts_with = "no_nf4")]
    nf4: bool,
    /// Disable NF4-64 quantization (keep BF16 weights)
    #[arg(long, conflicts_with = "nf4")]
    no_nf4: bool,
    /// Keep lm_head in BF16/FP32 during inference (default when --adapter is set)
    #[arg(long, conflicts_with = "quantize_lm_head")]
    no_quantize_lm_head: bool,
    /// Force NF4 quantization of lm_head even when --adapter is set
    #[arg(long, conflicts_with = "no_quantize_lm_head")]
    quantize_lm_head: bool,
    /// KV-cache quantization format: bf16 or q8_0
    #[arg(long, default_value = "bf16")]
    kv_cache_quant: String,
    /// Number of trailing MoE layers executed directly on CPU pinned RAM (zero PCIe weight copy)
    #[arg(long, default_value_t = 0)]
    n_cpu_moe: usize,
    /// Enable GPU paged KV block pool size (0 disables paged KV, default auto when Decoder)
    #[arg(long, default_value_t = 0)]
    paged_kv_pages: usize,
    /// Maximum prompt tokens processed per interleaved prefill chunk
    #[arg(long, default_value_t = 512)]
    prefill_chunk_tokens: usize,
    #[arg(long, default_value = "none")]
    speculative: String,
    #[arg(long)]
    draft_model: Option<String>,
    #[arg(long)]
    draft_adapter: Option<PathBuf>,
    #[arg(long)]
    draft_tokens: Option<usize>,
    #[arg(long)]
    system: Option<String>,
    #[arg(long)]
    no_think: bool,
    #[arg(long, default_value = "auto")]
    chat_template: String,
    #[arg(long, default_value = "auto")]
    backend: String,
    /// Disable the embedded local web console at GET /
    #[arg(long)]
    no_ui: bool,
    /// Optional directory scanned read-only for training run metrics (metrics.jsonl, metrics.json, summary.json)
    #[arg(long)]
    runs_dir: Option<PathBuf>,
    /// Maximum number of host-RAM prefix cache slots (0 disables)
    #[arg(long, default_value_t = 8)]
    prefix_cache_slots: usize,
    /// Host-RAM budget in MiB for prefix cache snapshots (clamped to 25% of available RAM)
    #[arg(long, default_value_t = 4096)]
    prefix_cache_ram_mb: usize,
    /// Optional directory for disk-persisted prefix cache snapshots (`*.swagekv`)
    #[arg(long)]
    prefix_cache_dir: Option<PathBuf>,
    /// Maximum disk prefix cache size in GB (LRU eviction)
    #[arg(long, default_value_t = 8.0)]
    prefix_cache_disk_gb: f64,
    /// Named LoRA adapter for dynamic per-request selection (`name=path`, repeatable)
    #[arg(long = "adapter-spec")]
    adapter_specs: Vec<String>,
    /// Directory containing named LoRA adapter subdirectories
    #[arg(long)]
    adapters_dir: Option<PathBuf>,
    /// Directory of models for JIT multi-model routing
    #[arg(long)]
    models_dir: Option<PathBuf>,
    /// Idle TTL in seconds for JIT model router (0 keeps model loaded)
    #[arg(long, default_value_t = 300)]
    keep_alive: u64,
    /// Optional `mmproj` GGUF vision projector for multimodal `image_url` inputs
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// Maximum concurrent micro-batch size for Qwen 3.5 decode (1 disables batching, max 8)
    #[arg(long, default_value_t = 4)]
    max_batch_size: usize,
    /// Coalescing window in milliseconds when waiting for sibling requests to batch
    #[arg(long, default_value_t = 5)]
    batch_wait_ms: u64,
    #[arg(long)]
    host_embeddings: bool,
    #[arg(long)]
    host_layers: Option<usize>,
}

fn run_doctor(lib_override: Option<&std::path::Path>) -> Result<serde_json::Value> {
    let library = NativeLib::load(lib_override)?;
    let identity = library.identity()?;
    let config = parse_config(json!({
        "model_type": "llama",
        "tie_word_embeddings": true,
        "hidden_act": "silu",
        "hidden_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 192,
        "num_hidden_layers": 2,
        "vocab_size": 32,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 32,
    }))?;
    let mut model = Decoder::new(
        &config,
        1,
        8,
        DecoderOptions {
            rank: 4,
            nf4: true,
            flash: true,
            bf16: true,
            backend: "native",
            lib_override,
            ..Default::default()
        },
        None,
    )?;
    let tokens: Vec<i32> = (0..8).collect();
    let targets: Vec<i32> = (1..9).collect();
    let loss = model.update(&[(tokens, targets)], None, 0.0)?;
    let devices = crate::multi_gpu::query_devices(&library).unwrap_or_default();
    Ok(json!({
        "ok": true,
        "architecture": format!("sm_{}", identity[7]),
        "runtime": identity[5],
        "driver": identity[4],
        "vendor_build": library.has_vendor(),
        "devices": devices,
        "step": model.step,
        "loss": loss,
        "nf4_projections": model.nf4_count,
        "torch_imported": false,
        "python_runtime": false,
    }))
}

fn dispatch(cli: Cli) -> Result<()> {
    let lib_override = cli.lib;
    if let Some(ref explicit_lib) = lib_override {
        if !explicit_lib.is_file() {
            anyhow::bail!("--lib path not found: {}", explicit_lib.display());
        }
    }
    if let Some(device_id) = cli.device {
        let library = NativeLib::load(lib_override.as_deref())?;
        crate::multi_gpu::set_active_device(&library, device_id)?;
    }
    match cli.command {
        Commands::Doctor { json } => {
            let mut spinner = if ui::pretty_stdout_enabled(json) {
                Some(ui::StageSpinner::new("Running CUDA smoke step..."))
            } else {
                None
            };
            let report = match run_doctor(lib_override.as_deref()) {
                Ok(value) => {
                    if let Some(ref mut active) = spinner {
                        active.finish_ok("CUDA check complete");
                    }
                    value
                }
                Err(error) => {
                    if let Some(ref mut active) = spinner {
                        active.finish_err("CUDA check failed");
                    }
                    return Err(error);
                }
            };
            if ui::pretty_stdout_enabled(json) {
                ui::print_doctor_pretty(&report);
            } else {
                println!("{}", serde_json::to_string(&report)?);
            }
        }
        Commands::Download {
            repo_id,
            revision,
            cache_dir,
            output,
        } => {
            let result = download_model(
                &repo_id,
                &revision,
                cache_dir.as_deref(),
                output.as_deref(),
                None,
            )?;
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "ok": true,
                    "repo_id": result.repo_id,
                    "revision": result.revision,
                    "path": result.path,
                    "files": result.files,
                    "cached": result.cached,
                }))?
            );
        }
        Commands::Pack(cmd) => {
            let report = crate::pack::pack_model(crate::pack::PackArgs {
                base: cmd.base,
                output: cmd.output,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                max_shard_gb: cmd.max_shard_gb,
            })?;
            println!("{}", serde_json::to_string(&report)?);
        }
        Commands::Plan(cmd) => {
            const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
            if let Some(vram_gb) = cmd.vram_gb {
                if !vram_gb.is_finite() || vram_gb <= 0.0 {
                    anyhow::bail!("--vram-gb must be a positive finite number");
                }
            }
            if let Some(ram_gb) = cmd.ram_gb {
                if !ram_gb.is_finite() || ram_gb <= 0.0 {
                    anyhow::bail!("--ram-gb must be a positive finite number");
                }
            }
            if cmd.dpo && cmd.rank == 0 {
                anyhow::bail!("--dpo requires a positive --rank");
            }
            if cmd.tensor_split.is_some() && cmd.devices.is_none() {
                anyhow::bail!("--tensor-split requires --devices");
            }
            let effective_fit = if !cmd.fit && !cmd.no_fit && (cmd.vram_gb.is_some() || cmd.ram_gb.is_some()) {
                eprintln!("[plan] Warning: --vram-gb/--ram-gb implies --fit; enabling auto-fit automatically (pass --no-fit to disable).");
                true
            } else {
                cmd.fit
            };
            let raw_config = fetch_config_value(
                &cmd.base,
                cmd.revision.as_deref(),
                cmd.cache_dir.as_deref(),
                None,
            )?;
            let multi_gpu_plan = if let Some(ref devices_raw) = cmd.devices {
                let device_ids = crate::multi_gpu::parse_device_list(devices_raw)?;
                let mut seen = std::collections::BTreeSet::new();
                for &device_id in &device_ids {
                    if !seen.insert(device_id) {
                        anyhow::bail!("Duplicate GPU id `{device_id}` in --devices");
                    }
                }
                let split_ratios = cmd
                    .tensor_split
                    .as_deref()
                    .map(crate::multi_gpu::parse_tensor_split)
                    .transpose()?;
                let num_layers = raw_config
                    .get("text_config")
                    .unwrap_or(&raw_config)
                    .get("num_hidden_layers")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(1) as usize;
                let free_vram = NativeLib::load(lib_override.as_deref())
                    .ok()
                    .and_then(|library| crate::multi_gpu::query_devices(&library).ok())
                    .map(|infos| {
                        device_ids
                            .iter()
                            .map(|id| {
                                infos
                                    .iter()
                                    .find(|info| info.id == *id)
                                    .map(|info| info.free_bytes)
                                    .unwrap_or(0)
                            })
                            .collect::<Vec<u64>>()
                    })
                    .unwrap_or_default();
                Some(crate::multi_gpu::LayerSplitPlan::compute(
                    num_layers,
                    &device_ids,
                    &free_vram,
                    split_ratios.as_deref(),
                )?)
            } else {
                None
            };
            if let Some(ref split_plan) = multi_gpu_plan {
                eprintln!(
                    "[plan] Multi-GPU layer split: {}",
                    serde_json::to_string(split_plan)?
                );
            }
            if crate::config::is_qwen35_raw_config(&raw_config) {
                if cmd.host_checkpoints {
                    eprintln!("[plan] Warning: --host-checkpoints is not used in Qwen 3.5 planning.");
                }
                let qcfg = crate::config::parse_qwen35_config(raw_config)?;
                if qcfg.is_moe() && cmd.rank > 0 {
                    eprintln!("[plan] Warning: Qwen 3.5 MoE plan currently estimates inference (rank ignored).");
                }
                if effective_fit {
                    let vram_bytes = cmd.vram_gb.map(|value| (value * GIB) as u64);
                    let ram_bytes = cmd.ram_gb.map(|value| (value * GIB) as u64);
                    let report = crate::memory_plan::auto_fit_qwen35(
                        &qcfg,
                        cmd.batch,
                        cmd.length,
                        cmd.rank,
                        cmd.targets.as_deref(),
                        cmd.accumulate_steps,
                        cmd.dpo,
                        cmd.reserve_mib,
                        vram_bytes,
                        ram_bytes,
                        lib_override.as_deref(),
                    )?;
                    if ui::pretty_stdout_enabled(cmd.json) {
                        ui::print_autofit_pretty(&cmd.base, &report);
                    } else {
                        let mut value = serde_json::to_value(&report)?;
                        if let Some(ref split_plan) = multi_gpu_plan {
                            value["multi_gpu_plan"] = serde_json::to_value(split_plan)?;
                        }
                        println!("{}", serde_json::to_string(&value)?);
                    }
                } else {
                    let report = crate::memory_plan::plan_qwen35(
                        &qcfg,
                        cmd.batch,
                        cmd.length,
                        cmd.rank,
                        &PlanOptions {
                            targets: cmd.targets.as_deref(),
                            host_embeddings: cmd.host_embeddings,
                            host_checkpoints: cmd.host_checkpoints,
                            host_layers: cmd.host_layers,
                            stream_embeddings: cmd.stream_embeddings,
                            async_checkpoints: cmd.async_checkpoints,
                            checkpoint_layers: cmd.checkpoint_layers,
                            accumulate_steps: cmd.accumulate_steps,
                            dpo: cmd.dpo,
                            reserve_mib: cmd.reserve_mib,
                        },
                    )?;
                    if ui::pretty_stdout_enabled(cmd.json) {
                        ui::print_plan_pretty(&cmd.base, &report);
                    } else {
                        let mut value = serde_json::to_value(&report)?;
                        if let Some(ref split_plan) = multi_gpu_plan {
                            value["multi_gpu_plan"] = serde_json::to_value(split_plan)?;
                        }
                        println!("{}", serde_json::to_string(&value)?);
                    }
                }
                return Ok(());
            }
            let config = parse_config(raw_config)?;
            if effective_fit {
                let vram_bytes = cmd.vram_gb.map(|value| (value * GIB) as u64);
                let ram_bytes = cmd.ram_gb.map(|value| (value * GIB) as u64);
                let report = auto_fit(
                    &config,
                    cmd.batch,
                    cmd.length,
                    cmd.rank,
                    cmd.targets.as_deref(),
                    cmd.accumulate_steps,
                    cmd.dpo,
                    cmd.reserve_mib,
                    vram_bytes,
                    ram_bytes,
                    lib_override.as_deref(),
                )?;
                if ui::pretty_stdout_enabled(cmd.json) {
                    ui::print_autofit_pretty(&cmd.base, &report);
                } else {
                    let mut value = serde_json::to_value(&report)?;
                    if let Some(ref split_plan) = multi_gpu_plan {
                        value["multi_gpu_plan"] = serde_json::to_value(split_plan)?;
                    }
                    println!("{}", serde_json::to_string(&value)?);
                }
            } else {
                let report = plan(
                    &config,
                    cmd.batch,
                    cmd.length,
                    cmd.rank,
                    &PlanOptions {
                        targets: cmd.targets.as_deref(),
                        host_embeddings: cmd.host_embeddings,
                        host_checkpoints: cmd.host_checkpoints,
                        host_layers: cmd.host_layers,
                        stream_embeddings: cmd.stream_embeddings,
                        async_checkpoints: cmd.async_checkpoints,
                        checkpoint_layers: cmd.checkpoint_layers,
                        accumulate_steps: cmd.accumulate_steps,
                        dpo: cmd.dpo,
                        reserve_mib: cmd.reserve_mib,
                    },
                )?;
                if ui::pretty_stdout_enabled(cmd.json) {
                    ui::print_plan_pretty(&cmd.base, &report);
                } else {
                    let mut value = serde_json::to_value(&report)?;
                    if let Some(ref split_plan) = multi_gpu_plan {
                        value["multi_gpu_plan"] = serde_json::to_value(split_plan)?;
                    }
                    println!("{}", serde_json::to_string(&value)?);
                }
            }
        }
        Commands::ExportGguf(cmd) => {
            let report = run_export_gguf(&ExportGgufArgs {
                model: cmd.model,
                output: cmd.output,
                quant: cmd.quant,
                adapter: cmd.adapter,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                overwrite: cmd.overwrite,
            })?;
            if ui::pretty_stdout_enabled(cmd.json) {
                eprintln!(
                    "Exported {} tensors ({}, {} bytes) to {} in {:.2}s",
                    report.tensors, report.quant, report.bytes, report.output, report.seconds
                );
            } else {
                println!("{}", serde_json::to_string(&report)?);
            }
        }
        Commands::Merge(cmd) => {
            let output_dir = cmd
                .output_flag
                .or(cmd.output_pos)
                .ok_or_else(|| anyhow::anyhow!("swage merge requires an output directory (positional <OUTPUT> or --output <DIR>)"))?;
            let report = run_merge(MergeArgs {
                model: cmd.model,
                adapter: cmd.adapter,
                output: output_dir,
                dtype: cmd.dtype,
                max_shard_gb: cmd.max_shard_gb,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                overwrite: cmd.overwrite,
            })?;
            if ui::pretty_stdout_enabled(cmd.json) {
                eprintln!(
                    "Merged {} layers ({}, r={}, rslora={}) into {} ({} shard(s)) in {:.2}s",
                    report.merged_layers,
                    report.dtype,
                    report.rank,
                    report.rslora,
                    report.output,
                    report.shards,
                    report.seconds
                );
            } else {
                println!("{}", serde_json::to_string(&report)?);
            }
        }
        Commands::Train(cmd) => {
            if let Some(ref devices_raw) = cmd.devices {
                let device_ids = crate::multi_gpu::parse_device_list(devices_raw)?;
                if cmd.diloco.is_some() {
                    anyhow::bail!("--devices cannot be combined with external --diloco coordinator URL; use --device <id> per worker");
                }
                if device_ids.len() == 1 {
                    let library = NativeLib::load(lib_override.as_deref())?;
                    crate::multi_gpu::set_active_device(&library, device_ids[0])?;
                } else if device_ids.len() >= 2 {
                    let exe_path = std::env::current_exe()?;
                    let raw_args: Vec<String> = std::env::args().skip(1).collect();
                    let is_exact_ddp = matches!(
                        cmd.sync_mode.trim().to_ascii_lowercase().as_str(),
                        "exact-ddp" | "ddp"
                    );
                    let mut forwarded = Vec::with_capacity(raw_args.len());
                    let mut skip_next = false;
                    for arg in raw_args {
                        if skip_next {
                            skip_next = false;
                            continue;
                        }
                        if arg == "--devices"
                            || arg == "--sync-mode"
                            || arg == "--device"
                            || arg == "--shard-index"
                            || arg == "--shard-count"
                            || (is_exact_ddp
                                && (arg == "--diloco-fragments"
                                    || arg == "--diloco-sync-every"
                                    || arg == "--diloco-alpha"))
                        {
                            skip_next = true;
                            continue;
                        }
                        if arg.starts_with("--devices=")
                            || arg.starts_with("--sync-mode=")
                            || arg.starts_with("--device=")
                            || arg.starts_with("--shard-index=")
                            || arg.starts_with("--shard-count=")
                            || (is_exact_ddp
                                && (arg.starts_with("--diloco-fragments=")
                                    || arg.starts_with("--diloco-sync-every=")
                                    || arg.starts_with("--diloco-alpha=")
                                    || arg == "--diloco-no-overlap"))
                        {
                            continue;
                        }
                        forwarded.push(arg);
                    }
                    let output_arg = cmd.output.to_string_lossy().into_owned();
                    let options = crate::multi_gpu::MultiGpuTrainOptions {
                        sync_mode: cmd.sync_mode.clone(),
                        fragments: cmd.diloco_fragments,
                        token: resolve_token(cmd.diloco_token.as_deref()),
                    };
                    return crate::multi_gpu::run_multi_gpu_train_launcher(
                        &exe_path,
                        &forwarded,
                        &output_arg,
                        &device_ids,
                        &options,
                    );
                }
            }
            let kernel_cache = if cmd.no_kernel_cache {
                None
            } else {
                cmd.kernel_cache.or_else(|| Some(default_kernel_cache_dir()))
            };
            run_training(TrainArgs {
                base: cmd.base,
                train: cmd.train,
                valid: cmd.valid,
                output: cmd.output,
                scratch: cmd.scratch,
                host_layers: cmd.host_layers,
                host_checkpoints: cmd.host_checkpoints,
                fit: cmd.fit,
                vram_gb: cmd.vram_gb,
                ram_gb: cmd.ram_gb,
                async_checkpoints: cmd.async_checkpoints,
                stream_embeddings: cmd.stream_embeddings,
                host_embeddings: cmd.host_embeddings,
                nf4_cache: cmd.nf4_cache,
                nf4: cmd.nf4,
                rank: cmd.rank,
                alpha: cmd.alpha,
                rslora: cmd.rslora,
                targets: cmd.targets,
                base_id: cmd.base_id,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                resume: cmd.resume,
                overwrite: cmd.overwrite,
                bf16: cmd.bf16,
                kernel_cache,
                tune: cmd.tune,
                no_tune: cmd.no_tune,
                flash: cmd.flash,
                backend: cmd.backend,
                workspace_mib: cmd.workspace_mib,
                activation_storage: cmd.activation_storage,
                checkpoint_blocks: cmd.checkpoint_blocks,
                checkpoint_layers: cmd.checkpoint_layers,
                pack: cmd.pack,
                dpo: cmd.dpo,
                beta: cmd.beta,
                chat_template: cmd.chat_template,
                diloco: cmd.diloco,
                diloco_sync_every: cmd.diloco_sync_every,
                diloco_fragments: cmd.diloco_fragments,
                diloco_alpha: cmd.diloco_alpha,
                diloco_quant: cmd.diloco_quant,
                diloco_no_overlap: cmd.diloco_no_overlap,
                diloco_token: cmd.diloco_token,
                shard_index: cmd.shard_index,
                shard_count: cmd.shard_count,
                no_graph: cmd.no_graph,
                accumulate_steps: cmd.accumulate_steps,
                target_tokens_per_step: cmd.target_tokens_per_step,
                max_grad_norm: cmd.max_grad_norm,
                warmup_steps: cmd.warmup_steps,
                decay_steps: cmd.decay_steps,
                lr_schedule: cmd.lr_schedule,
                min_lr_ratio: cmd.min_lr_ratio,
                stable_ratio: cmd.stable_ratio,
                checkpoint_every: cmd.checkpoint_every,
                stop_after: cmd.stop_after,
                epochs: cmd.epochs,
                length: cmd.length,
                batch: cmd.batch,
                seed: cmd.seed,
                lr: cmd.lr,
                wd: cmd.wd,
                optim: cmd.optim,
                qat: cmd.qat,
                tensorboard_dir: cmd.tensorboard_dir,
                wandb_project: cmd.wandb_project,
                wandb_run: cmd.wandb_run,
                no_think: cmd.no_think,
                lib_override,
            })?;
        }
        Commands::TrainDraft(cmd) => {
            run_train_draft(TrainDraftArgs {
                base: cmd.base,
                draft_model: cmd.draft_model,
                train: cmd.train,
                valid: cmd.valid,
                output: cmd.output,
                adapter: cmd.adapter,
                rank: cmd.rank,
                alpha: cmd.alpha,
                targets: cmd.targets,
                epochs: cmd.epochs,
                length: cmd.length,
                block_size: cmd.block_size,
                num_anchors: cmd.num_anchors,
                gamma: cmd.gamma,
                accumulate_steps: cmd.accumulate_steps,
                lr: cmd.lr,
                wd: cmd.wd,
                max_grad_norm: cmd.max_grad_norm,
                warmup_steps: cmd.warmup_steps,
                decay_steps: cmd.decay_steps,
                seed: cmd.seed,
                no_think: cmd.no_think,
                chat_template: cmd.chat_template,
                nf4: !cmd.no_nf4,
                quantize_lm_head: !cmd.no_quantize_lm_head,
                cache_dir: cmd.cache_dir,
                revision: cmd.revision,
                backend: cmd.backend,
                lib_override,
            })?;
        }
        Commands::Grpo(cmd) => {
            let report = run_grpo(GrpoArgs {
                base: cmd.base,
                train: cmd.train,
                valid: cmd.valid,
                output: cmd.output,
                adapter: cmd.adapter,
                draft_model: cmd.draft_model,
                draft_adapter: cmd.draft_adapter,
                draft_tokens: cmd.draft_tokens,
                verifier: cmd.verifier,
                verifier_cmd: cmd.verifier_cmd,
                verifier_url: cmd.verifier_url,
                verifier_timeout_ms: cmd.verifier_timeout_ms,
                env_cmd: cmd.env_cmd,
                env_url: cmd.env_url,
                env_timeout_ms: cmd.env_timeout_ms,
                max_turns: cmd.max_turns,
                max_turn_tokens: cmd.max_turn_tokens,
                format_bonus: cmd.format_bonus,
                steps: cmd.steps,
                prompts_per_step: cmd.prompts_per_step,
                group_size: cmd.group_size,
                resample_max_tries: cmd.resample_max_tries,
                grpo_epochs: cmd.grpo_epochs,
                max_new_tokens: cmd.max_new_tokens,
                length: cmd.length,
                temperature: cmd.temperature,
                top_k: cmd.top_k,
                top_p: cmd.top_p,
                repeat_penalty: cmd.repeat_penalty,
                beta: cmd.beta,
                clip_eps: cmd.clip_eps,
                clip_eps_low: cmd.clip_eps_low,
                clip_eps_high: cmd.clip_eps_high,
                loss_type: cmd.loss_type,
                is_level: cmd.is_level,
                rank: cmd.rank,
                alpha: cmd.alpha,
                rslora: cmd.rslora,
                targets: cmd.targets,
                lr: cmd.lr,
                wd: cmd.wd,
                optim: cmd.optim,
                qat: cmd.qat,
                tensorboard_dir: cmd.tensorboard_dir,
                wandb_project: cmd.wandb_project,
                wandb_run: cmd.wandb_run,
                max_grad_norm: cmd.max_grad_norm,
                warmup_steps: cmd.warmup_steps,
                decay_steps: cmd.decay_steps,
                lr_schedule: cmd.lr_schedule,
                min_lr_ratio: cmd.min_lr_ratio,
                stable_ratio: cmd.stable_ratio,
                eval_every: cmd.eval_every,
                seed: cmd.seed,
                nf4: !cmd.no_nf4,
                fit: cmd.fit,
                vram_gb: cmd.vram_gb,
                ram_gb: cmd.ram_gb,
                host_embeddings: cmd.host_embeddings,
                stream_embeddings: cmd.stream_embeddings,
                host_layers: cmd.host_layers,
                host_checkpoints: cmd.host_checkpoints,
                checkpoint_blocks: cmd.checkpoint_blocks,
                checkpoint_layers: cmd.checkpoint_layers,
                async_checkpoints: cmd.async_checkpoints,
                activation_storage: cmd.activation_storage,
                backend: cmd.backend,
                chat: cmd.chat,
                no_think: cmd.no_think,
                system: cmd.system,
                chat_template: cmd.chat_template,
                base_id: cmd.base_id,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                lib_override,
                jsonl: cmd.jsonl,
            })?;
            println!("{}", serde_json::to_string(&report)?);
        }
        Commands::Coordinator(cmd) => {
            serve_coordinator(
                &cmd.bind,
                CoordinatorConfig {
                    expected_workers: cmd.workers,
                    fragments: cmd.fragments,
                    outer_lr: cmd.outer_lr,
                    outer_momentum: cmd.outer_momentum,
                    quorum: cmd.quorum,
                    staleness_decay: cmd.staleness_decay,
                    token: resolve_token(cmd.token.as_deref()),
                    quiet: false,
                },
                cmd.allow_unauthenticated,
            )?;
        }
        Commands::Generate(cmd) => {
            let report = generate_text(GenerateArgs {
                base: cmd.base,
                prompt: cmd.prompt,
                adapter: cmd.adapter,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                max_new_tokens: cmd.max_new_tokens,
                length: cmd.length,
                temperature: cmd.temperature,
                top_k: cmd.top_k,
                top_p: cmd.top_p,
                repeat_penalty: cmd.repeat_penalty,
                min_p: cmd.min_p,
                presence_penalty: cmd.presence_penalty,
                frequency_penalty: cmd.frequency_penalty,
                seed: cmd.seed,
                nf4: cmd.nf4,
                bf16: cmd.bf16,
                flash: cmd.flash,
                fit: cmd.fit,
                vram_gb: cmd.vram_gb,
                ram_gb: cmd.ram_gb,
                host_embeddings: cmd.host_embeddings,
                stream_embeddings: cmd.stream_embeddings,
                host_layers: cmd.host_layers,
                host_checkpoints: cmd.host_checkpoints,
                async_checkpoints: cmd.async_checkpoints,
                backend: cmd.backend,
                stop_on_eos: !cmd.no_stop_on_eos,
                stream: !cmd.json,
                chat: cmd.chat,
                no_think: cmd.no_think,
                system: cmd.system,
                chat_template: cmd.chat_template,
                quantize_lm_head: cmd.quantize_lm_head,
                kv_cache_quant: cmd.kv_cache_quant,
                cpu_moe_layers: cmd.n_cpu_moe,
                speculative: cmd.speculative,
                draft_model: cmd.draft_model,
                draft_adapter: cmd.draft_adapter,
                draft_tokens: cmd.draft_tokens,
                json_object: cmd.json_object,
                json_schema: cmd.json_schema,
                lib_override,
            })?;
            if cmd.json {
                println!("{}", serde_json::to_string(&report)?);
            }
        }
        Commands::Chat(cmd) => {
            run_chat(ChatArgs {
                base: cmd.base,
                adapter: cmd.adapter,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                length: cmd.length,
                max_new_tokens: cmd.max_new_tokens,
                temperature: cmd.temperature,
                top_k: cmd.top_k,
                top_p: cmd.top_p,
                repeat_penalty: cmd.repeat_penalty,
                min_p: cmd.min_p,
                presence_penalty: cmd.presence_penalty,
                frequency_penalty: cmd.frequency_penalty,
                seed: cmd.seed,
                nf4: !cmd.no_nf4,
                quantize_lm_head: !cmd.no_quantize_lm_head,
                kv_cache_quant: cmd.kv_cache_quant,
                cpu_moe_layers: cmd.n_cpu_moe,
                speculative: cmd.speculative,
                draft_model: cmd.draft_model,
                draft_adapter: cmd.draft_adapter,
                draft_tokens: cmd.draft_tokens,
                system: cmd.system,
                no_think: cmd.no_think,
                chat_template: cmd.chat_template,
                backend: cmd.backend,
                host_embeddings: cmd.host_embeddings,
                host_layers: cmd.host_layers,
                lib_override,
            })?;
        }
        Commands::Serve(cmd) => {
            let has_adapter = cmd.adapter.is_some();
            run_serve(ServeArgs {
                base: cmd.base,
                host: cmd.host,
                port: cmd.port,
                max_queue: cmd.max_queue,
                api_key: cmd.api_key,
                allow_unauthenticated: cmd.allow_unauthenticated,
                cors_origin: cmd.cors_origin,
                model_name: cmd.model_name,
                adapter: cmd.adapter,
                revision: cmd.revision,
                cache_dir: cmd.cache_dir,
                length: cmd.length,
                max_new_tokens: cmd.max_new_tokens,
                temperature: cmd.temperature,
                top_k: cmd.top_k,
                top_p: cmd.top_p,
                repeat_penalty: cmd.repeat_penalty,
                min_p: cmd.min_p,
                presence_penalty: cmd.presence_penalty,
                frequency_penalty: cmd.frequency_penalty,
                seed: cmd.seed,
                nf4: !cmd.no_nf4,
                quantize_lm_head: serve::resolve_serve_quantize_lm_head(
                    !cmd.no_nf4,
                    has_adapter,
                    cmd.no_quantize_lm_head,
                    cmd.quantize_lm_head,
                ),
                kv_cache_quant: cmd.kv_cache_quant,
                cpu_moe_layers: cmd.n_cpu_moe,
                paged_kv_pages: cmd.paged_kv_pages,
                prefill_chunk_tokens: cmd.prefill_chunk_tokens,
                speculative: cmd.speculative,
                draft_model: cmd.draft_model,
                draft_adapter: cmd.draft_adapter,
                draft_tokens: cmd.draft_tokens,
                system: cmd.system,
                no_think: cmd.no_think,
                chat_template: cmd.chat_template,
                backend: cmd.backend,
                no_ui: cmd.no_ui,
                runs_dir: cmd.runs_dir,
                prefix_cache_slots: cmd.prefix_cache_slots,
                prefix_cache_ram_mb: cmd.prefix_cache_ram_mb,
                prefix_cache_dir: cmd.prefix_cache_dir,
                prefix_cache_disk_gb: cmd.prefix_cache_disk_gb,
                adapter_specs: cmd.adapter_specs,
                adapters_dir: cmd.adapters_dir,
                models_dir: cmd.models_dir,
                keep_alive: cmd.keep_alive,
                mmproj: cmd.mmproj,
                max_batch_size: cmd.max_batch_size,
                batch_wait_ms: cmd.batch_wait_ms,
                host_embeddings: cmd.host_embeddings,
                host_layers: cmd.host_layers,
                lib_override,
            })?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let want_json_error = std::env::args().any(|arg| arg == "--json");
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if want_json_error {
                eprintln!("{}", json!({ "ok": false, "error": error.to_string() }));
            } else {
                eprintln!("Error: {error}");
            }
            ExitCode::FAILURE
        }
    }
}
