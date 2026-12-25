//! Model configuration validation, LoRA targets, and exact parameter specs.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value;

pub const LORA_TARGETS: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];
pub const DEFAULT_LORA_TARGETS: [&str; 2] = ["q_proj", "v_proj"];
pub const MLP_LORA_TARGETS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
pub const BACKENDS: [&str; 4] = ["native", "cudnn", "cutlass", "auto"];
pub const ACTIVATION_STORAGE: [&str; 4] = ["gpu", "host", "bf16", "bf16-host"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpActivation {
    Silu = 0,
    GeluTanh = 1,
}

impl Default for MlpActivation {
    fn default() -> Self {
        Self::Silu
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    None,
    Linear {
        factor: f64,
    },
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: usize,
    },
    Yarn {
        factor: f64,
        original_max_position_embeddings: usize,
        beta_fast: f64,
        beta_slow: f64,
        attention_factor: f64,
    },
    LongRope {
        factor: f64,
        short_factor: Vec<f64>,
        long_factor: Vec<f64>,
        original_max_position_embeddings: usize,
    },
}

impl Default for RopeScaling {
    fn default() -> Self {
        Self::None
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub raw: Value,
    pub model_type: String,
    pub tie_word_embeddings: bool,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub initializer_range: f32,
    pub eos_token_id: Option<usize>,
    pub eos_token_ids: Vec<usize>,
    pub sliding_window: Option<usize>,
    pub mlp_act: MlpActivation,
    pub rms_unit_offset: bool,
    pub embed_scale: f32,
    pub post_norms: bool,
    pub sliding_window_pattern: Vec<bool>,
    pub rope_local_theta: Option<f64>,
    pub rotary_dim: Option<usize>,
    #[allow(dead_code)]
    pub ple_dim: Option<usize>,
    pub is_bidirectional: bool,
}

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub tie_word_embeddings: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub eos_token_id: Option<usize>,
    pub eos_token_ids: Vec<usize>,
    pub layer_is_linear: Vec<bool>,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub gated_q_proj: bool,
    pub rms_unit_offset: bool,
    pub has_shared_expert: bool,
    pub mlp_act_mode: i32,
    pub has_attn_sinks: bool,
    pub qk_norm: bool,
    pub sliding_window: usize,
    pub layer_is_sliding: Vec<bool>,
}

impl Qwen35Config {
    pub fn is_moe(&self) -> bool {
        self.num_experts > 0
    }
}

pub fn is_qwen35_raw_config(raw: &Value) -> bool {
    let text = raw.get("text_config").unwrap_or(raw);
    let model_type = text
        .get("model_type")
        .or_else(|| raw.get("model_type"))
        .and_then(Value::as_str);
    matches!(
        model_type,
        Some(
            "qwen3_5"
                | "qwen3_5_text"
                | "qwen3_5_moe"
                | "qwen3_5_moe_text"
                | "qwen3_moe"
                | "gpt_oss"
        )
    )
}

pub fn parse_qwen35_config(raw: Value) -> Result<Qwen35Config> {
    let text = raw.get("text_config").unwrap_or(&raw);
    let text_model_type = text.get("model_type").and_then(Value::as_str).unwrap_or("");
    let (is_moe, is_qwen3_moe, is_gpt_oss) = match text_model_type {
        "qwen3_5" | "qwen3_5_text" => (false, false, false),
        "qwen3_5_moe" | "qwen3_5_moe_text" => (true, false, false),
        "qwen3_moe" => (true, true, false),
        "gpt_oss" => (true, false, true),
        _ => bail!(
            "Expected Qwen 3.5 / Qwen3-MoE / gpt-oss config (qwen3_5, qwen3_5_text, qwen3_5_moe, qwen3_5_moe_text, qwen3_moe, or gpt_oss)"
        ),
    };
    let is_hybrid_linear = !is_qwen3_moe && !is_gpt_oss;
    let gated_q_proj = is_hybrid_linear;
    let rms_unit_offset = is_hybrid_linear;
    let has_shared_expert = is_moe && is_hybrid_linear;
    let mlp_act_mode = if is_gpt_oss { 1 } else { 0 };
    let has_attn_sinks = is_gpt_oss;
    let qk_norm = !is_gpt_oss;
    let tie_word_embeddings = text
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .or_else(|| raw.get("tie_word_embeddings").and_then(Value::as_bool))
        .unwrap_or(false);
    let hidden_size = req_usize(text, "hidden_size")?;
    let (
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        intermediate_size,
    ) = if is_moe {
        let num_experts = text
            .get("num_experts")
            .or_else(|| text.get("num_local_experts"))
            .and_then(Value::as_u64)
            .map(|value| value as usize)
            .context("Missing `num_experts` / `num_local_experts` in MoE config")?;
        let num_experts_per_tok = req_usize(text, "num_experts_per_tok")?;
        let moe_intermediate_size = text
            .get("moe_intermediate_size")
            .or_else(|| text.get("intermediate_size"))
            .and_then(Value::as_u64)
            .map(|value| value as usize)
            .context("Missing `moe_intermediate_size` / `intermediate_size` in MoE config")?;
        let shared_expert_intermediate_size = if has_shared_expert {
            req_usize(text, "shared_expert_intermediate_size")?
        } else {
            text.get("shared_expert_intermediate_size")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(moe_intermediate_size)
        };
        if num_experts == 0 || num_experts > 1024 {
            bail!("Invalid MoE num_experts ({num_experts}); expected 1..=1024");
        }
        if num_experts_per_tok == 0 || num_experts_per_tok > num_experts {
            bail!(
                "Invalid MoE num_experts_per_tok ({num_experts_per_tok}) for num_experts={num_experts}"
            );
        }
        if moe_intermediate_size == 0 || shared_expert_intermediate_size == 0 {
            bail!("MoE intermediate sizes must be positive");
        }
        if is_hybrid_linear
            && text
                .get("mlp_only_layers")
                .and_then(Value::as_array)
                .is_some_and(|items| !items.is_empty())
        {
            bail!("Non-empty mlp_only_layers is not yet supported for Qwen 3.5 MoE");
        }
        (
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            shared_expert_intermediate_size,
        )
    } else {
        let intermediate_size = req_usize(text, "intermediate_size")?;
        (0, 0, 0, 0, intermediate_size)
    };
    let num_hidden_layers = req_usize(text, "num_hidden_layers")?;
    let num_attention_heads = req_usize(text, "num_attention_heads")?;
    let num_key_value_heads = text
        .get("num_key_value_heads")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(num_attention_heads);
    let head_dim = text
        .get("head_dim")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(hidden_size / num_attention_heads);
    let vocab_size = req_usize(text, "vocab_size")?;
    let max_position_embeddings = req_usize(text, "max_position_embeddings")?;
    let rms_norm_eps = text
        .get("rms_norm_eps")
        .and_then(Value::as_f64)
        .context("Missing numeric `rms_norm_eps` in config")? as f32;
    let rope_params = text.get("rope_parameters").unwrap_or(text);
    let rope_theta = rope_params
        .get("rope_theta")
        .and_then(Value::as_f64)
        .unwrap_or(if is_hybrid_linear { 10_000_000.0 } else { 150_000.0 });
    let partial_rotary_factor = rope_params
        .get("partial_rotary_factor")
        .and_then(Value::as_f64)
        .unwrap_or(if is_hybrid_linear { 0.25 } else { 1.0 });
    let rotary_dim = ((head_dim as f64) * partial_rotary_factor).round() as usize;
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        bail!("Invalid rotary_dim ({rotary_dim}) for head_dim {head_dim}");
    }
    let (
        linear_conv_kernel_dim,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        layer_is_linear,
    ) = if is_hybrid_linear {
        let conv_k = text
            .get("linear_conv_kernel_dim")
            .and_then(Value::as_u64)
            .map(|value| value as usize)
            .unwrap_or(4);
        let lin_k_heads = req_usize(text, "linear_num_key_heads")?;
        let lin_v_heads = req_usize(text, "linear_num_value_heads")?;
        let lin_kd = req_usize(text, "linear_key_head_dim")?;
        let lin_vd = req_usize(text, "linear_value_head_dim")?;
        let flags = match text.get("layer_types").and_then(Value::as_array) {
            Some(entries) => {
                if entries.len() != num_hidden_layers {
                    bail!(
                        "Qwen 3.5 layer_types length ({}) does not match num_hidden_layers ({num_hidden_layers})",
                        entries.len()
                    );
                }
                let mut out_flags = Vec::with_capacity(entries.len());
                for entry in entries {
                    match entry.as_str() {
                        Some("linear_attention") => out_flags.push(true),
                        Some("full_attention") => out_flags.push(false),
                        other => bail!("Unsupported Qwen 3.5 layer type: {other:?}"),
                    }
                }
                out_flags
            }
            None => {
                let interval = text
                    .get("full_attention_interval")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize)
                    .unwrap_or(4);
                (0..num_hidden_layers)
                    .map(|layer_index| (layer_index + 1) % interval != 0)
                    .collect()
            }
        };
        (conv_k, lin_k_heads, lin_v_heads, lin_kd, lin_vd, flags)
    } else {
        (4, 1, 1, 1, 1, vec![false; num_hidden_layers])
    };
    let sliding_window = text
        .get("sliding_window")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(0);
    let layer_is_sliding = if is_gpt_oss && sliding_window > 0 {
        match text.get("layer_types").and_then(Value::as_array) {
            Some(entries) if entries.len() == num_hidden_layers => entries
                .iter()
                .map(|entry| entry.as_str() == Some("sliding_attention"))
                .collect(),
            _ => (0..num_hidden_layers).map(|layer_index| layer_index % 2 == 0).collect(),
        }
    } else {
        vec![false; num_hidden_layers]
    };
    let eos_token_ids: Vec<usize> = match text
        .get("eos_token_id")
        .or_else(|| raw.get("eos_token_id"))
    {
        Some(Value::Number(num)) => num
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(items)) => {
            let mut ids = Vec::new();
            for item in items {
                let Some(token_id) = item.as_u64().and_then(|value| usize::try_from(value).ok())
                else {
                    bail!("Expected integer EOS token IDs");
                };
                if !ids.contains(&token_id) {
                    ids.push(token_id);
                }
            }
            ids
        }
        _ => Vec::new(),
    };
    let eos_token_id = eos_token_ids.first().copied();
    Ok(Qwen35Config {
        tie_word_embeddings,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        vocab_size,
        max_position_embeddings,
        rms_norm_eps,
        rope_theta,
        eos_token_id,
        eos_token_ids,
        layer_is_linear,
        linear_conv_kernel_dim,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        gated_q_proj,
        rms_unit_offset,
        has_shared_expert,
        mlp_act_mode,
        has_attn_sinks,
        qk_norm,
        sliding_window,
        layer_is_sliding,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub batch: usize,
    pub length: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub rank: usize,
    pub layers: usize,
}

impl Dims {
    pub fn as_array(&self) -> [usize; 9] {
        [
            self.batch,
            self.length,
            self.hidden,
            self.heads,
            self.kv_heads,
            self.intermediate,
            self.vocab,
            self.rank,
            self.layers,
        ]
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

#[derive(Debug, Clone)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

impl ParamSpec {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

fn is_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(num)) => num.as_f64().unwrap_or(0.0) != 0.0,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

fn req_usize(raw: &Value, key: &str) -> Result<usize> {
    let value = raw
        .get(key)
        .with_context(|| format!("Missing config field `{key}`"))?;
    match value {
        Value::Number(num) => num
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .with_context(|| format!("Invalid integer for config field `{key}`")),
        _ => bail!("Expected integer for config field `{key}`"),
    }
}

pub fn read_config_value(folder: &Path) -> Result<Value> {
    if crate::gguf::is_gguf_path(folder) {
        return crate::gguf::read_config_value(folder);
    }
    let path = folder.join("config.json");
    let text = fs::read_to_string(&path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in {}", path.display()))?;
    Ok(value)
}

pub fn parse_rope_scaling(
    raw: &Value,
    default_max_position_embeddings: usize,
) -> Result<RopeScaling> {
    let field = match raw.get("rope_scaling") {
        Some(value) if !value.is_null() => Some(value),
        _ => match raw.get("rope_parameters") {
            Some(value) if !value.is_null() => Some(value),
            _ => None,
        },
    };
    let Some(spec) = field else {
        return Ok(RopeScaling::None);
    };
    let object = spec
        .as_object()
        .context("Config field `rope_scaling` must be a JSON object")?;
    let rope_type = object
        .get("rope_type")
        .or_else(|| object.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_ascii_lowercase();
    if rope_type == "default" || rope_type == "none" {
        return Ok(RopeScaling::None);
    }
    let factor = object
        .get("factor")
        .and_then(Value::as_f64)
        .context("rope_scaling requires numeric `factor`")?;
    if !(factor.is_finite() && factor >= 1.0) {
        bail!("rope_scaling `factor` must be finite and >= 1.0, got {factor}");
    }
    match rope_type.as_str() {
        "linear" => Ok(RopeScaling::Linear { factor }),
        "llama3" => {
            let low_freq_factor = object
                .get("low_freq_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            let high_freq_factor = object
                .get("high_freq_factor")
                .and_then(Value::as_f64)
                .unwrap_or(4.0);
            let original_max_position_embeddings = object
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(8192);
            if !(low_freq_factor.is_finite()
                && low_freq_factor > 0.0
                && high_freq_factor.is_finite()
                && high_freq_factor > low_freq_factor
                && original_max_position_embeddings > 0)
            {
                bail!("Invalid llama3 rope_scaling parameters");
            }
            Ok(RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            })
        }
        "yarn" => {
            let original_max_position_embeddings = object
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(default_max_position_embeddings);
            let beta_fast = object
                .get("beta_fast")
                .and_then(Value::as_f64)
                .unwrap_or(32.0);
            let beta_slow = object
                .get("beta_slow")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            let get_mscale = |scale: f64, mscale: f64| -> f64 {
                if scale <= 1.0 {
                    1.0
                } else {
                    0.1 * mscale * scale.ln() + 1.0
                }
            };
            let attention_factor = match object.get("attention_factor").and_then(Value::as_f64) {
                Some(explicit) => explicit,
                None => {
                    let mscale = object.get("mscale").and_then(Value::as_f64);
                    let mscale_all_dim = object.get("mscale_all_dim").and_then(Value::as_f64);
                    match (mscale, mscale_all_dim) {
                        (Some(ms), Some(mad)) if ms > 0.0 && mad > 0.0 => {
                            get_mscale(factor, ms) / get_mscale(factor, mad)
                        }
                        (Some(ms), None) if ms > 0.0 => get_mscale(factor, ms),
                        _ => get_mscale(factor, 1.0),
                    }
                }
            };
            if !(original_max_position_embeddings > 0
                && beta_fast.is_finite()
                && beta_slow.is_finite()
                && beta_fast > beta_slow
                && attention_factor.is_finite()
                && attention_factor > 0.0)
            {
                bail!("Invalid yarn rope_scaling parameters");
            }
            Ok(RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
            })
        }
        "longrope" | "su" => {
            let original_max_position_embeddings = object
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(default_max_position_embeddings);
            let read_factors = |key: &str| -> Result<Vec<f64>> {
                let items = object
                    .get(key)
                    .and_then(Value::as_array)
                    .with_context(|| format!("longrope scaling requires `{key}` array"))?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let value = item
                        .as_f64()
                        .with_context(|| format!("longrope `{key}` entries must be numeric"))?;
                    if !(value.is_finite() && value > 0.0) {
                        bail!("longrope `{key}` entries must be finite and positive");
                    }
                    out.push(value);
                }
                Ok(out)
            };
            let short_factor = read_factors("short_factor")?;
            let long_factor = read_factors("long_factor")?;
            if short_factor.is_empty() || short_factor.len() != long_factor.len() {
                bail!("longrope short_factor and long_factor must be non-empty and equal length");
            }
            Ok(RopeScaling::LongRope {
                factor,
                short_factor,
                long_factor,
                original_max_position_embeddings,
            })
        }
        other => bail!(
            "Unsupported rope_scaling type `{other}` (supported: linear, llama3, yarn, longrope)"
        ),
    }
}

pub fn parse_config(raw: Value) -> Result<ModelConfig> {
    let text = raw
        .get("text_config")
        .filter(|value| value.is_object())
        .unwrap_or(&raw);
    let model_type = text
        .get("model_type")
        .or_else(|| raw.get("model_type"))
        .and_then(Value::as_str)
        .context("Missing config field `model_type`")?
        .to_string();
    let is_bidirectional = matches!(
        model_type.as_str(),
        "gemma_embedding" | "gemma-embedding" | "modern_bert" | "modern-bert" | "bert"
    );
    let is_gemma = matches!(
        model_type.as_str(),
        "gemma3" | "gemma3_text" | "gemma4" | "gemma_embedding" | "gemma-embedding"
    );
    let is_mistral_family = matches!(
        model_type.as_str(),
        "mistral" | "mistral3" | "ministral3" | "ministral"
    );
    let is_phi3 = model_type == "phi3";
    let tie_word_embeddings = text
        .get("tie_word_embeddings")
        .or_else(|| raw.get("tie_word_embeddings"))
        .and_then(Value::as_bool)
        .unwrap_or(is_gemma);
    let hidden_act_raw = text
        .get("hidden_activation")
        .or_else(|| text.get("hidden_act"))
        .and_then(Value::as_str)
        .unwrap_or(if is_gemma { "gelu_pytorch_tanh" } else { "silu" });
    let mlp_act = match hidden_act_raw {
        "silu" => MlpActivation::Silu,
        "gelu_pytorch_tanh" | "gelu_approx" | "gelu" if is_gemma => MlpActivation::GeluTanh,
        _ => bail!(
            "Expected Llama, Qwen2, Qwen3, Mistral, Mistral3, Phi3, or Gemma3/4 with supported activation"
        ),
    };
    let bad_layer = text
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|items| {
            items.iter().any(|layer_type| {
                !matches!(
                    layer_type.as_str(),
                    Some("full_attention") | Some("sliding_attention")
                )
            })
        })
        .unwrap_or(false);
    let sliding_window = match text.get("sliding_window") {
        Some(Value::Number(num)) => num
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value > 0),
        _ => None,
    };
    let use_sliding_window = text.get("use_sliding_window").and_then(Value::as_bool);
    let sliding_window_bad = !is_mistral_family
        && !is_gemma
        && !is_phi3
        && is_truthy(text.get("sliding_window"))
        && use_sliding_window != Some(false);
    if !matches!(
        model_type.as_str(),
        "llama" | "qwen2" | "qwen3" | "mistral" | "mistral3" | "ministral3" | "ministral" | "phi3" | "gemma3" | "gemma3_text" | "gemma4" | "gemma_embedding" | "gemma-embedding" | "modern_bert" | "modern-bert" | "bert"
    ) || is_truthy(text.get("attention_bias"))
        || is_truthy(text.get("mlp_bias"))
        || is_truthy(text.get("rope_interleaved"))
        || is_truthy(text.get("attention_dropout"))
        || (is_truthy(text.get("use_sliding_window")) && !is_gemma && !is_mistral_family)
        || is_truthy(text.get("use_mrope"))
        || sliding_window_bad
        || bad_layer
    {
        bail!("Expected Llama, Qwen2, Qwen3, Mistral, Mistral3, Phi3, or Gemma3/4 with standard RoPE, SiLU/GeGLU and no dropout");
    }
    let hidden_size = req_usize(text, "hidden_size")?;
    let num_attention_heads = req_usize(text, "num_attention_heads")?;
    let num_key_value_heads = if text.get("num_key_value_heads").is_some() {
        req_usize(text, "num_key_value_heads")?
    } else {
        num_attention_heads
    };
    let head_dim = match text.get("head_dim") {
        None | Some(Value::Null) => None,
        Some(_) => Some(req_usize(text, "head_dim")?),
    };
    let intermediate_size = req_usize(text, "intermediate_size")?;
    let vocab_size = req_usize(text, "vocab_size")?;
    let num_hidden_layers = req_usize(text, "num_hidden_layers")?;
    let max_position_embeddings = req_usize(text, "max_position_embeddings")?;
    let rope_scaling = parse_rope_scaling(text, max_position_embeddings)?;
    let rms_norm_eps = text
        .get("rms_norm_eps")
        .and_then(Value::as_f64)
        .context("Missing numeric `rms_norm_eps`")? as f32;
    let rope_theta = text
        .get("rope_theta")
        .and_then(Value::as_f64)
        .or_else(|| {
            text.get("rope_parameters")
                .and_then(|params| params.get("rope_theta"))
                .and_then(Value::as_f64)
        })
        .unwrap_or(10000.0);
    let rope_local_theta = text
        .get("rope_local_base_freq")
        .and_then(Value::as_f64)
        .or_else(|| if is_gemma { Some(10000.0) } else { None });
    let resolved_head_dim = head_dim.unwrap_or(hidden_size / num_attention_heads);
    let rotary_dim = text
        .get("partial_rotary_factor")
        .and_then(Value::as_f64)
        .or_else(|| {
            text.get("rope_parameters")
                .and_then(|params| params.get("partial_rotary_factor"))
                .and_then(Value::as_f64)
        })
        .map(|factor| ((resolved_head_dim as f64) * factor).round() as usize)
        .filter(|&dim| dim > 0 && dim < resolved_head_dim && dim % 2 == 0);
    let sliding_window_pattern: Vec<bool> = if is_gemma && sliding_window.is_some() {
        match text.get("layer_types").and_then(Value::as_array) {
            Some(items) if items.len() == num_hidden_layers => items
                .iter()
                .map(|item| item.as_str() == Some("sliding_attention"))
                .collect(),
            _ => {
                let pattern = text
                    .get("sliding_window_pattern")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize)
                    .unwrap_or(6);
                (0..num_hidden_layers)
                    .map(|layer_index| pattern > 0 && (layer_index + 1) % pattern != 0)
                    .collect()
            }
        }
    } else if is_mistral_family && sliding_window.is_some() {
        vec![true; num_hidden_layers]
    } else {
        vec![false; num_hidden_layers]
    };
    let ple_dim = text
        .get("hidden_size_per_layer_input")
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .filter(|&value| value > 0);
    let initializer_range = text
        .get("initializer_range")
        .and_then(Value::as_f64)
        .unwrap_or(0.02) as f32;
    let eos_token_ids: Vec<usize> = match text
        .get("eos_token_id")
        .or_else(|| raw.get("eos_token_id"))
    {
        Some(Value::Number(num)) => num
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(items)) => {
            let mut ids = Vec::new();
            for item in items {
                let Some(token_id) = item.as_u64().and_then(|value| usize::try_from(value).ok())
                else {
                    bail!("Expected integer EOS token IDs");
                };
                if !ids.contains(&token_id) {
                    ids.push(token_id);
                }
            }
            ids
        }
        _ => Vec::new(),
    };
    let eos_token_id = eos_token_ids.first().copied();
    let embed_scale = if is_gemma {
        (hidden_size as f64).sqrt() as f32
    } else {
        1.0
    };
    Ok(ModelConfig {
        raw,
        model_type: model_type.clone(),
        tie_word_embeddings,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        intermediate_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        rms_norm_eps,
        rope_theta,
        rope_scaling,
        initializer_range,
        eos_token_id,
        eos_token_ids,
        sliding_window: if is_mistral_family || is_gemma || is_phi3 {
            sliding_window
        } else {
            None
        },
        mlp_act,
        rms_unit_offset: is_gemma,
        embed_scale,
        post_norms: is_gemma,
        sliding_window_pattern,
        rope_local_theta,
        rotary_dim,
        ple_dim,
        is_bidirectional,
    })
}

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<i32>,
}

pub fn build_target_layer_ids(num_target_layers: usize, num_draft_layers: usize) -> Vec<i32> {
    if num_draft_layers == 1 {
        return vec![(num_target_layers / 2) as i32];
    }
    let start = 1.0f64;
    let end = (num_target_layers.saturating_sub(3)) as f64;
    let span = end - start;
    (0..num_draft_layers)
        .map(|i| (start + (i as f64 * span) / ((num_draft_layers - 1) as f64)).round() as i32)
        .collect()
}

pub fn is_dflash_raw_config(raw: &Value) -> bool {
    if raw.get("dflash_config").is_some_and(Value::is_object) {
        return true;
    }
    raw.get("architectures")
        .and_then(Value::as_array)
        .map(|items| items.iter().any(|item| item.as_str() == Some("DFlashDraftModel")))
        .unwrap_or(false)
}

pub fn parse_dflash_config(
    draft: &ModelConfig,
    target: &ModelConfig,
) -> Result<Option<DFlashConfig>> {
    if !is_dflash_raw_config(&draft.raw) {
        return Ok(None);
    }
    if draft.hidden_size != target.hidden_size {
        bail!(
            "DFlash draft hidden_size ({}) must match target hidden_size ({})",
            draft.hidden_size,
            target.hidden_size
        );
    }
    if draft.vocab_size != target.vocab_size {
        bail!(
            "DFlash draft vocab_size ({}) must match target vocab_size ({})",
            draft.vocab_size,
            target.vocab_size
        );
    }
    let block_size = draft
        .raw
        .get("block_size")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(16);
    if !(2..=16).contains(&block_size) {
        bail!("DFlash block_size ({block_size}) must be between 2 and 16");
    }
    let dflash_section = draft.raw.get("dflash_config").and_then(Value::as_object);
    let mask_token_id = dflash_section
        .and_then(|section| section.get("mask_token_id"))
        .and_then(Value::as_u64)
        .context("DFlash config missing integer `dflash_config.mask_token_id`")?
        as i32;
    if mask_token_id < 0 || (mask_token_id as usize) >= target.vocab_size {
        bail!(
            "DFlash mask_token_id ({mask_token_id}) out of target vocab range ({})",
            target.vocab_size
        );
    }
    let target_layer_ids = match dflash_section.and_then(|section| section.get("target_layer_ids")) {
        Some(Value::Array(items)) if !items.is_empty() => {
            let mut ids = Vec::with_capacity(items.len());
            for item in items {
                let id = item
                    .as_u64()
                    .context("DFlash target_layer_ids must contain nonnegative integers")?
                    as i32;
                ids.push(id);
            }
            ids
        }
        _ => build_target_layer_ids(target.num_hidden_layers, draft.num_hidden_layers),
    };
    if target_layer_ids.is_empty() || target_layer_ids.len() > 16 {
        bail!(
            "DFlash target_layer_ids count ({}) must be between 1 and 16",
            target_layer_ids.len()
        );
    }
    for &layer_id in &target_layer_ids {
        if layer_id < 0 || (layer_id as usize) >= target.num_hidden_layers {
            bail!(
                "DFlash target layer id {layer_id} out of range for target with {} layers",
                target.num_hidden_layers
            );
        }
    }
    Ok(Some(DFlashConfig {
        block_size,
        mask_token_id,
        target_layer_ids,
    }))
}

pub fn read_config(folder: &Path) -> Result<ModelConfig> {
    parse_config(read_config_value(folder)?)
}

pub fn shape(config: &ModelConfig, batch: usize, length: usize, rank: usize) -> Result<Dims> {
    if config.model_type == "mistral" {
        if let Some(window) = config.sliding_window {
            if length > window {
                bail!(
                    "Mistral sliding_window ({window}) is smaller than --length {length}; use --length <= {window}"
                );
            }
        }
    }
    let mut dims = Dims {
        batch,
        length,
        hidden: config.hidden_size,
        heads: config.num_attention_heads,
        kv_heads: config.num_key_value_heads,
        head_dim: 0,
        intermediate: config.intermediate_size,
        vocab: config.vocab_size,
        rank,
        layers: config.num_hidden_layers,
    };
    for (idx, value) in dims.as_array().iter().copied().enumerate() {
        let min_val = if idx == 7 { 0 } else { 1 };
        if value < min_val || value > (1 << 20) {
            bail!("Invalid dimensions");
        }
    }
    let head_dim = match config.head_dim {
        Some(value) => {
            if value < 1 || value > (1 << 20) {
                bail!("Invalid dimensions");
            }
            value
        }
        None => {
            if dims.hidden % dims.heads != 0 {
                bail!("Invalid head grouping, length or tensor size");
            }
            dims.hidden / dims.heads
        }
    };
    dims.head_dim = head_dim;
    let q_dim = dims
        .heads
        .checked_mul(head_dim)
        .context("Query dimension overflow")?;
    let proj_elems = dims
        .hidden
        .checked_mul(q_dim)
        .context("Projection element overflow")?;
    let max_inner = dims.hidden.max(dims.intermediate).max(dims.rank).max(q_dim);
    let rows = dims
        .batch
        .checked_mul(dims.length)
        .context("Batch * length overflow")?;
    let tensor_elems = rows
        .checked_mul(max_inner)
        .context("Tensor element overflow")?;
    if dims.heads % dims.kv_heads != 0
        || head_dim % 2 != 0
        || q_dim > (1 << 20)
        || dims.length > config.max_position_embeddings
        || rows > 65536
        || dims.layers > 256
        || tensor_elems >= (1usize << 31)
        || proj_elems >= (1usize << 31)
    {
        bail!("Invalid head grouping, length or tensor size");
    }
    Ok(dims)
}

pub fn resolve_lora_targets(targets: Option<&str>, rank: usize) -> Result<Vec<String>> {
    if rank == 0 {
        if let Some(raw) = targets {
            if !raw.trim().is_empty() {
                bail!("LoRA targets require a positive rank");
            }
        }
        return Ok(Vec::new());
    }
    let Some(raw) = targets else {
        return Ok(DEFAULT_LORA_TARGETS.iter().map(|item| item.to_string()).collect());
    };
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "qv" => return Ok(vec!["q_proj".into(), "v_proj".into()]),
        "attn" => {
            return Ok(vec![
                "q_proj".into(),
                "k_proj".into(),
                "v_proj".into(),
                "o_proj".into(),
            ])
        }
        "mlp" => {
            return Ok(vec![
                "gate_proj".into(),
                "up_proj".into(),
                "down_proj".into(),
            ])
        }
        "all" => return Ok(LORA_TARGETS.iter().map(|item| item.to_string()).collect()),
        _ => {}
    }
    let items: Vec<&str> = trimmed
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect();
    if items.is_empty() || items.iter().any(|item| !LORA_TARGETS.contains(item)) {
        bail!("Unknown LoRA target. Choose from: qv, attn, mlp, all, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj");
    }
    let chosen: HashSet<&str> = items.into_iter().collect();
    Ok(LORA_TARGETS
        .iter()
        .filter(|name| chosen.contains(*name))
        .map(|name| name.to_string())
        .collect())
}

pub fn resolve_lora_targets_slice(targets: &[String], rank: usize) -> Result<Vec<String>> {
    if rank == 0 {
        if !targets.is_empty() {
            bail!("LoRA targets require a positive rank");
        }
        return Ok(Vec::new());
    }
    if targets.is_empty() || targets.iter().any(|target| !LORA_TARGETS.contains(&target.as_str())) {
        bail!("Unknown LoRA target in adapter metadata");
    }
    let chosen: HashSet<&str> = targets.iter().map(String::as_str).collect();
    Ok(LORA_TARGETS
        .iter()
        .filter(|name| chosen.contains(*name))
        .map(|name| name.to_string())
        .collect())
}

pub fn lora_target_mask(targets: &[String]) -> i32 {
    let mut mask = 0i32;
    for name in targets {
        if let Some(pos) = LORA_TARGETS.iter().position(|t| t == name) {
            mask |= 1 << pos;
        }
    }
    mask
}

pub fn is_default_targets(targets: &[String]) -> bool {
    targets.len() == DEFAULT_LORA_TARGETS.len()
        && targets[0] == DEFAULT_LORA_TARGETS[0]
        && targets[1] == DEFAULT_LORA_TARGETS[1]
}

pub fn resolve_lora_alpha(alpha: Option<f64>, rank: usize) -> Result<f64> {
    if rank == 0 {
        if alpha.is_some() {
            bail!("LoRA alpha requires a positive rank");
        }
        return Ok(0.0);
    }
    let value = alpha.unwrap_or(rank as f64);
    if !value.is_finite() || value <= 0.0 {
        bail!("LoRA alpha must be finite and positive");
    }
    Ok(value)
}

pub fn validate_storage(
    storage: &str,
    bf16: bool,
    flash: bool,
    rank: usize,
    checkpoint: bool,
    depth: usize,
) -> Result<()> {
    if !ACTIVATION_STORAGE.contains(&storage) {
        bail!("Unknown activation storage");
    }
    if storage != "gpu" && !(bf16 && flash && rank > 0 && checkpoint) {
        bail!("Host or BF16 checkpoints require BF16 Flash LoRA with block checkpointing");
    }
    if matches!(storage, "host" | "bf16-host") && depth < 3 {
        bail!("Offload requires at least three blocks");
    }
    Ok(())
}

pub fn backend_index(backend: &str) -> Result<usize> {
    BACKENDS
        .iter()
        .position(|b| *b == backend)
        .context("Invalid attention backend or workspace limit")
}

pub fn storage_index(storage: &str) -> Result<usize> {
    ACTIVATION_STORAGE
        .iter()
        .position(|entry| *entry == storage)
        .context("Unknown activation storage")
}

pub fn attention_budget(
    mib: Option<i32>,
    dims: &Dims,
    nf4: bool,
    checkpoint: bool,
) -> Result<i32> {
    if let Some(value) = mib {
        if value < 0 {
            bail!("Invalid attention workspace limit");
        }
        return Ok(value);
    }
    if nf4 && checkpoint {
        let computed = ((dims.batch * dims.length * dims.intermediate * 4) >> 20) as i32;
        return Ok(computed.max(256));
    }
    Ok(256)
}

pub fn specs(
    dims: &Dims,
    tied: bool,
    qkv_bias: bool,
    qk_norm: bool,
    targets: &[String],
) -> Vec<ParamSpec> {
    let h = dims.hidden;
    let head_dim = dims.head_dim;
    let q_width = dims.q_dim();
    let kv_width = dims.kv_dim();
    let ff = dims.intermediate;
    let vocab = dims.vocab;
    let rank = dims.rank;
    let depth = dims.layers;
    let chosen: HashSet<&str> = if rank > 0 {
        targets.iter().map(String::as_str).collect()
    } else {
        HashSet::new()
    };
    let mut out = Vec::new();
    out.push(ParamSpec {
        name: "model.embed_tokens.weight".into(),
        shape: vec![vocab, h],
    });
    for layer in 0..depth {
        let prefix = format!("model.layers.{layer}.");
        out.push(ParamSpec {
            name: format!("{prefix}input_layernorm.weight"),
            shape: vec![h],
        });
        for (short, out_dim, in_dim) in [
            ("q", q_width, h),
            ("k", kv_width, h),
            ("v", kv_width, h),
            ("o", h, q_width),
        ] {
            let proj = format!("{prefix}self_attn.{short}_proj.");
            out.push(ParamSpec {
                name: format!("{proj}weight"),
                shape: vec![out_dim, in_dim],
            });
            if qkv_bias && short != "o" {
                out.push(ParamSpec {
                    name: format!("{proj}bias"),
                    shape: vec![out_dim],
                });
            }
            let full = format!("{short}_proj");
            if rank > 0 && chosen.contains(full.as_str()) {
                out.push(ParamSpec {
                    name: format!("{proj}lora_A.weight"),
                    shape: vec![rank, in_dim],
                });
                out.push(ParamSpec {
                    name: format!("{proj}lora_B.weight"),
                    shape: vec![out_dim, rank],
                });
            }
            if qk_norm && matches!(short, "q" | "k") {
                out.push(ParamSpec {
                    name: format!("{prefix}self_attn.{short}_norm.weight"),
                    shape: vec![head_dim],
                });
            }
        }
        out.push(ParamSpec {
            name: format!("{prefix}post_attention_layernorm.weight"),
            shape: vec![h],
        });
        for (short, out_dim, in_dim) in [("gate", ff, h), ("up", ff, h), ("down", h, ff)] {
            let proj = format!("{prefix}mlp.{short}_proj.");
            out.push(ParamSpec {
                name: format!("{proj}weight"),
                shape: vec![out_dim, in_dim],
            });
            let full = format!("{short}_proj");
            if rank > 0 && chosen.contains(full.as_str()) {
                out.push(ParamSpec {
                    name: format!("{proj}lora_A.weight"),
                    shape: vec![rank, in_dim],
                });
                out.push(ParamSpec {
                    name: format!("{proj}lora_B.weight"),
                    shape: vec![out_dim, rank],
                });
            }
        }
    }
    out.push(ParamSpec {
        name: "model.norm.weight".into(),
        shape: vec![h],
    });
    if !tied {
        out.push(ParamSpec {
            name: "lm_head.weight".into(),
            shape: vec![vocab, h],
        });
    }
    out
}

pub fn has_mlp_lora(targets: &[String]) -> bool {
    targets
        .iter()
        .any(|t| MLP_LORA_TARGETS.contains(&t.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen2_7b_config() -> ModelConfig {
        parse_config(serde_json::json!({
            "model_type": "qwen2",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 3584,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "intermediate_size": 18944,
            "num_hidden_layers": 28,
            "vocab_size": 152064,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32768
        }))
        .unwrap()
    }

    #[test]
    fn lora_target_presets_and_masks() {
        assert_eq!(
            resolve_lora_targets(None, 4).unwrap(),
            vec!["q_proj", "v_proj"]
        );
        assert_eq!(lora_target_mask(&resolve_lora_targets(None, 4).unwrap()), 5);
        let all = resolve_lora_targets(Some("all"), 4).unwrap();
        assert_eq!(all.len(), 7);
        assert_eq!(lora_target_mask(&all), 127);
        assert_eq!(
            resolve_lora_targets(Some("down_proj, q_proj"), 4).unwrap(),
            vec!["q_proj", "down_proj"]
        );
        assert!(resolve_lora_targets(Some("bad_proj"), 4).is_err());
        assert!(resolve_lora_targets(Some("q_proj"), 0).is_err());
    }

    #[test]
    fn lora_alpha_validation() {
        assert_eq!(resolve_lora_alpha(None, 0).unwrap(), 0.0);
        assert_eq!(resolve_lora_alpha(None, 8).unwrap(), 8.0);
        assert_eq!(resolve_lora_alpha(Some(16.0), 8).unwrap(), 16.0);
        assert!(resolve_lora_alpha(Some(8.0), 0).is_err());
        assert!(resolve_lora_alpha(Some(0.0), 4).is_err());
    }

    #[test]
    fn specs_match_qwen2_all_targets() {
        let config = qwen2_7b_config();
        let dims = shape(&config, 1, 8192, 4).unwrap();
        let targets = resolve_lora_targets(Some("all"), 4).unwrap();
        let list = specs(&dims, config.tie_word_embeddings, true, false, &targets);
        // 1 embed + 28 * (2 norm + 7 weight + 3 bias + 14 lora) + 1 final norm + 1 lm_head
        assert_eq!(list.len(), 1 + 28 * 26 + 2);
        assert_eq!(list[0].name, "model.embed_tokens.weight");
        assert_eq!(list.last().unwrap().name, "lm_head.weight");
    }

    #[test]
    fn parses_single_and_array_eos_token_ids() {
        let single = parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 64,
            "eos_token_id": 2
        }))
        .unwrap();
        assert_eq!(single.eos_token_id, Some(2));
        assert_eq!(single.eos_token_ids, vec![2]);

        let array = parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 200000,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 64,
            "eos_token_id": [128001, 128009, 128001]
        }))
        .unwrap();
        assert_eq!(array.eos_token_id, Some(128001));
        assert_eq!(array.eos_token_ids, vec![128001, 128009]);
    }

    #[test]
    fn decoupled_head_dim_specs_and_validation() {
        let qwen3_06b = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "head_dim": 128,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 40960
        }))
        .unwrap();
        let dims_06b = shape(&qwen3_06b, 1, 2048, 4).unwrap();
        assert_eq!(dims_06b.head_dim, 128);
        assert_eq!(dims_06b.q_dim(), 2048);
        assert_eq!(dims_06b.kv_dim(), 1024);
        let all_targets = resolve_lora_targets(Some("all"), 4).unwrap();
        let list_06b = specs(&dims_06b, true, false, true, &all_targets);
        let lookup = |target_name: &str| {
            list_06b
                .iter()
                .find(|entry| entry.name == target_name)
                .unwrap()
                .shape
                .clone()
        };
        assert_eq!(lookup("model.layers.0.self_attn.q_proj.weight"), vec![2048, 1024]);
        assert_eq!(lookup("model.layers.0.self_attn.q_proj.lora_A.weight"), vec![4, 1024]);
        assert_eq!(lookup("model.layers.0.self_attn.q_proj.lora_B.weight"), vec![2048, 4]);
        assert_eq!(lookup("model.layers.0.self_attn.q_norm.weight"), vec![128]);
        assert_eq!(lookup("model.layers.0.self_attn.k_proj.weight"), vec![1024, 1024]);
        assert_eq!(lookup("model.layers.0.self_attn.k_norm.weight"), vec![128]);
        assert_eq!(lookup("model.layers.0.self_attn.o_proj.weight"), vec![1024, 2048]);
        assert_eq!(lookup("model.layers.0.self_attn.o_proj.lora_A.weight"), vec![4, 2048]);
        assert_eq!(lookup("model.layers.0.self_attn.o_proj.lora_B.weight"), vec![1024, 4]);

        let qwen3_4b = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 2560,
            "head_dim": 128,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 9728,
            "num_hidden_layers": 36,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 40960
        }))
        .unwrap();
        let dims_4b = shape(&qwen3_4b, 1, 2048, 4).unwrap();
        assert_eq!(dims_4b.q_dim(), 4096);
        assert_eq!(dims_4b.kv_dim(), 1024);

        let indivisible = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 18,
            "head_dim": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 28,
            "num_hidden_layers": 2,
            "vocab_size": 37,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64
        }))
        .unwrap();
        assert_eq!(shape(&indivisible, 1, 8, 0).unwrap().q_dim(), 24);

        let mut missing_head_dim = indivisible.clone();
        missing_head_dim.head_dim = None;
        assert!(shape(&missing_head_dim, 1, 8, 0).is_err());

        for bad_head_dim in [0usize, 63] {
            let mut bad_config = qwen3_06b.clone();
            bad_config.head_dim = Some(bad_head_dim);
            assert!(shape(&bad_config, 1, 8, 0).is_err());
        }
        assert!(parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64.5,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 37,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64
        }))
        .is_err());
    }

    #[test]
    fn dflash_config_parses_qwen3_8b_b16_metadata() {
        let target = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 4096,
            "head_dim": 128,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 12288,
            "num_hidden_layers": 36,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 40960
        }))
        .unwrap();
        let draft = parse_config(serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 4096,
            "head_dim": 128,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 12288,
            "num_hidden_layers": 5,
            "num_target_layers": 36,
            "block_size": 16,
            "dflash_config": {
                "mask_token_id": 151669,
                "target_layer_ids": [1, 9, 17, 25, 33]
            },
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 40960,
            "rope_theta": 1000000
        }))
        .unwrap();
        let parsed = parse_dflash_config(&draft, &target).unwrap().unwrap();
        assert_eq!(parsed.block_size, 16);
        assert_eq!(parsed.mask_token_id, 151669);
        assert_eq!(parsed.target_layer_ids, vec![1, 9, 17, 25, 33]);
        assert_eq!(build_target_layer_ids(36, 5), vec![1, 9, 17, 25, 33]);
        assert!(parse_dflash_config(&target, &target).unwrap().is_none());
    }

    #[test]
    fn mistral_sliding_window_config_accepts_within_window_and_rejects_larger() {
        let mistral_config = parse_config(serde_json::json!({
            "model_type": "mistral",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "num_hidden_layers": 36,
            "vocab_size": 131072,
            "max_position_embeddings": 131072,
            "sliding_window": 32768,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0
        }))
        .unwrap();
        assert_eq!(mistral_config.sliding_window, Some(32768));
        assert!(shape(&mistral_config, 1, 8192, 8).is_ok());
        assert!(shape(&mistral_config, 1, 32768, 8).is_ok());
        let error = shape(&mistral_config, 1, 40960, 8).unwrap_err().to_string();
        assert!(error.contains("sliding_window (32768)"), "unexpected error: {error}");
    }

    #[test]
    fn parses_llama3_yarn_linear_rope_scaling_and_rejects_unknown() {
        let llama3 = parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "vocab_size": 128256,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            }
        }))
        .unwrap();
        assert!(matches!(
            llama3.rope_scaling,
            RopeScaling::Llama3 {
                factor,
                original_max_position_embeddings: 8192,
                ..
            } if (factor - 8.0).abs() < 1e-9
        ));

        let yarn = parse_config(serde_json::json!({
            "model_type": "qwen2",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 3584,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "intermediate_size": 18944,
            "num_hidden_layers": 28,
            "vocab_size": 152064,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "rope_scaling": {
                "type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768
            }
        }))
        .unwrap();
        match yarn.rope_scaling {
            RopeScaling::Yarn {
                factor,
                attention_factor,
                ..
            } => {
                assert!((factor - 4.0).abs() < 1e-9);
                let expected = 0.1 * 4.0f64.ln() + 1.0;
                assert!((attention_factor - expected).abs() < 1e-9);
            }
            other => panic!("expected Yarn scaling, got {other:?}"),
        }

        let bad = parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-5,
            "rope_scaling": { "rope_type": "unknown_rope", "factor": 4.0 }
        }))
        .unwrap_err()
        .to_string();
        assert!(bad.contains("unknown_rope"), "unexpected error: {bad}");

        let phi = parse_config(serde_json::json!({
            "model_type": "phi3",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-5,
            "rope_scaling": {
                "rope_type": "longrope",
                "factor": 2.0,
                "original_max_position_embeddings": 1024,
                "short_factor": vec![1.0; 16],
                "long_factor": vec![1.5; 16]
            }
        }))
        .unwrap();
        assert!(matches!(phi.rope_scaling, RopeScaling::LongRope { .. }));

        let gemma = parse_config(serde_json::json!({
            "model_type": "gemma3",
            "text_config": {
                "model_type": "gemma3_text",
                "hidden_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "intermediate_size": 512,
                "num_hidden_layers": 6,
                "vocab_size": 128,
                "max_position_embeddings": 4096,
                "rms_norm_eps": 1e-6,
                "sliding_window": 1024,
                "sliding_window_pattern": 6,
                "rope_local_base_freq": 10000.0,
                "partial_rotary_factor": 0.5
            }
        }))
        .unwrap();
        assert_eq!(gemma.mlp_act, MlpActivation::GeluTanh);
        assert!(gemma.rms_unit_offset && gemma.post_norms);
        assert_eq!(gemma.rotary_dim, Some(32));
        assert_eq!(gemma.sliding_window_pattern, vec![true, true, true, true, true, false]);

        let qwen3_moe = parse_qwen35_config(serde_json::json!({
            "model_type": "qwen3_moe",
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64
        }))
        .unwrap();
        assert!(qwen3_moe.is_moe() && !qwen3_moe.gated_q_proj && !qwen3_moe.has_shared_expert);

        let gpt_oss = parse_qwen35_config(serde_json::json!({
            "model_type": "gpt_oss",
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "intermediate_size": 64,
            "sliding_window": 128
        }))
        .unwrap();
        assert!(gpt_oss.is_moe() && gpt_oss.has_attn_sinks && gpt_oss.mlp_act_mode == 1);
        assert_eq!(gpt_oss.layer_is_sliding, vec![true, false]);
    }
}
