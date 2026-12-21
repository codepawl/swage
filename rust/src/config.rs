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

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub raw: Value,
    pub model_type: String,
    pub tie_word_embeddings: bool,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub initializer_range: f32,
    pub eos_token_id: Option<usize>,
    pub eos_token_ids: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub batch: usize,
    pub length: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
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
    let path = folder.join("config.json");
    let text = fs::read_to_string(&path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in {}", path.display()))?;
    Ok(value)
}

pub fn parse_config(raw: Value) -> Result<ModelConfig> {
    let model_type = raw
        .get("model_type")
        .and_then(Value::as_str)
        .context("Missing config field `model_type`")?
        .to_string();
    let tie_word_embeddings = raw
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .context("Config field `tie_word_embeddings` must be a boolean")?;
    let hidden_act = raw.get("hidden_act").and_then(Value::as_str);
    let bad_layer = raw
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|items| items.iter().any(|t| t.as_str() != Some("full_attention")))
        .unwrap_or(false);
    let sliding_window_bad = is_truthy(raw.get("sliding_window"))
        && raw.get("use_sliding_window").and_then(Value::as_bool) != Some(false);
    if !matches!(model_type.as_str(), "llama" | "qwen2" | "qwen3")
        || hidden_act != Some("silu")
        || is_truthy(raw.get("attention_bias"))
        || is_truthy(raw.get("mlp_bias"))
        || is_truthy(raw.get("rope_scaling"))
        || is_truthy(raw.get("rope_interleaved"))
        || is_truthy(raw.get("attention_dropout"))
        || is_truthy(raw.get("rope_parameters"))
        || is_truthy(raw.get("use_sliding_window"))
        || is_truthy(raw.get("use_mrope"))
        || sliding_window_bad
        || bad_layer
    {
        bail!("Expected Llama, Qwen2 or Qwen3 with standard RoPE, SiLU and no dropout");
    }
    let hidden_size = req_usize(&raw, "hidden_size")?;
    let num_attention_heads = req_usize(&raw, "num_attention_heads")?;
    let num_key_value_heads = if raw.get("num_key_value_heads").is_some() {
        req_usize(&raw, "num_key_value_heads")?
    } else {
        num_attention_heads
    };
    let intermediate_size = req_usize(&raw, "intermediate_size")?;
    let vocab_size = req_usize(&raw, "vocab_size")?;
    let num_hidden_layers = req_usize(&raw, "num_hidden_layers")?;
    let max_position_embeddings = req_usize(&raw, "max_position_embeddings")?;
    let rms_norm_eps = raw
        .get("rms_norm_eps")
        .and_then(Value::as_f64)
        .context("Missing numeric `rms_norm_eps`")? as f32;
    let rope_theta = raw
        .get("rope_theta")
        .and_then(Value::as_f64)
        .unwrap_or(10000.0);
    let initializer_range = raw
        .get("initializer_range")
        .and_then(Value::as_f64)
        .unwrap_or(0.02) as f32;
    let eos_token_ids: Vec<usize> = match raw.get("eos_token_id") {
        Some(Value::Number(num)) => num
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(items)) => {
            let mut ids = Vec::new();
            for item in items {
                let Some(token_id) = item.as_u64().and_then(|v| usize::try_from(v).ok()) else {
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
    Ok(ModelConfig {
        raw,
        model_type,
        tie_word_embeddings,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        intermediate_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        rms_norm_eps,
        rope_theta,
        initializer_range,
        eos_token_id,
        eos_token_ids,
    })
}

pub fn read_config(folder: &Path) -> Result<ModelConfig> {
    parse_config(read_config_value(folder)?)
}

pub fn shape(config: &ModelConfig, batch: usize, length: usize, rank: usize) -> Result<Dims> {
    let dims = Dims {
        batch,
        length,
        hidden: config.hidden_size,
        heads: config.num_attention_heads,
        kv_heads: config.num_key_value_heads,
        intermediate: config.intermediate_size,
        vocab: config.vocab_size,
        rank,
        layers: config.num_hidden_layers,
    };
    for (idx, val) in dims.as_array().iter().copied().enumerate() {
        let min_val = if idx == 7 { 0 } else { 1 };
        if val < min_val || val > (1 << 20) {
            bail!("Invalid dimensions");
        }
    }
    let head_dim = dims.hidden / dims.heads;
    let cfg_head_dim = config
        .raw
        .get("head_dim")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    let max_inner = dims.hidden.max(dims.intermediate).max(dims.rank);
    let rows = dims
        .batch
        .checked_mul(dims.length)
        .context("Batch * length overflow")?;
    let tensor_elems = rows
        .checked_mul(max_inner)
        .context("Tensor element overflow")?;
    if dims.hidden % dims.heads != 0
        || dims.heads % dims.kv_heads != 0
        || head_dim % 2 != 0
        || cfg_head_dim != head_dim
        || dims.length > config.max_position_embeddings
        || rows > 65536
        || dims.layers > 256
        || tensor_elems >= (1usize << 31)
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
    let head_dim = h / dims.heads;
    let kv_width = dims.kv_heads * head_dim;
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
        for (short, out_dim) in [("q", h), ("k", kv_width), ("v", kv_width), ("o", h)] {
            let proj = format!("{prefix}self_attn.{short}_proj.");
            out.push(ParamSpec {
                name: format!("{proj}weight"),
                shape: vec![out_dim, h],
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
                    shape: vec![rank, h],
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
}
