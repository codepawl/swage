//! Native zero-Python LoRA adapter merger (`swage merge`).
//!
//! Folds PEFT / `swage` LoRA (`lora_A`, `lora_B`) weights into standalone BF16, FP16, or FP32
//! safetensors checkpoints, supporting both regular single/sharded bases and `swage_nf4_v1`
//! packed NF4-64 checkpoints.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::Serialize;
use serde_json::{json, Value};

use crate::hub::resolve_model;
use crate::pack::{dequantize_nf4_64_to_bf16, SWAGE_QUANT_CONFIG};

const METADATA_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeDtype {
    Bf16,
    F16,
    F32,
}

impl MergeDtype {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            other => bail!("Unsupported --dtype `{other}` (expected bf16, f16, or f32)"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    fn safetensor_dtype(self) -> Dtype {
        match self {
            Self::Bf16 => Dtype::BF16,
            Self::F16 => Dtype::F16,
            Self::F32 => Dtype::F32,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MergeArgs {
    pub model: String,
    pub adapter: PathBuf,
    pub output: PathBuf,
    pub dtype: String,
    pub max_shard_gb: f64,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub overwrite: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MergeReport {
    pub ok: bool,
    pub base: String,
    pub adapter: String,
    pub output: String,
    pub dtype: String,
    pub rslora: bool,
    pub rank: usize,
    pub alpha: f64,
    pub scale: f64,
    pub merged_layers: usize,
    pub total_tensors: usize,
    pub shards: usize,
    pub seconds: f64,
}

struct LoraPair {
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    matrix_a: Vec<f32>,
    matrix_b: Vec<f32>,
}

fn canonicalize_adapter_base_name(raw_name: &str) -> Option<(String, bool)> {
    let mut name = raw_name;
    if let Some(stripped) = name.strip_prefix("base_model.model.") {
        name = stripped;
    }
    let (prefix, is_b) = if let Some(stem) = name.strip_suffix(".lora_A.weight") {
        (stem, false)
    } else if let Some(stem) = name.strip_suffix(".lora_A.default.weight") {
        (stem, false)
    } else if let Some(stem) = name.strip_suffix(".lora_B.weight") {
        (stem, true)
    } else if let Some(stem) = name.strip_suffix(".lora_B.default.weight") {
        (stem, true)
    } else {
        return None;
    };
    Some((format!("{prefix}.weight"), is_b))
}

fn decode_view_to_f32(view: &TensorView<'_>, label: &str) -> Result<Vec<f32>> {
    match view.dtype() {
        Dtype::F32 => Ok(view
            .data()
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()),
        Dtype::BF16 => Ok(view
            .data()
            .chunks_exact(2)
            .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
            .collect()),
        Dtype::F16 => Ok(view
            .data()
            .chunks_exact(2)
            .map(|chunk| f16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
            .collect()),
        other => bail!("Unsupported dtype {other:?} for tensor `{label}`"),
    }
}

fn decode_bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
        .collect()
}

fn encode_f32_to_dtype(values: &[f32], target: MergeDtype) -> Vec<u8> {
    match target {
        MergeDtype::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out
        }
        MergeDtype::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &value in values {
                out.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
            out
        }
        MergeDtype::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &value in values {
                out.extend_from_slice(&f16::from_f32(value).to_le_bytes());
            }
            out
        }
    }
}

fn resolve_adapter_dir(adapter_path: &Path) -> Result<PathBuf> {
    if adapter_path.join("adapter_model.safetensors").is_file() {
        return Ok(adapter_path.to_path_buf());
    }
    let best_dir = adapter_path.join("best");
    if best_dir.join("adapter_model.safetensors").is_file() {
        return Ok(best_dir);
    }
    bail!(
        "adapter_model.safetensors not found in {} (or best/)",
        adapter_path.display()
    );
}

fn discover_base_shards(base_dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = base_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&index_path)?)
            .with_context(|| format!("Invalid JSON in {}", index_path.display()))?;
        let weight_map = parsed
            .get("weight_map")
            .and_then(Value::as_object)
            .context("Missing weight_map in model.safetensors.index.json")?;
        let mut names = BTreeSet::new();
        for value in weight_map.values() {
            if let Some(shard_name) = value.as_str() {
                names.insert(shard_name.to_string());
            }
        }
        if names.is_empty() {
            bail!("Empty weight_map in {}", index_path.display());
        }
        return Ok(names.into_iter().map(|name| base_dir.join(name)).collect());
    }
    let single = base_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    bail!(
        "No safetensors weights found in {} (expected model.safetensors or model.safetensors.index.json)",
        base_dir.display()
    );
}

fn load_adapter_pairs(adapter_dir: &Path) -> Result<(usize, f64, bool, f64, BTreeMap<String, LoraPair>)> {
    let config_path = adapter_dir.join("adapter_config.json");
    let config_json: Value = serde_json::from_str(&fs::read_to_string(&config_path)?)
        .with_context(|| format!("Failed to parse {}", config_path.display()))?;
    let rank = config_json
        .get("r")
        .and_then(Value::as_u64)
        .context("Missing integer `r` in adapter_config.json")? as usize;
    if rank == 0 {
        bail!("Adapter rank `r` must be positive");
    }
    let alpha = config_json
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .unwrap_or(rank as f64);
    let use_rslora = config_json
        .get("use_rslora")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let scale = if use_rslora {
        alpha / (rank as f64).sqrt()
    } else {
        alpha / (rank as f64)
    };

    let weights_file = File::open(adapter_dir.join("adapter_model.safetensors"))?;
    let mmap = unsafe { Mmap::map(&weights_file)? };
    let tensors = SafeTensors::deserialize(&mmap)?;

    let mut partials: BTreeMap<String, (Option<(usize, usize, Vec<f32>)>, Option<(usize, usize, Vec<f32>)>)> =
        BTreeMap::new();
    for raw_name in tensors.names() {
        let Some((base_name, is_b)) = canonicalize_adapter_base_name(raw_name) else {
            continue;
        };
        let view = tensors.tensor(raw_name)?;
        let shape = view.shape();
        if shape.len() != 2 {
            bail!("Expected 2D LoRA tensor for `{raw_name}`, got {shape:?}");
        }
        let values = decode_view_to_f32(&view, raw_name)?;
        let entry = partials.entry(base_name).or_insert((None, None));
        if is_b {
            entry.1 = Some((shape[0], shape[1], values));
        } else {
            entry.0 = Some((shape[0], shape[1], values));
        }
    }

    let mut pairs = BTreeMap::new();
    for (base_name, (maybe_a, maybe_b)) in partials {
        let (rows_a, in_dim, matrix_a) =
            maybe_a.with_context(|| format!("Missing lora_A for `{base_name}`"))?;
        let (out_dim, cols_b, matrix_b) =
            maybe_b.with_context(|| format!("Missing lora_B for `{base_name}`"))?;
        if rows_a != rank || cols_b != rank {
            bail!(
                "LoRA rank mismatch for `{base_name}`: A is [{rows_a}, {in_dim}], B is [{out_dim}, {cols_b}], expected rank {rank}"
            );
        }
        pairs.insert(
            base_name,
            LoraPair {
                rank,
                in_dim,
                out_dim,
                matrix_a,
                matrix_b,
            },
        );
    }
    if pairs.is_empty() {
        bail!(
            "No LoRA A/B pairs found in {}",
            adapter_dir.join("adapter_model.safetensors").display()
        );
    }
    Ok((rank, alpha, use_rslora, scale, pairs))
}

fn fold_lora_into_weight(base_f32: &mut [f32], pair: &LoraPair, scale: f64) -> Result<()> {
    let expected = pair.out_dim * pair.in_dim;
    if base_f32.len() != expected {
        bail!(
            "Weight shape mismatch during merge: got {} elements, expected {} ({}x{})",
            base_f32.len(),
            expected,
            pair.out_dim,
            pair.in_dim
        );
    }
    let scale_f32 = scale as f32;
    let rank = pair.rank;
    let in_dim = pair.in_dim;
    base_f32
        .par_chunks_mut(in_dim)
        .enumerate()
        .for_each(|(row_index, dst_row)| {
            let b_row = &pair.matrix_b[row_index * rank..(row_index + 1) * rank];
            for col_index in 0..in_dim {
                let mut delta = 0.0f32;
                for k in 0..rank {
                    delta += b_row[k] * pair.matrix_a[k * in_dim + col_index];
                }
                dst_row[col_index] += scale_f32 * delta;
            }
        });
    Ok(())
}

fn flush_shard(
    output_dir: &Path,
    shard_name: &str,
    pending: &[(String, Vec<usize>, Dtype, Vec<u8>)],
) -> Result<()> {
    let views: Vec<(String, TensorView<'_>)> = pending
        .iter()
        .map(|(name, shape, dtype, bytes)| {
            let view = TensorView::new(*dtype, shape.clone(), bytes.as_slice())?;
            Ok((name.clone(), view))
        })
        .collect::<Result<_>>()?;
    let mut format_meta = HashMap::new();
    format_meta.insert("format".to_string(), "pt".to_string());
    let serialized = safetensors::tensor::serialize(
        views.iter().map(|(name, view)| (name.as_str(), view.clone())),
        &Some(format_meta),
    )?;
    let temp_path = output_dir.join(format!("{shard_name}.tmp"));
    let final_path = output_dir.join(shard_name);
    fs::write(&temp_path, serialized)?;
    fs::rename(&temp_path, &final_path)?;
    Ok(())
}

pub fn run_merge(args: MergeArgs) -> Result<MergeReport> {
    let started = Instant::now();
    let target_dtype = MergeDtype::parse(&args.dtype)?;
    if args.output.exists() && !args.overwrite {
        let is_non_empty = args.output.is_file()
            || fs::read_dir(&args.output)
                .map(|mut entries| entries.next().is_some())
                .unwrap_or(false);
        if is_non_empty {
            bail!(
                "Output directory already exists and is not empty: {} (pass --overwrite to replace)",
                args.output.display()
            );
        }
    }
    if !(args.max_shard_gb > 0.0 && args.max_shard_gb.is_finite()) {
        bail!("--max-shard-gb must be positive and finite");
    }
    let max_shard_bytes = (args.max_shard_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    let (resolved_base, _, _) = resolve_model(
        &args.model,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    if crate::gguf::is_gguf_path(&resolved_base) {
        bail!("swage merge requires a safetensors or swage_nf4_v1 base checkpoint directory, not a GGUF file");
    }
    let adapter_dir = resolve_adapter_dir(&args.adapter)?;
    let (rank, alpha, use_rslora, scale, adapter_pairs) = load_adapter_pairs(&adapter_dir)?;
    let base_shards = discover_base_shards(&resolved_base)?;

    let mut mmaps: Vec<Mmap> = Vec::with_capacity(base_shards.len());
    for path in &base_shards {
        let file = File::open(path)?;
        mmaps.push(unsafe { Mmap::map(&file)? });
    }
    let mut parsed_shards: Vec<SafeTensors<'_>> = Vec::with_capacity(mmaps.len());
    for mmap in &mmaps {
        parsed_shards.push(SafeTensors::deserialize(mmap)?);
    }

    let mut tensor_locations: BTreeMap<String, usize> = BTreeMap::new();
    for (shard_index, shard) in parsed_shards.iter().enumerate() {
        for name in shard.names() {
            tensor_locations.insert(name.to_string(), shard_index);
        }
    }

    let mut nf4_bases: BTreeSet<String> = BTreeSet::new();
    for name in tensor_locations.keys() {
        if let Some(base_name) = name.strip_suffix(".nf4_codes") {
            let scales_name = format!("{base_name}.nf4_scales");
            if tensor_locations.contains_key(&scales_name) {
                nf4_bases.insert(base_name.to_string());
            }
        }
    }

    let mut output_names: Vec<(String, bool)> = Vec::new();
    for name in tensor_locations.keys() {
        if let Some(base_name) = name.strip_suffix(".nf4_codes") {
            if nf4_bases.contains(base_name) {
                output_names.push((base_name.to_string(), true));
                continue;
            }
        }
        if let Some(base_name) = name.strip_suffix(".nf4_scales") {
            if nf4_bases.contains(base_name) {
                continue;
            }
        }
        output_names.push((name.clone(), false));
    }

    fs::create_dir_all(&args.output)?;
    let mut matched_adapters: BTreeSet<String> = BTreeSet::new();
    let mut written_tensors: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::new();
    let mut pending_bytes = 0u64;
    let mut shard_files: Vec<(String, Vec<String>)> = Vec::new();
    let mut total_bytes = 0u64;
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();

    for (output_name, is_nf4) in &output_names {
        let (shape, out_dtype, out_bytes) = if *is_nf4 {
            let codes_name = format!("{output_name}.nf4_codes");
            let scales_name = format!("{output_name}.nf4_scales");
            let codes_view = parsed_shards[tensor_locations[&codes_name]].tensor(&codes_name)?;
            let scales_view = parsed_shards[tensor_locations[&scales_name]].tensor(&scales_name)?;
            let code_shape = codes_view.shape();
            if code_shape.len() != 2 {
                bail!("Expected 2D NF4 codes tensor `{codes_name}`, got {code_shape:?}");
            }
            let shape = vec![code_shape[0], code_shape[1] * 2];
            let bf16_bytes = dequantize_nf4_64_to_bf16(codes_view.data(), scales_view.data())?;
            if let Some(pair) = adapter_pairs.get(output_name) {
                let mut f32_values = decode_bf16_bytes_to_f32(&bf16_bytes);
                fold_lora_into_weight(&mut f32_values, pair, scale)?;
                matched_adapters.insert(output_name.clone());
                let bytes = encode_f32_to_dtype(&f32_values, target_dtype);
                (shape, target_dtype.safetensor_dtype(), bytes)
            } else if target_dtype == MergeDtype::Bf16 {
                (shape, Dtype::BF16, bf16_bytes)
            } else {
                let f32_values = decode_bf16_bytes_to_f32(&bf16_bytes);
                let bytes = encode_f32_to_dtype(&f32_values, target_dtype);
                (shape, target_dtype.safetensor_dtype(), bytes)
            }
        } else {
            let view = parsed_shards[tensor_locations[output_name]].tensor(output_name)?;
            let shape = view.shape().to_vec();
            if let Some(pair) = adapter_pairs.get(output_name) {
                let mut f32_values = decode_view_to_f32(&view, output_name)?;
                fold_lora_into_weight(&mut f32_values, pair, scale)?;
                matched_adapters.insert(output_name.clone());
                let bytes = encode_f32_to_dtype(&f32_values, target_dtype);
                (shape, target_dtype.safetensor_dtype(), bytes)
            } else if let Some(prefix) = output_name.strip_suffix(".self_attn.qkv_proj.weight") {
                let q_key = format!("{prefix}.self_attn.q_proj.weight");
                let k_key = format!("{prefix}.self_attn.k_proj.weight");
                let v_key = format!("{prefix}.self_attn.v_proj.weight");
                if adapter_pairs.contains_key(&q_key)
                    || adapter_pairs.contains_key(&k_key)
                    || adapter_pairs.contains_key(&v_key)
                {
                    let config_raw = fs::read_to_string(resolved_base.join("config.json"))
                        .context("Fused qkv_proj merge requires config.json for head dimensions")?;
                    let config_json: Value = serde_json::from_str(&config_raw)?;
                    let model_config = config_json.get("text_config").unwrap_or(&config_json);
                    let hidden = shape.get(1).copied().unwrap_or(0);
                    let total_rows = shape.first().copied().unwrap_or(0);
                    let num_heads = model_config["num_attention_heads"].as_u64().unwrap_or(0) as usize;
                    let num_kv_heads = model_config["num_key_value_heads"].as_u64().unwrap_or(num_heads as u64) as usize;
                    let head_dim = model_config["head_dim"]
                        .as_u64()
                        .map(|dim_value| dim_value as usize)
                        .unwrap_or_else(|| if num_heads > 0 { hidden / num_heads } else { 0 });
                    let q_dim = num_heads * head_dim;
                    let kv_dim = num_kv_heads * head_dim;
                    if q_dim + 2 * kv_dim != total_rows {
                        bail!("Fused qkv_proj rows ({total_rows}) != q_dim ({q_dim}) + 2*kv_dim ({kv_dim})");
                    }
                    let mut f32_values = decode_view_to_f32(&view, output_name)?;
                    let mut row_cursor = 0usize;
                    for (sub_key, sub_rows) in [(q_key, q_dim), (k_key, kv_dim), (v_key, kv_dim)] {
                        let slice_elems = sub_rows * hidden;
                        if let Some(pair) = adapter_pairs.get(&sub_key) {
                            if pair.in_dim != hidden || pair.out_dim != sub_rows {
                                bail!("Fused qkv_proj shape mismatch while folding `{sub_key}`");
                            }
                            fold_lora_into_weight(
                                &mut f32_values[row_cursor..row_cursor + slice_elems],
                                pair,
                                scale,
                            )?;
                            matched_adapters.insert(sub_key);
                        }
                        row_cursor += slice_elems;
                    }
                    let bytes = encode_f32_to_dtype(&f32_values, target_dtype);
                    (shape, target_dtype.safetensor_dtype(), bytes)
                } else {
                    (shape, view.dtype(), view.data().to_vec())
                }
            } else if let Some(prefix) = output_name.strip_suffix(".mlp.gate_up_proj.weight") {
                let gate_key = format!("{prefix}.mlp.gate_proj.weight");
                let up_key = format!("{prefix}.mlp.up_proj.weight");
                if adapter_pairs.contains_key(&gate_key) || adapter_pairs.contains_key(&up_key) {
                    let mut f32_values = decode_view_to_f32(&view, output_name)?;
                    let half = f32_values.len() / 2;
                    if let Some(pair) = adapter_pairs.get(&gate_key) {
                        fold_lora_into_weight(&mut f32_values[..half], pair, scale)?;
                        matched_adapters.insert(gate_key);
                    }
                    if let Some(pair) = adapter_pairs.get(&up_key) {
                        fold_lora_into_weight(&mut f32_values[half..], pair, scale)?;
                        matched_adapters.insert(up_key);
                    }
                    let bytes = encode_f32_to_dtype(&f32_values, target_dtype);
                    (shape, target_dtype.safetensor_dtype(), bytes)
                } else {
                    (shape, view.dtype(), view.data().to_vec())
                }
            } else if matches!(view.dtype(), Dtype::F32 | Dtype::BF16 | Dtype::F16) {
                (shape, view.dtype(), view.data().to_vec())
            } else {
                (shape, view.dtype(), view.data().to_vec())
            }
        };

        let entry_len = out_bytes.len() as u64;
        if !written_tensors.is_empty() && pending_bytes + entry_len > max_shard_bytes {
            let shard_name = format!("model-{:05}-of-TEMP.safetensors", shard_files.len() + 1);
            flush_shard(&args.output, &shard_name, &written_tensors)?;
            let names_in_shard = written_tensors.iter().map(|(n, _, _, _)| n.clone()).collect();
            shard_files.push((shard_name, names_in_shard));
            written_tensors.clear();
            pending_bytes = 0;
        }
        total_bytes += entry_len;
        pending_bytes += entry_len;
        written_tensors.push((output_name.clone(), shape, out_dtype, out_bytes));
    }

    let missing: Vec<&String> = adapter_pairs
        .keys()
        .filter(|name| !matched_adapters.contains(*name))
        .collect();
    if !missing.is_empty() {
        let preview: Vec<&str> = missing.iter().take(5).map(|name| name.as_str()).collect();
        bail!(
            "Adapter targeted {} tensor(s) absent from base model (e.g. {})",
            missing.len(),
            preview.join(", ")
        );
    }

    let shard_count = if shard_files.is_empty() {
        flush_shard(&args.output, "model.safetensors", &written_tensors)?;
        1
    } else {
        let last_name = format!("model-{:05}-of-TEMP.safetensors", shard_files.len() + 1);
        flush_shard(&args.output, &last_name, &written_tensors)?;
        let last_names = written_tensors.iter().map(|(n, _, _, _)| n.clone()).collect();
        shard_files.push((last_name, last_names));
        let total = shard_files.len();
        for (idx, (temp_name, names)) in shard_files.iter().enumerate() {
            let final_name = format!("model-{:05}-of-{total:05}.safetensors", idx + 1);
            fs::rename(args.output.join(temp_name), args.output.join(&final_name))?;
            for tensor_name in names {
                weight_map.insert(tensor_name.clone(), final_name.clone());
            }
        }
        let index_json = json!({
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        });
        fs::write(
            args.output.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json)?,
        )?;
        total
    };

    for file_name in METADATA_FILES {
        let src = resolved_base.join(file_name);
        if !src.is_file() {
            continue;
        }
        let dst = args.output.join(file_name);
        if *file_name == "config.json" {
            let mut parsed: Value = serde_json::from_str(&fs::read_to_string(&src)?)?;
            if let Some(obj) = parsed.as_object_mut() {
                obj.remove("swage_pack");
                obj.remove("quantization_config");
                obj.insert(
                    "torch_dtype".to_string(),
                    json!(match target_dtype {
                        MergeDtype::Bf16 => "bfloat16",
                        MergeDtype::F16 => "float16",
                        MergeDtype::F32 => "float32",
                    }),
                );
            }
            fs::write(dst, serde_json::to_string_pretty(&parsed)?)?;
        } else {
            fs::copy(&src, &dst)?;
        }
    }
    let stale_quant_cfg = args.output.join(SWAGE_QUANT_CONFIG);
    if stale_quant_cfg.exists() {
        let _ = fs::remove_file(stale_quant_cfg);
    }

    Ok(MergeReport {
        ok: true,
        base: resolved_base.display().to_string(),
        adapter: adapter_dir.display().to_string(),
        output: args.output.display().to_string(),
        dtype: target_dtype.name().to_string(),
        rslora: use_rslora,
        rank,
        alpha,
        scale,
        merged_layers: matched_adapters.len(),
        total_tensors: output_names.len(),
        shards: shard_count,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::quantize_bf16_to_nf4_64;

    fn write_f32_safetensors(path: &Path, items: Vec<(String, Vec<usize>, Vec<f32>)>) {
        let encoded: Vec<(String, Vec<usize>, Vec<u8>)> = items
            .into_iter()
            .map(|(name, shape, vals)| {
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for value in vals {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                (name, shape, bytes)
            })
            .collect();
        let views: Vec<(String, TensorView<'_>)> = encoded
            .iter()
            .map(|(name, shape, bytes)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::F32, shape.clone(), bytes.as_slice()).unwrap(),
                )
            })
            .collect();
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )
        .unwrap();
        fs::write(path, serialized).unwrap();
    }

    #[test]
    fn merge_matches_exact_formula_for_standard_rslora_and_packed_nf4() {
        let root = std::env::temp_dir().join(format!("swage-merge-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let base_dir = root.join("base");
        let adapter_dir = root.join("adapter");
        let out_std = root.join("out_std");
        let out_rs = root.join("out_rs");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&adapter_dir).unwrap();

        let weight_name = "model.layers.0.self_attn.q_proj.weight";
        let base_w: Vec<f32> = (0..(4 * 64)).map(|i| ((i as f32) * 0.01).sin()).collect();
        let matrix_a: Vec<f32> = (0..(4 * 64)).map(|i| ((i as f32) * 0.02).cos() * 0.1).collect();
        let matrix_b: Vec<f32> = (0..(4 * 4)).map(|i| (i as f32 + 1.0) * 0.05).collect();

        // Write regular base + config.
        write_f32_safetensors(
            &base_dir.join("model.safetensors"),
            vec![(weight_name.to_string(), vec![4, 64], base_w.clone())],
        );
        fs::write(
            base_dir.join("config.json"),
            r#"{"model_type":"llama","hidden_size":64}"#,
        )
        .unwrap();
        write_f32_safetensors(
            &adapter_dir.join("adapter_model.safetensors"),
            vec![
                (
                    format!("base_model.model.{weight_name}.lora_A.weight")
                        .replace(".weight.lora_A", ".lora_A"),
                    vec![4, 64],
                    matrix_a.clone(),
                ),
                (
                    format!("base_model.model.{weight_name}.lora_B.weight")
                        .replace(".weight.lora_B", ".lora_B"),
                    vec![4, 4],
                    matrix_b.clone(),
                ),
            ],
        );
        fs::write(
            adapter_dir.join("adapter_config.json"),
            serde_json::to_string(&json!({
                "r": 4,
                "lora_alpha": 8.0,
                "use_rslora": false,
                "target_modules": ["q_proj"]
            }))
            .unwrap(),
        )
        .unwrap();

            let report_std = run_merge(MergeArgs {
            model: base_dir.display().to_string(),
            adapter: adapter_dir.clone(),
            output: out_std.clone(),
            dtype: "f32".to_string(),
            max_shard_gb: 4.5,
            revision: None,
            cache_dir: None,
            overwrite: true,
        })
        .unwrap();
        assert_eq!(report_std.merged_layers, 1);
        assert!((report_std.scale - 2.0).abs() < 1e-6);

        let merged_bytes = fs::read(out_std.join("model.safetensors")).unwrap();
        let merged_st = SafeTensors::deserialize(&merged_bytes).unwrap();
        let merged_vals = decode_view_to_f32(&merged_st.tensor(weight_name).unwrap(), weight_name).unwrap();
        for row in 0..4 {
            for col in 0..64 {
                let mut delta = 0.0f32;
                for k in 0..4 {
                    delta += matrix_b[row * 4 + k] * matrix_a[k * 64 + col];
                }
                let expected = base_w[row * 64 + col] + 2.0 * delta;
                assert!((merged_vals[row * 64 + col] - expected).abs() < 1e-5);
            }
        }

        // Now test rsLoRA on a packed NF4-64 base checkpoint.
        let packed_dir = root.join("packed");
        fs::create_dir_all(&packed_dir).unwrap();
        let mut base_bf16 = Vec::with_capacity(base_w.len() * 2);
        for &val in &base_w {
            base_bf16.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
        }
        let (codes, scales) = quantize_bf16_to_nf4_64(&base_bf16).unwrap();
        let views = vec![
            (
                format!("{weight_name}.nf4_codes"),
                TensorView::new(Dtype::U8, vec![4, 32], codes.as_slice()).unwrap(),
            ),
            (
                format!("{weight_name}.nf4_scales"),
                TensorView::new(Dtype::U8, vec![4, 2], scales.as_slice()).unwrap(),
            ),
        ];
        let packed_st = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )
        .unwrap();
        fs::write(packed_dir.join("model.safetensors"), packed_st).unwrap();
        fs::write(
            packed_dir.join("config.json"),
            r#"{"model_type":"llama","hidden_size":64,"swage_pack":{"format":"swage_nf4_v1"}}"#,
        )
        .unwrap();
        fs::write(
            adapter_dir.join("adapter_config.json"),
            serde_json::to_string(&json!({
                "r": 4,
                "lora_alpha": 8.0,
                "use_rslora": true,
                "target_modules": ["q_proj"]
            }))
            .unwrap(),
        )
        .unwrap();

        let report_rs = run_merge(MergeArgs {
            model: packed_dir.display().to_string(),
            adapter: adapter_dir,
            output: out_rs.clone(),
            dtype: "bf16".to_string(),
            max_shard_gb: 4.5,
            revision: None,
            cache_dir: None,
            overwrite: true,
        })
        .unwrap();
        assert!(report_rs.rslora);
        assert!((report_rs.scale - 4.0).abs() < 1e-6);
        let cfg_text = fs::read_to_string(out_rs.join("config.json")).unwrap();
        assert!(!cfg_text.contains("swage_pack"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn phase7_merge_folds_split_lora_into_phi3_fused_qkv_and_gate_up() {
        let root = std::env::temp_dir().join(format!("swage_phi3_merge_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let base_dir = root.join("base");
        let adapter_dir = root.join("adapter");
        let out_dir = root.join("merged");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&adapter_dir).unwrap();

        let hidden = 8usize;
        let q_dim = 8usize;
        let kv_dim = 4usize;
        let intermediate = 6usize;
        let qkv_base_bytes = encode_f32_to_dtype(&vec![1.0f32; (q_dim + 2 * kv_dim) * hidden], MergeDtype::F32);
        let gate_up_base_bytes = encode_f32_to_dtype(&vec![2.0f32; 2 * intermediate * hidden], MergeDtype::F32);
        let base_views = vec![
            (
                "model.layers.0.self_attn.qkv_proj.weight",
                TensorView::new(Dtype::F32, vec![q_dim + 2 * kv_dim, hidden], qkv_base_bytes.as_slice()).unwrap(),
            ),
            (
                "model.layers.0.mlp.gate_up_proj.weight",
                TensorView::new(Dtype::F32, vec![2 * intermediate, hidden], gate_up_base_bytes.as_slice()).unwrap(),
            ),
        ];
        let base_bytes = safetensors::tensor::serialize(
            base_views.iter().map(|(name, view)| (*name, view.clone())),
            &None,
        )
        .unwrap();
        fs::write(base_dir.join("model.safetensors"), base_bytes).unwrap();
        fs::write(
            base_dir.join("config.json"),
            serde_json::to_string(&json!({
                "model_type": "phi3",
                "hidden_size": hidden,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "intermediate_size": intermediate
            }))
            .unwrap(),
        )
        .unwrap();

        let rank = 2usize;
        let lora_a_q = encode_f32_to_dtype(&vec![1.0f32; rank * hidden], MergeDtype::F32);
        let lora_b_q = encode_f32_to_dtype(&vec![0.5f32; q_dim * rank], MergeDtype::F32);
        let lora_a_v = encode_f32_to_dtype(&vec![1.0f32; rank * hidden], MergeDtype::F32);
        let lora_b_v = encode_f32_to_dtype(&vec![0.25f32; kv_dim * rank], MergeDtype::F32);
        let lora_a_up = encode_f32_to_dtype(&vec![1.0f32; rank * hidden], MergeDtype::F32);
        let lora_b_up = encode_f32_to_dtype(&vec![1.0f32; intermediate * rank], MergeDtype::F32);
        let adapter_views = vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                TensorView::new(Dtype::F32, vec![rank, hidden], lora_a_q.as_slice()).unwrap(),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                TensorView::new(Dtype::F32, vec![q_dim, rank], lora_b_q.as_slice()).unwrap(),
            ),
            (
                "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight",
                TensorView::new(Dtype::F32, vec![rank, hidden], lora_a_v.as_slice()).unwrap(),
            ),
            (
                "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight",
                TensorView::new(Dtype::F32, vec![kv_dim, rank], lora_b_v.as_slice()).unwrap(),
            ),
            (
                "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight",
                TensorView::new(Dtype::F32, vec![rank, hidden], lora_a_up.as_slice()).unwrap(),
            ),
            (
                "base_model.model.model.layers.0.mlp.up_proj.lora_B.weight",
                TensorView::new(Dtype::F32, vec![intermediate, rank], lora_b_up.as_slice()).unwrap(),
            ),
        ];
        let adapter_bytes = safetensors::tensor::serialize(
            adapter_views.iter().map(|(name, view)| (*name, view.clone())),
            &None,
        )
        .unwrap();
        fs::write(adapter_dir.join("adapter_model.safetensors"), adapter_bytes).unwrap();
        fs::write(
            adapter_dir.join("adapter_config.json"),
            serde_json::to_string(&json!({
                "r": rank,
                "lora_alpha": 2.0,
                "target_modules": ["q_proj", "v_proj", "up_proj"]
            }))
            .unwrap(),
        )
        .unwrap();

        run_merge(MergeArgs {
            model: base_dir.display().to_string(),
            adapter: adapter_dir,
            output: out_dir.clone(),
            dtype: "f32".to_string(),
            max_shard_gb: 4.5,
            revision: None,
            cache_dir: None,
            overwrite: true,
        })
        .unwrap();

        let merged_raw = fs::read(out_dir.join("model.safetensors")).unwrap();
        let merged = SafeTensors::deserialize(&merged_raw).unwrap();
        let qkv_merged = decode_view_to_f32(&merged.tensor("model.layers.0.self_attn.qkv_proj.weight").unwrap(), "qkv").unwrap();
        // scale = 2.0 / 2.0 = 1.0; q delta = 2 * 0.5 = 1.0; k untouched (0.0); v delta = 2 * 0.25 = 0.5
        assert!((qkv_merged[0] - 2.0).abs() < 1e-5);
        assert!((qkv_merged[q_dim * hidden] - 1.0).abs() < 1e-5);
        assert!((qkv_merged[(q_dim + kv_dim) * hidden] - 1.5).abs() < 1e-5);

        let gate_up_merged = decode_view_to_f32(&merged.tensor("model.layers.0.mlp.gate_up_proj.weight").unwrap(), "gate_up").unwrap();
        assert!((gate_up_merged[0] - 2.0).abs() < 1e-5);
        assert!((gate_up_merged[intermediate * hidden] - 4.0).abs() < 1e-5);

        let _ = fs::remove_dir_all(&root);
    }
}
