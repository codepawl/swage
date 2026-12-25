//! Pre-packed NF4-64 safetensors writer and loader (`swage_nf4_v1`).
//!
//! Stores quantized weights inside standard `.safetensors` files paired with
//! `swage_quant_config.json` so one checkpoint serves both QLoRA training and
//! inference without a proprietary container format.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::hub::resolve_model;

pub const SWAGE_QUANT_CONFIG: &str = "swage_quant_config.json";
pub const SWAGE_NF4_FORMAT_V1: &str = "swage_nf4_v1";
pub const NF4_GROUP_SIZE: usize = 64;

/// Matches `nf4::levels` in `native/nf4.cuh` bit-for-bit.
pub const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.696192801,
    -0.525073051,
    -0.394917488,
    -0.284441382,
    -0.184773430,
    -0.0910500363,
    0.0,
    0.0795802996,
    0.160930201,
    0.246112302,
    0.337915242,
    0.440709829,
    0.562617004,
    0.722956836,
    1.0,
];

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwageQuantConfig {
    pub format: String,
    pub quant_method: String,
    pub group_size: usize,
    pub dtype: String,
    pub packed_tensors: Vec<String>,
    #[serde(default)]
    pub skipped_tensors: Vec<String>,
}

impl SwageQuantConfig {
    #[cfg(test)]
    pub fn packed_set(&self) -> BTreeSet<&str> {
        self.packed_tensors.iter().map(String::as_str).collect()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PackReport {
    pub ok: bool,
    pub input: String,
    pub output: String,
    pub format: String,
    pub group_size: usize,
    pub packed_count: usize,
    pub skipped_count: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub ratio: f64,
    pub shards: Vec<String>,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone)]
pub struct PackArgs {
    pub base: String,
    pub output: PathBuf,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub max_shard_gb: f64,
}

pub fn read_quant_config(dir: &Path) -> Result<Option<SwageQuantConfig>> {
    let path = dir.join(SWAGE_QUANT_CONFIG);
    if !path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    let parsed: SwageQuantConfig = serde_json::from_str(&raw)
        .with_context(|| format!("Invalid {}", path.display()))?;
    if parsed.format != SWAGE_NF4_FORMAT_V1 {
        bail!(
            "Unsupported swage quantization format `{}` (expected `{SWAGE_NF4_FORMAT_V1}`)",
            parsed.format
        );
    }
    if parsed.group_size != NF4_GROUP_SIZE {
        bail!(
            "Unsupported NF4 group_size {} (expected {NF4_GROUP_SIZE})",
            parsed.group_size
        );
    }
    Ok(Some(parsed))
}

#[inline]
fn nearest_nf4_level(x: f32) -> u8 {
    let mut i = 0usize;
    let mut step = 8usize;
    while step > 0 {
        let j = i + step;
        if x > 0.5 * (NF4_LEVELS[j - 1] + NF4_LEVELS[j]) {
            i = j;
        }
        step >>= 1;
    }
    i as u8
}

/// Quantize contiguous BF16 little-endian bytes into NF4-64 codes + BF16 absmax scales.
///
/// Matches `nf4::pack` in `native/nf4.cuh`: each group of 64 weights stores one
/// BF16 absmax scale, and the earlier element occupies the high nibble.
pub fn quantize_bf16_to_nf4_64(raw_bf16: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    if raw_bf16.len() % 2 != 0 {
        bail!("Odd BF16 byte length {}", raw_bf16.len());
    }
    let numel = raw_bf16.len() / 2;
    if numel % NF4_GROUP_SIZE != 0 {
        bail!("NF4-64 requires element count divisible by {NF4_GROUP_SIZE}, got {numel}");
    }
    let groups = numel / NF4_GROUP_SIZE;
    let mut codes = vec![0u8; numel / 2];
    let mut scales = vec![0u8; groups * 2];

    let errors = codes
        .par_chunks_mut(NF4_GROUP_SIZE / 2)
        .zip(scales.par_chunks_mut(2))
        .zip(raw_bf16.par_chunks_exact(NF4_GROUP_SIZE * 2))
        .try_for_each(|((code_grp, scale_grp), src_grp)| -> Result<()> {
            let mut vals = [0.0f32; NF4_GROUP_SIZE];
            let mut absmax = 0.0f32;
            for idx in 0..NF4_GROUP_SIZE {
                let bits = u16::from_le_bytes([src_grp[idx * 2], src_grp[idx * 2 + 1]]);
                let weight_value = bf16::from_bits(bits).to_f32();
                if !weight_value.is_finite() {
                    bail!("Nonfinite weight encountered while packing NF4-64");
                }
                let abs = weight_value.abs();
                if abs > absmax {
                    absmax = abs;
                }
                vals[idx] = weight_value;
            }
            let scale_bf16 = bf16::from_f32(absmax);
            scale_grp.copy_from_slice(&scale_bf16.to_le_bytes());
            let scale_f32 = scale_bf16.to_f32();
            let inv = if scale_f32 > 0.0 {
                1.0 / scale_f32
            } else {
                0.0
            };
            for pair in 0..(NF4_GROUP_SIZE / 2) {
                let hi = nearest_nf4_level(vals[pair * 2] * inv);
                let lo = nearest_nf4_level(vals[pair * 2 + 1] * inv);
                code_grp[pair] = (hi << 4) | lo;
            }
            Ok(())
        });
    errors?;
    Ok((codes, scales))
}

/// Validate that all packed BF16 scales are finite (no NaN/Inf).
pub fn validate_nf4_scales(scales: &[u8]) -> Result<()> {
    if scales.len() % 2 != 0 {
        bail!("Odd NF4 scales byte length {}", scales.len());
    }
    for pair in scales.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        if (bits & 0x7F80) == 0x7F80 {
            bail!("Nonfinite NF4 absmax scale detected");
        }
    }
    Ok(())
}

/// Dequantize NF4-64 codes + BF16 absmax scales back to BF16 little-endian bytes.
pub fn dequantize_nf4_64_to_bf16(codes: &[u8], scales: &[u8]) -> Result<Vec<u8>> {
    if codes.len() % (NF4_GROUP_SIZE / 2) != 0 {
        bail!("Invalid NF4 code byte length {}", codes.len());
    }
    let groups = codes.len() / (NF4_GROUP_SIZE / 2);
    if scales.len() != groups * 2 {
        bail!(
            "NF4 scale byte length mismatch: expected {}, got {}",
            groups * 2,
            scales.len()
        );
    }
    let mut out = vec![0u8; groups * NF4_GROUP_SIZE * 2];
    let result = out
        .par_chunks_mut(NF4_GROUP_SIZE * 2)
        .zip(codes.par_chunks_exact(NF4_GROUP_SIZE / 2))
        .zip(scales.par_chunks_exact(2))
        .try_for_each(|((dst_grp, code_grp), scale_grp)| -> Result<()> {
            let bits = u16::from_le_bytes([scale_grp[0], scale_grp[1]]);
            if (bits & 0x7F80) == 0x7F80 {
                bail!("Nonfinite NF4 absmax scale detected");
            }
            let scale = bf16::from_bits(bits).to_f32();
            for pair in 0..(NF4_GROUP_SIZE / 2) {
                let byte = code_grp[pair];
                let hi = NF4_LEVELS[(byte >> 4) as usize] * scale;
                let lo = NF4_LEVELS[(byte & 0x0F) as usize] * scale;
                dst_grp[pair * 4..pair * 4 + 2].copy_from_slice(&bf16::from_f32(hi).to_le_bytes());
                dst_grp[pair * 4 + 2..pair * 4 + 4]
                    .copy_from_slice(&bf16::from_f32(lo).to_le_bytes());
            }
            Ok(())
        });
    result?;
    Ok(out)
}

pub fn codes_tensor_name(base: &str) -> String {
    format!("{base}.nf4_codes")
}

pub fn scales_tensor_name(base: &str) -> String {
    format!("{base}.nf4_scales")
}

pub fn should_pack_tensor(name: &str, shape: &[usize], dtype: Dtype) -> bool {
    if name.starts_with("model.visual.") {
        return false;
    }
    if !name.ends_with("_proj.weight")
        && !name.ends_with(".in_proj_qkv.weight")
        && !name.ends_with(".in_proj_z.weight")
    {
        return false;
    }
    if name.ends_with(".in_proj_a.weight") || name.ends_with(".in_proj_b.weight") {
        return false;
    }
    if shape.len() != 2 {
        return false;
    }
    if shape[0] == 0 || shape[1] == 0 || shape[1] % NF4_GROUP_SIZE != 0 {
        return false;
    }
    matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32)
}

fn view_to_bf16_bytes(view: &TensorView<'_>, name: &str) -> Result<Vec<u8>> {
    match view.dtype() {
        Dtype::BF16 => Ok(view.data().to_vec()),
        Dtype::F16 => {
            let raw = view.data();
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.chunks_exact(2) {
                let element = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                if !element.is_finite() {
                    bail!("Nonfinite F16 weight in `{name}`");
                }
                out.extend_from_slice(&bf16::from_f32(element).to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let raw = view.data();
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(4) {
                let element = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !element.is_finite() {
                    bail!("Nonfinite F32 weight in `{name}`");
                }
                out.extend_from_slice(&bf16::from_f32(element).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("Unsupported dtype {other:?} for packing `{name}`"),
    }
}

fn discover_input_shards(base_dir: &Path) -> Result<Vec<PathBuf>> {
    let index_path = base_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let payload: serde_json::Value = serde_json::from_str(&fs::read_to_string(&index_path)?)?;
        let map = payload
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .context("Missing weight_map in model.safetensors.index.json")?;
        let mut names = BTreeSet::new();
        for val in map.values() {
            let name = val
                .as_str()
                .context("Invalid shard name in weight_map")?;
            if !name.ends_with(".safetensors") || name.contains(['/', '\\', ':']) {
                bail!("Invalid safetensors shard path `{name}`");
            }
            names.insert(name.to_string());
        }
        let mut paths = Vec::with_capacity(names.len());
        for name in names {
            paths.push(base_dir.join(name));
        }
        return Ok(paths);
    }
    let single = base_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let mut fallback = Vec::new();
    for entry in fs::read_dir(base_dir)? {
        let path = entry?.path();
        let is_shard = path
            .file_name()
            .and_then(|name| name.to_str())
            .map(|name| name.starts_with("model") && name.ends_with(".safetensors"))
            .unwrap_or(false);
        if is_shard {
            fallback.push(path);
        }
    }
    fallback.sort();
    if fallback.is_empty() {
        bail!("No safetensors weight files found in {}", base_dir.display());
    }
    Ok(fallback)
}

struct PendingTensor {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn flush_shard(
    out_dir: &Path,
    temp_name: &str,
    pending: &[PendingTensor],
    weight_map: &mut BTreeMap<String, String>,
) -> Result<u64> {
    let mut views = Vec::with_capacity(pending.len());
    for item in pending {
        views.push((
            item.name.as_str(),
            TensorView::new(item.dtype, item.shape.clone(), &item.data)?,
        ));
        weight_map.insert(item.name.clone(), temp_name.to_string());
    }
    let dest = out_dir.join(temp_name);
    safetensors::serialize_to_file(views, &None, &dest)
        .with_context(|| format!("Failed to write shard {}", dest.display()))?;
    Ok(fs::metadata(&dest)?.len())
}

pub fn pack_model(args: PackArgs) -> Result<PackReport> {
    let started = Instant::now();
    if !args.max_shard_gb.is_finite() || args.max_shard_gb <= 0.0 {
        bail!("--max-shard-gb must be a positive finite number");
    }
    let max_shard_bytes = (args.max_shard_gb * 1_000_000_000.0) as u64;
    let (base_dir, _, _) = resolve_model(
        &args.base,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    if crate::gguf::is_gguf_path(&base_dir) {
        return pack_gguf_model(&base_dir, &args, max_shard_bytes, started);
    }
    if read_quant_config(&base_dir)?.is_some() {
        bail!("Model at {} is already packed with {SWAGE_QUANT_CONFIG}", base_dir.display());
    }
    let input_shards = discover_input_shards(&base_dir)?;
    let mut input_bytes = 0u64;
    for path in &input_shards {
        input_bytes += fs::metadata(path)?.len();
    }

    fs::create_dir_all(&args.output)
        .with_context(|| format!("Failed to create {}", args.output.display()))?;

    let mut pending = Vec::<PendingTensor>::new();
    let mut pending_bytes = 0u64;
    let mut temp_shards = Vec::<String>::new();
    let mut weight_map = BTreeMap::<String, String>::new();
    let mut packed_tensors = Vec::<String>::new();
    let mut skipped_tensors = Vec::<String>::new();
    let mut output_bytes = 0u64;

    for shard_path in &input_shards {
        let file = File::open(shard_path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let tensors = SafeTensors::deserialize(&mmap)?;
        let mut names: Vec<String> = tensors.names().into_iter().map(String::from).collect();
        names.sort();

        for name in names {
            if name.starts_with("model.visual.") {
                skipped_tensors.push(name);
                continue;
            }
            let view = tensors.tensor(&name)?;
            let shape = view.shape().to_vec();
            let dtype = view.dtype();

            if should_pack_tensor(&name, &shape, dtype) {
                let bf16_bytes = view_to_bf16_bytes(&view, &name)?;
                let (codes, scales) = quantize_bf16_to_nf4_64(&bf16_bytes)?;
                let est = (codes.len() + scales.len()) as u64;
                if !pending.is_empty() && pending_bytes + est > max_shard_bytes {
                    let temp_name = format!("shard-{:05}.safetensors.tmp", temp_shards.len() + 1);
                    output_bytes += flush_shard(&args.output, &temp_name, &pending, &mut weight_map)?;
                    temp_shards.push(temp_name);
                    pending.clear();
                    pending_bytes = 0;
                }
                let rows = shape[0];
                let cols = shape[1];
                pending.push(PendingTensor {
                    name: codes_tensor_name(&name),
                    dtype: Dtype::U8,
                    shape: vec![rows, cols / 2],
                    data: codes,
                });
                pending.push(PendingTensor {
                    name: scales_tensor_name(&name),
                    dtype: Dtype::BF16,
                    shape: vec![rows, cols / NF4_GROUP_SIZE],
                    data: scales,
                });
                pending_bytes += est;
                packed_tensors.push(name);
            } else {
                let est = view.data().len() as u64;
                if !pending.is_empty() && pending_bytes + est > max_shard_bytes {
                    let temp_name = format!("shard-{:05}.safetensors.tmp", temp_shards.len() + 1);
                    output_bytes += flush_shard(&args.output, &temp_name, &pending, &mut weight_map)?;
                    temp_shards.push(temp_name);
                    pending.clear();
                    pending_bytes = 0;
                }
                pending.push(PendingTensor {
                    name: name.clone(),
                    dtype,
                    shape,
                    data: view.data().to_vec(),
                });
                pending_bytes += est;
                skipped_tensors.push(name);
            }
        }
    }

    if !pending.is_empty() {
        let temp_name = format!("shard-{:05}.safetensors.tmp", temp_shards.len() + 1);
        output_bytes += flush_shard(&args.output, &temp_name, &pending, &mut weight_map)?;
        temp_shards.push(temp_name);
    }

    let mut final_shards = Vec::<String>::with_capacity(temp_shards.len());
    if temp_shards.len() == 1 {
        let final_name = "model.safetensors".to_string();
        fs::rename(args.output.join(&temp_shards[0]), args.output.join(&final_name))?;
        final_shards.push(final_name);
    } else {
        let total = temp_shards.len();
        let mut rename_map = BTreeMap::<String, String>::new();
        for (idx, temp_name) in temp_shards.iter().enumerate() {
            let final_name = format!("model-{:05}-of-{:05}.safetensors", idx + 1, total);
            fs::rename(args.output.join(temp_name), args.output.join(&final_name))?;
            rename_map.insert(temp_name.clone(), final_name.clone());
            final_shards.push(final_name);
        }
        let mut final_weight_map = BTreeMap::<String, String>::new();
        for (tensor, temp_name) in weight_map {
            let final_name = rename_map[&temp_name].clone();
            final_weight_map.insert(tensor, final_name);
        }
        let index_json = json!({
            "metadata": { "total_size": output_bytes },
            "weight_map": final_weight_map,
        });
        fs::write(
            args.output.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json)?,
        )?;
    }

    for meta_file in METADATA_FILES {
        let src = base_dir.join(meta_file);
        if src.is_file() {
            fs::copy(&src, args.output.join(meta_file))?;
        }
    }

    let quant_cfg = SwageQuantConfig {
        format: SWAGE_NF4_FORMAT_V1.to_string(),
        quant_method: "nf4".to_string(),
        group_size: NF4_GROUP_SIZE,
        dtype: "bf16".to_string(),
        packed_tensors: packed_tensors.clone(),
        skipped_tensors: skipped_tensors.clone(),
    };
    fs::write(
        args.output.join(SWAGE_QUANT_CONFIG),
        serde_json::to_string_pretty(&quant_cfg)?,
    )?;

    let ratio = if output_bytes > 0 {
        input_bytes as f64 / output_bytes as f64
    } else {
        0.0
    };
    Ok(PackReport {
        ok: true,
        input: base_dir.display().to_string(),
        output: args.output.display().to_string(),
        format: SWAGE_NF4_FORMAT_V1.to_string(),
        group_size: NF4_GROUP_SIZE,
        packed_count: packed_tensors.len(),
        skipped_count: skipped_tensors.len(),
        input_bytes,
        output_bytes,
        ratio,
        shards: final_shards,
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

fn pack_gguf_model(
    base_path: &Path,
    args: &PackArgs,
    max_shard_bytes: u64,
    started: Instant,
) -> Result<PackReport> {
    let gguf_file = crate::gguf::GgufFile::open(base_path)?;
    let arch = gguf_file.architecture()?.to_string();
    if arch == "qwen35moe" {
        bail!("Qwen 3.5 MoE currently supports plan, generate, chat, and serve (pack planned for Phase 2)");
    }
    let q35_layout = crate::gguf::qwen35_head_layout_from_file(&gguf_file)?;
    let config_value = crate::gguf::read_config_value_from_file(&gguf_file)?;
    let head_dim = config_value
        .get("head_dim")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;
    let input_bytes = fs::metadata(base_path)?.len();
    fs::create_dir_all(&args.output)
        .with_context(|| format!("Failed to create {}", args.output.display()))?;

    let mut entries: Vec<(String, &crate::gguf::GgufTensorInfo)> = crate::gguf::hf_tensor_map(&gguf_file)
        .into_iter()
        .collect();
    entries.sort_by(|left, right| left.0.cmp(&right.0));

    let mut pending = Vec::<PendingTensor>::new();
    let mut pending_bytes = 0u64;
    let mut temp_shards = Vec::<String>::new();
    let mut weight_map = BTreeMap::<String, String>::new();
    let mut packed_tensors = Vec::<String>::new();
    let mut skipped_tensors = Vec::<String>::new();
    let mut output_bytes = 0u64;

    for (name, info) in entries {
        let shape = info.hf_shape();
        let rows = shape.first().copied().unwrap_or(0);
        let cols = shape.get(1).copied().unwrap_or(1);
        let unpermute = crate::gguf::needs_rope_unpermute(&arch, &name);
        if should_pack_tensor(&name, &shape, Dtype::BF16) {
            let mut bf16_bytes = gguf_file.dequantize_to_bf16(info)?;
            if unpermute {
                bf16_bytes = crate::gguf::unpermute_rope_rows_bf16(
                    &bf16_bytes,
                    shape[0],
                    shape[1],
                    head_dim,
                )?;
            }
            if let Some(ref layout) = q35_layout {
                crate::gguf::unpermute_qwen35_v_heads_bf16(
                    &name,
                    &mut bf16_bytes,
                    rows,
                    cols,
                    layout,
                )?;
            }
            let (codes, scales) = quantize_bf16_to_nf4_64(&bf16_bytes)?;
            let est = (codes.len() + scales.len()) as u64;
            if !pending.is_empty() && pending_bytes + est > max_shard_bytes {
                let temp_name = format!("shard-{:05}.safetensors.tmp", temp_shards.len() + 1);
                output_bytes += flush_shard(&args.output, &temp_name, &pending, &mut weight_map)?;
                temp_shards.push(temp_name);
                pending.clear();
                pending_bytes = 0;
            }
            pending.push(PendingTensor {
                name: codes_tensor_name(&name),
                dtype: Dtype::U8,
                shape: vec![shape[0], shape[1] / 2],
                data: codes,
            });
            pending.push(PendingTensor {
                name: scales_tensor_name(&name),
                dtype: Dtype::BF16,
                shape: vec![shape[0], shape[1] / NF4_GROUP_SIZE],
                data: scales,
            });
            pending_bytes += est;
            packed_tensors.push(name);
        } else if shape.len() == 1 || name.ends_with(".linear_attn.conv1d.weight") {
            let mut values = gguf_file.dequantize_to_f32(info)?;
            if unpermute {
                values = crate::gguf::unpermute_rope_rows_f32(&values, head_dim)?;
            }
            crate::gguf::transform_qwen35_gguf_f32(&arch, &name, &mut values)?;
            if let Some(ref layout) = q35_layout {
                crate::gguf::unpermute_qwen35_v_heads_f32(&name, &mut values, rows, cols, layout)?;
            }
            let out_shape = if name.ends_with(".linear_attn.conv1d.weight") && shape.len() == 2 {
                vec![shape[0], 1, shape[1]]
            } else {
                shape
            };
            let mut raw = Vec::with_capacity(values.len() * 4);
            for value in values {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            let est = raw.len() as u64;
            if !pending.is_empty() && pending_bytes + est > max_shard_bytes {
                let temp_name = format!("shard-{:05}.safetensors.tmp", temp_shards.len() + 1);
                output_bytes += flush_shard(&args.output, &temp_name, &pending, &mut weight_map)?;
                temp_shards.push(temp_name);
                pending.clear();
                pending_bytes = 0;
            }
            pending.push(PendingTensor {
                name: name.clone(),
                dtype: Dtype::F32,
                shape: out_shape,
                data: raw,
            });
            pending_bytes += est;
            skipped_tensors.push(name);
        } else {
            let mut bf16_bytes = gguf_file.dequantize_to_bf16(info)?;
            if unpermute {
                bf16_bytes = crate::gguf::unpermute_rope_rows_bf16(
                    &bf16_bytes,
                    shape[0],
                    shape[1],
                    head_dim,
                )?;
            }
            if let Some(ref layout) = q35_layout {
                crate::gguf::unpermute_qwen35_v_heads_bf16(
                    &name,
                    &mut bf16_bytes,
                    rows,
                    cols,
                    layout,
                )?;
            }
            let est = bf16_bytes.len() as u64;
            if !pending.is_empty() && pending_bytes + est > max_shard_bytes {
                let temp_name = format!("shard-{:05}.safetensors.tmp", temp_shards.len() + 1);
                output_bytes += flush_shard(&args.output, &temp_name, &pending, &mut weight_map)?;
                temp_shards.push(temp_name);
                pending.clear();
                pending_bytes = 0;
            }
            pending.push(PendingTensor {
                name: name.clone(),
                dtype: Dtype::BF16,
                shape,
                data: bf16_bytes,
            });
            pending_bytes += est;
            skipped_tensors.push(name);
        }
    }

    if !pending.is_empty() {
        let temp_name = format!("shard-{:05}.safetensors.tmp", temp_shards.len() + 1);
        output_bytes += flush_shard(&args.output, &temp_name, &pending, &mut weight_map)?;
        temp_shards.push(temp_name);
    }

    let mut final_shards = Vec::<String>::with_capacity(temp_shards.len());
    if temp_shards.len() == 1 {
        let final_name = "model.safetensors".to_string();
        fs::rename(args.output.join(&temp_shards[0]), args.output.join(&final_name))?;
        final_shards.push(final_name);
    } else {
        let total = temp_shards.len();
        let mut rename_map = BTreeMap::<String, String>::new();
        for (index, temp_name) in temp_shards.iter().enumerate() {
            let final_name = format!("model-{:05}-of-{:05}.safetensors", index + 1, total);
            fs::rename(args.output.join(temp_name), args.output.join(&final_name))?;
            rename_map.insert(temp_name.clone(), final_name.clone());
            final_shards.push(final_name);
        }
        let mut final_weight_map = BTreeMap::<String, String>::new();
        for (tensor, temp_name) in weight_map {
            final_weight_map.insert(tensor, rename_map[&temp_name].clone());
        }
        let index_json = json!({
            "metadata": { "total_size": output_bytes },
            "weight_map": final_weight_map,
        });
        fs::write(
            args.output.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json)?,
        )?;
    }

    fs::write(
        args.output.join("config.json"),
        serde_json::to_string_pretty(&config_value)?,
    )?;
    let tokenizer_json = crate::gguf::synthesize_tokenizer_json(&gguf_file)?;
    fs::write(
        args.output.join("tokenizer.json"),
        serde_json::to_string(&tokenizer_json)?,
    )?;
    if let Some(chat_template) = gguf_file.get_meta_str("tokenizer.chat_template") {
        let tokenizer_config = json!({ "chat_template": chat_template });
        fs::write(
            args.output.join("tokenizer_config.json"),
            serde_json::to_string_pretty(&tokenizer_config)?,
        )?;
    }

    let quant_cfg = SwageQuantConfig {
        format: SWAGE_NF4_FORMAT_V1.to_string(),
        quant_method: "nf4".to_string(),
        group_size: NF4_GROUP_SIZE,
        dtype: "bf16".to_string(),
        packed_tensors: packed_tensors.clone(),
        skipped_tensors: skipped_tensors.clone(),
    };
    fs::write(
        args.output.join(SWAGE_QUANT_CONFIG),
        serde_json::to_string_pretty(&quant_cfg)?,
    )?;

    let ratio = if output_bytes > 0 {
        input_bytes as f64 / output_bytes as f64
    } else {
        0.0
    };
    Ok(PackReport {
        ok: true,
        input: base_path.display().to_string(),
        output: args.output.display().to_string(),
        format: SWAGE_NF4_FORMAT_V1.to_string(),
        group_size: NF4_GROUP_SIZE,
        packed_count: packed_tensors.len(),
        skipped_count: skipped_tensors.len(),
        input_bytes,
        output_bytes,
        ratio,
        shards: final_shards,
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse_config, parse_qwen35_config, resolve_lora_targets_slice};
    use crate::decoder::{Decoder, DecoderOptions};
    use crate::qwen35::Qwen35Model;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "swage-pack-test-{label}-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for &val in values {
            out.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
        }
        out
    }

    fn rand_bf16_vec(rng: &mut ChaCha8Rng, count: usize) -> Vec<u8> {
        let vals: Vec<f32> = (0..count).map(|_| rng.gen_range(-0.5f32..0.5f32)).collect();
        bf16_bytes(&vals)
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &val in values {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    #[test]
    fn nf4_roundtrip_and_codebook_parity() {
        let mut zeros = vec![0.0f32; 64];
        zeros[0] = 0.0;
        let (zc, zs) = quantize_bf16_to_nf4_64(&bf16_bytes(&zeros)).unwrap();
        assert_eq!(zc.len(), 32);
        assert_eq!(zs.len(), 2);
        assert_eq!(bf16::from_le_bytes([zs[0], zs[1]]).to_f32(), 0.0);
        let z_deq = dequantize_nf4_64_to_bf16(&zc, &zs).unwrap();
        for chunk in z_deq.chunks_exact(2) {
            assert_eq!(bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32(), 0.0);
        }

        // High nibble must hold the earlier element (index 0 = -1.0 -> 0, index 1 = +1.0 -> 15).
        let mut ordered = vec![0.0f32; 64];
        ordered[0] = -1.0;
        ordered[1] = 1.0;
        let (oc, os) = quantize_bf16_to_nf4_64(&bf16_bytes(&ordered)).unwrap();
        assert_eq!(oc[0], 0x0F);
        assert_eq!(bf16::from_le_bytes([os[0], os[1]]).to_f32(), 1.0);
        let o_deq = dequantize_nf4_64_to_bf16(&oc, &os).unwrap();
        assert_eq!(bf16::from_le_bytes([o_deq[0], o_deq[1]]).to_f32(), -1.0);
        assert_eq!(bf16::from_le_bytes([o_deq[2], o_deq[3]]).to_f32(), 1.0);
        // Zero at index 2 maps to level 7.
        assert_eq!(oc[1] >> 4, 7);

        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let raw = rand_bf16_vec(&mut rng, 128 * 64);
        let (codes, scales) = quantize_bf16_to_nf4_64(&raw).unwrap();
        validate_nf4_scales(&scales).unwrap();
        let deq = dequantize_nf4_64_to_bf16(&codes, &scales).unwrap();
        let mut max_err = 0.0f32;
        for (a, b) in raw.chunks_exact(2).zip(deq.chunks_exact(2)) {
            let va = bf16::from_le_bytes([a[0], a[1]]).to_f32();
            let vb = bf16::from_le_bytes([b[0], b[1]]).to_f32();
            max_err = max_err.max((va - vb).abs());
        }
        // Uniform [-0.5, 0.5]: largest codebook gap is 1.0 - 0.69619 = 0.30381,
        // so max half-gap error is 0.5 * 0.30381 * 0.5 ~= 0.076 (+BF16 rounding).
        assert!(max_err < 0.08, "max NF4 roundtrip err too high: {max_err}");
    }

    #[test]
    fn decoder_loads_packed_model_with_parity_and_qlora_step() {
        if crate::ffi::NativeLib::load(None).is_err() {
            return;
        }
        let raw_dir = make_temp_dir("dec-raw");
        let packed_dir = make_temp_dir("dec-packed");
        let h = 128usize;
        let ff = 256usize;
        let vocab = 128usize;
        let layers = 2usize;
        let cfg_json = json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_act": "silu",
            "max_position_embeddings": 128,
            "initializer_range": 0.02,
            "hidden_size": h,
            "intermediate_size": ff,
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        });
        fs::write(raw_dir.join("config.json"), serde_json::to_string_pretty(&cfg_json).unwrap()).unwrap();
        fs::write(raw_dir.join("tokenizer.json"), "{}").unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push(("model.embed_tokens.weight".into(), Dtype::BF16, vec![vocab, h], rand_bf16_vec(&mut rng, vocab * h)));
        for layer_idx in 0..layers {
            let prefix = format!("model.layers.{layer_idx}.");
            tensors.push((format!("{prefix}input_layernorm.weight"), Dtype::F32, vec![h], f32_bytes(&vec![1.0; h])));
            tensors.push((format!("{prefix}self_attn.q_proj.weight"), Dtype::BF16, vec![h, h], rand_bf16_vec(&mut rng, h * h)));
            tensors.push((format!("{prefix}self_attn.k_proj.weight"), Dtype::BF16, vec![64, h], rand_bf16_vec(&mut rng, 64 * h)));
            tensors.push((format!("{prefix}self_attn.v_proj.weight"), Dtype::BF16, vec![64, h], rand_bf16_vec(&mut rng, 64 * h)));
            tensors.push((format!("{prefix}self_attn.o_proj.weight"), Dtype::BF16, vec![h, h], rand_bf16_vec(&mut rng, h * h)));
            tensors.push((format!("{prefix}post_attention_layernorm.weight"), Dtype::F32, vec![h], f32_bytes(&vec![1.0; h])));
            tensors.push((format!("{prefix}mlp.gate_proj.weight"), Dtype::BF16, vec![ff, h], rand_bf16_vec(&mut rng, ff * h)));
            tensors.push((format!("{prefix}mlp.up_proj.weight"), Dtype::BF16, vec![ff, h], rand_bf16_vec(&mut rng, ff * h)));
            tensors.push((format!("{prefix}mlp.down_proj.weight"), Dtype::BF16, vec![h, ff], rand_bf16_vec(&mut rng, h * ff)));
        }
        tensors.push(("model.norm.weight".into(), Dtype::F32, vec![h], f32_bytes(&vec![1.0; h])));
        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, &None, &raw_dir.join("model.safetensors")).unwrap();

        let report = pack_model(PackArgs {
            base: raw_dir.display().to_string(),
            output: packed_dir.clone(),
            revision: None,
            cache_dir: None,
            max_shard_gb: 4.0,
        })
        .unwrap();
        assert_eq!(report.packed_count, layers * 7);
        assert!(report.output_bytes < report.input_bytes);
        assert!(read_quant_config(&packed_dir).unwrap().is_some());

        fn make_decoder_options<'a>(
            base: &'a Path,
            targets: &'a [String],
            rank: usize,
        ) -> DecoderOptions<'a> {
            DecoderOptions {
                rank,
                targets: Some(targets),
                base: Some(base),
                lr: 1e-3,
                wd: 0.0,
                graph: false,
                seed: 42,
                backend: "native",
                bf16: true,
                flash: true,
                nf4: true,
                ..DecoderOptions::default()
            }
        }

        let config = parse_config(cfg_json).unwrap();
        let targets = resolve_lora_targets_slice(&["q_proj".to_string(), "v_proj".to_string()], 4).unwrap();

        let tokens = vec![1i32, 2, 3, 4, 5, 6, 7, 8];
        let raw_dec = Decoder::new(&config, 1, 16, make_decoder_options(&raw_dir, &targets, 4), None).unwrap();
        let mut packed_dec = Decoder::new(&config, 1, 16, make_decoder_options(&packed_dir, &targets, 4), None).unwrap();
        let raw_logits = raw_dec.prefill(&tokens).unwrap();
        let packed_logits = packed_dec.prefill(&tokens).unwrap();
        let mut max_diff = 0.0f32;
        for (a, b) in raw_logits.iter().zip(packed_logits.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-4, "Decoder packed vs raw NF4 logits diff {max_diff}");

        // QLoRA train step on packed checkpoint must produce finite positive loss.
        let input = vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let target = vec![2i32, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
        let loss = packed_dec.update(&[(input, target)], Some(1e-3), 1.0).unwrap();
        assert!(loss.is_finite() && loss > 0.0, "unexpected packed QLoRA loss {loss}");

        let _ = fs::remove_dir_all(&raw_dir);
        let _ = fs::remove_dir_all(&packed_dir);
    }

    #[test]
    fn qwen35_loads_packed_model_with_parity() {
        if crate::ffi::NativeLib::load(None).is_err() {
            return;
        }
        let raw_dir = make_temp_dir("q35-raw");
        let packed_dir = make_temp_dir("q35-packed");
        let h = 128usize;
        let ff = 256usize;
        let vocab = 64usize;
        let cfg_json = json!({
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "max_position_embeddings": 128,
                "hidden_size": h,
                "intermediate_size": ff,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "partial_rotary_factor": 0.5,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 1,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "full_attention"],
                "vocab_size": vocab,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true
            }
        });
        fs::write(raw_dir.join("config.json"), serde_json::to_string_pretty(&cfg_json).unwrap()).unwrap();
        fs::write(raw_dir.join("tokenizer.json"), "{}").unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(19);
        let qkv_dim = 64 + 64 + 128;
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push(("model.visual.dummy.weight".into(), Dtype::BF16, vec![64, 64], rand_bf16_vec(&mut rng, 64 * 64)));
        tensors.push(("model.language_model.embed_tokens.weight".into(), Dtype::BF16, vec![vocab, h], rand_bf16_vec(&mut rng, vocab * h)));
        tensors.push(("model.language_model.norm.weight".into(), Dtype::F32, vec![h], f32_bytes(&vec![0.0; h])));

        // Layer 0: linear attention
        let p0 = "model.language_model.layers.0.";
        tensors.push((format!("{p0}input_layernorm.weight"), Dtype::F32, vec![h], f32_bytes(&vec![0.0; h])));
        tensors.push((format!("{p0}post_attention_layernorm.weight"), Dtype::F32, vec![h], f32_bytes(&vec![0.0; h])));
        tensors.push((format!("{p0}linear_attn.in_proj_qkv.weight"), Dtype::BF16, vec![qkv_dim, h], rand_bf16_vec(&mut rng, qkv_dim * h)));
        tensors.push((format!("{p0}linear_attn.in_proj_z.weight"), Dtype::BF16, vec![128, h], rand_bf16_vec(&mut rng, 128 * h)));
        tensors.push((format!("{p0}linear_attn.in_proj_b.weight"), Dtype::BF16, vec![1, h], rand_bf16_vec(&mut rng, h)));
        tensors.push((format!("{p0}linear_attn.in_proj_a.weight"), Dtype::BF16, vec![1, h], rand_bf16_vec(&mut rng, h)));
        tensors.push((format!("{p0}linear_attn.out_proj.weight"), Dtype::BF16, vec![h, 128], rand_bf16_vec(&mut rng, h * 128)));
        tensors.push((format!("{p0}linear_attn.conv1d.weight"), Dtype::F32, vec![qkv_dim, 1, 4], f32_bytes(&vec![0.1; qkv_dim * 4])));
        tensors.push((format!("{p0}linear_attn.A_log"), Dtype::F32, vec![1], f32_bytes(&[-1.0])));
        tensors.push((format!("{p0}linear_attn.dt_bias"), Dtype::F32, vec![1], f32_bytes(&[0.0])));
        tensors.push((format!("{p0}linear_attn.norm.weight"), Dtype::F32, vec![128], f32_bytes(&vec![1.0; 128])));
        tensors.push((format!("{p0}mlp.gate_proj.weight"), Dtype::BF16, vec![ff, h], rand_bf16_vec(&mut rng, ff * h)));
        tensors.push((format!("{p0}mlp.up_proj.weight"), Dtype::BF16, vec![ff, h], rand_bf16_vec(&mut rng, ff * h)));
        tensors.push((format!("{p0}mlp.down_proj.weight"), Dtype::BF16, vec![h, ff], rand_bf16_vec(&mut rng, h * ff)));

        // Layer 1: full attention
        let p1 = "model.language_model.layers.1.";
        tensors.push((format!("{p1}input_layernorm.weight"), Dtype::F32, vec![h], f32_bytes(&vec![0.0; h])));
        tensors.push((format!("{p1}post_attention_layernorm.weight"), Dtype::F32, vec![h], f32_bytes(&vec![0.0; h])));
        tensors.push((format!("{p1}self_attn.q_proj.weight"), Dtype::BF16, vec![256, h], rand_bf16_vec(&mut rng, 256 * h)));
        tensors.push((format!("{p1}self_attn.k_proj.weight"), Dtype::BF16, vec![64, h], rand_bf16_vec(&mut rng, 64 * h)));
        tensors.push((format!("{p1}self_attn.v_proj.weight"), Dtype::BF16, vec![64, h], rand_bf16_vec(&mut rng, 64 * h)));
        tensors.push((format!("{p1}self_attn.o_proj.weight"), Dtype::BF16, vec![h, 128], rand_bf16_vec(&mut rng, h * 128)));
        tensors.push((format!("{p1}self_attn.q_norm.weight"), Dtype::F32, vec![64], f32_bytes(&vec![0.0; 64])));
        tensors.push((format!("{p1}self_attn.k_norm.weight"), Dtype::F32, vec![64], f32_bytes(&vec![0.0; 64])));
        tensors.push((format!("{p1}mlp.gate_proj.weight"), Dtype::BF16, vec![ff, h], rand_bf16_vec(&mut rng, ff * h)));
        tensors.push((format!("{p1}mlp.up_proj.weight"), Dtype::BF16, vec![ff, h], rand_bf16_vec(&mut rng, ff * h)));
        tensors.push((format!("{p1}mlp.down_proj.weight"), Dtype::BF16, vec![h, ff], rand_bf16_vec(&mut rng, h * ff)));

        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, &None, &raw_dir.join("model.safetensors")).unwrap();

        let report = pack_model(PackArgs {
            base: raw_dir.display().to_string(),
            output: packed_dir.clone(),
            revision: None,
            cache_dir: None,
            max_shard_gb: 4.0,
        })
        .unwrap();
        let qc = read_quant_config(&packed_dir).unwrap().unwrap();
        let packed = qc.packed_set();
        assert!(packed.contains("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
        assert!(packed.contains("model.language_model.layers.0.mlp.gate_proj.weight"));
        assert!(!packed.contains("model.language_model.layers.0.linear_attn.in_proj_a.weight"));
        assert!(!packed.contains("model.language_model.layers.0.linear_attn.in_proj_b.weight"));
        assert!(!packed.contains("model.visual.dummy.weight"));
        assert!(report.output_bytes < report.input_bytes);

        let qcfg = parse_qwen35_config(cfg_json).unwrap();
        let raw_model = Qwen35Model::load(&raw_dir, &qcfg, 16, true, false, false, false, None).unwrap();
        let packed_model = Qwen35Model::load(&packed_dir, &qcfg, 16, true, false, false, false, None).unwrap();
        let tokens = vec![1i32, 2, 3, 4];
        let raw_logits = raw_model.prefill(&tokens).unwrap();
        let packed_logits = packed_model.prefill(&tokens).unwrap();
        let mut max_diff = 0.0f32;
        for (a, b) in raw_logits.iter().zip(packed_logits.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-4, "Qwen35 packed vs raw NF4 logits diff {max_diff}");

        let _ = fs::remove_dir_all(&raw_dir);
        let _ = fs::remove_dir_all(&packed_dir);
    }
}
