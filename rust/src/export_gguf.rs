//! Native zero-Python GGUF v3 exporter (`swage export-gguf`).
//!
//! Converts HuggingFace safetensors (or `swage_nf4_v1` packed checkpoints, optionally
//! merging a PEFT/swage LoRA or rsLoRA adapter on the fly) into spec-compliant GGUF v3
//! files quantized to `F16`, `Q8_0`, or `Q4_K_M` (`Q6_K` + `Q4_K` mixed heuristic).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors};
use serde::Serialize;
use serde_json::Value;

use crate::gguf::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
use crate::hub::resolve_model;
use crate::pack::{dequantize_nf4_64_to_bf16, SWAGE_QUANT_CONFIG};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const GGUF_ALIGNMENT: u64 = 32;

const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_INT32: u32 = 5;

const QK8_0: usize = 32;
const QK_K: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportQuant {
    F16,
    Q8_0,
    Q4KM,
}

impl ExportQuant {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_k_m" | "q4_k" | "q4km" | "q4_km" => Ok(Self::Q4KM),
            other => bail!("Unsupported --quant `{other}` (expected f16, q8_0, or q4_k_m)"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4KM => "q4_k_m",
        }
    }

    fn file_type_id(self) -> u32 {
        match self {
            Self::F16 => 1,
            Self::Q8_0 => 7,
            Self::Q4KM => 15,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportGgufArgs {
    pub model: String,
    pub output: PathBuf,
    pub quant: String,
    pub adapter: Option<PathBuf>,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub overwrite: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportGgufReport {
    pub ok: bool,
    pub model: String,
    pub output: String,
    pub quant: String,
    pub architecture: String,
    pub tensors: usize,
    pub bytes: u64,
    pub seconds: f64,
}

pub fn quantize_f16(values: &[f32]) -> Vec<u8> {
    let mut output = vec![0u8; values.len() * 2];
    output
        .par_chunks_exact_mut(2)
        .zip(values.par_iter())
        .for_each(|(dst, &value)| {
            let bits = f16::from_f32(value).to_le_bytes();
            dst[0] = bits[0];
            dst[1] = bits[1];
        });
    output
}

pub fn quantize_f32(values: &[f32]) -> Vec<u8> {
    let mut output = vec![0u8; values.len() * 4];
    for (index, &value) in values.iter().enumerate() {
        let bytes = value.to_le_bytes();
        let base = index * 4;
        output[base..base + 4].copy_from_slice(&bytes);
    }
    output
}

pub fn quantize_q8_0(values: &[f32]) -> Result<Vec<u8>> {
    if values.len() % QK8_0 != 0 {
        bail!(
            "Q8_0 requires element count divisible by {QK8_0}, got {}",
            values.len()
        );
    }
    let block_count = values.len() / QK8_0;
    let mut output = vec![0u8; block_count * 34];
    output
        .par_chunks_exact_mut(34)
        .zip(values.par_chunks_exact(QK8_0))
        .for_each(|(dst, src)| {
            let mut max_abs = 0.0f32;
            for &value in src {
                let abs_value = value.abs();
                if abs_value > max_abs {
                    max_abs = abs_value;
                }
            }
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let scale_f16 = f16::from_f32(scale);
            let scale_bytes = scale_f16.to_le_bytes();
            dst[0] = scale_bytes[0];
            dst[1] = scale_bytes[1];
            let effective_scale = scale_f16.to_f32();
            let inv_scale = if effective_scale > 0.0 {
                1.0 / effective_scale
            } else {
                0.0
            };
            for lane in 0..QK8_0 {
                let quantized = (src[lane] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                dst[2 + lane] = quantized as u8;
            }
        });
    Ok(output)
}

pub fn quantize_q4_k(values: &[f32]) -> Result<Vec<u8>> {
    if values.len() % QK_K != 0 {
        bail!(
            "Q4_K requires element count divisible by {QK_K}, got {}",
            values.len()
        );
    }
    let block_count = values.len() / QK_K;
    let mut output = vec![0u8; block_count * 144];
    output
        .par_chunks_exact_mut(144)
        .zip(values.par_chunks_exact(QK_K))
        .for_each(|(dst, src)| {
            let mut sub_scales = [0.0f32; 8];
            let mut sub_mins = [0.0f32; 8];
            let mut max_scale = 0.0f32;
            let mut max_min = 0.0f32;
            for sub in 0..8 {
                let slice = &src[sub * 32..(sub + 1) * 32];
                let mut low = 0.0f32;
                let mut high = 0.0f32;
                for &value in slice {
                    if value < low {
                        low = value;
                    }
                    if value > high {
                        high = value;
                    }
                }
                let scale = (high - low) / 15.0;
                let dmin = -low;
                sub_scales[sub] = scale;
                sub_mins[sub] = dmin;
                if scale > max_scale {
                    max_scale = scale;
                }
                if dmin > max_min {
                    max_min = dmin;
                }
            }
            let base_d = f16::from_f32(if max_scale > 0.0 {
                max_scale / 63.0
            } else {
                0.0
            });
            let base_dmin = f16::from_f32(if max_min > 0.0 {
                max_min / 63.0
            } else {
                0.0
            });
            dst[0..2].copy_from_slice(&base_d.to_le_bytes());
            dst[2..4].copy_from_slice(&base_dmin.to_le_bytes());
            let d_val = base_d.to_f32();
            let dmin_val = base_dmin.to_f32();
            let mut q_scales = [0u8; 8];
            let mut q_mins = [0u8; 8];
            for sub in 0..8 {
                q_scales[sub] = if d_val > 0.0 {
                    (sub_scales[sub] / d_val).round().clamp(0.0, 63.0) as u8
                } else {
                    0
                };
                q_mins[sub] = if dmin_val > 0.0 {
                    (sub_mins[sub] / dmin_val).round().clamp(0.0, 63.0) as u8
                } else {
                    0
                };
            }
            for j in 0..4 {
                dst[4 + j] = (q_scales[j] & 63) | ((q_scales[j + 4] >> 4) << 6);
                dst[4 + j + 4] = (q_mins[j] & 63) | ((q_mins[j + 4] >> 4) << 6);
                dst[4 + j + 8] = (q_scales[j + 4] & 0x0F) | ((q_mins[j + 4] & 0x0F) << 4);
            }
            for group in 0..4 {
                let sub0 = group * 2;
                let sub1 = sub0 + 1;
                let d1 = d_val * q_scales[sub0] as f32;
                let m1 = dmin_val * q_mins[sub0] as f32;
                let d2 = d_val * q_scales[sub1] as f32;
                let m2 = dmin_val * q_mins[sub1] as f32;
                let inv_d1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
                let inv_d2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
                let out_base = 16 + group * 32;
                let in_base = group * 64;
                for lane in 0..32 {
                    let q_lo = ((src[in_base + lane] + m1) * inv_d1)
                        .round()
                        .clamp(0.0, 15.0) as u8;
                    let q_hi = ((src[in_base + 32 + lane] + m2) * inv_d2)
                        .round()
                        .clamp(0.0, 15.0) as u8;
                    dst[out_base + lane] = q_lo | (q_hi << 4);
                }
            }
        });
    Ok(output)
}

pub fn quantize_q6_k(values: &[f32]) -> Result<Vec<u8>> {
    if values.len() % QK_K != 0 {
        bail!(
            "Q6_K requires element count divisible by {QK_K}, got {}",
            values.len()
        );
    }
    let block_count = values.len() / QK_K;
    let mut output = vec![0u8; block_count * 210];
    output
        .par_chunks_exact_mut(210)
        .zip(values.par_chunks_exact(QK_K))
        .for_each(|(dst, src)| {
            let mut sub_scales = [0.0f32; 16];
            let mut max_abs_scale = 0.0f32;
            for sub in 0..16 {
                let slice = &src[sub * 16..(sub + 1) * 16];
                let mut max_abs = 0.0f32;
                for &value in slice {
                    let abs_value = value.abs();
                    if abs_value > max_abs {
                        max_abs = abs_value;
                    }
                }
                let scale = max_abs / 31.0;
                sub_scales[sub] = scale;
                if scale > max_abs_scale {
                    max_abs_scale = scale;
                }
            }
            let base_d = f16::from_f32(if max_abs_scale > 0.0 {
                max_abs_scale / 127.0
            } else {
                0.0
            });
            dst[208..210].copy_from_slice(&base_d.to_le_bytes());
            let d_val = base_d.to_f32();
            let mut q_scales = [0i8; 16];
            for sub in 0..16 {
                let quantized_scale = if d_val > 0.0 {
                    (sub_scales[sub] / d_val).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                q_scales[sub] = quantized_scale;
                dst[192 + sub] = quantized_scale as u8;
            }
            for half_index in 0..2 {
                let ql_base = half_index * 64;
                let qh_base = 128 + half_index * 32;
                let sc_base = half_index * 8;
                let out_base = half_index * 128;
                for lane in 0..32 {
                    let is_offset = lane / 16;
                    let s1 = d_val * q_scales[sc_base + is_offset] as f32;
                    let s2 = d_val * q_scales[sc_base + is_offset + 2] as f32;
                    let s3 = d_val * q_scales[sc_base + is_offset + 4] as f32;
                    let s4 = d_val * q_scales[sc_base + is_offset + 6] as f32;
                    let q_val = |value: f32, scale: f32| -> u8 {
                        if scale == 0.0 {
                            32
                        } else {
                            ((value / scale).round() + 32.0).clamp(0.0, 63.0) as u8
                        }
                    };
                    let q1 = q_val(src[out_base + lane], s1);
                    let q2 = q_val(src[out_base + lane + 32], s2);
                    let q3 = q_val(src[out_base + lane + 64], s3);
                    let q4 = q_val(src[out_base + lane + 96], s4);
                    dst[ql_base + lane] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                    dst[ql_base + lane + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                    dst[qh_base + lane] =
                        (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
                }
            }
        });
    Ok(output)
}

enum MetaValue {
    U32(u32),
    #[allow(dead_code)]
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    F32Array(Vec<f32>),
    I32Array(Vec<i32>),
}

fn write_gguf_string(writer: &mut impl Write, text: &str) -> Result<()> {
    writer.write_all(&(text.len() as u64).to_le_bytes())?;
    writer.write_all(text.as_bytes())?;
    Ok(())
}

fn write_meta_kv(writer: &mut impl Write, key: &str, value: &MetaValue) -> Result<()> {
    write_gguf_string(writer, key)?;
    match value {
        MetaValue::U32(num) => {
            writer.write_all(&GGUF_TYPE_UINT32.to_le_bytes())?;
            writer.write_all(&num.to_le_bytes())?;
        }
        MetaValue::I32(num) => {
            writer.write_all(&GGUF_TYPE_INT32.to_le_bytes())?;
            writer.write_all(&num.to_le_bytes())?;
        }
        MetaValue::F32(num) => {
            writer.write_all(&GGUF_TYPE_FLOAT32.to_le_bytes())?;
            writer.write_all(&num.to_le_bytes())?;
        }
        MetaValue::Bool(flag) => {
            writer.write_all(&GGUF_TYPE_BOOL.to_le_bytes())?;
            writer.write_all(&[u8::from(*flag)])?;
        }
        MetaValue::Str(text) => {
            writer.write_all(&GGUF_TYPE_STRING.to_le_bytes())?;
            write_gguf_string(writer, text)?;
        }
        MetaValue::StrArray(items) => {
            writer.write_all(&GGUF_TYPE_ARRAY.to_le_bytes())?;
            writer.write_all(&GGUF_TYPE_STRING.to_le_bytes())?;
            writer.write_all(&(items.len() as u64).to_le_bytes())?;
            for item in items {
                write_gguf_string(writer, item)?;
            }
        }
        MetaValue::F32Array(items) => {
            writer.write_all(&GGUF_TYPE_ARRAY.to_le_bytes())?;
            writer.write_all(&GGUF_TYPE_FLOAT32.to_le_bytes())?;
            writer.write_all(&(items.len() as u64).to_le_bytes())?;
            for &item in items {
                writer.write_all(&item.to_le_bytes())?;
            }
        }
        MetaValue::I32Array(items) => {
            writer.write_all(&GGUF_TYPE_ARRAY.to_le_bytes())?;
            writer.write_all(&GGUF_TYPE_INT32.to_le_bytes())?;
            writer.write_all(&(items.len() as u64).to_le_bytes())?;
            for &item in items {
                writer.write_all(&item.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn hf_to_gguf_name_for_arch(arch: &str, hf_name: &str) -> Option<String> {
    let trimmed = hf_name
        .strip_prefix("model.language_model.")
        .or_else(|| hf_name.strip_prefix("model."))
        .unwrap_or(hf_name);
    match trimmed {
        "embed_tokens.weight" => return Some("token_embd.weight".to_string()),
        "lm_head.weight" => return Some("output.weight".to_string()),
        "norm.weight" => return Some("output_norm.weight".to_string()),
        _ => {}
    }
    let rest = trimmed.strip_prefix("layers.")?;
    let (layer_str, sub) = rest.split_once('.')?;
    let layer_index: usize = layer_str.parse().ok()?;
    let is_gemma = matches!(arch, "gemma3" | "gemma4");
    let suffix = match sub {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" if is_gemma => "post_attention_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "pre_feedforward_layernorm.weight" => "ffn_norm.weight",
        "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "self_attn.qkv_proj.weight" => "attn_qkv.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.o_proj.bias" => "attn_output.bias",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "self_attn.sinks" => "attn_sinks",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" | "mlp.gate_up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.gate.bias" => "ffn_gate_inp.bias",
        "mlp.shared_expert_gate.weight" => "ffn_gate_inp_shexp.weight",
        "mlp.shared_expert.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj.weight" => "ffn_down_shexp.weight",
        "mlp.experts.gate_proj" => "ffn_gate_exps.weight",
        "mlp.experts.up_proj" => "ffn_up_exps.weight",
        "mlp.experts.down_proj" => "ffn_down_exps.weight",
        "mlp.experts.gate_up_proj" => "ffn_gate_up_exps.weight",
        "linear_attn.in_proj_qkv.weight" => "attn_qkv.weight",
        "linear_attn.in_proj_z.weight" => "attn_gate.weight",
        "linear_attn.in_proj_a.weight" => "ssm_alpha.weight",
        "linear_attn.in_proj_b.weight" => "ssm_beta.weight",
        "linear_attn.out_proj.weight" => "ssm_out.weight",
        "linear_attn.conv1d.weight" => "ssm_conv1d.weight",
        "linear_attn.A_log" => "ssm_a",
        "linear_attn.dt_bias" => "ssm_dt.bias",
        "linear_attn.norm.weight" => "ssm_norm.weight",
        _ => return None,
    };
    Some(format!("blk.{layer_index}.{suffix}"))
}

fn permute_rope_rows_f32(values: &[f32], rows: usize, cols: usize, head_dim: usize) -> Vec<f32> {
    if head_dim == 0 || rows % head_dim != 0 || values.len() != rows * cols {
        return values.to_vec();
    }
    let half = head_dim / 2;
    let num_heads = rows / head_dim;
    let mut output = vec![0.0f32; values.len()];
    for head in 0..num_heads {
        for pair in 0..half {
            let src_even = (head * head_dim + pair) * cols;
            let src_odd = (head * head_dim + pair + half) * cols;
            let dst_even = (head * head_dim + 2 * pair) * cols;
            let dst_odd = (head * head_dim + 2 * pair + 1) * cols;
            output[dst_even..dst_even + cols].copy_from_slice(&values[src_even..src_even + cols]);
            output[dst_odd..dst_odd + cols].copy_from_slice(&values[src_odd..src_odd + cols]);
        }
    }
    output
}

fn select_tensor_type(hf_name: &str, shape: &[usize], quant: ExportQuant) -> u32 {
    if shape.len() != 2 {
        return GGML_TYPE_F32;
    }
    let cols = shape[1];
    match quant {
        ExportQuant::F16 => GGML_TYPE_F16,
        ExportQuant::Q8_0 => {
            if cols % QK8_0 == 0 {
                GGML_TYPE_Q8_0
            } else {
                GGML_TYPE_F16
            }
        }
        ExportQuant::Q4KM => {
            let keep_higher = hf_name.ends_with("v_proj.weight")
                || hf_name.ends_with("down_proj.weight")
                || hf_name.ends_with("lm_head.weight")
                || hf_name.ends_with("embed_tokens.weight");
            if cols % QK_K == 0 {
                if keep_higher {
                    GGML_TYPE_Q6_K
                } else {
                    GGML_TYPE_Q4_K
                }
            } else if cols % QK8_0 == 0 {
                GGML_TYPE_Q8_0
            } else {
                GGML_TYPE_F16
            }
        }
    }
}

fn tensor_bytes_to_f32(raw: &[u8], dtype: Dtype) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect()),
        Dtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|bytes| bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            .collect()),
        Dtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|bytes| f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            .collect()),
        other => bail!("Unsupported safetensors dtype {other:?} for GGUF export"),
    }
}

fn load_adapter_deltas(
    adapter_dir: &Path,
) -> Result<HashMap<String, (usize, usize, usize, f32, Vec<f32>, Vec<f32>)>> {
    let adapter_dir = if adapter_dir.join("adapter_config.json").is_file() {
        adapter_dir.to_path_buf()
    } else if adapter_dir.join("best").join("adapter_config.json").is_file() {
        adapter_dir.join("best")
    } else {
        adapter_dir.to_path_buf()
    };
    let config_path = adapter_dir.join("adapter_config.json");
    let config_raw = fs::read_to_string(&config_path)
        .with_context(|| format!("Failed to read {}", config_path.display()))?;
    let config: Value = serde_json::from_str(&config_raw)?;
    let rank = config["r"].as_u64().context("Missing adapter rank `r`")? as usize;
    let alpha = config["lora_alpha"]
        .as_f64()
        .context("Missing `lora_alpha`")?;
    let use_rslora = config["use_rslora"].as_bool().unwrap_or(false);
    let scale = if use_rslora {
        alpha / (rank as f64).sqrt()
    } else {
        alpha / rank as f64
    } as f32;

    let bytes = fs::read(adapter_dir.join("adapter_model.safetensors"))
        .context("Failed to read adapter_model.safetensors")?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let mut parts_a: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    let mut parts_b: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    for (name, view) in tensors.tensors() {
        let stripped = name.strip_prefix("base_model.model.").unwrap_or(&name);
        if let Some(stem) = stripped
            .strip_suffix(".lora_A.weight")
            .or_else(|| stripped.strip_suffix(".lora_A.default.weight"))
        {
            parts_a.insert(
                format!("{stem}.weight"),
                (
                    view.shape().to_vec(),
                    tensor_bytes_to_f32(view.data(), view.dtype())?,
                ),
            );
        } else if let Some(stem) = stripped
            .strip_suffix(".lora_B.weight")
            .or_else(|| stripped.strip_suffix(".lora_B.default.weight"))
        {
            parts_b.insert(
                format!("{stem}.weight"),
                (
                    view.shape().to_vec(),
                    tensor_bytes_to_f32(view.data(), view.dtype())?,
                ),
            );
        }
    }

    let mut pairs = HashMap::new();
    for (key, (shape_a, data_a)) in parts_a {
        if let Some((shape_b, data_b)) = parts_b.remove(&key) {
            if shape_a.len() == 2 && shape_b.len() == 2 && shape_a[0] == rank && shape_b[1] == rank
            {
                pairs.insert(key, (rank, shape_b[0], shape_a[1], scale, data_a, data_b));
            }
        }
    }
    Ok(pairs)
}

fn collect_safetensor_files(base_dir: &Path) -> Result<Vec<PathBuf>> {
    let single = base_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index_path = base_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path)?;
        let parsed: Value = serde_json::from_str(&raw)?;
        let map = parsed["weight_map"]
            .as_object()
            .context("Invalid weight_map in model.safetensors.index.json")?;
        let mut unique = BTreeMap::new();
        for value in map.values() {
            if let Some(name) = value.as_str() {
                unique.insert(name.to_string(), base_dir.join(name));
            }
        }
        return Ok(unique.into_values().collect());
    }
    bail!(
        "No model.safetensors or model.safetensors.index.json in {}",
        base_dir.display()
    );
}

fn build_metadata(base_dir: &Path, raw_config: &Value, quant: ExportQuant) -> Result<(String, Vec<(String, MetaValue)>)> {
    let config = raw_config
        .get("text_config")
        .filter(|value| value.is_object())
        .unwrap_or(raw_config);
    let model_type = config["model_type"]
        .as_str()
        .or_else(|| raw_config["model_type"].as_str())
        .unwrap_or("llama");
    let arch = match model_type {
        "qwen3_5" | "qwen3_5_text" => "qwen35",
        "qwen3_5_moe" | "qwen3_5_moe_text" => "qwen35moe",
        "qwen3_moe" => "qwen3moe",
        "gpt_oss" => "gptoss",
        "gemma3" | "gemma3_text" => "gemma3",
        "gemma4" => "gemma4",
        "phi3" => "phi3",
        "mistral3" | "ministral3" | "ministral" => "mistral3",
        "qwen3" => "qwen3",
        "qwen2" => "qwen2",
        "mistral" | "llama" => "llama",
        _ => "llama",
    }
    .to_string();

    let hidden_size = config["hidden_size"].as_u64().unwrap_or(0) as u32;
    let num_layers = config["num_hidden_layers"].as_u64().unwrap_or(0) as u32;
    let intermediate_size = config["intermediate_size"].as_u64().unwrap_or(0) as u32;
    let num_heads = config["num_attention_heads"].as_u64().unwrap_or(0) as u32;
    let num_kv_heads = config["num_key_value_heads"]
        .as_u64()
        .unwrap_or(num_heads as u64) as u32;
    let max_pos = config["max_position_embeddings"].as_u64().unwrap_or(4096) as u32;
    let rms_eps = config["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
    let rope_theta = config["rope_theta"]
        .as_f64()
        .or_else(|| config["rope_parameters"]["rope_theta"].as_f64())
        .unwrap_or(10000.0) as f32;
    let head_dim = config["head_dim"]
        .as_u64()
        .map(|value| value as u32)
        .unwrap_or_else(|| {
            if num_heads > 0 {
                hidden_size / num_heads
            } else {
                0
            }
        });
    let tied = raw_config["tie_word_embeddings"]
        .as_bool()
        .or_else(|| config["tie_word_embeddings"].as_bool())
        .unwrap_or(false);

    let mut metadata = vec![
        ("general.architecture".to_string(), MetaValue::Str(arch.clone())),
        (
            "general.name".to_string(),
            MetaValue::Str(
                base_dir
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("swage-export")
                    .to_string(),
            ),
        ),
        (
            "general.file_type".to_string(),
            MetaValue::U32(quant.file_type_id()),
        ),
        (
            "general.alignment".to_string(),
            MetaValue::U32(GGUF_ALIGNMENT as u32),
        ),
        (
            format!("{arch}.context_length"),
            MetaValue::U32(max_pos),
        ),
        (
            format!("{arch}.embedding_length"),
            MetaValue::U32(hidden_size),
        ),
        (
            format!("{arch}.block_count"),
            MetaValue::U32(num_layers),
        ),
        (
            format!("{arch}.feed_forward_length"),
            MetaValue::U32(intermediate_size),
        ),
        (
            format!("{arch}.attention.head_count"),
            MetaValue::U32(num_heads),
        ),
        (
            format!("{arch}.attention.head_count_kv"),
            MetaValue::U32(num_kv_heads),
        ),
        (
            format!("{arch}.attention.key_length"),
            MetaValue::U32(head_dim),
        ),
        (
            format!("{arch}.attention.value_length"),
            MetaValue::U32(head_dim),
        ),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            MetaValue::F32(rms_eps),
        ),
        (
            format!("{arch}.rope.freq_base"),
            MetaValue::F32(rope_theta),
        ),
        (
            "swage.tie_word_embeddings".to_string(),
            MetaValue::Bool(tied),
        ),
    ];

    if let Some(vocab_size) = config["vocab_size"].as_u64() {
        metadata.push((
            format!("{arch}.vocab_size"),
            MetaValue::U32(vocab_size as u32),
        ));
    }
    let rope_dim = if matches!(arch.as_str(), "qwen35" | "qwen35moe") {
        let factor = config["rope_parameters"]["partial_rotary_factor"]
            .as_f64()
            .or_else(|| config["partial_rotary_factor"].as_f64())
            .unwrap_or(0.25);
        ((head_dim as f64) * factor).round() as u32
    } else {
        head_dim
    };
    metadata.push((format!("{arch}.rope.dimension_count"), MetaValue::U32(rope_dim)));
    if matches!(arch.as_str(), "qwen35" | "qwen35moe") {
        let state_size = config["linear_key_head_dim"].as_u64().unwrap_or(128) as u32;
        let group_count = config["linear_num_key_heads"].as_u64().unwrap_or(16) as u32;
        let time_step_rank = config["linear_num_value_heads"].as_u64().unwrap_or(16) as u32;
        let val_head_dim = config["linear_value_head_dim"].as_u64().unwrap_or(128) as u32;
        let inner_size = time_step_rank * val_head_dim;
        let conv_kernel = config["linear_conv_kernel_dim"].as_u64().unwrap_or(4) as u32;
        let interval = config["full_attention_interval"].as_u64().unwrap_or(4) as u32;
        metadata.push((format!("{arch}.ssm.state_size"), MetaValue::U32(state_size)));
        metadata.push((format!("{arch}.ssm.group_count"), MetaValue::U32(group_count)));
        metadata.push((format!("{arch}.ssm.time_step_rank"), MetaValue::U32(time_step_rank)));
        metadata.push((format!("{arch}.ssm.inner_size"), MetaValue::U32(inner_size)));
        metadata.push((format!("{arch}.ssm.conv_kernel"), MetaValue::U32(conv_kernel)));
        metadata.push((format!("{arch}.full_attention_interval"), MetaValue::U32(interval)));
    }
    if let Some(window) = config["sliding_window"].as_u64().filter(|&count| count > 0) {
        metadata.push((
            format!("{arch}.attention.sliding_window"),
            MetaValue::U32(window as u32),
        ));
    }
    if let Some(num_experts) = config["num_experts"].as_u64().filter(|&count| count > 0) {
        metadata.push((
            format!("{arch}.expert_count"),
            MetaValue::U32(num_experts as u32),
        ));
    }
    if let Some(top_k) = config["num_experts_per_tok"].as_u64().filter(|&count| count > 0) {
        metadata.push((
            format!("{arch}.expert_used_count"),
            MetaValue::U32(top_k as u32),
        ));
    }
    if let Some(moe_ff) = config["moe_intermediate_size"].as_u64().filter(|&size_value| size_value > 0) {
        metadata.push((
            format!("{arch}.expert_feed_forward_length"),
            MetaValue::U32(moe_ff as u32),
        ));
    }
    if let Some(shared_ff) = config["shared_expert_intermediate_size"]
        .as_u64()
        .filter(|&size_value| size_value > 0)
    {
        metadata.push((
            format!("{arch}.expert_shared_feed_forward_length"),
            MetaValue::U32(shared_ff as u32),
        ));
    }

    let tok_path = base_dir.join("tokenizer.json");
    if tok_path.is_file() {
        let tok_raw = fs::read_to_string(&tok_path)?;
        let tok_json: Value = serde_json::from_str(&tok_raw)?;
        let vocab_obj = tok_json["model"]["vocab"].as_object();
        let mut max_id = 0usize;
        if let Some(vocab) = vocab_obj {
            for value in vocab.values() {
                if let Some(id) = value.as_u64() {
                    if id as usize > max_id {
                        max_id = id as usize;
                    }
                }
            }
        }
        if let Some(added) = tok_json["added_tokens"].as_array() {
            for item in added {
                if let Some(id) = item["id"].as_u64() {
                    if id as usize > max_id {
                        max_id = id as usize;
                    }
                }
            }
        }
        let target_vocab = config["vocab_size"]
            .as_u64()
            .map(|value| value as usize)
            .unwrap_or(max_id + 1)
            .max(max_id + 1);
        let mut tokens = vec![String::new(); target_vocab];
        let scores = vec![0.0f32; target_vocab];
        let mut token_types = vec![1i32; target_vocab];
        if let Some(vocab) = vocab_obj {
            for (token, id_val) in vocab {
                if let Some(id) = id_val.as_u64() {
                    if (id as usize) < target_vocab {
                        tokens[id as usize] = token.clone();
                    }
                }
            }
        }
        if let Some(added) = tok_json["added_tokens"].as_array() {
            for item in added {
                if let (Some(content), Some(id)) = (item["content"].as_str(), item["id"].as_u64()) {
                    let index = id as usize;
                    if index < target_vocab {
                        tokens[index] = content.to_string();
                        token_types[index] = if item["special"].as_bool().unwrap_or(false) {
                            3
                        } else {
                            4
                        };
                    }
                }
            }
        }
        metadata.push((
            "tokenizer.ggml.model".to_string(),
            MetaValue::Str("gpt2".to_string()),
        ));
        metadata.push((
            "tokenizer.ggml.tokens".to_string(),
            MetaValue::StrArray(tokens),
        ));
        metadata.push((
            "tokenizer.ggml.scores".to_string(),
            MetaValue::F32Array(scores),
        ));
        metadata.push((
            "tokenizer.ggml.token_type".to_string(),
            MetaValue::I32Array(token_types),
        ));
        if let Some(merges) = tok_json["model"]["merges"].as_array() {
            let merge_strings: Vec<String> = merges
                .iter()
                .filter_map(|item| {
                    if let Some(text) = item.as_str() {
                        Some(text.to_string())
                    } else if let Some(pair) = item.as_array() {
                        if pair.len() == 2 {
                            Some(format!(
                                "{} {}",
                                pair[0].as_str().unwrap_or(""),
                                pair[1].as_str().unwrap_or("")
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
                .collect();
            if !merge_strings.is_empty() {
                metadata.push((
                    "tokenizer.ggml.merges".to_string(),
                    MetaValue::StrArray(merge_strings),
                ));
            }
        }
    }

    if let Some(bos_id) = config["bos_token_id"]
        .as_u64()
        .or_else(|| raw_config["bos_token_id"].as_u64())
    {
        metadata.push((
            "tokenizer.ggml.bos_token_id".to_string(),
            MetaValue::U32(bos_id as u32),
        ));
    }
    if let Some(eos_id) = config["eos_token_id"]
        .as_u64()
        .or_else(|| raw_config["eos_token_id"].as_u64())
        .or_else(|| config["eos_token_id"].as_array().and_then(|items| items.first()?.as_u64()))
    {
        metadata.push((
            "tokenizer.ggml.eos_token_id".to_string(),
            MetaValue::U32(eos_id as u32),
        ));
    }
    let tok_cfg_path = base_dir.join("tokenizer_config.json");
    if tok_cfg_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&tok_cfg_path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
                if let Some(template) = parsed["chat_template"].as_str() {
                    metadata.push((
                        "tokenizer.chat_template".to_string(),
                        MetaValue::Str(template.to_string()),
                    ));
                }
            }
        }
    }

    Ok((arch, metadata))
}

fn align_up(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

pub fn run_export_gguf(args: &ExportGgufArgs) -> Result<ExportGgufReport> {
    let started = Instant::now();
    let quant = ExportQuant::parse(&args.quant)?;
    if args.output.exists() && !args.overwrite {
        bail!(
            "Output file already exists: {} (pass --overwrite to replace)",
            args.output.display()
        );
    }
    let (base_dir, _, _) = resolve_model(
        &args.model,
        args.revision.as_deref(),
        args.cache_dir.as_deref(),
        None,
    )?;
    if !base_dir.is_dir() {
        bail!(
            "swage export-gguf expects a HuggingFace safetensors or packed NF4 directory, got {}",
            base_dir.display()
        );
    }

    let raw_config: Value = serde_json::from_str(&fs::read_to_string(base_dir.join("config.json"))?)?;
    let (arch, metadata) = build_metadata(&base_dir, &raw_config, quant)?;
    let text_config = raw_config
        .get("text_config")
        .filter(|value| value.is_object())
        .unwrap_or(&raw_config);
    let head_dim = text_config["head_dim"]
        .as_u64()
        .map(|value| value as usize)
        .unwrap_or_else(|| {
            let hidden = text_config["hidden_size"].as_u64().unwrap_or(0) as usize;
            let heads = text_config["num_attention_heads"].as_u64().unwrap_or(1) as usize;
            if heads > 0 { hidden / heads } else { 0 }
        });

    let adapter_pairs = if let Some(ref adapter_dir) = args.adapter {
        load_adapter_deltas(adapter_dir)?
    } else {
        HashMap::new()
    };

    let quant_cfg_path = base_dir.join(SWAGE_QUANT_CONFIG);
    let is_packed = quant_cfg_path.is_file();
    let shard_files = collect_safetensor_files(&base_dir)?;
    let mut mmaps = Vec::with_capacity(shard_files.len());
    for shard_path in &shard_files {
        let file = File::open(shard_path)?;
        let map = unsafe { Mmap::map(&file)? };
        mmaps.push(map);
    }

    let mut tensor_index: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut scale_index: HashMap<String, (usize, String)> = HashMap::new();
    for (shard_idx, map) in mmaps.iter().enumerate() {
        let st = SafeTensors::deserialize(map)?;
        for name in st.names() {
            if let Some(stem) = name.strip_suffix(".nf4_scales") {
                scale_index.insert(stem.to_string(), (shard_idx, name.to_string()));
            } else if let Some(stem) = name.strip_suffix(".nf4_codes") {
                tensor_index.insert(stem.to_string(), (shard_idx, name.to_string()));
            } else if !name.starts_with("model.visual.") {
                tensor_index.insert(name.to_string(), (shard_idx, name.to_string()));
            }
        }
    }

    struct EncodedTensor {
        gguf_name: String,
        ggml_dims: Vec<u64>,
        ggml_type: u32,
        bytes: Vec<u8>,
        offset: u64,
    }

    let mut encoded_tensors: Vec<EncodedTensor> = Vec::new();
    let mut matched_adapter_keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut next_offset = 0u64;

    for (hf_name, (shard_idx, raw_key)) in tensor_index {
        let Some(gguf_name) = hf_to_gguf_name_for_arch(&arch, &hf_name) else {
            continue;
        };
        let st = SafeTensors::deserialize(&mmaps[shard_idx])?;
        let view = st.tensor(&raw_key)?;

        let (hf_shape, mut values): (Vec<usize>, Vec<f32>) = if is_packed && raw_key.ends_with(".nf4_codes") {
            let (s_idx, ref s_key) = scale_index
                .get(&hf_name)
                .with_context(|| format!("Missing nf4_scales for `{hf_name}`"))?;
            let scale_st = SafeTensors::deserialize(&mmaps[*s_idx])?;
            let scale_view = scale_st.tensor(s_key)?;
            let packed_shape = view.shape();
            let rows = packed_shape[0];
            let cols = packed_shape[1] * 2;
            let bf16_bytes = dequantize_nf4_64_to_bf16(view.data(), scale_view.data())?;
            let f32_vals: Vec<f32> = bf16_bytes
                .chunks_exact(2)
                .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
                .collect();
            (vec![rows, cols], f32_vals)
        } else {
            (
                view.shape().to_vec(),
                tensor_bytes_to_f32(view.data(), view.dtype())?,
            )
        };

        if let Some((rank, out_dim, in_dim, scale, matrix_a, matrix_b)) = adapter_pairs.get(&hf_name) {
            if hf_shape != [*out_dim, *in_dim] {
                bail!(
                    "LoRA adapter shape mismatch for `{hf_name}`: base {:?} vs adapter [{out_dim}, {in_dim}]",
                    hf_shape
                );
            }
            let scale_val = *scale;
            let r_val = *rank;
            let cols_val = *in_dim;
            values
                .par_chunks_exact_mut(cols_val)
                .enumerate()
                .for_each(|(row_idx, row_slice)| {
                    let b_row = &matrix_b[row_idx * r_val..(row_idx + 1) * r_val];
                    for col_idx in 0..cols_val {
                        let mut acc = 0.0f32;
                        for r in 0..r_val {
                            acc += b_row[r] * matrix_a[r * cols_val + col_idx];
                        }
                        row_slice[col_idx] += scale_val * acc;
                    }
                });
            matched_adapter_keys.insert(hf_name.clone());
        } else if let Some(prefix) = hf_name.strip_suffix(".self_attn.qkv_proj.weight") {
            let q_key = format!("{prefix}.self_attn.q_proj.weight");
            let k_key = format!("{prefix}.self_attn.k_proj.weight");
            let v_key = format!("{prefix}.self_attn.v_proj.weight");
            let parts: [Option<&(usize, usize, usize, f32, Vec<f32>, Vec<f32>)>; 3] = [
                adapter_pairs.get(&q_key),
                adapter_pairs.get(&k_key),
                adapter_pairs.get(&v_key),
            ];
            if parts.iter().any(Option::is_some) {
                let hidden = hf_shape.get(1).copied().unwrap_or(0);
                let total_rows = hf_shape.first().copied().unwrap_or(0);
                let num_heads = text_config["num_attention_heads"].as_u64().unwrap_or(0) as usize;
                let num_kv_heads = text_config["num_key_value_heads"]
                    .as_u64()
                    .unwrap_or(num_heads as u64) as usize;
                let q_dim = num_heads * head_dim;
                let kv_dim = num_kv_heads * head_dim;
                if q_dim + 2 * kv_dim != total_rows {
                    bail!("Fused qkv_proj rows ({total_rows}) != q_dim ({q_dim}) + 2*kv_dim ({kv_dim})");
                }
                let mut row_cursor = 0usize;
                for ((part_key, maybe_pair), sub_rows) in [
                    (&q_key, parts[0]),
                    (&k_key, parts[1]),
                    (&v_key, parts[2]),
                ]
                .into_iter()
                .zip([q_dim, kv_dim, kv_dim])
                {
                    if let Some((rank, out_dim, in_dim, scale, matrix_a, matrix_b)) = maybe_pair {
                        if *in_dim != hidden || *out_dim != sub_rows {
                            bail!("Fused QKV LoRA shape mismatch for `{part_key}` in `{hf_name}`");
                        }
                        let cols_val = *in_dim;
                        let r_val = *rank;
                        let scale_val = *scale;
                        let dst_start = row_cursor * cols_val;
                        let dst_end = dst_start + sub_rows * cols_val;
                        values[dst_start..dst_end]
                            .par_chunks_exact_mut(cols_val)
                            .enumerate()
                            .for_each(|(row_idx, row_slice)| {
                                let b_row = &matrix_b[row_idx * r_val..(row_idx + 1) * r_val];
                                for col_idx in 0..cols_val {
                                    let mut acc = 0.0f32;
                                    for r in 0..r_val {
                                        acc += b_row[r] * matrix_a[r * cols_val + col_idx];
                                    }
                                    row_slice[col_idx] += scale_val * acc;
                                }
                            });
                        matched_adapter_keys.insert(part_key.clone());
                    }
                    row_cursor += sub_rows;
                }
            }
        } else if let Some(prefix) = hf_name.strip_suffix(".mlp.gate_up_proj.weight") {
            let gate_key = format!("{prefix}.mlp.gate_proj.weight");
            let up_key = format!("{prefix}.mlp.up_proj.weight");
            let parts: [Option<&(usize, usize, usize, f32, Vec<f32>, Vec<f32>)>; 2] = [
                adapter_pairs.get(&gate_key),
                adapter_pairs.get(&up_key),
            ];
            if parts.iter().any(Option::is_some) {
                let half = values.len() / 2;
                let half_rows = hf_shape.first().copied().unwrap_or(0) / 2;
                let hidden = hf_shape.get(1).copied().unwrap_or(0);
                for ((part_key, maybe_pair), offset) in [
                    (&gate_key, parts[0]),
                    (&up_key, parts[1]),
                ]
                .into_iter()
                .zip([0usize, half])
                {
                    if let Some((rank, out_dim, in_dim, scale, matrix_a, matrix_b)) = maybe_pair {
                        if *in_dim != hidden || *out_dim != half_rows {
                            bail!("Fused gate_up LoRA shape mismatch for `{part_key}` in `{hf_name}`");
                        }
                        let cols_val = *in_dim;
                        let r_val = *rank;
                        let scale_val = *scale;
                        values[offset..offset + half]
                            .par_chunks_exact_mut(cols_val)
                            .enumerate()
                            .for_each(|(row_idx, row_slice)| {
                                let b_row = &matrix_b[row_idx * r_val..(row_idx + 1) * r_val];
                                for col_idx in 0..cols_val {
                                    let mut acc = 0.0f32;
                                    for r in 0..r_val {
                                        acc += b_row[r] * matrix_a[r * cols_val + col_idx];
                                    }
                                    row_slice[col_idx] += scale_val * acc;
                                }
                            });
                        matched_adapter_keys.insert(part_key.clone());
                    }
                }
            }
        }

        if matches!(arch.as_str(), "llama" | "mistral3")
            && hf_shape.len() == 2
            && (hf_name.ends_with(".self_attn.q_proj.weight")
                || hf_name.ends_with(".self_attn.k_proj.weight"))
        {
            values = permute_rope_rows_f32(&values, hf_shape[0], hf_shape[1], head_dim);
        }
        if matches!(arch.as_str(), "qwen35" | "qwen35moe") {
            let is_zero_centered_norm = hf_name == "model.language_model.norm.weight"
                || hf_name == "model.norm.weight"
                || hf_name.ends_with(".input_layernorm.weight")
                || hf_name.ends_with(".post_attention_layernorm.weight")
                || hf_name.ends_with(".self_attn.q_norm.weight")
                || hf_name.ends_with(".self_attn.k_norm.weight");
            if is_zero_centered_norm {
                for element in &mut values {
                    *element += 1.0;
                }
            } else if hf_name.ends_with(".linear_attn.A_log") {
                for element in &mut values {
                    *element = -element.exp();
                }
            }
        }

        let ggml_type = select_tensor_type(&hf_name, &hf_shape, quant);
        let bytes = match ggml_type {
            GGML_TYPE_F32 => quantize_f32(&values),
            GGML_TYPE_F16 => quantize_f16(&values),
            GGML_TYPE_Q8_0 => quantize_q8_0(&values)?,
            GGML_TYPE_Q4_K => quantize_q4_k(&values)?,
            GGML_TYPE_Q6_K => quantize_q6_k(&values)?,
            other => bail!("Unexpected GGML export type {other}"),
        };
        let ggml_dims: Vec<u64> = hf_shape.iter().rev().map(|&dim| dim as u64).collect();
        let aligned = align_up(next_offset, GGUF_ALIGNMENT);
        next_offset = aligned + bytes.len() as u64;
        encoded_tensors.push(EncodedTensor {
            gguf_name,
            ggml_dims,
            ggml_type,
            bytes,
            offset: aligned,
        });
    }

    if !adapter_pairs.is_empty() && matched_adapter_keys.len() < adapter_pairs.len() {
        let unmatched: Vec<&str> = adapter_pairs
            .keys()
            .filter(|key| !matched_adapter_keys.contains(*key))
            .take(5)
            .map(String::as_str)
            .collect();
        bail!(
            "LoRA adapter had {} unmatched tensor(s) during GGUF export (e.g. {})",
            adapter_pairs.len() - matched_adapter_keys.len(),
            unmatched.join(", ")
        );
    }
    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let out_file = File::create(&args.output)?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
    writer.write_all(GGUF_MAGIC)?;
    writer.write_all(&GGUF_VERSION.to_le_bytes())?;
    writer.write_all(&(encoded_tensors.len() as u64).to_le_bytes())?;
    writer.write_all(&(metadata.len() as u64).to_le_bytes())?;
    for (key, value) in &metadata {
        write_meta_kv(&mut writer, key, value)?;
    }
    for tensor in &encoded_tensors {
        write_gguf_string(&mut writer, &tensor.gguf_name)?;
        writer.write_all(&(tensor.ggml_dims.len() as u32).to_le_bytes())?;
        for &dim in &tensor.ggml_dims {
            writer.write_all(&dim.to_le_bytes())?;
        }
        writer.write_all(&tensor.ggml_type.to_le_bytes())?;
        writer.write_all(&tensor.offset.to_le_bytes())?;
    }
    let header_pos = writer.stream_position()?;
    let data_start = align_up(header_pos, GGUF_ALIGNMENT);
    let pad_bytes = (data_start - header_pos) as usize;
    if pad_bytes > 0 {
        writer.write_all(&vec![0u8; pad_bytes])?;
    }
    let mut written_rel = 0u64;
    for tensor in &encoded_tensors {
        let gap = (tensor.offset - written_rel) as usize;
        if gap > 0 {
            writer.write_all(&vec![0u8; gap])?;
            written_rel += gap as u64;
        }
        writer.write_all(&tensor.bytes)?;
        written_rel += tensor.bytes.len() as u64;
    }
    writer.flush()?;
    let total_bytes = data_start + written_rel;

    Ok(ExportGgufReport {
        ok: true,
        model: args.model.clone(),
        output: args.output.display().to_string(),
        quant: quant.name().to_string(),
        architecture: arch,
        tensors: encoded_tensors.len(),
        bytes: total_bytes,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::dequantize_bytes_to_f32;

    #[test]
    fn ggml_quant_roundtrip_q8_0_q4_k_q6_k() -> Result<()> {
        let count = 512usize;
        let source: Vec<f32> = (0..count)
            .map(|index| ((index as f32 * 0.173).sin() * 1.5) + ((index as f32 * 0.031).cos() * 0.4))
            .collect();

        let q8 = quantize_q8_0(&source)?;
        let q8_dec = dequantize_bytes_to_f32(&q8, count, GGML_TYPE_Q8_0)?;
        let q8_err = source
            .iter()
            .zip(&q8_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(q8_err < 0.03, "Q8_0 max error too high: {q8_err}");

        let q6 = quantize_q6_k(&source)?;
        let q6_dec = dequantize_bytes_to_f32(&q6, count, GGML_TYPE_Q6_K)?;
        let q6_err = source
            .iter()
            .zip(&q6_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(q6_err < 0.09, "Q6_K max error too high: {q6_err}");

        let q4 = quantize_q4_k(&source)?;
        let q4_dec = dequantize_bytes_to_f32(&q4, count, GGML_TYPE_Q4_K)?;
        let q4_err = source
            .iter()
            .zip(&q4_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(q4_err < 0.35, "Q4_K max error too high: {q4_err}");

        let f16_bytes = quantize_f16(&source);
        let f16_dec = dequantize_bytes_to_f32(&f16_bytes, count, GGML_TYPE_F16)?;
        let f16_err = source
            .iter()
            .zip(&f16_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(f16_err < 2e-3, "F16 max error too high: {f16_err}");
        Ok(())
    }

    #[test]
    fn ggml_cuda_gemv_q8_0_q4_k_q6_k_parity() -> Result<()> {
        use crate::ffi::{check_status, NativeLib};
        use crate::gguf::dequantize_bytes_to_f32;

        let library = NativeLib::load(None)?;
        let check_fn = library
            .swage_ggml_gemv_check
            .context("Rebuild native library for swage_ggml_gemv_check")?;
        let rows = 32usize;
        let cols = 512usize;
        let matrix: Vec<f32> = (0..rows * cols)
            .map(|index| ((index as f32 * 0.073).sin() * 0.8) + ((index as f32 * 0.019).cos() * 0.25))
            .collect();
        let input: Vec<f32> = (0..cols)
            .map(|index| ((index as f32 * 0.11).cos() * 0.6) - ((index as f32 * 0.05).sin() * 0.3))
            .collect();

        let mut mxfp4_encoded = Vec::with_capacity((rows * cols / 32) * 17);
        for block_index in 0..(rows * cols / 32) {
            let exponent = (126u8).wrapping_add((block_index % 4) as u8);
            mxfp4_encoded.push(exponent);
            for pair in 0..16 {
                let low_nib = ((block_index + pair) & 0x0F) as u8;
                let high_nib = ((block_index * 3 + pair * 5) & 0x0F) as u8;
                mxfp4_encoded.push((high_nib << 4) | low_nib);
            }
        }
        for (ggml_type, encoded) in [
            (GGML_TYPE_Q8_0, quantize_q8_0(&matrix)?),
            (GGML_TYPE_Q4_K, quantize_q4_k(&matrix)?),
            (GGML_TYPE_Q6_K, quantize_q6_k(&matrix)?),
            (crate::gguf::GGML_TYPE_MXFP4, mxfp4_encoded),
        ] {
            let dequantized = dequantize_bytes_to_f32(&encoded, rows * cols, ggml_type)?;
            let mut cpu_out = vec![0.0f32; rows];
            for row in 0..rows {
                let mut acc = 0.0f32;
                let row_slice = &dequantized[row * cols..(row + 1) * cols];
                for col in 0..cols {
                    acc += row_slice[col] * input[col];
                }
                cpu_out[row] = acc;
            }
            let mut gpu_out = vec![0.0f32; rows];
            unsafe {
                check_status(check_fn(
                    ggml_type as i32,
                    encoded.as_ptr() as *const std::ffi::c_void,
                    encoded.len(),
                    input.as_ptr(),
                    gpu_out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                ))?;
            }
            let max_diff = cpu_out
                .iter()
                .zip(&gpu_out)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "GGML CUDA GEMV type={ggml_type} max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn export_gguf_roundtrip_f16_q8_0_q4_k_m() -> Result<()> {
        use crate::config::parse_config;
        use crate::decoder::{Decoder, DecoderOptions};
        use crate::gguf::GgufFile;
        use safetensors::tensor::{serialize, TensorView};
        use serde_json::json;

        let root = std::env::temp_dir().join(format!("swage_export_gguf_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let hf_dir = root.join("hf");
        fs::create_dir_all(&hf_dir)?;

        let hidden = 256usize;
        let intermediate = 256usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = hidden / heads;
        let vocab = 64usize;

        let config_json = json!({
            "model_type": "qwen2",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "intermediate_size": intermediate,
            "num_hidden_layers": 1,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0
        });
        fs::write(hf_dir.join("config.json"), serde_json::to_string_pretty(&config_json)?)?;

        let mut token_vocab = serde_json::Map::new();
        for index in 0..vocab {
            token_vocab.insert(format!("t{index}"), json!(index));
        }
        let tokenizer_json = json!({
            "version": "1.0",
            "model": { "type": "BPE", "vocab": token_vocab, "merges": [] },
            "added_tokens": []
        });
        fs::write(hf_dir.join("tokenizer.json"), serde_json::to_string(&tokenizer_json)?)?;

        let fill_f32 = |len: usize, seed: f32, scale: f32| -> Vec<u8> {
            let mut raw = Vec::with_capacity(len * 4);
            for index in 0..len {
                let value = (((index as f32 + seed) * 0.137).sin()) * scale;
                raw.extend_from_slice(&value.to_le_bytes());
            }
            raw
        };
        let fill_ones = |len: usize| -> Vec<u8> {
            let mut raw = Vec::with_capacity(len * 4);
            for _ in 0..len {
                raw.extend_from_slice(&1.0f32.to_le_bytes());
            }
            raw
        };
        let mut embed_bytes = fill_f32(vocab * hidden, 1.0, 0.08);
        // Token 3 is not in prompt [1, 4, 7, 12, 19], so copying 1.5x row 7 gives an exact
        // ~0.88 logit margin over row 7 without changing the forward hidden state.
        for col in 0..hidden {
            let src_offset = (7 * hidden + col) * 4;
            let dst_offset = (3 * hidden + col) * 4;
            let element_value = f32::from_le_bytes(
                embed_bytes[src_offset..src_offset + 4].try_into().unwrap(),
            );
            embed_bytes[dst_offset..dst_offset + 4]
                .copy_from_slice(&(element_value * 1.5f32).to_le_bytes());
        }
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            ("model.embed_tokens.weight".into(), vec![vocab, hidden], embed_bytes),
            ("model.norm.weight".into(), vec![hidden], fill_ones(hidden)),
            ("model.layers.0.input_layernorm.weight".into(), vec![hidden], fill_ones(hidden)),
            ("model.layers.0.post_attention_layernorm.weight".into(), vec![hidden], fill_ones(hidden)),
            ("model.layers.0.self_attn.q_proj.weight".into(), vec![heads * head_dim, hidden], fill_f32(hidden * hidden, 2.0, 0.05)),
            ("model.layers.0.self_attn.q_proj.bias".into(), vec![heads * head_dim], fill_f32(hidden, 3.0, 0.01)),
            ("model.layers.0.self_attn.k_proj.weight".into(), vec![kv_heads * head_dim, hidden], fill_f32(kv_heads * head_dim * hidden, 4.0, 0.05)),
            ("model.layers.0.self_attn.k_proj.bias".into(), vec![kv_heads * head_dim], fill_f32(kv_heads * head_dim, 5.0, 0.01)),
            ("model.layers.0.self_attn.v_proj.weight".into(), vec![kv_heads * head_dim, hidden], fill_f32(kv_heads * head_dim * hidden, 6.0, 0.05)),
            ("model.layers.0.self_attn.v_proj.bias".into(), vec![kv_heads * head_dim], fill_f32(kv_heads * head_dim, 7.0, 0.01)),
            ("model.layers.0.self_attn.o_proj.weight".into(), vec![hidden, hidden], fill_f32(hidden * hidden, 8.0, 0.05)),
            ("model.layers.0.mlp.gate_proj.weight".into(), vec![intermediate, hidden], fill_f32(intermediate * hidden, 9.0, 0.05)),
            ("model.layers.0.mlp.up_proj.weight".into(), vec![intermediate, hidden], fill_f32(intermediate * hidden, 10.0, 0.05)),
            ("model.layers.0.mlp.down_proj.weight".into(), vec![hidden, intermediate], fill_f32(hidden * intermediate, 11.0, 0.05)),
        ];
        owned.sort_by(|left, right| left.0.cmp(&right.0));
        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape, data)| {
                (
                    name.as_str(),
                    TensorView::new(Dtype::F32, shape.clone(), data).unwrap(),
                )
            })
            .collect();
        fs::write(hf_dir.join("model.safetensors"), serialize(views, &None)?)?;

        let parsed_hf = parse_config(config_json)?;
        let prompt = [1i32, 4, 7, 12, 19];
        let hf_decoder = Decoder::new(
            &parsed_hf,
            1,
            32,
            DecoderOptions {
                base: Some(&hf_dir),
                bf16: true,
                flash: false,
                nf4: false,
                graph: false,
                backend: "native",
                ..Default::default()
            },
            None,
        )?;
        let hf_logits = hf_decoder.prefill(&prompt)?;
        let hf_argmax = hf_logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .unwrap();

        for quant in ["f16", "q8_0", "q4_k_m"] {
            let out_gguf = root.join(format!("model-{quant}.gguf"));
            let report = run_export_gguf(&ExportGgufArgs {
                model: hf_dir.display().to_string(),
                output: out_gguf.clone(),
                quant: quant.to_string(),
                adapter: None,
                revision: None,
                cache_dir: None,
                overwrite: true,
            })?;
            assert!(report.ok && report.tensors == 14 && report.bytes > 0);
            let reopened = GgufFile::open(&out_gguf)?;
            assert_eq!(reopened.architecture()?, "qwen2");
            let gguf_cfg = parse_config(crate::gguf::read_config_value(&out_gguf)?)?;
            let gguf_decoder = Decoder::new(
                &gguf_cfg,
                1,
                32,
                DecoderOptions {
                    base: Some(&out_gguf),
                    bf16: true,
                    flash: false,
                    nf4: false,
                    graph: false,
                    backend: "native",
                    ..Default::default()
                },
                None,
            )?;
            let gguf_logits = gguf_decoder.prefill(&prompt)?;
            assert!(gguf_logits.iter().all(|value| value.is_finite()));
            let gguf_argmax = gguf_logits
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map(|(index, _)| index)
                .unwrap();
            let max_diff = hf_logits
                .iter()
                .zip(&gguf_logits)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            let mut dot = 0.0f64;
            let mut norm_hf = 0.0f64;
            let mut norm_gguf = 0.0f64;
            for (&left, &right) in hf_logits.iter().zip(&gguf_logits) {
                let left64 = left as f64;
                let right64 = right as f64;
                dot += left64 * right64;
                norm_hf += left64 * left64;
                norm_gguf += right64 * right64;
            }
            let cosine = dot / ((norm_hf.sqrt() * norm_gguf.sqrt()).max(1e-12));
            let (max_allowed_diff, min_cosine) = match quant {
                "f16" => (0.05f32, 0.999f64),
                "q8_0" => (0.12f32, 0.995f64),
                "q4_k_m" => (0.45f32, 0.96f64),
                other => panic!("Unexpected quant {other}"),
            };
            assert_eq!(
                hf_argmax, gguf_argmax,
                "export-gguf quant={quant} argmax mismatch: hf={hf_argmax} ({:.5}) gguf={gguf_argmax} ({:.5}) max_diff={max_diff:.5} cosine={cosine:.6}",
                hf_logits[hf_argmax], gguf_logits[gguf_argmax]
            );
            assert!(
                max_diff < max_allowed_diff,
                "export-gguf quant={quant} max_diff={max_diff:.5} >= {max_allowed_diff}"
            );
            assert!(
                cosine > min_cosine,
                "export-gguf quant={quant} cosine={cosine:.6} <= {min_cosine}"
            );
        }
        let _ = fs::remove_dir_all(&root);
        Ok(())
    }
}
