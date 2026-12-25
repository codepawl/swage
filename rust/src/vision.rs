//! Multimodal vision encoder (`mmproj` GGUF + SigLIP / Qwen3-VL ViT towers + GPU SGEMM).

use std::path::Path;

use anyhow::{bail, Context, Result};
use image::imageops::FilterType;

use crate::ffi::NativeLib;
use crate::gguf::GgufFile;

/// Minimal base64 decoder for `data:image/png;base64,...` / `data:image/jpeg;base64,...` URIs.
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let cleaned: Vec<u8> = input
        .bytes()
        .filter(|byte| !byte.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    let decode_char = |byte: u8| -> Result<u8> {
        match byte {
            b'A'..=b'Z' => Ok(byte - b'A'),
            b'a'..=b'z' => Ok(byte - b'a' + 26),
            b'0'..=b'9' => Ok(byte - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            other => bail!("Invalid base64 character `{}`", other as char),
        }
    };
    let mut output = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.chunks(4) {
        if chunk.len() < 4 {
            bail!("Truncated base64 input");
        }
        let c0 = decode_char(chunk[0])?;
        let c1 = decode_char(chunk[1])?;
        output.push((c0 << 2) | (c1 >> 4));
        if chunk[2] != b'=' {
            let c2 = decode_char(chunk[2])?;
            output.push(((c1 & 0x0F) << 4) | (c2 >> 2));
            if chunk[3] != b'=' {
                let c3 = decode_char(chunk[3])?;
                output.push(((c2 & 0x03) << 6) | c3);
            }
        }
    }
    Ok(output)
}

/// Decodes a `data:image/...;base64,...` URI, HTTP URL, or local file path into RGB bytes.
pub fn decode_image_source(source: &str) -> Result<image::RgbImage> {
    let raw_bytes = if let Some(rest) = source.strip_prefix("data:") {
        let (_, encoded) = rest
            .split_once(";base64,")
            .context("Expected base64 data URI for image_url")?;
        decode_base64(encoded)?
    } else if source.starts_with("http://") || source.starts_with("https://") {
        let response = ureq::get(source)
            .timeout(std::time::Duration::from_secs(10))
            .call()
            .with_context(|| format!("Failed to fetch image URL `{source}`"))?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut response.into_reader(), &mut bytes)?;
        bytes
    } else {
        std::fs::read(source).with_context(|| format!("Failed to read image `{source}`"))?
    };
    let decoded = image::load_from_memory(&raw_bytes)
        .context("Failed to decode image bytes (supported: PNG, JPEG)")?;
    Ok(decoded.to_rgb8())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionTowerKind {
    SimpleMlp,
    Siglip,
    Qwen3Vl,
}

#[derive(Debug, Clone)]
pub struct VisionBlockWeights {
    pub ln1_weight: Vec<f32>,
    pub ln1_bias: Option<Vec<f32>>,
    pub q_weight: Vec<f32>,
    pub q_bias: Option<Vec<f32>>,
    pub k_weight: Vec<f32>,
    pub k_bias: Option<Vec<f32>>,
    pub v_weight: Vec<f32>,
    pub v_bias: Option<Vec<f32>>,
    pub o_weight: Vec<f32>,
    pub o_bias: Option<Vec<f32>>,
    pub ln2_weight: Vec<f32>,
    pub ln2_bias: Option<Vec<f32>>,
    pub up_weight: Vec<f32>,
    pub up_bias: Option<Vec<f32>>,
    pub down_weight: Vec<f32>,
    pub down_bias: Option<Vec<f32>>,
    pub ffn_dim: usize,
}

#[derive(Debug, Clone)]
pub struct VisionProjector {
    pub kind: VisionTowerKind,
    pub image_size: usize,
    pub patch_size: usize,
    pub vision_dim: usize,
    pub vision_heads: usize,
    pub llm_dim: usize,
    pub spatial_merge: usize,
    pub patch_weight: Vec<f32>,
    pub patch_bias: Option<Vec<f32>>,
    pub pos_embed: Option<Vec<f32>>,
    pub blocks: Vec<VisionBlockWeights>,
    pub post_ln_weight: Option<Vec<f32>>,
    pub post_ln_bias: Option<Vec<f32>>,
    pub mm_w0: Vec<f32>,
    pub mm_b0: Option<Vec<f32>>,
    pub proj_in_dim: usize,
    pub proj_mid: usize,
    pub mm_w2: Option<Vec<f32>>,
    pub mm_b2: Option<Vec<f32>>,
}

fn linear_nt(
    input: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    native_lib: Option<&NativeLib>,
) -> Vec<f32> {
    let mut output = vec![0.0f32; rows * out_dim];
    let used_gpu = if rows * out_dim * in_dim >= 16_384 {
        if let Some(lib) = native_lib {
            if let Some(sgemm_fn) = lib.swage_sgemm_nt {
                let err_ptr = unsafe {
                    sgemm_fn(
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        input.as_ptr(),
                        weight.as_ptr(),
                        output.as_mut_ptr(),
                    )
                };
                err_ptr.is_null()
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    if !used_gpu {
        for row_idx in 0..rows {
            let input_row = &input[row_idx * in_dim..(row_idx + 1) * in_dim];
            let output_row = &mut output[row_idx * out_dim..(row_idx + 1) * out_dim];
            for out_idx in 0..out_dim {
                let weight_row = &weight[out_idx * in_dim..(out_idx + 1) * in_dim];
                let mut acc = 0.0f32;
                for col_idx in 0..in_dim {
                    acc += input_row[col_idx] * weight_row[col_idx];
                }
                output_row[out_idx] = acc;
            }
        }
    }
    if let Some(bias_slice) = bias {
        for row_idx in 0..rows {
            let output_row = &mut output[row_idx * out_dim..(row_idx + 1) * out_dim];
            for out_idx in 0..out_dim {
                output_row[out_idx] += bias_slice[out_idx];
            }
        }
    }
    output
}

fn layer_norm(input: &[f32], rows: usize, dim: usize, weight: &[f32], bias: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut output = vec![0.0f32; rows * dim];
    for row_idx in 0..rows {
        let src = &input[row_idx * dim..(row_idx + 1) * dim];
        let dst = &mut output[row_idx * dim..(row_idx + 1) * dim];
        let mean = src.iter().sum::<f32>() / (dim as f32);
        let var = src.iter().map(|value| (value - mean) * (value - mean)).sum::<f32>() / (dim as f32);
        let inv_std = 1.0f32 / (var + eps).sqrt();
        for col_idx in 0..dim {
            let normed = (src[col_idx] - mean) * inv_std * weight[col_idx];
            dst[col_idx] = normed + bias.map(|slice| slice[col_idx]).unwrap_or(0.0);
        }
    }
    output
}

fn rms_norm(input: &[f32], rows: usize, dim: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    let mut output = vec![0.0f32; rows * dim];
    for row_idx in 0..rows {
        let src = &input[row_idx * dim..(row_idx + 1) * dim];
        let dst = &mut output[row_idx * dim..(row_idx + 1) * dim];
        let sq_mean = src.iter().map(|value| value * value).sum::<f32>() / (dim as f32);
        let inv_rms = 1.0f32 / (sq_mean + eps).sqrt();
        for col_idx in 0..dim {
            dst[col_idx] = src[col_idx] * inv_rms * weight[col_idx];
        }
    }
    output
}

fn gelu_tanh(value: f32) -> f32 {
    let inner = 0.7978845608f32 * (value + 0.044715f32 * value * value * value);
    0.5f32 * value * (1.0f32 + inner.tanh())
}

/// Applies 2D vision RoPE (`grid_x`, `grid_y`) to Q or K tensor `[tokens, dim]`.
fn apply_2d_vision_rope(tensor: &mut [f32], grid: usize, heads: usize, head_dim: usize) {
    let dim = heads * head_dim;
    let quarter = head_dim / 4;
    if quarter == 0 {
        return;
    }
    let theta = 10000.0f32;
    for py in 0..grid {
        for px in 0..grid {
            let token_idx = py * grid + px;
            if (token_idx + 1) * dim > tensor.len() {
                continue;
            }
            for head_idx in 0..heads {
                let base = token_idx * dim + head_idx * head_dim;
                for pair_idx in 0..quarter {
                    let freq = 1.0f32 / theta.powf((2 * pair_idx) as f32 / (2 * quarter) as f32);
                    let ang_x = (px as f32) * freq;
                    let (sin_x, cos_x) = ang_x.sin_cos();
                    let x0 = tensor[base + pair_idx];
                    let x1 = tensor[base + pair_idx + quarter];
                    tensor[base + pair_idx] = x0 * cos_x - x1 * sin_x;
                    tensor[base + pair_idx + quarter] = x0 * sin_x + x1 * cos_x;

                    let ang_y = (py as f32) * freq;
                    let (sin_y, cos_y) = ang_y.sin_cos();
                    let y0 = tensor[base + 2 * quarter + pair_idx];
                    let y1 = tensor[base + 3 * quarter + pair_idx];
                    tensor[base + 2 * quarter + pair_idx] = y0 * cos_y - y1 * sin_y;
                    tensor[base + 3 * quarter + pair_idx] = y0 * sin_y + y1 * cos_y;
                }
            }
        }
    }
}

/// Runs non-causal multi-head self-attention for vision tokens `[tokens, dim]`.
fn vision_mha(query: &[f32], key: &[f32], value: &[f32], tokens: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let dim = heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; tokens * dim];
    let mut scores = vec![0.0f32; tokens];
    for head_idx in 0..heads {
        let head_off = head_idx * head_dim;
        for q_row in 0..tokens {
            let q_slice = &query[q_row * dim + head_off..q_row * dim + head_off + head_dim];
            let mut max_score = f32::NEG_INFINITY;
            for k_row in 0..tokens {
                let k_slice = &key[k_row * dim + head_off..k_row * dim + head_off + head_dim];
                let mut dot = 0.0f32;
                for col_idx in 0..head_dim {
                    dot += q_slice[col_idx] * k_slice[col_idx];
                }
                let scaled = dot * scale;
                scores[k_row] = scaled;
                if scaled > max_score {
                    max_score = scaled;
                }
            }
            let mut denom = 0.0f32;
            for score in &mut scores {
                *score = (*score - max_score).exp();
                denom += *score;
            }
            let inv_denom = 1.0f32 / denom.max(1e-12);
            let out_slice = &mut output[q_row * dim + head_off..q_row * dim + head_off + head_dim];
            for k_row in 0..tokens {
                let prob = scores[k_row] * inv_denom;
                let v_slice = &value[k_row * dim + head_off..k_row * dim + head_off + head_dim];
                for col_idx in 0..head_dim {
                    out_slice[col_idx] += prob * v_slice[col_idx];
                }
            }
        }
    }
    output
}

/// 2x2 spatial patch merger: flattens `[grid*grid, dim]` into `[(grid/2)*(grid/2), 4*dim]`.
fn merge_patches_2x2(hidden: &[f32], grid: usize, dim: usize) -> (Vec<f32>, usize) {
    if grid < 2 || grid % 2 != 0 {
        return (hidden.to_vec(), grid * grid);
    }
    let out_grid = grid / 2;
    let mut merged = Vec::with_capacity(out_grid * out_grid * dim * 4);
    for my in 0..out_grid {
        for mx in 0..out_grid {
            for dy in 0..2 {
                for dx in 0..2 {
                    let patch_idx = (my * 2 + dy) * grid + (mx * 2 + dx);
                    merged.extend_from_slice(&hidden[patch_idx * dim..(patch_idx + 1) * dim]);
                }
            }
        }
    }
    (merged, out_grid * out_grid)
}

impl VisionProjector {
    fn load_optional(file: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
        match file.tensors.get(name) {
            Some(info) => Ok(Some(file.dequantize_to_f32(info)?)),
            None => Ok(None),
        }
    }

    pub fn load_mmproj_gguf(path: &Path, expected_llm_dim: usize) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let projector_type = file
            .get_meta_str("clip.projector_type")
            .unwrap_or("mlp")
            .to_ascii_lowercase();
        let kind = if projector_type.contains("qwen") && projector_type.contains("vl") {
            VisionTowerKind::Qwen3Vl
        } else if projector_type.contains("gemma") || projector_type.contains("siglip") {
            VisionTowerKind::Siglip
        } else {
            VisionTowerKind::SimpleMlp
        };
        let image_size = file.get_meta_usize("clip.vision.image_size").unwrap_or(224);
        let patch_size = file.get_meta_usize("clip.vision.patch_size").unwrap_or(14);
        let vision_heads = file
            .get_meta_usize("clip.vision.attention.head_count")
            .unwrap_or(1)
            .max(1);
        let block_count = file.get_meta_usize("clip.vision.block_count").unwrap_or(0);
        let patch_info = file
            .tensors
            .get("v.patch_embd.weight")
            .context("mmproj GGUF missing `v.patch_embd.weight`")?;
        let patch_weight = file.dequantize_to_f32(patch_info)?;
        let patch_elems = 3 * patch_size * patch_size;
        if patch_elems == 0 || patch_weight.len() % patch_elems != 0 {
            bail!("Invalid v.patch_embd.weight shape for patch_size={patch_size}");
        }
        let vision_dim = patch_weight.len() / patch_elems;
        let patch_bias = Self::load_optional(&file, "v.patch_embd.bias")?;
        let pos_embed = Self::load_optional(&file, "v.position_embd.weight")?;

        let mut blocks = Vec::new();
        for layer_idx in 0..block_count {
            let prefix = format!("v.blk.{layer_idx}.");
            let Some(ln1_info) = file.tensors.get(&format!("{prefix}ln1.weight")) else {
                break;
            };
            let ln1_weight = file.dequantize_to_f32(ln1_info)?;
            let ln1_bias = Self::load_optional(&file, &format!("{prefix}ln1.bias"))?;
            let q_weight = file.dequantize_to_f32(
                file.tensors
                    .get(&format!("{prefix}attn_q.weight"))
                    .with_context(|| format!("mmproj missing `{prefix}attn_q.weight`"))?,
            )?;
            let k_weight = file.dequantize_to_f32(
                file.tensors
                    .get(&format!("{prefix}attn_k.weight"))
                    .with_context(|| format!("mmproj missing `{prefix}attn_k.weight`"))?,
            )?;
            let v_weight = file.dequantize_to_f32(
                file.tensors
                    .get(&format!("{prefix}attn_v.weight"))
                    .with_context(|| format!("mmproj missing `{prefix}attn_v.weight`"))?,
            )?;
            let o_weight = file.dequantize_to_f32(
                file.tensors
                    .get(&format!("{prefix}attn_out.weight"))
                    .with_context(|| format!("mmproj missing `{prefix}attn_out.weight`"))?,
            )?;
            let ln2_weight = file.dequantize_to_f32(
                file.tensors
                    .get(&format!("{prefix}ln2.weight"))
                    .with_context(|| format!("mmproj missing `{prefix}ln2.weight`"))?,
            )?;
            let up_weight = file.dequantize_to_f32(
                file.tensors
                    .get(&format!("{prefix}ffn_up.weight"))
                    .with_context(|| format!("mmproj missing `{prefix}ffn_up.weight`"))?,
            )?;
            let down_weight = file.dequantize_to_f32(
                file.tensors
                    .get(&format!("{prefix}ffn_down.weight"))
                    .with_context(|| format!("mmproj missing `{prefix}ffn_down.weight`"))?,
            )?;
            let ffn_dim = up_weight.len() / vision_dim;
            blocks.push(VisionBlockWeights {
                ln1_weight,
                ln1_bias,
                q_weight,
                q_bias: Self::load_optional(&file, &format!("{prefix}attn_q.bias"))?,
                k_weight,
                k_bias: Self::load_optional(&file, &format!("{prefix}attn_k.bias"))?,
                v_weight,
                v_bias: Self::load_optional(&file, &format!("{prefix}attn_v.bias"))?,
                o_weight,
                o_bias: Self::load_optional(&file, &format!("{prefix}attn_out.bias"))?,
                ln2_weight,
                ln2_bias: Self::load_optional(&file, &format!("{prefix}ln2.bias"))?,
                up_weight,
                up_bias: Self::load_optional(&file, &format!("{prefix}ffn_up.bias"))?,
                down_weight,
                down_bias: Self::load_optional(&file, &format!("{prefix}ffn_down.bias"))?,
                ffn_dim,
            });
        }
        let post_ln_weight = Self::load_optional(&file, "v.post_ln.weight")?;
        let post_ln_bias = Self::load_optional(&file, "v.post_ln.bias")?;

        let spatial_merge = if kind == VisionTowerKind::Qwen3Vl {
            2
        } else {
            1
        };
        let mm_w0_info = file
            .tensors
            .get("mm.0.weight")
            .or_else(|| file.tensors.get("mm.model.mlp.0.weight"))
            .context("mmproj GGUF missing projector weight `mm.0.weight`")?;
        let mm_w0 = file.dequantize_to_f32(mm_w0_info)?;
        let expected_proj_in = vision_dim * spatial_merge * spatial_merge;
        let proj_in_dim = if mm_w0.len() % expected_proj_in == 0 {
            expected_proj_in
        } else if mm_w0.len() % vision_dim == 0 {
            vision_dim
        } else {
            bail!("mm.0.weight incompatible with vision_dim={vision_dim}");
        };
        let proj_mid = mm_w0.len() / proj_in_dim;
        let mm_b0 = Self::load_optional(&file, "mm.0.bias")?
            .or(Self::load_optional(&file, "mm.model.mlp.0.bias")?);
        let (mm_w2, mm_b2, llm_dim) = match file
            .tensors
            .get("mm.2.weight")
            .or_else(|| file.tensors.get("mm.model.mlp.2.weight"))
        {
            Some(info) => {
                let w2 = file.dequantize_to_f32(info)?;
                let b2 = Self::load_optional(&file, "mm.2.bias")?
                    .or(Self::load_optional(&file, "mm.model.mlp.2.bias")?);
                if w2.len() % proj_mid != 0 {
                    bail!("mm.2.weight incompatible with proj_mid={proj_mid}");
                }
                (Some(w2), b2, info.hf_shape()[0])
            }
            None => (None, None, proj_mid),
        };
        if llm_dim != expected_llm_dim {
            bail!("mmproj output dim ({llm_dim}) does not match LLM hidden_size ({expected_llm_dim})");
        }
        Ok(Self {
            kind,
            image_size,
            patch_size,
            vision_dim,
            vision_heads,
            llm_dim,
            spatial_merge: if proj_in_dim == vision_dim * 4 { 2 } else { 1 },
            patch_weight,
            patch_bias,
            pos_embed,
            blocks,
            post_ln_weight,
            post_ln_bias,
            mm_w0,
            mm_b0,
            proj_in_dim,
            proj_mid,
            mm_w2,
            mm_b2,
        })
    }

    /// Encodes an RGB image into `[num_out_tokens, llm_dim]` embeddings ready for `prefill_embeds`.
    pub fn encode_rgb(&self, image_rgb: &image::RgbImage) -> Vec<f32> {
        self.encode_rgb_with_backend(image_rgb, None)
    }

    pub fn encode_rgb_with_backend(
        &self,
        image_rgb: &image::RgbImage,
        native_lib: Option<&NativeLib>,
    ) -> Vec<f32> {
        let resized = if image_rgb.width() as usize == self.image_size
            && image_rgb.height() as usize == self.image_size
        {
            image_rgb.clone()
        } else {
            image::imageops::resize(
                image_rgb,
                self.image_size as u32,
                self.image_size as u32,
                FilterType::Triangle,
            )
        };
        let grid = (self.image_size / self.patch_size).max(1);
        let num_patches = grid * grid;
        let patch_dim = 3 * self.patch_size * self.patch_size;
        let mut patches = Vec::with_capacity(num_patches * patch_dim);
        for py in 0..grid {
            for px in 0..grid {
                for channel in 0..3usize {
                    for dy in 0..self.patch_size {
                        for dx in 0..self.patch_size {
                            let pixel = resized.get_pixel(
                                (px * self.patch_size + dx) as u32,
                                (py * self.patch_size + dy) as u32,
                            );
                            patches.push((pixel[channel] as f32 / 255.0 - 0.5) * 2.0);
                        }
                    }
                }
            }
        }
        let mut hidden = linear_nt(
            &patches,
            num_patches,
            patch_dim,
            &self.patch_weight,
            self.vision_dim,
            self.patch_bias.as_deref(),
            native_lib,
        );
        if let Some(ref pos) = self.pos_embed {
            let copy_len = hidden.len().min(pos.len());
            for idx in 0..copy_len {
                hidden[idx] += pos[idx];
            }
        }

        let head_dim = (self.vision_dim / self.vision_heads).max(1);
        for block in &self.blocks {
            let normed1 = if self.kind == VisionTowerKind::Qwen3Vl {
                rms_norm(&hidden, num_patches, self.vision_dim, &block.ln1_weight, 1e-6)
            } else {
                layer_norm(
                    &hidden,
                    num_patches,
                    self.vision_dim,
                    &block.ln1_weight,
                    block.ln1_bias.as_deref(),
                    1e-6,
                )
            };
            let mut query = linear_nt(
                &normed1,
                num_patches,
                self.vision_dim,
                &block.q_weight,
                self.vision_dim,
                block.q_bias.as_deref(),
                native_lib,
            );
            let mut key = linear_nt(
                &normed1,
                num_patches,
                self.vision_dim,
                &block.k_weight,
                self.vision_dim,
                block.k_bias.as_deref(),
                native_lib,
            );
            let value = linear_nt(
                &normed1,
                num_patches,
                self.vision_dim,
                &block.v_weight,
                self.vision_dim,
                block.v_bias.as_deref(),
                native_lib,
            );
            if self.kind == VisionTowerKind::Qwen3Vl {
                apply_2d_vision_rope(&mut query, grid, self.vision_heads, head_dim);
                apply_2d_vision_rope(&mut key, grid, self.vision_heads, head_dim);
            }
            let attn = vision_mha(&query, &key, &value, num_patches, self.vision_heads, head_dim);
            let attn_out = linear_nt(
                &attn,
                num_patches,
                self.vision_dim,
                &block.o_weight,
                self.vision_dim,
                block.o_bias.as_deref(),
                native_lib,
            );
            for idx in 0..hidden.len() {
                hidden[idx] += attn_out[idx];
            }

            let normed2 = if self.kind == VisionTowerKind::Qwen3Vl {
                rms_norm(&hidden, num_patches, self.vision_dim, &block.ln2_weight, 1e-6)
            } else {
                layer_norm(
                    &hidden,
                    num_patches,
                    self.vision_dim,
                    &block.ln2_weight,
                    block.ln2_bias.as_deref(),
                    1e-6,
                )
            };
            let mut ffn = linear_nt(
                &normed2,
                num_patches,
                self.vision_dim,
                &block.up_weight,
                block.ffn_dim,
                block.up_bias.as_deref(),
                native_lib,
            );
            for item in &mut ffn {
                *item = gelu_tanh(*item);
            }
            let ffn_out = linear_nt(
                &ffn,
                num_patches,
                block.ffn_dim,
                &block.down_weight,
                self.vision_dim,
                block.down_bias.as_deref(),
                native_lib,
            );
            for idx in 0..hidden.len() {
                hidden[idx] += ffn_out[idx];
            }
        }

        if let Some(ref post_ln) = self.post_ln_weight {
            hidden = if self.kind == VisionTowerKind::Qwen3Vl {
                rms_norm(&hidden, num_patches, self.vision_dim, post_ln, 1e-6)
            } else {
                layer_norm(
                    &hidden,
                    num_patches,
                    self.vision_dim,
                    post_ln,
                    self.post_ln_bias.as_deref(),
                    1e-6,
                )
            };
        }

        let (proj_input, proj_rows) = if self.spatial_merge == 2 {
            merge_patches_2x2(&hidden, grid, self.vision_dim)
        } else {
            (hidden, num_patches)
        };
        let mut mid = linear_nt(
            &proj_input,
            proj_rows,
            self.proj_in_dim,
            &self.mm_w0,
            self.proj_mid,
            self.mm_b0.as_deref(),
            native_lib,
        );
        if let Some(ref w2) = self.mm_w2 {
            for item in &mut mid {
                *item = gelu_tanh(*item);
            }
            linear_nt(
                &mid,
                proj_rows,
                self.proj_mid,
                w2,
                self.llm_dim,
                self.mm_b2.as_deref(),
                native_lib,
            )
        } else {
            mid
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_synthetic_mmproj(
        path: &Path,
        projector_type: &str,
        image_size: usize,
        patch_size: usize,
        vision_dim: usize,
        vision_heads: usize,
        llm_dim: usize,
        blocks: usize,
        spatial_merge: usize,
    ) -> Result<()> {
        let mut meta_bytes = Vec::new();
        let write_str_val = |buffer: &mut Vec<u8>, text: &str| {
            buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
            buffer.extend_from_slice(text.as_bytes());
        };
        let mut meta_count = 0u64;
        let push_str_kv = |buffer: &mut Vec<u8>, count_out: &mut u64, key: &str, value: &str| {
            write_str_val(buffer, key);
            buffer.extend_from_slice(&8u32.to_le_bytes());
            write_str_val(buffer, value);
            *count_out += 1;
        };
        let push_u32_kv = |buffer: &mut Vec<u8>, count_out: &mut u64, key: &str, value: u32| {
            write_str_val(buffer, key);
            buffer.extend_from_slice(&4u32.to_le_bytes());
            buffer.extend_from_slice(&value.to_le_bytes());
            *count_out += 1;
        };
        push_str_kv(&mut meta_bytes, &mut meta_count, "general.architecture", "clip");
        push_str_kv(&mut meta_bytes, &mut meta_count, "clip.projector_type", projector_type);
        push_u32_kv(&mut meta_bytes, &mut meta_count, "clip.vision.image_size", image_size as u32);
        push_u32_kv(&mut meta_bytes, &mut meta_count, "clip.vision.patch_size", patch_size as u32);
        push_u32_kv(&mut meta_bytes, &mut meta_count, "clip.vision.attention.head_count", vision_heads as u32);
        push_u32_kv(&mut meta_bytes, &mut meta_count, "clip.vision.block_count", blocks as u32);

        let patch_dim = 3 * patch_size * patch_size;
        let ffn_dim = vision_dim * 2;
        let proj_in = vision_dim * spatial_merge * spatial_merge;
        let mut tensor_entries: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let make_vals = |count: usize, seed: f32| -> Vec<f32> {
            (0..count).map(|index| ((index as f32 + seed) * 0.13).sin() * 0.1).collect()
        };
        tensor_entries.push((
            "v.patch_embd.weight".to_string(),
            vec![patch_dim as u64, vision_dim as u64],
            make_vals(vision_dim * patch_dim, 1.0),
        ));
        for layer_idx in 0..blocks {
            let prefix = format!("v.blk.{layer_idx}.");
            tensor_entries.push((format!("{prefix}ln1.weight"), vec![vision_dim as u64], vec![1.0; vision_dim]));
            tensor_entries.push((format!("{prefix}attn_q.weight"), vec![vision_dim as u64, vision_dim as u64], make_vals(vision_dim * vision_dim, 2.0 + layer_idx as f32)));
            tensor_entries.push((format!("{prefix}attn_k.weight"), vec![vision_dim as u64, vision_dim as u64], make_vals(vision_dim * vision_dim, 3.0 + layer_idx as f32)));
            tensor_entries.push((format!("{prefix}attn_v.weight"), vec![vision_dim as u64, vision_dim as u64], make_vals(vision_dim * vision_dim, 4.0 + layer_idx as f32)));
            tensor_entries.push((format!("{prefix}attn_out.weight"), vec![vision_dim as u64, vision_dim as u64], make_vals(vision_dim * vision_dim, 5.0 + layer_idx as f32)));
            tensor_entries.push((format!("{prefix}ln2.weight"), vec![vision_dim as u64], vec![1.0; vision_dim]));
            tensor_entries.push((format!("{prefix}ffn_up.weight"), vec![vision_dim as u64, ffn_dim as u64], make_vals(ffn_dim * vision_dim, 6.0 + layer_idx as f32)));
            tensor_entries.push((format!("{prefix}ffn_down.weight"), vec![ffn_dim as u64, vision_dim as u64], make_vals(vision_dim * ffn_dim, 7.0 + layer_idx as f32)));
        }
        tensor_entries.push((
            "mm.0.weight".to_string(),
            vec![proj_in as u64, llm_dim as u64],
            make_vals(llm_dim * proj_in, 8.0),
        ));

        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensor_entries.len() as u64).to_le_bytes());
        header.extend_from_slice(&meta_count.to_le_bytes());
        header.extend_from_slice(&meta_bytes);

        let mut data_section = Vec::new();
        for (name, dims, values) in &tensor_entries {
            let offset = data_section.len() as u64;
            header.extend_from_slice(&(name.len() as u64).to_le_bytes());
            header.extend_from_slice(name.as_bytes());
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&0u32.to_le_bytes()); // F32
            header.extend_from_slice(&offset.to_le_bytes());
            for val in values {
                data_section.extend_from_slice(&val.to_le_bytes());
            }
            let pad = (32 - (data_section.len() % 32)) % 32;
            data_section.resize(data_section.len() + pad, 0);
        }
        let header_pad = (32 - (header.len() % 32)) % 32;
        header.resize(header.len() + header_pad, 0);
        let mut out_file = std::fs::File::create(path)?;
        out_file.write_all(&header)?;
        out_file.write_all(&data_section)?;
        Ok(())
    }

    #[test]
    fn phase9_siglip_and_qwen3vl_vision_towers_encode_and_prefill_on_gpu() -> Result<()> {
        let root = std::env::temp_dir().join(format!("swage_vision_p9_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;

        let img = image::RgbImage::from_fn(4, 4, |x, y| {
            image::Rgb([(x * 60) as u8, (y * 60) as u8, 128u8])
        });
        let siglip_path = root.join("siglip_mmproj.gguf");
        let qwen_path = root.join("qwen3vl_mmproj.gguf");
        write_synthetic_mmproj(&siglip_path, "gemma3", 4, 2, 8, 2, 64, 1, 1)?;
        write_synthetic_mmproj(&qwen_path, "qwen3vl_merger", 4, 2, 8, 2, 64, 1, 2)?;

        let siglip = VisionProjector::load_mmproj_gguf(&siglip_path, 64)?;
        assert_eq!(siglip.kind, VisionTowerKind::Siglip);
        let siglip_embeds = siglip.encode_rgb(&img);
        assert_eq!(siglip_embeds.len(), 4 * 64);
        assert!(siglip_embeds.iter().all(|value| value.is_finite()));

        let qwen_vl = VisionProjector::load_mmproj_gguf(&qwen_path, 64)?;
        assert_eq!(qwen_vl.kind, VisionTowerKind::Qwen3Vl);
        assert_eq!(qwen_vl.spatial_merge, 2);
        let native_lib = NativeLib::load(None).ok();
        let qwen_embeds = qwen_vl.encode_rgb_with_backend(&img, native_lib.as_deref());
        // 4 patches merged 2x2 -> 1 visual token of dim 64.
        assert_eq!(qwen_embeds.len(), 64);
        assert!(qwen_embeds.iter().all(|value| value.is_finite()));

        if let Some(lib) = native_lib {
            if let Some(sgemm_fn) = lib.swage_sgemm_nt {
                let mat_a = vec![1.0f32, 2.0, 3.0, 4.0];
                let mat_b = vec![5.0f32, 6.0, 7.0, 8.0];
                let mut mat_c = vec![0.0f32; 4];
                let err = unsafe { sgemm_fn(2, 2, 2, mat_a.as_ptr(), mat_b.as_ptr(), mat_c.as_mut_ptr()) };
                assert!(err.is_null());
                assert!((mat_c[0] - 17.0).abs() < 1e-4);
                assert!((mat_c[3] - 53.0).abs() < 1e-4);
            }
        }

        let _ = std::fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn mmproj_gguf_and_png_data_uri_feed_decoder_prefill_embeds() -> Result<()> {
        let root = std::env::temp_dir().join(format!("swage_vision_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;

        let mut png_bytes = Vec::new();
        let img = image::RgbImage::from_fn(4, 4, |x, y| {
            image::Rgb([(x * 60) as u8, (y * 60) as u8, 128u8])
        });
        img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)?;
        let encode_b64 = |bytes: &[u8]| -> String {
            const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in bytes.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                let triple = (b0 << 16) | (b1 << 8) | b2;
                out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
                out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
                out.push(if chunk.len() > 1 { TABLE[((triple >> 6) & 0x3F) as usize] as char } else { '=' });
                out.push(if chunk.len() > 2 { TABLE[(triple & 0x3F) as usize] as char } else { '=' });
            }
            out
        };
        let uri = format!("data:image/png;base64,{}", encode_b64(&png_bytes));
        let decoded_rgb = decode_image_source(&uri)?;
        assert_eq!(decoded_rgb.dimensions(), (4, 4));

        let mmproj_path = root.join("mmproj.gguf");
        write_synthetic_mmproj(&mmproj_path, "mlp", 4, 2, 8, 1, 64, 0, 1)?;
        let projector = VisionProjector::load_mmproj_gguf(&mmproj_path, 64)?;
        let embeds = projector.encode_rgb(&decoded_rgb);
        assert_eq!(embeds.len(), 4 * 64);
        assert!(embeds.iter().all(|value| value.is_finite()));

        if crate::ffi::NativeLib::load(None).is_ok() {
            let cfg_val = serde_json::json!({
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 32,
                "max_position_embeddings": 16,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true
            });
            let config = crate::config::parse_config(cfg_val)?;
            let decoder = crate::decoder::Decoder::new(
                &config,
                1,
                16,
                crate::decoder::DecoderOptions {
                    rank: 0,
                    bf16: false,
                    flash: false,
                    nf4: false,
                    backend: "native",
                    graph: false,
                    seed: 42,
                    ..Default::default()
                },
                None,
            )?;
            let logits = decoder.prefill_embeds(&embeds, 4)?;
            assert_eq!(logits.len(), 32);
            assert!(logits.iter().all(|value| value.is_finite()));
        }
        let _ = std::fs::remove_dir_all(&root);
        Ok(())
    }
}
