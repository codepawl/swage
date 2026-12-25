//! Lightweight multimodal vision encoder (`mmproj` GGUF + PNG/JPEG data URI decoder).

use std::path::Path;

use anyhow::{bail, Context, Result};
use image::imageops::FilterType;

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

/// Decodes a `data:image/...;base64,...` URI or local image file path into RGB bytes.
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

#[derive(Debug, Clone)]
pub struct VisionProjector {
    pub image_size: usize,
    pub patch_size: usize,
    pub vision_dim: usize,
    pub llm_dim: usize,
    /// Patch projection weight `[vision_dim, 3 * patch_size * patch_size]`.
    pub patch_weight: Vec<f32>,
    /// Optional positional embedding `[num_patches, vision_dim]`.
    pub pos_embed: Option<Vec<f32>>,
    /// Projector linear layer 0 `[proj_mid, vision_dim]`.
    pub mm_w0: Vec<f32>,
    pub mm_b0: Option<Vec<f32>>,
    pub proj_mid: usize,
    /// Optional second MLP projector layer `[llm_dim, proj_mid]`.
    pub mm_w2: Option<Vec<f32>>,
    pub mm_b2: Option<Vec<f32>>,
}

impl VisionProjector {
    pub fn load_mmproj_gguf(path: &Path, expected_llm_dim: usize) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let image_size = file
            .get_meta_usize("clip.vision.image_size")
            .unwrap_or(224);
        let patch_size = file
            .get_meta_usize("clip.vision.patch_size")
            .unwrap_or(14);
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
        let pos_embed = match file.tensors.get("v.position_embd.weight") {
            Some(info) => Some(file.dequantize_to_f32(info)?),
            None => None,
        };
        let mm_w0_info = file
            .tensors
            .get("mm.0.weight")
            .or_else(|| file.tensors.get("mm.model.mlp.0.weight"))
            .context("mmproj GGUF missing projector weight `mm.0.weight`")?;
        let mm_w0 = file.dequantize_to_f32(mm_w0_info)?;
        if mm_w0.len() % vision_dim != 0 {
            bail!("mm.0.weight incompatible with vision_dim={vision_dim}");
        }
        let proj_mid = mm_w0.len() / vision_dim;
        let mm_b0 = match file
            .tensors
            .get("mm.0.bias")
            .or_else(|| file.tensors.get("mm.model.mlp.0.bias"))
        {
            Some(info) => Some(file.dequantize_to_f32(info)?),
            None => None,
        };
        let (mm_w2, mm_b2, llm_dim) = match file
            .tensors
            .get("mm.2.weight")
            .or_else(|| file.tensors.get("mm.model.mlp.2.weight"))
        {
            Some(info) => {
                let w2 = file.dequantize_to_f32(info)?;
                let b2 = match file
                    .tensors
                    .get("mm.2.bias")
                    .or_else(|| file.tensors.get("mm.model.mlp.2.bias"))
                {
                    Some(bias_info) => Some(file.dequantize_to_f32(bias_info)?),
                    None => None,
                };
                if w2.len() % proj_mid != 0 {
                    bail!("mm.2.weight incompatible with proj_mid={proj_mid}");
                }
                let out_dim = w2.len() / proj_mid;
                (Some(w2), b2, out_dim)
            }
            None => (None, None, proj_mid),
        };
        if llm_dim != expected_llm_dim {
            bail!("mmproj output dim ({llm_dim}) does not match LLM hidden_size ({expected_llm_dim})");
        }
        Ok(Self {
            image_size,
            patch_size,
            vision_dim,
            llm_dim,
            patch_weight,
            pos_embed,
            mm_w0,
            mm_b0,
            proj_mid,
            mm_w2,
            mm_b2,
        })
    }

    /// Encodes an RGB image into `[num_patches, llm_dim]` embeddings ready for `prefill_embeds`.
    pub fn encode_rgb(&self, image_rgb: &image::RgbImage) -> Vec<f32> {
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
        let mut hidden = vec![0.0f32; num_patches * self.llm_dim];

        for py in 0..grid {
            for px in 0..grid {
                let patch_index = py * grid + px;
                let mut patch_vec = Vec::with_capacity(patch_dim);
                for channel in 0..3usize {
                    for dy in 0..self.patch_size {
                        for dx in 0..self.patch_size {
                            let pixel = resized.get_pixel(
                                (px * self.patch_size + dx) as u32,
                                (py * self.patch_size + dy) as u32,
                            );
                            let normalized = (pixel[channel] as f32 / 255.0 - 0.5) * 2.0;
                            patch_vec.push(normalized);
                        }
                    }
                }
                let mut vis = vec![0.0f32; self.vision_dim];
                for out_col in 0..self.vision_dim {
                    let row_slice = &self.patch_weight[out_col * patch_dim..(out_col + 1) * patch_dim];
                    let mut sum = 0.0f32;
                    for inner in 0..patch_dim {
                        sum += row_slice[inner] * patch_vec[inner];
                    }
                    if let Some(ref pos) = self.pos_embed {
                        let pos_off = patch_index * self.vision_dim + out_col;
                        if pos_off < pos.len() {
                            sum += pos[pos_off];
                        }
                    }
                    vis[out_col] = sum;
                }
                let mut mid = vec![0.0f32; self.proj_mid];
                for out_col in 0..self.proj_mid {
                    let row_slice = &self.mm_w0[out_col * self.vision_dim..(out_col + 1) * self.vision_dim];
                    let mut sum = self.mm_b0.as_ref().map(|bias| bias[out_col]).unwrap_or(0.0);
                    for inner in 0..self.vision_dim {
                        sum += row_slice[inner] * vis[inner];
                    }
                    mid[out_col] = sum;
                }
                let dst = &mut hidden[patch_index * self.llm_dim..(patch_index + 1) * self.llm_dim];
                if let Some(ref w2) = self.mm_w2 {
                    // GELU activation between MLP layers.
                    for item in &mut mid {
                        let x = *item;
                        let inner = 0.7978845608f32 * (x + 0.044715f32 * x * x * x);
                        *item = 0.5f32 * x * (1.0f32 + inner.tanh());
                    }
                    for out_col in 0..self.llm_dim {
                        let row_slice = &w2[out_col * self.proj_mid..(out_col + 1) * self.proj_mid];
                        let mut sum = self.mm_b2.as_ref().map(|bias| bias[out_col]).unwrap_or(0.0);
                        for inner in 0..self.proj_mid {
                            sum += row_slice[inner] * mid[inner];
                        }
                        dst[out_col] = sum;
                    }
                } else {
                    dst.copy_from_slice(&mid);
                }
            }
        }
        hidden
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mmproj_gguf_and_png_data_uri_feed_decoder_prefill_embeds() -> Result<()> {
        let root = std::env::temp_dir().join(format!("swage_vision_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;

        // Write a tiny 4x4 synthetic PNG and encode as data URI.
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

        // Build synthetic mmproj GGUF: image_size=4, patch_size=2 (4 patches), vision_dim=8, llm_dim=64.
        let mmproj_path = root.join("mmproj.gguf");
        let patch_dim = 3 * 2 * 2;
        let vision_dim = 8usize;
        let llm_dim = 64usize;
        let patch_w: Vec<f32> = (0..vision_dim * patch_dim).map(|i| (i as f32 * 0.1).sin() * 0.1).collect();
        let mm_w0: Vec<f32> = (0..llm_dim * vision_dim).map(|i| (i as f32 * 0.07).cos() * 0.1).collect();

        let write_str = |buffer: &mut Vec<u8>, text: &str| {
            buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
            buffer.extend_from_slice(text.as_bytes());
        };
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        header.extend_from_slice(&2u64.to_le_bytes()); // 2 metadata
        write_str(&mut header, "clip.vision.image_size");
        header.extend_from_slice(&4u32.to_le_bytes()); // U32
        header.extend_from_slice(&4u32.to_le_bytes());
        write_str(&mut header, "clip.vision.patch_size");
        header.extend_from_slice(&4u32.to_le_bytes()); // U32
        header.extend_from_slice(&2u32.to_le_bytes());

        write_str(&mut header, "v.patch_embd.weight");
        header.extend_from_slice(&2u32.to_le_bytes());
        header.extend_from_slice(&(patch_dim as u64).to_le_bytes());
        header.extend_from_slice(&(vision_dim as u64).to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes()); // F32
        header.extend_from_slice(&0u64.to_le_bytes());

        write_str(&mut header, "mm.0.weight");
        header.extend_from_slice(&2u32.to_le_bytes());
        header.extend_from_slice(&(vision_dim as u64).to_le_bytes());
        header.extend_from_slice(&(llm_dim as u64).to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes()); // F32
        let second_offset = (patch_w.len() * 4) as u64;
        header.extend_from_slice(&second_offset.to_le_bytes());

        while header.len() % 32 != 0 {
            header.push(0);
        }
        let mut out_file = std::fs::File::create(&mmproj_path)?;
        out_file.write_all(&header)?;
        for value in &patch_w {
            out_file.write_all(&value.to_le_bytes())?;
        }
        for value in &mm_w0 {
            out_file.write_all(&value.to_le_bytes())?;
        }
        drop(out_file);

        let projector = VisionProjector::load_mmproj_gguf(&mmproj_path, llm_dim)?;
        let embeds = projector.encode_rgb(&decoded_rgb);
        assert_eq!(embeds.len(), 4 * llm_dim);
        assert!(embeds.iter().all(|value| value.is_finite()));

        if crate::ffi::NativeLib::load(None).is_ok() {
            let config = crate::config::parse_config(serde_json::json!({
                "model_type": "qwen2",
                "tie_word_embeddings": true,
                "hidden_act": "silu",
                "hidden_size": llm_dim,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "vocab_size": 32,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 32
            }))?;
            let decoder = crate::decoder::Decoder::new(
                &config,
                1,
                32,
                crate::decoder::DecoderOptions {
                    bf16: false,
                    flash: false,
                    nf4: false,
                    graph: false,
                    backend: "native",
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
