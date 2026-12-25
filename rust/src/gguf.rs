//! Native GGUF v2/v3 parser, GGML dequantizers, metadata mapper, and tokenizer loader.
//!
//! Supports direct loading of community GGUF models (F32, F16, BF16, Q4_0, Q4_1, Q5_0,
//! Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) without Python or external
//! `config.json` / `tokenizer.json` files.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const QK_LEGACY: usize = 32;
const QK_K: usize = 256;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_MXFP4: u32 = 39;

const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn dequant_mxfp4_block(src: &[u8], dst: &mut [f32]) {
    let exponent = src[0];
    let scale_bits = if exponent == 0 {
        0x0040_0000u32
    } else {
        (exponent as u32) << 23
    };
    let scale = f32::from_bits(scale_bits);
    for pair in 0..16 {
        let byte = src[1 + pair];
        dst[pair] = FP4_E2M1_LUT[(byte & 0x0F) as usize] * scale;
        dst[pair + 16] = FP4_E2M1_LUT[(byte >> 4) as usize] * scale;
    }
}

pub fn is_gguf_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
}

pub fn load_tokenizer_from_base(base: &Path) -> Result<Tokenizer> {
    if is_gguf_path(base) {
        load_tokenizer(base)
    } else {
        Tokenizer::from_file(base.join("tokenizer.json"))
            .map_err(|error| anyhow::anyhow!("Failed to load tokenizer: {error}"))
    }
}

pub fn ggml_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q4_1 => "Q4_1",
        GGML_TYPE_Q5_0 => "Q5_0",
        GGML_TYPE_Q5_1 => "Q5_1",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q2_K => "Q2_K",
        GGML_TYPE_Q3_K => "Q3_K",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_IQ4_NL => "IQ4_NL",
        GGML_TYPE_IQ4_XS => "IQ4_XS",
        GGML_TYPE_BF16 => "BF16",
        GGML_TYPE_MXFP4 => "MXFP4",
        _ => "UNKNOWN",
    }
}

/// Returns `(block_elements, block_bytes)` for supported GGML tensor types.
pub fn ggml_type_geometry(ggml_type: u32) -> Result<(usize, usize)> {
    match ggml_type {
        GGML_TYPE_F32 => Ok((1, 4)),
        GGML_TYPE_F16 => Ok((1, 2)),
        GGML_TYPE_BF16 => Ok((1, 2)),
        GGML_TYPE_Q4_0 => Ok((QK_LEGACY, 18)),
        GGML_TYPE_Q4_1 => Ok((QK_LEGACY, 20)),
        GGML_TYPE_Q5_0 => Ok((QK_LEGACY, 22)),
        GGML_TYPE_Q5_1 => Ok((QK_LEGACY, 24)),
        GGML_TYPE_Q8_0 => Ok((QK_LEGACY, 34)),
        GGML_TYPE_Q2_K => Ok((QK_K, 84)),
        GGML_TYPE_Q3_K => Ok((QK_K, 110)),
        GGML_TYPE_Q4_K => Ok((QK_K, 144)),
        GGML_TYPE_Q5_K => Ok((QK_K, 176)),
        GGML_TYPE_Q6_K => Ok((QK_K, 210)),
        GGML_TYPE_IQ4_NL => Ok((QK_LEGACY, 18)),
        GGML_TYPE_IQ4_XS => Ok((QK_K, 136)),
        GGML_TYPE_MXFP4 => Ok((QK_LEGACY, 17)),
        other => bail!(
            "Unsupported GGUF tensor quantization type id {other} ({})",
            ggml_type_name(other)
        ),
    }
}

#[derive(Debug, Clone)]
pub enum GgufArray {
    Strings(Vec<String>),
    I32s(Vec<i32>),
    U32s(Vec<u32>),
    #[allow(dead_code)]
    F32s(Vec<f32>),
    #[allow(dead_code)]
    Other(usize),
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array(GgufArray),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(number) => Some(*number),
            Self::Int(number) if *number >= 0 => Some(*number as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|number| usize::try_from(number).ok())
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(number) => Some(*number),
            Self::Uint(number) => Some(*number as f64),
            Self::Int(number) => Some(*number as f64),
            _ => None,
        }
    }

    pub fn as_string_slice(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufArray::Strings(items)) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Self::Array(GgufArray::I32s(items)) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::Array(GgufArray::U32s(items)) => Some(items.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimension order: `[cols, rows, ...]` (innermost first).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub shard_index: usize,
}

impl GgufTensorInfo {
    pub fn hf_shape(&self) -> Vec<usize> {
        self.dims
            .iter()
            .rev()
            .map(|dim| *dim as usize)
            .collect()
    }

    pub fn numel(&self) -> Result<usize> {
        let mut total = 1usize;
        for &dim in &self.dims {
            let dim_usize = usize::try_from(dim)
                .with_context(|| format!("Tensor `{}` dimension overflow", self.name))?;
            total = total
                .checked_mul(dim_usize)
                .with_context(|| format!("Tensor `{}` element count overflow", self.name))?;
        }
        Ok(total)
    }

    pub fn byte_len(&self) -> Result<usize> {
        let (block_elems, block_bytes) = ggml_type_geometry(self.ggml_type)?;
        let count = self.numel()?;
        if count % block_elems != 0 {
            bail!(
                "Tensor `{}` element count {count} not divisible by {} block size {block_elems}",
                self.name,
                ggml_type_name(self.ggml_type)
            );
        }
        (count / block_elems)
            .checked_mul(block_bytes)
            .with_context(|| format!("Tensor `{}` byte length overflow", self.name))
    }
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(len)
            .context("GGUF cursor overflow")?;
        if end > self.bytes.len() {
            bail!("Unexpected end of GGUF file at byte {}", self.position);
        }
        let slice = &self.bytes[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.take(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let slice = self.take(2)?;
        Ok(u16::from_le_bytes([slice[0], slice[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let slice = self.take(2)?;
        Ok(i16::from_le_bytes([slice[0], slice[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let slice = self.take(4)?;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let slice = self.take(4)?;
        Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let slice = self.take(8)?;
        Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let slice = self.take(8)?;
        Ok(i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let slice = self.take(4)?;
        Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let slice = self.take(8)?;
        Ok(f64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?).context("GGUF string length overflow")?;
        let slice = self.take(len)?;
        String::from_utf8(slice.to_vec()).context("Invalid UTF-8 in GGUF string")
    }

    fn read_scalar_value(&mut self, value_type: u32) -> Result<GgufValue> {
        match value_type {
            0 => Ok(GgufValue::Uint(self.read_u8()? as u64)),
            1 => Ok(GgufValue::Int(self.read_i8()? as i64)),
            2 => Ok(GgufValue::Uint(self.read_u16()? as u64)),
            3 => Ok(GgufValue::Int(self.read_i16()? as i64)),
            4 => Ok(GgufValue::Uint(self.read_u32()? as u64)),
            5 => Ok(GgufValue::Int(self.read_i32()? as i64)),
            6 => Ok(GgufValue::Float(self.read_f32()? as f64)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => Ok(GgufValue::Array(self.read_array()?)),
            10 => Ok(GgufValue::Uint(self.read_u64()?)),
            11 => Ok(GgufValue::Int(self.read_i64()?)),
            12 => Ok(GgufValue::Float(self.read_f64()?)),
            other => bail!("Unsupported GGUF metadata value type {other}"),
        }
    }

    fn read_array(&mut self) -> Result<GgufArray> {
        let element_type = self.read_u32()?;
        let count = usize::try_from(self.read_u64()?).context("GGUF array length overflow")?;
        match element_type {
            8 => {
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_string()?);
                }
                Ok(GgufArray::Strings(items))
            }
            5 => {
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_i32()?);
                }
                Ok(GgufArray::I32s(items))
            }
            4 => {
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_u32()?);
                }
                Ok(GgufArray::U32s(items))
            }
            6 => {
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_f32()?);
                }
                Ok(GgufArray::F32s(items))
            }
            0 | 1 | 7 => {
                let _ = self.take(count)?;
                Ok(GgufArray::Other(count))
            }
            2 | 3 => {
                let _ = self.take(count.checked_mul(2).context("GGUF array byte overflow")?)?;
                Ok(GgufArray::Other(count))
            }
            10 | 11 | 12 => {
                let _ = self.take(count.checked_mul(8).context("GGUF array byte overflow")?)?;
                Ok(GgufArray::Other(count))
            }
            9 => {
                for _ in 0..count {
                    let _ = self.read_array()?;
                }
                Ok(GgufArray::Other(count))
            }
            other => bail!("Unsupported GGUF array element type {other}"),
        }
    }
}

struct GgufShard {
    mmap: Mmap,
    data_offset: u64,
}

/// Parse `<prefix>-00001-of-0000N.gguf` into `(prefix, shard_1based, total_shards)`.
pub fn parse_split_gguf_filename(name: &str) -> Option<(String, usize, usize)> {
    let stem = if name.len() >= 5 && name[name.len() - 5..].eq_ignore_ascii_case(".gguf") {
        &name[..name.len() - 5]
    } else {
        return None;
    };
    let of_pos = stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if total_str.is_empty() || !total_str.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let before_of = &stem[..of_pos];
    let dash_pos = before_of.rfind('-')?;
    let shard_str = &before_of[dash_pos + 1..];
    if shard_str.len() != total_str.len()
        || !shard_str.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let shard_num: usize = shard_str.parse().ok()?;
    let total: usize = total_str.parse().ok()?;
    if total < 2 || shard_num == 0 || shard_num > total {
        return None;
    }
    Some((before_of[..dash_pos].to_string(), shard_num, total))
}

pub struct GgufFile {
    shards: Vec<GgufShard>,
    #[allow(dead_code)]
    pub version: u32,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    #[allow(dead_code)]
    pub data_offset: u64,
}

impl GgufFile {
    fn open_single_shard(
        path: &Path,
        shard_index: usize,
        parse_metadata: bool,
    ) -> Result<(GgufShard, u32, BTreeMap<String, GgufValue>, BTreeMap<String, GgufTensorInfo>)> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open GGUF file {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut cursor = ByteCursor::new(&mmap);
        let magic = cursor.take(4)?;
        if magic != GGUF_MAGIC {
            bail!("Invalid GGUF magic header in {}", path.display());
        }
        let version = cursor.read_u32()?;
        if !matches!(version, 2 | 3) {
            bail!("Unsupported GGUF version {version} (expected 2 or 3)");
        }
        let tensor_count =
            usize::try_from(cursor.read_u64()?).context("GGUF tensor_count overflow")?;
        let kv_count = usize::try_from(cursor.read_u64()?).context("GGUF kv_count overflow")?;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let value_type = cursor.read_u32()?;
            let value = cursor.read_scalar_value(value_type)?;
            if parse_metadata || key == "general.alignment" {
                metadata.insert(key, value);
            }
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            if n_dims > 8 {
                bail!("Tensor `{name}` has excessive rank {n_dims}");
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cursor.read_u64()?);
            }
            let ggml_type = cursor.read_u32()?;
            let offset = cursor.read_u64()?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    shard_index,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .filter(|&value| value > 0)
            .unwrap_or(DEFAULT_ALIGNMENT);
        let pos = cursor.position as u64;
        let remainder = pos % alignment;
        let data_offset = if remainder == 0 {
            pos
        } else {
            pos.checked_add(alignment - remainder)
                .context("GGUF data_offset overflow")?
        };
        if data_offset > mmap.len() as u64 {
            bail!("GGUF data section starts past end of file");
        }

        Ok((GgufShard { mmap, data_offset }, version, metadata, tensors))
    }

    pub fn open(path: &Path) -> Result<Self> {
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if let Some((prefix, _shard_num, total)) = parse_split_gguf_filename(file_name) {
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let width = {
                let stem = &file_name[..file_name.len() - 5];
                let of_pos = stem.rfind("-of-").unwrap();
                stem.len() - (of_pos + 4)
            };
            let mut shard_paths = Vec::with_capacity(total);
            for shard_id in 1..=total {
                let candidate =
                    parent.join(format!("{prefix}-{shard_id:0width$}-of-{total:0width$}.gguf"));
                if !candidate.is_file() {
                    bail!(
                        "Missing split GGUF shard {shard_id}/{total}: {}",
                        candidate.display()
                    );
                }
                shard_paths.push(candidate);
            }
            let (first_shard, version, metadata, mut tensors) =
                Self::open_single_shard(&shard_paths[0], 0, true)?;
            let first_offset = first_shard.data_offset;
            let mut shards = Vec::with_capacity(total);
            shards.push(first_shard);
            for (index, shard_path) in shard_paths.iter().enumerate().skip(1) {
                let (shard, _, _, shard_tensors) =
                    Self::open_single_shard(shard_path, index, false)?;
                shards.push(shard);
                for (name, info) in shard_tensors {
                    tensors.insert(name, info);
                }
            }
            return Ok(Self {
                shards,
                version,
                metadata,
                tensors,
                data_offset: first_offset,
            });
        }
        let (shard, version, metadata, tensors) = Self::open_single_shard(path, 0, true)?;
        let data_offset = shard.data_offset;
        Ok(Self {
            shards: vec![shard],
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn architecture(&self) -> Result<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .context("GGUF missing `general.architecture` metadata")
    }

    pub fn get_meta_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(GgufValue::as_usize)
    }

    pub fn get_meta_f64(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(GgufValue::as_f64)
    }

    pub fn get_meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn tensor_bytes(&self, info: &GgufTensorInfo) -> Result<&[u8]> {
        let shard = self
            .shards
            .get(info.shard_index)
            .with_context(|| format!("Invalid shard index {} for `{}`", info.shard_index, info.name))?;
        let len = info.byte_len()?;
        let start = shard
            .data_offset
            .checked_add(info.offset)
            .and_then(|value| usize::try_from(value).ok())
            .with_context(|| format!("Tensor `{}` offset overflow", info.name))?;
        let end = start
            .checked_add(len)
            .with_context(|| format!("Tensor `{}` end offset overflow", info.name))?;
        if end > shard.mmap.len() {
            bail!("Tensor `{}` extends past end of GGUF file", info.name);
        }
        Ok(&shard.mmap[start..end])
    }

    pub fn dequantize_to_f32(&self, info: &GgufTensorInfo) -> Result<Vec<f32>> {
        let raw = self.tensor_bytes(info)?;
        let count = info.numel()?;
        dequantize_bytes_to_f32(raw, count, info.ggml_type)
    }

    pub fn dequantize_to_bf16(&self, info: &GgufTensorInfo) -> Result<Vec<u8>> {
        let raw = self.tensor_bytes(info)?;
        let count = info.numel()?;
        dequantize_bytes_to_bf16(raw, count, info.ggml_type)
    }

    fn slice_raw_range(
        &self,
        info: &GgufTensorInfo,
        slice_index: usize,
        slice_count: usize,
    ) -> Result<(&[u8], usize)> {
        let raw = self.tensor_bytes(info)?;
        let total = info.numel()?;
        if slice_count == 0 || slice_index >= slice_count || total % slice_count != 0 {
            bail!(
                "Invalid GGUF slice {slice_index}/{slice_count} for `{}` (numel={total})",
                info.name
            );
        }
        let slice_elems = total / slice_count;
        let (block_elems, block_bytes) = ggml_type_geometry(info.ggml_type)?;
        if slice_elems % block_elems != 0 {
            bail!(
                "GGUF slice element count {slice_elems} for `{}` not divisible by block size {block_elems}",
                info.name
            );
        }
        let slice_bytes = (slice_elems / block_elems) * block_bytes;
        let start = slice_index * slice_bytes;
        let end = start + slice_bytes;
        Ok((&raw[start..end], slice_elems))
    }

    pub fn dequantize_slice_into_f32(
        &self,
        info: &GgufTensorInfo,
        slice_index: usize,
        slice_count: usize,
        out: &mut [f32],
    ) -> Result<usize> {
        let (slice_raw, slice_elems) = self.slice_raw_range(info, slice_index, slice_count)?;
        if out.len() != slice_elems {
            bail!(
                "GGUF f32 output slice mismatch for `{}`: expected {slice_elems}, got {}",
                info.name,
                out.len()
            );
        }
        dequantize_bytes_into_f32_seq(slice_raw, out, info.ggml_type)?;
        Ok(slice_elems)
    }

    pub fn dequantize_slice_into_bf16(
        &self,
        info: &GgufTensorInfo,
        slice_index: usize,
        slice_count: usize,
        out: &mut [u8],
    ) -> Result<usize> {
        let (slice_raw, slice_elems) = self.slice_raw_range(info, slice_index, slice_count)?;
        if out.len() != slice_elems * 2 {
            bail!(
                "GGUF bf16 output slice mismatch for `{}`: expected {}, got {}",
                info.name,
                slice_elems * 2,
                out.len()
            );
        }
        dequantize_bytes_into_bf16_seq(slice_raw, out, slice_elems, info.ggml_type)?;
        Ok(slice_elems)
    }
}

#[inline]
fn read_f16_le(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

#[inline]
fn get_scale_min_k4(group_index: usize, scales: &[u8]) -> (u8, u8) {
    if group_index < 4 {
        (scales[group_index] & 63, scales[group_index + 4] & 63)
    } else {
        let scale = (scales[group_index + 4] & 0x0F) | ((scales[group_index - 4] >> 6) << 4);
        let min_value = (scales[group_index + 4] >> 4) | ((scales[group_index] >> 6) << 4);
        (scale, min_value)
    }
}

fn dequant_q4_0_block(block: &[u8], out: &mut [f32]) {
    let scale = read_f16_le(&block[0..2]);
    let quants = &block[2..18];
    for j in 0..16 {
        let byte = quants[j];
        out[j] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
        out[j + 16] = ((byte >> 4) as i32 - 8) as f32 * scale;
    }
}

fn dequant_q4_1_block(block: &[u8], out: &mut [f32]) {
    let scale = read_f16_le(&block[0..2]);
    let min_value = read_f16_le(&block[2..4]);
    let quants = &block[4..20];
    for j in 0..16 {
        let byte = quants[j];
        out[j] = (byte & 0x0F) as f32 * scale + min_value;
        out[j + 16] = (byte >> 4) as f32 * scale + min_value;
    }
}

fn dequant_q5_0_block(block: &[u8], out: &mut [f32]) {
    let scale = read_f16_le(&block[0..2]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let quants = &block[6..22];
    for j in 0..16 {
        let high_lo = ((qh >> j) & 1) << 4;
        let high_hi = ((qh >> (j + 16)) & 1) << 4;
        let byte = quants[j];
        out[j] = ((((byte & 0x0F) as u32) | high_lo) as i32 - 16) as f32 * scale;
        out[j + 16] = ((((byte >> 4) as u32) | high_hi) as i32 - 16) as f32 * scale;
    }
}

fn dequant_q5_1_block(block: &[u8], out: &mut [f32]) {
    let scale = read_f16_le(&block[0..2]);
    let min_value = read_f16_le(&block[2..4]);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let quants = &block[8..24];
    for j in 0..16 {
        let high_lo = ((qh >> j) & 1) << 4;
        let high_hi = ((qh >> (j + 16)) & 1) << 4;
        let byte = quants[j];
        out[j] = (((byte & 0x0F) as u32) | high_lo) as f32 * scale + min_value;
        out[j + 16] = (((byte >> 4) as u32) | high_hi) as f32 * scale + min_value;
    }
}

fn dequant_q8_0_block(block: &[u8], out: &mut [f32]) {
    let scale = read_f16_le(&block[0..2]);
    let quants = &block[2..34];
    for j in 0..32 {
        out[j] = (quants[j] as i8) as f32 * scale;
    }
}

fn dequant_q2_k_block(block: &[u8], out: &mut [f32]) {
    let scales = &block[0..16];
    let quants = &block[16..80];
    let base_scale = read_f16_le(&block[80..82]);
    let base_min = read_f16_le(&block[82..84]);
    let mut out_offset = 0usize;
    let mut scale_index = 0usize;
    for chunk in 0..2 {
        let q_slice = &quants[chunk * 32..(chunk + 1) * 32];
        for shift in [0u8, 2, 4, 6] {
            let packed_first = scales[scale_index];
            scale_index += 1;
            let scale_first = base_scale * (packed_first & 0x0F) as f32;
            let min_first = base_min * (packed_first >> 4) as f32;
            for lane in 0..16 {
                out[out_offset + lane] =
                    scale_first * ((q_slice[lane] >> shift) & 3) as f32 - min_first;
            }
            out_offset += 16;

            let packed_second = scales[scale_index];
            scale_index += 1;
            let scale_second = base_scale * (packed_second & 0x0F) as f32;
            let min_second = base_min * (packed_second >> 4) as f32;
            for lane in 0..16 {
                out[out_offset + lane] =
                    scale_second * ((q_slice[16 + lane] >> shift) & 3) as f32 - min_second;
            }
            out_offset += 16;
        }
    }
}

fn dequant_q3_k_block(block: &[u8], out: &mut [f32]) {
    let hmask = &block[0..32];
    let quants = &block[32..96];
    let raw_scales = &block[96..108];
    let base_scale = read_f16_le(&block[108..110]);

    let aux0 = u32::from_le_bytes([raw_scales[0], raw_scales[1], raw_scales[2], raw_scales[3]]);
    let aux1 = u32::from_le_bytes([raw_scales[4], raw_scales[5], raw_scales[6], raw_scales[7]]);
    let aux2 = u32::from_le_bytes([raw_scales[8], raw_scales[9], raw_scales[10], raw_scales[11]]);
    let mask_low = 0x0f0f_0f0fu32;
    let mask_high = 0x0303_0303u32;
    let decoded = [
        (aux0 & mask_low) | ((aux2 & mask_high) << 4),
        (aux1 & mask_low) | (((aux2 >> 2) & mask_high) << 4),
        ((aux0 >> 4) & mask_low) | (((aux2 >> 4) & mask_high) << 4),
        ((aux1 >> 4) & mask_low) | (((aux2 >> 6) & mask_high) << 4),
    ];
    let mut unpacked_scales = [0i8; 16];
    for word_idx in 0..4 {
        let word_bytes = decoded[word_idx].to_le_bytes();
        for byte_idx in 0..4 {
            unpacked_scales[word_idx * 4 + byte_idx] = word_bytes[byte_idx] as i8;
        }
    }

    let mut out_offset = 0usize;
    let mut scale_index = 0usize;
    let mut mask_bit = 1u8;
    for chunk in 0..2 {
        let q_slice = &quants[chunk * 32..(chunk + 1) * 32];
        for shift in [0u8, 2, 4, 6] {
            let scale_first = base_scale * (unpacked_scales[scale_index] as i32 - 32) as f32;
            scale_index += 1;
            for lane in 0..16 {
                let low = ((q_slice[lane] >> shift) & 3) as i32;
                let high_adjust = if (hmask[lane] & mask_bit) != 0 { 0 } else { 4 };
                out[out_offset + lane] = scale_first * (low - high_adjust) as f32;
            }
            out_offset += 16;

            let scale_second = base_scale * (unpacked_scales[scale_index] as i32 - 32) as f32;
            scale_index += 1;
            for lane in 0..16 {
                let low = ((q_slice[16 + lane] >> shift) & 3) as i32;
                let high_adjust = if (hmask[16 + lane] & mask_bit) != 0 { 0 } else { 4 };
                out[out_offset + lane] = scale_second * (low - high_adjust) as f32;
            }
            out_offset += 16;
            mask_bit <<= 1;
        }
    }
}

fn dequant_q4_k_block(block: &[u8], out: &mut [f32]) {
    let base_scale = read_f16_le(&block[0..2]);
    let base_min = read_f16_le(&block[2..4]);
    let scales = &block[4..16];
    let quants = &block[16..144];
    let mut scale_index = 0usize;
    for group in 0..4 {
        let (sc1, min1) = get_scale_min_k4(scale_index, scales);
        let (sc2, min2) = get_scale_min_k4(scale_index + 1, scales);
        scale_index += 2;
        let d1 = base_scale * sc1 as f32;
        let m1 = base_min * min1 as f32;
        let d2 = base_scale * sc2 as f32;
        let m2 = base_min * min2 as f32;
        let q_slice = &quants[group * 32..(group + 1) * 32];
        let out_base = group * 64;
        for lane in 0..32 {
            out[out_base + lane] = d1 * (q_slice[lane] & 0x0F) as f32 - m1;
            out[out_base + 32 + lane] = d2 * (q_slice[lane] >> 4) as f32 - m2;
        }
    }
}

fn dequant_q5_k_block(block: &[u8], out: &mut [f32]) {
    let base_scale = read_f16_le(&block[0..2]);
    let base_min = read_f16_le(&block[2..4]);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let quants = &block[48..176];
    let mut scale_index = 0usize;
    let mut bit_lo = 1u8;
    let mut bit_hi = 2u8;
    for group in 0..4 {
        let (sc1, min1) = get_scale_min_k4(scale_index, scales);
        let (sc2, min2) = get_scale_min_k4(scale_index + 1, scales);
        scale_index += 2;
        let d1 = base_scale * sc1 as f32;
        let m1 = base_min * min1 as f32;
        let d2 = base_scale * sc2 as f32;
        let m2 = base_min * min2 as f32;
        let q_slice = &quants[group * 32..(group + 1) * 32];
        let out_base = group * 64;
        for lane in 0..32 {
            let high_lo = if (qh[lane] & bit_lo) != 0 { 16 } else { 0 };
            let high_hi = if (qh[lane] & bit_hi) != 0 { 16 } else { 0 };
            out[out_base + lane] = d1 * ((q_slice[lane] & 0x0F) + high_lo) as f32 - m1;
            out[out_base + 32 + lane] = d2 * ((q_slice[lane] >> 4) + high_hi) as f32 - m2;
        }
        bit_lo <<= 2;
        bit_hi <<= 2;
    }
}

fn dequant_q6_k_block(block: &[u8], out: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let base_scale = read_f16_le(&block[208..210]);
    for half_idx in 0..2 {
        let ql_base = half_idx * 64;
        let qh_base = half_idx * 32;
        let sc_base = half_idx * 8;
        let out_base = half_idx * 128;
        for lane in 0..32 {
            let is = lane / 16;
            let q1 = (((ql[ql_base + lane] & 0x0F)
                | ((qh[qh_base + lane] & 3) << 4)) as i32)
                - 32;
            let q2 = (((ql[ql_base + lane + 32] & 0x0F)
                | (((qh[qh_base + lane] >> 2) & 3) << 4)) as i32)
                - 32;
            let q3 = (((ql[ql_base + lane] >> 4)
                | (((qh[qh_base + lane] >> 4) & 3) << 4)) as i32)
                - 32;
            let q4 = (((ql[ql_base + lane + 32] >> 4)
                | (((qh[qh_base + lane] >> 6) & 3) << 4)) as i32)
                - 32;
            out[out_base + lane] =
                base_scale * (scales[sc_base + is] as i8) as f32 * q1 as f32;
            out[out_base + lane + 32] =
                base_scale * (scales[sc_base + is + 2] as i8) as f32 * q2 as f32;
            out[out_base + lane + 64] =
                base_scale * (scales[sc_base + is + 4] as i8) as f32 * q3 as f32;
            out[out_base + lane + 96] =
                base_scale * (scales[sc_base + is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

fn dequant_iq4_nl_block(block: &[u8], out: &mut [f32]) {
    let scale = read_f16_le(&block[0..2]);
    let quants = &block[2..18];
    for j in 0..16 {
        let byte = quants[j];
        out[j] = scale * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
        out[j + 16] = scale * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
    }
}

fn dequant_iq4_xs_block(block: &[u8], out: &mut [f32]) {
    let base_scale = read_f16_le(&block[0..2]);
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let quants = &block[8..136];
    for sub in 0..8 {
        let low = ((scales_l[sub / 2] >> (4 * (sub % 2))) & 0x0F) as i32;
        let high = ((scales_h >> (2 * sub)) & 3) as i32;
        let sub_scale = base_scale * ((low | (high << 4)) - 32) as f32;
        let q_slice = &quants[sub * 16..(sub + 1) * 16];
        let out_base = sub * 32;
        for j in 0..16 {
            let byte = q_slice[j];
            out[out_base + j] = sub_scale * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
            out[out_base + j + 16] = sub_scale * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
        }
    }
}

pub fn dequantize_bytes_to_f32(raw: &[u8], count: usize, ggml_type: u32) -> Result<Vec<f32>> {
    let (block_elems, block_bytes) = ggml_type_geometry(ggml_type)?;
    if count % block_elems != 0 {
        bail!("Element count {count} not divisible by block size {block_elems}");
    }
    let expected_bytes = (count / block_elems) * block_bytes;
    if raw.len() != expected_bytes {
        bail!(
            "GGUF byte length mismatch for {}: expected {expected_bytes}, got {}",
            ggml_type_name(ggml_type),
            raw.len()
        );
    }
    let mut output = vec![0.0f32; count];
    match ggml_type {
        GGML_TYPE_F32 => {
            output
                .par_iter_mut()
                .zip(raw.par_chunks_exact(4))
                .for_each(|(dst, src)| {
                    *dst = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                });
        }
        GGML_TYPE_F16 => {
            output
                .par_iter_mut()
                .zip(raw.par_chunks_exact(2))
                .for_each(|(dst, src)| {
                    *dst = read_f16_le(src);
                });
        }
        GGML_TYPE_BF16 => {
            output
                .par_iter_mut()
                .zip(raw.par_chunks_exact(2))
                .for_each(|(dst, src)| {
                    *dst = bf16::from_le_bytes([src[0], src[1]]).to_f32();
                });
        }
        GGML_TYPE_Q4_0 => {
            output
                .par_chunks_exact_mut(QK_LEGACY)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q4_0_block(src, dst));
        }
        GGML_TYPE_Q4_1 => {
            output
                .par_chunks_exact_mut(QK_LEGACY)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q4_1_block(src, dst));
        }
        GGML_TYPE_Q5_0 => {
            output
                .par_chunks_exact_mut(QK_LEGACY)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q5_0_block(src, dst));
        }
        GGML_TYPE_Q5_1 => {
            output
                .par_chunks_exact_mut(QK_LEGACY)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q5_1_block(src, dst));
        }
        GGML_TYPE_Q8_0 => {
            output
                .par_chunks_exact_mut(QK_LEGACY)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q8_0_block(src, dst));
        }
        GGML_TYPE_Q2_K => {
            output
                .par_chunks_exact_mut(QK_K)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q2_k_block(src, dst));
        }
        GGML_TYPE_Q3_K => {
            output
                .par_chunks_exact_mut(QK_K)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q3_k_block(src, dst));
        }
        GGML_TYPE_Q4_K => {
            output
                .par_chunks_exact_mut(QK_K)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q4_k_block(src, dst));
        }
        GGML_TYPE_Q5_K => {
            output
                .par_chunks_exact_mut(QK_K)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q5_k_block(src, dst));
        }
        GGML_TYPE_Q6_K => {
            output
                .par_chunks_exact_mut(QK_K)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_q6_k_block(src, dst));
        }
        GGML_TYPE_IQ4_NL => {
            output
                .par_chunks_exact_mut(QK_LEGACY)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_iq4_nl_block(src, dst));
        }
        GGML_TYPE_IQ4_XS => {
            output
                .par_chunks_exact_mut(QK_K)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_iq4_xs_block(src, dst));
        }
        GGML_TYPE_MXFP4 => {
            output
                .par_chunks_exact_mut(QK_LEGACY)
                .zip(raw.par_chunks_exact(block_bytes))
                .for_each(|(dst, src)| dequant_mxfp4_block(src, dst));
        }
        other => bail!(
            "Unsupported GGUF tensor quantization type id {other} ({})",
            ggml_type_name(other)
        ),
    }
    Ok(output)
}

pub fn dequantize_bytes_to_bf16(raw: &[u8], count: usize, ggml_type: u32) -> Result<Vec<u8>> {
    if ggml_type == GGML_TYPE_BF16 {
        let expected = count * 2;
        if raw.len() != expected {
            bail!("GGUF BF16 byte mismatch: expected {expected}, got {}", raw.len());
        }
        return Ok(raw.to_vec());
    }
    let floats = dequantize_bytes_to_f32(raw, count, ggml_type)?;
    let mut output = vec![0u8; count * 2];
    output
        .par_chunks_exact_mut(2)
        .zip(floats.par_iter())
        .for_each(|(dst, &value)| {
            dst.copy_from_slice(&bf16::from_f32(value).to_le_bytes());
        });
    Ok(output)
}

fn dequantize_bytes_into_f32_seq(raw: &[u8], output: &mut [f32], ggml_type: u32) -> Result<()> {
    let count = output.len();
    let (block_elems, block_bytes) = ggml_type_geometry(ggml_type)?;
    if count % block_elems != 0 {
        bail!("Element count {count} not divisible by block size {block_elems}");
    }
    let expected_bytes = (count / block_elems) * block_bytes;
    if raw.len() != expected_bytes {
        bail!(
            "GGUF byte length mismatch for {}: expected {expected_bytes}, got {}",
            ggml_type_name(ggml_type),
            raw.len()
        );
    }
    match ggml_type {
        GGML_TYPE_F32 => {
            for (dst, src) in output.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            }
        }
        GGML_TYPE_F16 => {
            for (dst, src) in output.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = read_f16_le(src);
            }
        }
        GGML_TYPE_BF16 => {
            for (dst, src) in output.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16::from_le_bytes([src[0], src[1]]).to_f32();
            }
        }
        GGML_TYPE_Q4_0 => {
            for (dst, src) in output
                .chunks_exact_mut(QK_LEGACY)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q4_0_block(src, dst);
            }
        }
        GGML_TYPE_Q4_1 => {
            for (dst, src) in output
                .chunks_exact_mut(QK_LEGACY)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q4_1_block(src, dst);
            }
        }
        GGML_TYPE_Q5_0 => {
            for (dst, src) in output
                .chunks_exact_mut(QK_LEGACY)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q5_0_block(src, dst);
            }
        }
        GGML_TYPE_Q5_1 => {
            for (dst, src) in output
                .chunks_exact_mut(QK_LEGACY)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q5_1_block(src, dst);
            }
        }
        GGML_TYPE_Q8_0 => {
            for (dst, src) in output
                .chunks_exact_mut(QK_LEGACY)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q8_0_block(src, dst);
            }
        }
        GGML_TYPE_Q2_K => {
            for (dst, src) in output
                .chunks_exact_mut(QK_K)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q2_k_block(src, dst);
            }
        }
        GGML_TYPE_Q3_K => {
            for (dst, src) in output
                .chunks_exact_mut(QK_K)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q3_k_block(src, dst);
            }
        }
        GGML_TYPE_Q4_K => {
            for (dst, src) in output
                .chunks_exact_mut(QK_K)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q4_k_block(src, dst);
            }
        }
        GGML_TYPE_Q5_K => {
            for (dst, src) in output
                .chunks_exact_mut(QK_K)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q5_k_block(src, dst);
            }
        }
        GGML_TYPE_Q6_K => {
            for (dst, src) in output
                .chunks_exact_mut(QK_K)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_q6_k_block(src, dst);
            }
        }
        GGML_TYPE_IQ4_NL => {
            for (dst, src) in output
                .chunks_exact_mut(QK_LEGACY)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_iq4_nl_block(src, dst);
            }
        }
        GGML_TYPE_IQ4_XS => {
            for (dst, src) in output
                .chunks_exact_mut(QK_K)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_iq4_xs_block(src, dst);
            }
        }
        GGML_TYPE_MXFP4 => {
            for (dst, src) in output
                .chunks_exact_mut(QK_LEGACY)
                .zip(raw.chunks_exact(block_bytes))
            {
                dequant_mxfp4_block(src, dst);
            }
        }
        other => bail!(
            "Unsupported GGUF tensor quantization type id {other} ({})",
            ggml_type_name(other)
        ),
    }
    Ok(())
}

fn dequantize_bytes_into_bf16_seq(
    raw: &[u8],
    output: &mut [u8],
    count: usize,
    ggml_type: u32,
) -> Result<()> {
    if ggml_type == GGML_TYPE_BF16 {
        let expected = count * 2;
        if raw.len() != expected || output.len() != expected {
            bail!("GGUF BF16 byte mismatch: expected {expected}, got {}", raw.len());
        }
        output.copy_from_slice(raw);
        return Ok(());
    }
    let (block_elems, block_bytes) = ggml_type_geometry(ggml_type)?;
    if count % block_elems != 0 {
        bail!("Element count {count} not divisible by block size {block_elems}");
    }
    let expected_bytes = (count / block_elems) * block_bytes;
    if raw.len() != expected_bytes {
        bail!(
            "GGUF byte length mismatch for {}: expected {expected_bytes}, got {}",
            ggml_type_name(ggml_type),
            raw.len()
        );
    }
    // Decode into a reusable stack buffer per block to avoid heap allocation per expert slice.
    let mut block_f32 = [0.0f32; QK_K];
    let mut elem_offset = 0usize;
    match ggml_type {
        GGML_TYPE_F32 => {
            for (dst, src) in output.chunks_exact_mut(2).zip(raw.chunks_exact(4)) {
                let value = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                dst.copy_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
        }
        GGML_TYPE_F16 => {
            for (dst, src) in output.chunks_exact_mut(2).zip(raw.chunks_exact(2)) {
                dst.copy_from_slice(&bf16::from_f32(read_f16_le(src)).to_le_bytes());
            }
        }
        _ => {
            let num_blocks = count / block_elems;
            for block_idx in 0..num_blocks {
                let src = &raw[block_idx * block_bytes..(block_idx + 1) * block_bytes];
                let dst_f32 = &mut block_f32[..block_elems];
                match ggml_type {
                    GGML_TYPE_Q4_0 => dequant_q4_0_block(src, dst_f32),
                    GGML_TYPE_Q4_1 => dequant_q4_1_block(src, dst_f32),
                    GGML_TYPE_Q5_0 => dequant_q5_0_block(src, dst_f32),
                    GGML_TYPE_Q5_1 => dequant_q5_1_block(src, dst_f32),
                    GGML_TYPE_Q8_0 => dequant_q8_0_block(src, dst_f32),
                    GGML_TYPE_Q2_K => dequant_q2_k_block(src, dst_f32),
                    GGML_TYPE_Q3_K => dequant_q3_k_block(src, dst_f32),
                    GGML_TYPE_Q4_K => dequant_q4_k_block(src, dst_f32),
                    GGML_TYPE_Q5_K => dequant_q5_k_block(src, dst_f32),
                    GGML_TYPE_Q6_K => dequant_q6_k_block(src, dst_f32),
                    GGML_TYPE_IQ4_NL => dequant_iq4_nl_block(src, dst_f32),
                    GGML_TYPE_IQ4_XS => dequant_iq4_xs_block(src, dst_f32),
                    GGML_TYPE_MXFP4 => dequant_mxfp4_block(src, dst_f32),
                    other => bail!(
                        "Unsupported GGUF tensor quantization type id {other} ({})",
                        ggml_type_name(other)
                    ),
                }
                let out_slice = &mut output[elem_offset * 2..(elem_offset + block_elems) * 2];
                for (dst, &value) in out_slice.chunks_exact_mut(2).zip(dst_f32.iter()) {
                    dst.copy_from_slice(&bf16::from_f32(value).to_le_bytes());
                }
                elem_offset += block_elems;
            }
        }
    }
    Ok(())
}

/// Convert llama.cpp interleaved RoPE `[head, pair, 2, cols]` Q/K rows into HuggingFace
/// half-split `[head, 2, pair, cols]` order. Only used for `llama`/`mistral` architectures.
pub fn unpermute_rope_rows_bf16(raw: &[u8], rows: usize, cols: usize, head_dim: usize) -> Result<Vec<u8>> {
    if head_dim == 0 || head_dim % 2 != 0 || rows % head_dim != 0 {
        bail!("Invalid RoPE un-permutation geometry: rows={rows}, head_dim={head_dim}");
    }
    let row_bytes = cols * 2;
    if raw.len() != rows * row_bytes {
        bail!("RoPE un-permutation BF16 byte size mismatch");
    }
    let heads = rows / head_dim;
    let half = head_dim / 2;
    let mut output = vec![0u8; raw.len()];
    for head in 0..heads {
        let base_row = head * head_dim;
        for k in 0..half {
            let src_even = (base_row + 2 * k) * row_bytes;
            let src_odd = (base_row + 2 * k + 1) * row_bytes;
            let dst_first = (base_row + k) * row_bytes;
            let dst_second = (base_row + half + k) * row_bytes;
            output[dst_first..dst_first + row_bytes]
                .copy_from_slice(&raw[src_even..src_even + row_bytes]);
            output[dst_second..dst_second + row_bytes]
                .copy_from_slice(&raw[src_odd..src_odd + row_bytes]);
        }
    }
    Ok(output)
}

pub fn unpermute_rope_rows_f32(values: &[f32], head_dim: usize) -> Result<Vec<f32>> {
    let rows = values.len();
    if head_dim == 0 || head_dim % 2 != 0 || rows % head_dim != 0 {
        bail!("Invalid RoPE bias un-permutation geometry: len={rows}, head_dim={head_dim}");
    }
    let heads = rows / head_dim;
    let half = head_dim / 2;
    let mut output = vec![0.0f32; rows];
    for head in 0..heads {
        let base = head * head_dim;
        for k in 0..half {
            output[base + k] = values[base + 2 * k];
            output[base + half + k] = values[base + 2 * k + 1];
        }
    }
    Ok(output)
}

pub fn needs_rope_unpermute(arch: &str, hf_name: &str) -> bool {
    matches!(arch, "llama" | "mistral" | "mistral3")
        && (hf_name.ends_with(".self_attn.q_proj.weight")
            || hf_name.ends_with(".self_attn.k_proj.weight")
            || hf_name.ends_with(".self_attn.q_proj.bias")
            || hf_name.ends_with(".self_attn.k_proj.bias"))
}

pub fn gguf_to_hf_name(gguf_name: &str) -> Option<String> {
    match gguf_name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        _ => {}
    }
    let rest = gguf_name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer: usize = layer_str.parse().ok()?;
    let mapped = match suffix {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{mapped}"))
}

pub fn gguf_to_hf_name_for_arch(arch: &str, gguf_name: &str) -> Option<String> {
    if matches!(arch, "qwen35" | "qwen35moe" | "qwen3moe" | "gptoss") {
        match gguf_name {
            "token_embd.weight" => return Some("model.language_model.embed_tokens.weight".into()),
            "output_norm.weight" => return Some("model.language_model.norm.weight".into()),
            "output.weight" => return Some("lm_head.weight".into()),
            _ => {}
        }
        let rest = gguf_name.strip_prefix("blk.")?;
        let (layer_str, suffix) = rest.split_once('.')?;
        let layer: usize = layer_str.parse().ok()?;
        let mapped = match suffix {
            "attn_norm.weight" => "input_layernorm.weight",
            "post_attention_norm.weight" | "ffn_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_output.bias" => "self_attn.o_proj.bias",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_sinks.weight" | "attn_sinks" => "self_attn.sinks",
            "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
            "attn_gate.weight" => "linear_attn.in_proj_z.weight",
            "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
            "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
            "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
            "ssm_a" => "linear_attn.A_log",
            "ssm_dt.bias" => "linear_attn.dt_bias",
            "ssm_norm.weight" => "linear_attn.norm.weight",
            "ssm_out.weight" => "linear_attn.out_proj.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "ffn_gate_inp.bias" => "mlp.gate.bias",
            "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
            "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
            "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
            "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
            "ffn_gate_exps.weight" => "mlp.experts.gate_proj",
            "ffn_up_exps.weight" => "mlp.experts.up_proj",
            "ffn_down_exps.weight" => "mlp.experts.down_proj",
            "ffn_gate_up_exps.weight" => "mlp.experts.gate_up_proj",
            "ffn_gate_exps.bias" => "mlp.experts.gate_proj.bias",
            "ffn_up_exps.bias" => "mlp.experts.up_proj.bias",
            "ffn_down_exps.bias" => "mlp.experts.down_proj.bias",
            _ => return None,
        };
        return Some(format!("model.language_model.layers.{layer}.{mapped}"));
    }
    if matches!(arch, "gemma3" | "gemma4") {
        match gguf_name {
            "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
            "output_norm.weight" => return Some("model.norm.weight".into()),
            "output.weight" => return Some("lm_head.weight".into()),
            _ => {}
        }
        let rest = gguf_name.strip_prefix("blk.")?;
        let (layer_str, suffix) = rest.split_once('.')?;
        let layer: usize = layer_str.parse().ok()?;
        let mapped = match suffix {
            "attn_norm.weight" => "input_layernorm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
            "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            _ => return None,
        };
        return Some(format!("model.layers.{layer}.{mapped}"));
    }
    if arch == "phi3" {
        if let Some(rest) = gguf_name.strip_prefix("blk.") {
            if let Some((layer_str, suffix)) = rest.split_once('.') {
                if let Ok(layer) = layer_str.parse::<usize>() {
                    match suffix {
                        "attn_qkv.weight" => {
                            return Some(format!("model.layers.{layer}.self_attn.qkv_proj.weight"));
                        }
                        "ffn_up.weight" => {
                            return Some(format!("model.layers.{layer}.mlp.gate_up_proj.weight"));
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    gguf_to_hf_name(gguf_name)
}

/// Apply verified llama.cpp -> Qwen3.5Engine weight value transforms for Qwen 3.5 GGUF:
/// - Subtract 1.0 from the 5 zero-centered RMSNorms because GGUF pre-adds +1.0 and
///   `qwen35.cuh::load_tensor` adds +1.0 again (`ssm_norm.weight` stays untouched).
/// - Convert `ssm_a = -exp(A_log)` back to `A_log = ln(-ssm_a)`.
pub fn transform_qwen35_gguf_f32(arch: &str, hf_name: &str, values: &mut [f32]) -> Result<()> {
    if !matches!(arch, "qwen35" | "qwen35moe") {
        return Ok(());
    }
    let is_zero_centered_norm = hf_name == "model.language_model.norm.weight"
        || hf_name == "model.norm.weight"
        || hf_name.ends_with(".input_layernorm.weight")
        || hf_name.ends_with(".post_attention_layernorm.weight")
        || hf_name.ends_with(".self_attn.q_norm.weight")
        || hf_name.ends_with(".self_attn.k_norm.weight");
    if is_zero_centered_norm {
        for value in values.iter_mut() {
            *value -= 1.0;
        }
        return Ok(());
    }
    if hf_name.ends_with(".linear_attn.A_log") {
        for value in values.iter_mut() {
            if !value.is_finite() || *value >= 0.0 {
                bail!(
                    "Invalid Qwen 3.5 GGUF ssm_a value {value} in `{hf_name}` (expected finite negative float)"
                );
            }
            *value = (-*value).ln();
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35HeadLayout {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_head_dim: usize,
    pub val_head_dim: usize,
    pub conv_kernel: usize,
}

impl Qwen35HeadLayout {
    fn group_ratio(&self) -> Option<usize> {
        if self.num_k_heads > 0
            && self.num_v_heads > self.num_k_heads
            && self.num_v_heads % self.num_k_heads == 0
        {
            Some(self.num_v_heads / self.num_k_heads)
        } else {
            None
        }
    }

    fn map_gguf_to_hf_head(&self, gg_head: usize, ratio: usize) -> usize {
        (gg_head % self.num_k_heads) * ratio + (gg_head / self.num_k_heads)
    }
}

pub fn qwen35_head_layout_from_file(file: &GgufFile) -> Result<Option<Qwen35HeadLayout>> {
    let arch = file.architecture()?;
    if !matches!(arch, "qwen35" | "qwen35moe") {
        return Ok(None);
    }
    let num_k_heads = file
        .get_meta_usize(&format!("{arch}.ssm.group_count"))
        .with_context(|| format!("GGUF missing `{arch}.ssm.group_count`"))?;
    let num_v_heads = file
        .get_meta_usize(&format!("{arch}.ssm.time_step_rank"))
        .with_context(|| format!("GGUF missing `{arch}.ssm.time_step_rank`"))?;
    let key_head_dim = file
        .get_meta_usize(&format!("{arch}.ssm.state_size"))
        .with_context(|| format!("GGUF missing `{arch}.ssm.state_size`"))?;
    let inner_size = file
        .get_meta_usize(&format!("{arch}.ssm.inner_size"))
        .with_context(|| format!("GGUF missing `{arch}.ssm.inner_size`"))?;
    if num_v_heads == 0 || inner_size % num_v_heads != 0 {
        bail!(
            "Invalid Qwen 3.5 GGUF ssm dimensions: inner_size={inner_size}, time_step_rank={num_v_heads}"
        );
    }
    let val_head_dim = inner_size / num_v_heads;
    let conv_kernel = file.get_meta_usize(&format!("{arch}.ssm.conv_kernel")).unwrap_or(4);
    Ok(Some(Qwen35HeadLayout {
        num_k_heads,
        num_v_heads,
        key_head_dim,
        val_head_dim,
        conv_kernel,
    }))
}

fn unpermute_v_head_blocks<T: Copy>(
    slice: &mut [T],
    block_len: usize,
    layout: &Qwen35HeadLayout,
    ratio: usize,
    label: &str,
) -> Result<()> {
    let expected = layout.num_v_heads * block_len;
    if slice.len() != expected {
        bail!("Unexpected Qwen 3.5 tensor length for `{label}`: got {}, expected {expected}", slice.len());
    }
    let src = slice.to_vec();
    for gg_head in 0..layout.num_v_heads {
        let hf_head = layout.map_gguf_to_hf_head(gg_head, ratio);
        let src_off = gg_head * block_len;
        let dst_off = hf_head * block_len;
        slice[dst_off..dst_off + block_len].copy_from_slice(&src[src_off..src_off + block_len]);
    }
    Ok(())
}

fn unpermute_v_head_cols<T: Copy>(
    matrix: &mut [T],
    rows: usize,
    cols: usize,
    layout: &Qwen35HeadLayout,
    ratio: usize,
    label: &str,
) -> Result<()> {
    let val_dim = layout.num_v_heads * layout.val_head_dim;
    if cols != val_dim || matrix.len() != rows * cols {
        bail!(
            "Unexpected Qwen 3.5 out_proj shape for `{label}`: rows={rows} cols={cols} len={} (expected val_dim={val_dim})",
            matrix.len()
        );
    }
    let mut row_src = vec![matrix[0]; cols];
    for row in 0..rows {
        let row_off = row * cols;
        row_src.copy_from_slice(&matrix[row_off..row_off + cols]);
        for gg_head in 0..layout.num_v_heads {
            let hf_head = layout.map_gguf_to_hf_head(gg_head, ratio);
            let src_col = gg_head * layout.val_head_dim;
            let dst_col = hf_head * layout.val_head_dim;
            matrix[row_off + dst_col..row_off + dst_col + layout.val_head_dim]
                .copy_from_slice(&row_src[src_col..src_col + layout.val_head_dim]);
        }
    }
    Ok(())
}

fn unpermute_qwen35_v_heads_typed<T: Copy>(
    hf_name: &str,
    data: &mut [T],
    rows: usize,
    cols: usize,
    layout: &Qwen35HeadLayout,
    elem_per_val: usize,
) -> Result<()> {
    let Some(ratio) = layout.group_ratio() else {
        return Ok(());
    };
    let key_dim = layout.num_k_heads * layout.key_head_dim;
    let val_dim = layout.num_v_heads * layout.val_head_dim;
    let conv_dim = 2 * key_dim + val_dim;

    if hf_name.ends_with(".linear_attn.A_log") || hf_name.ends_with(".linear_attn.dt_bias") {
        return unpermute_v_head_blocks(data, elem_per_val, layout, ratio, hf_name);
    }
    if hf_name.ends_with(".linear_attn.conv1d.weight") {
        if rows != conv_dim || cols != layout.conv_kernel {
            bail!(
                "Unexpected Qwen 3.5 conv1d shape for `{hf_name}`: [{rows}, {cols}] vs conv_dim={conv_dim} conv_kernel={}",
                layout.conv_kernel
            );
        }
        let v_start = 2 * key_dim * cols * elem_per_val;
        return unpermute_v_head_blocks(
            &mut data[v_start..],
            layout.val_head_dim * cols * elem_per_val,
            layout,
            ratio,
            hf_name,
        );
    }
    if hf_name.ends_with(".linear_attn.in_proj_a.weight")
        || hf_name.ends_with(".linear_attn.in_proj_b.weight")
    {
        if rows != layout.num_v_heads {
            bail!(
                "Unexpected Qwen 3.5 gate proj rows for `{hf_name}`: {rows} vs {}",
                layout.num_v_heads
            );
        }
        return unpermute_v_head_blocks(data, cols * elem_per_val, layout, ratio, hf_name);
    }
    if hf_name.ends_with(".linear_attn.in_proj_z.weight") {
        if rows != val_dim {
            bail!("Unexpected Qwen 3.5 in_proj_z rows for `{hf_name}`: {rows} vs {val_dim}");
        }
        return unpermute_v_head_blocks(
            data,
            layout.val_head_dim * cols * elem_per_val,
            layout,
            ratio,
            hf_name,
        );
    }
    if hf_name.ends_with(".linear_attn.in_proj_qkv.weight") {
        if rows != conv_dim {
            bail!("Unexpected Qwen 3.5 in_proj_qkv rows for `{hf_name}`: {rows} vs {conv_dim}");
        }
        let v_start = 2 * key_dim * cols * elem_per_val;
        return unpermute_v_head_blocks(
            &mut data[v_start..],
            layout.val_head_dim * cols * elem_per_val,
            layout,
            ratio,
            hf_name,
        );
    }
    if hf_name.ends_with(".linear_attn.out_proj.weight") {
        if elem_per_val == 1 {
            return unpermute_v_head_cols(data, rows, cols, layout, ratio, hf_name);
        }
        if cols != val_dim || data.len() != rows * cols * elem_per_val {
            bail!(
                "Unexpected Qwen 3.5 out_proj byte shape for `{hf_name}`: rows={rows} cols={cols} len={}",
                data.len()
            );
        }
        let row_elems = cols * elem_per_val;
        let block_elems = layout.val_head_dim * elem_per_val;
        let mut row_src = vec![data[0]; row_elems];
        for row in 0..rows {
            let row_off = row * row_elems;
            row_src.copy_from_slice(&data[row_off..row_off + row_elems]);
            for gg_head in 0..layout.num_v_heads {
                let hf_head = layout.map_gguf_to_hf_head(gg_head, ratio);
                let src_off = gg_head * block_elems;
                let dst_off = hf_head * block_elems;
                data[row_off + dst_off..row_off + dst_off + block_elems]
                    .copy_from_slice(&row_src[src_off..src_off + block_elems]);
            }
        }
        return Ok(());
    }
    Ok(())
}

/// Un-permute llama.cpp Gated DeltaNet V-heads (`[ratio, num_k_heads, ...]`)
/// back to HuggingFace order (`[num_k_heads, ratio, ...]`) for F32 tensors.
pub fn unpermute_qwen35_v_heads_f32(
    hf_name: &str,
    values: &mut [f32],
    rows: usize,
    cols: usize,
    layout: &Qwen35HeadLayout,
) -> Result<()> {
    unpermute_qwen35_v_heads_typed(hf_name, values, rows, cols, layout, 1)
}

/// Un-permute llama.cpp Gated DeltaNet V-heads (`[ratio, num_k_heads, ...]`)
/// back to HuggingFace order (`[num_k_heads, ratio, ...]`) for raw BF16 matrices.
pub fn unpermute_qwen35_v_heads_bf16(
    hf_name: &str,
    raw_bf16: &mut [u8],
    rows: usize,
    cols: usize,
    layout: &Qwen35HeadLayout,
) -> Result<()> {
    unpermute_qwen35_v_heads_typed(hf_name, raw_bf16, rows, cols, layout, 2)
}

pub fn read_config_value_from_file(file: &GgufFile) -> Result<Value> {
    let arch = file.architecture()?;
    if !matches!(
        arch,
        "llama" | "mistral" | "qwen2" | "qwen3" | "qwen35" | "qwen35moe" | "qwen3moe" | "gptoss" | "gemma3" | "gemma4" | "gemma-embedding" | "modern-bert" | "bert" | "phi3" | "mistral3"
    ) {
        bail!(
            "Unsupported GGUF architecture `{arch}` (supported: llama, mistral, qwen2, qwen3, qwen35, qwen35moe, qwen3moe, gptoss, gemma3, gemma4, gemma-embedding, modern-bert, bert, phi3, mistral3)"
        );
    }
    let hidden_size = file
        .get_meta_usize(&format!("{arch}.embedding_length"))
        .with_context(|| format!("GGUF missing `{arch}.embedding_length`"))?;
    let is_qwen35_moe = arch == "qwen35moe";
    let intermediate_size = if is_qwen35_moe {
        file.get_meta_usize(&format!("{arch}.expert_shared_feed_forward_length"))
            .or_else(|| file.get_meta_usize(&format!("{arch}.feed_forward_length")))
            .with_context(|| format!("GGUF missing `{arch}.expert_shared_feed_forward_length`"))?
    } else {
        file.get_meta_usize(&format!("{arch}.feed_forward_length"))
            .with_context(|| format!("GGUF missing `{arch}.feed_forward_length`"))?
    };
    let num_hidden_layers = file
        .get_meta_usize(&format!("{arch}.block_count"))
        .with_context(|| format!("GGUF missing `{arch}.block_count`"))?;
    let num_attention_heads = file
        .get_meta_usize(&format!("{arch}.attention.head_count"))
        .with_context(|| format!("GGUF missing `{arch}.attention.head_count`"))?;
    let num_key_value_heads = file
        .get_meta_usize(&format!("{arch}.attention.head_count_kv"))
        .unwrap_or(num_attention_heads);
    let head_dim = file
        .get_meta_usize(&format!("{arch}.attention.key_length"))
        .unwrap_or(hidden_size / num_attention_heads);
    let rms_norm_eps = file
        .get_meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-5);
    let rope_theta = file
        .get_meta_f64(&format!("{arch}.rope.freq_base"))
        .unwrap_or(10000.0);
    let max_position_embeddings = file
        .get_meta_usize(&format!("{arch}.context_length"))
        .unwrap_or(4096);
    let vocab_size = file
        .tensors
        .get("token_embd.weight")
        .and_then(|info| info.dims.get(1).copied())
        .map(|dim| dim as usize)
        .or_else(|| {
            file.metadata
                .get("tokenizer.ggml.tokens")
                .and_then(GgufValue::as_string_slice)
                .map(|tokens| tokens.len())
        })
        .context("GGUF missing `token_embd.weight` and `tokenizer.ggml.tokens`")?;
    let tie_word_embeddings = !file.tensors.contains_key("output.weight");
    let mut eos_ids: Vec<usize> = Vec::new();
    if let Some(eos) = file.get_meta_usize("tokenizer.ggml.eos_token_id") {
        eos_ids.push(eos);
    }
    if let Some(eot) = file.get_meta_usize("tokenizer.ggml.eot_token_id") {
        if !eos_ids.contains(&eot) {
            eos_ids.push(eot);
        }
    }
    let mut object = Map::new();
    if matches!(arch, "qwen35" | "qwen35moe") {
        let rotary_dim = file
            .get_meta_usize(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(head_dim / 4);
        let partial_rotary_factor = (rotary_dim as f64) / (head_dim as f64);
        let linear_conv_kernel_dim = file
            .get_meta_usize(&format!("{arch}.ssm.conv_kernel"))
            .unwrap_or(4);
        let linear_key_head_dim = file
            .get_meta_usize(&format!("{arch}.ssm.state_size"))
            .with_context(|| format!("GGUF missing `{arch}.ssm.state_size`"))?;
        let linear_num_key_heads = file
            .get_meta_usize(&format!("{arch}.ssm.group_count"))
            .with_context(|| format!("GGUF missing `{arch}.ssm.group_count`"))?;
        let linear_num_value_heads = file
            .get_meta_usize(&format!("{arch}.ssm.time_step_rank"))
            .with_context(|| format!("GGUF missing `{arch}.ssm.time_step_rank`"))?;
        let inner_size = file
            .get_meta_usize(&format!("{arch}.ssm.inner_size"))
            .with_context(|| format!("GGUF missing `{arch}.ssm.inner_size`"))?;
        if linear_num_value_heads == 0 || inner_size % linear_num_value_heads != 0 {
            bail!(
                "Invalid Qwen 3.5 GGUF ssm dimensions: inner_size={inner_size}, time_step_rank={linear_num_value_heads}"
            );
        }
        let linear_value_head_dim = inner_size / linear_num_value_heads;
        let interval = file
            .get_meta_usize(&format!("{arch}.full_attention_interval"))
            .unwrap_or(4);
        let layer_types: Vec<&'static str> = (0..num_hidden_layers)
            .map(|layer| {
                if file.tensors.contains_key(&format!("blk.{layer}.attn_q.weight")) {
                    "full_attention"
                } else if file.tensors.contains_key(&format!("blk.{layer}.attn_qkv.weight")) {
                    "linear_attention"
                } else if interval > 0 && (layer + 1) % interval == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        if is_qwen35_moe {
            let num_experts = file
                .get_meta_usize("qwen35moe.expert_count")
                .context("GGUF missing `qwen35moe.expert_count`")?;
            let num_experts_per_tok = file
                .get_meta_usize("qwen35moe.expert_used_count")
                .context("GGUF missing `qwen35moe.expert_used_count`")?;
            let moe_intermediate_size = file
                .get_meta_usize("qwen35moe.expert_feed_forward_length")
                .context("GGUF missing `qwen35moe.expert_feed_forward_length`")?;
            let shared_expert_intermediate_size = intermediate_size;
            object.insert("model_type".into(), json!("qwen3_5_moe_text"));
            object.insert("num_experts".into(), json!(num_experts));
            object.insert("num_experts_per_tok".into(), json!(num_experts_per_tok));
            object.insert("moe_intermediate_size".into(), json!(moe_intermediate_size));
            object.insert(
                "shared_expert_intermediate_size".into(),
                json!(shared_expert_intermediate_size),
            );
        } else {
            object.insert("model_type".into(), json!("qwen3_5_text"));
            object.insert("intermediate_size".into(), json!(intermediate_size));
        }
        object.insert("hidden_size".into(), json!(hidden_size));
        object.insert("num_hidden_layers".into(), json!(num_hidden_layers));
        object.insert("num_attention_heads".into(), json!(num_attention_heads));
        object.insert("num_key_value_heads".into(), json!(num_key_value_heads));
        object.insert("head_dim".into(), json!(head_dim));
        object.insert("rms_norm_eps".into(), json!(rms_norm_eps));
        object.insert(
            "rope_parameters".into(),
            json!({
                "rope_theta": rope_theta,
                "partial_rotary_factor": partial_rotary_factor,
            }),
        );
        object.insert(
            "max_position_embeddings".into(),
            json!(max_position_embeddings),
        );
        object.insert("vocab_size".into(), json!(vocab_size));
        object.insert("tie_word_embeddings".into(), json!(tie_word_embeddings));
        object.insert("linear_conv_kernel_dim".into(), json!(linear_conv_kernel_dim));
        object.insert("linear_num_key_heads".into(), json!(linear_num_key_heads));
        object.insert("linear_num_value_heads".into(), json!(linear_num_value_heads));
        object.insert("linear_key_head_dim".into(), json!(linear_key_head_dim));
        object.insert("linear_value_head_dim".into(), json!(linear_value_head_dim));
        object.insert("full_attention_interval".into(), json!(interval));
        object.insert("layer_types".into(), json!(layer_types));
        if let Some(bos) = file.get_meta_usize("tokenizer.ggml.bos_token_id") {
            object.insert("bos_token_id".into(), json!(bos));
        }
        if eos_ids.len() == 1 {
            object.insert("eos_token_id".into(), json!(eos_ids[0]));
        } else if eos_ids.len() > 1 {
            object.insert("eos_token_id".into(), json!(eos_ids));
        }
        return Ok(Value::Object(object));
    }
    let sliding_window = file
        .get_meta_usize(&format!("{arch}.attention.sliding_window"))
        .filter(|&window| window > 0 && window < max_position_embeddings);
    if matches!(arch, "qwen3moe" | "gptoss") {
        let model_type = if arch == "qwen3moe" { "qwen3_moe" } else { "gpt_oss" };
        let num_experts = file
            .get_meta_usize(&format!("{arch}.expert_count"))
            .with_context(|| format!("GGUF missing `{arch}.expert_count`"))?;
        let num_experts_per_tok = file
            .get_meta_usize(&format!("{arch}.expert_used_count"))
            .with_context(|| format!("GGUF missing `{arch}.expert_used_count`"))?;
        let moe_intermediate_size = file
            .get_meta_usize(&format!("{arch}.expert_feed_forward_length"))
            .unwrap_or(intermediate_size);
        object.insert("model_type".into(), json!(model_type));
        object.insert("hidden_size".into(), json!(hidden_size));
        object.insert("num_hidden_layers".into(), json!(num_hidden_layers));
        object.insert("num_attention_heads".into(), json!(num_attention_heads));
        object.insert("num_key_value_heads".into(), json!(num_key_value_heads));
        object.insert("head_dim".into(), json!(head_dim));
        object.insert("rms_norm_eps".into(), json!(rms_norm_eps));
        object.insert("rope_theta".into(), json!(rope_theta));
        object.insert("max_position_embeddings".into(), json!(max_position_embeddings));
        object.insert("vocab_size".into(), json!(vocab_size));
        object.insert("tie_word_embeddings".into(), json!(tie_word_embeddings));
        object.insert("num_experts".into(), json!(num_experts));
        object.insert("num_experts_per_tok".into(), json!(num_experts_per_tok));
        object.insert("moe_intermediate_size".into(), json!(moe_intermediate_size));
        if let Some(window) = sliding_window {
            object.insert("sliding_window".into(), json!(window));
        }
        if let Some(bos) = file.get_meta_usize("tokenizer.ggml.bos_token_id") {
            object.insert("bos_token_id".into(), json!(bos));
        }
        if eos_ids.len() == 1 {
            object.insert("eos_token_id".into(), json!(eos_ids[0]));
        } else if eos_ids.len() > 1 {
            object.insert("eos_token_id".into(), json!(eos_ids));
        }
        return Ok(Value::Object(object));
    }
    let model_type = if arch == "llama" && sliding_window.is_some() {
        "mistral"
    } else if arch == "gemma3" {
        "gemma3_text"
    } else {
        arch
    };
    let hidden_act = if matches!(arch, "gemma3" | "gemma4") {
        "gelu_pytorch_tanh"
    } else {
        "silu"
    };
    let has_qkv_bias = file.tensors.contains_key("blk.0.attn_q.bias");
    object.insert("model_type".into(), json!(model_type));
    object.insert("hidden_act".into(), json!(hidden_act));
    object.insert("hidden_size".into(), json!(hidden_size));
    object.insert("intermediate_size".into(), json!(intermediate_size));
    object.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    object.insert("num_attention_heads".into(), json!(num_attention_heads));
    object.insert("num_key_value_heads".into(), json!(num_key_value_heads));
    object.insert("head_dim".into(), json!(head_dim));
    object.insert("rms_norm_eps".into(), json!(rms_norm_eps));
    object.insert("rope_theta".into(), json!(rope_theta));
    if let Some(scaling_type) = file.get_meta_str(&format!("{arch}.rope.scaling.type")) {
        let mut scaling_obj = Map::new();
        scaling_obj.insert("rope_type".into(), json!(scaling_type));
        if let Some(factor) = file.get_meta_f64(&format!("{arch}.rope.scaling.factor")) {
            scaling_obj.insert("factor".into(), json!(factor));
        }
        if let Some(orig) = file.get_meta_usize(&format!("{arch}.rope.scaling.original_context_length")) {
            scaling_obj.insert("original_max_position_embeddings".into(), json!(orig));
        }
        object.insert("rope_scaling".into(), Value::Object(scaling_obj));
    }
    object.insert(
        "max_position_embeddings".into(),
        json!(max_position_embeddings),
    );
    object.insert("vocab_size".into(), json!(vocab_size));
    object.insert("tie_word_embeddings".into(), json!(tie_word_embeddings));
    object.insert("initializer_range".into(), json!(0.02));
    if has_qkv_bias {
        object.insert("attention_bias".into(), json!(false));
    }
    if let Some(window) = sliding_window {
        object.insert("sliding_window".into(), json!(window));
    }
    if let Some(bos) = file.get_meta_usize("tokenizer.ggml.bos_token_id") {
        object.insert("bos_token_id".into(), json!(bos));
    }
    if eos_ids.len() == 1 {
        object.insert("eos_token_id".into(), json!(eos_ids[0]));
    } else if eos_ids.len() > 1 {
        object.insert("eos_token_id".into(), json!(eos_ids));
    }
    Ok(Value::Object(object))
}

pub fn read_config_value(path: &Path) -> Result<Value> {
    let file = GgufFile::open(path)?;
    read_config_value_from_file(&file)
}

pub fn read_chat_template(path: &Path) -> Option<String> {
    let file = GgufFile::open(path).ok()?;
    file.get_meta_str("tokenizer.chat_template")
        .map(String::from)
}

fn byte_level_regex(pre_tokenizer: Option<&str>) -> &'static str {
    match pre_tokenizer {
        Some("llama-bpe") | Some("llama3") => {
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        }
        _ => {
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        }
    }
}

pub fn synthesize_tokenizer_json(file: &GgufFile) -> Result<Value> {
    let model_kind = file
        .get_meta_str("tokenizer.ggml.model")
        .unwrap_or("gpt2");
    let tokens = file
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_string_slice)
        .context("GGUF missing `tokenizer.ggml.tokens`")?;
    let merges = file
        .metadata
        .get("tokenizer.ggml.merges")
        .and_then(GgufValue::as_string_slice)
        .unwrap_or(&[]);
    let token_types = file
        .metadata
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_i32_slice);
    let token_types_u32 = file
        .metadata
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_u32_slice);
    let pre_kind = file.get_meta_str("tokenizer.ggml.pre");

    let mut vocab = Map::with_capacity(tokens.len());
    let mut added_tokens = Vec::<Value>::new();
    for (index, token) in tokens.iter().enumerate() {
        vocab.insert(token.clone(), json!(index));
        let token_type = token_types
            .and_then(|slice| slice.get(index).copied())
            .or_else(|| token_types_u32.and_then(|slice| slice.get(index).map(|&v| v as i32)))
            .unwrap_or(1);
        if matches!(token_type, 3 | 4) {
            added_tokens.push(json!({
                "id": index,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": token_type == 3
            }));
        }
    }

    let unk_token = file
        .get_meta_usize("tokenizer.ggml.unknown_token_id")
        .and_then(|id| tokens.get(id))
        .map(|text| json!(text))
        .unwrap_or(Value::Null);

    match model_kind {
        "gpt2" => {
            let pattern = byte_level_regex(pre_kind);
            Ok(json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added_tokens,
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        {
                            "type": "Split",
                            "pattern": { "Regex": pattern },
                            "behavior": "Isolated",
                            "invert": false
                        },
                        {
                            "type": "ByteLevel",
                            "add_prefix_space": false,
                            "trim_offsets": true,
                            "use_regex": false
                        }
                    ]
                },
                "post_processor": null,
                "decoder": {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                },
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": unk_token,
                    "continuing_subword_prefix": null,
                    "end_of_word_suffix": null,
                    "fuse_unk": false,
                    "byte_fallback": false,
                    "vocab": vocab,
                    "merges": merges
                }
            }))
        }
        "llama" => {
            let add_space_prefix = file
                .metadata
                .get("tokenizer.ggml.add_space_prefix")
                .and_then(|value| match value {
                    GgufValue::Bool(flag) => Some(*flag),
                    _ => None,
                })
                .unwrap_or(true);
            let prepend_scheme = if add_space_prefix { "always" } else { "never" };
            Ok(json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added_tokens,
                "normalizer": {
                    "type": "Sequence",
                    "normalizers": [
                        { "type": "Prepend", "prepend": "▁" },
                        { "type": "Replace", "pattern": { "String": " " }, "content": "▁" }
                    ]
                },
                "pre_tokenizer": {
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": prepend_scheme
                },
                "post_processor": null,
                "decoder": {
                    "type": "Sequence",
                    "decoders": [
                        { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
                        { "type": "ByteFallback" },
                        { "type": "Fuse" },
                        { "type": "Strip", "content": " ", "start": 1, "stop": 0 }
                    ]
                },
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": unk_token,
                    "continuing_subword_prefix": null,
                    "end_of_word_suffix": null,
                    "fuse_unk": true,
                    "byte_fallback": true,
                    "vocab": vocab,
                    "merges": merges
                }
            }))
        }
        other => bail!(
            "Unsupported GGUF tokenizer model `{other}` (supported: gpt2, llama)"
        ),
    }
}

pub fn load_tokenizer_from_file(file: &GgufFile) -> Result<Tokenizer> {
    let payload = synthesize_tokenizer_json(file)?;
    let serialized = serde_json::to_vec(&payload)?;
    Tokenizer::from_bytes(&serialized)
        .map_err(|error| anyhow::anyhow!("Failed to build tokenizer from GGUF: {error}"))
}

pub fn load_tokenizer(path: &Path) -> Result<Tokenizer> {
    let file = GgufFile::open(path)?;
    load_tokenizer_from_file(&file)
}

/// Maps every HF tensor name present in the GGUF file back to its `GgufTensorInfo`.
pub fn hf_tensor_map(file: &GgufFile) -> HashMap<String, &GgufTensorInfo> {
    let arch = file.architecture().unwrap_or("");
    let mut map = HashMap::with_capacity(file.tensors.len());
    for (gguf_name, info) in &file.tensors {
        if let Some(hf_name) = gguf_to_hf_name_for_arch(arch, gguf_name) {
            map.insert(hf_name, info);
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse_config, resolve_lora_targets_slice};
    use crate::decoder::{Decoder, DecoderOptions};
    use crate::pack::{pack_model, read_quant_config, PackArgs};
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;

    fn write_string(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }

    fn write_kv_str(out: &mut Vec<u8>, key: &str, value: &str) {
        write_string(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        write_string(out, value);
    }

    fn write_kv_u32(out: &mut Vec<u8>, key: &str, value: u32) {
        write_string(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn write_kv_f32(out: &mut Vec<u8>, key: &str, value: f32) {
        write_string(out, key);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn write_kv_str_array(out: &mut Vec<u8>, key: &str, items: &[String]) {
        write_string(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            write_string(out, item);
        }
    }

    fn write_kv_i32_array(out: &mut Vec<u8>, key: &str, items: &[i32]) {
        write_string(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            out.extend_from_slice(&item.to_le_bytes());
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "swage-gguf-test-{label}-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        for (index, (&lhs, &rhs)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (lhs - rhs).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= tol,
                "{label}[{index}]: got {lhs}, expected {rhs} (diff={diff} > {tol})"
            );
        }
        assert!(max_diff <= tol);
    }

    #[test]
    fn dequantizers_match_ggml_reference_formulas() {
        // F32
        let f32_src = [1.25f32, -2.5, 0.0, 3.75];
        let mut f32_bytes = Vec::new();
        for value in f32_src {
            f32_bytes.extend_from_slice(&value.to_le_bytes());
        }
        assert_close(
            &dequantize_bytes_to_f32(&f32_bytes, 4, GGML_TYPE_F32).unwrap(),
            &f32_src,
            1e-6,
            "F32",
        );

        // F16
        let mut f16_bytes = Vec::new();
        for value in f32_src {
            f16_bytes.extend_from_slice(&f16::from_f32(value).to_le_bytes());
        }
        assert_close(
            &dequantize_bytes_to_f32(&f16_bytes, 4, GGML_TYPE_F16).unwrap(),
            &f32_src,
            1e-3,
            "F16",
        );

        // BF16
        let mut bf16_bytes = Vec::new();
        for value in f32_src {
            bf16_bytes.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
        }
        assert_close(
            &dequantize_bytes_to_f32(&bf16_bytes, 4, GGML_TYPE_BF16).unwrap(),
            &f32_src,
            1e-2,
            "BF16",
        );

        // Q4_0: d=0.5, byte[0] = (10 << 4) | 3 => lo=-5 (-2.5), hi=+2 (+1.0)
        let mut q4_0 = vec![0u8; 18];
        q4_0[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q4_0[2] = (10 << 4) | 3;
        let out = dequantize_bytes_to_f32(&q4_0, 32, GGML_TYPE_Q4_0).unwrap();
        assert!((out[0] - (-2.5)).abs() < 1e-5);
        assert!((out[16] - 1.0).abs() < 1e-5);

        // Q4_1: d=0.5, m=-1.0, byte[0] = (6 << 4) | 4 => lo=1.0, hi=2.0
        let mut q4_1 = vec![0u8; 20];
        q4_1[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q4_1[2..4].copy_from_slice(&f16::from_f32(-1.0).to_le_bytes());
        q4_1[4] = (6 << 4) | 4;
        let out = dequantize_bytes_to_f32(&q4_1, 32, GGML_TYPE_Q4_1).unwrap();
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[16] - 2.0).abs() < 1e-5);

        // Q5_0: d=1.0, qh bit 0 = 1 (lo +16), bit 16 = 0; byte[0] = (1 << 4) | 2 => lo=18-16=2, hi=1-16=-15
        let mut q5_0 = vec![0u8; 22];
        q5_0[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q5_0[2..6].copy_from_slice(&1u32.to_le_bytes());
        q5_0[6] = (1 << 4) | 2;
        let out = dequantize_bytes_to_f32(&q5_0, 32, GGML_TYPE_Q5_0).unwrap();
        assert!((out[0] - 2.0).abs() < 1e-5);
        assert!((out[16] - (-15.0)).abs() < 1e-5);

        // Q5_1: d=0.5, m=1.0, qh bit 16 = 1; byte[0] = (2 << 4) | 4 => lo=3.0, hi=10.0
        let mut q5_1 = vec![0u8; 24];
        q5_1[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q5_1[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q5_1[4..8].copy_from_slice(&(1u32 << 16).to_le_bytes());
        q5_1[8] = (2 << 4) | 4;
        let out = dequantize_bytes_to_f32(&q5_1, 32, GGML_TYPE_Q5_1).unwrap();
        assert!((out[0] - 3.0).abs() < 1e-5);
        assert!((out[16] - 10.0).abs() < 1e-5);

        // Q8_0: d=0.25, q[0]=-4 (-1.0), q[31]=8 (2.0)
        let mut q8_0 = vec![0u8; 34];
        q8_0[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        q8_0[2] = (-4i8) as u8;
        q8_0[33] = 8u8;
        let out = dequantize_bytes_to_f32(&q8_0, 32, GGML_TYPE_Q8_0).unwrap();
        assert!((out[0] - (-1.0)).abs() < 1e-5);
        assert!((out[31] - 2.0).abs() < 1e-5);

        // Q2_K: d=1.0, dmin=0.5, scales[0] = (1 << 4) | 3 (sc=3, m=1), q[0]=2 => 3*2 - 0.5 = 5.5
        let mut q2_k = vec![0u8; 84];
        q2_k[0] = (1 << 4) | 3;
        q2_k[16] = 2;
        q2_k[80..82].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q2_k[82..84].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        let out = dequantize_bytes_to_f32(&q2_k, 256, GGML_TYPE_Q2_K).unwrap();
        assert!((out[0] - 5.5).abs() < 1e-4);
        assert!((out[1] - (-0.5)).abs() < 1e-4);

        // Q3_K: d=0.5, scale[0]=34 (34-32=2), hmask[0]=1 (no -4), q[0]=3 => 0.5*2*3 = 3.0; hmask[1]=0 => 0.5*2*(-4) = -4.0
        let mut q3_k = vec![0u8; 110];
        q3_k[0] = 1;
        q3_k[32] = 3;
        q3_k[96] = 34 & 0x0F;
        q3_k[104] = (34 >> 4) & 0x03;
        q3_k[108..110].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        let out = dequantize_bytes_to_f32(&q3_k, 256, GGML_TYPE_Q3_K).unwrap();
        assert!((out[0] - 3.0).abs() < 1e-4);
        assert!((out[1] - (-4.0)).abs() < 1e-4);

        // Q4_K: d=0.5, dmin=0.25, scales[0]=4, scales[4]=2, scales[1]=6, scales[5]=0, qs[0]=(5<<4)|3
        // out[0] = 0.5*4*3 - 0.25*2 = 5.5, out[32] = 0.5*6*5 = 15.0
        let mut q4_k = vec![0u8; 144];
        q4_k[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q4_k[2..4].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        q4_k[4] = 4;
        q4_k[5] = 6;
        q4_k[8] = 2;
        q4_k[16] = (5 << 4) | 3;
        let out = dequantize_bytes_to_f32(&q4_k, 256, GGML_TYPE_Q4_K).unwrap();
        assert!((out[0] - 5.5).abs() < 1e-4);
        assert!((out[32] - 15.0).abs() < 1e-4);

        // Q5_K: d=0.5, dmin=0.0, scales[0]=2, scales[1]=1, qh[0]=0x03, qs[0]=(1<<4)|3
        // out[0] = 0.5*2*(3+16) = 19.0, out[32] = 0.5*1*(1+16) = 8.5
        let mut q5_k = vec![0u8; 176];
        q5_k[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q5_k[4] = 2;
        q5_k[5] = 1;
        q5_k[16] = 0x03;
        q5_k[48] = (1 << 4) | 3;
        let out = dequantize_bytes_to_f32(&q5_k, 256, GGML_TYPE_Q5_K).unwrap();
        assert!((out[0] - 19.0).abs() < 1e-4);
        assert!((out[32] - 8.5).abs() < 1e-4);

        // Q6_K: d=0.5, scales[0]=2, ql[0]=5, qh[0]=1 => q1 = (5 | 16) - 32 = -11 => 0.5*2*(-11) = -11.0
        let mut q6_k = vec![0u8; 210];
        q6_k[0] = 5;
        q6_k[128] = 1;
        q6_k[192] = 2;
        q6_k[208..210].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        let out = dequantize_bytes_to_f32(&q6_k, 256, GGML_TYPE_Q6_K).unwrap();
        assert!((out[0] - (-11.0)).abs() < 1e-4);

        // IQ4_NL: d=0.5, byte[0] = (15 << 4) | 0 => lo=-127*0.5=-63.5, hi=113*0.5=56.5
        let mut iq4_nl = vec![0u8; 18];
        iq4_nl[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        iq4_nl[2] = (15 << 4) | 0;
        let out = dequantize_bytes_to_f32(&iq4_nl, 32, GGML_TYPE_IQ4_NL).unwrap();
        assert!((out[0] - (-63.5)).abs() < 1e-4);
        assert!((out[16] - 56.5).abs() < 1e-4);

        // IQ4_XS: d=0.5, sub 0 scale = 34 (34-32=2) => dl=1.0, byte[0] = (8 << 4) | 7 => lo=-10, hi=1
        let mut iq4_xs = vec![0u8; 136];
        iq4_xs[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        iq4_xs[2..4].copy_from_slice(&2u16.to_le_bytes());
        iq4_xs[4] = 2;
        iq4_xs[8] = (8 << 4) | 7;
        let out = dequantize_bytes_to_f32(&iq4_xs, 256, GGML_TYPE_IQ4_XS).unwrap();
        assert!((out[0] - (-10.0)).abs() < 1e-4);
        assert!((out[16] - 1.0).abs() < 1e-4);

        // MXFP4: exp=128 -> scale=2.0, byte[0] = (0x0D << 4) | 0x05 => lo=3.0*2=6.0, hi=-3.0*2=-6.0
        let mut mxfp4 = vec![0u8; 17];
        mxfp4[0] = 128;
        mxfp4[1] = (0x0Du8 << 4) | 0x05u8;
        let out = dequantize_bytes_to_f32(&mxfp4, 32, GGML_TYPE_MXFP4).unwrap();
        assert!((out[0] - 6.0).abs() < 1e-5);
        assert!((out[16] - (-6.0)).abs() < 1e-5);
    }

    #[test]
    fn rope_unpermute_reorders_interleaved_llama_rows() {
        let head_dim = 4usize;
        let cols = 2usize;
        // Row 0 -> dst 0, row 1 -> dst 2, row 2 -> dst 1, row 3 -> dst 3
        let mut raw = Vec::new();
        for row in 0..4u16 {
            for _ in 0..cols {
                raw.extend_from_slice(&bf16::from_f32(row as f32).to_le_bytes());
            }
        }
        let unpermuted = unpermute_rope_rows_bf16(&raw, 4, cols, head_dim).unwrap();
        let row_values: Vec<f32> = (0..4)
            .map(|row| bf16::from_le_bytes([unpermuted[row * 4], unpermuted[row * 4 + 1]]).to_f32())
            .collect();
        assert_eq!(row_values, vec![0.0, 2.0, 1.0, 3.0]);
        assert_eq!(
            unpermute_rope_rows_f32(&[0.0, 1.0, 2.0, 3.0], head_dim).unwrap(),
            vec![0.0, 2.0, 1.0, 3.0]
        );
    }

    #[test]
    fn synthetic_gguf_loads_decoder_trains_and_packs() {
        if crate::ffi::NativeLib::load(None).is_err() {
            return;
        }
        let root = temp_dir("synth");
        let gguf_path = root.join("tiny.gguf");
        let packed_dir = root.join("packed");

        let hidden = 128usize;
        let intermediate = 256usize;
        let vocab = 128usize;
        let layers = 2usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 64usize;

        let mut header = Vec::new();
        header.extend_from_slice(GGUF_MAGIC);
        header.extend_from_slice(&3u32.to_le_bytes());

        let mut tensor_entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let make_q8_matrix = |rows: usize, cols: usize, seed_byte: u8| -> Vec<u8> {
            let blocks = (rows * cols) / QK_LEGACY;
            let mut data = vec![0u8; blocks * 34];
            for block_idx in 0..blocks {
                let off = block_idx * 34;
                data[off..off + 2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                for lane in 0..32 {
                    let raw = ((block_idx + lane + seed_byte as usize) % 7) as i8 - 3;
                    data[off + 2 + lane] = raw as u8;
                }
            }
            data
        };
        let make_f32_vec = |len: usize, value: f32| -> Vec<u8> {
            let mut data = Vec::with_capacity(len * 4);
            for _ in 0..len {
                data.extend_from_slice(&value.to_le_bytes());
            }
            data
        };

        tensor_entries.push((
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            GGML_TYPE_Q8_0,
            make_q8_matrix(vocab, hidden, 1),
        ));
        tensor_entries.push((
            "output_norm.weight".into(),
            vec![hidden as u64],
            GGML_TYPE_F32,
            make_f32_vec(hidden, 1.0),
        ));
        for layer_idx in 0..layers {
            let prefix = format!("blk.{layer_idx}.");
            tensor_entries.push((
                format!("{prefix}attn_norm.weight"),
                vec![hidden as u64],
                GGML_TYPE_F32,
                make_f32_vec(hidden, 1.0),
            ));
            tensor_entries.push((
                format!("{prefix}ffn_norm.weight"),
                vec![hidden as u64],
                GGML_TYPE_F32,
                make_f32_vec(hidden, 1.0),
            ));
            tensor_entries.push((
                format!("{prefix}attn_q.weight"),
                vec![hidden as u64, hidden as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(hidden, hidden, (layer_idx * 7 + 2) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}attn_k.weight"),
                vec![hidden as u64, head_dim as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(head_dim, hidden, (layer_idx * 7 + 3) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}attn_v.weight"),
                vec![hidden as u64, head_dim as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(head_dim, hidden, (layer_idx * 7 + 4) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}attn_output.weight"),
                vec![hidden as u64, hidden as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(hidden, hidden, (layer_idx * 7 + 5) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}ffn_gate.weight"),
                vec![hidden as u64, intermediate as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(intermediate, hidden, (layer_idx * 7 + 6) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}ffn_up.weight"),
                vec![hidden as u64, intermediate as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(intermediate, hidden, (layer_idx * 7 + 8) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}ffn_down.weight"),
                vec![intermediate as u64, hidden as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(hidden, intermediate, (layer_idx * 7 + 9) as u8),
            ));
        }

        let tokens: Vec<String> = (0..vocab)
            .map(|token_index| match token_index {
                0 => "<|endoftext|>".into(),
                1 => "a".into(),
                2 => "b".into(),
                3 => "ab".into(),
                _ => format!("t{token_index}"),
            })
            .collect();
        let token_types: Vec<i32> = (0..vocab)
            .map(|token_index| if token_index == 0 { 3 } else { 1 })
            .collect();
        let merges = vec!["a b".to_string()];

        header.extend_from_slice(&(tensor_entries.len() as u64).to_le_bytes());
        header.extend_from_slice(&14u64.to_le_bytes());
        write_kv_str(&mut header, "general.architecture", "llama");
        write_kv_u32(&mut header, "llama.embedding_length", hidden as u32);
        write_kv_u32(&mut header, "llama.feed_forward_length", intermediate as u32);
        write_kv_u32(&mut header, "llama.block_count", layers as u32);
        write_kv_u32(&mut header, "llama.attention.head_count", heads as u32);
        write_kv_u32(&mut header, "llama.attention.head_count_kv", kv_heads as u32);
        write_kv_u32(&mut header, "llama.attention.key_length", head_dim as u32);
        write_kv_f32(&mut header, "llama.attention.layer_norm_rms_epsilon", 1e-6);
        write_kv_f32(&mut header, "llama.rope.freq_base", 10000.0);
        write_kv_u32(&mut header, "llama.context_length", 128);
        write_kv_str(&mut header, "tokenizer.ggml.model", "gpt2");
        write_kv_str_array(&mut header, "tokenizer.ggml.tokens", &tokens);
        write_kv_str_array(&mut header, "tokenizer.ggml.merges", &merges);
        write_kv_i32_array(&mut header, "tokenizer.ggml.token_type", &token_types);

        let mut data_section = Vec::new();
        for (name, dims, ggml_type, payload) in &tensor_entries {
            let offset = data_section.len() as u64;
            write_string(&mut header, name);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&ggml_type.to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
            data_section.extend_from_slice(payload);
            let pad = (32 - (data_section.len() % 32)) % 32;
            data_section.resize(data_section.len() + pad, 0);
        }
        let pad_header = (32 - (header.len() % 32)) % 32;
        header.resize(header.len() + pad_header, 0);

        let mut out_file = File::create(&gguf_path).unwrap();
        out_file.write_all(&header).unwrap();
        out_file.write_all(&data_section).unwrap();
        drop(out_file);

        let config_value = read_config_value(&gguf_path).unwrap();
        let config = parse_config(config_value).unwrap();
        let tokenizer = load_tokenizer(&gguf_path).unwrap();
        let encoded = tokenizer.encode("ab", false).unwrap();
        assert_eq!(encoded.get_ids(), &[3]);

        let targets =
            resolve_lora_targets_slice(&["q_proj".to_string(), "v_proj".to_string()], 4).unwrap();
        let options = DecoderOptions {
            rank: 4,
            targets: Some(&targets),
            base: Some(&gguf_path),
            lr: 1e-3,
            wd: 0.0,
            graph: false,
            seed: 42,
            backend: "native",
            bf16: true,
            flash: true,
            nf4: true,
            ..DecoderOptions::default()
        };
        let mut decoder = Decoder::new(&config, 1, 16, options, None).unwrap();
        let logits = decoder.prefill(&[1, 2, 3, 4]).unwrap();
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|value| value.is_finite()));
        let input: Vec<i32> = (0..16).map(|offset| offset + 1).collect();
        let target: Vec<i32> = (0..16).map(|offset| offset + 2).collect();
        let loss = decoder.update(&[(input, target)], Some(1e-3), 1.0).unwrap();
        assert!(loss.is_finite() && loss > 0.0);

        let report = pack_model(PackArgs {
            base: gguf_path.display().to_string(),
            output: packed_dir.clone(),
            revision: None,
            cache_dir: None,
            max_shard_gb: 4.0,
        })
        .unwrap();
        assert_eq!(report.packed_count, layers * 7);
        assert!(read_quant_config(&packed_dir).unwrap().is_some());
        assert!(packed_dir.join("tokenizer.json").is_file());
        assert!(packed_dir.join("config.json").is_file());

        let _ = fs::remove_dir_all(&root);
    }

    fn write_qwen35_synth_gguf(gguf_path: &Path) {
        let hidden = 128usize;
        let intermediate = 256usize;
        let vocab = 128usize;
        let layers = 4usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let head_dim = 64usize;
        let rotary_dim = 16usize;
        let lin_k_heads = 2usize;
        let lin_v_heads = 2usize;
        let lin_kd = 64usize;
        let lin_vd = 64usize;
        let conv_k = 4usize;
        let key_dim = lin_k_heads * lin_kd;
        let val_dim = lin_v_heads * lin_vd;
        let conv_dim = 2 * key_dim + val_dim;

        let make_q8_matrix = |rows: usize, cols: usize, seed_byte: u8| -> Vec<u8> {
            let blocks = (rows * cols) / QK_LEGACY;
            let mut data = vec![0u8; blocks * 34];
            for block_idx in 0..blocks {
                let off = block_idx * 34;
                data[off..off + 2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                for lane in 0..32 {
                    let raw = ((block_idx + lane + seed_byte as usize) % 7) as i8 - 3;
                    data[off + 2 + lane] = raw as u8;
                }
            }
            data
        };
        let make_f32_vec = |len: usize, value: f32| -> Vec<u8> {
            let mut data = Vec::with_capacity(len * 4);
            for _ in 0..len {
                data.extend_from_slice(&value.to_le_bytes());
            }
            data
        };

        let mut tensor_entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        tensor_entries.push((
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            GGML_TYPE_Q8_0,
            make_q8_matrix(vocab, hidden, 1),
        ));
        // Stored pre-shifted by +1.0 just like llama.cpp GGUF exports.
        tensor_entries.push((
            "output_norm.weight".into(),
            vec![hidden as u64],
            GGML_TYPE_F32,
            make_f32_vec(hidden, 1.25),
        ));
        for layer_idx in 0..layers {
            let prefix = format!("blk.{layer_idx}.");
            tensor_entries.push((
                format!("{prefix}attn_norm.weight"),
                vec![hidden as u64],
                GGML_TYPE_F32,
                make_f32_vec(hidden, 1.1),
            ));
            tensor_entries.push((
                format!("{prefix}post_attention_norm.weight"),
                vec![hidden as u64],
                GGML_TYPE_F32,
                make_f32_vec(hidden, 1.05),
            ));
            if (layer_idx + 1) % 4 == 0 {
                tensor_entries.push((
                    format!("{prefix}attn_q.weight"),
                    vec![hidden as u64, (2 * heads * head_dim) as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(2 * heads * head_dim, hidden, (layer_idx * 11 + 2) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}attn_k.weight"),
                    vec![hidden as u64, (kv_heads * head_dim) as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(kv_heads * head_dim, hidden, (layer_idx * 11 + 3) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}attn_v.weight"),
                    vec![hidden as u64, (kv_heads * head_dim) as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(kv_heads * head_dim, hidden, (layer_idx * 11 + 4) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}attn_output.weight"),
                    vec![(heads * head_dim) as u64, hidden as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(hidden, heads * head_dim, (layer_idx * 11 + 5) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}attn_q_norm.weight"),
                    vec![head_dim as u64],
                    GGML_TYPE_F32,
                    make_f32_vec(head_dim, 1.15),
                ));
                tensor_entries.push((
                    format!("{prefix}attn_k_norm.weight"),
                    vec![head_dim as u64],
                    GGML_TYPE_F32,
                    make_f32_vec(head_dim, 1.2),
                ));
            } else {
                tensor_entries.push((
                    format!("{prefix}attn_qkv.weight"),
                    vec![hidden as u64, conv_dim as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(conv_dim, hidden, (layer_idx * 11 + 2) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}attn_gate.weight"),
                    vec![hidden as u64, val_dim as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(val_dim, hidden, (layer_idx * 11 + 3) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}ssm_alpha.weight"),
                    vec![hidden as u64, lin_v_heads as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(lin_v_heads, hidden, (layer_idx * 11 + 4) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}ssm_beta.weight"),
                    vec![hidden as u64, lin_v_heads as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(lin_v_heads, hidden, (layer_idx * 11 + 5) as u8),
                ));
                tensor_entries.push((
                    format!("{prefix}ssm_conv1d.weight"),
                    vec![conv_k as u64, conv_dim as u64],
                    GGML_TYPE_F32,
                    make_f32_vec(conv_dim * conv_k, 0.25),
                ));
                tensor_entries.push((
                    format!("{prefix}ssm_a"),
                    vec![lin_v_heads as u64],
                    GGML_TYPE_F32,
                    make_f32_vec(lin_v_heads, -0.5),
                ));
                tensor_entries.push((
                    format!("{prefix}ssm_dt.bias"),
                    vec![lin_v_heads as u64],
                    GGML_TYPE_F32,
                    make_f32_vec(lin_v_heads, 0.1),
                ));
                // ssm_norm is already 1-centered in GGUF and must NOT be shifted.
                tensor_entries.push((
                    format!("{prefix}ssm_norm.weight"),
                    vec![lin_vd as u64],
                    GGML_TYPE_F32,
                    make_f32_vec(lin_vd, 0.95),
                ));
                tensor_entries.push((
                    format!("{prefix}ssm_out.weight"),
                    vec![val_dim as u64, hidden as u64],
                    GGML_TYPE_Q8_0,
                    make_q8_matrix(hidden, val_dim, (layer_idx * 11 + 6) as u8),
                ));
            }
            tensor_entries.push((
                format!("{prefix}ffn_gate.weight"),
                vec![hidden as u64, intermediate as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(intermediate, hidden, (layer_idx * 11 + 7) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}ffn_up.weight"),
                vec![hidden as u64, intermediate as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(intermediate, hidden, (layer_idx * 11 + 8) as u8),
            ));
            tensor_entries.push((
                format!("{prefix}ffn_down.weight"),
                vec![intermediate as u64, hidden as u64],
                GGML_TYPE_Q8_0,
                make_q8_matrix(hidden, intermediate, (layer_idx * 11 + 9) as u8),
            ));
        }

        let tokens: Vec<String> = (0..vocab)
            .map(|token_index| match token_index {
                0 => "<|endoftext|>".into(),
                1 => "a".into(),
                2 => "b".into(),
                3 => "ab".into(),
                _ => format!("t{token_index}"),
            })
            .collect();
        let token_types: Vec<i32> = (0..vocab)
            .map(|token_index| if token_index == 0 { 3 } else { 1 })
            .collect();
        let merges = vec!["a b".to_string()];

        let mut header = Vec::new();
        header.extend_from_slice(GGUF_MAGIC);
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensor_entries.len() as u64).to_le_bytes());
        header.extend_from_slice(&22u64.to_le_bytes());
        write_kv_str(&mut header, "general.architecture", "qwen35");
        write_kv_u32(&mut header, "qwen35.embedding_length", hidden as u32);
        write_kv_u32(&mut header, "qwen35.feed_forward_length", intermediate as u32);
        write_kv_u32(&mut header, "qwen35.block_count", layers as u32);
        write_kv_u32(&mut header, "qwen35.attention.head_count", heads as u32);
        write_kv_u32(&mut header, "qwen35.attention.head_count_kv", kv_heads as u32);
        write_kv_u32(&mut header, "qwen35.attention.key_length", head_dim as u32);
        write_kv_u32(&mut header, "qwen35.rope.dimension_count", rotary_dim as u32);
        write_kv_f32(&mut header, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
        write_kv_f32(&mut header, "qwen35.rope.freq_base", 10_000_000.0);
        write_kv_u32(&mut header, "qwen35.context_length", 256);
        write_kv_u32(&mut header, "qwen35.ssm.conv_kernel", conv_k as u32);
        write_kv_u32(&mut header, "qwen35.ssm.state_size", lin_kd as u32);
        write_kv_u32(&mut header, "qwen35.ssm.group_count", lin_k_heads as u32);
        write_kv_u32(&mut header, "qwen35.ssm.time_step_rank", lin_v_heads as u32);
        write_kv_u32(&mut header, "qwen35.ssm.inner_size", val_dim as u32);
        write_kv_u32(&mut header, "qwen35.full_attention_interval", 4);
        write_kv_str(&mut header, "tokenizer.ggml.model", "gpt2");
        write_kv_str(&mut header, "tokenizer.ggml.pre", "qwen35");
        write_kv_str_array(&mut header, "tokenizer.ggml.tokens", &tokens);
        write_kv_str_array(&mut header, "tokenizer.ggml.merges", &merges);
        write_kv_i32_array(&mut header, "tokenizer.ggml.token_type", &token_types);

        let mut data_section = Vec::new();
        for (name, dims, ggml_type, payload) in &tensor_entries {
            let offset = data_section.len() as u64;
            write_string(&mut header, name);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&ggml_type.to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
            data_section.extend_from_slice(payload);
            let pad = (32 - (data_section.len() % 32)) % 32;
            data_section.resize(data_section.len() + pad, 0);
        }
        let pad_header = (32 - (header.len() % 32)) % 32;
        header.resize(header.len() + pad_header, 0);

        let mut out_file = File::create(gguf_path).unwrap();
        out_file.write_all(&header).unwrap();
        out_file.write_all(&data_section).unwrap();
    }

    #[test]
    fn qwen35_gguf_config_mapping_and_transforms() {
        let root = temp_dir("qwen35-meta");
        let gguf_path = root.join("qwen35-tiny.gguf");
        write_qwen35_synth_gguf(&gguf_path);

        let file = GgufFile::open(&gguf_path).unwrap();
        let cfg_val = read_config_value_from_file(&file).unwrap();
        assert_eq!(cfg_val["model_type"], "qwen3_5_text");
        let parsed = crate::config::parse_qwen35_config(cfg_val).unwrap();
        assert_eq!(parsed.layer_is_linear, vec![true, true, true, false]);
        assert_eq!(parsed.rotary_dim, 16);
        assert_eq!(parsed.linear_num_key_heads, 2);
        assert_eq!(parsed.linear_num_value_heads, 2);
        assert_eq!(parsed.linear_key_head_dim, 64);
        assert_eq!(parsed.linear_value_head_dim, 64);
        assert!(parsed.tie_word_embeddings);

        let map = hf_tensor_map(&file);
        assert!(map.contains_key("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
        assert!(map.contains_key("model.language_model.layers.0.linear_attn.in_proj_z.weight"));
        assert!(map.contains_key("model.language_model.layers.0.linear_attn.A_log"));
        assert!(map.contains_key("model.language_model.layers.3.self_attn.q_proj.weight"));

        let mut norm_vals = vec![1.25f32, 0.75];
        transform_qwen35_gguf_f32(
            "qwen35",
            "model.language_model.layers.0.input_layernorm.weight",
            &mut norm_vals,
        )
        .unwrap();
        assert_close(&norm_vals, &[0.25, -0.25], 1e-6, "norm-shift");

        let mut ssm_norm = vec![0.95f32, 1.05];
        transform_qwen35_gguf_f32(
            "qwen35",
            "model.language_model.layers.0.linear_attn.norm.weight",
            &mut ssm_norm,
        )
        .unwrap();
        assert_close(&ssm_norm, &[0.95, 1.05], 1e-6, "ssm-norm-unshifted");

        let mut a_vals = vec![-0.5f32, -2.0];
        transform_qwen35_gguf_f32(
            "qwen35",
            "model.language_model.layers.0.linear_attn.A_log",
            &mut a_vals,
        )
        .unwrap();
        assert_close(&a_vals, &[0.5f32.ln(), 2.0f32.ln()], 1e-6, "a-log");

        let mut bad_a = vec![0.2f32];
        assert!(transform_qwen35_gguf_f32(
            "qwen35",
            "model.language_model.layers.0.linear_attn.A_log",
            &mut bad_a,
        )
        .is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn synthetic_qwen35_gguf_loads_infers_trains_and_packs() {
        if crate::ffi::NativeLib::load(None).is_err() {
            return;
        }
        let root = temp_dir("qwen35-synth");
        let gguf_path = root.join("qwen35-tiny.gguf");
        let packed_dir = root.join("packed");
        write_qwen35_synth_gguf(&gguf_path);

        let cfg_val = read_config_value(&gguf_path).unwrap();
        let qcfg = crate::config::parse_qwen35_config(cfg_val).unwrap();
        let gguf_model =
            crate::qwen35::Qwen35Model::load(&gguf_path, &qcfg, 32, true, false, false, false, None)
                .unwrap();
        let logits_gguf = gguf_model.prefill(&[1, 2, 3, 4]).unwrap();
        assert_eq!(logits_gguf.len(), qcfg.vocab_size);
        assert!(logits_gguf.iter().all(|v| v.is_finite()));
        let next_logits = gguf_model.decode_step(5).unwrap();
        assert!(next_logits.iter().all(|v| v.is_finite()));

        let (_, mask) = crate::qwen35::resolve_qwen35_lora_targets(Some("qv")).unwrap();
        gguf_model.init_lora(4, 8.0, mask, 42).unwrap();
        let inputs: Vec<i32> = (0..16).map(|offset| offset + 1).collect();
        let labels: Vec<i32> = (0..16).map(|offset| offset + 2).collect();
        let (loss, valid) = gguf_model.train_sft_step(&inputs, &labels, 1.0, true).unwrap();
        assert!(loss.is_finite() && loss > 0.0 && valid > 0);
        gguf_model.optimizer_step(1e-3, 0.0, 1.0).unwrap();
        drop(gguf_model);

        let report = pack_model(PackArgs {
            base: gguf_path.display().to_string(),
            output: packed_dir.clone(),
            revision: None,
            cache_dir: None,
            max_shard_gb: 4.0,
        })
        .unwrap();
        assert!(report.packed_count > 0);
        assert!(read_quant_config(&packed_dir).unwrap().is_some());
        assert!(packed_dir.join("config.json").is_file());
        assert!(packed_dir.join("tokenizer.json").is_file());

        let packed_model =
            crate::qwen35::Qwen35Model::load(&packed_dir, &qcfg, 32, true, false, false, false, None)
                .unwrap();
        let logits_packed = packed_model.prefill(&[1, 2, 3, 4]).unwrap();
        assert_eq!(logits_packed.len(), logits_gguf.len());
        let max_diff = logits_gguf
            .iter()
            .zip(logits_packed.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 5e-2, "packed Qwen3.5 GGUF parity diff too high: {max_diff}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen35_v_head_unpermute_matches_hf_layout() {
        let layout = Qwen35HeadLayout {
            num_k_heads: 2,
            num_v_heads: 6,
            key_head_dim: 2,
            val_head_dim: 2,
            conv_kernel: 4,
        };
        // GGUF head order: g=0 -> [hk=0, hk=1], g=1 -> [hk=0, hk=1], g=2 -> [hk=0, hk=1]
        // HF head order:   hk=0 -> [g=0, g=1, g=2], hk=1 -> [g=0, g=1, g=2]
        // So GGUF head indices [0, 1, 2, 3, 4, 5] map to HF slots [0, 3, 1, 4, 2, 5],
        // meaning HF output contains GGUF heads [0, 2, 4, 1, 3, 5].
        let expected_heads = [0.0f32, 2.0, 4.0, 1.0, 3.0, 5.0];

        // 1. A_log and dt_bias (1D [num_v_heads])
        for suffix in ["A_log", "dt_bias"] {
            let name = format!("model.language_model.layers.0.linear_attn.{suffix}");
            let mut vals = vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
            unpermute_qwen35_v_heads_f32(&name, &mut vals, 6, 1, &layout).unwrap();
            assert_eq!(vals, expected_heads, "mismatch for {suffix}");
        }

        // 2. conv1d.weight ([conv_dim=20, conv_kernel=4])
        let conv_name = "model.language_model.layers.0.linear_attn.conv1d.weight";
        let mut conv = Vec::new();
        for r in 0..8 {
            for k in 0..4 {
                conv.push(100.0 + (r * 10 + k) as f32);
            }
        }
        for h in 0..6 {
            for d in 0..2 {
                for k in 0..4 {
                    conv.push((h * 10 + d) as f32 + k as f32 * 0.1);
                }
            }
        }
        unpermute_qwen35_v_heads_f32(conv_name, &mut conv, 20, 4, &layout).unwrap();
        assert_eq!(conv[0], 100.0);
        assert_eq!(conv[7 * 4 + 3], 173.0);
        for (hf_idx, &gg_head) in expected_heads.iter().enumerate() {
            let off = (8 + hf_idx * 2) * 4;
            assert_eq!(conv[off], gg_head * 10.0);
            assert_eq!(conv[off + 4], gg_head * 10.0 + 1.0);
        }

        // Helpers for BF16 conversion
        let f32s_to_bf16 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        };
        let bf16_to_f32s = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(2)
                .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect()
        };

        // 3. in_proj_a / in_proj_b ([num_v_heads=6, hidden=4]) in F32 & BF16
        for suffix in ["in_proj_a.weight", "in_proj_b.weight"] {
            let name = format!("model.language_model.layers.0.linear_attn.{suffix}");
            let mut f32_mat = Vec::new();
            for h in 0..6 {
                for c in 0..4 {
                    f32_mat.push(h as f32 + c as f32 * 0.25);
                }
            }
            let mut bf16_mat = f32s_to_bf16(&f32_mat);
            unpermute_qwen35_v_heads_f32(&name, &mut f32_mat, 6, 4, &layout).unwrap();
            unpermute_qwen35_v_heads_bf16(&name, &mut bf16_mat, 6, 4, &layout).unwrap();
            let bf16_roundtrip = bf16_to_f32s(&bf16_mat);
            assert_eq!(f32_mat, bf16_roundtrip);
            for (hf_idx, &gg_head) in expected_heads.iter().enumerate() {
                assert_eq!(f32_mat[hf_idx * 4], gg_head);
            }
        }

        // 4. in_proj_z.weight ([val_dim=12, hidden=4]) in F32 & BF16
        let z_name = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
        let mut z_f32 = Vec::new();
        for h in 0..6 {
            for d in 0..2 {
                for c in 0..4 {
                    z_f32.push((h * 10 + d) as f32 + c as f32 * 0.25);
                }
            }
        }
        let mut z_bf16 = f32s_to_bf16(&z_f32);
        unpermute_qwen35_v_heads_f32(z_name, &mut z_f32, 12, 4, &layout).unwrap();
        unpermute_qwen35_v_heads_bf16(z_name, &mut z_bf16, 12, 4, &layout).unwrap();
        assert_eq!(z_f32, bf16_to_f32s(&z_bf16));
        for (hf_idx, &gg_head) in expected_heads.iter().enumerate() {
            assert_eq!(z_f32[hf_idx * 8], gg_head * 10.0);
            assert_eq!(z_f32[hf_idx * 8 + 4], gg_head * 10.0 + 1.0);
        }

        // 5. in_proj_qkv.weight ([conv_dim=20, hidden=4]) in F32 & BF16
        let qkv_name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        let mut qkv_f32 = Vec::new();
        for r in 0..8 {
            for c in 0..4 {
                qkv_f32.push(200.0 + (r * 4 + c) as f32);
            }
        }
        for h in 0..6 {
            for d in 0..2 {
                for c in 0..4 {
                    qkv_f32.push((h * 10 + d) as f32 + c as f32 * 0.25);
                }
            }
        }
        let mut qkv_bf16 = f32s_to_bf16(&qkv_f32);
        unpermute_qwen35_v_heads_f32(qkv_name, &mut qkv_f32, 20, 4, &layout).unwrap();
        unpermute_qwen35_v_heads_bf16(qkv_name, &mut qkv_bf16, 20, 4, &layout).unwrap();
        assert_eq!(qkv_f32, bf16_to_f32s(&qkv_bf16));
        assert_eq!(qkv_f32[0], 200.0);
        for (hf_idx, &gg_head) in expected_heads.iter().enumerate() {
            let off = (8 + hf_idx * 2) * 4;
            assert_eq!(qkv_f32[off], gg_head * 10.0);
        }

        // 6. out_proj.weight ([hidden=4, val_dim=12]) columns permuted in F32 & BF16
        let out_name = "model.language_model.layers.0.linear_attn.out_proj.weight";
        let mut out_f32 = Vec::new();
        for r in 0..4 {
            for h in 0..6 {
                for d in 0..2 {
                    out_f32.push((r * 64 + h * 4 + d) as f32);
                }
            }
        }
        let mut out_bf16 = f32s_to_bf16(&out_f32);
        unpermute_qwen35_v_heads_f32(out_name, &mut out_f32, 4, 12, &layout).unwrap();
        unpermute_qwen35_v_heads_bf16(out_name, &mut out_bf16, 4, 12, &layout).unwrap();
        assert_eq!(out_f32, bf16_to_f32s(&out_bf16));
        for r in 0..4 {
            for (hf_idx, &gg_head) in expected_heads.iter().enumerate() {
                let off = r * 12 + hf_idx * 2;
                assert_eq!(out_f32[off], (r * 64) as f32 + gg_head * 4.0);
                assert_eq!(out_f32[off + 1], (r * 64) as f32 + gg_head * 4.0 + 1.0);
            }
        }
    }

    #[test]
    fn synthetic_qwen35_moe_gguf_loads_and_infers() {
        let root = temp_dir("qwen35-moe-synth");
        let gguf_path = root.join("qwen35moe-tiny.gguf");
        let hidden = 128usize;
        let moe_ff = 64usize;
        let shared_ff = 64usize;
        let num_experts = 8usize;
        let top_k = 2usize;
        let vocab = 64usize;
        let layers = 2usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize;
        let rotary_dim = 16usize;
        let lin_k_heads = 2usize;
        let lin_v_heads = 4usize;
        let lin_kd = 32usize;
        let lin_vd = 32usize;
        let conv_k = 4usize;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let key_dim = lin_k_heads * lin_kd;
        let val_dim = lin_v_heads * lin_vd;
        let conv_dim = 2 * key_dim + val_dim;

        let make_q8 = |rows: usize, cols: usize, seed: u8| -> Vec<u8> {
            let mut out = Vec::new();
            let blocks = (rows * cols) / 32;
            for b in 0..blocks {
                out.extend_from_slice(&f16::from_f32(0.01).to_le_bytes());
                for j in 0..32 {
                    let v = (((b * 7 + j * 3 + seed as usize) % 11) as i8) - 5;
                    out.push(v as u8);
                }
            }
            out
        };
        let make_f32 = |n: usize, fill_value: f32| -> Vec<u8> {
            (0..n).flat_map(|_| fill_value.to_le_bytes()).collect()
        };

        let mut tensor_entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        tensor_entries.push(("token_embd.weight".into(), vec![hidden as u64, vocab as u64], GGML_TYPE_Q8_0, make_q8(vocab, hidden, 1)));
        tensor_entries.push(("output.weight".into(), vec![hidden as u64, vocab as u64], GGML_TYPE_Q8_0, make_q8(vocab, hidden, 2)));
        tensor_entries.push(("output_norm.weight".into(), vec![hidden as u64], GGML_TYPE_F32, make_f32(hidden, 1.0)));

        for layer_index in 0..layers {
            let prefix = format!("blk.{layer_index}.");
            tensor_entries.push((format!("{prefix}attn_norm.weight"), vec![hidden as u64], GGML_TYPE_F32, make_f32(hidden, 1.0)));
            tensor_entries.push((format!("{prefix}post_attention_norm.weight"), vec![hidden as u64], GGML_TYPE_F32, make_f32(hidden, 1.0)));
            if layer_index == 0 {
                tensor_entries.push((format!("{prefix}attn_qkv.weight"), vec![hidden as u64, conv_dim as u64], GGML_TYPE_Q8_0, make_q8(conv_dim, hidden, 3)));
                tensor_entries.push((format!("{prefix}attn_gate.weight"), vec![hidden as u64, val_dim as u64], GGML_TYPE_Q8_0, make_q8(val_dim, hidden, 4)));
                tensor_entries.push((format!("{prefix}ssm_alpha.weight"), vec![hidden as u64, lin_v_heads as u64], GGML_TYPE_Q8_0, make_q8(lin_v_heads, hidden, 5)));
                tensor_entries.push((format!("{prefix}ssm_beta.weight"), vec![hidden as u64, lin_v_heads as u64], GGML_TYPE_Q8_0, make_q8(lin_v_heads, hidden, 6)));
                tensor_entries.push((format!("{prefix}ssm_conv1d.weight"), vec![conv_k as u64, conv_dim as u64], GGML_TYPE_F32, make_f32(conv_dim * conv_k, 0.25)));
                tensor_entries.push((format!("{prefix}ssm_a"), vec![lin_v_heads as u64], GGML_TYPE_F32, make_f32(lin_v_heads, -0.5)));
                tensor_entries.push((format!("{prefix}ssm_dt.bias"), vec![lin_v_heads as u64], GGML_TYPE_F32, make_f32(lin_v_heads, 0.1)));
                tensor_entries.push((format!("{prefix}ssm_norm.weight"), vec![lin_vd as u64], GGML_TYPE_F32, make_f32(lin_vd, 1.0)));
                tensor_entries.push((format!("{prefix}ssm_out.weight"), vec![val_dim as u64, hidden as u64], GGML_TYPE_Q8_0, make_q8(hidden, val_dim, 7)));
            } else {
                tensor_entries.push((format!("{prefix}attn_q.weight"), vec![hidden as u64, (2 * q_dim) as u64], GGML_TYPE_Q8_0, make_q8(2 * q_dim, hidden, 8)));
                tensor_entries.push((format!("{prefix}attn_k.weight"), vec![hidden as u64, kv_dim as u64], GGML_TYPE_Q8_0, make_q8(kv_dim, hidden, 9)));
                tensor_entries.push((format!("{prefix}attn_v.weight"), vec![hidden as u64, kv_dim as u64], GGML_TYPE_Q8_0, make_q8(kv_dim, hidden, 10)));
                tensor_entries.push((format!("{prefix}attn_output.weight"), vec![q_dim as u64, hidden as u64], GGML_TYPE_Q8_0, make_q8(hidden, q_dim, 11)));
                tensor_entries.push((format!("{prefix}attn_q_norm.weight"), vec![head_dim as u64], GGML_TYPE_F32, make_f32(head_dim, 1.0)));
                tensor_entries.push((format!("{prefix}attn_k_norm.weight"), vec![head_dim as u64], GGML_TYPE_F32, make_f32(head_dim, 1.0)));
            }
            tensor_entries.push((format!("{prefix}ffn_gate_inp.weight"), vec![hidden as u64, num_experts as u64], GGML_TYPE_F32, make_f32(num_experts * hidden, 0.05)));
            tensor_entries.push((format!("{prefix}ffn_gate_inp_shexp.weight"), vec![hidden as u64], GGML_TYPE_F32, make_f32(hidden, 0.1)));
            tensor_entries.push((format!("{prefix}ffn_gate_shexp.weight"), vec![hidden as u64, shared_ff as u64], GGML_TYPE_Q8_0, make_q8(shared_ff, hidden, 12)));
            tensor_entries.push((format!("{prefix}ffn_up_shexp.weight"), vec![hidden as u64, shared_ff as u64], GGML_TYPE_Q8_0, make_q8(shared_ff, hidden, 13)));
            tensor_entries.push((format!("{prefix}ffn_down_shexp.weight"), vec![shared_ff as u64, hidden as u64], GGML_TYPE_Q8_0, make_q8(hidden, shared_ff, 14)));
            tensor_entries.push((format!("{prefix}ffn_gate_exps.weight"), vec![hidden as u64, moe_ff as u64, num_experts as u64], GGML_TYPE_Q8_0, make_q8(num_experts * moe_ff, hidden, (15 + layer_index * 3) as u8)));
            tensor_entries.push((format!("{prefix}ffn_up_exps.weight"), vec![hidden as u64, moe_ff as u64, num_experts as u64], GGML_TYPE_Q8_0, make_q8(num_experts * moe_ff, hidden, (16 + layer_index * 3) as u8)));
            tensor_entries.push((format!("{prefix}ffn_down_exps.weight"), vec![moe_ff as u64, hidden as u64, num_experts as u64], GGML_TYPE_Q8_0, make_q8(num_experts * hidden, moe_ff, (17 + layer_index * 3) as u8)));
        }

        let tokens: Vec<String> = (0..vocab).map(|i| if i == 0 { "<|endoftext|>".into() } else { format!("t{i}") }).collect();
        let token_types: Vec<i32> = (0..vocab).map(|i| if i == 0 { 3 } else { 1 }).collect();
        let merges = vec!["t1 t2".to_string()];

        let mut header = Vec::new();
        header.extend_from_slice(GGUF_MAGIC);
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensor_entries.len() as u64).to_le_bytes());
        header.extend_from_slice(&25u64.to_le_bytes());
        write_kv_str(&mut header, "general.architecture", "qwen35moe");
        write_kv_u32(&mut header, "qwen35moe.embedding_length", hidden as u32);
        write_kv_u32(&mut header, "qwen35moe.block_count", layers as u32);
        write_kv_u32(&mut header, "qwen35moe.attention.head_count", heads as u32);
        write_kv_u32(&mut header, "qwen35moe.attention.head_count_kv", kv_heads as u32);
        write_kv_u32(&mut header, "qwen35moe.attention.key_length", head_dim as u32);
        write_kv_u32(&mut header, "qwen35moe.rope.dimension_count", rotary_dim as u32);
        write_kv_f32(&mut header, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
        write_kv_f32(&mut header, "qwen35moe.rope.freq_base", 10_000_000.0);
        write_kv_u32(&mut header, "qwen35moe.context_length", 256);
        write_kv_u32(&mut header, "qwen35moe.ssm.conv_kernel", conv_k as u32);
        write_kv_u32(&mut header, "qwen35moe.ssm.state_size", lin_kd as u32);
        write_kv_u32(&mut header, "qwen35moe.ssm.group_count", lin_k_heads as u32);
        write_kv_u32(&mut header, "qwen35moe.ssm.time_step_rank", lin_v_heads as u32);
        write_kv_u32(&mut header, "qwen35moe.ssm.inner_size", val_dim as u32);
        write_kv_u32(&mut header, "qwen35moe.full_attention_interval", 2);
        write_kv_u32(&mut header, "qwen35moe.expert_count", num_experts as u32);
        write_kv_u32(&mut header, "qwen35moe.expert_used_count", top_k as u32);
        write_kv_u32(&mut header, "qwen35moe.expert_feed_forward_length", moe_ff as u32);
        write_kv_u32(&mut header, "qwen35moe.expert_shared_feed_forward_length", shared_ff as u32);
        write_kv_str(&mut header, "tokenizer.ggml.model", "gpt2");
        write_kv_str(&mut header, "tokenizer.ggml.pre", "qwen35");
        write_kv_str_array(&mut header, "tokenizer.ggml.tokens", &tokens);
        write_kv_str_array(&mut header, "tokenizer.ggml.merges", &merges);
        write_kv_i32_array(&mut header, "tokenizer.ggml.token_type", &token_types);

        let mut data_section = Vec::new();
        for (name, dims, ggml_type, payload) in &tensor_entries {
            let offset = data_section.len() as u64;
            write_string(&mut header, name);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&ggml_type.to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());
            data_section.extend_from_slice(payload);
            let pad = (32 - (data_section.len() % 32)) % 32;
            data_section.resize(data_section.len() + pad, 0);
        }
        let pad_header = (32 - (header.len() % 32)) % 32;
        header.resize(header.len() + pad_header, 0);
        let mut out_file = File::create(&gguf_path).unwrap();
        out_file.write_all(&header).unwrap();
        out_file.write_all(&data_section).unwrap();

        let file = GgufFile::open(&gguf_path).unwrap();
        let cfg_val = read_config_value_from_file(&file).unwrap();
        assert_eq!(cfg_val["model_type"], "qwen3_5_moe_text");
        let parsed = crate::config::parse_qwen35_config(cfg_val).unwrap();
        assert!(parsed.is_moe());
        assert_eq!(parsed.num_experts, 8);
        assert_eq!(parsed.num_experts_per_tok, 2);
        assert_eq!(parsed.layer_is_linear, vec![true, false]);
        let layout = qwen35_head_layout_from_file(&file).unwrap().unwrap();
        assert_eq!(layout.num_v_heads, 4);
        assert_eq!(layout.num_k_heads, 2);

        if crate::ffi::NativeLib::load(None).is_ok() {
            let res_model = crate::qwen35::Qwen35Model::load_with_moe_offload(
                &gguf_path, &parsed, 32, false, false, false, false, 0, 0, None,
            )
            .unwrap();
            let off_model = crate::qwen35::Qwen35Model::load_with_moe_offload(
                &gguf_path, &parsed, 32, false, false, false, false, 0, 4, None,
            )
            .unwrap();
            let r_pre = res_model.prefill(&[1, 2, 3, 4]).unwrap();
            let o_pre = off_model.prefill(&[1, 2, 3, 4]).unwrap();
            let diff = r_pre.iter().zip(o_pre.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "synthetic qwen35moe GGUF prefill diff={diff}");
            let r_dec = res_model.decode_step(5).unwrap();
            let o_dec = off_model.decode_step(5).unwrap();
            let d_diff = r_dec.iter().zip(o_dec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(d_diff < 1e-4, "synthetic qwen35moe GGUF decode diff={d_diff}");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn split_multipart_gguf_loads_metadata_and_tensors_across_shards() {
        let root = std::env::temp_dir().join(format!("swage-split-gguf-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let shard1 = root.join("tiny-00001-of-00002.gguf");
        let shard2 = root.join("tiny-00002-of-00002.gguf");

        let write_shard = |path: &Path, meta: &[(&str, &str)], tensor_name: &str, vals: &[f32]| {
            let mut header = Vec::new();
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&1u64.to_le_bytes());
            header.extend_from_slice(&(meta.len() as u64).to_le_bytes());
            for &(key, val) in meta {
                header.extend_from_slice(&(key.len() as u64).to_le_bytes());
                header.extend_from_slice(key.as_bytes());
                header.extend_from_slice(&8u32.to_le_bytes());
                header.extend_from_slice(&(val.len() as u64).to_le_bytes());
                header.extend_from_slice(val.as_bytes());
            }
            header.extend_from_slice(&(tensor_name.len() as u64).to_le_bytes());
            header.extend_from_slice(tensor_name.as_bytes());
            header.extend_from_slice(&1u32.to_le_bytes());
            header.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            header.extend_from_slice(&0u32.to_le_bytes()); // F32
            header.extend_from_slice(&0u64.to_le_bytes());
            let pad = (32 - (header.len() % 32)) % 32;
            header.resize(header.len() + pad, 0);
            let mut data = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let mut out = File::create(path).unwrap();
            out.write_all(&header).unwrap();
            out.write_all(&data).unwrap();
        };

        write_shard(
            &shard1,
            &[("general.architecture", "llama")],
            "t_first",
            &[1.0, 2.0, 3.0, 4.0],
        );
        write_shard(&shard2, &[], "t_second", &[5.0, 6.0, 7.0, 8.0]);

        assert_eq!(
            parse_split_gguf_filename("tiny-00001-of-00002.gguf"),
            Some(("tiny".to_string(), 1, 2))
        );
        assert!(parse_split_gguf_filename("tiny-Q4_K_M.gguf").is_none());

        for entry_path in [&shard1, &shard2] {
            let file = GgufFile::open(entry_path).unwrap();
            assert_eq!(file.architecture().unwrap(), "llama");
            assert_eq!(
                file.dequantize_to_f32(&file.tensors["t_first"]).unwrap(),
                vec![1.0, 2.0, 3.0, 4.0]
            );
            assert_eq!(
                file.dequantize_to_f32(&file.tensors["t_second"]).unwrap(),
                vec![5.0, 6.0, 7.0, 8.0]
            );
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn phase7_arch_mappings_cover_phi3_gemma_mistral3_qwen3moe_and_gptoss() {
        assert!(needs_rope_unpermute("mistral3", "model.layers.0.self_attn.q_proj.weight"));
        assert!(needs_rope_unpermute("mistral3", "model.layers.0.self_attn.k_proj.weight"));
        assert_eq!(
            gguf_to_hf_name_for_arch("phi3", "blk.0.attn_qkv.weight").as_deref(),
            Some("model.layers.0.self_attn.qkv_proj.weight")
        );
        assert_eq!(
            gguf_to_hf_name_for_arch("phi3", "blk.0.ffn_up.weight").as_deref(),
            Some("model.layers.0.mlp.gate_up_proj.weight")
        );
        assert_eq!(
            gguf_to_hf_name_for_arch("gemma3", "blk.0.post_attention_norm.weight").as_deref(),
            Some("model.layers.0.post_attention_layernorm.weight")
        );
        assert_eq!(
            gguf_to_hf_name_for_arch("gemma4", "blk.0.ffn_norm.weight").as_deref(),
            Some("model.layers.0.pre_feedforward_layernorm.weight")
        );
        assert_eq!(
            gguf_to_hf_name_for_arch("gemma4", "blk.0.post_ffw_norm.weight").as_deref(),
            Some("model.layers.0.post_feedforward_layernorm.weight")
        );
        assert_eq!(
            gguf_to_hf_name_for_arch("qwen3moe", "blk.0.ffn_gate_exps.weight").as_deref(),
            Some("model.language_model.layers.0.mlp.experts.gate_proj")
        );
        assert_eq!(
            gguf_to_hf_name_for_arch("gptoss", "blk.0.attn_sinks").as_deref(),
            Some("model.language_model.layers.0.self_attn.sinks")
        );
        let wrapped = serde_json::json!({
            "model_type": "wrapper_vlm",
            "text_config": { "model_type": "qwen3_5_text" }
        });
        assert!(crate::config::is_qwen35_raw_config(&wrapped));
    }
}
