//! Safe RAII wrapper around the native CUDA `Decoder` C ABI.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_void, CString};
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use rand::distributions::{Distribution, Uniform};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::Serialize;

use crate::cache::{weight_files, KernelCache, PackedCache, WeightSource};
use crate::config::{
    attention_budget, backend_index, has_mlp_lora, lora_target_mask, read_config_value,
    resolve_lora_alpha, resolve_lora_targets_slice, shape, specs, storage_index, validate_storage,
    Dims, ModelConfig, ParamSpec, RopeScaling, BACKENDS,
};
use crate::ffi::{check_status, cstr_non_empty, NativeLib};

const STREAM_WINDOW_ELEMENTS: usize = 8 * 1024 * 1024;
const BUFFER_FIELDS: [&str; 14] = [
    "values",
    "recomputed",
    "scales",
    "grads",
    "dy16",
    "carry",
    "attention_scratch",
    "frozen16",
    "pinned_host",
    "pair_workspace",
    "boundaries",
    "nf4_codes",
    "nf4_absmax",
    "weight16",
];

#[derive(Debug, Clone, Serialize)]
pub struct AttentionCandidate {
    pub ms: Option<f32>,
    pub workspace_bytes: usize,
    pub version: Option<usize>,
    pub relative_l2: Option<f32>,
    pub skipped: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AttentionReport {
    pub selected: String,
    pub candidates: BTreeMap<String, AttentionCandidate>,
    pub workspace_mib: i32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileReport {
    pub selection_s: f64,
    pub capture_s: f64,
    pub cache: String,
    pub attention_reused: bool,
    pub projections_reused: i32,
    pub weights_s: f64,
    pub nf4_cache: String,
    pub cache_read_s: f64,
    pub cache_write_s: f64,
    pub base_transfer_s: f64,
    pub nf4_transfer_and_pack_s: f64,
}

#[derive(Debug, Clone)]
pub struct DpoMetrics {
    pub loss: f64,
    #[allow(dead_code)]
    pub chosen_reward: f64,
    #[allow(dead_code)]
    pub rejected_reward: f64,
    pub margin: f64,
    pub accuracy: f64,
    pub grad_norm: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct GrpoGroupMetrics {
    pub loss: f64,
    pub mean_kl: f64,
    pub clip_fraction: f64,
    pub mean_abs_advantage: f64,
    pub grad_norm: f32,
}

#[derive(Debug, Clone)]
pub struct DecoderOptions<'a> {
    pub rank: usize,
    pub alpha: Option<f64>,
    pub rslora: bool,
    pub targets: Option<&'a [String]>,
    pub base: Option<&'a Path>,
    pub lr: f32,
    pub wd: f32,
    pub graph: bool,
    pub seed: u64,
    pub step: usize,
    pub adapter: Option<&'a Path>,
    pub bf16: bool,
    pub flash: bool,
    pub checkpoint_blocks: bool,
    pub checkpoint_layers: Option<usize>,
    pub backend: &'a str,
    pub workspace_mib: Option<i32>,
    pub activation_storage: &'a str,
    pub kernel_cache: Option<&'a Path>,
    pub nf4: bool,
    pub host_embeddings: bool,
    pub stream_embeddings: bool,
    pub nf4_cache: Option<&'a Path>,
    pub host_layers: usize,
    pub async_checkpoints: bool,
    pub packed: bool,
    pub quantize_lm_head: bool,
    pub kv_cache_quant: &'a str,
    pub optim_mode: &'a str,
    pub lib_override: Option<&'a Path>,
}

impl Default for DecoderOptions<'_> {
    fn default() -> Self {
        Self {
            rank: 0,
            alpha: None,
            rslora: false,
            targets: None,
            base: None,
            lr: 1e-4,
            wd: 0.01,
            graph: true,
            seed: 42,
            step: 0,
            adapter: None,
            bf16: false,
            flash: false,
            checkpoint_blocks: false,
            checkpoint_layers: None,
            backend: "auto",
            workspace_mib: None,
            activation_storage: "gpu",
            kernel_cache: None,
            nf4: false,
            host_embeddings: false,
            stream_embeddings: false,
            nf4_cache: None,
            host_layers: 0,
            async_checkpoints: false,
            packed: false,
            quantize_lm_head: false,
            kv_cache_quant: "bf16",
            optim_mode: "adamw",
            lib_override: None,
        }
    }
}

pub struct Decoder {
    pub(crate) library: Arc<NativeLib>,
    handle: *mut c_void,
    pub dims: Dims,
    pub targets: Vec<String>,
    pub alpha: f64,
    pub rslora: bool,
    pub nf4: bool,
    pub compact: bool,
    pub stream_embeddings: bool,
    pub packed: bool,
    pub rows: usize,
    pub vocab: usize,
    pub specs: Vec<ParamSpec>,
    pub spec_index: BTreeMap<String, usize>,
    pub trainable_names: Vec<String>,
    pub trainable_count: usize,
    pub step: usize,
    pub lr: f32,
    pub last_grad_norm: Option<f32>,
    pub nf4_count: i32,
    pub setup_s: f64,
    pub load_s: f64,
    pub cache_read_s: f64,
    pub cache_write_s: f64,
    pub base_transfer_s: f64,
    pub pack_transfer_s: f64,
    pub projection_hits: i32,
    pub buffer_bytes: BTreeMap<String, usize>,
    pub attention: Option<AttentionReport>,
    winner: i32,
    kernel_cache: KernelCache,
    nf4_cache_status: String,
    loss_scratch: Vec<f32>,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.library.lm_close)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

fn tensor_to_f32_vec(view: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect()),
        Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|bytes| bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            .collect()),
        Dtype::F16 => Ok(data
            .chunks_exact(2)
            .map(|bytes| half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            .collect()),
        other => bail!("Unsupported tensor dtype: {other:?}"),
    }
}

fn safetensors_header_len(path: &Path) -> Result<u64> {
    let mut file = File::open(path)?;
    let mut prefix = [0u8; 8];
    use std::io::Read;
    file.read_exact(&mut prefix)?;
    Ok(u64::from_le_bytes(prefix))
}

fn safetensors_data_offset(path: &Path, tensor_name: &str) -> Result<i64> {
    let header_len = safetensors_header_len(path)?;
    let mut file = File::open(path)?;
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(8))?;
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let header_json: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let offsets = header_json
        .get(tensor_name)
        .and_then(|entry| entry.get("data_offsets"))
        .and_then(serde_json::Value::as_array)
        .with_context(|| format!("Missing data_offsets for {tensor_name}"))?;
    let start = offsets
        .first()
        .and_then(serde_json::Value::as_u64)
        .context("Invalid tensor start offset")?;
    Ok((8 + header_len + start) as i64)
}

fn initial_tensor(
    name: &str,
    tensor_shape: &[usize],
    rng: &mut ChaCha8Rng,
    std_dev: f32,
) -> Vec<f32> {
    let count: usize = tensor_shape.iter().product();
    if name.ends_with(".bias") || name.contains(".lora_B.") {
        return vec![0.0f32; count];
    }
    if tensor_shape.len() == 1 {
        return vec![1.0f32; count];
    }
    if name.contains(".lora_A.") {
        let bound = 1.0f32 / (tensor_shape[1] as f32).sqrt();
        let uniform = Uniform::new(-bound, bound);
        return (0..count).map(|_| uniform.sample(rng)).collect();
    }
    (0..count)
        .map(|_| {
            let sample: f64 = StandardNormal.sample(rng);
            (sample as f32) * std_dev
        })
        .collect()
}

fn compute_rope(
    length: usize,
    head_dim: usize,
    theta: f64,
    scaling: &RopeScaling,
) -> Vec<f32> {
    let half_dim = head_dim / 2;
    let mut inv_freqs = Vec::with_capacity(half_dim);
    let mut attention_factor = 1.0f64;
    match *scaling {
        RopeScaling::None => {
            for pair in 0..half_dim {
                let exponent = -((pair * 2) as f64) / (head_dim as f64);
                inv_freqs.push(theta.powf(exponent));
            }
        }
        RopeScaling::Linear { factor } => {
            for pair in 0..half_dim {
                let exponent = -((pair * 2) as f64) / (head_dim as f64);
                inv_freqs.push(theta.powf(exponent) / factor);
            }
        }
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            let orig_ctx = original_max_position_embeddings as f64;
            let low_freq_wavelen = orig_ctx / low_freq_factor;
            let high_freq_wavelen = orig_ctx / high_freq_factor;
            for pair in 0..half_dim {
                let exponent = -((pair * 2) as f64) / (head_dim as f64);
                let base_freq = theta.powf(exponent);
                let wavelen = 2.0 * std::f64::consts::PI / base_freq;
                let adjusted = if wavelen < high_freq_wavelen {
                    base_freq
                } else if wavelen > low_freq_wavelen {
                    base_freq / factor
                } else {
                    let smooth = (orig_ctx / wavelen - low_freq_factor)
                        / (high_freq_factor - low_freq_factor);
                    (1.0 - smooth) * (base_freq / factor) + smooth * base_freq
                };
                inv_freqs.push(adjusted);
            }
        }
        RopeScaling::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            attention_factor: attn_scale,
        } => {
            attention_factor = attn_scale;
            let dim_f = head_dim as f64;
            let max_pos = original_max_position_embeddings as f64;
            let find_correction = |num_rotations: f64| -> f64 {
                (dim_f * (max_pos / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
                    / (2.0 * theta.ln())
            };
            let low = find_correction(beta_fast).floor().max(0.0);
            let high = find_correction(beta_slow).ceil().min((half_dim - 1) as f64);
            let span = if (low - high).abs() < 1e-12 {
                high + 0.001 - low
            } else {
                high - low
            };
            for pair in 0..half_dim {
                let exponent = -((pair * 2) as f64) / dim_f;
                let pos_freq = theta.powf(exponent);
                let inter = pos_freq / factor;
                let ramp = (((pair as f64) - low) / span).clamp(0.0, 1.0);
                let extrapolation = 1.0 - ramp;
                inv_freqs.push(inter * (1.0 - extrapolation) + pos_freq * extrapolation);
            }
        }
        RopeScaling::LongRope {
            factor,
            ref short_factor,
            ref long_factor,
            original_max_position_embeddings,
        } => {
            let ext_factors = if length > original_max_position_embeddings {
                long_factor
            } else {
                short_factor
            };
            attention_factor = if factor <= 1.0 {
                1.0
            } else {
                (1.0 + factor.ln() / (original_max_position_embeddings as f64).max(2.0).ln()).sqrt()
            };
            for pair in 0..half_dim {
                let exponent = -((pair * 2) as f64) / (head_dim as f64);
                let ext = ext_factors.get(pair).copied().unwrap_or(1.0);
                inv_freqs.push(theta.powf(exponent) / ext);
            }
        }
    }
    let mut rope = vec![0.0f32; length * head_dim];
    for pos in 0..length {
        let row = &mut rope[pos * head_dim..(pos + 1) * head_dim];
        for pair in 0..half_dim {
            let angle = (pos as f64) * inv_freqs[pair];
            row[pair] = (angle.cos() * attention_factor) as f32;
            row[pair + half_dim] = (angle.sin() * attention_factor) as f32;
        }
    }
    rope
}

fn validate_all_finite(values: &[f32], label: &str) -> Result<()> {
    if values.iter().any(|entry| !entry.is_finite()) {
        bail!("Nonfinite tensor {label}");
    }
    Ok(())
}

impl Decoder {
    pub fn new(
        config: &ModelConfig,
        batch: usize,
        length: usize,
        options: DecoderOptions<'_>,
        existing_source: Option<&WeightSource>,
    ) -> Result<Self> {
        if options.nf4_cache.is_some() && (!options.nf4 || options.base.is_none()) {
            bail!("The packed cache needs NF4 and a pretrained base");
        }
        if options.packed && matches!(options.backend, "cudnn" | "cutlass") {
            bail!("Sequence packing requires the native or auto attention backend");
        }
        let chosen_backend = backend_index(options.backend)?;
        if matches!(options.backend, "cudnn" | "cutlass") && !(options.bf16 && options.flash) {
            bail!("Vendor attention requires BF16 and FlashAttention");
        }
        let mode = if options.bf16 && options.flash {
            chosen_backend as i32
        } else {
            0
        };
        let dims = shape(config, batch, length, options.rank)?;
        let targets = match options.targets {
            Some(list) => resolve_lora_targets_slice(list, options.rank)?,
            None => crate::config::resolve_lora_targets(None, options.rank)?,
        };
        let alpha = resolve_lora_alpha(options.alpha, options.rank)?;
        let target_mask = lora_target_mask(&targets);
        let lora_scale = if options.rank > 0 {
            if options.rslora {
                (alpha / (options.rank as f64).sqrt()) as f32
            } else {
                (alpha / (options.rank as f64)) as f32
            }
        } else {
            1.0
        };
        let resolved_ckpt = options
            .checkpoint_layers
            .unwrap_or(if options.checkpoint_blocks {
                dims.layers
            } else {
                0
            });
        if resolved_ckpt > dims.layers {
            bail!("Use 0 to depth checkpoint layers");
        }
        if matches!(options.activation_storage, "host" | "bf16-host") && resolved_ckpt != dims.layers
        {
            bail!("Host checkpoints require checkpointing all layers");
        }
        let checkpoint_blocks = resolved_ckpt > 0;
        let workspace_mib = attention_budget(
            options.workspace_mib,
            &dims,
            options.nf4,
            checkpoint_blocks,
        )?;
        validate_storage(
            options.activation_storage,
            options.bf16,
            options.flash,
            options.rank,
            checkpoint_blocks,
            dims.layers,
        )?;
        let head_dim = dims.head_dim;
        let q_dim = dims.q_dim();
        if options.flash
            && !(head_dim == 64 || (options.bf16 && head_dim == 128))
        {
            bail!("Flash attention requires head dimension 64 or BF16 with dimension 128");
        }
        if options.quantize_lm_head && !options.nf4 {
            bail!("NF4 lm_head requires --nf4");
        }
        if options.nf4
            && !(options.bf16
                && options.flash
                && options.rank > 0
                && dims.hidden % 64 == 0
                && q_dim % 64 == 0)
        {
            bail!("NF4 requires BF16 flash LoRA and a hidden size divisible by 64");
        }
        if options.stream_embeddings && options.base.is_none() {
            bail!("Streamed embeddings require BF16 pretrained shards");
        }
        let host_embeddings = options.host_embeddings || options.stream_embeddings;
        if host_embeddings && (!options.nf4 || config.tie_word_embeddings) {
            bail!("Host embeddings require NF4 and an untied head");
        }
        if options.host_layers != 0
            && !((3..=dims.layers).contains(&options.host_layers)
                && options.nf4
                && resolved_ckpt == dims.layers)
        {
            bail!("Use 3 to depth host layers with all layers checkpointed in NF4 and the standard gate");
        }
        if options.async_checkpoints
            && !matches!(options.activation_storage, "host" | "bf16-host")
        {
            bail!("Async copies require host or bf16-host checkpoints");
        }
        let quant_mode: i32 = if options.stream_embeddings {
            5
        } else if host_embeddings {
            2
        } else {
            i32::from(options.nf4)
        };
        let compact = options.bf16 && options.rank > 0;
        let rows = dims.batch * dims.length;
        let vocab = dims.vocab;
        let head_rows = if compact { rows.min(256) } else { rows };
        if head_rows * vocab >= (1usize << 31)
            || (!options.flash && rows * dims.length * dims.heads >= (1usize << 31))
        {
            bail!("Dense tensor too large. Use BF16 LoRA with FlashAttention.");
        }
        let qkv_bias = config.model_type == "qwen2";
        let qk_norm = matches!(
            config.model_type.as_str(),
            "qwen3" | "gemma3" | "gemma3_text" | "gemma4"
        );
        let spec_list = specs(
            &dims,
            config.tie_word_embeddings,
            qkv_bias,
            qk_norm,
            &targets,
        );
        let mut spec_index = BTreeMap::new();
        let mut trainable_names = Vec::new();
        let mut trainable_count = 0usize;
        let mut total_count = 0usize;
        for (index, item) in spec_list.iter().enumerate() {
            let count = item.numel();
            if count >= (1usize << 31) {
                bail!("Parameter tensor exceeds native limits");
            }
            total_count += count;
            spec_index.insert(item.name.clone(), index);
            if options.rank == 0 || item.name.contains(".lora_") {
                trainable_names.push(item.name.clone());
                trainable_count += count;
            }
        }
        let frozen_count = total_count - trainable_count;
        if trainable_count >= (1usize << 31) || options.step >= (1usize << 31) {
            bail!("Parameter count or step exceeds native limits");
        }
        if !config.rope_theta.is_finite() || config.rope_theta <= 0.0 {
            bail!("Invalid rope_theta");
        }
        let rope_dim = config.rotary_dim.unwrap_or(head_dim);
        let mut rope = compute_rope(dims.length, rope_dim, config.rope_theta, &config.rope_scaling);
        if rope_dim < head_dim {
            // Decoder::init copies time * head_dim floats; keep the [0..time * rope_dim] prefix intact.
            rope.resize(dims.length * head_dim, 0.0);
        }
        let storage_idx = storage_index(options.activation_storage)? as i32;
        let mut layout = vec![
            dims.batch as i32,
            dims.length as i32,
            dims.hidden as i32,
            dims.heads as i32,
            dims.kv_heads as i32,
            dims.intermediate as i32,
            dims.vocab as i32,
            dims.rank as i32,
            dims.layers as i32,
            i32::from(options.bf16),
            i32::from(options.flash),
            i32::from(config.tie_word_embeddings),
            i32::from(checkpoint_blocks),
            if qk_norm { 2 } else { i32::from(qkv_bias) },
            mode,
            workspace_mib,
            storage_idx,
        ];

        let library = NativeLib::load(options.lib_override)?;
        if options.stream_embeddings && library.lm_embedding_source.is_none() {
            bail!("Rebuild the native library for streamed embeddings");
        }
        if qk_norm && library.lm_supports_qk_norm.is_none() {
            bail!("Rebuild swage native for Qwen3 query and key normalization");
        }
        let started_setup = Instant::now();
        let vendor = library.has_vendor();
        let cudnn_pair = if vendor && (mode == 1 || mode == 3) {
            library.cudnn()
        } else {
            None
        };
        let cache_dir = if options.bf16 && options.rank > 0 {
            options.kernel_cache
        } else {
            None
        };
        let identity = if cache_dir.is_some() {
            library.identity()?
        } else {
            [0i32; 9]
        };
        let mut cache_key = layout.clone();
        cache_key.push(quant_mode);
        cache_key.push(options.host_layers as i32);
        cache_key.push(i32::from(options.async_checkpoints));
        if options.rank > 0 && target_mask != 5 {
            cache_key.push(target_mask);
        }
        if options.packed {
            cache_key.push(1024);
        }
        if resolved_ckpt > 0 && resolved_ckpt < dims.layers {
            cache_key.push(2048);
            cache_key.push(resolved_ckpt as i32);
        }
        if q_dim != dims.hidden {
            cache_key.push(4096);
            cache_key.push(head_dim as i32);
        }
        if options.quantize_lm_head {
            cache_key.push(8192);
        }
        let runtime_key = [
            usize::from(vendor),
            cudnn_pair.map(|(_, version)| version).unwrap_or(0),
        ];
        let kernel_cache = KernelCache::open(
            cache_dir,
            identity,
            &cache_key,
            options.graph,
            runtime_key,
            &library.path,
        );
        layout.push(kernel_cache.attention);
        layout.push(quant_mode);

        let cudnn_handle = cudnn_pair
            .map(|(handle, _)| handle)
            .unwrap_or(std::ptr::null_mut());
        let custom_lora = options.rank > 0 && (target_mask != 5 || lora_scale != 1.0);
        let mut raw_handle: *mut c_void = std::ptr::null_mut();
        unsafe {
            let status = if let Some(create_v13) = library.lm_create_v13 {
                create_v13(
                    &mut raw_handle,
                    layout.as_ptr(),
                    frozen_count,
                    trainable_count as i32,
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    options.lr,
                    options.wd,
                    i32::from(options.graph),
                    options.step as i32,
                    cudnn_handle,
                    options.host_layers as i32,
                    i32::from(options.async_checkpoints),
                    target_mask,
                    lora_scale,
                    i32::from(options.packed),
                    resolved_ckpt as i32,
                    head_dim as i32,
                    i32::from(options.quantize_lm_head),
                )
            } else if options.quantize_lm_head {
                bail!("Rebuild the native library for NF4 lm_head");
            } else if let Some(create_v12) = library.lm_create_v12 {
                create_v12(
                    &mut raw_handle,
                    layout.as_ptr(),
                    frozen_count,
                    trainable_count as i32,
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    options.lr,
                    options.wd,
                    i32::from(options.graph),
                    options.step as i32,
                    cudnn_handle,
                    options.host_layers as i32,
                    i32::from(options.async_checkpoints),
                    target_mask,
                    lora_scale,
                    i32::from(options.packed),
                    resolved_ckpt as i32,
                    head_dim as i32,
                )
            } else if q_dim != dims.hidden {
                bail!("Rebuild the native library for decoupled head_dim");
            } else if let Some(create_v11) = library.lm_create_v11 {
                create_v11(
                    &mut raw_handle,
                    layout.as_ptr(),
                    frozen_count,
                    trainable_count as i32,
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    options.lr,
                    options.wd,
                    i32::from(options.graph),
                    options.step as i32,
                    cudnn_handle,
                    options.host_layers as i32,
                    i32::from(options.async_checkpoints),
                    target_mask,
                    lora_scale,
                    i32::from(options.packed),
                    resolved_ckpt as i32,
                )
            } else if resolved_ckpt > 0 && resolved_ckpt < dims.layers {
                bail!("Rebuild the native library for selective checkpointing");
            } else if let Some(create_v10) = library.lm_create_v10 {
                create_v10(
                    &mut raw_handle,
                    layout.as_ptr(),
                    frozen_count,
                    trainable_count as i32,
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    options.lr,
                    options.wd,
                    i32::from(options.graph),
                    options.step as i32,
                    cudnn_handle,
                    options.host_layers as i32,
                    i32::from(options.async_checkpoints),
                    target_mask,
                    lora_scale,
                    i32::from(options.packed),
                )
            } else if options.packed {
                bail!("Rebuild the native library for sequence packing");
            } else if let Some(create_v9) = library.lm_create_v9 {
                create_v9(
                    &mut raw_handle,
                    layout.as_ptr(),
                    frozen_count,
                    trainable_count as i32,
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    options.lr,
                    options.wd,
                    i32::from(options.graph),
                    options.step as i32,
                    cudnn_handle,
                    options.host_layers as i32,
                    i32::from(options.async_checkpoints),
                    target_mask,
                    lora_scale,
                )
            } else if custom_lora {
                bail!("Rebuild the native library for custom LoRA targets or alpha");
            } else if options.host_layers > 0 || options.async_checkpoints {
                let Some(create_v8) = library.lm_create_v8 else {
                    bail!("Rebuild the native library for asynchronous transfers");
                };
                create_v8(
                    &mut raw_handle,
                    layout.as_ptr(),
                    frozen_count,
                    trainable_count as i32,
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    options.lr,
                    options.wd,
                    i32::from(options.graph),
                    options.step as i32,
                    cudnn_handle,
                    options.host_layers as i32,
                    i32::from(options.async_checkpoints),
                )
            } else {
                (library.lm_create_v7)(
                    &mut raw_handle,
                    layout.as_ptr(),
                    frozen_count,
                    trainable_count as i32,
                    rope.as_ptr(),
                    config.rms_norm_eps,
                    options.lr,
                    options.wd,
                    i32::from(options.graph),
                    options.step as i32,
                    cudnn_handle,
                )
            };
            check_status(status)?;
        }

        let needs_arch_opts = config.mlp_act != crate::config::MlpActivation::Silu
            || config.rms_unit_offset
            || (config.embed_scale - 1.0).abs() > 1e-6
            || config.sliding_window.is_some()
            || config.rotary_dim.is_some();
        if needs_arch_opts {
            let set_arch = library
                .lm_set_arch_options
                .context("Rebuild the native library for Gemma3/4 / Mistral3 / Phi3 support")?;
            let sliding_flags: Vec<i32> = config
                .sliding_window_pattern
                .iter()
                .map(|&flag| i32::from(flag))
                .collect();
            let local_rope_vec = config.rope_local_theta.map(|local_theta| {
                compute_rope(dims.length, rope_dim, local_theta, &RopeScaling::None)
            });
            let (local_ptr, local_len) = match local_rope_vec.as_ref() {
                Some(values) => (values.as_ptr(), values.len() as i32),
                None => (std::ptr::null(), 0),
            };
            let flags_ptr = if sliding_flags.len() == dims.layers {
                sliding_flags.as_ptr()
            } else {
                std::ptr::null()
            };
            unsafe {
                check_status(set_arch(
                    raw_handle,
                    config.mlp_act as i32,
                    i32::from(config.rms_unit_offset),
                    config.embed_scale,
                    config.sliding_window.unwrap_or(0) as i32,
                    flags_ptr,
                    local_ptr,
                    local_len,
                    config.rotary_dim.unwrap_or(0) as i32,
                ))?;
            }
        }

        let mut decoder = Self {
            library,
            handle: raw_handle,
            dims,
            targets,
            alpha,
            rslora: options.rslora,
            nf4: options.nf4,
            compact,
            stream_embeddings: options.stream_embeddings,
            packed: options.packed,
            rows,
            vocab,
            specs: spec_list,
            spec_index,
            trainable_names,
            trainable_count,
            step: options.step,
            lr: options.lr,
            last_grad_norm: None,
            nf4_count: 0,
            setup_s: started_setup.elapsed().as_secs_f64(),
            load_s: 0.0,
            cache_read_s: 0.0,
            cache_write_s: 0.0,
            base_transfer_s: 0.0,
            pack_transfer_s: 0.0,
            projection_hits: 0,
            buffer_bytes: BTreeMap::new(),
            attention: None,
            winner: -1,
            kernel_cache,
            nf4_cache_status: "disabled".into(),
            loss_scratch: vec![0.0f32; rows],
        };

        if options.bf16 && options.flash {
            decoder.attention = Some(decoder.query_attention(workspace_mib)?);
        }
        if options.kv_cache_quant.eq_ignore_ascii_case("q8_0") {
            decoder.set_kv_quant(1)?;
        } else if !options.kv_cache_quant.eq_ignore_ascii_case("bf16") {
            bail!(
                "Unsupported kv_cache_quant `{}` (expected bf16 or q8_0)",
                options.kv_cache_quant
            );
        }
        if options.optim_mode.eq_ignore_ascii_case("adamw8bit") {
            decoder.set_optimizer_mode(1)?;
        } else if !options.optim_mode.eq_ignore_ascii_case("adamw") {
            bail!(
                "Unsupported optim_mode `{}` (expected adamw or adamw8bit)",
                options.optim_mode
            );
        }
        if config.is_bidirectional {
            decoder.set_causal(false)?;
        }
        decoder.nf4_count = unsafe { (decoder.library.lm_nf4_count)(decoder.handle) };
        let mut sizes = [0usize; BUFFER_FIELDS.len()];
        unsafe {
            (decoder.library.lm_memory)(decoder.handle, sizes.as_mut_ptr());
        }
        for (field, size) in BUFFER_FIELDS.iter().zip(sizes.iter()) {
            decoder.buffer_bytes.insert((*field).to_string(), *size);
        }
        let mut cache_codes_bytes = decoder.buffer_bytes["nf4_codes"];
        let cache_absmax_bytes = decoder.buffer_bytes["nf4_absmax"];
        if options.host_layers > 0 {
            let layer_bytes = cache_absmax_bytes * 16 / dims.layers;
            decoder
                .buffer_bytes
                .insert("pinned_codes".into(), options.host_layers * layer_bytes);
            cache_codes_bytes = layer_bytes * dims.layers;
        }
        if host_embeddings {
            let mut window = rows;
            if let Some(window_fn) = decoder.library.lm_embedding_window_rows {
                window = window.min(unsafe { window_fn() } as usize);
                decoder
                    .buffer_bytes
                    .insert("pinned_embedding_rows".into(), window * dims.hidden * 2);
            }
            let resident = if options.stream_embeddings { 0 } else { vocab };
            decoder
                .buffer_bytes
                .insert("embedding_host".into(), (resident + window) * dims.hidden * 2);
        }

        let load_started = Instant::now();
        let owned_source;
        let base_is_prepacked = options
            .base
            .map(|dir| {
                dir.join(crate::pack::SWAGE_QUANT_CONFIG).is_file()
                    || crate::gguf::is_gguf_path(dir)
            })
            .unwrap_or(false);
        let active_source = if let Some(base_dir) = options.base {
            if options.nf4_cache.is_some() && !base_is_prepacked {
                if let Some(existing) = existing_source {
                    existing.verify(base_dir)?;
                    Some(existing)
                } else {
                    owned_source = WeightSource::open(base_dir)?;
                    Some(&owned_source)
                }
            } else {
                None
            }
        } else {
            None
        };
        let mut packed_cache = match (options.nf4_cache, active_source) {
            (Some(dir), Some(source)) => {
                if decoder.library.lm_packed_v2.is_none() {
                    bail!("Rebuild native library to use --nf4-cache");
                }
                Some(PackedCache::new(
                    dir,
                    source,
                    cache_codes_bytes,
                    cache_absmax_bytes,
                )?)
            }
            _ => None,
        };

        decoder.initialize(
            config,
            options.base,
            options.seed,
            options.adapter,
            packed_cache.as_mut(),
            active_source,
        )?;
        if let Some(source) = active_source {
            if let Some(base_dir) = options.base {
                source.verify(base_dir)?;
            }
        }
        if let Some(cache) = packed_cache {
            decoder.nf4_cache_status = cache.status;
        }
        decoder.load_s = load_started.elapsed().as_secs_f64();

        if mode == 3 {
            if let Some(ref report) = decoder.attention {
                let cudnn_skipped = report
                    .candidates
                    .get("cudnn")
                    .and_then(|cand| cand.skipped.as_deref());
                if cudnn_skipped != Some("insufficient probe memory") {
                    let selected_idx = backend_index(&report.selected)? as i32;
                    decoder.winner = selected_idx;
                    let projections = decoder.kernel_cache.projections.clone();
                    decoder.kernel_cache.save(selected_idx, &projections);
                }
            }
        }
        let _ = has_mlp_lora(&decoder.targets);
        Ok(decoder)
    }

    fn query_attention(&self, workspace_mib: i32) -> Result<AttentionReport> {
        let mut candidates = BTreeMap::new();
        let mut chosen = 0i32;
        for (index, name) in BACKENDS[..3].iter().enumerate() {
            let mut ms = 0.0f32;
            let mut rel = 0.0f32;
            let mut size = 0usize;
            let mut version = 0usize;
            let reason_ptr = unsafe {
                (self.library.lm_sdpa)(
                    self.handle,
                    index as i32,
                    &mut chosen,
                    &mut ms,
                    &mut rel,
                    &mut size,
                    &mut version,
                )
            };
            let skipped = unsafe { cstr_non_empty(reason_ptr) };
            let relative_l2 = if skipped.is_none() { Some(rel) } else { None };
            candidates.insert(
                (*name).to_string(),
                AttentionCandidate {
                    ms: if ms != 0.0 { Some(ms) } else { None },
                    workspace_bytes: size,
                    version: if version != 0 { Some(version) } else { None },
                    relative_l2,
                    skipped,
                },
            );
        }
        Ok(AttentionReport {
            selected: BACKENDS[chosen as usize].to_string(),
            candidates,
            workspace_mib,
        })
    }

    pub fn profile(&self) -> ProfileReport {
        let mut seconds = [0.0f64; 2];
        let reused = unsafe { (self.library.lm_profile)(self.handle, seconds.as_mut_ptr()) };
        ProfileReport {
            selection_s: seconds[0],
            capture_s: seconds[1],
            cache: self.kernel_cache.status.clone(),
            attention_reused: reused != 0,
            projections_reused: self.projection_hits,
            weights_s: self.load_s,
            nf4_cache: self.nf4_cache_status.clone(),
            cache_read_s: self.cache_read_s,
            cache_write_s: self.cache_write_s,
            base_transfer_s: self.base_transfer_s,
            nf4_transfer_and_pack_s: self.pack_transfer_s,
        }
    }

    fn packed_transfer(&self, data: &mut [u8], read_from_gpu: bool) -> Result<()> {
        let func = self
            .library
            .lm_packed_v2
            .context("Native library missing lm_packed_v2")?;
        unsafe {
            check_status(func(
                self.handle,
                data.as_mut_ptr() as *mut c_void,
                data.len(),
                i32::from(read_from_gpu),
            ))
        }
    }

    fn transfer_raw_bf16(&self, index: i32, bytes: &[u8]) -> Result<()> {
        let count = bytes.len() / 2;
        unsafe {
            check_status((self.library.lm_tensor_v2)(
                self.handle,
                index,
                bytes.as_ptr() as *mut c_void,
                count as i32,
                0,
                2,
            ))
        }
    }

    fn upload_tensor_f32_or_bf16(&mut self, key: &str, values: &[f32]) -> Result<()> {
        let spec_idx = *self
            .spec_index
            .get(key)
            .with_context(|| format!("Unknown target tensor `{key}`"))?;
        let spec = &self.specs[spec_idx];
        let is_compact_2d = self.compact
            && spec.shape.len() == 2
            && !self.trainable_names.iter().any(|name| name == key);
        if is_compact_2d {
            let mut raw_bf16 = Vec::with_capacity(values.len() * 2);
            for &value in values {
                raw_bf16.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
            self.transfer_raw_bf16(spec_idx as i32, &raw_bf16)?;
        } else {
            self.write_f32(key, values)?;
        }
        Ok(())
    }

    fn initialize_from_frontier_safetensors(
        &mut self,
        config: &ModelConfig,
        base_dir: &Path,
    ) -> Result<()> {
        let (paths, _) = weight_files(base_dir)?;
        let q_dim = self.dims.q_dim();
        let kv_dim = self.dims.kv_dim();
        let hidden = self.dims.hidden;
        let intermediate = self.dims.intermediate;
        let mut pre_ffn_norms: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut post_ffn_norms: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut loaded_keys: BTreeSet<String> = BTreeSet::new();

        for path in &paths {
            let file = File::open(path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let tensors = SafeTensors::deserialize(&mmap)?;
            for raw_key in tensors.names() {
                if raw_key.starts_with("vision_tower.")
                    || raw_key.starts_with("multi_modal_projector.")
                    || raw_key.starts_with("model.visual.")
                {
                    continue;
                }
                let normalized = if let Some(rest) = raw_key.strip_prefix("language_model.") {
                    rest.to_string()
                } else if let Some(rest) = raw_key.strip_prefix("model.language_model.") {
                    format!("model.{rest}")
                } else {
                    raw_key.to_string()
                };
                if normalized.contains("pre_feedforward_layernorm.weight") {
                    if let Some(layer_str) = normalized
                        .strip_prefix("model.layers.")
                        .and_then(|rest| rest.split('.').next())
                    {
                        let layer_index: usize = layer_str.parse()?;
                        let view = tensors.tensor(raw_key)?;
                        pre_ffn_norms.insert(layer_index, tensor_to_f32_vec(&view)?);
                    }
                    continue;
                }
                if normalized.contains("post_feedforward_layernorm.weight") {
                    if let Some(layer_str) = normalized
                        .strip_prefix("model.layers.")
                        .and_then(|rest| rest.split('.').next())
                    {
                        let layer_index: usize = layer_str.parse()?;
                        let view = tensors.tensor(raw_key)?;
                        post_ffn_norms.insert(layer_index, tensor_to_f32_vec(&view)?);
                    }
                    continue;
                }
                // Split fused Phi-3 / Phi-4 qkv_proj -> q_proj, k_proj, v_proj.
                if let Some(prefix) = normalized.strip_suffix(".self_attn.qkv_proj.weight") {
                    let view = tensors.tensor(raw_key)?;
                    let expected = [q_dim + 2 * kv_dim, hidden];
                    if view.shape() != expected {
                        bail!("Unexpected shape for fused `{raw_key}`: expected {expected:?}, got {:?}", view.shape());
                    }
                    let values = tensor_to_f32_vec(&view)?;
                    let q_end = q_dim * hidden;
                    let k_end = (q_dim + kv_dim) * hidden;
                    let q_key = format!("{prefix}.self_attn.q_proj.weight");
                    let k_key = format!("{prefix}.self_attn.k_proj.weight");
                    let v_key = format!("{prefix}.self_attn.v_proj.weight");
                    self.upload_tensor_f32_or_bf16(&q_key, &values[..q_end])?;
                    self.upload_tensor_f32_or_bf16(&k_key, &values[q_end..k_end])?;
                    self.upload_tensor_f32_or_bf16(&v_key, &values[k_end..])?;
                    loaded_keys.insert(q_key);
                    loaded_keys.insert(k_key);
                    loaded_keys.insert(v_key);
                    continue;
                }
                // Split fused Phi-3 / Phi-4 gate_up_proj -> gate_proj, up_proj.
                if let Some(prefix) = normalized.strip_suffix(".mlp.gate_up_proj.weight") {
                    let view = tensors.tensor(raw_key)?;
                    let expected = [2 * intermediate, hidden];
                    if view.shape() != expected {
                        bail!("Unexpected shape for fused `{raw_key}`: expected {expected:?}, got {:?}", view.shape());
                    }
                    let values = tensor_to_f32_vec(&view)?;
                    let split = intermediate * hidden;
                    let gate_key = format!("{prefix}.mlp.gate_proj.weight");
                    let up_key = format!("{prefix}.mlp.up_proj.weight");
                    self.upload_tensor_f32_or_bf16(&gate_key, &values[..split])?;
                    self.upload_tensor_f32_or_bf16(&up_key, &values[split..])?;
                    loaded_keys.insert(gate_key);
                    loaded_keys.insert(up_key);
                    continue;
                }
                if !self.spec_index.contains_key(&normalized) {
                    if config.tie_word_embeddings && normalized == "lm_head.weight" {
                        continue;
                    }
                    continue;
                }
                let view = tensors.tensor(raw_key)?;
                let spec_idx = self.spec_index[&normalized];
                if view.shape() != self.specs[spec_idx].shape.as_slice() {
                    bail!(
                        "Unexpected shape for `{raw_key}`: expected {:?}, got {:?}",
                        self.specs[spec_idx].shape,
                        view.shape()
                    );
                }
                let values = tensor_to_f32_vec(&view)?;
                self.upload_tensor_f32_or_bf16(&normalized, &values)?;
                loaded_keys.insert(normalized);
            }
        }
        for spec in &self.specs {
            if !spec.name.contains(".lora_") && !loaded_keys.contains(&spec.name) {
                bail!("Missing required weight tensor `{}` in {}", spec.name, base_dir.display());
            }
        }
        if config.post_norms {
            let set_norms = self
                .library
                .lm_set_gemma_post_norms
                .context("Rebuild the native library for Gemma 3/4 post-norms")?;
            for layer_index in 0..self.dims.layers {
                let pre = pre_ffn_norms
                    .get(&layer_index)
                    .with_context(|| format!("Missing Gemma pre_feedforward_layernorm for layer {layer_index}"))?;
                let post = post_ffn_norms
                    .get(&layer_index)
                    .with_context(|| format!("Missing Gemma post_feedforward_layernorm for layer {layer_index}"))?;
                unsafe {
                    check_status(set_norms(
                        self.handle,
                        layer_index as i32,
                        pre.as_ptr(),
                        post.as_ptr(),
                        hidden as i32,
                    ))?;
                }
            }
        }
        if self.compact {
            unsafe {
                check_status((self.library.lm_check_base)(self.handle))?;
            }
        }
        Ok(())
    }

    fn initialize_from_gguf(&mut self, config: &ModelConfig, base_path: &Path) -> Result<()> {
        if self.stream_embeddings {
            bail!("--stream-embeddings requires an all-BF16 safetensors shard, not GGUF");
        }
        let gguf_file = crate::gguf::GgufFile::open(base_path)?;
        let disk_config = crate::gguf::read_config_value_from_file(&gguf_file)?;
        if disk_config != config.raw {
            bail!("Base GGUF configuration mismatch");
        }
        if config.post_norms && config.ple_dim.is_some() && gguf_file.tensors.contains_key("per_layer_token_embd.weight") {
            bail!("Gemma 4 GGUF contains per-layer embeddings (`per_layer_token_embd.weight`), which are not yet supported on the GGUF path");
        }
        let arch = gguf_file.architecture()?.to_string();
        let hf_map = crate::gguf::hf_tensor_map(&gguf_file);
        let head_name = "lm_head.weight";
        let embed_name = "model.embed_tokens.weight";
        let q_dim = self.dims.q_dim();
        let kv_dim = self.dims.kv_dim();
        let hidden = self.dims.hidden;
        let intermediate = self.dims.intermediate;
        let mut pre_ffn_norms: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut post_ffn_norms: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut loaded_keys: BTreeSet<String> = BTreeSet::new();

        // Handle fused Phi-3/Phi-4 GGUF projections (`qkv_proj` / `gate_up_proj`) up front.
        if config.model_type == "phi3" {
            for layer_index in 0..self.dims.layers {
                let qkv_key = format!("model.layers.{layer_index}.self_attn.qkv_proj.weight");
                if let Some(&info) = hf_map.get(&qkv_key) {
                    let expected = [q_dim + 2 * kv_dim, hidden];
                    if info.hf_shape() != expected {
                        bail!("Unexpected shape for fused GGUF `{qkv_key}`: expected {expected:?}, got {:?}", info.hf_shape());
                    }
                    let values = gguf_file.dequantize_to_f32(info)?;
                    let q_end = q_dim * hidden;
                    let k_end = (q_dim + kv_dim) * hidden;
                    let q_key = format!("model.layers.{layer_index}.self_attn.q_proj.weight");
                    let k_key = format!("model.layers.{layer_index}.self_attn.k_proj.weight");
                    let v_key = format!("model.layers.{layer_index}.self_attn.v_proj.weight");
                    self.upload_tensor_f32_or_bf16(&q_key, &values[..q_end])?;
                    self.upload_tensor_f32_or_bf16(&k_key, &values[q_end..k_end])?;
                    self.upload_tensor_f32_or_bf16(&v_key, &values[k_end..])?;
                    loaded_keys.insert(q_key);
                    loaded_keys.insert(k_key);
                    loaded_keys.insert(v_key);
                }
                let gate_up_key = format!("model.layers.{layer_index}.mlp.gate_up_proj.weight");
                if let Some(&info) = hf_map.get(&gate_up_key) {
                    let expected = [2 * intermediate, hidden];
                    if info.hf_shape() != expected {
                        bail!("Unexpected shape for fused GGUF `{gate_up_key}`: expected {expected:?}, got {:?}", info.hf_shape());
                    }
                    let values = gguf_file.dequantize_to_f32(info)?;
                    let split = intermediate * hidden;
                    let gate_key = format!("model.layers.{layer_index}.mlp.gate_proj.weight");
                    let up_key = format!("model.layers.{layer_index}.mlp.up_proj.weight");
                    self.upload_tensor_f32_or_bf16(&gate_key, &values[..split])?;
                    self.upload_tensor_f32_or_bf16(&up_key, &values[split..])?;
                    loaded_keys.insert(gate_key);
                    loaded_keys.insert(up_key);
                }
            }
        }

        let spec_count = self.specs.len();
        for index in 0..spec_count {
            let key = self.specs[index].name.clone();
            if key.contains(".lora_") || loaded_keys.contains(&key) {
                continue;
            }
            let expected_shape = self.specs[index].shape.clone();
            let info = *hf_map
                .get(&key)
                .with_context(|| format!("GGUF missing required tensor `{key}`"))?;
            if info.hf_shape() != expected_shape {
                bail!(
                    "Unexpected shape for GGUF tensor `{key}`: expected {expected_shape:?}, got {:?}",
                    info.hf_shape()
                );
            }
            let is_projection = self.nf4 && key.ends_with("_proj.weight");
            let is_compact_2d = self.compact
                && expected_shape.len() == 2
                && !self.trainable_names.iter().any(|name| name == &key);
            let unpermute = crate::gguf::needs_rope_unpermute(&arch, &key);
            let can_use_native_ggml = self.trainable_names.is_empty()
                && expected_shape.len() == 2
                && !unpermute
                && key != embed_name
                && !(config.tie_word_embeddings && key == head_name)
                && self.library.lm_write_ggml.is_some()
                && matches!(
                    info.ggml_type,
                    crate::gguf::GGML_TYPE_Q8_0
                        | crate::gguf::GGML_TYPE_Q4_K
                        | crate::gguf::GGML_TYPE_Q6_K
                );
            let started = Instant::now();
            if can_use_native_ggml {
                let (block_elems, _) = crate::gguf::ggml_type_geometry(info.ggml_type)?;
                if expected_shape[1] % block_elems == 0 {
                    let raw_bytes = gguf_file.tensor_bytes(info)?;
                    let write_ggml = self.library.lm_write_ggml.unwrap();
                    unsafe {
                        check_status(write_ggml(
                            self.handle,
                            index as i32,
                            info.ggml_type as i32,
                            raw_bytes.as_ptr() as *const c_void,
                            raw_bytes.len(),
                        ))?;
                    }
                    self.base_transfer_s += started.elapsed().as_secs_f64();
                    continue;
                }
            }
            if is_compact_2d {
                let mut raw_bf16 = gguf_file.dequantize_to_bf16(info)?;
                if unpermute {
                    raw_bf16 = crate::gguf::unpermute_rope_rows_bf16(
                        &raw_bf16,
                        expected_shape[0],
                        expected_shape[1],
                        self.dims.head_dim,
                    )?;
                }
                if self.nf4
                    && !config.tie_word_embeddings
                    && (key == head_name || key == embed_name)
                {
                    if let Some(slice_fn) = self.library.lm_table_slice {
                        let total_elems = raw_bf16.len() / 2;
                        let mut start = 0usize;
                        while start < total_elems {
                            let chunk_elems = (total_elems - start).min(STREAM_WINDOW_ELEMENTS);
                            let byte_slice = &raw_bf16[start * 2..(start + chunk_elems) * 2];
                            unsafe {
                                check_status(slice_fn(
                                    self.handle,
                                    index as i32,
                                    byte_slice.as_ptr() as *const c_void,
                                    start as i32,
                                    chunk_elems as i32,
                                ))?;
                            }
                            start += chunk_elems;
                        }
                        self.base_transfer_s += started.elapsed().as_secs_f64();
                        continue;
                    }
                }
                self.transfer_raw_bf16(index as i32, &raw_bf16)?;
            } else {
                let mut values = gguf_file.dequantize_to_f32(info)?;
                if unpermute {
                    values = crate::gguf::unpermute_rope_rows_f32(&values, self.dims.head_dim)?;
                }
                self.write_f32(&key, &values)?;
            }
            let elapsed = started.elapsed().as_secs_f64();
            self.base_transfer_s += elapsed;
            if is_projection {
                self.pack_transfer_s += elapsed;
            }
        }
        if config.post_norms {
            for layer_index in 0..self.dims.layers {
                let pre_key = format!("model.layers.{layer_index}.pre_feedforward_layernorm.weight");
                let post_key = format!("model.layers.{layer_index}.post_feedforward_layernorm.weight");
                let pre_info = *hf_map
                    .get(&pre_key)
                    .with_context(|| format!("GGUF missing Gemma `{pre_key}`"))?;
                let post_info = *hf_map
                    .get(&post_key)
                    .with_context(|| format!("GGUF missing Gemma `{post_key}`"))?;
                pre_ffn_norms.insert(layer_index, gguf_file.dequantize_to_f32(pre_info)?);
                post_ffn_norms.insert(layer_index, gguf_file.dequantize_to_f32(post_info)?);
            }
            let set_norms = self
                .library
                .lm_set_gemma_post_norms
                .context("Rebuild the native library for Gemma 3/4 post-norms")?;
            for layer_index in 0..self.dims.layers {
                let pre = &pre_ffn_norms[&layer_index];
                let post = &post_ffn_norms[&layer_index];
                unsafe {
                    check_status(set_norms(
                        self.handle,
                        layer_index as i32,
                        pre.as_ptr(),
                        post.as_ptr(),
                        hidden as i32,
                    ))?;
                }
            }
        }
        if self.compact {
            unsafe {
                check_status((self.library.lm_check_base)(self.handle))?;
            }
        }
        Ok(())
    }

    fn initialize(
        &mut self,
        config: &ModelConfig,
        base: Option<&Path>,
        seed: u64,
        adapter: Option<&Path>,
        mut packed_cache: Option<&mut PackedCache>,
        source: Option<&WeightSource>,
    ) -> Result<()> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        if let Some(base_dir) = base {
            if crate::gguf::is_gguf_path(base_dir) {
                self.initialize_from_gguf(config, base_dir)?;
            } else if config.post_norms
                || config.model_type == "phi3"
                || matches!(
                    config.model_type.as_str(),
                    "mistral3" | "ministral3" | "ministral"
                )
            {
                self.initialize_from_frontier_safetensors(config, base_dir)?;
            } else {
            let disk_config = read_config_value(base_dir)?;
            if disk_config != config.raw {
                bail!("Base configuration mismatch");
            }
            let quant_config = crate::pack::read_quant_config(base_dir)?;
            let packed_set: BTreeSet<String> = quant_config
                .as_ref()
                .map(|quant| quant.packed_tensors.iter().cloned().collect())
                .unwrap_or_default();
            let (paths, mapping) = weight_files(base_dir)?;
            let mut expected: BTreeSet<String> = self
                .specs
                .iter()
                .filter(|item| !item.name.contains(".lora_"))
                .flat_map(|item| {
                    if packed_set.contains(&item.name) {
                        vec![
                            crate::pack::codes_tensor_name(&item.name),
                            crate::pack::scales_tensor_name(&item.name),
                        ]
                    } else {
                        vec![item.name.clone()]
                    }
                })
                .collect();
            let head_name = "lm_head.weight";
            let embed_name = "model.embed_tokens.weight";
            if config.tie_word_embeddings {
                let has_duplicate = if let Some(ref map) = mapping {
                    map.contains_key(head_name)
                } else {
                    let file = File::open(&paths[0])?;
                    let mmap = unsafe { Mmap::map(&file)? };
                    let tensors = SafeTensors::deserialize(&mmap)?;
                    tensors.names().iter().any(|name| *name == head_name)
                };
                if has_duplicate {
                    expected.insert(head_name.to_string());
                }
            }
            if let Some(ref map) = mapping {
                let map_keys: BTreeSet<String> = map.keys().cloned().collect();
                if map_keys != expected {
                    bail!("Unexpected base weights or missing tensors in index");
                }
            }

            // Build direct lm_packed_v2 layout when all NF4 projections are pre-packed.
            let mut direct_packed_offsets: BTreeMap<String, (usize, usize, usize, usize)> =
                BTreeMap::new();
            let mut direct_codes_total = 0usize;
            let mut direct_scales_total = 0usize;
            let mut direct_packed_buf: Option<Vec<u8>> = None;
            let mut direct_packed_seen = 0usize;
            let mut direct_packed_expected = 0usize;
            if self.nf4 && !packed_set.is_empty() && self.library.lm_packed_v2.is_some() {
                let proj_specs: Vec<&crate::config::ParamSpec> = self
                    .specs
                    .iter()
                    .filter(|item| {
                        !item.name.contains(".lora_") && item.name.ends_with("_proj.weight")
                    })
                    .collect();
                if !proj_specs.is_empty()
                    && proj_specs
                        .iter()
                        .all(|item| packed_set.contains(&item.name) && item.numel() % 64 == 0)
                {
                    for spec in &proj_specs {
                        let numel = spec.numel();
                        let codes_len = numel / 2;
                        let scales_len = numel / 32;
                        direct_packed_offsets.insert(
                            spec.name.clone(),
                            (direct_codes_total, codes_len, direct_scales_total, scales_len),
                        );
                        direct_codes_total += codes_len;
                        direct_scales_total += scales_len;
                    }
                    direct_packed_expected = proj_specs.len() * 2;
                    direct_packed_buf = Some(vec![0u8; direct_codes_total + direct_scales_total]);
                }
            }
            let mut pending_codes = BTreeMap::<String, Vec<u8>>::new();
            let mut pending_scales = BTreeMap::<String, Vec<u8>>::new();

            let mut cache_hit = false;
            if quant_config.is_none() {
                if let Some(ref mut cache) = packed_cache {
                    let started = Instant::now();
                    cache_hit = cache.restore(|data, read| self.packed_transfer(data, read));
                    self.cache_read_s = started.elapsed().as_secs_f64();
                }
            }

            let mut tied_head_bytes: Option<(Dtype, Vec<usize>, Vec<u8>)> = None;
            let mut tied_embed_bytes: Option<(Dtype, Vec<usize>, Vec<u8>)> = None;
            let need_tied_check = !self.spec_index.contains_key(head_name) && expected.contains(head_name);

            for path in &paths {
                let expected_for_shard: BTreeSet<String> = match mapping {
                    None => expected.clone(),
                    Some(ref map) => {
                        let file_name = path.file_name().and_then(|name| name.to_str()).unwrap_or("");
                        expected
                            .iter()
                            .filter(|key| map.get(*key).map(String::as_str) == Some(file_name))
                            .cloned()
                            .collect()
                    }
                };
                let file = File::open(path)?;
                let mmap = unsafe { Mmap::map(&file)? };
                let tensors = SafeTensors::deserialize(&mmap)?;
                let present: BTreeSet<String> =
                    tensors.names().into_iter().map(String::from).collect();
                if present != expected_for_shard {
                    bail!("Unexpected base weights or missing tensors");
                }
                for key in &present {
                    if !packed_set.is_empty() {
                        if let Some(base_key) = key.strip_suffix(".nf4_codes") {
                            if packed_set.contains(base_key) {
                                let view = tensors.tensor(key)?;
                                if view.dtype() != Dtype::U8 {
                                    bail!("Expected U8 dtype for {key}");
                                }
                                let spec_idx = *self
                                    .spec_index
                                    .get(base_key)
                                    .with_context(|| format!("Unknown packed base tensor {base_key}"))?;
                                let spec = &self.specs[spec_idx];
                                let expected_shape = [spec.shape[0], spec.shape[1] / 2];
                                if view.shape() != expected_shape {
                                    bail!("Unexpected shape for {key}");
                                }
                                if let (Some(buf), Some(&(codes_off, codes_len, _, _))) = (
                                    direct_packed_buf.as_mut(),
                                    direct_packed_offsets.get(base_key),
                                ) {
                                    buf[codes_off..codes_off + codes_len]
                                        .copy_from_slice(view.data());
                                    direct_packed_seen += 1;
                                } else {
                                    pending_codes.insert(base_key.to_string(), view.data().to_vec());
                                    if pending_scales.contains_key(base_key) {
                                        let codes = pending_codes.remove(base_key).unwrap();
                                        let scales = pending_scales.remove(base_key).unwrap();
                                        let bf16_bytes =
                                            crate::pack::dequantize_nf4_64_to_bf16(&codes, &scales)?;
                                        let is_compact_2d = self.compact
                                            && spec.shape.len() == 2
                                            && !self.trainable_names.iter().any(|name| name == base_key);
                                        if is_compact_2d {
                                            self.transfer_raw_bf16(spec_idx as i32, &bf16_bytes)?;
                                        } else {
                                            let values: Vec<f32> = bf16_bytes
                                                .chunks_exact(2)
                                                .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
                                                .collect();
                                            self.write_f32(base_key, &values)?;
                                        }
                                    }
                                }
                                continue;
                            }
                        } else if let Some(base_key) = key.strip_suffix(".nf4_scales") {
                            if packed_set.contains(base_key) {
                                let view = tensors.tensor(key)?;
                                if view.dtype() != Dtype::BF16 {
                                    bail!("Expected BF16 dtype for {key}");
                                }
                                let spec_idx = *self
                                    .spec_index
                                    .get(base_key)
                                    .with_context(|| format!("Unknown packed base tensor {base_key}"))?;
                                let spec = &self.specs[spec_idx];
                                let expected_shape = [spec.shape[0], spec.shape[1] / 64];
                                if view.shape() != expected_shape {
                                    bail!("Unexpected shape for {key}");
                                }
                                crate::pack::validate_nf4_scales(view.data())?;
                                if let (Some(buf), Some(&(_, _, scales_off, scales_len))) = (
                                    direct_packed_buf.as_mut(),
                                    direct_packed_offsets.get(base_key),
                                ) {
                                    let start = direct_codes_total + scales_off;
                                    buf[start..start + scales_len].copy_from_slice(view.data());
                                    direct_packed_seen += 1;
                                } else {
                                    pending_scales.insert(base_key.to_string(), view.data().to_vec());
                                    if pending_codes.contains_key(base_key) {
                                        let codes = pending_codes.remove(base_key).unwrap();
                                        let scales = pending_scales.remove(base_key).unwrap();
                                        let bf16_bytes =
                                            crate::pack::dequantize_nf4_64_to_bf16(&codes, &scales)?;
                                        let is_compact_2d = self.compact
                                            && spec.shape.len() == 2
                                            && !self.trainable_names.iter().any(|name| name == base_key);
                                        if is_compact_2d {
                                            self.transfer_raw_bf16(spec_idx as i32, &bf16_bytes)?;
                                        } else {
                                            let values: Vec<f32> = bf16_bytes
                                                .chunks_exact(2)
                                                .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
                                                .collect();
                                            self.write_f32(base_key, &values)?;
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    let is_projection = self.nf4 && key.ends_with("_proj.weight");
                    if cache_hit && is_projection {
                        continue;
                    }
                    let view = tensors.tensor(key)?;
                    if need_tied_check && (key == head_name || key == embed_name) {
                        let entry = (view.dtype(), view.shape().to_vec(), view.data().to_vec());
                        if key == head_name {
                            tied_head_bytes = Some(entry);
                            continue;
                        }
                        tied_embed_bytes = Some(entry);
                    }
                    let Some(&index) = self.spec_index.get(key) else {
                        continue;
                    };
                    let spec = &self.specs[index];
                    if view.shape() != spec.shape.as_slice() {
                        bail!("Unexpected shape for {key}");
                    }
                    if key == embed_name && self.stream_embeddings {
                        if view.dtype() != Dtype::BF16 {
                            bail!("Streamed embeddings need an all-BF16 safetensors shard");
                        }
                        let offset = safetensors_data_offset(path, key)?;
                        let canonical = fs::canonicalize(path)?;
                        let path_cstr = CString::new(canonical.to_string_lossy().as_bytes())?;
                        let embed_fn = self
                            .library
                            .lm_embedding_source
                            .context("Rebuild native library for streamed embeddings")?;
                        unsafe {
                            check_status(embed_fn(self.handle, path_cstr.as_ptr(), offset))?;
                        }
                    }
                    let is_compact_2d =
                        self.compact && spec.shape.len() == 2 && !self.trainable_names.contains(key);
                    let started = Instant::now();
                    if is_compact_2d && view.dtype() == Dtype::BF16 {
                        if self.nf4
                            && !config.tie_word_embeddings
                            && (key == head_name || key == embed_name)
                        {
                            if let Some(slice_fn) = self.library.lm_table_slice {
                                let raw = view.data();
                                let total_elems = raw.len() / 2;
                                let mut start = 0usize;
                                while start < total_elems {
                                    let chunk_elems = (total_elems - start).min(STREAM_WINDOW_ELEMENTS);
                                    let byte_slice = &raw[start * 2..(start + chunk_elems) * 2];
                                    unsafe {
                                        check_status(slice_fn(
                                            self.handle,
                                            index as i32,
                                            byte_slice.as_ptr() as *const c_void,
                                            start as i32,
                                            chunk_elems as i32,
                                        ))?;
                                    }
                                    start += chunk_elems;
                                }
                                self.base_transfer_s += started.elapsed().as_secs_f64();
                                continue;
                            }
                        }
                        self.transfer_raw_bf16(index as i32, view.data())?;
                    } else if is_compact_2d {
                        let f32_values = tensor_to_f32_vec(&view)?;
                        let mut raw_bf16 = Vec::with_capacity(f32_values.len() * 2);
                        for value in f32_values {
                            raw_bf16.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
                        }
                        self.transfer_raw_bf16(index as i32, &raw_bf16)?;
                    } else {
                        let values = tensor_to_f32_vec(&view)?;
                        self.write_f32(key, &values)?;
                    }
                    let elapsed = started.elapsed().as_secs_f64();
                    self.base_transfer_s += elapsed;
                    if is_projection {
                        self.pack_transfer_s += elapsed;
                    }
                }
            }
            if let Some(mut packed_buf) = direct_packed_buf {
                if direct_packed_seen != direct_packed_expected {
                    bail!("Incomplete pre-packed NF4 checkpoint");
                }
                let started = Instant::now();
                self.packed_transfer(&mut packed_buf, false)?;
                let elapsed = started.elapsed().as_secs_f64();
                self.base_transfer_s += elapsed;
                self.pack_transfer_s += elapsed;
            }
            if !pending_codes.is_empty() || !pending_scales.is_empty() {
                bail!("Incomplete NF4 packed tensor pair in checkpoint");
            }
            if let (Some(left), Some(right)) = (tied_head_bytes, tied_embed_bytes) {
                if left != right {
                    bail!("Tied output head differs from input embeddings");
                }
            }
            if self.compact {
                unsafe {
                    check_status((self.library.lm_check_base)(self.handle))?;
                }
            }
            if quant_config.is_none() {
                if let (Some(cache), Some(src)) = (packed_cache.as_deref_mut(), source) {
                    if !cache_hit {
                        let started = Instant::now();
                        cache.save(src, |data, read| self.packed_transfer(data, read));
                        self.cache_write_s = started.elapsed().as_secs_f64();
                    }
                }
            }
            }
        }

        let spec_clones: Vec<(String, Vec<usize>)> = self
            .specs
            .iter()
            .map(|item| (item.name.clone(), item.shape.clone()))
            .collect();
        for (name, tensor_shape) in spec_clones {
            if base.is_none() || name.contains(".lora_") {
                let values = initial_tensor(&name, &tensor_shape, &mut rng, config.initializer_range);
                let is_compact_2d = self.compact
                    && tensor_shape.len() == 2
                    && !self.trainable_names.contains(&name);
                if is_compact_2d {
                    let index = self.spec_index[&name] as i32;
                    let mut raw_bf16 = Vec::with_capacity(values.len() * 2);
                    for value in values {
                        raw_bf16.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
                    }
                    self.transfer_raw_bf16(index, &raw_bf16)?;
                } else {
                    self.write_f32(&name, &values)?;
                }
            }
        }

        if let Some(adapter_path) = adapter {
            if self.dims.rank == 0 || base.is_none() {
                bail!("Adapters require a base and a positive rank");
            }
            let file = File::open(adapter_path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let tensors = SafeTensors::deserialize(&mmap)?;
            let expected: BTreeSet<String> = self
                .trainable_names
                .iter()
                .map(|name| format!("base_model.model.{name}"))
                .collect();
            let actual: BTreeSet<String> = tensors.names().into_iter().map(String::from).collect();
            if actual != expected {
                bail!("Unexpected adapter targets");
            }
            let names = self.trainable_names.clone();
            for name in names {
                let key = format!("base_model.model.{name}");
                let view = tensors.tensor(&key)?;
                let values = tensor_to_f32_vec(&view)?;
                self.write_f32(&name, &values)?;
            }
        }
        Ok(())
    }

    pub fn write_f32(&self, name: &str, values: &[f32]) -> Result<()> {
        let index = *self
            .spec_index
            .get(name)
            .with_context(|| format!("Unknown parameter {name}"))?;
        let expected_len = self.specs[index].numel();
        if values.len() != expected_len {
            bail!("Invalid tensor length for {name}");
        }
        validate_all_finite(values, name)?;
        unsafe {
            check_status((self.library.lm_tensor_v2)(
                self.handle,
                index as i32,
                values.as_ptr() as *mut c_void,
                values.len() as i32,
                0,
                4,
            ))
        }
    }

    pub fn write_moment(&self, slot: i32, values: &[f32]) -> Result<()> {
        if (slot != -1 && slot != -2) || values.len() != self.trainable_count {
            bail!("Invalid optimizer moment buffer");
        }
        validate_all_finite(values, "moment")?;
        if slot == -2 && values.iter().any(|entry| *entry < 0.0) {
            bail!("Negative second moment");
        }
        unsafe {
            check_status((self.library.lm_tensor_v2)(
                self.handle,
                slot,
                values.as_ptr() as *mut c_void,
                values.len() as i32,
                0,
                4,
            ))
        }
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let index = *self
            .spec_index
            .get(name)
            .with_context(|| format!("Unknown parameter {name}"))?;
        let expected_len = self.specs[index].numel();
        let mut buffer = vec![0.0f32; expected_len];
        unsafe {
            check_status((self.library.lm_tensor_v2)(
                self.handle,
                index as i32,
                buffer.as_mut_ptr() as *mut c_void,
                expected_len as i32,
                1,
                4,
            ))?;
        }
        validate_all_finite(&buffer, name)?;
        Ok(buffer)
    }

    pub fn read_moment(&self, slot: i32) -> Result<Vec<f32>> {
        if slot != -1 && slot != -2 {
            bail!("Invalid optimizer moment slot");
        }
        let mut buffer = vec![0.0f32; self.trainable_count];
        unsafe {
            check_status((self.library.lm_tensor_v2)(
                self.handle,
                slot,
                buffer.as_mut_ptr() as *mut c_void,
                self.trainable_count as i32,
                1,
                4,
            ))?;
        }
        validate_all_finite(&buffer, "moment")?;
        Ok(buffer)
    }

    pub fn read_trainable_slice(&self, offset: usize, count: usize) -> Result<Vec<f32>> {
        let func = self
            .library
            .lm_trainable_slice
            .context("Rebuild the native library for Streaming DiLoCo trainable slices")?;
        if count == 0 || offset.checked_add(count).map_or(true, |end| end > self.trainable_count) {
            bail!("Invalid trainable slice bounds");
        }
        let mut buffer = vec![0.0f32; count];
        unsafe {
            check_status(func(
                self.handle,
                offset as i32,
                buffer.as_mut_ptr(),
                count as i32,
                1,
            ))?;
        }
        validate_all_finite(&buffer, "trainable slice")?;
        Ok(buffer)
    }

    pub fn write_trainable_slice(&self, offset: usize, values: &[f32]) -> Result<()> {
        let func = self
            .library
            .lm_trainable_slice
            .context("Rebuild the native library for Streaming DiLoCo trainable slices")?;
        if values.is_empty()
            || offset
                .checked_add(values.len())
                .map_or(true, |end| end > self.trainable_count)
        {
            bail!("Invalid trainable slice bounds");
        }
        validate_all_finite(values, "trainable slice")?;
        unsafe {
            check_status(func(
                self.handle,
                offset as i32,
                values.as_ptr() as *mut f32,
                values.len() as i32,
                0,
            ))?;
        }
        Ok(())
    }

    pub fn tune(&mut self) -> Result<i32> {
        let mut rows = vec![0i32; 16 * 4];
        for (index, row) in self.kernel_cache.projections.iter().take(16).enumerate() {
            rows[index * 4..(index + 1) * 4].copy_from_slice(row);
        }
        let mut count = self.kernel_cache.projections.len().min(16) as i32;
        let mut selected = 0i32;
        let mut hits = 0i32;
        unsafe {
            check_status((self.library.lm_tune_v2)(
                self.handle,
                rows.as_mut_ptr(),
                16,
                &mut count,
                &mut selected,
                &mut hits,
            ))?;
        }
        self.projection_hits = hits;
        let saved_rows: Vec<[i32; 4]> = (0..count as usize)
            .map(|index| [rows[index * 4], rows[index * 4 + 1], rows[index * 4 + 2], rows[index * 4 + 3]])
            .collect();
        self.kernel_cache.save(self.winner, &saved_rows);
        Ok(selected)
    }

    fn pack_batch(&self, tokens: &[i32], targets: &[i32]) -> Result<(Vec<i32>, usize)> {
        if tokens.len() != self.rows || targets.len() != self.rows {
            bail!("Invalid batch shape");
        }
        let vocab_i32 = self.vocab as i32;
        if tokens.iter().any(|token| *token < 0 || *token >= vocab_i32) {
            bail!("Token ID out of vocabulary range");
        }
        let mut count = 0usize;
        for target in targets {
            if *target != -100 {
                if *target < 0 || *target >= vocab_i32 {
                    bail!("Target token ID out of vocabulary range");
                }
                count += 1;
            }
        }
        if count == 0 {
            bail!("Batch has no supervised tokens");
        }
        let mut packed = Vec::with_capacity(2 * self.rows + 1);
        packed.extend_from_slice(tokens);
        packed.extend_from_slice(targets);
        packed.push(count as i32);
        Ok((packed, count))
    }

    fn pack_packed_batch(
        &self,
        tokens: &[i32],
        targets: &[i32],
        positions: &[i32],
        documents: &[i32],
    ) -> Result<(Vec<i32>, usize)> {
        let (mut packed, count) = self.pack_batch(tokens, targets)?;
        if positions.len() != self.rows || documents.len() != self.rows {
            bail!("Invalid position or document ID shape");
        }
        let length_i32 = self.dims.length as i32;
        for batch_index in 0..self.dims.batch {
            let offset = batch_index * self.dims.length;
            for step_index in 0..self.dims.length {
                let pos = positions[offset + step_index];
                let doc = documents[offset + step_index];
                if pos < 0 || pos >= length_i32 || doc < 0 {
                    bail!("Position or document ID out of range");
                }
                if step_index > 0 && doc < documents[offset + step_index - 1] {
                    bail!("Document IDs must be nondecreasing within each row");
                }
            }
        }
        packed.extend_from_slice(positions);
        packed.extend_from_slice(documents);
        Ok((packed, count))
    }

    pub fn run_packed(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        positions: &[i32],
        documents: &[i32],
        train: bool,
    ) -> Result<f64> {
        if !self.packed {
            bail!("Enable packed=true to call run_packed");
        }
        let batch_fn = self
            .library
            .lm_batch_packed
            .context("Rebuild native library for sequence packing")?;
        let (packed, count) = self.pack_packed_batch(tokens, targets, positions, documents)?;
        unsafe {
            check_status(batch_fn(
                self.handle,
                packed.as_ptr(),
                i32::from(train),
                self.loss_scratch.as_mut_ptr(),
                std::ptr::null_mut(),
            ))?;
        }
        if train {
            self.step += 1;
        }
        let total_loss: f64 = self.loss_scratch.iter().map(|entry| f64::from(*entry)).sum();
        let mean_loss = total_loss / (count as f64);
        if !mean_loss.is_finite() {
            bail!("Nonfinite loss. Restore a checkpoint.");
        }
        Ok(mean_loss)
    }

    pub fn update_packed(
        &mut self,
        batches: &[(Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>)],
        lr: Option<f32>,
        max_grad_norm: f32,
    ) -> Result<f64> {
        if !self.packed {
            bail!("Enable packed=true to call update_packed");
        }
        let rate = lr.unwrap_or(self.lr);
        if !(rate > 0.0 && rate.is_finite() && max_grad_norm >= 0.0 && max_grad_norm.is_finite()) {
            bail!("Use a positive learning rate and a nonnegative clipping limit");
        }
        let group_fn = self
            .library
            .lm_group_packed
            .context("Rebuild native library for sequence packing")?;
        let stride = 4 * self.rows + 1;
        let mut packed = Vec::with_capacity(batches.len() * stride);
        let mut total_supervised = 0usize;
        for (tokens, targets, positions, documents) in batches {
            let (row, count) = self.pack_packed_batch(tokens, targets, positions, documents)?;
            total_supervised += count;
            packed.extend_from_slice(&row);
        }
        if total_supervised == 0 || total_supervised >= (1usize << 31) {
            bail!("Supply between 1 and 2147483647 supervised tokens");
        }
        for group_index in 0..batches.len() {
            packed[group_index * stride + 2 * self.rows] = total_supervised as i32;
        }
        let mut losses = vec![0.0f32; batches.len() * self.rows];
        let mut grad_norm = 0.0f32;
        unsafe {
            check_status(group_fn(
                self.handle,
                packed.as_ptr(),
                batches.len() as i32,
                rate,
                max_grad_norm,
                losses.as_mut_ptr(),
                &mut grad_norm,
            ))?;
        }
        self.last_grad_norm = if max_grad_norm > 0.0 {
            Some(grad_norm)
        } else {
            None
        };
        self.step += 1;
        let total_loss: f64 = losses.iter().map(|entry| f64::from(*entry)).sum();
        Ok(total_loss / (total_supervised as f64))
    }

    pub fn logprob(&self, tokens: &[i32], targets: &[i32], use_lora: bool) -> Result<f64> {
        let logprob_fn = self
            .library
            .lm_logprob
            .context("Rebuild native library for DPO logprob evaluation")?;
        if self.packed {
            bail!("logprob requires unpacked sequences");
        }
        if !use_lora && self.dims.rank == 0 {
            bail!("Reference logprob toggle requires a positive LoRA rank");
        }
        let (packed, count) = self.pack_batch(tokens, targets)?;
        if count == 0 {
            bail!("logprob requires at least one supervised token");
        }
        let mut output = 0.0f64;
        unsafe {
            check_status(logprob_fn(
                self.handle,
                packed.as_ptr(),
                i32::from(use_lora),
                &mut output,
            ))?;
        }
        if !output.is_finite() {
            bail!("Nonfinite sequence logprob");
        }
        Ok(output)
    }

    pub fn update_dpo_group(
        &mut self,
        pairs: &[((Vec<i32>, Vec<i32>), (Vec<i32>, Vec<i32>))],
        ref_logprobs: &[(f64, f64)],
        beta: f32,
        lr: Option<f32>,
        max_grad_norm: f32,
    ) -> Result<DpoMetrics> {
        let dpo_fn = self
            .library
            .lm_dpo_group
            .context("Rebuild native library for DPO training")?;
        if self.dims.batch != 1 || self.dims.rank == 0 || self.packed {
            bail!("DPO requires LoRA, batch=1, and unpacked sequences");
        }
        if pairs.is_empty() || pairs.len() != ref_logprobs.len() {
            bail!("Provide a non-empty list of preference pairs matching ref_logprobs");
        }
        let rate = lr.unwrap_or(self.lr);
        if !(beta > 0.0
            && beta.is_finite()
            && rate > 0.0
            && rate.is_finite()
            && max_grad_norm >= 0.0
            && max_grad_norm.is_finite())
        {
            bail!("Use positive finite beta and lr, and nonnegative max_grad_norm");
        }
        let stride = 2 * self.rows + 1;
        let mut chosen_data = Vec::with_capacity(pairs.len() * stride);
        let mut rejected_data = Vec::with_capacity(pairs.len() * stride);
        let mut ref_chosen = Vec::with_capacity(pairs.len());
        let mut ref_rejected = Vec::with_capacity(pairs.len());
        for (pair, &(ref_w, ref_l)) in pairs.iter().zip(ref_logprobs.iter()) {
            let (mut chosen_row, chosen_count) = self.pack_batch(&pair.0 .0, &pair.0 .1)?;
            let (mut rejected_row, rejected_count) = self.pack_batch(&pair.1 .0, &pair.1 .1)?;
            if chosen_count == 0 || rejected_count == 0 {
                bail!("DPO pair has no supervised completion tokens");
            }
            if !(ref_w.is_finite() && ref_l.is_finite()) {
                bail!("Reference logprobs must be finite");
            }
            chosen_row[2 * self.rows] = 1;
            rejected_row[2 * self.rows] = 1;
            chosen_data.extend_from_slice(&chosen_row);
            rejected_data.extend_from_slice(&rejected_row);
            ref_chosen.push(ref_w);
            ref_rejected.push(ref_l);
        }
        let mut metrics = [0.0f64; 5];
        let mut grad_norm = 0.0f32;
        unsafe {
            check_status(dpo_fn(
                self.handle,
                chosen_data.as_ptr(),
                rejected_data.as_ptr(),
                ref_chosen.as_ptr(),
                ref_rejected.as_ptr(),
                pairs.len() as i32,
                beta,
                rate,
                max_grad_norm,
                metrics.as_mut_ptr(),
                &mut grad_norm,
            ))?;
        }
        let recorded_norm = if max_grad_norm > 0.0 {
            Some(grad_norm)
        } else {
            None
        };
        self.last_grad_norm = recorded_norm;
        self.step += 1;
        Ok(DpoMetrics {
            loss: metrics[0],
            chosen_reward: metrics[1],
            rejected_reward: metrics[2],
            margin: metrics[3],
            accuracy: metrics[4],
            grad_norm: recorded_norm,
        })
    }

    pub fn token_logprobs(
        &self,
        tokens: &[i32],
        targets: &[i32],
        use_lora: bool,
    ) -> Result<Vec<f32>> {
        let logprobs_fn = self
            .library
            .lm_token_logprobs
            .context("Rebuild native library for GRPO token_logprobs")?;
        if self.packed {
            bail!("token_logprobs requires unpacked sequences");
        }
        if !use_lora && self.dims.rank == 0 {
            bail!("Reference logprob toggle requires a positive LoRA rank");
        }
        let (packed, count) = self.pack_batch(tokens, targets)?;
        if count == 0 {
            bail!("token_logprobs requires at least one supervised token");
        }
        let mut output = vec![0.0f32; self.rows];
        unsafe {
            check_status(logprobs_fn(
                self.handle,
                packed.as_ptr(),
                i32::from(use_lora),
                output.as_mut_ptr(),
            ))?;
        }
        validate_all_finite(&output, "token logprobs")?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grpo_group_v2(
        &mut self,
        sequences: &[(Vec<i32>, Vec<i32>)],
        ref_logprobs: Option<&[Vec<f32>]>,
        old_logprobs: Option<&[Vec<f32>]>,
        advantages: &[f32],
        beta: f32,
        clip_eps_low: f32,
        clip_eps_high: f32,
        loss_mode: i32,
        is_sequence: bool,
        seq_log_ratios: Option<&[f32]>,
        per_seq_inv_norm: Option<&[f32]>,
        lr: Option<f32>,
        max_grad_norm: f32,
        do_step: bool,
        mut out_grad: Option<&mut [f32]>,
    ) -> Result<GrpoGroupMetrics> {
        let grpo_fn = self
            .library
            .lm_grpo_group_v2
            .context("Rebuild native library for GRPO v2 training (Dr.GRPO/DAPO/CISPO/GSPO)")?;
        if self.dims.batch != 1 || self.dims.rank == 0 || self.packed {
            bail!("GRPO requires LoRA, batch=1, and unpacked sequences");
        }
        if sequences.is_empty() || sequences.len() != advantages.len() {
            bail!("Provide non-empty sequences matching advantages");
        }
        if let Some(refs) = ref_logprobs {
            if refs.len() != sequences.len() || refs.iter().any(|row| row.len() != self.rows) {
                bail!("ref_logprobs shape mismatch");
            }
        } else if beta > 0.0 {
            bail!("GRPO beta > 0 requires ref_logprobs");
        }
        if let Some(olds) = old_logprobs {
            if olds.len() != sequences.len() || olds.iter().any(|row| row.len() != self.rows) {
                bail!("old_logprobs shape mismatch");
            }
        }
        if let Some(ratios) = seq_log_ratios {
            if ratios.len() != sequences.len() {
                bail!("seq_log_ratios length mismatch");
            }
        }
        if let Some(norms) = per_seq_inv_norm {
            if norms.len() != sequences.len() {
                bail!("per_seq_inv_norm length mismatch");
            }
        }
        let rate = lr.unwrap_or(self.lr);
        if !(beta >= 0.0
            && beta.is_finite()
            && clip_eps_low >= 0.0
            && clip_eps_low.is_finite()
            && clip_eps_high >= 0.0
            && clip_eps_high.is_finite()
            && rate >= 0.0
            && rate.is_finite()
            && max_grad_norm >= 0.0
            && max_grad_norm.is_finite())
        {
            bail!("Invalid GRPO hyperparameters");
        }
        if do_step && !(rate > 0.0) {
            bail!("GRPO optimizer step requires positive lr");
        }
        if let Some(ref grad) = out_grad {
            if grad.len() != self.trainable_count {
                bail!("out_grad length must equal trainable_count");
            }
        }
        let stride = 2 * self.rows + 1;
        let mut seq_data = Vec::with_capacity(sequences.len() * stride);
        for (tokens, targets) in sequences {
            let (packed, _) = self.pack_batch(tokens, targets)?;
            seq_data.extend_from_slice(&packed);
        }
        let ref_flat: Option<Vec<f32>> = ref_logprobs.map(|rows| {
            let mut flat = Vec::with_capacity(rows.len() * self.rows);
            for row in rows {
                flat.extend_from_slice(row);
            }
            flat
        });
        let old_flat: Option<Vec<f32>> = old_logprobs.map(|rows| {
            let mut flat = Vec::with_capacity(rows.len() * self.rows);
            for row in rows {
                flat.extend_from_slice(row);
            }
            flat
        });
        let mut metrics = [0.0f64; 4];
        let mut grad_norm = 0.0f32;
        let grad_ptr = out_grad
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |slice| slice.as_mut_ptr());
        unsafe {
            check_status(grpo_fn(
                self.handle,
                seq_data.as_ptr(),
                ref_flat.as_ref().map_or(std::ptr::null(), Vec::as_ptr),
                old_flat.as_ref().map_or(std::ptr::null(), Vec::as_ptr),
                advantages.as_ptr(),
                sequences.len() as i32,
                beta,
                clip_eps_low,
                clip_eps_high,
                loss_mode,
                i32::from(is_sequence),
                seq_log_ratios.map_or(std::ptr::null(), |slice| slice.as_ptr()),
                per_seq_inv_norm.map_or(std::ptr::null(), |slice| slice.as_ptr()),
                rate,
                max_grad_norm,
                i32::from(do_step),
                metrics.as_mut_ptr(),
                &mut grad_norm,
                grad_ptr,
            ))?;
        }
        if !metrics.iter().all(|v| v.is_finite()) || !grad_norm.is_finite() {
            bail!("Nonfinite GRPO metrics");
        }
        if do_step {
            self.last_grad_norm = if max_grad_norm > 0.0 {
                Some(grad_norm)
            } else {
                None
            };
            self.step += 1;
        }
        Ok(GrpoGroupMetrics {
            loss: metrics[0],
            mean_kl: metrics[1],
            clip_fraction: metrics[2],
            mean_abs_advantage: metrics[3],
            grad_norm,
        })
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn grpo_group(
        &mut self,
        sequences: &[(Vec<i32>, Vec<i32>)],
        ref_logprobs: Option<&[Vec<f32>]>,
        old_logprobs: Option<&[Vec<f32>]>,
        advantages: &[f32],
        beta: f32,
        clip_eps: f32,
        lr: Option<f32>,
        max_grad_norm: f32,
        do_step: bool,
        mut out_grad: Option<&mut [f32]>,
    ) -> Result<GrpoGroupMetrics> {
        let grpo_fn = self
            .library
            .lm_grpo_group
            .context("Rebuild native library for GRPO training")?;
        if self.dims.batch != 1 || self.dims.rank == 0 || self.packed {
            bail!("GRPO requires LoRA, batch=1, and unpacked sequences");
        }
        if sequences.is_empty() || sequences.len() != advantages.len() {
            bail!("Provide non-empty sequences matching advantages");
        }
        if let Some(refs) = ref_logprobs {
            if refs.len() != sequences.len() || refs.iter().any(|row| row.len() != self.rows) {
                bail!("ref_logprobs shape mismatch");
            }
        } else if beta > 0.0 {
            bail!("GRPO beta > 0 requires ref_logprobs");
        }
        if let Some(olds) = old_logprobs {
            if olds.len() != sequences.len() || olds.iter().any(|row| row.len() != self.rows) {
                bail!("old_logprobs shape mismatch");
            }
        }
        let rate = lr.unwrap_or(self.lr);
        if !(beta >= 0.0
            && beta.is_finite()
            && clip_eps >= 0.0
            && clip_eps.is_finite()
            && rate >= 0.0
            && rate.is_finite()
            && max_grad_norm >= 0.0
            && max_grad_norm.is_finite())
        {
            bail!("Invalid GRPO hyperparameters");
        }
        if do_step && !(rate > 0.0) {
            bail!("GRPO optimizer step requires positive lr");
        }
        if let Some(ref grad) = out_grad {
            if grad.len() != self.trainable_count {
                bail!("out_grad length must equal trainable_count");
            }
        }
        let stride = 2 * self.rows + 1;
        let mut seq_data = Vec::with_capacity(sequences.len() * stride);
        for (tokens, targets) in sequences {
            let (packed, _) = self.pack_batch(tokens, targets)?;
            seq_data.extend_from_slice(&packed);
        }
        let ref_flat: Option<Vec<f32>> = ref_logprobs.map(|rows| {
            let mut flat = Vec::with_capacity(rows.len() * self.rows);
            for row in rows {
                flat.extend_from_slice(row);
            }
            flat
        });
        let old_flat: Option<Vec<f32>> = old_logprobs.map(|rows| {
            let mut flat = Vec::with_capacity(rows.len() * self.rows);
            for row in rows {
                flat.extend_from_slice(row);
            }
            flat
        });
        let mut metrics = [0.0f64; 4];
        let mut grad_norm = 0.0f32;
        let grad_ptr = out_grad
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |slice| slice.as_mut_ptr());
        unsafe {
            check_status(grpo_fn(
                self.handle,
                seq_data.as_ptr(),
                ref_flat.as_ref().map_or(std::ptr::null(), Vec::as_ptr),
                old_flat.as_ref().map_or(std::ptr::null(), Vec::as_ptr),
                advantages.as_ptr(),
                sequences.len() as i32,
                beta,
                clip_eps,
                rate,
                max_grad_norm,
                i32::from(do_step),
                metrics.as_mut_ptr(),
                &mut grad_norm,
                grad_ptr,
            ))?;
        }
        if !metrics.iter().all(|v| v.is_finite()) || !grad_norm.is_finite() {
            bail!("Nonfinite GRPO metrics");
        }
        if do_step {
            self.last_grad_norm = if max_grad_norm > 0.0 {
                Some(grad_norm)
            } else {
                None
            };
            self.step += 1;
        }
        Ok(GrpoGroupMetrics {
            loss: metrics[0],
            mean_kl: metrics[1],
            clip_fraction: metrics[2],
            mean_abs_advantage: metrics[3],
            grad_norm,
        })
    }

    pub fn run(&mut self, tokens: &[i32], targets: &[i32], train: bool) -> Result<f64> {
        let (packed, count) = self.pack_batch(tokens, targets)?;
        unsafe {
            check_status((self.library.lm_batch)(
                self.handle,
                packed.as_ptr(),
                i32::from(train),
                self.loss_scratch.as_mut_ptr(),
                std::ptr::null_mut(),
            ))?;
        }
        if train {
            self.step += 1;
        }
        let total_loss: f64 = self.loss_scratch.iter().map(|entry| f64::from(*entry)).sum();
        let mean_loss = total_loss / (count as f64);
        if !mean_loss.is_finite() {
            bail!("Nonfinite loss. Restore a checkpoint.");
        }
        Ok(mean_loss)
    }

    pub fn update(
        &mut self,
        batches: &[(Vec<i32>, Vec<i32>)],
        lr: Option<f32>,
        max_grad_norm: f32,
    ) -> Result<f64> {
        let rate = lr.unwrap_or(self.lr);
        if !(rate > 0.0 && rate.is_finite() && max_grad_norm >= 0.0 && max_grad_norm.is_finite()) {
            bail!("Use a positive learning rate and a nonnegative clipping limit");
        }
        let group_fn = self
            .library
            .lm_group_v1
            .context("Rebuild native library to use grouped updates")?;
        let stride = 2 * self.rows + 1;
        let mut packed = Vec::with_capacity(batches.len() * stride);
        let mut total_supervised = 0usize;
        for (tokens, targets) in batches {
            let (row, count) = self.pack_batch(tokens, targets)?;
            total_supervised += count;
            packed.extend_from_slice(&row);
        }
        if total_supervised == 0 || total_supervised >= (1usize << 31) {
            bail!("Supply between 1 and 2147483647 supervised tokens");
        }
        for group_index in 0..batches.len() {
            packed[(group_index + 1) * stride - 1] = total_supervised as i32;
        }
        let mut losses = vec![0.0f32; batches.len() * self.rows];
        let mut grad_norm = 0.0f32;
        unsafe {
            check_status(group_fn(
                self.handle,
                packed.as_ptr(),
                batches.len() as i32,
                rate,
                max_grad_norm,
                losses.as_mut_ptr(),
                &mut grad_norm,
            ))?;
        }
        self.last_grad_norm = if max_grad_norm > 0.0 {
            Some(grad_norm)
        } else {
            None
        };
        self.step += 1;
        let total_loss: f64 = losses.iter().map(|entry| f64::from(*entry)).sum();
        Ok(total_loss / (total_supervised as f64))
    }

    #[allow(dead_code)]
    pub fn logits_at(&self, tokens: &[i32], position: usize) -> Result<Vec<f32>> {
        let logits_fn = self
            .library
            .lm_logits_at
            .context("Rebuild the native library for single-position logits")?;
        if tokens.len() != self.rows {
            bail!("Invalid batch shape");
        }
        let vocab_i32 = self.vocab as i32;
        if tokens.iter().any(|token| *token < 0 || *token >= vocab_i32) {
            bail!("Token ID out of vocabulary range");
        }
        if position >= self.rows {
            bail!("Position out of range");
        }
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(logits_fn(
                self.handle,
                tokens.as_ptr(),
                position as i32,
                output.as_mut_ptr(),
            ))?;
        }
        validate_all_finite(&output, "logits")?;
        Ok(output)
    }
    pub fn prefill(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let prefill_fn = self
            .library
            .lm_prefill
            .context("Rebuild the native library for KV-cache inference")?;
        if self.dims.batch != 1 {
            bail!("KV-cache generation requires batch=1");
        }
        let vocab_i32 = self.vocab as i32;
        if tokens.is_empty()
            || tokens.len() > self.dims.length
            || tokens.iter().any(|token| *token < 0 || *token >= vocab_i32)
        {
            bail!("Invalid prefill tokens or length");
        }
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(prefill_fn(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                output.as_mut_ptr(),
            ))?;
        }
        validate_all_finite(&output, "logits")?;
        Ok(output)
    }
    pub fn prefill_append(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let append_fn = self
            .library
            .lm_prefill_append
            .context("Rebuild the native library for incremental KV prefill")?;
        if self.dims.batch != 1 {
            bail!("KV-cache generation requires batch=1");
        }
        let vocab_i32 = self.vocab as i32;
        if tokens.is_empty()
            || self.kv_len() + tokens.len() > self.dims.length
            || tokens.iter().any(|token| *token < 0 || *token >= vocab_i32)
        {
            bail!("Invalid prefill_append tokens or length exceeds context");
        }
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(append_fn(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                output.as_mut_ptr(),
            ))?;
        }
        validate_all_finite(&output, "logits")?;
        Ok(output)
    }
    pub fn decode_step_append_tap(&self, token_id: i32) -> Result<Vec<f32>> {
        let decode_fn = self
            .library
            .lm_decode_step_append_tap
            .context("Rebuild the native library for DFlash fallback tapping")?;
        if self.dims.batch != 1 {
            bail!("KV-cache generation requires batch=1");
        }
        let vocab_i32 = self.vocab as i32;
        if token_id < 0 || token_id >= vocab_i32 {
            bail!("Token ID out of vocabulary range");
        }
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(decode_fn(self.handle, token_id, output.as_mut_ptr()))?;
        }
        validate_all_finite(&output, "logits")?;
        Ok(output)
    }
    pub fn set_lora_enabled(&self, enabled: bool) -> Result<()> {
        if let Some(toggle_fn) = self.library.lm_set_lora_enabled {
            unsafe {
                check_status(toggle_fn(self.handle, i32::from(enabled)))?;
            }
        }
        Ok(())
    }

    pub fn decode_graph_active(&self) -> bool {
        if let Some(query_fn) = self.library.lm_decode_graph_active {
            unsafe { query_fn(self.handle) != 0 }
        } else {
            false
        }
    }

    pub fn decode_step(&self, token_id: i32) -> Result<Vec<f32>> {
        let decode_fn = self
            .library
            .lm_decode_step
            .context("Rebuild the native library for KV-cache inference")?;
        if self.dims.batch != 1 {
            bail!("KV-cache generation requires batch=1");
        }
        let vocab_i32 = self.vocab as i32;
        if token_id < 0 || token_id >= vocab_i32 {
            bail!("Token ID out of vocabulary range");
        }
        let mut output = vec![0.0f32; self.vocab];
        unsafe {
            check_status(decode_fn(
                self.handle,
                token_id,
                output.as_mut_ptr(),
            ))?;
        }
        validate_all_finite(&output, "logits")?;
        Ok(output)
    }
    pub fn verify_step(&self, token_ids: &[i32]) -> Result<Vec<f32>> {
        let verify_fn = self
            .library
            .lm_verify_step
            .context("Rebuild the native library for speculative verify_step")?;
        if self.dims.batch != 1 {
            bail!("KV-cache generation requires batch=1");
        }
        if token_ids.is_empty() || token_ids.len() > 16 {
            bail!("verify_step expects 1 to 16 token IDs");
        }
        let vocab_i32 = self.vocab as i32;
        if token_ids
            .iter()
            .any(|token_id| *token_id < 0 || *token_id >= vocab_i32)
        {
            bail!("Token ID out of vocabulary range");
        }
        let mut output = vec![0.0f32; token_ids.len() * self.vocab];
        unsafe {
            check_status(verify_fn(
                self.handle,
                token_ids.as_ptr(),
                token_ids.len() as i32,
                output.as_mut_ptr(),
            ))?;
        }
        validate_all_finite(&output, "logits")?;
        Ok(output)
    }

    pub fn has_verify_step_greedy(&self) -> bool {
        self.library.lm_verify_step_greedy.is_some()
    }

    pub fn verify_step_greedy(&self, token_ids: &[i32]) -> Result<Vec<i32>> {
        let verify_fn = self
            .library
            .lm_verify_step_greedy
            .context("Rebuild the native library for GPU greedy verify_step_greedy")?;
        if self.dims.batch != 1 {
            bail!("KV-cache generation requires batch=1");
        }
        if token_ids.is_empty() || token_ids.len() > 16 {
            bail!("verify_step_greedy expects 1 to 16 token IDs");
        }
        let vocab_i32 = self.vocab as i32;
        if token_ids
            .iter()
            .any(|token_id| *token_id < 0 || *token_id >= vocab_i32)
        {
            bail!("Token ID out of vocabulary range");
        }
        let mut out_ids = vec![0i32; token_ids.len()];
        unsafe {
            check_status(verify_fn(
                self.handle,
                token_ids.as_ptr(),
                token_ids.len() as i32,
                out_ids.as_mut_ptr(),
            ))?;
        }
        Ok(out_ids)
    }

    pub fn kv_truncate(&self, new_len: usize) -> Result<()> {
        let truncate_fn = self
            .library
            .lm_kv_truncate
            .context("Rebuild the native library for KV rollback")?;
        unsafe {
            check_status(truncate_fn(self.handle, new_len as i32))?;
        }
        Ok(())
    }

    pub fn has_kv_snapshot(&self) -> bool {
        self.library.lm_kv_snapshot_bytes.is_some()
            && self.library.lm_kv_snapshot_save.is_some()
            && self.library.lm_kv_snapshot_restore.is_some()
    }

    pub fn set_kv_quant(&self, mode: i32) -> Result<()> {
        let func = self
            .library
            .lm_set_kv_quant
            .context("Rebuild the native library for q8_0 KV cache")?;
        unsafe {
            check_status(func(self.handle, mode))?;
        }
        Ok(())
    }

    pub fn set_optimizer_mode(&self, mode: i32) -> Result<()> {
        let func = self
            .library
            .lm_set_optimizer_mode
            .context("Rebuild the native library for 8-bit AdamW")?;
        unsafe {
            check_status(func(self.handle, mode))?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn set_qat_mode(&self, mode: i32) -> Result<()> {
        let func = self
            .library
            .lm_set_qat_mode
            .context("Rebuild the native library for QAT")?;
        unsafe {
            check_status(func(self.handle, mode))?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn set_causal(&self, causal: bool) -> Result<()> {
        let func = self
            .library
            .lm_set_causal
            .context("Rebuild the native library for bidirectional attention (lm_set_causal)")?;
        unsafe {
            check_status(func(self.handle, i32::from(causal)))?;
        }
        Ok(())
    }

    pub fn prefill_stage(
        &self,
        input_ids: Option<&[i32]>,
        host_in_x: Option<&[f32]>,
        count: usize,
        kv_offset: usize,
        layer_start: usize,
        layer_end: usize,
        emit_hidden: bool,
        emit_logits: bool,
    ) -> Result<(Option<Vec<f32>>, Option<Vec<f32>>)> {
        let func = self
            .library
            .lm_prefill_stage
            .context("Rebuild the native library for stage-split inference (lm_prefill_stage)")?;
        let mut out_x = if emit_hidden {
            Some(vec![0.0f32; count * self.dims.hidden])
        } else {
            None
        };
        let mut out_logits = if emit_logits {
            Some(vec![0.0f32; self.vocab])
        } else {
            None
        };
        let ids_ptr = input_ids.map(|slice| slice.as_ptr()).unwrap_or(std::ptr::null());
        let in_ptr = host_in_x.map(|slice| slice.as_ptr()).unwrap_or(std::ptr::null());
        let out_x_ptr = out_x
            .as_mut()
            .map(|buffer| buffer.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let out_logits_ptr = out_logits
            .as_mut()
            .map(|buffer| buffer.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        unsafe {
            check_status(func(
                self.handle,
                ids_ptr,
                in_ptr,
                count as i32,
                kv_offset as i32,
                layer_start as i32,
                layer_end as i32,
                out_x_ptr,
                out_logits_ptr,
            ))?;
        }
        Ok((out_x, out_logits))
    }

    pub fn hidden_state(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let func = self
            .library
            .lm_hidden_state
            .context("Rebuild the native library for embeddings / hidden states")?;
        let mut out = vec![0.0f32; tokens.len() * self.dims.hidden];
        unsafe {
            check_status(func(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                out.as_mut_ptr(),
            ))?;
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn prefill_embeds(&self, embeds: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let func = self
            .library
            .lm_prefill_embeds
            .context("Rebuild the native library for multimodal prefill_embeds")?;
        if embeds.len() != seq_len * self.dims.hidden {
            bail!(
                "prefill_embeds size mismatch: expected {}, got {}",
                seq_len * self.dims.hidden,
                embeds.len()
            );
        }
        let mut logits = vec![0.0f32; self.vocab];
        unsafe {
            check_status(func(
                self.handle,
                embeds.as_ptr(),
                seq_len as i32,
                logits.as_mut_ptr(),
            ))?;
        }
        Ok(logits)
    }

    pub fn has_paged_kv(&self) -> bool {
        self.library.lm_paged_kv_init.is_some()
            && self.library.lm_paged_kv_set_table.is_some()
            && self.library.lm_paged_kv_copy_page.is_some()
    }

    pub fn paged_kv_init(&self, max_pages: usize, page_size: usize) -> Result<()> {
        let func = self
            .library
            .lm_paged_kv_init
            .context("Rebuild the native library for paged KV cache")?;
        unsafe {
            check_status(func(self.handle, max_pages as i32, page_size as i32))?;
        }
        Ok(())
    }

    pub fn paged_kv_set_table(&self, page_ids: &[i32], logical_kv_len: usize) -> Result<()> {
        let func = self
            .library
            .lm_paged_kv_set_table
            .context("Rebuild the native library for paged KV cache")?;
        unsafe {
            check_status(func(
                self.handle,
                page_ids.as_ptr(),
                page_ids.len() as i32,
                logical_kv_len as i32,
            ))?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn paged_kv_copy_page(&self, source_page: usize, target_page: usize) -> Result<()> {
        let func = self
            .library
            .lm_paged_kv_copy_page
            .context("Rebuild the native library for paged KV cache")?;
        unsafe {
            check_status(func(self.handle, source_page as i32, target_page as i32))?;
        }
        Ok(())
    }

    pub fn kv_snapshot_save(&self) -> Result<(Vec<u8>, usize)> {
        let bytes_fn = self
            .library
            .lm_kv_snapshot_bytes
            .context("Rebuild the native library for KV snapshots")?;
        let save_fn = self
            .library
            .lm_kv_snapshot_save
            .context("Rebuild the native library for KV snapshots")?;
        let cur_len = self.kv_len();
        if cur_len == 0 {
            bail!("Cannot save empty Decoder KV snapshot");
        }
        let mut needed: usize = 0;
        unsafe {
            check_status(bytes_fn(self.handle, cur_len as i32, &mut needed))?;
        }
        let mut snapshot_bytes = vec![0u8; needed];
        let mut saved_len: i32 = 0;
        unsafe {
            check_status(save_fn(
                self.handle,
                snapshot_bytes.as_mut_ptr() as *mut c_void,
                snapshot_bytes.len(),
                &mut saved_len,
            ))?;
        }
        Ok((snapshot_bytes, saved_len.max(0) as usize))
    }

    pub fn kv_snapshot_restore(&self, bytes: &[u8], new_kv_len: usize) -> Result<()> {
        let restore_fn = self
            .library
            .lm_kv_snapshot_restore
            .context("Rebuild the native library for KV snapshots")?;
        unsafe {
            check_status(restore_fn(
                self.handle,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                new_kv_len as i32,
            ))?;
        }
        Ok(())
    }

    pub fn set_tap_layers(&self, layers: &[i32]) -> Result<()> {
        let tap_fn = self
            .library
            .lm_set_tap_layers
            .context("Rebuild the native library for DFlash hidden-state tapping")?;
        unsafe {
            check_status(tap_fn(self.handle, layers.as_ptr(), layers.len() as i32))?;
        }
        Ok(())
    }

    pub fn kv_len(&self) -> usize {
        if let Some(len_fn) = self.library.lm_kv_len {
            unsafe { len_fn(self.handle).max(0) as usize }
        } else {
            0
        }
    }

    pub fn export(&self, output: &Path, config: &ModelConfig, base_id: &str) -> Result<()> {
        fs::create_dir_all(output)?;
        let (prefix, weights_stem, config_stem, metadata_json) = if self.dims.rank > 0 {
            let alpha_json = if self.alpha.fract() == 0.0 {
                serde_json::json!(self.alpha as i64)
            } else {
                serde_json::json!(self.alpha)
            };
            let meta = serde_json::json!({
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "base_model_name_or_path": base_id,
                "r": self.dims.rank,
                "lora_alpha": alpha_json,
                "use_rslora": self.rslora,
                "lora_dropout": 0.0,
                "bias": "none",
                "target_modules": self.targets,
                "inference_mode": true,
            });
            ("base_model.model.", "adapter_model", "adapter_config", meta)
        } else {
            let mut meta = config.raw.clone();
            if let Some(object) = meta.as_object_mut() {
                object.insert("torch_dtype".into(), serde_json::json!("float32"));
            }
            ("", "model", "config", meta)
        };

        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for name in &self.trainable_names {
            let index = self.spec_index[name];
            let values = self.read_f32(name)?;
            let mut raw = Vec::with_capacity(values.len() * 4);
            for value in values {
                raw.extend_from_slice(&value.to_le_bytes());
            }
            owned.push((
                format!("{prefix}{name}"),
                self.specs[index].shape.clone(),
                raw,
            ));
        }
        let tensor_map: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, tensor_shape, raw)| {
                let view = TensorView::new(Dtype::F32, tensor_shape.clone(), raw.as_slice())
                    .expect("valid f32 tensor view");
                (name.clone(), view)
            })
            .collect();
        let mut format_meta = std::collections::HashMap::new();
        format_meta.insert("format".to_string(), "pt".to_string());
        let weights_bytes = safetensors::tensor::serialize(
            tensor_map
                .iter()
                .map(|(name, view)| (name.as_str(), view.clone())),
            &Some(format_meta),
        )?;
        let temp_weights = output.join(format!("{weights_stem}.tmp"));
        let final_weights = output.join(format!("{weights_stem}.safetensors"));
        fs::write(&temp_weights, weights_bytes)?;
        fs::rename(&temp_weights, &final_weights)?;

        let temp_config = output.join(format!("{config_stem}.tmp"));
        let final_config = output.join(format!("{config_stem}.json"));
        fs::write(&temp_config, serde_json::to_string_pretty(&metadata_json)?)?;
        fs::rename(&temp_config, &final_config)?;
        Ok(())
    }
}

pub const DFLASH_LORA_TARGETS: [&str; 8] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "fc",
];

#[derive(Debug, Clone)]
pub struct DFlashLoraSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub count: usize,
    pub is_a: bool,
}

pub fn resolve_dflash_lora_targets(spec: Option<&str>) -> Result<Vec<String>> {
    let raw = spec.unwrap_or("all").trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("all") {
        return Ok(DFLASH_LORA_TARGETS
            .iter()
            .map(|target_name| (*target_name).to_string())
            .collect());
    }
    let mut out = Vec::new();
    for item in raw.split(',') {
        let name = item.trim();
        if name.is_empty() {
            continue;
        }
        if name.eq_ignore_ascii_case("attn") {
            for t in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                if !out.iter().any(|existing: &String| existing == t) {
                    out.push(t.to_string());
                }
            }
            continue;
        }
        if name.eq_ignore_ascii_case("mlp") {
            for t in ["gate_proj", "up_proj", "down_proj"] {
                if !out.iter().any(|existing: &String| existing == t) {
                    out.push(t.to_string());
                }
            }
            continue;
        }
        if !DFLASH_LORA_TARGETS.contains(&name) {
            bail!(
                "Unsupported DFlash LoRA target `{name}` (valid: {}, all, attn, mlp)",
                DFLASH_LORA_TARGETS.join(", ")
            );
        }
        if !out.iter().any(|existing: &String| existing == name) {
            out.push(name.to_string());
        }
    }
    if out.is_empty() {
        bail!("No DFlash LoRA targets selected");
    }
    Ok(out)
}

pub fn dflash_target_mask(targets: &[String]) -> i32 {
    let mut mask = 0i32;
    for name in targets {
        if let Some(bit) = DFLASH_LORA_TARGETS.iter().position(|t| *t == name.as_str()) {
            mask |= 1 << bit;
        }
    }
    mask
}

pub fn dflash_lora_specs(
    draft_config: &ModelConfig,
    num_tap: usize,
    rank: usize,
    targets: &[String],
) -> Vec<DFlashLoraSpec> {
    let h = draft_config.hidden_size;
    let head_dim = draft_config
        .head_dim
        .unwrap_or(h / draft_config.num_attention_heads);
    let q_dim = draft_config.num_attention_heads * head_dim;
    let kv_dim = draft_config.num_key_value_heads * head_dim;
    let ff = draft_config.intermediate_size;
    let depth = draft_config.num_hidden_layers;
    let mask = dflash_target_mask(targets);
    let mut specs = Vec::new();
    let mut offset = 0usize;
    let mut push_pair = |prefix: String, rows: usize, cols: usize, bit: usize| {
        if ((mask >> bit) & 1) == 0 {
            return;
        }
        let a_count = rank * cols;
        specs.push(DFlashLoraSpec {
            name: format!("{prefix}.lora_A.weight"),
            shape: vec![rank, cols],
            offset,
            count: a_count,
            is_a: true,
        });
        offset += a_count;
        let b_count = rows * rank;
        specs.push(DFlashLoraSpec {
            name: format!("{prefix}.lora_B.weight"),
            shape: vec![rows, rank],
            offset,
            count: b_count,
            is_a: false,
        });
        offset += b_count;
    };
    push_pair("fc".to_string(), h, num_tap * h, 7);
    for l in 0..depth {
        push_pair(format!("layers.{l}.self_attn.q_proj"), q_dim, h, 0);
        push_pair(format!("layers.{l}.self_attn.k_proj"), kv_dim, h, 1);
        push_pair(format!("layers.{l}.self_attn.v_proj"), kv_dim, h, 2);
        push_pair(format!("layers.{l}.self_attn.o_proj"), h, q_dim, 3);
        push_pair(format!("layers.{l}.mlp.gate_proj"), ff, h, 4);
        push_pair(format!("layers.{l}.mlp.up_proj"), ff, h, 5);
        push_pair(format!("layers.{l}.mlp.down_proj"), h, ff, 6);
    }
    specs
}

pub struct DFlashModel {
    library: Arc<NativeLib>,
    handle: *mut c_void,
    pub mask_token_id: i32,
    #[allow(dead_code)]
    pub target_layer_ids: Vec<i32>,
    #[allow(dead_code)]
    pub block_size: usize,
    pub vocab: usize,
    pub draft_config: ModelConfig,
    pub lora_specs: Vec<DFlashLoraSpec>,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_targets: Vec<String>,
}

impl Drop for DFlashModel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Some(close_fn) = self.library.dflash_close {
                unsafe {
                    close_fn(self.handle);
                }
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

struct DFlashAdapterData {
    specs: Vec<DFlashLoraSpec>,
    rank: usize,
    alpha: f32,
    targets: Vec<String>,
    flat: Vec<f32>,
    by_weight: BTreeMap<String, (Vec<f32>, Vec<f32>)>,
}

fn read_dflash_adapter_dir(
    adapter_dir: &Path,
    draft_config: &ModelConfig,
    num_tap: usize,
) -> Result<DFlashAdapterData> {
    let cfg_path = adapter_dir.join("adapter_config.json");
    let weights_path = adapter_dir.join("adapter_model.safetensors");
    let raw_cfg = fs::read_to_string(&cfg_path)
        .with_context(|| format!("Failed to read {}", cfg_path.display()))?;
    let adapter_config: serde_json::Value = serde_json::from_str(&raw_cfg)?;
    if adapter_config
        .get("adapter_type")
        .and_then(serde_json::Value::as_str)
        != Some("dflash_lora")
    {
        bail!("Expected adapter_type=dflash_lora in {}", cfg_path.display());
    }
    let rank = adapter_config["r"]
        .as_u64()
        .context("Missing r in DFlash adapter_config.json")? as usize;
    if rank == 0 || rank > 256 {
        bail!("Invalid r={rank} in {}", cfg_path.display());
    }
    let alpha = adapter_config["lora_alpha"]
        .as_f64()
        .context("Missing lora_alpha in DFlash adapter_config.json")? as f32;
    if !alpha.is_finite() || alpha <= 0.0 {
        bail!("Invalid lora_alpha={alpha} in {}", cfg_path.display());
    }
    let targets: Vec<String> = adapter_config["target_modules"]
        .as_array()
        .context("Missing target_modules in DFlash adapter_config.json")?
        .iter()
        .filter_map(|value| value.as_str().map(str::to_string))
        .collect();
    if dflash_target_mask(&targets) == 0 {
        bail!("Empty target_modules in {}", cfg_path.display());
    }
    let specs = dflash_lora_specs(draft_config, num_tap, rank, &targets);
    let file = File::open(&weights_path)
        .with_context(|| format!("Failed to open {}", weights_path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let tensors = SafeTensors::deserialize(&mmap)?;
    let total: usize = specs.iter().map(|spec| spec.count).sum();
    let mut flat = vec![0.0f32; total];
    let mut by_weight: BTreeMap<String, (Vec<f32>, Vec<f32>)> = BTreeMap::new();
    let mut pair_a: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut pair_b: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for spec in &specs {
        let view = tensors.tensor(&spec.name).with_context(|| {
            format!(
                "Missing DFlash LoRA tensor `{}` in {}",
                spec.name,
                weights_path.display()
            )
        })?;
        if view.shape() != spec.shape.as_slice() {
            bail!(
                "Unexpected shape for DFlash LoRA tensor `{}`: expected {:?}, got {:?}",
                spec.name,
                spec.shape,
                view.shape()
            );
        }
        let vals = tensor_to_f32_vec(&view)?;
        validate_all_finite(&vals, &spec.name)?;
        flat[spec.offset..spec.offset + spec.count].copy_from_slice(&vals);
        if let Some(prefix) = spec.name.strip_suffix(".lora_A.weight") {
            pair_a.insert(format!("{prefix}.weight"), vals);
        } else if let Some(prefix) = spec.name.strip_suffix(".lora_B.weight") {
            pair_b.insert(format!("{prefix}.weight"), vals);
        }
    }
    for (weight_name, lora_a) in pair_a {
        let lora_b = pair_b
            .remove(&weight_name)
            .with_context(|| format!("Missing lora_B pair for DFlash weight `{weight_name}`"))?;
        by_weight.insert(weight_name, (lora_a, lora_b));
    }
    Ok(DFlashAdapterData {
        specs,
        rank,
        alpha,
        targets,
        flat,
        by_weight,
    })
}

impl DFlashModel {
    pub fn load(
        target: &Decoder,
        draft_path: &Path,
        draft_config: &ModelConfig,
        dflash_cfg: &crate::config::DFlashConfig,
        max_time: usize,
        use_nf4: bool,
    ) -> Result<Self> {
        Self::load_internal(
            target,
            draft_path,
            draft_config,
            dflash_cfg,
            max_time,
            use_nf4,
            None,
        )
    }

    fn load_internal(
        target: &Decoder,
        draft_path: &Path,
        draft_config: &ModelConfig,
        dflash_cfg: &crate::config::DFlashConfig,
        max_time: usize,
        use_nf4: bool,
        merged_adapter: Option<&DFlashAdapterData>,
    ) -> Result<Self> {
        let create_fn = target
            .library
            .dflash_create
            .context("Rebuild the native library for DFlash")?;
        let load_fn = target
            .library
            .dflash_load_tensor
            .context("Rebuild the native library for DFlash")?;
        let load_merged_fn = if merged_adapter.is_some() {
            Some(
                target
                    .library
                    .dflash_load_tensor_merged
                    .context("Rebuild the native library for merged DFlash LoRA loading")?,
            )
        } else {
            None
        };
        let head_dim = draft_config
            .head_dim
            .unwrap_or(draft_config.hidden_size / draft_config.num_attention_heads);
        let q_dim = draft_config.num_attention_heads * head_dim;
        let kv_dim = draft_config.num_key_value_heads * head_dim;
        let depth = draft_config.num_hidden_layers;
        let num_tap = dflash_cfg.target_layer_ids.len();
        let cache_time = max_time + 16;
        let rope = compute_rope(
            cache_time,
            head_dim,
            draft_config.rope_theta,
            &draft_config.rope_scaling,
        );
        let shape_arr: [i32; 8] = [
            max_time as i32,
            draft_config.hidden_size as i32,
            draft_config.num_attention_heads as i32,
            draft_config.num_key_value_heads as i32,
            head_dim as i32,
            draft_config.intermediate_size as i32,
            depth as i32,
            num_tap as i32,
        ];
        target.set_tap_layers(&dflash_cfg.target_layer_ids)?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        unsafe {
            check_status(create_fn(
                &mut handle,
                target.handle,
                shape_arr.as_ptr(),
                rope.as_ptr(),
                draft_config.rms_norm_eps,
                i32::from(use_nf4),
            ))?;
        }
        let mut model = Self {
            library: Arc::clone(&target.library),
            handle,
            mask_token_id: dflash_cfg.mask_token_id,
            target_layer_ids: dflash_cfg.target_layer_ids.clone(),
            block_size: dflash_cfg.block_size,
            vocab: target.vocab,
            draft_config: draft_config.clone(),
            lora_specs: Vec::new(),
            lora_rank: 0,
            lora_alpha: 0.0,
            lora_targets: Vec::new(),
        };
        let mut expected: BTreeMap<String, (usize, Vec<usize>)> = BTreeMap::new();
        expected.insert(
            "fc.weight".to_string(),
            (0, vec![draft_config.hidden_size, num_tap * draft_config.hidden_size]),
        );
        expected.insert(
            "hidden_norm.weight".to_string(),
            (1, vec![draft_config.hidden_size]),
        );
        for layer in 0..depth {
            let base = 2 + layer * 11;
            expected.insert(
                format!("layers.{layer}.input_layernorm.weight"),
                (base, vec![draft_config.hidden_size]),
            );
            expected.insert(
                format!("layers.{layer}.self_attn.q_proj.weight"),
                (base + 1, vec![q_dim, draft_config.hidden_size]),
            );
            expected.insert(
                format!("layers.{layer}.self_attn.q_norm.weight"),
                (base + 2, vec![head_dim]),
            );
            expected.insert(
                format!("layers.{layer}.self_attn.k_proj.weight"),
                (base + 3, vec![kv_dim, draft_config.hidden_size]),
            );
            expected.insert(
                format!("layers.{layer}.self_attn.k_norm.weight"),
                (base + 4, vec![head_dim]),
            );
            expected.insert(
                format!("layers.{layer}.self_attn.v_proj.weight"),
                (base + 5, vec![kv_dim, draft_config.hidden_size]),
            );
            expected.insert(
                format!("layers.{layer}.self_attn.o_proj.weight"),
                (base + 6, vec![draft_config.hidden_size, q_dim]),
            );
            expected.insert(
                format!("layers.{layer}.post_attention_layernorm.weight"),
                (base + 7, vec![draft_config.hidden_size]),
            );
            expected.insert(
                format!("layers.{layer}.mlp.gate_proj.weight"),
                (base + 8, vec![draft_config.intermediate_size, draft_config.hidden_size]),
            );
            expected.insert(
                format!("layers.{layer}.mlp.up_proj.weight"),
                (base + 9, vec![draft_config.intermediate_size, draft_config.hidden_size]),
            );
            expected.insert(
                format!("layers.{layer}.mlp.down_proj.weight"),
                (base + 10, vec![draft_config.hidden_size, draft_config.intermediate_size]),
            );
        }
        expected.insert(
            "norm.weight".to_string(),
            (2 + depth * 11, vec![draft_config.hidden_size]),
        );

        let (paths, _) = weight_files(draft_path)?;
        let target_bf16 = target.compact;
        let mut loaded_count = 0usize;
        for path in &paths {
            let file = File::open(path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let tensors = SafeTensors::deserialize(&mmap)?;
            for name in tensors.names() {
                let Some((idx, expected_shape)) = expected.get(name) else {
                    bail!("Unexpected DFlash tensor `{name}` in {}", path.display());
                };
                let view = tensors.tensor(name)?;
                if view.shape() != expected_shape.as_slice() {
                    bail!(
                        "Unexpected shape for DFlash tensor `{name}`: expected {:?}, got {:?}",
                        expected_shape,
                        view.shape()
                    );
                }
                let merge_pair = merged_adapter.and_then(|adapter| {
                    adapter
                        .by_weight
                        .get(name)
                        .map(|(lora_a, lora_b)| (lora_a, lora_b, adapter.rank, adapter.alpha / adapter.rank as f32))
                });
                let count = expected_shape.iter().product::<usize>();
                if expected_shape.len() == 1 {
                    let f32_vals = tensor_to_f32_vec(&view)?;
                    validate_all_finite(&f32_vals, name)?;
                    unsafe {
                        check_status(load_fn(
                            model.handle,
                            target.handle,
                            *idx as i32,
                            f32_vals.as_ptr() as *const c_void,
                            count as i32,
                            4,
                        ))?;
                    }
                } else if use_nf4 || target_bf16 {
                    if view.dtype() == Dtype::BF16 {
                        unsafe {
                            if let (Some(merged_fn), Some((lora_a, lora_b, rank, scale))) =
                                (load_merged_fn, merge_pair)
                            {
                                check_status(merged_fn(
                                    model.handle,
                                    target.handle,
                                    *idx as i32,
                                    view.data().as_ptr() as *const c_void,
                                    count as i32,
                                    2,
                                    lora_a.as_ptr(),
                                    lora_b.as_ptr(),
                                    rank as i32,
                                    scale,
                                ))?;
                            } else {
                                check_status(load_fn(
                                    model.handle,
                                    target.handle,
                                    *idx as i32,
                                    view.data().as_ptr() as *const c_void,
                                    count as i32,
                                    2,
                                ))?;
                            }
                        }
                    } else {
                        let f32_vals = tensor_to_f32_vec(&view)?;
                        let mut raw_bf16 = Vec::with_capacity(count * 2);
                        for val in f32_vals {
                            raw_bf16.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
                        }
                        unsafe {
                            if let (Some(merged_fn), Some((lora_a, lora_b, rank, scale))) =
                                (load_merged_fn, merge_pair)
                            {
                                check_status(merged_fn(
                                    model.handle,
                                    target.handle,
                                    *idx as i32,
                                    raw_bf16.as_ptr() as *const c_void,
                                    count as i32,
                                    2,
                                    lora_a.as_ptr(),
                                    lora_b.as_ptr(),
                                    rank as i32,
                                    scale,
                                ))?;
                            } else {
                                check_status(load_fn(
                                    model.handle,
                                    target.handle,
                                    *idx as i32,
                                    raw_bf16.as_ptr() as *const c_void,
                                    count as i32,
                                    2,
                                ))?;
                            }
                        }
                    }
                } else {
                    let f32_vals = tensor_to_f32_vec(&view)?;
                    validate_all_finite(&f32_vals, name)?;
                    unsafe {
                        if let (Some(merged_fn), Some((lora_a, lora_b, rank, scale))) =
                            (load_merged_fn, merge_pair)
                        {
                            check_status(merged_fn(
                                model.handle,
                                target.handle,
                                *idx as i32,
                                f32_vals.as_ptr() as *const c_void,
                                count as i32,
                                4,
                                lora_a.as_ptr(),
                                lora_b.as_ptr(),
                                rank as i32,
                                scale,
                            ))?;
                        } else {
                            check_status(load_fn(
                                model.handle,
                                target.handle,
                                *idx as i32,
                                f32_vals.as_ptr() as *const c_void,
                                count as i32,
                                4,
                            ))?;
                        }
                    }
                }
                loaded_count += 1;
            }
        }
        if loaded_count != expected.len() {
            bail!(
                "Incomplete DFlash checkpoint: loaded {loaded_count}/{} tensors",
                expected.len()
            );
        }
        model.reset()?;
        Ok(model)
    }

    pub fn reset(&mut self) -> Result<()> {
        let reset_fn = self
            .library
            .dflash_reset
            .context("Rebuild the native library for DFlash")?;
        unsafe {
            check_status(reset_fn(self.handle))?;
        }
        Ok(())
    }

    pub fn ingest_ctx(&mut self, target: &Decoder, ctx_len: usize) -> Result<()> {
        let ingest_fn = self
            .library
            .dflash_ingest_ctx
            .context("Rebuild the native library for DFlash context ingest")?;
        unsafe {
            check_status(ingest_fn(self.handle, target.handle, ctx_len as i32))?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn kv_len(&self) -> usize {
        if let Some(len_fn) = self.library.dflash_kv_len {
            unsafe { len_fn(self.handle).max(0) as usize }
        } else {
            0
        }
    }

    pub fn step_greedy(
        &mut self,
        target: &Decoder,
        ctx_len: usize,
        block_ids: &[i32],
    ) -> Result<Vec<i32>> {
        let step_fn = self
            .library
            .dflash_step
            .context("Rebuild the native library for DFlash")?;
        if block_ids.len() < 2 || block_ids.len() > 16 {
            bail!("DFlash block_ids length must be 2..=16");
        }
        let mut out_tokens = vec![0i32; block_ids.len() - 1];
        unsafe {
            check_status(step_fn(
                self.handle,
                target.handle,
                ctx_len as i32,
                block_ids.as_ptr(),
                block_ids.len() as i32,
                out_tokens.as_mut_ptr(),
                std::ptr::null_mut(),
            ))?;
        }
        Ok(out_tokens)
    }

    pub fn draft_and_verify_greedy(
        &mut self,
        target: &Decoder,
        ctx_len: usize,
        cur_token: i32,
        block_size: usize,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
        let Some(fused_fn) = self.library.dflash_draft_and_verify_greedy else {
            return Ok(None);
        };
        if block_size < 2 || block_size > 16 {
            bail!("DFlash block_size must be 2..=16");
        }
        let mut out_draft = vec![0i32; block_size - 1];
        let mut out_verify = vec![0i32; block_size];
        unsafe {
            check_status(fused_fn(
                self.handle,
                target.handle,
                ctx_len as i32,
                cur_token,
                self.mask_token_id,
                block_size as i32,
                out_draft.as_mut_ptr(),
                out_verify.as_mut_ptr(),
            ))?;
        }
        Ok(Some((out_draft, out_verify)))
    }

    pub fn step_logits(
        &mut self,
        target: &Decoder,
        ctx_len: usize,
        block_ids: &[i32],
    ) -> Result<Vec<f32>> {
        let step_fn = self
            .library
            .dflash_step
            .context("Rebuild the native library for DFlash")?;
        if block_ids.len() < 2 || block_ids.len() > 16 {
            bail!("DFlash block_ids length must be 2..=16");
        }
        let draft_n = block_ids.len() - 1;
        let mut out_logits = vec![0.0f32; draft_n * self.vocab];
        unsafe {
            check_status(step_fn(
                self.handle,
                target.handle,
                ctx_len as i32,
                block_ids.as_ptr(),
                block_ids.len() as i32,
                std::ptr::null_mut(),
                out_logits.as_mut_ptr(),
            ))?;
        }
        validate_all_finite(&out_logits, "dflash logits")?;
        Ok(out_logits)
    }

    pub fn load_with_adapter(
        target: &Decoder,
        draft_path: &Path,
        draft_config: &ModelConfig,
        dflash_cfg: &crate::config::DFlashConfig,
        max_time: usize,
        use_nf4: bool,
        draft_adapter: Option<&Path>,
    ) -> Result<Self> {
        let Some(adapter_dir) = draft_adapter else {
            return Self::load(target, draft_path, draft_config, dflash_cfg, max_time, use_nf4);
        };
        if std::env::var("SWAGE_DFLASH_UNMERGED_LORA").as_deref() == Ok("1") {
            let mut model =
                Self::load(target, draft_path, draft_config, dflash_cfg, max_time, use_nf4)?;
            model.load_lora_adapter(target, adapter_dir)?;
            return Ok(model);
        }
        let adapter = read_dflash_adapter_dir(
            adapter_dir,
            draft_config,
            dflash_cfg.target_layer_ids.len(),
        )?;
        Self::load_internal(
            target,
            draft_path,
            draft_config,
            dflash_cfg,
            max_time,
            use_nf4,
            Some(&adapter),
        )
    }

    pub fn lora_count(&self) -> usize {
        self.library
            .dflash_lora_count
            .map(|count_fn| unsafe { count_fn(self.handle).max(0) as usize })
            .unwrap_or(0)
    }

    pub fn init_lora(
        &mut self,
        target: &Decoder,
        rank: usize,
        alpha: f32,
        targets: &[String],
        seed: u64,
    ) -> Result<()> {
        let init_fn = self
            .library
            .dflash_init_lora
            .context("Rebuild the native library for DFlash LoRA training")?;
        let slice_fn = self
            .library
            .dflash_lora_slice
            .context("Rebuild the native library for DFlash LoRA training")?;
        let mask = dflash_target_mask(targets);
        if mask == 0 {
            bail!("DFlash LoRA target mask is empty");
        }
        unsafe {
            check_status(init_fn(self.handle, target.handle, rank as i32, alpha, mask))?;
        }
        let specs = dflash_lora_specs(&self.draft_config, self.target_layer_ids.len(), rank, targets);
        let expected_total: usize = specs.iter().map(|spec| spec.count).sum();
        let actual_total = self.lora_count();
        if expected_total != actual_total {
            bail!("DFlash LoRA count mismatch: rust={expected_total} cuda={actual_total}");
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for spec in &specs {
            let mut vals = vec![0.0f32; spec.count];
            if spec.is_a {
                let in_features = spec.shape[1] as f64;
                let std = 1.0 / in_features.sqrt();
                for v in &mut vals {
                    let z: f64 = StandardNormal.sample(&mut rng);
                    *v = (z * std) as f32;
                }
            }
            unsafe {
                check_status(slice_fn(
                    self.handle,
                    target.handle,
                    spec.offset as i32,
                    vals.as_mut_ptr(),
                    spec.count as i32,
                    0,
                ))?;
            }
        }
        self.lora_specs = specs;
        self.lora_rank = rank;
        self.lora_alpha = alpha;
        self.lora_targets = targets.to_vec();
        Ok(())
    }

    pub fn read_lora_all(&self, target: &Decoder) -> Result<Vec<f32>> {
        let slice_fn = self
            .library
            .dflash_lora_slice
            .context("Rebuild the native library for DFlash LoRA")?;
        let count = self.lora_count();
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f32; count];
        unsafe {
            check_status(slice_fn(
                self.handle,
                target.handle,
                0,
                out.as_mut_ptr(),
                count as i32,
                1,
            ))?;
        }
        Ok(out)
    }

    #[cfg(test)]
    pub fn read_lora_grads(&self, target: &Decoder) -> Result<Vec<f32>> {
        let grad_fn = self
            .library
            .dflash_lora_grad_slice
            .context("Rebuild the native library for DFlash LoRA grads")?;
        let count = self.lora_count();
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f32; count];
        unsafe {
            check_status(grad_fn(
                self.handle,
                target.handle,
                0,
                out.as_mut_ptr(),
                count as i32,
            ))?;
        }
        Ok(out)
    }

    pub fn write_lora_all(&self, target: &Decoder, values: &[f32]) -> Result<()> {
        let slice_fn = self
            .library
            .dflash_lora_slice
            .context("Rebuild the native library for DFlash LoRA")?;
        let count = self.lora_count();
        if values.len() != count {
            bail!(
                "DFlash LoRA buffer size mismatch: got {}, expected {count}",
                values.len()
            );
        }
        let mut copy = values.to_vec();
        unsafe {
            check_status(slice_fn(
                self.handle,
                target.handle,
                0,
                copy.as_mut_ptr(),
                count as i32,
                0,
            ))?;
        }
        Ok(())
    }

    pub fn zero_grad(&self, target: &Decoder) -> Result<()> {
        let zero_fn = self
            .library
            .dflash_zero_grad
            .context("Rebuild the native library for DFlash LoRA training")?;
        unsafe {
            check_status(zero_fn(self.handle, target.handle))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_step(
        &self,
        target: &Decoder,
        ctx_len: usize,
        anchors: &[i32],
        block_ids: &[i32],
        labels: &[i32],
        weights: &[f32],
        block_size: usize,
        grad_scale: f32,
        do_backward: bool,
    ) -> Result<(f32, Vec<i32>, Vec<i32>)> {
        let step_fn = self
            .library
            .dflash_train_step
            .context("Rebuild the native library for DFlash LoRA training")?;
        let mut loss = 0.0f32;
        let mut slot_correct = vec![0i32; block_size - 1];
        let mut slot_total = vec![0i32; block_size - 1];
        unsafe {
            check_status(step_fn(
                self.handle,
                target.handle,
                ctx_len as i32,
                anchors.as_ptr(),
                anchors.len() as i32,
                block_ids.as_ptr(),
                labels.as_ptr(),
                weights.as_ptr(),
                block_size as i32,
                grad_scale,
                i32::from(do_backward),
                &mut loss,
                slot_correct.as_mut_ptr(),
                slot_total.as_mut_ptr(),
            ))?;
        }
        Ok((loss, slot_correct, slot_total))
    }

    pub fn optimizer_step(
        &self,
        target: &Decoder,
        lr: f32,
        wd: f32,
        clip: f32,
    ) -> Result<f32> {
        let opt_fn = self
            .library
            .dflash_optimizer_step
            .context("Rebuild the native library for DFlash LoRA training")?;
        let mut grad_norm = 0.0f32;
        unsafe {
            check_status(opt_fn(
                self.handle,
                target.handle,
                lr,
                wd,
                clip,
                &mut grad_norm,
            ))?;
        }
        Ok(grad_norm)
    }

    pub fn save_lora_adapter(
        &self,
        target: &Decoder,
        out_dir: &Path,
        draft_base: &str,
        target_base: &str,
    ) -> Result<()> {
        if self.lora_specs.is_empty() {
            bail!("No DFlash LoRA adapter initialized");
        }
        fs::create_dir_all(out_dir)?;
        let values = self.read_lora_all(target)?;
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(self.lora_specs.len());
        for spec in &self.lora_specs {
            let slice = &values[spec.offset..spec.offset + spec.count];
            let mut raw = Vec::with_capacity(spec.count * 4);
            for &val in slice {
                raw.extend_from_slice(&val.to_le_bytes());
            }
            owned.push((spec.name.clone(), spec.shape.clone(), raw));
        }
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape_vec, raw)| {
                let view = TensorView::new(Dtype::F32, shape_vec.clone(), raw.as_slice())
                    .expect("valid dflash lora tensor");
                (name.clone(), view)
            })
            .collect();
        let serialized = safetensors::tensor::serialize(
            views.iter().map(|(name, view)| (name.as_str(), view.clone())),
            &None,
        )?;
        let weights_path = out_dir.join("adapter_model.safetensors");
        let tmp_weights = out_dir.join("adapter_model.safetensors.tmp");
        fs::write(&tmp_weights, serialized)?;
        fs::rename(&tmp_weights, &weights_path)?;

        let adapter_config = serde_json::json!({
            "adapter_type": "dflash_lora",
            "draft_base": draft_base,
            "target_base": target_base,
            "r": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "target_modules": self.lora_targets,
            "target_layer_ids": self.target_layer_ids,
            "mask_token_id": self.mask_token_id,
            "block_size": self.block_size,
        });
        let cfg_path = out_dir.join("adapter_config.json");
        let tmp_cfg = out_dir.join("adapter_config.json.tmp");
        fs::write(&tmp_cfg, serde_json::to_string_pretty(&adapter_config)?)?;
        fs::rename(&tmp_cfg, &cfg_path)?;
        Ok(())
    }

    pub fn load_lora_adapter(&mut self, target: &Decoder, adapter_dir: &Path) -> Result<()> {
        let adapter = read_dflash_adapter_dir(
            adapter_dir,
            &self.draft_config,
            self.target_layer_ids.len(),
        )?;
        let init_fn = self
            .library
            .dflash_init_lora
            .context("Rebuild the native library for DFlash LoRA")?;
        let mask = dflash_target_mask(&adapter.targets);
        unsafe {
            check_status(init_fn(
                self.handle,
                target.handle,
                adapter.rank as i32,
                adapter.alpha,
                mask,
            ))?;
        }
        self.write_lora_all(target, &adapter.flat)?;
        self.lora_specs = adapter.specs;
        self.lora_rank = adapter.rank;
        self.lora_alpha = adapter.alpha;
        self.lora_targets = adapter.targets;
        Ok(())
    }
}

pub fn save_checkpoint(
    path: &Path,
    decoder: &Decoder,
    signature: &str,
    history: &[serde_json::Value],
    progress: Option<&serde_json::Value>,
) -> Result<()> {
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in &decoder.trainable_names {
        let index = decoder.spec_index[name];
        let values = decoder.read_f32(name)?;
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        owned.push((name.clone(), decoder.specs[index].shape.clone(), raw));
    }
    for (label, slot) in [("adam.m", -1), ("adam.v", -2)] {
        let values = decoder.read_moment(slot)?;
        let mut raw = Vec::with_capacity(values.len() * 4);
        for value in values {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        owned.push((label.to_string(), vec![decoder.trainable_count], raw));
    }
    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(name, tensor_shape, raw)| {
            let view = TensorView::new(Dtype::F32, tensor_shape.clone(), raw.as_slice())
                .expect("valid checkpoint tensor");
            (name.clone(), view)
        })
        .collect();
    let mut metadata = std::collections::HashMap::new();
    metadata.insert("signature".to_string(), signature.to_string());
    metadata.insert("step".to_string(), decoder.step.to_string());
    metadata.insert("history".to_string(), serde_json::to_string(history)?);
    if let Some(prog) = progress {
        metadata.insert("progress".to_string(), serde_json::to_string(prog)?);
    }
    let serialized = safetensors::tensor::serialize(
        views
            .iter()
            .map(|(name, view)| (name.as_str(), view.clone())),
        &Some(metadata),
    )?;
    let temp_path = path.with_extension("tmp");
    fs::write(&temp_path, serialized)?;
    fs::rename(&temp_path, path)?;
    Ok(())
}

pub fn restore_checkpoint(path: &Path, decoder: &Decoder) -> Result<()> {
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let tensors = SafeTensors::deserialize(&mmap)?;
    for name in &decoder.trainable_names {
        let view = tensors.tensor(name)?;
        let values = tensor_to_f32_vec(&view)?;
        decoder.write_f32(name, &values)?;
    }
    let m_values = tensor_to_f32_vec(&tensors.tensor("adam.m")?)?;
    decoder.write_moment(-1, &m_values)?;
    let v_values = tensor_to_f32_vec(&tensors.tensor("adam.v")?)?;
    decoder.write_moment(-2, &v_values)?;
    Ok(())
}

pub fn read_safetensors_metadata(path: &Path) -> Result<BTreeMap<String, String>> {
    let header_len = safetensors_header_len(path)?;
    let mut file = File::open(path)?;
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(8))?;
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let header_json: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let mut output = BTreeMap::new();
    if let Some(meta) = header_json.get("__metadata__").and_then(serde_json::Value::as_object) {
        for (key, value) in meta {
            if let Some(text) = value.as_str() {
                output.insert(key.clone(), text.to_string());
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse_config;

    #[test]
    fn decoupled_head_dim_gpu_training_kv_and_export() {
        let configs = [
            parse_config(serde_json::json!({
                "model_type": "qwen3",
                "tie_word_embeddings": true,
                "hidden_act": "silu",
                "hidden_size": 128,
                "head_dim": 128,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "intermediate_size": 192,
                "num_hidden_layers": 3,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 64,
                "rope_theta": 1000000.0
            }))
            .unwrap(),
            parse_config(serde_json::json!({
                "model_type": "qwen3",
                "tie_word_embeddings": true,
                "hidden_act": "silu",
                "hidden_size": 256,
                "head_dim": 64,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "intermediate_size": 384,
                "num_hidden_layers": 3,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 64,
                "rope_theta": 1000000.0
            }))
            .unwrap(),
        ];
        let all_targets = vec![
            "q_proj".to_string(),
            "k_proj".to_string(),
            "v_proj".to_string(),
            "o_proj".to_string(),
            "gate_proj".to_string(),
            "up_proj".to_string(),
            "down_proj".to_string(),
        ];
        let tokens: Vec<i32> = (0..16).collect();
        let targets: Vec<i32> = (1..17).collect();
        for (case_index, model_config) in configs.iter().enumerate() {
            let export_dir = std::env::temp_dir()
                .join(format!("swage-decoupled-test-{}-{case_index}", std::process::id()));
            let _ = fs::remove_dir_all(&export_dir);
            let fp32 = Decoder::new(
                model_config,
                1,
                16,
                DecoderOptions {
                    graph: false,
                    seed: 7,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            fp32.export(&export_dir, model_config, "decoupled-tiny")
                .unwrap();
            let loaded_config = crate::config::read_config(&export_dir).unwrap();

            let mut reloaded = Decoder::new(
                &loaded_config,
                1,
                16,
                DecoderOptions {
                    base: Some(&export_dir),
                    graph: false,
                    seed: 7,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            let prompt = vec![1i32, 2, 3, 4, 5, 6];
            let mut buffer = vec![0i32; 16];
            buffer[..prompt.len()].copy_from_slice(&prompt);
            let ref_logits = reloaded.logits_at(&buffer, prompt.len() - 1).unwrap();
            let kv_logits = reloaded.prefill(&prompt).unwrap();
            let max_prefill_diff = ref_logits
                .iter()
                .zip(kv_logits.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(max_prefill_diff < 1e-4, "prefill diff={max_prefill_diff}");
            buffer[prompt.len()] = 9;
            let ref_step = reloaded.logits_at(&buffer, prompt.len()).unwrap();
            let kv_step = reloaded.decode_step(9).unwrap();
            let max_step_diff = ref_step
                .iter()
                .zip(kv_step.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(max_step_diff < 1e-4, "step diff={max_step_diff}");

            let mut uncheckpointed = Decoder::new(
                &loaded_config,
                1,
                16,
                DecoderOptions {
                    base: Some(&export_dir),
                    rank: 4,
                    alpha: Some(8.0),
                    targets: Some(&all_targets),
                    bf16: true,
                    flash: true,
                    nf4: true,
                    checkpoint_blocks: false,
                    backend: "native",
                    graph: false,
                    seed: 11,
                    lr: 5e-4,
                    wd: 0.0,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            let mut checkpointed = Decoder::new(
                &loaded_config,
                1,
                16,
                DecoderOptions {
                    base: Some(&export_dir),
                    rank: 4,
                    alpha: Some(8.0),
                    targets: Some(&all_targets),
                    bf16: true,
                    flash: true,
                    nf4: true,
                    checkpoint_blocks: true,
                    activation_storage: "bf16",
                    backend: "native",
                    graph: false,
                    seed: 11,
                    lr: 5e-4,
                    wd: 0.0,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            let loss_plain = uncheckpointed.run(&tokens, &targets, true).unwrap();
            let loss_ckpt = checkpointed.run(&tokens, &targets, true).unwrap();
            assert!((loss_plain - loss_ckpt).abs() < 1e-3, "loss mismatch: {loss_plain} vs {loss_ckpt}");
            let nf4_ref = checkpointed.logits_at(&buffer, prompt.len()).unwrap();
            let nf4_kv = {
                let mut full_prompt = prompt.clone();
                full_prompt.push(9);
                checkpointed.prefill(&full_prompt).unwrap()
            };
            let max_nf4_diff = nf4_ref
                .iter()
                .zip(nf4_kv.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(max_nf4_diff < 5e-2, "nf4 kv diff={max_nf4_diff}");
            let _ = reloaded.run(&tokens, &targets, false).unwrap();
            let _ = fs::remove_dir_all(&export_dir);
        }
    }

    #[test]
    fn decode_graph_and_quantize_lm_head_nf4_parity() {
        let model_config = parse_config(serde_json::json!({
            "model_type": "qwen2",
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "hidden_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 3,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64
        }))
        .unwrap();
        let export_dir =
            std::env::temp_dir().join(format!("swage-nf4-head-rs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&export_dir);
        let fp32 = Decoder::new(
            &model_config,
            1,
            32,
            DecoderOptions {
                graph: false,
                seed: 5,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        fp32.export(&export_dir, &model_config, "tiny-head-rs")
            .unwrap();
        let loaded_config = crate::config::read_config(&export_dir).unwrap();
        let targets = vec!["q_proj".to_string()];

        let bf16_engine = Decoder::new(
            &loaded_config,
            1,
            32,
            DecoderOptions {
                base: Some(&export_dir),
                rank: 1,
                alpha: Some(1.0),
                targets: Some(&targets),
                bf16: true,
                flash: true,
                nf4: true,
                checkpoint_blocks: true,
                activation_storage: "bf16",
                backend: "native",
                graph: false,
                seed: 9,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let quant_engine = Decoder::new(
            &loaded_config,
            1,
            32,
            DecoderOptions {
                base: Some(&export_dir),
                rank: 1,
                alpha: Some(1.0),
                targets: Some(&targets),
                bf16: true,
                flash: true,
                nf4: true,
                checkpoint_blocks: true,
                activation_storage: "bf16",
                backend: "native",
                graph: false,
                quantize_lm_head: true,
                seed: 9,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        // Untied GPU embeddings keep embed_tokens in BF16 (2 B/elem) and quantize lm_head (~0.53 B/elem).
        assert!(
            quant_engine.buffer_bytes["frozen16"] * 4
                < bf16_engine.buffer_bytes["frozen16"] * 3,
            "quant={} bf16={}",
            quant_engine.buffer_bytes["frozen16"],
            bf16_engine.buffer_bytes["frozen16"],
        );
        quant_engine.set_lora_enabled(false).unwrap();
        let prompt = vec![1i32, 2, 3, 4, 5, 6];
        let mut buffer = vec![0i32; 32];
        buffer[..prompt.len()].copy_from_slice(&prompt);
        let ref_prefill = quant_engine.logits_at(&buffer, prompt.len() - 1).unwrap();
        let kv_prefill = quant_engine.prefill(&prompt).unwrap();
        let prefill_diff = ref_prefill
            .iter()
            .zip(kv_prefill.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(prefill_diff < 5e-2, "prefill_diff={prefill_diff}");
        assert!(!quant_engine.decode_graph_active());
        for offset in 0..5 {
            let token_id = 7 + offset;
            buffer[prompt.len() + offset as usize] = token_id;
            let ref_step = quant_engine
                .logits_at(&buffer, prompt.len() + offset as usize)
                .unwrap();
            let kv_step = quant_engine.decode_step(token_id).unwrap();
            let step_diff = ref_step
                .iter()
                .zip(kv_step.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(step_diff < 5e-2, "step_diff={step_diff}");
        }
        assert!(quant_engine.decode_graph_active());
        let _ = fs::remove_dir_all(&export_dir);
    }

    #[test]
    fn verify_step_and_kv_truncate_gpu_parity() {
        let config = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 256,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 384,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 64,
        }))
        .unwrap();
        let targets = vec!["q_proj".to_string()];
        let engine = Decoder::new(
            &config,
            1,
            64,
            DecoderOptions {
                rank: 4,
                alpha: Some(1.0),
                targets: Some(&targets),
                bf16: true,
                flash: true,
                nf4: true,
                checkpoint_blocks: true,
                activation_storage: "bf16",
                backend: "native",
                graph: false,
                quantize_lm_head: true,
                seed: 23,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        engine.set_lora_enabled(false).unwrap();
        let prompt = vec![1i32, 4, 7, 9, 12, 15];
        let extra = vec![3i32, 8, 11, 14, 19, 21];
        engine.prefill(&prompt).unwrap();
        assert_eq!(engine.kv_len(), prompt.len());

        let mut sequential = Vec::with_capacity(extra.len() * config.vocab_size);
        for &token_id in &extra {
            sequential.extend(engine.decode_step(token_id).unwrap());
        }

        for verify_count in [2usize, 6usize] {
            engine.kv_truncate(prompt.len()).unwrap();
            assert_eq!(engine.kv_len(), prompt.len());
            let verified = engine.verify_step(&extra[..verify_count]).unwrap();
            assert_eq!(engine.kv_len(), prompt.len() + verify_count);
            for row in 0..verify_count {
                let start = row * config.vocab_size;
                let end = start + config.vocab_size;
                let max_diff = verified[start..end]
                    .iter()
                    .zip(sequential[start..end].iter())
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 2e-2, "verify_count={verify_count} row={row} max_diff={max_diff}");
                let verify_argmax = verified[start..end]
                    .iter()
                    .enumerate()
                    .max_by(|left, right| left.1.total_cmp(right.1))
                    .unwrap()
                    .0;
                let seq_argmax = sequential[start..end]
                    .iter()
                    .enumerate()
                    .max_by(|left, right| left.1.total_cmp(right.1))
                    .unwrap()
                    .0;
                assert_eq!(verify_argmax, seq_argmax);
            }
            engine.kv_truncate(prompt.len()).unwrap();
            let greedy_ids = engine.verify_step_greedy(&extra[..verify_count]).unwrap();
            assert_eq!(engine.kv_len(), prompt.len() + verify_count);
            for row in 0..verify_count {
                let start = row * config.vocab_size;
                let end = start + config.vocab_size;
                let verify_argmax = verified[start..end]
                    .iter()
                    .enumerate()
                    .max_by(|left, right| left.1.total_cmp(right.1))
                    .unwrap()
                    .0;
                assert_eq!(greedy_ids[row] as usize, verify_argmax);
            }
        }

        let rejected = vec![5i32, 6, 10, 20, 25];
        let replacement = vec![17i32, 18, 22];
        engine.kv_truncate(prompt.len()).unwrap();
        engine.verify_step(&rejected).unwrap();
        engine.kv_truncate(prompt.len() + 2).unwrap();
        assert_eq!(engine.kv_len(), prompt.len() + 2);
        let rollback_logits = engine.verify_step(&replacement).unwrap();

        let mut clean_prefix = prompt.clone();
        clean_prefix.extend_from_slice(&rejected[..2]);
        engine.prefill(&clean_prefix).unwrap();
        let mut clean_logits = Vec::with_capacity(replacement.len() * config.vocab_size);
        for &token_id in &replacement {
            clean_logits.extend(engine.decode_step(token_id).unwrap());
        }
        let rollback_diff = rollback_logits
            .iter()
            .zip(clean_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(rollback_diff < 2e-2, "rollback_diff={rollback_diff}");
    }

    #[test]
    fn marlin_repacked_training_matches_linear_nf4() {
        let config = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32
        }))
        .unwrap();
        let pid = std::process::id();
        let base_dir = std::env::temp_dir().join(format!("swage-marlin-train-{pid}"));
        let _ = fs::remove_dir_all(&base_dir);
        let exporter = Decoder::new(
            &config,
            1,
            16,
            DecoderOptions {
                seed: 23,
                graph: false,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        exporter.export(&base_dir, &config, "tiny-marlin-train").unwrap();
        let loaded_cfg = crate::config::read_config(&base_dir).unwrap();
        let targets = vec![
            "q_proj".to_string(),
            "k_proj".to_string(),
            "v_proj".to_string(),
            "o_proj".to_string(),
            "gate_proj".to_string(),
            "up_proj".to_string(),
            "down_proj".to_string(),
        ];
        let make_decoder = || {
            Decoder::new(
                &loaded_cfg,
                1,
                16,
                DecoderOptions {
                    base: Some(&base_dir),
                    rank: 2,
                    alpha: Some(4.0),
                    targets: Some(&targets),
                    bf16: true,
                    flash: true,
                    nf4: true,
                    checkpoint_blocks: true,
                    activation_storage: "bf16",
                    backend: "native",
                    graph: false,
                    seed: 29,
                    ..Default::default()
                },
                None,
            )
            .unwrap()
        };
        let mut linear = make_decoder();
        let mut marlin = make_decoder();
        // Trigger Marlin repacking via speculative verify_step
        let _ = marlin.prefill(&[1, 2, 3, 4]).unwrap();
        let _ = marlin.verify_step(&[5, 6, 7]).unwrap();

        let tokens: Vec<i32> = (0..16).map(|i| (i * 3 + 1) % 64).collect();
        let mut labels = vec![-100i32; 16];
        for i in 6..16 {
            labels[i] = (tokens[i] + 1) % 64;
        }
        let lp_lin = linear.token_logprobs(&tokens, &labels, true).unwrap();
        let lp_mar = marlin.token_logprobs(&tokens, &labels, true).unwrap();
        let max_lp_diff = lp_lin
            .iter()
            .zip(lp_mar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_lp_diff < 1e-3, "max_lp_diff={max_lp_diff}");

        let loss_lin = linear.run(&tokens, &labels, true).unwrap();
        let loss_mar = marlin.run(&tokens, &labels, true).unwrap();
        assert!(
            (loss_lin - loss_mar).abs() < 1e-3,
            "loss_lin={loss_lin} loss_mar={loss_mar}"
        );
        let w_lin = linear.read_trainable_slice(0, linear.trainable_count).unwrap();
        let w_mar = marlin.read_trainable_slice(0, marlin.trainable_count).unwrap();
        let max_w_diff = w_lin
            .iter()
            .zip(w_mar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_w_diff < 1e-3, "max_w_diff={max_w_diff}");
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn grpo_group_finite_diff_gradient_parity() {
        let config = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32
        }))
        .unwrap();
        let targets = vec!["q_proj".to_string(), "v_proj".to_string()];
        let mut engine = Decoder::new(
            &config,
            1,
            12,
            DecoderOptions {
                rank: 2,
                alpha: Some(4.0),
                targets: Some(&targets),
                bf16: false,
                flash: false,
                nf4: false,
                checkpoint_blocks: false,
                activation_storage: "gpu",
                backend: "native",
                graph: false,
                seed: 41,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        // Perturb trainable LoRA weights slightly away from 0 so both A and B gradients are nonzero.
        let count = engine.trainable_count;
        let init_w: Vec<f32> = (0..count)
            .map(|i| (((i * 37 + 13) % 97) as f32 / 97.0 - 0.5) * 0.08)
            .collect();
        engine.write_trainable_slice(0, &init_w).unwrap();

        let seq0_tok: Vec<i32> = (0..12).map(|i| (i * 5 + 2) % 64).collect();
        let mut seq0_lbl = vec![-100i32; 12];
        for i in 5..12 {
            seq0_lbl[i] = ((i * 7 + 3) % 64) as i32;
        }
        let seq1_tok: Vec<i32> = (0..12).map(|i| (i * 3 + 11) % 64).collect();
        let mut seq1_lbl = vec![-100i32; 12];
        for i in 6..12 {
            seq1_lbl[i] = ((i * 9 + 1) % 64) as i32;
        }
        let seqs = vec![(seq0_tok.clone(), seq0_lbl.clone()), (seq1_tok.clone(), seq1_lbl.clone())];
        let ref_lp = vec![
            engine.token_logprobs(&seq0_tok, &seq0_lbl, false).unwrap(),
            engine.token_logprobs(&seq1_tok, &seq1_lbl, false).unwrap(),
        ];
        // Slight offset on old_logprobs so ratio != 1.0 yet safely inside [0.8, 1.2].
        let old_lp: Vec<Vec<f32>> = ref_lp
            .iter()
            .map(|row| row.iter().map(|v| v - 0.01).collect())
            .collect();
        let advantages = vec![1.0f32, -1.0f32];
        let beta = 0.04f32;
        let clip_eps = 0.2f32;

        let mut grad = vec![0.0f32; count];
        let base_metrics = engine
            .grpo_group(
                &seqs,
                Some(&ref_lp),
                Some(&old_lp),
                &advantages,
                beta,
                clip_eps,
                Some(0.0),
                0.0,
                false,
                Some(&mut grad),
            )
            .unwrap();
        assert!(base_metrics.mean_kl > 0.0);
        assert_eq!(base_metrics.clip_fraction, 0.0);

        let eps = 1e-3f32;
        let mut probe_indices: Vec<usize> = grad
            .iter()
            .enumerate()
            .filter(|(_, g)| g.abs() > 1e-4)
            .take(6)
            .map(|(idx, _)| idx)
            .collect();
        if probe_indices.is_empty() {
            probe_indices = vec![0, count / 4, count / 2, count - 1];
        }
        for &idx in &probe_indices {
            let orig = init_w[idx];
            engine.write_trainable_slice(idx, &[orig + eps]).unwrap();
            let lp_plus = engine
                .grpo_group(
                    &seqs,
                    Some(&ref_lp),
                    Some(&old_lp),
                    &advantages,
                    beta,
                    clip_eps,
                    Some(0.0),
                    0.0,
                    false,
                    None,
                )
                .unwrap()
                .loss;
            engine.write_trainable_slice(idx, &[orig - eps]).unwrap();
            let lp_minus = engine
                .grpo_group(
                    &seqs,
                    Some(&ref_lp),
                    Some(&old_lp),
                    &advantages,
                    beta,
                    clip_eps,
                    Some(0.0),
                    0.0,
                    false,
                    None,
                )
                .unwrap()
                .loss;
            engine.write_trainable_slice(idx, &[orig]).unwrap();
            let fd = (lp_plus - lp_minus) / (2.0 * f64::from(eps));
            let ana = f64::from(grad[idx]);
            let abs_err = (ana - fd).abs();
            let denom = ana.abs().max(fd.abs()).max(1e-4);
            let rel_err = abs_err / denom;
            assert!(
                abs_err < 5e-4 || rel_err < 2e-2,
                "idx={idx} analytic={ana:.6} fd={fd:.6} abs_err={abs_err:.6} rel_err={rel_err:.6}"
            );
        }

        // Verify clipping activates when ratio is pushed far outside [1-clip_eps, 1+clip_eps].
        let far_old_lp: Vec<Vec<f32>> = ref_lp
            .iter()
            .map(|row| row.iter().map(|v| v - 2.0).collect())
            .collect();
        let clipped_metrics = engine
            .grpo_group(
                &seqs,
                Some(&ref_lp),
                Some(&far_old_lp),
                &[1.0f32, 1.0f32],
                beta,
                clip_eps,
                Some(0.0),
                0.0,
                false,
                None,
            )
            .unwrap();
        assert!(
            clipped_metrics.clip_fraction > 0.0,
            "expected positive clip_fraction, got {}",
            clipped_metrics.clip_fraction
        );
    }

    #[test]
    fn decoder_kv_snapshot_roundtrip_exact_parity() {
        let config = parse_config(serde_json::json!({
            "model_type": "qwen3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32
        }))
        .unwrap();
        let targets = vec!["q_proj".to_string(), "v_proj".to_string()];
        let engine = Decoder::new(
            &config,
            1,
            24,
            DecoderOptions {
                rank: 2,
                alpha: Some(4.0),
                targets: Some(&targets),
                bf16: false,
                flash: false,
                nf4: false,
                checkpoint_blocks: false,
                activation_storage: "gpu",
                backend: "native",
                graph: false,
                seed: 55,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let prompt_a = [1i32, 4, 7, 9, 12];
        let suffix_a = [15i32, 3];
        let prompt_b = [2i32, 6, 8, 10, 14, 18, 20];

        let _ = engine.prefill(&prompt_a).unwrap();
        let (snap_bytes, saved_len) = engine.kv_snapshot_save().unwrap();
        assert_eq!(saved_len, prompt_a.len());
        let expected_logits = engine.prefill_append(&suffix_a).unwrap();

        // Overwrite GPU KV cache with an unrelated sequence.
        let _ = engine.prefill(&prompt_b).unwrap();
        assert_eq!(engine.kv_len(), prompt_b.len());

        // Restore prompt A and verify identical logits after prefill_append.
        engine.kv_snapshot_restore(&snap_bytes, saved_len).unwrap();
        assert_eq!(engine.kv_len(), prompt_a.len());
        let restored_logits = engine.prefill_append(&suffix_a).unwrap();
        let max_diff = expected_logits
            .iter()
            .zip(restored_logits.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "decoder snapshot max_diff={max_diff}");
    }

    #[test]
    fn kv_cache_q8_0_parity_and_memory_decoder() {
        let config = parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 64,
        }))
        .unwrap();
        let prompt = [1i32, 5, 9, 13, 17, 21, 25, 29];
        let bf16_engine = Decoder::new(
            &config,
            1,
            48,
            DecoderOptions {
                bf16: true,
                flash: false,
                nf4: false,
                checkpoint_blocks: false,
                activation_storage: "gpu",
                backend: "native",
                graph: false,
                seed: 77,
                kv_cache_quant: "bf16",
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let q8_engine = Decoder::new(
            &config,
            1,
            48,
            DecoderOptions {
                bf16: true,
                flash: false,
                nf4: false,
                checkpoint_blocks: false,
                activation_storage: "gpu",
                backend: "native",
                graph: false,
                seed: 77,
                kv_cache_quant: "q8_0",
                ..Default::default()
            },
            None,
        )
        .unwrap();

        let ref_pre = bf16_engine.prefill(&prompt).unwrap();
        let q8_pre = q8_engine.prefill(&prompt).unwrap();
        let (bf16_snap, _) = bf16_engine.kv_snapshot_save().unwrap();
        let (q8_snap, saved_len) = q8_engine.kv_snapshot_save().unwrap();
        assert_eq!(saved_len, prompt.len());
        assert!(
            (q8_snap.len() as f64) < (bf16_snap.len() as f64) * 0.6,
            "expected q8_0 snapshot < 0.6x bf16 ({} vs {})",
            q8_snap.len(),
            bf16_snap.len()
        );
        let pre_diff = ref_pre
            .iter()
            .zip(&q8_pre)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(pre_diff < 0.15, "q8_0 prefill max_diff={pre_diff}");

        let mut current_token = 3i32;
        for step_index in 0..4 {
            let ref_logits = bf16_engine.decode_step(current_token).unwrap();
            let q8_logits = q8_engine.decode_step(current_token).unwrap();
            let step_diff = ref_logits
                .iter()
                .zip(&q8_logits)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(
                step_diff < 0.25,
                "q8_0 decode step {step_index} max_diff={step_diff}"
            );
            current_token = (current_token + 7) % 64;
        }

        // Snapshot restore round-trip on q8_0 must produce exact logits parity.
        let suffix = [11i32, 19];
        q8_engine.kv_snapshot_restore(&q8_snap, saved_len).unwrap();
        let first_restore = q8_engine.prefill_append(&suffix).unwrap();
        let _ = q8_engine.prefill(&[2i32, 4, 6, 8, 10]).unwrap();
        q8_engine.kv_snapshot_restore(&q8_snap, saved_len).unwrap();
        let second_restore = q8_engine.prefill_append(&suffix).unwrap();
        let restore_diff = first_restore
            .iter()
            .zip(&second_restore)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(restore_diff < 1e-5, "q8_0 restore diff={restore_diff}");
    }

    #[test]
    fn paged_kv_and_gpu_radix_sharing_parity() {
        let config = parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 192,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 64,
        }))
        .unwrap();
        let contiguous = Decoder::new(
            &config,
            1,
            64,
            DecoderOptions {
                bf16: true,
                flash: false,
                nf4: false,
                checkpoint_blocks: false,
                activation_storage: "gpu",
                backend: "native",
                graph: false,
                seed: 91,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let paged = Decoder::new(
            &config,
            1,
            64,
            DecoderOptions {
                bf16: true,
                flash: false,
                nf4: false,
                checkpoint_blocks: false,
                activation_storage: "gpu",
                backend: "native",
                graph: false,
                seed: 91,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        paged.paged_kv_init(16, 16).unwrap();

        let prompt: Vec<i32> = (0..24).map(|index| (index * 3 + 1) % 64).collect();
        // Deliberately non-sequential physical pages to verify indirection.
        let page_table_a = [7i32, 3i32, 11i32, 1i32];
        paged.paged_kv_set_table(&page_table_a, 0).unwrap();
        let ref_pre = contiguous.prefill(&prompt).unwrap();
        let paged_pre = paged.prefill(&prompt).unwrap();
        let pre_diff = ref_pre
            .iter()
            .zip(&paged_pre)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(pre_diff < 1e-4, "paged vs contiguous prefill diff={pre_diff}");

        for token in [5i32, 12, 19, 27] {
            let ref_dec = contiguous.decode_step(token).unwrap();
            let paged_dec = paged.decode_step(token).unwrap();
            let dec_diff = ref_dec
                .iter()
                .zip(&paged_dec)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(dec_diff < 1e-4, "paged vs contiguous decode diff={dec_diff}");
        }

        // Zero-copy prefix reuse: share physical page 7 (first 16 tokens), swap page 1 -> page 9.
        let suffix_b = [2i32, 8, 14, 20, 26, 32];
        let mut full_b = prompt[..16].to_vec();
        full_b.extend_from_slice(&suffix_b);
        let expected_b = contiguous.prefill(&full_b).unwrap();

        paged.paged_kv_set_table(&[7i32, 9i32, 12i32, 13i32], 16).unwrap();
        let reused_b = paged.prefill_append(&suffix_b).unwrap();
        let reuse_diff = expected_b
            .iter()
            .zip(&reused_b)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(reuse_diff < 1e-4, "paged zero-copy radix reuse diff={reuse_diff}");
    }

    #[test]
    fn chunked_cross_entropy_full_ft_and_adamw8bit_training() {
        let config = parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 32,
        }))
        .unwrap();
        let tokens: Vec<i32> = (0..16).map(|index| index % 32).collect();
        let targets: Vec<i32> = (1..17).map(|index| index % 32).collect();

        // Full fine-tune (rank == 0, FP32) exercises universal chunked linear cross-entropy.
        let mut full_ft = Decoder::new(
            &config,
            1,
            16,
            DecoderOptions {
                rank: 0,
                bf16: false,
                flash: false,
                nf4: false,
                lr: 5e-3,
                backend: "native",
                graph: false,
                seed: 101,
                optim_mode: "adamw",
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let first_full = full_ft.update(&[(tokens.clone(), targets.clone())], None, 1.0).unwrap();
        let mut last_full = first_full;
        for _ in 0..8 {
            last_full = full_ft.update(&[(tokens.clone(), targets.clone())], None, 1.0).unwrap();
        }
        assert!(first_full.is_finite() && last_full.is_finite());
        assert!(
            last_full < first_full,
            "full FT chunked CE loss did not drop: {first_full} -> {last_full}"
        );

        // 8-bit blockwise AdamW LoRA training must converge cleanly with finite loss.
        let mut lora_8bit = Decoder::new(
            &config,
            1,
            16,
            DecoderOptions {
                rank: 4,
                bf16: true,
                flash: false,
                nf4: false,
                lr: 5e-3,
                backend: "native",
                graph: false,
                seed: 101,
                optim_mode: "adamw8bit",
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let first_8bit = lora_8bit.update(&[(tokens.clone(), targets.clone())], None, 1.0).unwrap();
        let mut last_8bit = first_8bit;
        for _ in 0..8 {
            last_8bit = lora_8bit.update(&[(tokens.clone(), targets.clone())], None, 1.0).unwrap();
        }
        assert!(first_8bit.is_finite() && last_8bit.is_finite());
        assert!(
            last_8bit < first_8bit,
            "adamw8bit LoRA loss did not drop: {first_8bit} -> {last_8bit}"
        );
    }

    #[test]
    fn phase5_phi3_fused_split_gemma3_4norm_and_qat_convergence() {
        use safetensors::tensor::{serialize, TensorView};
        use safetensors::Dtype;
        use serde_json::json;

        let root = std::env::temp_dir().join(format!("swage_phase5_dense_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let phi_fused = root.join("phi_fused");
        let phi_unfused = root.join("phi_unfused");
        let gemma_dir = root.join("gemma3");
        fs::create_dir_all(&phi_fused).unwrap();
        fs::create_dir_all(&phi_unfused).unwrap();
        fs::create_dir_all(&gemma_dir).unwrap();

        let hidden = 64usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = hidden / heads;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let intermediate = 128usize;
        let vocab = 32usize;

        let make_vals = |len: usize, seed: f32, scale: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.173).sin()) * scale).collect()
        };
        let to_bytes = |values: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out
        };

        let embed = make_vals(vocab * hidden, 1.0, 0.08);
        let norm_one = vec![1.0f32; hidden];
        let q_w = make_vals(q_dim * hidden, 2.0, 0.05);
        let k_w = make_vals(kv_dim * hidden, 3.0, 0.05);
        let v_w = make_vals(kv_dim * hidden, 4.0, 0.05);
        let o_w = make_vals(hidden * q_dim, 5.0, 0.05);
        let gate_w = make_vals(intermediate * hidden, 6.0, 0.05);
        let up_w = make_vals(intermediate * hidden, 7.0, 0.05);
        let down_w = make_vals(hidden * intermediate, 8.0, 0.05);

        let mut qkv_fused = Vec::with_capacity((q_dim + 2 * kv_dim) * hidden);
        qkv_fused.extend_from_slice(&q_w);
        qkv_fused.extend_from_slice(&k_w);
        qkv_fused.extend_from_slice(&v_w);
        let mut gate_up_fused = Vec::with_capacity(2 * intermediate * hidden);
        gate_up_fused.extend_from_slice(&gate_w);
        gate_up_fused.extend_from_slice(&up_w);

        let write_model = |dir: &Path, cfg: &serde_json::Value, mut tensors: Vec<(String, Vec<usize>, Vec<u8>)>| {
            fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg).unwrap()).unwrap();
            tensors.sort_by(|left, right| left.0.cmp(&right.0));
            let views: Vec<(&str, TensorView<'_>)> = tensors
                .iter()
                .map(|(name, shape, data)| (name.as_str(), TensorView::new(Dtype::F32, shape.clone(), data).unwrap()))
                .collect();
            fs::write(dir.join("model.safetensors"), serialize(views, &None).unwrap()).unwrap();
        };

        let phi_cfg = json!({
            "model_type": "phi3",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "intermediate_size": intermediate,
            "num_hidden_layers": 1,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0,
            "rope_scaling": {
                "rope_type": "longrope",
                "factor": 2.0,
                "original_max_position_embeddings": 32,
                "short_factor": vec![1.0; head_dim / 2],
                "long_factor": vec![1.25; head_dim / 2]
            }
        });
        write_model(
            &phi_fused,
            &phi_cfg,
            vec![
                ("model.embed_tokens.weight".into(), vec![vocab, hidden], to_bytes(&embed)),
                ("model.norm.weight".into(), vec![hidden], to_bytes(&norm_one)),
                ("model.layers.0.input_layernorm.weight".into(), vec![hidden], to_bytes(&norm_one)),
                ("model.layers.0.post_attention_layernorm.weight".into(), vec![hidden], to_bytes(&norm_one)),
                ("model.layers.0.self_attn.qkv_proj.weight".into(), vec![q_dim + 2 * kv_dim, hidden], to_bytes(&qkv_fused)),
                ("model.layers.0.self_attn.o_proj.weight".into(), vec![hidden, q_dim], to_bytes(&o_w)),
                ("model.layers.0.mlp.gate_up_proj.weight".into(), vec![2 * intermediate, hidden], to_bytes(&gate_up_fused)),
                ("model.layers.0.mlp.down_proj.weight".into(), vec![hidden, intermediate], to_bytes(&down_w)),
            ],
        );
        write_model(
            &phi_unfused,
            &phi_cfg,
            vec![
                ("model.embed_tokens.weight".into(), vec![vocab, hidden], to_bytes(&embed)),
                ("model.norm.weight".into(), vec![hidden], to_bytes(&norm_one)),
                ("model.layers.0.input_layernorm.weight".into(), vec![hidden], to_bytes(&norm_one)),
                ("model.layers.0.post_attention_layernorm.weight".into(), vec![hidden], to_bytes(&norm_one)),
                ("model.layers.0.self_attn.q_proj.weight".into(), vec![q_dim, hidden], to_bytes(&q_w)),
                ("model.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, hidden], to_bytes(&k_w)),
                ("model.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, hidden], to_bytes(&v_w)),
                ("model.layers.0.self_attn.o_proj.weight".into(), vec![hidden, q_dim], to_bytes(&o_w)),
                ("model.layers.0.mlp.gate_proj.weight".into(), vec![intermediate, hidden], to_bytes(&gate_w)),
                ("model.layers.0.mlp.up_proj.weight".into(), vec![intermediate, hidden], to_bytes(&up_w)),
                ("model.layers.0.mlp.down_proj.weight".into(), vec![hidden, intermediate], to_bytes(&down_w)),
            ],
        );
        let parsed_phi = crate::config::parse_config(phi_cfg).unwrap();
        let dec_fused = Decoder::new(
            &parsed_phi, 1, 32,
            DecoderOptions { base: Some(&phi_fused), bf16: false, flash: false, nf4: false, graph: false, backend: "native", ..Default::default() },
            None,
        ).unwrap();
        let dec_unfused = Decoder::new(
            &parsed_phi, 1, 32,
            DecoderOptions { base: Some(&phi_unfused), bf16: false, flash: false, nf4: false, graph: false, backend: "native", ..Default::default() },
            None,
        ).unwrap();
        let logits_fused = dec_fused.prefill(&[1, 3, 5, 7]).unwrap();
        let logits_unfused = dec_unfused.prefill(&[1, 3, 5, 7]).unwrap();
        let phi_diff = logits_fused.iter().zip(&logits_unfused).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(phi_diff < 1e-5, "phi3 fused vs unfused diff={phi_diff}");

        // Gemma 3 / 4: GeGLU + 4-norm + rms_unit_offset + embed_scale + sliding window + partial RoPE.
        let gemma_cfg = json!({
            "model_type": "gemma3_text",
            "tie_word_embeddings": true,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32,
            "sliding_window": 4,
            "sliding_window_pattern": 2,
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "partial_rotary_factor": 0.5
        });
        let qk_one = vec![0.0f32; head_dim];
        let zero_norm = vec![0.0f32; hidden];
        let mut gemma_tensors = vec![
            ("model.embed_tokens.weight".into(), vec![vocab, hidden], to_bytes(&embed)),
            ("model.norm.weight".into(), vec![hidden], to_bytes(&zero_norm)),
        ];
        for layer in 0..2 {
            let prefix = format!("model.layers.{layer}");
            gemma_tensors.extend([
                (format!("{prefix}.input_layernorm.weight"), vec![hidden], to_bytes(&zero_norm)),
                (format!("{prefix}.post_attention_layernorm.weight"), vec![hidden], to_bytes(&zero_norm)),
                (format!("{prefix}.pre_feedforward_layernorm.weight"), vec![hidden], to_bytes(&zero_norm)),
                (format!("{prefix}.post_feedforward_layernorm.weight"), vec![hidden], to_bytes(&zero_norm)),
                (format!("{prefix}.self_attn.q_proj.weight"), vec![q_dim, hidden], to_bytes(&q_w)),
                (format!("{prefix}.self_attn.q_norm.weight"), vec![head_dim], to_bytes(&qk_one)),
                (format!("{prefix}.self_attn.k_proj.weight"), vec![kv_dim, hidden], to_bytes(&k_w)),
                (format!("{prefix}.self_attn.k_norm.weight"), vec![head_dim], to_bytes(&qk_one)),
                (format!("{prefix}.self_attn.v_proj.weight"), vec![kv_dim, hidden], to_bytes(&v_w)),
                (format!("{prefix}.self_attn.o_proj.weight"), vec![hidden, q_dim], to_bytes(&o_w)),
                (format!("{prefix}.mlp.gate_proj.weight"), vec![intermediate, hidden], to_bytes(&gate_w)),
                (format!("{prefix}.mlp.up_proj.weight"), vec![intermediate, hidden], to_bytes(&up_w)),
                (format!("{prefix}.mlp.down_proj.weight"), vec![hidden, intermediate], to_bytes(&down_w)),
            ]);
        }
        write_model(&gemma_dir, &gemma_cfg, gemma_tensors);
        let parsed_gemma = crate::config::parse_config(gemma_cfg).unwrap();
        let dec_gemma = Decoder::new(
            &parsed_gemma, 1, 32,
            DecoderOptions { base: Some(&gemma_dir), bf16: false, flash: false, nf4: false, graph: false, backend: "native", ..Default::default() },
            None,
        ).unwrap();
        let gemma_pre = dec_gemma.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
        let gemma_dec = dec_gemma.decode_step(7).unwrap();
        assert!(gemma_pre.iter().all(|v| v.is_finite()) && gemma_dec.iter().all(|v| v.is_finite()));

        // Verify hidden_state returns [count, hidden] finite values matching embeddings API.
        let hidden_out = dec_gemma.hidden_state(&[1, 2, 3]).unwrap();
        assert_eq!(hidden_out.len(), 3 * hidden);
        assert!(hidden_out.iter().all(|v| v.is_finite()));

        // QAT int4 (1) and fp8 (2) STE training must run cleanly and reduce loss.
        let tokens: Vec<i32> = (0..16).map(|i| (i * 3) % vocab as i32).collect();
        let targets: Vec<i32> = (0..16).map(|i| ((i + 1) * 3) % vocab as i32).collect();
        for qat_mode in [1i32, 2i32] {
            let mut trainer = Decoder::new(
                &parsed_phi, 1, 16,
                DecoderOptions { rank: 4, bf16: false, flash: false, nf4: false, lr: 5e-3, backend: "native", graph: false, seed: 77 + qat_mode as u64, ..Default::default() },
                None,
            ).unwrap();
            trainer.set_qat_mode(qat_mode).unwrap();
            let first = trainer.update(&[(tokens.clone(), targets.clone())], None, 1.0).unwrap();
            let mut last = first;
            for _ in 0..6 {
                last = trainer.update(&[(tokens.clone(), targets.clone())], None, 1.0).unwrap();
            }
            assert!(first.is_finite() && last.is_finite());
            assert!(last < first, "QAT mode={qat_mode} loss did not decrease: {first} -> {last}");
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn phase9_bidirectional_attention_depends_on_future_tokens() {
        let config = parse_config(serde_json::json!({
            "model_type": "llama",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 32,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }))
        .unwrap();
        let decoder = Decoder::new(
            &config,
            1,
            16,
            DecoderOptions {
                rank: 0,
                bf16: false,
                flash: false,
                nf4: false,
                backend: "native",
                graph: false,
                seed: 91,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        // Causal: changing tail token (index 3) must NOT alter token 0 hidden state.
        decoder.set_causal(true).unwrap();
        let causal_a = decoder.hidden_state(&[1, 2, 3, 4]).unwrap();
        let causal_b = decoder.hidden_state(&[1, 2, 3, 19]).unwrap();
        let causal_diff_t0 = causal_a[..64]
            .iter()
            .zip(&causal_b[..64])
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(causal_diff_t0 < 1e-5, "Causal token 0 drifted: {causal_diff_t0}");

        // Bidirectional: changing tail token MUST alter token 0 hidden state.
        decoder.set_causal(false).unwrap();
        let bidir_a = decoder.hidden_state(&[1, 2, 3, 4]).unwrap();
        let bidir_b = decoder.hidden_state(&[1, 2, 3, 19]).unwrap();
        let bidir_diff_t0 = bidir_a[..64]
            .iter()
            .zip(&bidir_b[..64])
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(bidir_diff_t0 > 1e-4, "Bidirectional token 0 did not attend to tail: {bidir_diff_t0}");
    }

    #[test]
    fn phase10_stage_split_loopback_matches_single_gpu_parity() {
        let config = parse_config(serde_json::json!({
            "model_type": "llama",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 32,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }))
        .unwrap();
        let decoder = Decoder::new(
            &config,
            1,
            16,
            DecoderOptions {
                rank: 0,
                bf16: false,
                flash: false,
                nf4: false,
                backend: "native",
                graph: false,
                seed: 101,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let prompt = [1, 5, 9, 12];
        let baseline = decoder.prefill(&prompt).unwrap();
        let (mid_hidden, _) = decoder
            .prefill_stage(Some(&prompt), None, prompt.len(), 0, 0, 1, true, false)
            .unwrap();
        let mid_vec = mid_hidden.unwrap();
        let (_, stage_logits) = decoder
            .prefill_stage(None, Some(&mid_vec), prompt.len(), 0, 1, 2, false, true)
            .unwrap();
        let split_out = stage_logits.unwrap();
        let max_diff = baseline
            .iter()
            .zip(split_out.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Stage-split parity drift: {max_diff}");
    }

    #[test]
    fn phase10_two_gpu_peer_copy_and_stage_split_parity() {
        let Ok(library) = NativeLib::load(None) else {
            return;
        };
        let devices = crate::multi_gpu::query_devices(&library).unwrap();
        if devices.len() < 2 {
            eprintln!(
                "[skip] phase10_two_gpu_peer_copy_and_stage_split_parity requires >=2 GPUs, found {}",
                devices.len()
            );
            return;
        }

        let src: Vec<f32> = (0..4096)
            .map(|index| ((index as f32) * 0.137).sin() * 3.5)
            .collect();
        let mut dst = vec![0.0f32; src.len()];
        let mut roundtrip = vec![0.0f32; src.len()];
        crate::multi_gpu::peer_copy_f32(&library, 1, &mut dst, 0, &src).unwrap();
        crate::multi_gpu::peer_copy_f32(&library, 0, &mut roundtrip, 1, &dst).unwrap();
        assert_eq!(roundtrip, src, "2-GPU peer_copy_f32 roundtrip mismatch");

        let config = parse_config(serde_json::json!({
            "model_type": "llama",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 64,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }))
        .unwrap();
        let opts = DecoderOptions {
            rank: 0,
            bf16: false,
            flash: false,
            nf4: false,
            backend: "native",
            graph: false,
            seed: 101,
            ..Default::default()
        };

        crate::multi_gpu::set_active_device(&library, 0).unwrap();
        let decoder0 = Decoder::new(&config, 1, 16, opts.clone(), None).unwrap();

        crate::multi_gpu::set_active_device(&library, 1).unwrap();
        let decoder1 = Decoder::new(&config, 1, 16, opts, None).unwrap();

        let prompt = [1, 5, 9, 12];
        crate::multi_gpu::set_active_device(&library, 0).unwrap();
        let baseline = decoder0.prefill(&prompt).unwrap();
        let (mid_hidden, _) = decoder0
            .prefill_stage(Some(&prompt), None, prompt.len(), 0, 0, 1, true, false)
            .unwrap();
        let mid_vec = mid_hidden.unwrap();

        let mut gpu1_input = vec![0.0f32; mid_vec.len()];
        crate::multi_gpu::peer_copy_f32(&library, 1, &mut gpu1_input, 0, &mid_vec).unwrap();

        crate::multi_gpu::set_active_device(&library, 1).unwrap();
        let (_, stage_logits) = decoder1
            .prefill_stage(None, Some(&gpu1_input), prompt.len(), 0, 1, 2, false, true)
            .unwrap();

        crate::multi_gpu::set_active_device(&library, 0).unwrap();
        let split_out = stage_logits.unwrap();
        let max_diff = baseline
            .iter()
            .zip(split_out.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "2-GPU stage-split parity drift: {max_diff}");
        eprintln!("[pass] 2-GPU peer_copy + stage-split parity max_diff={max_diff:.6e}");
    }
}
