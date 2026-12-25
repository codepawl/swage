//! Zero-NCCL multi-GPU helpers: CUDA device discovery, peer copy, layer-split
//! planning, and local multi-worker training launcher via in-process DiLoCo/DDP.

use std::ffi::CStr;
use std::path::Path;
use std::process::{Child, Command, Stdio};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::diloco::{start_coordinator_background, CoordinatorConfig};
use crate::ffi::NativeLib;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub id: i32,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub peer_access: Vec<i32>,
}

pub fn query_devices(library: &NativeLib) -> Result<Vec<DeviceInfo>> {
    let Some(count_fn) = library.swage_device_count else {
        return Ok(Vec::new());
    };
    let Some(info_fn) = library.swage_device_info else {
        return Ok(Vec::new());
    };
    let count = unsafe { count_fn() };
    if count <= 0 {
        return Ok(Vec::new());
    }
    let mut devices = Vec::with_capacity(count as usize);
    for device_id in 0..count {
        let mut buffer = vec![0u8; 1024];
        let error_ptr = unsafe { info_fn(device_id, buffer.as_mut_ptr() as *mut i8, buffer.len()) };
        if !error_ptr.is_null() {
            let message = unsafe { CStr::from_ptr(error_ptr) }.to_string_lossy();
            bail!("swage_device_info({device_id}) failed: {message}");
        }
        let cstr = unsafe { CStr::from_ptr(buffer.as_ptr() as *const i8) };
        let parsed: DeviceInfo = serde_json::from_str(&cstr.to_string_lossy())
            .with_context(|| format!("Invalid device info JSON for GPU {device_id}"))?;
        devices.push(parsed);
    }
    Ok(devices)
}

pub fn set_active_device(library: &NativeLib, device_id: i32) -> Result<()> {
    let func = library
        .swage_set_device
        .context("Rebuild the native library for --device selection (swage_set_device)")?;
    let status = unsafe { func(device_id) };
    if status != 0 {
        bail!("Failed to select CUDA device {device_id}");
    }
    Ok(())
}

pub fn peer_copy_f32(
    library: &NativeLib,
    dst_device: i32,
    dst: &mut [f32],
    src_device: i32,
    src: &[f32],
) -> Result<()> {
    if dst.len() != src.len() {
        bail!(
            "peer_copy_f32 length mismatch: dst={} vs src={}",
            dst.len(),
            src.len()
        );
    }
    let func = library
        .swage_peer_copy
        .context("Rebuild the native library for swage_peer_copy")?;
    let error_ptr = unsafe {
        func(
            dst_device,
            dst.as_mut_ptr(),
            src_device,
            src.as_ptr(),
            std::mem::size_of_val(src),
        )
    };
    if !error_ptr.is_null() {
        let message = unsafe { CStr::from_ptr(error_ptr) }.to_string_lossy();
        bail!("swage_peer_copy({src_device} -> {dst_device}) failed: {message}");
    }
    Ok(())
}

pub fn parse_device_list(raw: &str) -> Result<Vec<i32>> {
    let mut devices = Vec::new();
    for item in raw.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let device_id: i32 = trimmed
            .parse()
            .with_context(|| format!("Invalid GPU id `{trimmed}` in --devices"))?;
        if device_id < 0 {
            bail!("GPU id must be non-negative, got {device_id}");
        }
        devices.push(device_id);
    }
    if devices.is_empty() {
        bail!("--devices requires at least one GPU id");
    }
    Ok(devices)
}

pub fn parse_tensor_split(raw: &str) -> Result<Vec<f64>> {
    let mut ratios = Vec::new();
    for item in raw.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ratio: f64 = trimmed
            .parse()
            .with_context(|| format!("Invalid ratio `{trimmed}` in --tensor-split"))?;
        if !ratio.is_finite() || ratio <= 0.0 {
            bail!("--tensor-split ratios must be positive finite numbers, got {ratio}");
        }
        ratios.push(ratio);
    }
    if ratios.is_empty() {
        bail!("--tensor-split requires at least one positive ratio");
    }
    Ok(ratios)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageAssignment {
    pub device_id: i32,
    pub layer_start: usize,
    pub layer_end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LayerSplitPlan {
    pub num_layers: usize,
    pub stages: Vec<StageAssignment>,
}

impl LayerSplitPlan {
    /// Partitions `[0..num_layers)` across `devices` proportionally to `tensor_split`
    /// (or free VRAM when `tensor_split` is omitted).
    pub fn compute(
        num_layers: usize,
        devices: &[i32],
        free_vram_bytes: &[u64],
        tensor_split: Option<&[f64]>,
    ) -> Result<Self> {
        if devices.is_empty() {
            bail!("LayerSplitPlan requires at least one device");
        }
        if num_layers == 0 {
            bail!("LayerSplitPlan requires num_layers > 0");
        }
        let weights: Vec<f64> = if let Some(explicit) = tensor_split {
            if explicit.len() != devices.len() {
                bail!(
                    "--tensor-split length ({}) must match --devices length ({})",
                    explicit.len(),
                    devices.len()
                );
            }
            explicit.to_vec()
        } else if free_vram_bytes.len() == devices.len() && free_vram_bytes.iter().all(|&bytes| bytes > 0) {
            free_vram_bytes.iter().map(|&bytes| bytes as f64).collect()
        } else {
            vec![1.0; devices.len()]
        };

        let total_weight: f64 = weights.iter().sum();
        if total_weight <= 0.0 || !total_weight.is_finite() {
            bail!("Invalid device split weights");
        }

        let mut stages = Vec::with_capacity(devices.len());
        let mut cursor = 0usize;
        let mut cumulative_weight = 0.0f64;
        for (stage_index, (&device_id, &weight)) in devices.iter().zip(weights.iter()).enumerate() {
            cumulative_weight += weight;
            let remaining_stages = devices.len() - stage_index - 1;
            let target_end = if stage_index + 1 == devices.len() {
                num_layers
            } else {
                let proportional = ((num_layers as f64) * (cumulative_weight / total_weight)).round() as usize;
                let min_end = cursor + usize::from(num_layers >= devices.len());
                let max_end = num_layers.saturating_sub(remaining_stages.min(num_layers));
                proportional.clamp(min_end.min(num_layers), max_end.max(min_end.min(num_layers)))
            };
            stages.push(StageAssignment {
                device_id,
                layer_start: cursor,
                layer_end: target_end,
            });
            cursor = target_end;
        }
        Ok(Self { num_layers, stages })
    }
}

/// Spawns an in-process localhost DiLoCo/DDP coordinator and `devices.len()` child workers
/// running `swage train --device <id> --shard-index <i> --shard-count <N>`.
pub fn run_multi_gpu_train_launcher(
    exe_path: &Path,
    base_args: &[String],
    devices: &[i32],
    sync_mode: &str,
) -> Result<()> {
    if devices.len() < 2 {
        bail!("Multi-GPU launcher requires at least 2 device ids");
    }
    let is_exact_ddp = match sync_mode.trim().to_ascii_lowercase().as_str() {
        "exact-ddp" | "ddp" => true,
        "diloco" => false,
        other => bail!("Unsupported --sync-mode `{other}` (expected diloco or exact-ddp)"),
    };
    let worker_count = devices.len();
    let coordinator = start_coordinator_background(
        "127.0.0.1:0",
        CoordinatorConfig {
            expected_workers: worker_count,
            fragments: 1,
            outer_lr: 1.0,
            outer_momentum: 0.0,
            quorum: worker_count,
            staleness_decay: 0.0,
            token: None,
            quiet: false,
        },
    )?;
    let coordinator_url = coordinator.url();
    eprintln!(
        "[multi-gpu] Started local {sync_mode} coordinator at {coordinator_url} for {worker_count} worker(s): {devices:?}"
    );

    let mut children: Vec<Child> = Vec::with_capacity(worker_count);
    for (shard_index, &device_id) in devices.iter().enumerate() {
        let mut command = Command::new(exe_path);
        command.args(base_args);
        command.args([
            "--device",
            &device_id.to_string(),
            "--shard-index",
            &shard_index.to_string(),
            "--shard-count",
            &worker_count.to_string(),
            "--diloco",
            &coordinator_url,
            "--diloco-fragments",
            "1",
        ]);
        if is_exact_ddp {
            command.args([
                "--diloco-sync-every",
                "1",
                "--diloco-alpha",
                "1.0",
                "--diloco-no-overlap",
            ]);
        }
        command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
        let child = command
            .spawn()
            .with_context(|| format!("Failed to spawn worker {shard_index} on GPU {device_id}"))?;
        children.push(child);
    }

    let mut first_error: Option<anyhow::Error> = None;
    for (shard_index, child) in children.iter_mut().enumerate() {
        match child.wait() {
            Ok(status) if status.success() => {}
            Ok(status) => {
                if first_error.is_none() {
                    first_error = Some(anyhow::anyhow!(
                        "Multi-GPU worker {shard_index} exited with {status}"
                    ));
                }
            }
            Err(error) => {
                if first_error.is_none() {
                    first_error = Some(anyhow::anyhow!(
                        "Failed waiting on multi-GPU worker {shard_index}: {error}"
                    ));
                }
            }
        }
    }
    coordinator.shutdown();
    if let Some(error) = first_error {
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase10_layer_split_plan_balanced_unbalanced_and_4gpu() {
        let even = LayerSplitPlan::compute(32, &[0, 1], &[12, 12], None).unwrap();
        assert_eq!(even.stages[0].layer_start, 0);
        assert_eq!(even.stages[0].layer_end, 16);
        assert_eq!(even.stages[1].layer_start, 16);
        assert_eq!(even.stages[1].layer_end, 32);

        let skewed = LayerSplitPlan::compute(36, &[0, 1], &[12_000, 24_000], None).unwrap();
        assert_eq!(skewed.stages[0].layer_end, 12);
        assert_eq!(skewed.stages[1].layer_end, 36);

        let four = LayerSplitPlan::compute(40, &[0, 1, 2, 3], &[], Some(&[1.0, 1.0, 1.0, 1.0])).unwrap();
        assert_eq!(four.stages.len(), 4);
        assert_eq!(four.stages[0].layer_end, 10);
        assert_eq!(four.stages[3].layer_end, 40);
    }

    #[test]
    fn phase10_device_discovery_and_peer_copy_loopback() {
        let Ok(library) = NativeLib::load(None) else {
            return;
        };
        let devices = query_devices(&library).unwrap();
        assert!(!devices.is_empty(), "Expected at least 1 CUDA device");
        assert_eq!(devices[0].id, 0);
        assert!(devices[0].total_bytes > 0);
        set_active_device(&library, 0).unwrap();

        let source = vec![1.0f32, -2.5, 3.25, 4.75];
        let mut destination = vec![0.0f32; 4];
        peer_copy_f32(&library, 0, &mut destination, 0, &source).unwrap();
        assert_eq!(destination, source);
    }
}
