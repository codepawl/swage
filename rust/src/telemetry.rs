//! Native zero-Python TensorBoard TFRecord and W&B telemetry exporters.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde_json::{json, Value};

/// Standard Castagnoli CRC-32C used by TensorFlow / TensorBoard TFRecord framing.
fn crc32c(bytes: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

#[inline]
fn mask_crc32c(crc: u32) -> u32 {
    ((crc >> 15) | (crc << 17)).wrapping_add(0xA282_EAD8)
}

fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn encode_length_delimited(field_number: u32, payload: &[u8], out: &mut Vec<u8>) {
    encode_varint(((field_number as u64) << 3) | 2, out);
    encode_varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

/// Encodes a TensorFlow `Event` protobuf containing scalar `Summary.Value` metrics.
pub fn encode_tb_scalar_event(wall_time: f64, step: u64, metrics: &[(&str, f32)]) -> Vec<u8> {
    let mut summary = Vec::new();
    for &(tag, scalar_value) in metrics {
        let mut value_msg = Vec::new();
        encode_length_delimited(1, tag.as_bytes(), &mut value_msg);
        // field 2 (simple_value), wire type 5 (fixed32 float)
        value_msg.push((2u8 << 3) | 5);
        value_msg.extend_from_slice(&scalar_value.to_le_bytes());
        encode_length_delimited(1, &value_msg, &mut summary);
    }

    let mut event = Vec::new();
    // field 1 (wall_time), wire type 1 (fixed64 double)
    event.push((1u8 << 3) | 1);
    event.extend_from_slice(&wall_time.to_le_bytes());
    // field 2 (step), wire type 0 (varint)
    event.push((2u8 << 3) | 0);
    encode_varint(step, &mut event);
    // field 5 (summary), wire type 2 (length-delimited)
    encode_length_delimited(5, &summary, &mut event);
    event
}

/// Wraps a protobuf payload in TensorFlow's CRC32C-framed TFRecord format.
pub fn frame_tfrecord(payload: &[u8]) -> Vec<u8> {
    let length_bytes = (payload.len() as u64).to_le_bytes();
    let length_crc = mask_crc32c(crc32c(&length_bytes)).to_le_bytes();
    let data_crc = mask_crc32c(crc32c(payload)).to_le_bytes();
    let mut record = Vec::with_capacity(12 + payload.len() + 4);
    record.extend_from_slice(&length_bytes);
    record.extend_from_slice(&length_crc);
    record.extend_from_slice(payload);
    record.extend_from_slice(&data_crc);
    record
}

pub struct TelemetryLogger {
    tb_file: Option<File>,
    wandb_history_path: Option<PathBuf>,
    wandb_summary_path: Option<PathBuf>,
    wandb_project: Option<String>,
    wandb_run: Option<String>,
    wandb_api_key: Option<String>,
    last_summary: serde_json::Map<String, Value>,
}

impl TelemetryLogger {
    pub fn open(
        tensorboard_dir: Option<&Path>,
        wandb_project: Option<&str>,
        wandb_run: Option<&str>,
        fallback_output_dir: &Path,
    ) -> Result<Self> {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        let tb_file = if let Some(tb_dir) = tensorboard_dir {
            fs::create_dir_all(tb_dir)?;
            let path = tb_dir.join(format!("events.out.tfevents.{now_secs}.swage"));
            let mut file = File::create(&path)
                .with_context(|| format!("Failed to create TensorBoard event file {}", path.display()))?;
            let mut init_event = Vec::new();
            init_event.push((1u8 << 3) | 1);
            init_event.extend_from_slice(&(now_secs as f64).to_le_bytes());
            encode_length_delimited(3, b"brain.Event:2", &mut init_event);
            file.write_all(&frame_tfrecord(&init_event))?;
            Some(file)
        } else {
            None
        };

        let (wandb_history_path, wandb_summary_path, wandb_project_owned, wandb_run_owned, wandb_api_key) =
            if let Some(project) = wandb_project {
                let run_name = wandb_run
                    .map(String::from)
                    .unwrap_or_else(|| format!("swage-{now_secs}"));
                let run_dir = fallback_output_dir.join("wandb").join(&run_name);
                fs::create_dir_all(&run_dir)?;
                let api_key = std::env::var("WANDB_API_KEY").ok().filter(|key| !key.is_empty());
                (
                    Some(run_dir.join("wandb-history.jsonl")),
                    Some(run_dir.join("wandb-summary.json")),
                    Some(project.to_string()),
                    Some(run_name),
                    api_key,
                )
            } else {
                (None, None, None, None, None)
            };

        Ok(Self {
            tb_file,
            wandb_history_path,
            wandb_summary_path,
            wandb_project: wandb_project_owned,
            wandb_run: wandb_run_owned,
            wandb_api_key,
            last_summary: serde_json::Map::new(),
        })
    }

    pub fn is_active(&self) -> bool {
        self.tb_file.is_some() || self.wandb_history_path.is_some()
    }

    pub fn log_scalars(&mut self, step: u64, metrics: &[(&str, f64)]) -> Result<()> {
        if !self.is_active() || metrics.is_empty() {
            return Ok(());
        }
        let wall_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs_f64())
            .unwrap_or(0.0);
        if let Some(ref mut file) = self.tb_file {
            let f32_metrics: Vec<(&str, f32)> = metrics
                .iter()
                .map(|&(tag, metric_value)| (tag, metric_value as f32))
                .collect();
            let event = encode_tb_scalar_event(wall_time, step, &f32_metrics);
            file.write_all(&frame_tfrecord(&event))?;
            file.flush()?;
        }
        if let Some(ref history_path) = self.wandb_history_path {
            let mut row = serde_json::Map::new();
            row.insert("_step".to_string(), json!(step));
            row.insert("_timestamp".to_string(), json!(wall_time));
            for &(tag, metric_value) in metrics {
                row.insert(tag.to_string(), json!(metric_value));
                self.last_summary.insert(tag.to_string(), json!(metric_value));
            }
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(history_path)?;
            writeln!(file, "{}", Value::Object(row.clone()))?;
            if let Some(ref summary_path) = self.wandb_summary_path {
                fs::write(
                    summary_path,
                    serde_json::to_string_pretty(&Value::Object(self.last_summary.clone()))?,
                )?;
            }
            if let (Some(api_key), Some(project), Some(run_name)) =
                (&self.wandb_api_key, &self.wandb_project, &self.wandb_run)
            {
                let endpoint = std::env::var("WANDB_BASE_URL")
                    .unwrap_or_else(|_| "https://api.wandb.ai".to_string());
                let payload = json!({
                    "project": project,
                    "run": run_name,
                    "step": step,
                    "metrics": row,
                });
                let _ = ureq::post(&format!("{}/graphql", endpoint.trim_end_matches('/')))
                    .set("Authorization", &format!("Bearer {api_key}"))
                    .set("Content-Type", "application/json")
                    .timeout(std::time::Duration::from_secs(2))
                    .send_json(payload);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tfrecord_crc32c_and_event_protobuf_framing_are_valid() {
        // Known Castagnoli CRC-32C check value for "123456789".
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);

        let payload = encode_tb_scalar_event(1700000000.0, 7, &[("train/loss", 1.25), ("lr", 1e-4)]);
        let record = frame_tfrecord(&payload);
        assert_eq!(record.len(), 12 + payload.len() + 4);
        let decoded_len = u64::from_le_bytes(record[0..8].try_into().unwrap()) as usize;
        assert_eq!(decoded_len, payload.len());
        let expected_len_crc = mask_crc32c(crc32c(&record[0..8]));
        let stored_len_crc = u32::from_le_bytes(record[8..12].try_into().unwrap());
        assert_eq!(stored_len_crc, expected_len_crc);
        let expected_data_crc = mask_crc32c(crc32c(&record[12..12 + payload.len()]));
        let stored_data_crc = u32::from_le_bytes(record[12 + payload.len()..].try_into().unwrap());
        assert_eq!(stored_data_crc, expected_data_crc);
        assert!(payload.windows(10).any(|window| window == b"train/loss"));

        let temp_root = std::env::temp_dir().join(format!("swage_telemetry_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_root);
        let mut logger = TelemetryLogger::open(
            Some(&temp_root.join("tb")),
            Some("test-proj"),
            Some("run-1"),
            &temp_root,
        )
        .unwrap();
        logger.log_scalars(1, &[("loss", 2.0)]).unwrap();
        logger.log_scalars(2, &[("loss", 1.5)]).unwrap();
        let history = fs::read_to_string(temp_root.join("wandb/run-1/wandb-history.jsonl")).unwrap();
        assert_eq!(history.lines().count(), 2);
        let summary: Value = serde_json::from_str(
            &fs::read_to_string(temp_root.join("wandb/run-1/wandb-summary.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(summary["loss"], json!(1.5));
        let _ = fs::remove_dir_all(&temp_root);
    }
}
