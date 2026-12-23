//! Embedded local web UI assets and read-only training run scanner for `swage serve`.

use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

use serde_json::{json, Map, Value};

pub const INDEX_HTML: &str = include_str!("ui/index.html");
pub const APP_CSS: &str = include_str!("ui/app.css");
pub const APP_JS: &str = include_str!("ui/app.js");

fn has_run_artifact(dir: &Path) -> bool {
    dir.join("metrics.jsonl").is_file()
        || dir.join("metrics.json").is_file()
        || dir.join("summary.json").is_file()
}

fn dir_updated_ms(dir: &Path) -> u64 {
    let mut latest = 0u64;
    for name in ["metrics.jsonl", "metrics.json", "summary.json"] {
        if let Ok(meta) = fs::metadata(dir.join(name)) {
            if let Ok(modified) = meta.modified() {
                if let Ok(duration) = modified.duration_since(UNIX_EPOCH) {
                    latest = latest.max(duration.as_millis() as u64);
                }
            }
        }
    }
    latest
}

fn read_json_file(path: &Path) -> Option<Value> {
    let content = fs::read_to_string(path).ok()?;
    serde_json::from_str(&content).ok()
}

fn read_jsonl_rows(path: &Path) -> Vec<Value> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            if value.is_object() {
                rows.push(value);
            }
        }
    }
    rows
}

fn first_number(object: &Map<String, Value>, keys: &[&str]) -> Option<f64> {
    for key in keys {
        if let Some(number) = object.get(*key).and_then(Value::as_f64) {
            if number.is_finite() {
                return Some(number);
            }
        }
    }
    None
}

fn normalize_point(raw: &Value, index: usize) -> Option<Value> {
    let object = raw.as_object()?;
    let step = first_number(object, &["step", "global_step"]).unwrap_or((index + 1) as f64);
    let epoch = first_number(object, &["epoch"]);
    let train_loss = first_number(object, &["train_loss", "loss"]);
    let valid_loss = first_number(object, &["valid_loss", "eval_loss", "val_loss"]);
    let reward = first_number(object, &["valid_reward", "mean_reward", "reward"]);
    let pass_rate = first_number(object, &["valid_pass_rate", "pass_rate"]);
    let kl = first_number(object, &["mean_kl", "kl"]);
    let tok_s = first_number(object, &["tokens_per_second", "rollout_tok_s", "tok_s"]);
    let vram_gb = first_number(object, &["peak_vram_gb", "vram_gb"]);
    let accept = first_number(object, &["expected_accept", "accept"]);
    let skipped = object.get("skipped").and_then(Value::as_bool).unwrap_or(false);
    let has_any = train_loss.is_some()
        || valid_loss.is_some()
        || reward.is_some()
        || pass_rate.is_some()
        || kl.is_some()
        || tok_s.is_some()
        || vram_gb.is_some()
        || accept.is_some();
    if !has_any {
        return None;
    }
    Some(json!({
        "step": step,
        "epoch": epoch,
        "train_loss": train_loss,
        "valid_loss": valid_loss,
        "reward": reward,
        "pass_rate": pass_rate,
        "kl": kl,
        "tok_s": tok_s,
        "vram_gb": vram_gb,
        "accept": accept,
        "skipped": skipped,
    }))
}

fn read_run_points(dir: &Path) -> (Vec<Value>, Option<String>) {
    let mut detected_kind: Option<String> = None;
    let jsonl_path = dir.join("metrics.jsonl");
    if jsonl_path.is_file() {
        let rows = read_jsonl_rows(&jsonl_path);
        let mut points = Vec::with_capacity(rows.len());
        for (idx, row) in rows.iter().enumerate() {
            if detected_kind.is_none() {
                detected_kind = row.get("kind").and_then(Value::as_str).map(String::from);
            }
            if let Some(point) = normalize_point(row, idx) {
                points.push(point);
            }
        }
        if !points.is_empty() {
            return (points, detected_kind);
        }
    }

    let json_path = dir.join("metrics.json");
    if let Some(value) = read_json_file(&json_path) {
        let raw_list = if let Some(array) = value.as_array() {
            array.as_slice()
        } else if let Some(history) = value.get("history").and_then(Value::as_array) {
            detected_kind = Some("draft".to_string());
            history.as_slice()
        } else {
            &[]
        };
        let mut points = Vec::with_capacity(raw_list.len());
        for (idx, row) in raw_list.iter().enumerate() {
            if let Some(point) = normalize_point(row, idx) {
                points.push(point);
            }
        }
        if !points.is_empty() {
            return (points, detected_kind);
        }
    }

    (Vec::new(), detected_kind)
}

fn infer_kind(detected: Option<String>, summary: Option<&Value>, points: &[Value]) -> String {
    if let Some(kind) = detected {
        return kind;
    }
    if let Some(obj) = summary.and_then(Value::as_object) {
        if obj.contains_key("mean_rollout_tok_s") || obj.contains_key("best_valid_reward") {
            return "grpo".to_string();
        }
        if obj.contains_key("expected_accept") || obj.contains_key("best_expected_accept") {
            return "draft".to_string();
        }
        let is_dpo = obj.get("dpo").and_then(Value::as_bool).unwrap_or(false);
        let model_type = obj.get("model_type").and_then(Value::as_str).unwrap_or("");
        if model_type == "qwen3_5" {
            return if is_dpo {
                "qwen35_dpo".to_string()
            } else {
                "qwen35_sft".to_string()
            };
        }
        if is_dpo {
            return "dpo".to_string();
        }
        if obj.contains_key("best_loss") || obj.contains_key("train_loss") {
            return "sft".to_string();
        }
    }
    if points.iter().any(|point| point.get("reward").and_then(Value::as_f64).is_some()) {
        return "grpo".to_string();
    }
    if points.iter().any(|point| point.get("accept").and_then(Value::as_f64).is_some()) {
        return "draft".to_string();
    }
    if points
        .iter()
        .any(|point| point.get("train_loss").and_then(Value::as_f64).is_some())
    {
        return "sft".to_string();
    }
    "unknown".to_string()
}

fn compact_summary(summary: Option<&Value>, points: &[Value]) -> Value {
    let mut out = Map::new();
    if let Some(obj) = summary.and_then(Value::as_object) {
        for key in [
            "model_type",
            "base",
            "rank",
            "alpha",
            "dpo",
            "pack",
            "nf4",
            "steps",
            "epochs",
            "optimizer_steps",
            "skipped_steps",
            "best_loss",
            "best_valid_loss",
            "train_loss",
            "best_valid_reward",
            "best_valid_pass_rate",
            "best_expected_accept",
            "mean_rollout_tok_s",
            "tokens_per_second",
            "seconds",
            "total_seconds",
            "peak_vram_gb",
        ] {
            if let Some(val) = obj.get(key) {
                if !val.is_null() {
                    out.insert(key.to_string(), val.clone());
                }
            }
        }
    }
    if !out.contains_key("steps") && !points.is_empty() {
        if let Some(last_step) = points.last().and_then(|point| point.get("step")) {
            out.insert("steps".to_string(), last_step.clone());
        }
    }
    Value::Object(out)
}

fn build_run_entry(dir: &Path, id: &str, name: &str) -> Value {
    let summary_val = read_json_file(&dir.join("summary.json")).or_else(|| {
        read_json_file(&dir.join("metrics.json")).filter(|value| value.is_object())
    });
    let (points, detected_kind) = read_run_points(dir);
    let kind = infer_kind(detected_kind, summary_val.as_ref(), &points);
    let updated_ms = dir_updated_ms(dir);
    json!({
        "id": id,
        "name": name,
        "kind": kind,
        "points_count": points.len(),
        "updated_ms": updated_ms,
        "summary": compact_summary(summary_val.as_ref(), &points),
    })
}

pub fn list_runs(runs_dir: Option<&Path>) -> Value {
    let Some(root) = runs_dir else {
        return json!({
            "enabled": false,
            "runs_dir": Value::Null,
            "runs": [],
        });
    };
    let root_display = root.to_string_lossy().to_string();
    let Ok(canonical_root) = fs::canonicalize(root) else {
        return json!({
            "enabled": true,
            "runs_dir": root_display,
            "runs": [],
        });
    };
    if !canonical_root.is_dir() {
        return json!({
            "enabled": true,
            "runs_dir": root_display,
            "runs": [],
        });
    }

    let mut runs = Vec::new();
    if has_run_artifact(&canonical_root) {
        let name = canonical_root
            .file_name()
            .and_then(|file_name| file_name.to_str())
            .unwrap_or("run");
        runs.push(build_run_entry(&canonical_root, ".", name));
    }
    if let Ok(entries) = fs::read_dir(&canonical_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() || !has_run_artifact(&path) {
                continue;
            }
            let Some(id) = entry.file_name().to_str().map(String::from) else {
                continue;
            };
            runs.push(build_run_entry(&path, &id, &id));
        }
    }
    runs.sort_by(|left, right| {
        let right_ts = right.get("updated_ms").and_then(Value::as_u64).unwrap_or(0);
        let left_ts = left.get("updated_ms").and_then(Value::as_u64).unwrap_or(0);
        right_ts.cmp(&left_ts).then_with(|| {
            let left_id = left.get("id").and_then(Value::as_str).unwrap_or("");
            let right_id = right.get("id").and_then(Value::as_str).unwrap_or("");
            left_id.cmp(right_id)
        })
    });
    json!({
        "enabled": true,
        "runs_dir": root_display,
        "runs": runs,
    })
}

fn is_safe_run_id(run_id: &str) -> bool {
    if run_id == "." {
        return true;
    }
    if run_id.is_empty() || run_id.len() > 160 {
        return false;
    }
    let lower = run_id.to_ascii_lowercase();
    if run_id.contains('/')
        || run_id.contains('\\')
        || run_id.contains("..")
        || run_id.contains('\0')
        || lower.contains("%2f")
        || lower.contains("%5c")
        || lower.contains("%2e")
    {
        return false;
    }
    true
}

pub fn load_run(
    runs_dir: Option<&Path>,
    run_id: &str,
) -> std::result::Result<Option<Value>, (u16, &'static str, String)> {
    let Some(root) = runs_dir else {
        return Ok(None);
    };
    if !is_safe_run_id(run_id) {
        return Err((
            400,
            "Bad Request",
            "Invalid run identifier".to_string(),
        ));
    }
    let Ok(canonical_root) = fs::canonicalize(root) else {
        return Ok(None);
    };
    let candidate = if run_id == "." {
        canonical_root.clone()
    } else {
        canonical_root.join(run_id)
    };
    let Ok(canonical_target) = fs::canonicalize(&candidate) else {
        return Ok(None);
    };
    if !canonical_target.starts_with(&canonical_root)
        || !canonical_target.is_dir()
        || !has_run_artifact(&canonical_target)
    {
        return Ok(None);
    }
    let name = if run_id == "." {
        canonical_root
            .file_name()
            .and_then(|file_name| file_name.to_str())
            .unwrap_or("run")
            .to_string()
    } else {
        run_id.to_string()
    };
    let raw_summary = read_json_file(&canonical_target.join("summary.json")).or_else(|| {
        read_json_file(&canonical_target.join("metrics.json")).filter(|value| value.is_object())
    });
    let (points, detected_kind) = read_run_points(&canonical_target);
    let kind = infer_kind(detected_kind, raw_summary.as_ref(), &points);
    let updated_ms = dir_updated_ms(&canonical_target);
    Ok(Some(json!({
        "id": run_id,
        "name": name,
        "kind": kind,
        "updated_ms": updated_ms,
        "summary": compact_summary(raw_summary.as_ref(), &points),
        "points": points,
        "raw_summary": raw_summary.unwrap_or(Value::Null),
    })))
}
