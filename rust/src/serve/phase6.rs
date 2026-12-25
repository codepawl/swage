//! Phase 6 serving helpers: disk-persisted prefix cache, multi-LoRA registry,
//! JIT multi-model router state, and embeddings/rerank math.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const DISK_CACHE_MAGIC: &[u8; 8] = b"SWAGEKV1";
const DISK_CACHE_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct DiskPrefixEntry {
    pub tokens: Vec<i32>,
    pub snapshot: Vec<u8>,
    pub kv_len: usize,
    pub aux_len: usize,
}

pub struct DiskPrefixCache {
    root_dir: PathBuf,
    max_bytes: u64,
    model_fingerprint: String,
    kv_quant: String,
}

impl DiskPrefixCache {
    pub fn open(
        root_dir: PathBuf,
        max_bytes: u64,
        model_id: &str,
        kv_quant: &str,
    ) -> Result<Self> {
        fs::create_dir_all(&root_dir).with_context(|| {
            format!("Failed to create prefix cache dir {}", root_dir.display())
        })?;
        let mut hasher = Sha256::new();
        hasher.update(model_id.as_bytes());
        let model_fingerprint = hex::encode(&hasher.finalize()[..16]);
        Ok(Self {
            root_dir,
            max_bytes,
            model_fingerprint,
            kv_quant: kv_quant.to_ascii_lowercase(),
        })
    }

    pub fn entry_path(&self, adapter_tag: &str, tokens: &[i32]) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(self.model_fingerprint.as_bytes());
        hasher.update(b"\0");
        hasher.update(adapter_tag.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.kv_quant.as_bytes());
        hasher.update(b"\0");
        for &token_id in tokens {
            hasher.update(token_id.to_le_bytes());
        }
        let digest = hex::encode(&hasher.finalize()[..16]);
        self.root_dir.join(format!("{digest}.swagekv"))
    }

    pub fn save(
        &self,
        adapter_tag: &str,
        tokens: &[i32],
        snapshot: &[u8],
        kv_len: usize,
        aux_len: usize,
    ) -> Result<PathBuf> {
        let final_path = self.entry_path(adapter_tag, tokens);
        let temp_path = final_path.with_extension("swagekv.tmp");
        let mut buffer = Vec::with_capacity(64 + tokens.len() * 4 + snapshot.len());
        buffer.extend_from_slice(DISK_CACHE_MAGIC);
        buffer.extend_from_slice(&DISK_CACHE_VERSION.to_le_bytes());
        let write_str = |target: &mut Vec<u8>, text: &str| {
            target.extend_from_slice(&(text.len() as u32).to_le_bytes());
            target.extend_from_slice(text.as_bytes());
        };
        write_str(&mut buffer, &self.model_fingerprint);
        write_str(&mut buffer, adapter_tag);
        write_str(&mut buffer, &self.kv_quant);
        buffer.extend_from_slice(&(kv_len as u64).to_le_bytes());
        buffer.extend_from_slice(&(aux_len as u64).to_le_bytes());
        buffer.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for &token_id in tokens {
            buffer.extend_from_slice(&token_id.to_le_bytes());
        }
        buffer.extend_from_slice(&(snapshot.len() as u64).to_le_bytes());
        buffer.extend_from_slice(snapshot);

        let mut file = File::create(&temp_path)?;
        file.write_all(&buffer)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp_path, &final_path)?;
        self.prune_to_budget()?;
        Ok(final_path)
    }

    fn parse_entry_file(
        &self,
        path: &Path,
        adapter_tag: &str,
    ) -> Result<Option<DiskPrefixEntry>> {
        let mut raw = Vec::new();
        File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 12 || &raw[0..8] != DISK_CACHE_MAGIC {
            return Ok(None);
        }
        let mut cursor = 8usize;
        let read_u32 = |data: &[u8], pos: &mut usize| -> Result<u32> {
            if *pos + 4 > data.len() {
                bail!("Truncated prefix cache header");
            }
            let out = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(out)
        };
        let read_u64 = |data: &[u8], pos: &mut usize| -> Result<u64> {
            if *pos + 8 > data.len() {
                bail!("Truncated prefix cache header");
            }
            let out = u64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Ok(out)
        };
        let read_str = |data: &[u8], pos: &mut usize| -> Result<String> {
            let len = read_u32(data, pos)? as usize;
            if *pos + len > data.len() {
                bail!("Truncated prefix cache string");
            }
            let out = std::str::from_utf8(&data[*pos..*pos + len])?.to_string();
            *pos += len;
            Ok(out)
        };
        let version = read_u32(&raw, &mut cursor)?;
        if version != DISK_CACHE_VERSION {
            return Ok(None);
        }
        let fingerprint = read_str(&raw, &mut cursor)?;
        let stored_adapter = read_str(&raw, &mut cursor)?;
        let stored_kv = read_str(&raw, &mut cursor)?;
        if fingerprint != self.model_fingerprint
            || stored_adapter != adapter_tag
            || stored_kv != self.kv_quant
        {
            return Ok(None);
        }
        let kv_len = read_u64(&raw, &mut cursor)? as usize;
        let aux_len = read_u64(&raw, &mut cursor)? as usize;
        let token_count = read_u64(&raw, &mut cursor)? as usize;
        if cursor + token_count * 4 + 8 > raw.len() {
            return Ok(None);
        }
        let mut stored_tokens = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            let token_id = i32::from_le_bytes(raw[cursor..cursor + 4].try_into().unwrap());
            stored_tokens.push(token_id);
            cursor += 4;
        }
        let snap_len = read_u64(&raw, &mut cursor)? as usize;
        if cursor + snap_len != raw.len() {
            return Ok(None);
        }
        let snapshot = raw[cursor..].to_vec();
        Ok(Some(DiskPrefixEntry {
            tokens: stored_tokens,
            snapshot,
            kv_len,
            aux_len,
        }))
    }

    pub fn load(&self, adapter_tag: &str, tokens: &[i32]) -> Result<Option<DiskPrefixEntry>> {
        let path = self.entry_path(adapter_tag, tokens);
        if !path.is_file() {
            return Ok(None);
        }
        let Some(entry) = self.parse_entry_file(&path, adapter_tag)? else {
            return Ok(None);
        };
        if entry.tokens != tokens {
            return Ok(None);
        }
        Ok(Some(entry))
    }

    /// Scans cached `.swagekv` files for the longest prefix matching `prompt_ids`.
    /// When `exact_only` is true, the entire cached token sequence must match strictly before the end.
    pub fn load_best_prefix(
        &self,
        adapter_tag: &str,
        prompt_ids: &[i32],
        exact_only: bool,
    ) -> Result<Option<(DiskPrefixEntry, usize)>> {
        if prompt_ids.len() < 2 || !self.root_dir.is_dir() {
            return Ok(None);
        }
        let mut best: Option<(DiskPrefixEntry, usize)> = None;
        for item in fs::read_dir(&self.root_dir)? {
            let entry_path = item?.path();
            if entry_path.extension().and_then(|ext| ext.to_str()) != Some("swagekv") {
                continue;
            }
            let Ok(Some(candidate)) = self.parse_entry_file(&entry_path, adapter_tag) else {
                continue;
            };
            let max_len = candidate.kv_len.min(candidate.tokens.len());
            if max_len == 0 {
                continue;
            }
            let common = candidate.tokens[..max_len]
                .iter()
                .zip(prompt_ids.iter())
                .take_while(|(left, right)| left == right)
                .count();
            if common == 0 || common >= prompt_ids.len() {
                continue;
            }
            if exact_only && (common != candidate.tokens.len() || common != candidate.kv_len) {
                continue;
            }
            if best.as_ref().is_none_or(|(_, best_len)| common > *best_len) {
                best = Some((candidate, common));
            }
        }
        Ok(best)
    }

    pub fn prune_to_budget(&self) -> Result<()> {
        if self.max_bytes == 0 {
            return Ok(());
        }
        let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total_bytes = 0u64;
        for item in fs::read_dir(&self.root_dir)? {
            let entry = item?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("swagekv") {
                continue;
            }
            let meta = entry.metadata()?;
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            total_bytes += meta.len();
            entries.push((path, meta.len(), modified));
        }
        if total_bytes <= self.max_bytes {
            return Ok(());
        }
        entries.sort_by_key(|item| item.2);
        for (path, len, _) in entries {
            if total_bytes <= self.max_bytes {
                break;
            }
            let _ = fs::remove_file(&path);
            total_bytes = total_bytes.saturating_sub(len);
        }
        Ok(())
    }
}

/// Registry of named LoRA adapters for dynamic per-request selection (`base:adapter` or `lora`).
#[derive(Debug, Clone, Default)]
pub struct MultiLoraRegistry {
    pub adapters: BTreeMap<String, PathBuf>,
}

impl MultiLoraRegistry {
    pub fn from_cli(specs: &[String], adapters_dir: Option<&Path>) -> Result<Self> {
        let mut adapters = BTreeMap::new();
        for spec in specs {
            let (name, path_str) = spec
                .split_once('=')
                .with_context(|| format!("Expected --adapter-spec name=path, got `{spec}`"))?;
            let trimmed = name.trim();
            if trimmed.is_empty() {
                bail!("Adapter name in `--adapter-spec` cannot be empty");
            }
            let path = PathBuf::from(path_str.trim());
            if !path.exists() {
                bail!("Adapter path does not exist: {}", path.display());
            }
            adapters.insert(trimmed.to_string(), path);
        }
        if let Some(root) = adapters_dir {
            if root.is_dir() {
                for item in fs::read_dir(root)? {
                    let entry = item?;
                    let candidate = entry.path();
                    if candidate.is_dir()
                        && (candidate.join("adapter_config.json").is_file()
                            || candidate.join("best/adapter_config.json").is_file())
                    {
                        if let Some(name) = candidate.file_name().and_then(|os_str| os_str.to_str()) {
                            adapters.entry(name.to_string()).or_insert(candidate);
                        }
                    }
                }
            }
        }
        Ok(Self { adapters })
    }

    /// Parses `"model": "base:my_lora"` or explicit `"lora": "my_lora"` field.
    pub fn resolve<'a>(&'a self, model_field: Option<&'a str>, lora_field: Option<&'a str>) -> Option<(&'a str, &'a Path)> {
        if let Some(name) = lora_field.filter(|value| !value.is_empty()) {
            return self.adapters.get(name).map(|path| (name, path.as_path()));
        }
        if let Some(model) = model_field {
            if let Some((_, suffix)) = model.split_once(':') {
                if !suffix.is_empty() {
                    return self.adapters.get(suffix).map(|path| (suffix, path.as_path()));
                }
            }
        }
        None
    }
}

/// Registry for JIT multi-model routing with `keep_alive` TTL eviction.
#[derive(Debug, Clone)]
pub struct ModelRouterState {
    pub models: BTreeMap<String, PathBuf>,
    pub active_model: Option<String>,
    pub keep_alive_secs: u64,
    pub last_used_epoch_s: u64,
}

impl ModelRouterState {
    pub fn scan_models_dir(models_dir: Option<&Path>, keep_alive_secs: u64) -> Result<Self> {
        let mut models = BTreeMap::new();
        if let Some(root) = models_dir {
            if root.is_dir() {
                for item in fs::read_dir(root)? {
                    let entry = item?;
                    let path = entry.path();
                    if path.is_dir() && path.join("config.json").is_file() {
                        if let Some(name) = path.file_name().and_then(|os_str| os_str.to_str()) {
                            models.insert(name.to_string(), path);
                        }
                    } else if path.is_file()
                        && path.extension().and_then(|ext| ext.to_str()) == Some("gguf")
                    {
                        if let Some(stem) = path.file_stem().and_then(|os_str| os_str.to_str()) {
                            models.insert(stem.to_string(), path);
                        }
                    }
                }
            }
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        Ok(Self {
            models,
            active_model: None,
            keep_alive_secs,
            last_used_epoch_s: now,
        })
    }

    pub fn touch(&mut self, model_name: &str, now_epoch_s: u64) {
        self.active_model = Some(model_name.to_string());
        self.last_used_epoch_s = now_epoch_s;
    }

    pub fn should_evict(&self, now_epoch_s: u64, override_ttl: Option<u64>) -> bool {
        let ttl = override_ttl.unwrap_or(self.keep_alive_secs);
        self.active_model.is_some()
            && ttl > 0
            && now_epoch_s.saturating_sub(self.last_used_epoch_s) >= ttl
    }

    pub fn models_json(&self) -> Value {
        let items: Vec<Value> = self
            .models
            .keys()
            .map(|name| {
                json!({
                    "id": name,
                    "object": "model",
                    "owned_by": "swage",
                    "loaded": self.active_model.as_deref() == Some(name.as_str()),
                })
            })
            .collect();
        json!({ "object": "list", "data": items })
    }
}

/// Mean-pools `[seq_len, hidden]` row-major hidden states and L2-normalizes the result.
pub fn mean_pool_and_l2_normalize(hidden: &[f32], seq_len: usize, hidden_dim: usize) -> Vec<f32> {
    if seq_len == 0 || hidden_dim == 0 {
        return Vec::new();
    }
    let mut pooled = vec![0.0f32; hidden_dim];
    for step in 0..seq_len {
        let row = &hidden[step * hidden_dim..(step + 1) * hidden_dim];
        for dim in 0..hidden_dim {
            pooled[dim] += row[dim];
        }
    }
    let inv_len = 1.0f32 / (seq_len as f32);
    let mut norm_sq = 0.0f32;
    for value in &mut pooled {
        *value *= inv_len;
        norm_sq += (*value) * (*value);
    }
    let inv_norm = if norm_sq > 0.0 {
        1.0f32 / norm_sq.sqrt()
    } else {
        1.0f32
    };
    for value in &mut pooled {
        *value *= inv_norm;
    }
    pooled
}

pub fn cosine_similarity(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut left_sq = 0.0f32;
    let mut right_sq = 0.0f32;
    for (&lhs, &rhs) in left.iter().zip(right.iter()) {
        dot += lhs * rhs;
        left_sq += lhs * lhs;
        right_sq += rhs * rhs;
    }
    let denom = (left_sq.sqrt() * right_sq.sqrt()).max(1e-12);
    dot / denom
}

pub fn rank_documents(query_vec: &[f32], doc_vecs: &[Vec<f32>], top_n: Option<usize>) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32)> = doc_vecs
        .iter()
        .enumerate()
        .map(|(index, doc_vec)| (index, cosine_similarity(query_vec, doc_vec)))
        .collect();
    scored.sort_by(|left, right| right.1.total_cmp(&left.1));
    if let Some(limit) = top_n {
        scored.truncate(limit);
    }
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_prefix_cache_roundtrip_and_fingerprint_isolation() -> Result<()> {
        let root = std::env::temp_dir().join(format!("swage_disk_kv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cache_a = DiskPrefixCache::open(root.clone(), 1024 * 1024, "model-a", "q8_0")?;
        let cache_b = DiskPrefixCache::open(root.clone(), 1024 * 1024, "model-b", "q8_0")?;
        let tokens = vec![1, 42, 99, 7];
        let snap = vec![9u8, 8, 7, 6, 5, 4];
        cache_a.save("base", &tokens, &snap, 4, 2)?;
        let loaded = cache_a.load("base", &tokens)?.unwrap();
        assert_eq!(loaded.tokens, tokens);
        assert_eq!(loaded.snapshot, snap);
        assert_eq!(loaded.kv_len, 4);
        assert_eq!(loaded.aux_len, 2);
        // Different adapter or model fingerprint must miss cleanly.
        assert!(cache_a.load("lora-x", &tokens)?.is_none());
        assert!(cache_b.load("base", &tokens)?.is_none());
        // Prefix scan matches arbitrary delta lengths (> 64 tokens).
        let mut long_prompt = tokens.clone();
        long_prompt.extend(100..220);
        let (exact_entry, exact_len) = cache_a
            .load_best_prefix("base", &long_prompt, true)?
            .unwrap();
        assert_eq!(exact_len, 4);
        assert_eq!(exact_entry.snapshot, snap);
        let mut diverging_prompt = vec![1, 42, 99, 999];
        diverging_prompt.extend(200..210);
        let (_, common_len) = cache_a
            .load_best_prefix("base", &diverging_prompt, false)?
            .unwrap();
        assert_eq!(common_len, 3);
        assert!(cache_a
            .load_best_prefix("base", &diverging_prompt, true)?
            .is_none());
        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn multi_lora_router_and_rerank_math() -> Result<()> {
        let root = std::env::temp_dir().join(format!("swage_p6_router_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let lora_dir = root.join("loras").join("coder");
        let model_dir = root.join("models").join("tiny");
        fs::create_dir_all(&lora_dir)?;
        fs::create_dir_all(&model_dir)?;
        fs::write(lora_dir.join("adapter_config.json"), "{}")?;
        fs::write(model_dir.join("config.json"), "{}")?;

        let registry = MultiLoraRegistry::from_cli(&[], Some(&root.join("loras")))?;
        assert!(registry.resolve(Some("tiny:coder"), None).is_some());
        assert!(registry.resolve(Some("tiny"), Some("coder")).is_some());
        assert!(registry.resolve(Some("tiny:missing"), None).is_none());

        let mut router = ModelRouterState::scan_models_dir(Some(&root.join("models")), 300)?;
        assert_eq!(router.models.len(), 1);
        router.touch("tiny", 100);
        assert!(!router.should_evict(350, None));
        assert!(router.should_evict(450, None));
        let listed = router.models_json();
        assert_eq!(listed["data"][0]["loaded"], json!(true));

        let pooled = mean_pool_and_l2_normalize(&[3.0, 0.0, 3.0, 0.0], 2, 2);
        assert!((pooled[0] - 1.0).abs() < 1e-5 && pooled[1].abs() < 1e-5);
        let ranked = rank_documents(&[1.0, 0.0], &[vec![0.0, 1.0], vec![0.9, 0.1]], Some(1));
        assert_eq!(ranked[0].0, 1);

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }
}
