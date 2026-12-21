//! Content hashing, packed NF4 cache, and local CUDA tuning hint cache.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const PACKED_MAGIC: &[u8] = b"SWAGE-NF4-64-v2\0";
const STRIPE_BYTES: usize = 64 << 20;

pub fn weight_files(base: &Path) -> Result<(Vec<PathBuf>, Option<BTreeMap<String, String>>)> {
    let base = fs::canonicalize(base)
        .with_context(|| format!("Model directory not found: {}", base.display()))?;
    let index = base.join("model.safetensors.index.json");
    if !index.is_file() {
        return Ok((vec![base.join("model.safetensors")], None));
    }
    let payload: Value = serde_json::from_str(&fs::read_to_string(&index)?)?;
    let map_obj = payload
        .get("weight_map")
        .and_then(Value::as_object)
        .context("Missing weight_map in index")?;
    let mut mapping = BTreeMap::new();
    let mut shard_names = BTreeSet::new();
    for (tensor, shard_val) in map_obj {
        let name = shard_val
            .as_str()
            .context("Invalid shard name in weight_map")?;
        let candidate = base.join(name);
        if candidate.file_name().and_then(|part| part.to_str()) != Some(name)
            || !name.ends_with(".safetensors")
            || name.contains([':', '\\', '/'])
        {
            bail!("Invalid local safetensors shard path");
        }
        shard_names.insert(name.to_string());
        mapping.insert(tensor.clone(), name.to_string());
    }
    let paths = shard_names
        .into_iter()
        .map(|name| base.join(name))
        .collect();
    Ok((paths, Some(mapping)))
}

pub fn fingerprint(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub fn fingerprints(paths: &[PathBuf]) -> Result<Vec<String>> {
    if paths.len() < 2 {
        return paths.iter().map(|path| fingerprint(path)).collect();
    }
    paths.par_iter().map(|path| fingerprint(path)).collect()
}

fn file_identity(path: &Path) -> Result<(u64, u128)> {
    let meta = fs::metadata(path)?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    Ok((meta.len(), mtime_ns))
}

pub struct WeightSource {
    pub base: PathBuf,
    pub shards: Vec<PathBuf>,
    pub mapping: Option<BTreeMap<String, String>>,
    pub paths: Vec<PathBuf>,
    pub state: Vec<(u64, u128)>,
    pub hashes: Vec<String>,
    pub digest: String,
}

impl WeightSource {
    pub fn open(base: &Path) -> Result<Self> {
        let canonical = fs::canonicalize(base)?;
        let (shards, mapping) = weight_files(&canonical)?;
        let mut paths = vec![
            canonical.join("config.json"),
            canonical.join("tokenizer.json"),
        ];
        if mapping.is_some() {
            paths.push(canonical.join("model.safetensors.index.json"));
        }
        paths.extend(shards.iter().cloned());
        let state: Vec<(u64, u128)> = paths
            .iter()
            .map(|path| file_identity(path))
            .collect::<Result<_>>()?;
        let hashes = fingerprints(&paths)?;
        let mut manifest = BTreeMap::new();
        for (path, digest) in paths.iter().zip(hashes.iter()) {
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            manifest.insert(name, digest.clone());
        }
        let manifest_json = serde_json::to_string(&manifest)?;
        let digest = hex::encode(Sha256::digest(manifest_json.as_bytes()));
        let source = Self {
            base: canonical.clone(),
            shards,
            mapping,
            paths,
            state,
            hashes,
            digest,
        };
        source.verify(&canonical)?;
        Ok(source)
    }

    pub fn verify(&self, base: &Path) -> Result<()> {
        let canonical = fs::canonicalize(base)?;
        let current_state: Vec<(u64, u128)> = self
            .paths
            .iter()
            .map(|path| file_identity(path))
            .collect::<Result<_>>()?;
        let (current_shards, current_mapping) = weight_files(&canonical)?;
        if self.base != canonical
            || self.state != current_state
            || self.shards != current_shards
            || self.mapping != current_mapping
        {
            bail!("Base changed during initialization. Restart with a stable checkpoint.");
        }
        Ok(())
    }
}

fn stripe_checksum(data: &[u8]) -> [u8; 32] {
    let chunks: Vec<&[u8]> = data.chunks(STRIPE_BYTES).collect();
    let digests: Vec<[u8; 32]> = chunks
        .par_iter()
        .map(|chunk| Sha256::digest(chunk).into())
        .collect();
    let mut final_hasher = Sha256::new();
    for digest in digests {
        final_hasher.update(digest);
    }
    final_hasher.finalize().into()
}

pub struct PackedCache {
    pub path: PathBuf,
    header: Vec<u8>,
    codes_bytes: usize,
    total_bytes: usize,
    pub status: String,
}

impl PackedCache {
    pub fn new(directory: &Path, source: &WeightSource, codes_bytes: usize, absmax_bytes: usize) -> Result<Self> {
        let mut header = Vec::with_capacity(PACKED_MAGIC.len() + 32);
        header.extend_from_slice(PACKED_MAGIC);
        header.extend_from_slice(&hex::decode(&source.digest)?);
        let name = format!("{}.nf4", hex::encode(Sha256::digest(&header)));
        Ok(Self {
            path: directory.join(name),
            header,
            codes_bytes,
            total_bytes: codes_bytes + absmax_bytes,
            status: "miss".into(),
        })
    }

    pub fn restore<F>(&mut self, transfer: F) -> bool
    where
        F: FnOnce(&mut [u8], bool) -> Result<()>,
    {
        let mut file = match File::open(&self.path) {
            Ok(f) => f,
            Err(_) => return false,
        };
        let result = (|| -> Result<Mmap> {
            let meta = file.metadata()?;
            let expected_len = (self.header.len() + 32 + self.total_bytes) as u64;
            if meta.len() != expected_len {
                bail!("Wrong layout");
            }
            let mut actual_header = vec![0u8; self.header.len()];
            file.read_exact(&mut actual_header)?;
            if actual_header != self.header {
                bail!("Wrong header");
            }
            let mut expected_digest = [0u8; 32];
            file.read_exact(&mut expected_digest)?;
            let offset = file.stream_position()?;
            let mmap = unsafe {
                memmap2::MmapOptions::new()
                    .offset(offset)
                    .len(self.total_bytes)
                    .map(&file)?
            };
            if stripe_checksum(&mmap) != expected_digest {
                bail!("Corrupt payload");
            }
            let scales = &mmap[self.codes_bytes..];
            for pair in scales.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                if bits >= 0x7F80 {
                    bail!("Invalid scales");
                }
            }
            Ok(mmap)
        })();
        let mmap = match result {
            Ok(m) => m,
            Err(_) => {
                self.status = "invalid".into();
                return false;
            }
        };
        // Safety: we only pass read mode (false) so decoder.cu reads from the buffer.
        let mut copy = mmap.to_vec();
        if transfer(&mut copy, false).is_err() {
            self.status = "invalid".into();
            return false;
        }
        self.status = "hit".into();
        true
    }

    pub fn save<F>(&mut self, source: &WeightSource, transfer: F)
    where
        F: FnOnce(&mut [u8], bool) -> Result<()>,
    {
        let Some(parent) = self.path.parent() else {
            self.status = "write_failed".into();
            return;
        };
        if fs::create_dir_all(parent).is_err() {
            self.status = "write_failed".into();
            return;
        }
        let mut packed = vec![0u8; self.total_bytes];
        if transfer(&mut packed, true).is_err() {
            self.status = "write_failed".into();
            return;
        }
        let digest = stripe_checksum(&packed);
        let temp_path = parent.join(format!(
            "{}.tmp",
            self.path.file_name().unwrap_or_default().to_string_lossy()
        ));
        let write_ok = (|| -> Result<()> {
            let mut file = File::create(&temp_path)?;
            file.write_all(&self.header)?;
            file.write_all(&digest)?;
            file.write_all(&packed)?;
            file.flush()?;
            drop(file);
            source.verify(&source.base)?;
            fs::rename(&temp_path, &self.path)?;
            Ok(())
        })();
        if write_ok.is_ok() {
            self.status = if self.status == "invalid" {
                "rebuilt".into()
            } else {
                "built".into()
            };
        } else {
            let _ = fs::remove_file(&temp_path);
            self.status = "write_failed".into();
        }
    }
}

pub fn default_kernel_cache_dir() -> PathBuf {
    let root_var = if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "XDG_CACHE_HOME"
    };
    let root = env::var_os(root_var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            home.join(".cache")
        });
    root.join("swage").join("kernels")
}

#[derive(Debug, Deserialize, Serialize)]
struct KernelCacheFile {
    key: String,
    attention: i32,
    projections: Vec<[i32; 4]>,
}

pub struct KernelCache {
    path: Option<PathBuf>,
    key: String,
    pub attention: i32,
    pub projections: Vec<[i32; 4]>,
    pub status: String,
}

impl KernelCache {
    pub fn open(
        directory: Option<&Path>,
        identity: [i32; 9],
        layout: &[i32],
        graph: bool,
        runtime: [usize; 2],
        lib_path: &Path,
    ) -> Self {
        let mut cache = Self {
            path: None,
            key: String::new(),
            attention: -1,
            projections: Vec::new(),
            status: "disabled".into(),
        };
        let Some(dir) = directory else {
            return cache;
        };
        let meta = match fs::metadata(lib_path) {
            Ok(m) => m,
            Err(_) => {
                cache.status = "invalid".into();
                return cache;
            }
        };
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let key_json = serde_json::json!([
            1,
            identity,
            layout,
            graph,
            runtime,
            meta.len(),
            mtime_ns
        ]);
        let key_str = hex::encode(Sha256::digest(key_json.to_string().as_bytes()));
        let path = dir.join(format!("{key_str}.json"));
        cache.path = Some(path.clone());
        cache.key = key_str.clone();
        cache.status = "miss".into();
        if !path.exists() {
            return cache;
        }
        let Ok(raw) = fs::read(&path) else {
            cache.status = "invalid".into();
            return cache;
        };
        if raw.len() > 4096 {
            cache.status = "invalid".into();
            return cache;
        }
        let Ok(parsed) = serde_json::from_slice::<KernelCacheFile>(&raw) else {
            cache.status = "invalid".into();
            return cache;
        };
        if parsed.key != key_str
            || !(-1..3).contains(&parsed.attention)
            || parsed.projections.len() > 16
        {
            cache.status = "invalid".into();
            return cache;
        }
        for row in &parsed.projections {
            if !(0..=1).contains(&row[0])
                || !(1..=(1 << 20)).contains(&row[1])
                || !(1..=(1 << 20)).contains(&row[2])
                || !(-1..12).contains(&row[3])
            {
                cache.status = "invalid".into();
                return cache;
            }
        }
        cache.attention = parsed.attention;
        cache.projections = parsed.projections;
        cache.status = "hit".into();
        cache
    }

    pub fn save(&mut self, attention: i32, projections: &[[i32; 4]]) {
        let Some(ref path) = self.path else {
            return;
        };
        if self.status == "hit" && attention == self.attention && projections == self.projections {
            return;
        }
        let Some(parent) = path.parent() else {
            return;
        };
        if fs::create_dir_all(parent).is_err() {
            self.status = "write_failed".into();
            return;
        }
        let payload = KernelCacheFile {
            key: self.key.clone(),
            attention,
            projections: projections.to_vec(),
        };
        let temp_path = parent.join(format!("{}.tmp", self.key));
        let ok = serde_json::to_vec(&payload)
            .ok()
            .and_then(|bytes| fs::write(&temp_path, bytes).ok())
            .and_then(|_| fs::rename(&temp_path, path).ok())
            .is_some();
        if !ok {
            self.status = "write_failed".into();
            let _ = fs::remove_file(&temp_path);
        }
    }
}
