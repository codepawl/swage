//! Direct HuggingFace Hub download and cache without Python or PyTorch.

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const CHUNK_BYTES: usize = 1024 * 1024;
const PROGRESS_THRESHOLD: u64 = 16 * 1024 * 1024;
const REQUEST_TIMEOUT_SECS: u64 = 30;
const USER_AGENT: &str = "swage-cuda";

#[derive(Debug, Clone, Serialize)]
pub struct DownloadResult {
    pub repo_id: String,
    pub revision: String,
    pub path: String,
    pub files: Vec<String>,
    pub cached: bool,
}

#[derive(Debug, Deserialize, Serialize)]
struct SnapshotManifest {
    repo_id: String,
    revision: String,
    files: BTreeMap<String, Option<u64>>,
}

struct SiblingInfo {
    size: Option<u64>,
    sha256: Option<String>,
}

fn is_valid_segment(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

pub fn is_repo_id(reference: &str) -> bool {
    if reference.is_empty()
        || reference.starts_with(['.', '/', '~'])
        || reference.contains(['\\', ':'])
    {
        return false;
    }
    if Path::new(reference).exists() {
        return false;
    }
    let Some((org, name)) = reference.split_once('/') else {
        return false;
    };
    if name.contains('/') {
        return false;
    }
    is_valid_segment(org) && is_valid_segment(name)
}

pub fn default_models_directory() -> PathBuf {
    if let Some(override_dir) = env::var_os("SWAGE_CACHE_DIR") {
        if !override_dir.is_empty() {
            return PathBuf::from(override_dir).join("models");
        }
    }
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
    root.join("swage").join("models")
}

pub fn hub_endpoint() -> String {
    env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

pub fn hub_token(explicit: Option<&str>) -> Option<String> {
    if let Some(tok) = explicit {
        if !tok.is_empty() {
            return Some(tok.to_string());
        }
    }
    env::var("HF_TOKEN")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| env::var("HUGGING_FACE_HUB_TOKEN").ok().filter(|v| !v.is_empty()))
}

pub fn is_offline() -> bool {
    matches!(
        env::var("HF_HUB_OFFLINE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    )
}

fn safe_filename(name: &str) -> Result<&str> {
    if name.is_empty()
        || name.contains(['/', '\\', ':'])
        || name.contains("..")
        || Path::new(name).file_name().and_then(|part| part.to_str()) != Some(name)
    {
        bail!("Unsafe repository filename: {name:?}");
    }
    Ok(name)
}

fn safe_ref_key(revision: &str) -> Result<String> {
    let cleaned: String = revision
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        bail!("Invalid revision name: {revision:?}");
    }
    Ok(cleaned)
}

fn is_commit_sha(text: &str) -> bool {
    (7..=64).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_hexdigit())
}

fn repo_cache_root(repo_id: &str, cache_dir: Option<&Path>) -> PathBuf {
    let base = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_directory);
    let (org, name) = repo_id.split_once('/').unwrap();
    base.join(format!("{org}--{name}"))
}

fn encode_segment(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn encode_repo_id(repo_id: &str) -> String {
    repo_id
        .split('/')
        .map(encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn build_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_read(Duration::from_secs(REQUEST_TIMEOUT_SECS))
        .timeout_connect(Duration::from_secs(REQUEST_TIMEOUT_SECS))
        .user_agent(USER_AGENT)
        .build()
}

fn apply_auth(request: ureq::Request, token: Option<&str>) -> ureq::Request {
    if let Some(tok) = hub_token(token) {
        request.set("Authorization", &format!("Bearer {tok}"))
    } else {
        request
    }
}

fn fetch_metadata(
    repo_id: &str,
    revision: &str,
    token: Option<&str>,
) -> Result<(String, BTreeMap<String, SiblingInfo>)> {
    let url = format!(
        "{}/api/models/{}/revision/{}",
        hub_endpoint(),
        encode_repo_id(repo_id),
        encode_segment(revision)
    );
    let agent = build_agent();
    let request = apply_auth(agent.get(&url), token);
    let response = match request.call() {
        Ok(resp) => resp,
        Err(ureq::Error::Status(code, _)) => {
            if matches!(code, 401 | 403) {
                bail!("Access denied for {repo_id} (HTTP {code}). The repository may be gated or private (set HF_TOKEN), or the repo ID may not exist.");
            }
            if code == 404 {
                bail!(
                    "Model {repo_id} at revision {revision} was not found at {}.",
                    hub_endpoint()
                );
            }
            bail!("Failed to query {repo_id} (HTTP {code}).");
        }
        Err(ureq::Error::Transport(err)) => {
            bail!("Network error querying {repo_id}: {err}");
        }
    };
    let payload: Value = response
        .into_json()
        .with_context(|| format!("Invalid metadata JSON for {repo_id}"))?;
    let commit = match payload.get("sha").and_then(Value::as_str) {
        Some(sha) if is_commit_sha(sha) => sha.to_string(),
        _ => safe_ref_key(revision)?,
    };
    let mut siblings = BTreeMap::new();
    if let Some(entries) = payload.get("siblings").and_then(Value::as_array) {
        for entry in entries {
            let Some(name) = entry.get("rfilename").and_then(Value::as_str) else {
                continue;
            };
            if name.contains(['/', '\\', ':']) {
                continue;
            }
            let lfs = entry.get("lfs").and_then(Value::as_object);
            let size = lfs
                .and_then(|map| map.get("size"))
                .and_then(Value::as_u64)
                .or_else(|| entry.get("size").and_then(Value::as_u64));
            let sha256 = lfs
                .and_then(|map| map.get("sha256"))
                .and_then(Value::as_str)
                .map(String::from);
            siblings.insert(name.to_string(), SiblingInfo { size, sha256 });
        }
    }
    Ok((commit, siblings))
}

fn resolve_cached_commit(repo_root: &Path, revision: &str) -> Result<Option<String>> {
    let key = safe_ref_key(revision)?;
    let ref_file = repo_root.join("refs").join(format!("{key}.txt"));
    if ref_file.is_file() {
        return Ok(Some(fs::read_to_string(&ref_file)?.trim().to_string()));
    }
    let direct = repo_root.join(&key);
    if direct.is_dir() {
        return Ok(Some(key));
    }
    Ok(None)
}

fn write_ref(repo_root: &Path, revision: &str, commit: &str) -> Result<()> {
    let refs_dir = repo_root.join("refs");
    fs::create_dir_all(&refs_dir)?;
    let key = safe_ref_key(revision)?;
    let ref_path = refs_dir.join(format!("{key}.txt"));
    let temp_path = refs_dir.join(format!("{key}.tmp"));
    fs::write(&temp_path, commit)?;
    fs::rename(&temp_path, &ref_path)?;
    Ok(())
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; CHUNK_BYTES];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn verify_file(path: &Path, expected_size: Option<u64>, expected_sha256: Option<&str>) -> Result<()> {
    let actual_size = fs::metadata(path)?.len();
    if let Some(size) = expected_size {
        if actual_size != size {
            bail!(
                "Size mismatch for {}: expected {size}, got {actual_size}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        }
    }
    if let Some(expected) = expected_sha256 {
        let actual = file_sha256(path)?;
        if !actual.eq_ignore_ascii_case(expected) {
            bail!(
                "Checksum mismatch for {}: expected {expected}, got {actual}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        }
    }
    Ok(())
}

fn download_file(
    repo_id: &str,
    commit: &str,
    filename: &str,
    destination: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    token: Option<&str>,
) -> Result<bool> {
    safe_filename(filename)?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    if destination.is_file() {
        let size = fs::metadata(destination)?.len();
        if expected_size.is_none() || expected_size == Some(size) {
            return Ok(false);
        }
    }
    let url = format!(
        "{}/{}/resolve/{}/{}",
        hub_endpoint(),
        encode_repo_id(repo_id),
        encode_segment(commit),
        encode_segment(filename)
    );
    let part_path = destination.with_file_name(format!(
        "{}.part",
        destination.file_name().unwrap_or_default().to_string_lossy()
    ));
    let offset = if part_path.is_file() {
        fs::metadata(&part_path)?.len()
    } else {
        0
    };
    let agent = build_agent();
    let mut request = apply_auth(agent.get(&url), token);
    if offset > 0 {
        request = request.set("Range", &format!("bytes={offset}-"));
    }
    match request.call() {
        Ok(response) => {
            let status = response.status();
            let resumed = status == 206 && offset > 0;
            let content_length = response
                .header("Content-Length")
                .and_then(|v| v.parse::<u64>().ok());
            let mut received = if resumed { offset } else { 0 };
            let total = content_length.map(|len| len + received).or(expected_size);
            let mut hasher = if resumed { None } else { Some(Sha256::new()) };
            let mut file = if resumed {
                OpenOptions::new().create(true).append(true).open(&part_path)?
            } else {
                File::create(&part_path)?
            };
            let mut reader = response.into_reader();
            let mut buffer = vec![0u8; CHUNK_BYTES];
            let mut progress = crate::ui::DownloadProgress::new(
                filename,
                total.filter(|value| *value > 0),
                PROGRESS_THRESHOLD,
            );
            if received > 0 {
                progress.set_position(received);
            }
            loop {
                let count = reader.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                file.write_all(&buffer[..count])?;
                if let Some(ref mut h) = hasher {
                    h.update(&buffer[..count]);
                }
                received += count as u64;
                progress.set_position(received);
            }
            file.flush()?;
            drop(file);
            if let Some(size) = expected_size {
                if received != size {
                    progress.finish_err("size mismatch");
                    let _ = fs::remove_file(&part_path);
                    bail!("Size mismatch for {filename}: expected {size}, got {received}");
                }
            }
            if let Some(expected) = expected_sha256 {
                let actual = match hasher {
                    Some(h) => hex::encode(h.finalize()),
                    None => file_sha256(&part_path)?,
                };
                if !actual.eq_ignore_ascii_case(expected) {
                    progress.finish_err("checksum mismatch");
                    let _ = fs::remove_file(&part_path);
                    bail!("Checksum mismatch for {filename}: expected {expected}, got {actual}");
                }
            }
            progress.finish_ok(&crate::ui::format_bytes_decimal(received));
        }
        Err(ureq::Error::Status(416, _))
            if expected_size.is_some() && expected_size == Some(offset) =>
        {
            verify_file(&part_path, expected_size, expected_sha256)?;
        }
        Err(ureq::Error::Status(code, _)) if matches!(code, 401 | 403) => {
            bail!("Access denied downloading {filename} from {repo_id} (HTTP {code}). Set HF_TOKEN.");
        }
        Err(ureq::Error::Status(code, _)) => {
            bail!("Failed downloading {filename} from {repo_id} (HTTP {code}).");
        }
        Err(ureq::Error::Transport(err)) => {
            bail!("Network error downloading {filename} from {repo_id}: {err}");
        }
    }
    fs::rename(&part_path, destination)?;
    Ok(true)
}

fn read_complete_snapshot(target_dir: &Path) -> Option<SnapshotManifest> {
    let manifest_path = target_dir.join("snapshot.json");
    let text = fs::read_to_string(&manifest_path).ok()?;
    let manifest: SnapshotManifest = serde_json::from_str(&text).ok()?;
    if manifest.files.is_empty() {
        return None;
    }
    for (name, expected_size) in &manifest.files {
        safe_filename(name).ok()?;
        let candidate = target_dir.join(name);
        let meta = fs::metadata(&candidate).ok()?;
        if !meta.is_file() {
            return None;
        }
        if let Some(size) = expected_size {
            if meta.len() != *size {
                return None;
            }
        }
    }
    Some(manifest)
}

fn validated_shards(index_path: &Path) -> Result<Vec<String>> {
    let value: Value = serde_json::from_str(&fs::read_to_string(index_path)?)?;
    let map = value
        .get("weight_map")
        .and_then(Value::as_object)
        .context("Missing weight_map in safetensors index")?;
    let mut set = std::collections::BTreeSet::new();
    for val in map.values() {
        let name = val
            .as_str()
            .context("Invalid shard name in weight_map")?;
        safe_filename(name)?;
        if !name.ends_with(".safetensors") {
            bail!("Invalid safetensors shard name: {name:?}");
        }
        set.insert(name.to_string());
    }
    if set.is_empty() {
        bail!("Index contains no safetensors shards");
    }
    Ok(set.into_iter().collect())
}

pub fn parse_gguf_repo_spec(reference: &str) -> Option<(&str, &str)> {
    if reference.is_empty() || Path::new(reference).exists() {
        return None;
    }
    let (repo_id, selector) = reference.split_once(':')?;
    if !is_repo_id(repo_id) {
        return None;
    }
    if selector.is_empty()
        || selector == "."
        || selector == ".."
        || selector.contains(['/', '\\', ':'])
        || selector.contains("..")
    {
        return None;
    }
    Some((repo_id, selector))
}

#[allow(dead_code)]
fn is_split_gguf_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    if bytes.len() < 12 {
        return false;
    }
    // Match "-00001-of-" style multi-part shard suffixes without regex.
    for window in bytes.windows(10) {
        if window[0] == b'-'
            && window[1..6].iter().all(|b| b.is_ascii_digit())
            && &window[6..10] == b"-of-"
        {
            return true;
        }
    }
    false
}

fn strip_gguf_ext(name: &str) -> &str {
    if name.len() >= 5 && name[name.len() - 5..].eq_ignore_ascii_case(".gguf") {
        &name[..name.len() - 5]
    } else {
        name
    }
}

fn finalize_gguf_match(
    matches: &[String],
    all_ggufs: &[String],
    selector: &str,
    repo_desc: &str,
) -> Result<Vec<String>> {
    if matches.len() == 1 {
        let chosen = &matches[0];
        if let Some((prefix, _shard_num, total)) = crate::gguf::parse_split_gguf_filename(chosen) {
            return expand_split_gguf_set(&prefix, total, all_ggufs, repo_desc);
        }
        return Ok(vec![chosen.clone()]);
    }
    let mut split_groups: std::collections::BTreeMap<(String, usize), Vec<String>> =
        std::collections::BTreeMap::new();
    let mut all_split = true;
    for candidate in matches {
        if let Some((prefix, _shard_num, total)) =
            crate::gguf::parse_split_gguf_filename(candidate)
        {
            split_groups
                .entry((prefix, total))
                .or_default()
                .push(candidate.clone());
        } else {
            all_split = false;
            break;
        }
    }
    if all_split && split_groups.len() == 1 {
        let ((prefix, total), _) = split_groups.into_iter().next().unwrap();
        return expand_split_gguf_set(&prefix, total, all_ggufs, repo_desc);
    }
    bail!(
        "Selector `{selector}` is ambiguous in {repo_desc}. Matching files: {}",
        matches.join(", ")
    );
}

fn expand_split_gguf_set(
    prefix: &str,
    total: usize,
    all_ggufs: &[String],
    repo_desc: &str,
) -> Result<Vec<String>> {
    let mut found: Vec<(usize, String)> = all_ggufs
        .iter()
        .filter_map(|name| {
            let (cand_prefix, shard_num, cand_total) =
                crate::gguf::parse_split_gguf_filename(name)?;
            if cand_prefix.eq_ignore_ascii_case(prefix) && cand_total == total {
                Some((shard_num, name.clone()))
            } else {
                None
            }
        })
        .collect();
    found.sort_by_key(|(num, _)| *num);
    if found.len() != total {
        bail!(
            "Incomplete split GGUF set `{prefix}` in {repo_desc}: found {} of {total} shards",
            found.len()
        );
    }
    Ok(found.into_iter().map(|(_, name)| name).collect())
}

pub fn select_gguf_file<'a>(
    filenames: impl Iterator<Item = &'a str>,
    selector: &str,
) -> Result<String> {
    let mut files = select_gguf_files(filenames, selector)?;
    Ok(files.remove(0))
}

pub fn select_gguf_files<'a>(
    filenames: impl Iterator<Item = &'a str>,
    selector: &str,
) -> Result<Vec<String>> {
    let mut ggufs: Vec<String> = filenames
        .filter(|name| name.len() >= 5 && name[name.len() - 5..].eq_ignore_ascii_case(".gguf"))
        .map(String::from)
        .collect();
    ggufs.sort();
    if ggufs.is_empty() {
        bail!("Repository contains no .gguf files.");
    }

    let sel_no_ext = strip_gguf_ext(selector);
    if let Some(exact) = ggufs.iter().find(|name| {
        name.eq_ignore_ascii_case(selector)
            || strip_gguf_ext(name).eq_ignore_ascii_case(sel_no_ext)
    }) {
        if let Some((prefix, _shard_num, total)) = crate::gguf::parse_split_gguf_filename(exact) {
            return expand_split_gguf_set(&prefix, total, &ggufs, "repository");
        }
        return Ok(vec![exact.clone()]);
    }

    let candidates: Vec<&String> = ggufs
        .iter()
        .filter(|name| !name.to_ascii_lowercase().starts_with("mmproj"))
        .collect();
    let sel_lower = sel_no_ext.to_ascii_lowercase();

    let mut suffix_matches: Vec<String> = candidates
        .iter()
        .filter(|name| {
            let stem = strip_gguf_ext(name).to_ascii_lowercase();
            let base_stem = if let Some((prefix, _, _)) =
                crate::gguf::parse_split_gguf_filename(name)
            {
                prefix.to_ascii_lowercase()
            } else {
                stem
            };
            base_stem.ends_with(&format!("-{sel_lower}"))
                || base_stem.ends_with(&format!(".{sel_lower}"))
                || base_stem.ends_with(&format!("_{sel_lower}"))
        })
        .map(|name| (*name).clone())
        .collect();
    if suffix_matches.len() > 1 && !sel_lower.starts_with("ud-") {
        let non_ud: Vec<String> = suffix_matches
            .iter()
            .filter(|name| {
                let target = crate::gguf::parse_split_gguf_filename(name)
                    .map(|(prefix, _, _)| prefix.to_ascii_lowercase())
                    .unwrap_or_else(|| strip_gguf_ext(name).to_ascii_lowercase());
                !target.ends_with(&format!("-ud-{sel_lower}"))
            })
            .cloned()
            .collect();
        if !non_ud.is_empty() {
            suffix_matches = non_ud;
        }
    }
    if !suffix_matches.is_empty() {
        return finalize_gguf_match(&suffix_matches, &ggufs, selector, "repository");
    }

    let substr_matches: Vec<String> = candidates
        .iter()
        .filter(|name| strip_gguf_ext(name).to_ascii_lowercase().contains(&sel_lower))
        .map(|name| (*name).clone())
        .collect();
    if !substr_matches.is_empty() {
        return finalize_gguf_match(&substr_matches, &ggufs, selector, "repository");
    }

    let preview: Vec<&str> = ggufs.iter().take(25).map(String::as_str).collect();
    let suffix = if ggufs.len() > 25 { ", ..." } else { "" };
    bail!(
        "No .gguf file matched selector `{selector}`. Available files: {}{suffix}",
        preview.join(", ")
    );
}

fn list_local_gguf_files(dir: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    if !dir.is_dir() {
        return Ok(names);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.path().is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.len() >= 5 && name[name.len() - 5..].eq_ignore_ascii_case(".gguf") {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

fn resolve_cached_gguf(
    repo_id: &str,
    selector: &str,
    revision: &str,
    cache_dir: Option<&Path>,
) -> Result<Option<(String, PathBuf, String)>> {
    let repo_root = repo_cache_root(repo_id, cache_dir);
    let Some(cached) = resolve_cached_commit(&repo_root, revision)? else {
        return Ok(None);
    };
    let dir = repo_root.join(&cached);
    let files = list_local_gguf_files(&dir)?;
    if files.is_empty() {
        return Ok(None);
    }
    let chosen = select_gguf_file(files.iter().map(String::as_str), selector)?;
    Ok(Some((cached, dir.join(&chosen), chosen)))
}

fn download_gguf_model(
    repo_id: &str,
    selector: &str,
    revision: &str,
    cache_dir: Option<&Path>,
    output: Option<&Path>,
    token: Option<&str>,
) -> Result<DownloadResult> {
    let requested = if revision.is_empty() {
        "main"
    } else {
        revision
    };
    let repo_root = repo_cache_root(repo_id, cache_dir);
    if is_offline() {
        if let Some(out) = output {
            if crate::gguf::is_gguf_path(out) {
                let file_name = out
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                return Ok(DownloadResult {
                    repo_id: format!("{repo_id}:{selector}"),
                    revision: requested.to_string(),
                    path: out.display().to_string(),
                    files: vec![file_name],
                    cached: true,
                });
            }
            if out.is_dir() {
                let files = list_local_gguf_files(out)?;
                let chosen = select_gguf_file(files.iter().map(String::as_str), selector)?;
                return Ok(DownloadResult {
                    repo_id: format!("{repo_id}:{selector}"),
                    revision: requested.to_string(),
                    path: out.join(&chosen).display().to_string(),
                    files: vec![chosen],
                    cached: true,
                });
            }
        }
        let Some((cached, file_path, chosen)) =
            resolve_cached_gguf(repo_id, selector, requested, cache_dir)?
        else {
            bail!(
                "GGUF model {repo_id}:{selector} ({requested}) is not cached and HF_HUB_OFFLINE is enabled."
            );
        };
        return Ok(DownloadResult {
            repo_id: format!("{repo_id}:{selector}"),
            revision: cached,
            path: file_path.display().to_string(),
            files: vec![chosen],
            cached: true,
        });
    }
    let (commit, siblings) = fetch_metadata(repo_id, requested, token)?;
    let chosen_files = select_gguf_files(siblings.keys().map(String::as_str), selector)?;
    if chosen_files.len() > 1
        && output.is_some_and(|out| {
            out.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
    {
        bail!("--output must be a directory when downloading a split multi-part GGUF model");
    }
    let mut any_changed = false;
    let mut first_dest: Option<PathBuf> = None;
    for chosen in &chosen_files {
        let info = &siblings[chosen];
        let dest = match output {
            Some(out)
                if out
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) =>
            {
                out.to_path_buf()
            }
            Some(out) => out.join(chosen),
            None => repo_root.join(&commit).join(chosen),
        };
        if download_file(
            repo_id,
            &commit,
            chosen,
            &dest,
            info.size,
            info.sha256.as_deref(),
            token,
        )? {
            any_changed = true;
        }
        if first_dest.is_none() {
            first_dest = Some(dest);
        }
    }
    if output.is_none() {
        write_ref(&repo_root, requested, &commit)?;
    }
    Ok(DownloadResult {
        repo_id: format!("{repo_id}:{selector}"),
        revision: commit,
        path: first_dest.unwrap().display().to_string(),
        files: chosen_files,
        cached: !any_changed,
    })
}

pub fn resolve_local_model_dir(path: &Path) -> Option<PathBuf> {
    if !path.is_dir() || path.join("config.json").is_file() {
        return None;
    }
    let ref_main = path.join("refs").join("main.txt");
    if ref_main.is_file() {
        if let Ok(raw_commit) = fs::read_to_string(&ref_main) {
            let commit = raw_commit.trim();
            if !commit.is_empty() {
                let snapshot = path.join(commit);
                if snapshot.join("config.json").is_file() {
                    return Some(snapshot);
                }
                if let Some(single_gguf) = find_single_gguf_in_dir(&snapshot) {
                    return Some(single_gguf);
                }
            }
        }
    }
    if let Some(single_gguf) = find_single_gguf_in_dir(path) {
        return Some(single_gguf);
    }
    if let Ok(entries) = fs::read_dir(path) {
        let mut gguf_hits = Vec::new();
        let mut config_hits = Vec::new();
        for entry in entries.flatten() {
            let child = entry.path();
            if child.is_dir() {
                if child.join("config.json").is_file() {
                    config_hits.push(child);
                } else if let Some(found_gguf) = find_single_gguf_in_dir(&child) {
                    gguf_hits.push(found_gguf);
                }
            }
        }
        if config_hits.len() == 1 && gguf_hits.is_empty() {
            return Some(config_hits.remove(0));
        }
        if gguf_hits.len() == 1 && config_hits.is_empty() {
            return Some(gguf_hits.remove(0));
        }
    }
    None
}

fn find_single_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut ggufs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && crate::gguf::is_gguf_path(&path) {
            ggufs.push(path);
        }
    }
    if ggufs.len() == 1 {
        Some(ggufs.remove(0))
    } else {
        None
    }
}

pub fn fetch_config_value(
    reference: &str,
    revision: Option<&str>,
    cache_dir: Option<&Path>,
    token: Option<&str>,
) -> Result<Value> {
    let local = Path::new(reference);
    if crate::gguf::is_gguf_path(local) {
        return crate::gguf::read_config_value(local);
    }
    if local.is_dir() {
        let effective_dir = if let Some(resolved) = resolve_local_model_dir(local) {
            eprintln!("[resolve] Using cached snapshot {}", resolved.display());
            resolved
        } else {
            local.to_path_buf()
        };
        if crate::gguf::is_gguf_path(&effective_dir) {
            return crate::gguf::read_config_value(&effective_dir);
        }
        let path = effective_dir.join("config.json");
        let text = fs::read_to_string(&path).with_context(|| {
            format!(
                "Failed to read {} (pass a model directory containing config.json or a .gguf file)",
                path.display()
            )
        })?;
        return Ok(serde_json::from_str(&text)?);
    }
    if let Some((repo_id, selector)) = parse_gguf_repo_spec(reference) {
        let requested = revision.unwrap_or("main");
        if let Ok(Some((_, cached_path, _))) =
            resolve_cached_gguf(repo_id, selector, requested, cache_dir)
        {
            return crate::gguf::read_config_value(&cached_path);
        }
        let dl = download_gguf_model(repo_id, selector, requested, cache_dir, None, token)?;
        return crate::gguf::read_config_value(Path::new(&dl.path));
    }
    if !is_repo_id(reference) {
        bail!("Local model directory not found: {reference}");
    }
    let requested = revision.unwrap_or("main");
    let repo_root = repo_cache_root(reference, cache_dir);
    if is_offline() {
        let cached = resolve_cached_commit(&repo_root, requested)?.ok_or_else(|| {
            anyhow::anyhow!(
                "Model {reference} ({requested}) is not cached and HF_HUB_OFFLINE is enabled."
            )
        })?;
        let config_path = repo_root.join(&cached).join("config.json");
        if !config_path.is_file() {
            bail!("Cached config.json missing for {reference} ({cached}).");
        }
        return Ok(serde_json::from_str(&fs::read_to_string(&config_path)?)?);
    }
    let (commit, siblings) = fetch_metadata(reference, requested, token)?;
    let info = siblings
        .get("config.json")
        .ok_or_else(|| anyhow::anyhow!("Repository {reference} does not contain config.json."))?;
    let config_path = repo_root.join(&commit).join("config.json");
    download_file(
        reference,
        &commit,
        "config.json",
        &config_path,
        info.size,
        info.sha256.as_deref(),
        token,
    )?;
    write_ref(&repo_root, requested, &commit)?;
    Ok(serde_json::from_str(&fs::read_to_string(&config_path)?)?)
}

pub fn download_model(
    repo_id: &str,
    revision: &str,
    cache_dir: Option<&Path>,
    output: Option<&Path>,
    token: Option<&str>,
) -> Result<DownloadResult> {
    if let Some((repo, selector)) = parse_gguf_repo_spec(repo_id) {
        return download_gguf_model(repo, selector, revision, cache_dir, output, token);
    }
    if !is_repo_id(repo_id) {
        bail!("Expected a HuggingFace repo ID like org/model or org/model:quant, got {repo_id:?}");
    }
    let requested = if revision.is_empty() {
        "main"
    } else {
        revision
    };
    let repo_root = repo_cache_root(repo_id, cache_dir);
    if is_offline() {
        if let Some(out_dir) = output {
            if let Some(manifest) = read_complete_snapshot(out_dir) {
                return Ok(DownloadResult {
                    repo_id: repo_id.to_string(),
                    revision: manifest.revision,
                    path: out_dir.display().to_string(),
                    files: manifest.files.into_keys().collect(),
                    cached: true,
                });
            }
        }
        let cached = resolve_cached_commit(&repo_root, requested)?.ok_or_else(|| {
            anyhow::anyhow!(
                "Model {repo_id} ({requested}) is not cached and HF_HUB_OFFLINE is enabled."
            )
        })?;
        let target_dir = repo_root.join(&cached);
        let manifest = read_complete_snapshot(&target_dir).ok_or_else(|| {
            anyhow::anyhow!("Cached snapshot for {repo_id} ({cached}) is incomplete.")
        })?;
        return Ok(DownloadResult {
            repo_id: repo_id.to_string(),
            revision: manifest.revision,
            path: target_dir.display().to_string(),
            files: manifest.files.into_keys().collect(),
            cached: true,
        });
    }
    let (commit, siblings) = fetch_metadata(repo_id, requested, token)?;
    let target_dir = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| repo_root.join(&commit));
    if !siblings.contains_key("config.json") {
        bail!("Repository {repo_id} is missing config.json.");
    }
    let mut downloaded_any = false;
    let mut file_sizes: BTreeMap<String, Option<u64>> = BTreeMap::new();
    {
        let info = &siblings["config.json"];
        let dest = target_dir.join("config.json");
        let changed = download_file(
            repo_id,
            &commit,
            "config.json",
            &dest,
            info.size,
            info.sha256.as_deref(),
            token,
        )?;
        downloaded_any |= changed;
        file_sizes.insert("config.json".to_string(), Some(fs::metadata(&dest)?.len()));
    }
    let raw_config: Value =
        serde_json::from_str(&fs::read_to_string(target_dir.join("config.json"))?)?;
    let is_dflash = crate::config::is_dflash_raw_config(&raw_config);
    if let Some(info) = siblings.get("tokenizer.json") {
        let dest = target_dir.join("tokenizer.json");
        let changed = download_file(
            repo_id,
            &commit,
            "tokenizer.json",
            &dest,
            info.size,
            info.sha256.as_deref(),
            token,
        )?;
        downloaded_any |= changed;
        file_sizes.insert("tokenizer.json".to_string(), Some(fs::metadata(&dest)?.len()));
    } else if !is_dflash {
        bail!("Repository {repo_id} is missing tokenizer.json.");
    }
    if let Some(info) = siblings.get("tokenizer_config.json") {
        let dest = target_dir.join("tokenizer_config.json");
        let changed = download_file(
            repo_id,
            &commit,
            "tokenizer_config.json",
            &dest,
            info.size,
            info.sha256.as_deref(),
            token,
        )?;
        downloaded_any |= changed;
        file_sizes.insert(
            "tokenizer_config.json".to_string(),
            Some(fs::metadata(&dest)?.len()),
        );
    }
    if let Some(info) = siblings.get(crate::pack::SWAGE_QUANT_CONFIG) {
        let dest = target_dir.join(crate::pack::SWAGE_QUANT_CONFIG);
        let changed = download_file(
            repo_id,
            &commit,
            crate::pack::SWAGE_QUANT_CONFIG,
            &dest,
            info.size,
            info.sha256.as_deref(),
            token,
        )?;
        downloaded_any |= changed;
        file_sizes.insert(
            crate::pack::SWAGE_QUANT_CONFIG.to_string(),
            Some(fs::metadata(&dest)?.len()),
        );
    }
    let weight_names = if let Some(index_info) = siblings.get("model.safetensors.index.json") {
        let index_path = target_dir.join("model.safetensors.index.json");
        let changed = download_file(
            repo_id,
            &commit,
            "model.safetensors.index.json",
            &index_path,
            index_info.size,
            index_info.sha256.as_deref(),
            token,
        )?;
        downloaded_any |= changed;
        file_sizes.insert(
            "model.safetensors.index.json".to_string(),
            Some(fs::metadata(&index_path)?.len()),
        );
        validated_shards(&index_path)?
    } else if siblings.contains_key("model.safetensors") {
        vec!["model.safetensors".to_string()]
    } else {
        let mut fallback: Vec<String> = siblings
            .keys()
            .filter(|name| name.starts_with("model") && name.ends_with(".safetensors"))
            .cloned()
            .collect();
        fallback.sort();
        if fallback.is_empty() {
            bail!("Repository {repo_id} does not contain safetensors weights.");
        }
        fallback
    };
    for weight_name in weight_names {
        let info = siblings.get(&weight_name).ok_or_else(|| {
            anyhow::anyhow!("Shard {weight_name} listed in index is missing from {repo_id}.")
        })?;
        let dest = target_dir.join(&weight_name);
        let changed = download_file(
            repo_id,
            &commit,
            &weight_name,
            &dest,
            info.size,
            info.sha256.as_deref(),
            token,
        )?;
        downloaded_any |= changed;
        file_sizes.insert(weight_name, Some(fs::metadata(&dest)?.len()));
    }
    let manifest = SnapshotManifest {
        repo_id: repo_id.to_string(),
        revision: commit.clone(),
        files: file_sizes.clone(),
    };
    let manifest_path = target_dir.join("snapshot.json");
    let temp_manifest = target_dir.join("snapshot.tmp");
    fs::write(&temp_manifest, serde_json::to_string_pretty(&manifest)?)?;
    fs::rename(&temp_manifest, &manifest_path)?;
    if output.is_none() {
        write_ref(&repo_root, requested, &commit)?;
    }
    Ok(DownloadResult {
        repo_id: repo_id.to_string(),
        revision: commit,
        path: target_dir.display().to_string(),
        files: file_sizes.into_keys().collect(),
        cached: !downloaded_any,
    })
}

pub fn resolve_model(
    base: &str,
    revision: Option<&str>,
    cache_dir: Option<&Path>,
    token: Option<&str>,
) -> Result<(PathBuf, Option<String>, Option<String>)> {
    let local = Path::new(base);
    if local.exists() {
        if let Some(resolved) = resolve_local_model_dir(local) {
            eprintln!("[resolve] Using cached snapshot {}", resolved.display());
            return Ok((resolved, None, None));
        }
        return Ok((local.to_path_buf(), None, None));
    }
    if is_repo_id(base) || parse_gguf_repo_spec(base).is_some() {
        let info = download_model(base, revision.unwrap_or("main"), cache_dir, None, token)?;
        return Ok((
            PathBuf::from(info.path),
            Some(base.to_string()),
            Some(info.revision),
        ));
    }
    bail!("Local model directory not found: {base}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::io::BufReader;
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::thread;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn temp_dir(label: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "swage-hub-test-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn spawn_mock_server(
        routes: BTreeMap<String, (u16, Vec<u8>)>,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_string();
                let mut range_start: Option<usize> = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some(val) = trimmed.strip_prefix("Range: bytes=") {
                        if let Some(start) = val.strip_suffix('-') {
                            range_start = start.parse().ok();
                        }
                    }
                }
                let mut writer = stream;
                if path == "/__stop__" {
                    let _ = write!(
                        writer,
                        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                    );
                    break;
                }
                if let Some((status, body)) = routes.get(&path) {
                    if let Some(start) = range_start {
                        if start < body.len() {
                            let slice = &body[start..];
                            let _ = write!(
                                writer,
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                                slice.len(),
                                start,
                                body.len() - 1,
                                body.len()
                            );
                            let _ = writer.write_all(slice);
                            continue;
                        }
                    }
                    let _ = write!(
                        writer,
                        "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = writer.write_all(body);
                } else {
                    let _ = write!(
                        writer,
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                }
            }
        });
        (format!("http://{addr}"), handle)
    }

    fn stop_mock_server(base_url: &str, handle: thread::JoinHandle<()>) {
        let _ = ureq::get(&format!("{base_url}/__stop__")).call();
        let _ = handle.join();
    }

    #[test]
    fn repo_id_and_filename_guards() {
        assert!(is_repo_id("Qwen/Qwen2.5-7B"));
        assert!(!is_repo_id("./local/path"));
        assert!(!is_repo_id("C:\\model"));
        assert!(!is_repo_id("only-one"));
        assert!(safe_filename("config.json").is_ok());
        assert!(safe_filename("../evil.json").is_err());
        assert!(safe_filename("sub/file.json").is_err());
    }

    #[test]
    fn fetch_download_resume_and_offline() {
        let _guard = ENV_LOCK.lock().unwrap();
        let cache = temp_dir("cache");
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let config_bytes = br#"{"model_type":"llama"}"#.to_vec();
        let tok_bytes = br#"{"version":"1.0"}"#.to_vec();
        let weights_bytes = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".to_vec();
        let weights_sha = hex::encode(Sha256::digest(&weights_bytes));
        let meta = serde_json::json!({
            "sha": commit,
            "siblings": [
                { "rfilename": "config.json", "size": config_bytes.len() },
                { "rfilename": "tokenizer.json", "size": tok_bytes.len() },
                {
                    "rfilename": "model.safetensors",
                    "lfs": { "size": weights_bytes.len(), "sha256": weights_sha }
                }
            ]
        });
        let mut routes = BTreeMap::new();
        routes.insert(
            "/api/models/org/tiny/revision/main".to_string(),
            (200, serde_json::to_vec(&meta).unwrap()),
        );
        routes.insert(
            format!("/org/tiny/resolve/{commit}/config.json"),
            (200, config_bytes),
        );
        routes.insert(
            format!("/org/tiny/resolve/{commit}/tokenizer.json"),
            (200, tok_bytes),
        );
        routes.insert(
            format!("/org/tiny/resolve/{commit}/model.safetensors"),
            (200, weights_bytes[..].to_vec()),
        );
        let (endpoint, handle) = spawn_mock_server(routes);
        env::set_var("HF_ENDPOINT", &endpoint);
        env::remove_var("HF_HUB_OFFLINE");

        // Pre-seed partial file to exercise HTTP Range resume.
        let partial_dir = cache.join("org--tiny").join(commit);
        fs::create_dir_all(&partial_dir).unwrap();
        fs::write(partial_dir.join("model.safetensors.part"), &weights_bytes[..10]).unwrap();

        let config = fetch_config_value("org/tiny", Some("main"), Some(&cache), None).unwrap();
        assert_eq!(config["model_type"], "llama");

        let dl = download_model("org/tiny", "main", Some(&cache), None, None).unwrap();
        assert!(!dl.cached);
        assert_eq!(dl.revision, commit);
        assert_eq!(
            fs::read(Path::new(&dl.path).join("model.safetensors")).unwrap(),
            weights_bytes
        );

        env::set_var("HF_HUB_OFFLINE", "1");
        let cached_dl = download_model("org/tiny", "main", Some(&cache), None, None).unwrap();
        assert!(cached_dl.cached);
        env::remove_var("HF_HUB_OFFLINE");
        env::remove_var("HF_ENDPOINT");

        stop_mock_server(&endpoint, handle);
        let _ = fs::remove_dir_all(&cache);
    }

    #[test]
    fn parse_and_select_gguf_repo_spec() {
        assert_eq!(
            parse_gguf_repo_spec("unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M"),
            Some(("unsloth/Qwen3.5-0.8B-GGUF", "Q4_K_M"))
        );
        assert_eq!(
            parse_gguf_repo_spec("unsloth/Qwen3-0.6B-GGUF:UD-Q4_K_XL"),
            Some(("unsloth/Qwen3-0.6B-GGUF", "UD-Q4_K_XL"))
        );
        assert_eq!(
            parse_gguf_repo_spec("org/repo:model-Q4_K_M.gguf"),
            Some(("org/repo", "model-Q4_K_M.gguf"))
        );
        assert_eq!(parse_gguf_repo_spec("C:\\path\\model.gguf"), None);
        assert_eq!(parse_gguf_repo_spec("D:/path/model.gguf"), None);
        assert_eq!(parse_gguf_repo_spec("./local:tag"), None);
        assert_eq!(parse_gguf_repo_spec("org/repo:../evil.gguf"), None);
        assert_eq!(parse_gguf_repo_spec("org/repo:"), None);

        let files = [
            "Qwen3.5-0.8B-Q4_K_M.gguf",
            "Qwen3.5-0.8B-Q4_K_S.gguf",
            "Qwen3.5-0.8B-UD-Q4_K_XL.gguf",
            "Qwen3.5-0.8B-BF16.gguf",
            "mmproj-F16.gguf",
            "Qwen3.5-27B-Q8_0-00001-of-00002.gguf",
        ];
        assert_eq!(
            select_gguf_file(files.iter().copied(), "Q4_K_M").unwrap(),
            "Qwen3.5-0.8B-Q4_K_M.gguf"
        );
        assert_eq!(
            select_gguf_file(files.iter().copied(), "UD-Q4_K_XL").unwrap(),
            "Qwen3.5-0.8B-UD-Q4_K_XL.gguf"
        );
        assert_eq!(
            select_gguf_file(files.iter().copied(), "Q4_K_S.gguf").unwrap(),
            "Qwen3.5-0.8B-Q4_K_S.gguf"
        );
        assert_eq!(
            select_gguf_file(files.iter().copied(), "mmproj-F16.gguf").unwrap(),
            "mmproj-F16.gguf"
        );
        let ambig = select_gguf_file(files.iter().copied(), "Q4_K").unwrap_err().to_string();
        assert!(ambig.contains("ambiguous"), "unexpected error: {ambig}");
        let split_incomplete = select_gguf_files(files.iter().copied(), "00001-of-00002")
            .unwrap_err()
            .to_string();
        assert!(
            split_incomplete.contains("Incomplete split GGUF"),
            "unexpected error: {split_incomplete}"
        );
        let full_split_files = [
            "Qwen3.5-27B-Q4_K_M-00001-of-00002.gguf",
            "Qwen3.5-27B-Q4_K_M-00002-of-00002.gguf",
        ];
        assert_eq!(
            select_gguf_files(full_split_files.iter().copied(), "Q4_K_M").unwrap(),
            vec![
                "Qwen3.5-27B-Q4_K_M-00001-of-00002.gguf",
                "Qwen3.5-27B-Q4_K_M-00002-of-00002.gguf"
            ]
        );
        let missing_err = select_gguf_file(files.iter().copied(), "Q9_K")
            .unwrap_err()
            .to_string();
        assert!(missing_err.contains("Available files"), "unexpected error: {missing_err}");
    }

    #[test]
    fn download_gguf_repo_resume_and_offline() {
        let _guard = ENV_LOCK.lock().unwrap();
        let cache = temp_dir("gguf-cache");
        let commit = "abcdef0123456789abcdef0123456789abcdef01";
        let gguf_name = "Tiny-Q4_K_M.gguf";
        let gguf_bytes = b"GGUF\x03\x00\x00\x00payload-bytes-for-resume-check-12345".to_vec();
        let gguf_sha = hex::encode(Sha256::digest(&gguf_bytes));
        let meta = serde_json::json!({
            "sha": commit,
            "siblings": [
                { "rfilename": "mmproj-F16.gguf", "size": 16 },
                {
                    "rfilename": gguf_name,
                    "lfs": { "size": gguf_bytes.len(), "sha256": gguf_sha }
                },
                { "rfilename": "Tiny-Q8_0.gguf", "size": 32 }
            ]
        });
        let mut routes = BTreeMap::new();
        routes.insert(
            "/api/models/org/gguf-repo/revision/main".to_string(),
            (200, serde_json::to_vec(&meta).unwrap()),
        );
        routes.insert(
            format!("/org/gguf-repo/resolve/{commit}/{gguf_name}"),
            (200, gguf_bytes.clone()),
        );
        let (endpoint, handle) = spawn_mock_server(routes);
        env::set_var("HF_ENDPOINT", &endpoint);
        env::remove_var("HF_HUB_OFFLINE");

        let partial_dir = cache.join("org--gguf-repo").join(commit);
        fs::create_dir_all(&partial_dir).unwrap();
        fs::write(partial_dir.join(format!("{gguf_name}.part")), &gguf_bytes[..12]).unwrap();

        let (resolved, label, rev) =
            resolve_model("org/gguf-repo:Q4_K_M", None, Some(&cache), None).unwrap();
        assert_eq!(label.as_deref(), Some("org/gguf-repo:Q4_K_M"));
        assert_eq!(rev.as_deref(), Some(commit));
        assert!(resolved.is_file());
        assert_eq!(resolved.file_name().and_then(|n| n.to_str()), Some(gguf_name));
        assert_eq!(fs::read(&resolved).unwrap(), gguf_bytes);

        let hit = download_model("org/gguf-repo:Q4_K_M", "main", Some(&cache), None, None).unwrap();
        assert!(hit.cached);

        env::set_var("HF_HUB_OFFLINE", "1");
        let offline =
            download_model("org/gguf-repo:Q4_K_M", "main", Some(&cache), None, None).unwrap();
        assert!(offline.cached);
        assert_eq!(PathBuf::from(&offline.path), resolved);
        env::remove_var("HF_HUB_OFFLINE");
        env::remove_var("HF_ENDPOINT");

        stop_mock_server(&endpoint, handle);
        let _ = fs::remove_dir_all(&cache);
    }
}
