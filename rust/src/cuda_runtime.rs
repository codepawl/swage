//! Automatic SHA-256-verified CUDA runtime downloader and cache.
//!
//! When `swage_native.dll` / `libswage_native.so` cannot locate `cublas` /
//! `cublasLt` (or `cudart`) locally, this module downloads only the matching
//! official NVIDIA PyPI redistributable wheel into `<cache>/cuda-rt/cu<major>`,
//! verifies its SHA-256 digest while streaming, extracts only the needed shared
//! libraries atomically, and deletes the temporary wheel immediately.

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use zip::ZipArchive;

const DEFAULT_PYPI_ENDPOINT: &str = "https://pypi.org";
const USER_AGENT: &str = "swage-cuda";
const STREAM_CHUNK_BYTES: usize = 1024 * 1024;
const PROGRESS_STEP_BYTES: u64 = 32 * 1024 * 1024;
const SUPPORTED_MAJORS: [u32; 2] = [13, 12];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeRequirement {
    pub major: u32,
    pub libraries: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedWheel {
    pub filename: String,
    pub version: String,
    pub url: String,
    pub sha256: String,
    pub size: Option<u64>,
}

struct PackageRequest {
    package_name: &'static str,
    libraries: Vec<String>,
}

fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

/// Inspect raw binary bytes to detect required CUDA runtime major version and libraries.
pub fn detect_runtime_requirement_from_bytes(
    bytes: &[u8],
    is_windows: bool,
) -> Option<RuntimeRequirement> {
    for major in SUPPORTED_MAJORS {
        let (cublas_name, cublas_lt_name, cudart_name) = if is_windows {
            (
                format!("cublas64_{major}.dll"),
                format!("cublasLt64_{major}.dll"),
                format!("cudart64_{major}.dll"),
            )
        } else {
            (
                format!("libcublas.so.{major}"),
                format!("libcublasLt.so.{major}"),
                format!("libcudart.so.{major}"),
            )
        };
        let has_cublas = contains_ascii_case_insensitive(bytes, cublas_name.as_bytes());
        let has_cublas_lt = contains_ascii_case_insensitive(bytes, cublas_lt_name.as_bytes());
        let has_cudart = contains_ascii_case_insensitive(bytes, cudart_name.as_bytes());
        if has_cublas || has_cublas_lt || has_cudart {
            let mut libraries = Vec::new();
            if has_cudart {
                libraries.push(cudart_name);
            }
            if has_cublas || has_cublas_lt {
                // Preload order: cublasLt before cublas.
                libraries.push(cublas_lt_name);
                libraries.push(cublas_name);
            }
            return Some(RuntimeRequirement { major, libraries });
        }
    }
    None
}

pub fn detect_runtime_requirement(library_path: &Path) -> Option<RuntimeRequirement> {
    let bytes = fs::read(library_path).ok()?;
    detect_runtime_requirement_from_bytes(&bytes, cfg!(windows))
}

pub fn cache_root_dir() -> PathBuf {
    if let Some(override_dir) = env::var_os("SWAGE_CACHE_DIR") {
        if !override_dir.is_empty() {
            return PathBuf::from(override_dir);
        }
    }
    let root_var = if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "XDG_CACHE_HOME"
    };
    let root = env::var_os(root_var)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            home.join(".cache")
        });
    root.join("swage")
}

pub fn default_cuda_runtime_dir(major: u32) -> PathBuf {
    cache_root_dir().join("cuda-rt").join(format!("cu{major}"))
}

pub fn auto_fetch_disabled() -> bool {
    let no_auto = matches!(
        env::var("SWAGE_NO_AUTO_CUDA")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    );
    no_auto || crate::hub::is_offline()
}

fn pypi_endpoint() -> String {
    env::var("SWAGE_PYPI_ENDPOINT")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_PYPI_ENDPOINT.to_string())
        .trim_end_matches('/')
        .to_string()
}

fn has_all_libraries(directory: &Path, libraries: &[String]) -> bool {
    directory.is_dir()
        && libraries.iter().all(|name| {
            let candidate = directory.join(name);
            fs::metadata(&candidate)
                .map(|meta| meta.is_file() && meta.len() > 0)
                .unwrap_or(false)
        })
}

pub fn cached_runtime_dir(requirement: &RuntimeRequirement) -> Option<PathBuf> {
    let directory = default_cuda_runtime_dir(requirement.major);
    if has_all_libraries(&directory, &requirement.libraries) {
        Some(directory)
    } else {
        None
    }
}

fn package_requests(requirement: &RuntimeRequirement) -> Vec<PackageRequest> {
    let mut cudart_libs = Vec::new();
    let mut cublas_libs = Vec::new();
    for library_name in &requirement.libraries {
        let lower = library_name.to_ascii_lowercase();
        if lower.contains("cudart") {
            cudart_libs.push(library_name.clone());
        } else if lower.contains("cublas") {
            cublas_libs.push(library_name.clone());
        }
    }
    let mut requests = Vec::new();
    if !cudart_libs.is_empty() {
        let package_name = if requirement.major == 12 {
            "nvidia-cuda-runtime-cu12"
        } else {
            "nvidia-cuda-runtime"
        };
        requests.push(PackageRequest {
            package_name,
            libraries: cudart_libs,
        });
    }
    if !cublas_libs.is_empty() {
        let package_name = if requirement.major == 12 {
            "nvidia-cublas-cu12"
        } else {
            "nvidia-cublas"
        };
        requests.push(PackageRequest {
            package_name,
            libraries: cublas_libs,
        });
    }
    requests
}

fn parse_stable_version(version_text: &str) -> Option<Vec<u64>> {
    if version_text.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for segment in version_text.split('.') {
        if segment.is_empty() || !segment.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        parts.push(segment.parse::<u64>().ok()?);
    }
    Some(parts)
}

fn wheel_platform_rank(filename: &str, is_windows: bool) -> Option<u32> {
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".whl") {
        return None;
    }
    if is_windows {
        if lower.ends_with("-win_amd64.whl") {
            Some(10)
        } else {
            None
        }
    } else if lower.contains("manylinux") && lower.contains("x86_64") && !lower.contains("aarch64")
    {
        if lower.contains("manylinux_2_27_x86_64") {
            Some(30)
        } else if lower.contains("manylinux_2_17_x86_64") || lower.contains("manylinux2014_x86_64")
        {
            Some(20)
        } else {
            Some(10)
        }
    } else {
        None
    }
}

pub fn select_pypi_wheel(
    metadata: &Value,
    is_windows: bool,
    expected_major: u32,
) -> Result<SelectedWheel> {
    let releases = metadata
        .get("releases")
        .and_then(Value::as_object)
        .context("PyPI metadata is missing releases")?;
    let mut best: Option<(Vec<u64>, u32, SelectedWheel)> = None;
    for (version_text, files_value) in releases {
        let Some(version_parts) = parse_stable_version(version_text) else {
            continue;
        };
        if version_parts.first().copied() != Some(expected_major as u64) {
            continue;
        }
        let Some(files) = files_value.as_array() else {
            continue;
        };
        for file_entry in files {
            if file_entry
                .get("yanked")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                continue;
            }
            if file_entry.get("packagetype").and_then(Value::as_str) != Some("bdist_wheel") {
                continue;
            }
            let Some(filename) = file_entry.get("filename").and_then(Value::as_str) else {
                continue;
            };
            let Some(platform_rank) = wheel_platform_rank(filename, is_windows) else {
                continue;
            };
            let Some(url) = file_entry.get("url").and_then(Value::as_str) else {
                continue;
            };
            let Some(sha256) = file_entry
                .get("digests")
                .and_then(|digests| digests.get("sha256"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            if sha256.len() != 64 || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                continue;
            }
            let size = file_entry.get("size").and_then(Value::as_u64);
            let candidate = SelectedWheel {
                filename: filename.to_string(),
                version: version_text.clone(),
                url: url.to_string(),
                sha256: sha256.to_ascii_lowercase(),
                size,
            };
            let replace = match &best {
                None => true,
                Some((best_version, best_rank, best_wheel)) => {
                    (&version_parts, platform_rank, &candidate.filename)
                        > (best_version, *best_rank, &best_wheel.filename)
                }
            };
            if replace {
                best = Some((version_parts.clone(), platform_rank, candidate));
            }
        }
    }
    best.map(|(_, _, wheel)| wheel).with_context(|| {
        format!(
            "No matching CUDA {expected_major} wheel found in PyPI metadata for this platform"
        )
    })
}

fn build_http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .user_agent(USER_AGENT)
        .build()
}

fn safe_temp_wheel_name(filename: &str) -> Result<String> {
    let basename = Path::new(filename)
        .file_name()
        .and_then(|part| part.to_str())
        .context("Invalid wheel filename")?;
    if basename != filename || basename.contains(['/', '\\', ':']) || basename.contains("..") {
        bail!("Unsafe wheel filename: {filename:?}");
    }
    Ok(format!("{basename}.tmp"))
}

fn verify_file_sha256(path: &Path, expected_sha256: &str, label: &str) -> Result<()> {
    let mut file =
        File::open(path).with_context(|| format!("Failed to open {} for SHA-256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    let actual_sha256 = hex::encode(hasher.finalize());
    if actual_sha256 != expected_sha256 {
        let _ = fs::remove_file(path);
        bail!(
            "SHA-256 mismatch for {label}: expected {expected_sha256}, got {actual_sha256}"
        );
    }
    Ok(())
}

fn download_wheel_with_sha256(
    agent: &ureq::Agent,
    wheel: &SelectedWheel,
    temp_path: &Path,
) -> Result<()> {
    const MAX_ATTEMPTS: usize = 4;
    let mut last_error: Option<anyhow::Error> = None;
    for attempt in 1..=MAX_ATTEMPTS {
        let existing_bytes = fs::metadata(temp_path).map(|meta| meta.len()).unwrap_or(0);
        if let Some(expected_total) = wheel.size.filter(|value| *value > 0) {
            if existing_bytes == expected_total {
                verify_file_sha256(temp_path, &wheel.sha256, &wheel.filename)?;
                return Ok(());
            }
            if existing_bytes > expected_total {
                let _ = fs::remove_file(temp_path);
            }
        }
        let resume_offset = fs::metadata(temp_path).map(|meta| meta.len()).unwrap_or(0);
        let mut request = agent.get(&wheel.url);
        if resume_offset > 0 {
            request = request.set("Range", &format!("bytes={resume_offset}-"));
        }
        let response = match request.call() {
            Ok(resp) => resp,
            Err(error) => {
                last_error = Some(anyhow::Error::new(error).context(format!(
                    "Failed to download {} (attempt {attempt}/{MAX_ATTEMPTS})",
                    wheel.url
                )));
                if attempt < MAX_ATTEMPTS {
                    std::thread::sleep(Duration::from_secs(1u64 << (attempt - 1)));
                }
                continue;
            }
        };
        let status = response.status();
        let append_mode = resume_offset > 0 && status == 206;
        let expected_total = if append_mode {
            response
                .header("Content-Range")
                .and_then(|header| header.rsplit('/').next())
                .and_then(|tail| tail.parse::<u64>().ok())
                .or(wheel.size)
        } else {
            response
                .header("Content-Length")
                .and_then(|header| header.parse::<u64>().ok())
                .or(wheel.size)
        };
        let mut downloaded = if append_mode { resume_offset } else { 0 };
        let mut output = if append_mode {
            fs::OpenOptions::new()
                .append(true)
                .open(temp_path)
                .with_context(|| format!("Failed to append {}", temp_path.display()))?
        } else {
            File::create(temp_path)
                .with_context(|| format!("Failed to create {}", temp_path.display()))?
        };
        let mut reader = response.into_reader();
        let mut buffer = vec![0u8; STREAM_CHUNK_BYTES];
        let mut next_report: u64 = downloaded.saturating_add(PROGRESS_STEP_BYTES);
        let mut stream_error: Option<anyhow::Error> = None;
        loop {
            match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => {
                    output.write_all(&buffer[..count])?;
                    downloaded += count as u64;
                    if downloaded >= next_report {
                        let done_mb = downloaded as f64 / (1024.0 * 1024.0);
                        if let Some(total) = expected_total.filter(|value| *value > 0) {
                            let total_mb = total as f64 / (1024.0 * 1024.0);
                            let percent = (downloaded as f64 * 100.0) / (total as f64);
                            let _ = writeln!(
                                io::stderr(),
                                "[swage] Downloading {}: {:.1} / {:.1} MB ({:.0}%)",
                                wheel.filename,
                                done_mb,
                                total_mb,
                                percent
                            );
                        } else {
                            let _ = writeln!(
                                io::stderr(),
                                "[swage] Downloading {}: {:.1} MB",
                                wheel.filename,
                                done_mb
                            );
                        }
                        next_report = downloaded.saturating_add(PROGRESS_STEP_BYTES);
                    }
                }
                Err(error) => {
                    stream_error = Some(anyhow::Error::new(error).context(format!(
                        "Failed while reading {} (attempt {attempt}/{MAX_ATTEMPTS})",
                        wheel.filename
                    )));
                    break;
                }
            }
        }
        output.flush()?;
        drop(output);
        if let Some(error) = stream_error {
            last_error = Some(error);
            if attempt < MAX_ATTEMPTS {
                std::thread::sleep(Duration::from_secs(1u64 << (attempt - 1)));
            }
            continue;
        }
        if let Some(total) = expected_total.filter(|value| *value > 0) {
            if downloaded < total {
                last_error = Some(anyhow::anyhow!(
                    "Truncated download for {} ({downloaded}/{total} bytes, attempt {attempt}/{MAX_ATTEMPTS})",
                    wheel.filename
                ));
                if attempt < MAX_ATTEMPTS {
                    std::thread::sleep(Duration::from_secs(1u64 << (attempt - 1)));
                }
                continue;
            }
        }
        verify_file_sha256(temp_path, &wheel.sha256, &wheel.filename)?;
        return Ok(());
    }
    Err(last_error.unwrap_or_else(|| {
        anyhow::anyhow!("Failed to download {} after {MAX_ATTEMPTS} attempts", wheel.filename)
    }))
}

fn extract_wanted_libraries(
    wheel_path: &Path,
    cache_dir: &Path,
    wanted_libraries: &[String],
) -> Result<()> {
    let archive_file = File::open(wheel_path)
        .with_context(|| format!("Failed to open {}", wheel_path.display()))?;
    let mut archive = ZipArchive::new(archive_file)
        .with_context(|| format!("Invalid zip wheel {}", wheel_path.display()))?;
    let mut extracted = Vec::new();
    for entry_index in 0..archive.len() {
        let mut entry = archive.by_index(entry_index)?;
        if !entry.is_file() {
            continue;
        }
        let entry_name = entry.name().replace('\\', "/");
        let Some(basename) = entry_name.rsplit('/').next() else {
            continue;
        };
        if !wanted_libraries
            .iter()
            .any(|wanted| wanted.eq_ignore_ascii_case(basename))
        {
            continue;
        }
        let canonical_name = wanted_libraries
            .iter()
            .find(|wanted| wanted.eq_ignore_ascii_case(basename))
            .cloned()
            .unwrap_or_else(|| basename.to_string());
        let final_path = cache_dir.join(&canonical_name);
        let part_path = cache_dir.join(format!("{canonical_name}.part"));
        let copy_result = (|| -> Result<()> {
            let mut destination = File::create(&part_path)?;
            io::copy(&mut entry, &mut destination)?;
            destination.flush()?;
            drop(destination);
            fs::rename(&part_path, &final_path)?;
            Ok(())
        })();
        if let Err(error) = copy_result {
            let _ = fs::remove_file(&part_path);
            return Err(error);
        }
        extracted.push(canonical_name);
    }
    let missing: Vec<&String> = wanted_libraries
        .iter()
        .filter(|name| !extracted.iter().any(|done| done == *name))
        .collect();
    if !missing.is_empty() {
        bail!(
            "Wheel {} did not contain expected CUDA libraries: {:?}",
            wheel_path.display(),
            missing
        );
    }
    Ok(())
}

fn ensure_cuda_runtime_in_dir(
    requirement: &RuntimeRequirement,
    cache_dir: &Path,
    endpoint: &str,
    is_windows: bool,
) -> Result<PathBuf> {
    if has_all_libraries(cache_dir, &requirement.libraries) {
        return Ok(cache_dir.to_path_buf());
    }
    fs::create_dir_all(cache_dir)
        .with_context(|| format!("Failed to create cache dir {}", cache_dir.display()))?;
    let agent = build_http_agent();
    let endpoint_clean = endpoint.trim_end_matches('/');
    for request in package_requests(requirement) {
        if has_all_libraries(cache_dir, &request.libraries) {
            continue;
        }
        let metadata_url = format!("{endpoint_clean}/pypi/{}/json", request.package_name);
        let metadata: Value = agent
            .get(&metadata_url)
            .call()
            .with_context(|| format!("Failed to fetch PyPI metadata from {metadata_url}"))?
            .into_json()
            .with_context(|| format!("Invalid JSON metadata from {metadata_url}"))?;
        let wheel = select_pypi_wheel(&metadata, is_windows, requirement.major)?;
        let temp_name = safe_temp_wheel_name(&wheel.filename)?;
        let temp_path = cache_dir.join(temp_name);
        let _ = writeln!(
            io::stderr(),
            "[swage] Fetching {} {} ({})...",
            request.package_name,
            wheel.version,
            wheel
                .size
                .map(|bytes| format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0)))
                .unwrap_or_else(|| "unknown size".to_string())
        );
        let download_result = download_wheel_with_sha256(&agent, &wheel, &temp_path);
        if let Err(error) = download_result {
            let _ = fs::remove_file(&temp_path);
            return Err(error);
        }
        let extract_result = extract_wanted_libraries(&temp_path, cache_dir, &request.libraries);
        let _ = fs::remove_file(&temp_path);
        extract_result?;
    }
    if !has_all_libraries(cache_dir, &requirement.libraries) {
        bail!(
            "CUDA {} runtime cache at {} is incomplete after download",
            requirement.major,
            cache_dir.display()
        );
    }
    Ok(cache_dir.to_path_buf())
}

pub fn ensure_cuda_runtime(library_path: &Path) -> Result<PathBuf> {
    let requirement = detect_runtime_requirement(library_path).with_context(|| {
        format!(
            "Could not detect CUDA runtime version required by {}",
            library_path.display()
        )
    })?;
    let cache_dir = default_cuda_runtime_dir(requirement.major);
    if has_all_libraries(&cache_dir, &requirement.libraries) {
        return Ok(cache_dir);
    }
    if auto_fetch_disabled() {
        bail!(
            "CUDA {} runtime libraries ({}) are missing and auto-download is disabled (SWAGE_NO_AUTO_CUDA or HF_HUB_OFFLINE is set). Install CUDA Toolkit {} or unset those variables.",
            requirement.major,
            requirement.libraries.join(", "),
            requirement.major
        );
    }
    let _ = writeln!(
        io::stderr(),
        "[swage] CUDA {} runtime libraries not found locally. Downloading official NVIDIA wheels to {} (one-time cache, set SWAGE_NO_AUTO_CUDA=1 to disable).",
        requirement.major,
        cache_dir.display()
    );
    ensure_cuda_runtime_in_dir(&requirement, &cache_dir, &pypi_endpoint(), cfg!(windows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::thread;
    use zip::write::SimpleFileOptions;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "swage-cuda-rt-test-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_wheel_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let cursor = io::Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        let options = SimpleFileOptions::default();
        for (name, payload) in entries {
            writer.start_file(*name, options).unwrap();
            writer.write_all(payload).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn detect_runtime_requirement_windows_and_linux() {
        let win_bytes = b"MZ...\0CUBLAS64_13.DLL\0cublasLt64_13.dll\0";
        let win_req = detect_runtime_requirement_from_bytes(win_bytes, true).unwrap();
        assert_eq!(win_req.major, 13);
        assert_eq!(win_req.libraries, vec!["cublasLt64_13.dll", "cublas64_13.dll"]);

        let win12_bytes = b"MZ...\0cublas64_12.dll\0cudart64_12.dll\0";
        let win12_req = detect_runtime_requirement_from_bytes(win12_bytes, true).unwrap();
        assert_eq!(win12_req.major, 12);
        assert_eq!(
            win12_req.libraries,
            vec!["cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll"]
        );

        let linux_bytes = b"\x7fELF\0libcublas.so.12\0libcublasLt.so.12\0";
        let linux_req = detect_runtime_requirement_from_bytes(linux_bytes, false).unwrap();
        assert_eq!(linux_req.major, 12);
        assert_eq!(
            linux_req.libraries,
            vec!["libcublasLt.so.12", "libcublas.so.12"]
        );

        assert!(detect_runtime_requirement_from_bytes(b"plain text", true).is_none());
    }

    #[test]
    fn select_pypi_wheel_uses_numeric_version_and_skips_yanked() {
        let digest = "a".repeat(64);
        let metadata = serde_json::json!({
            "releases": {
                "12.9.2.10": [{
                    "filename": "nvidia_cublas-12.9.2.10-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/12.whl",
                    "yanked": false,
                    "digests": { "sha256": digest }
                }],
                "13.8.0.4": [{
                    "filename": "nvidia_cublas-13.8.0.4-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/13_8.whl",
                    "yanked": false,
                    "digests": { "sha256": digest }
                }],
                "13.11.0.59": [
                    {
                        "filename": "nvidia_cublas-13.11.0.59-py3-none-manylinux_2_27_x86_64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.invalid/13_11_linux.whl",
                        "yanked": false,
                        "digests": { "sha256": digest }
                    },
                    {
                        "filename": "nvidia_cublas-13.11.0.59-py3-none-manylinux_2_27_aarch64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.invalid/13_11_arm.whl",
                        "yanked": false,
                        "digests": { "sha256": digest }
                    },
                    {
                        "filename": "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.invalid/13_11_win.whl",
                        "yanked": false,
                        "digests": { "sha256": digest }
                    }
                ],
                "13.12.0.1": [{
                    "filename": "nvidia_cublas-13.12.0.1-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/13_12_yanked.whl",
                    "yanked": true,
                    "digests": { "sha256": digest }
                }],
                "13.13.0rc1": [{
                    "filename": "nvidia_cublas-13.13.0rc1-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/13_13_rc.whl",
                    "yanked": false,
                    "digests": { "sha256": digest }
                }]
            }
        });
        let win_wheel = select_pypi_wheel(&metadata, true, 13).unwrap();
        assert_eq!(win_wheel.version, "13.11.0.59");
        assert!(win_wheel.filename.ends_with("win_amd64.whl"));

        let linux_wheel = select_pypi_wheel(&metadata, false, 13).unwrap();
        assert_eq!(linux_wheel.version, "13.11.0.59");
        assert!(linux_wheel.filename.contains("manylinux_2_27_x86_64"));
    }

    #[test]
    fn download_extract_and_cache_hit_via_mock_pypi() {
        let wheel_bytes = build_wheel_bytes(&[
            ("nvidia/cu13/bin/x86_64/cublas64_13.dll", b"fake-cublas-13"),
            ("nvidia/cu13/bin/x86_64/cublasLt64_13.dll", b"fake-cublaslt-13"),
            ("nvidia/cu13/README.txt", b"should-not-be-extracted"),
        ]);
        let wheel_sha = hex::encode(Sha256::digest(&wheel_bytes));
        let wheel_name = "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl";
        let wheel_path = "/packages/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl";

        let server_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server_addr = server_listener.local_addr().unwrap();
        let endpoint = format!("http://{server_addr}");
        let metadata_body = serde_json::json!({
            "releases": {
                "13.11.0.59": [{
                    "filename": wheel_name,
                    "packagetype": "bdist_wheel",
                    "url": format!("{endpoint}{wheel_path}"),
                    "yanked": false,
                    "size": wheel_bytes.len(),
                    "digests": { "sha256": wheel_sha }
                }]
            }
        })
        .to_string();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        let wheel_bytes_clone = wheel_bytes.clone();
        let server_handle = thread::spawn(move || {
            for stream_result in server_listener.incoming().take(2) {
                let Ok(mut stream) = stream_result else {
                    break;
                };
                let mut request_buf = [0u8; 4096];
                let read_len = stream.read(&mut request_buf).unwrap_or(0);
                let request_text = String::from_utf8_lossy(&request_buf[..read_len]);
                let first_line = request_text.lines().next().unwrap_or("");
                hits_clone.fetch_add(1, Ordering::SeqCst);
                if first_line.contains(wheel_path) {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        wheel_bytes_clone.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(&wheel_bytes_clone);
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        metadata_body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(metadata_body.as_bytes());
                }
                let _ = stream.flush();
            }
        });

        let cache_dir = make_temp_dir("ok");
        let requirement = RuntimeRequirement {
            major: 13,
            libraries: vec![
                "cublasLt64_13.dll".to_string(),
                "cublas64_13.dll".to_string(),
            ],
        };
        let resolved = ensure_cuda_runtime_in_dir(&requirement, &cache_dir, &endpoint, true).unwrap();
        assert_eq!(resolved, cache_dir);
        assert_eq!(fs::read(cache_dir.join("cublas64_13.dll")).unwrap(), b"fake-cublas-13");
        assert_eq!(fs::read(cache_dir.join("cublasLt64_13.dll")).unwrap(), b"fake-cublaslt-13");
        assert!(!cache_dir.join("README.txt").exists());
        assert!(!cache_dir.join(format!("{wheel_name}.tmp")).exists());
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        server_handle.join().unwrap();

        // Second call must hit cache without touching HTTP at all.
        let cached = ensure_cuda_runtime_in_dir(&requirement, &cache_dir, "http://127.0.0.1:9", true).unwrap();
        assert_eq!(cached, cache_dir);
        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn rejects_corrupted_sha256_and_deletes_temp_wheel() {
        let wheel_bytes = build_wheel_bytes(&[
            ("nvidia/cu13/bin/x86_64/cublas64_13.dll", b"corrupt-payload"),
            ("nvidia/cu13/bin/x86_64/cublasLt64_13.dll", b"corrupt-lt"),
        ]);
        let wheel_name = "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl";
        let wheel_path = "/packages/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl";
        let bad_sha = "0".repeat(64);
        let server_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server_addr = server_listener.local_addr().unwrap();
        let endpoint = format!("http://{server_addr}");
        let metadata_body = serde_json::json!({
            "releases": {
                "13.11.0.59": [{
                    "filename": wheel_name,
                    "packagetype": "bdist_wheel",
                    "url": format!("{endpoint}{wheel_path}"),
                    "yanked": false,
                    "size": wheel_bytes.len(),
                    "digests": { "sha256": bad_sha }
                }]
            }
        })
        .to_string();
        let server_handle = thread::spawn(move || {
            for stream_result in server_listener.incoming().take(2) {
                let Ok(mut stream) = stream_result else {
                    break;
                };
                let mut request_buf = [0u8; 4096];
                let read_len = stream.read(&mut request_buf).unwrap_or(0);
                let request_text = String::from_utf8_lossy(&request_buf[..read_len]);
                let first_line = request_text.lines().next().unwrap_or("");
                if first_line.contains(wheel_path) {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        wheel_bytes.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(&wheel_bytes);
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        metadata_body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(metadata_body.as_bytes());
                }
                let _ = stream.flush();
            }
        });

        let cache_dir = make_temp_dir("badsha");
        let requirement = RuntimeRequirement {
            major: 13,
            libraries: vec![
                "cublasLt64_13.dll".to_string(),
                "cublas64_13.dll".to_string(),
            ],
        };
        let error = ensure_cuda_runtime_in_dir(&requirement, &cache_dir, &endpoint, true)
            .unwrap_err()
            .to_string();
        server_handle.join().unwrap();
        assert!(error.contains("SHA-256"), "unexpected error: {error}");
        assert!(!cache_dir.join(format!("{wheel_name}.tmp")).exists());
        assert!(!cache_dir.join("cublas64_13.dll").exists());
        assert!(!cache_dir.join("cublasLt64_13.dll").exists());
        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn resumes_truncated_wheel_download_with_range_and_verifies_sha256() {
        let wheel_bytes = build_wheel_bytes(&[
            ("nvidia/cu13/bin/x86_64/cublas64_13.dll", b"resumed-cublas-13"),
            ("nvidia/cu13/bin/x86_64/cublasLt64_13.dll", b"resumed-cublaslt-13"),
        ]);
        let wheel_sha = hex::encode(Sha256::digest(&wheel_bytes));
        let wheel_name = "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl";
        let wheel_path = "/packages/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl";
        let split_at = wheel_bytes.len() / 2;
        let server_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server_addr = server_listener.local_addr().unwrap();
        let endpoint = format!("http://{server_addr}");
        let metadata_body = serde_json::json!({
            "releases": {
                "13.11.0.59": [{
                    "filename": wheel_name,
                    "packagetype": "bdist_wheel",
                    "url": format!("{endpoint}{wheel_path}"),
                    "yanked": false,
                    "size": wheel_bytes.len(),
                    "digests": { "sha256": wheel_sha }
                }]
            }
        })
        .to_string();
        let range_seen = Arc::new(AtomicUsize::new(0));
        let range_seen_clone = Arc::clone(&range_seen);
        let wheel_bytes_clone = wheel_bytes.clone();
        let server_handle = thread::spawn(move || {
            for stream_result in server_listener.incoming().take(3) {
                let Ok(mut stream) = stream_result else {
                    break;
                };
                let mut request_buf = [0u8; 4096];
                let read_len = stream.read(&mut request_buf).unwrap_or(0);
                let request_text = String::from_utf8_lossy(&request_buf[..read_len]);
                let first_line = request_text.lines().next().unwrap_or("");
                if first_line.contains(wheel_path) {
                    let range_header = request_text
                        .lines()
                        .find(|line| line.to_ascii_lowercase().starts_with("range: bytes="));
                    if let Some(header_line) = range_header {
                        range_seen_clone.fetch_add(1, Ordering::SeqCst);
                        let start_text = header_line
                            .split('=')
                            .nth(1)
                            .unwrap_or("0-")
                            .trim_end_matches('-')
                            .trim();
                        let start: usize = start_text.parse().unwrap_or(0);
                        let rest = &wheel_bytes_clone[start..];
                        let end = wheel_bytes_clone.len() - 1;
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            wheel_bytes_clone.len(),
                            rest.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(rest);
                    } else {
                        let first_part = &wheel_bytes_clone[..split_at];
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            wheel_bytes_clone.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(first_part);
                    }
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        metadata_body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(metadata_body.as_bytes());
                }
                let _ = stream.flush();
            }
        });

        let cache_dir = make_temp_dir("resume");
        let requirement = RuntimeRequirement {
            major: 13,
            libraries: vec![
                "cublasLt64_13.dll".to_string(),
                "cublas64_13.dll".to_string(),
            ],
        };
        let resolved = ensure_cuda_runtime_in_dir(&requirement, &cache_dir, &endpoint, true).unwrap();
        server_handle.join().unwrap();
        assert_eq!(resolved, cache_dir);
        assert_eq!(range_seen.load(Ordering::SeqCst), 1);
        assert_eq!(
            fs::read(cache_dir.join("cublas64_13.dll")).unwrap(),
            b"resumed-cublas-13"
        );
        assert_eq!(
            fs::read(cache_dir.join("cublasLt64_13.dll")).unwrap(),
            b"resumed-cublaslt-13"
        );
        assert!(!cache_dir.join(format!("{wheel_name}.tmp")).exists());
        let _ = fs::remove_dir_all(&cache_dir);
    }
}
