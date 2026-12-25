//! Dynamic C ABI loader for `swage_native.dll` / `libswage_native.so`.

use std::env;
use std::ffi::{c_char, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{bail, Context, Result};
use libloading::{Library, Symbol};

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    pub const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    pub const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

    #[repr(C)]
    pub struct MemoryStatusEx {
        pub length: u32,
        pub memory_load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page_file: u64,
        pub avail_page_file: u64,
        pub total_virtual: u64,
        pub avail_virtual: u64,
        pub avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn SetDefaultDllDirectories(directory_flags: u32) -> i32;
        pub fn AddDllDirectory(new_directory: *const u16) -> *mut c_void;
        pub fn GetModuleHandleW(module_name: *const u16) -> *mut c_void;
        pub fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    pub fn wide_path(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    pub fn wide_str(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }
}

#[cfg(windows)]
pub fn system_memory_bytes() -> Option<(u64, u64)> {
    let mut status = win32::MemoryStatusEx {
        length: std::mem::size_of::<win32::MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    let ok = unsafe { win32::GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return None;
    }
    Some((status.avail_phys, status.total_phys))
}

#[cfg(not(windows))]
pub fn system_memory_bytes() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail: Option<u64> = None;
    let mut total: Option<u64> = None;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let Some(first) = rest.split_whitespace().next() else {
            continue;
        };
        let Ok(kib) = first.parse::<u64>() else {
            continue;
        };
        match key {
            "MemAvailable" => avail = Some(kib.saturating_mul(1024)),
            "MemTotal" => total = Some(kib.saturating_mul(1024)),
            _ => {}
        }
    }
    Some((avail?, total?))
}

#[cfg(windows)]
const LIB_FILENAME: &str = "swage_native.dll";
#[cfg(not(windows))]
const LIB_FILENAME: &str = "libswage_native.so";

pub type FnLmIdentity = unsafe extern "C" fn(*mut i32) -> *const c_char;
pub type FnLmHasVendor = unsafe extern "C" fn() -> i32;
pub type FnLmSupportsQkNorm = unsafe extern "C" fn() -> i32;
pub type FnLmGpuMemory = unsafe extern "C" fn(*mut usize, *mut usize) -> *const c_char;
pub type FnLmEmbeddingWindowRows = unsafe extern "C" fn() -> i32;
pub type FnLmCreateV13 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    usize,
    i32,
    *const f32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *mut c_void,
    i32,
    i32,
    i32,
    f32,
    i32,
    i32,
    i32,
    i32,
) -> *const c_char;
pub type FnLmSetLoraEnabled = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnLmDecodeGraphActive = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnLmCreateV12 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    usize,
    i32,
    *const f32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *mut c_void,
    i32,
    i32,
    i32,
    f32,
    i32,
    i32,
    i32,
) -> *const c_char;
pub type FnLmCreateV11 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    usize,
    i32,
    *const f32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *mut c_void,
    i32,
    i32,
    i32,
    f32,
    i32,
    i32,
) -> *const c_char;
pub type FnLmCreateV10 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    usize,
    i32,
    *const f32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *mut c_void,
    i32,
    i32,
    i32,
    f32,
    i32,
) -> *const c_char;
pub type FnLmCreateV9 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    usize,
    i32,
    *const f32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *mut c_void,
    i32,
    i32,
    i32,
    f32,
) -> *const c_char;
pub type FnLmCreateV8 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    usize,
    i32,
    *const f32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *mut c_void,
    i32,
    i32,
) -> *const c_char;
pub type FnLmCreateV7 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    usize,
    i32,
    *const f32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *mut c_void,
) -> *const c_char;
pub type FnLmEmbeddingSource =
    unsafe extern "C" fn(*mut c_void, *const c_char, i64) -> *const c_char;
pub type FnLmTableSlice =
    unsafe extern "C" fn(*mut c_void, i32, *const c_void, i32, i32) -> *const c_char;
pub type FnLmTensorV2 =
    unsafe extern "C" fn(*mut c_void, i32, *mut c_void, i32, i32, i32) -> *const c_char;
pub type FnLmPackedV2 =
    unsafe extern "C" fn(*mut c_void, *mut c_void, usize, i32) -> *const c_char;
pub type FnLmCheckBase = unsafe extern "C" fn(*mut c_void) -> *const c_char;
pub type FnLmNf4Count = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnLmMemory = unsafe extern "C" fn(*mut c_void, *mut usize);
pub type FnLmSdpa = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *mut i32,
    *mut f32,
    *mut f32,
    *mut usize,
    *mut usize,
) -> *const c_char;
pub type FnLmProfile = unsafe extern "C" fn(*mut c_void, *mut f64) -> i32;
pub type FnLmTuneV2 = unsafe extern "C" fn(
    *mut c_void,
    *mut i32,
    i32,
    *mut i32,
    *mut i32,
    *mut i32,
) -> *const c_char;
pub type FnLmBatch =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32, *mut f32) -> *const c_char;
pub type FnLmGroupV1 = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    i32,
    f32,
    f32,
    *mut f32,
    *mut f32,
) -> *const c_char;
pub type FnLmLogitsAt =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnLmTrainableSlice =
    unsafe extern "C" fn(*mut c_void, i32, *mut f32, i32, i32) -> *const c_char;
pub type FnLmPrefill =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnLmPrefillAppend =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnLmDecodeStep =
    unsafe extern "C" fn(*mut c_void, i32, *mut f32) -> *const c_char;
pub type FnLmDecodeStepAppendTap =
    unsafe extern "C" fn(*mut c_void, i32, *mut f32) -> *const c_char;
pub type FnLmVerifyStep =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnLmVerifyStepGreedy =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut i32) -> *const c_char;
pub type FnLmKvTruncate = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnLmKvLen = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnLmSetTapLayers =
    unsafe extern "C" fn(*mut c_void, *const i32, i32) -> *const c_char;
pub type FnDflashCreate = unsafe extern "C" fn(
    *mut *mut c_void,
    *mut c_void,
    *const i32,
    *const f32,
    f32,
    i32,
) -> *const c_char;
pub type FnDflashLoadTensor = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    i32,
    *const c_void,
    i32,
    i32,
) -> *const c_char;
pub type FnDflashLoadTensorMerged = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    i32,
    *const c_void,
    i32,
    i32,
    *const f32,
    *const f32,
    i32,
    f32,
) -> *const c_char;
pub type FnDflashReset = unsafe extern "C" fn(*mut c_void) -> *const c_char;
pub type FnDflashIngestCtx =
    unsafe extern "C" fn(*mut c_void, *mut c_void, i32) -> *const c_char;
pub type FnDflashKvLen = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnDflashStep = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    i32,
    *const i32,
    i32,
    *mut i32,
    *mut f32,
) -> *const c_char;
pub type FnDflashDraftAndVerifyGreedy = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    *mut i32,
    *mut i32,
) -> *const c_char;
pub type FnDflashInitLora =
    unsafe extern "C" fn(*mut c_void, *mut c_void, i32, f32, i32) -> *const c_char;
pub type FnDflashLoraCount = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnDflashLoraSlice =
    unsafe extern "C" fn(*mut c_void, *mut c_void, i32, *mut f32, i32, i32) -> *const c_char;
pub type FnDflashLoraGradSlice =
    unsafe extern "C" fn(*mut c_void, *mut c_void, i32, *mut f32, i32) -> *const c_char;
pub type FnDflashZeroGrad = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char;
pub type FnDflashTrainStep = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    i32,
    *const i32,
    i32,
    *const i32,
    *const i32,
    *const f32,
    i32,
    f32,
    i32,
    *mut f32,
    *mut i32,
    *mut i32,
) -> *const c_char;
pub type FnDflashOptimizerStep =
    unsafe extern "C" fn(*mut c_void, *mut c_void, f32, f32, f32, *mut f32) -> *const c_char;
pub type FnDflashClose = unsafe extern "C" fn(*mut c_void);
pub type FnQwen35Create = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    *const i32,
    *const f32,
    f32,
    i32,
    i32,
    i32,
) -> *const c_char;
pub type FnQwen35CreateV2 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    *const i32,
    *const f32,
    f32,
    i32,
    i32,
    i32,
    i32,
) -> *const c_char;
pub type FnQwen35CreateV3 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    *const i32,
    *const f32,
    f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
) -> *const c_char;
pub type FnQwen35LoadExpertTensor = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    *const c_void,
    usize,
    i32,
) -> *const c_char;
pub type FnQwen35LoadExpertBatch = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    usize,
    i32,
) -> *const c_char;
pub type FnQwen35MoeCacheStats =
    unsafe extern "C" fn(*mut c_void, *mut u64, *mut u64, *mut i32) -> *const c_char;
pub type FnQwen35LoadTensor =
    unsafe extern "C" fn(*mut c_void, *const c_char, *const c_void, usize, i32) -> *const c_char;
pub type FnLmSetCausal = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnLmPrefillStage = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const f32,
    i32,
    i32,
    i32,
    i32,
    *mut f32,
    *mut f32,
) -> *const c_char;
pub type FnSwageSgemmNt =
    unsafe extern "C" fn(i32, i32, i32, *const f32, *const f32, *mut f32) -> *const c_char;
pub type FnSwageDeviceCount = unsafe extern "C" fn() -> i32;
pub type FnSwageSetDevice = unsafe extern "C" fn(i32) -> i32;
pub type FnSwageDeviceInfo = unsafe extern "C" fn(i32, *mut c_char, usize) -> *const c_char;
pub type FnSwagePeerCopy =
    unsafe extern "C" fn(i32, *mut f32, i32, *const f32, usize) -> *const c_char;
pub type FnQwen35Prefill =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnQwen35PrefillAppend =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnQwen35PrefillSnap = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    i32,
    i32,
    *mut c_void,
    usize,
    *mut f32,
) -> *const c_char;
pub type FnQwen35DecodeStep =
    unsafe extern "C" fn(*mut c_void, i32, *mut f32) -> *const c_char;
pub type FnQwen35BatchFork = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnQwen35DecodeBatch =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnQwen35BatchLoadSlot = unsafe extern "C" fn(*mut c_void, i32, i32) -> *const c_char;
pub type FnQwen35BatchSaveSlot = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnQwen35DecodeBatchRagged = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    i32,
    *mut f32,
) -> *const c_char;
pub type FnQwen35StateBytes =
    unsafe extern "C" fn(*mut c_void, i32, i32, i32, *mut usize) -> *const c_char;
pub type FnQwen35StateSave = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    usize,
    i32,
    *mut i32,
    *mut i32,
) -> *const c_char;
pub type FnQwen35StateRestore = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    usize,
    i32,
    i32,
    i32,
) -> *const c_char;
pub type FnLmKvSnapshotBytes =
    unsafe extern "C" fn(*mut c_void, i32, *mut usize) -> *const c_char;
pub type FnLmKvSnapshotSave =
    unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *mut i32) -> *const c_char;
pub type FnLmKvSnapshotRestore =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> *const c_char;
pub type FnQwen35KvLen = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnQwen35HasMtp = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnQwen35MtpStepGreedy =
    unsafe extern "C" fn(*mut c_void, i32, i32, *mut i32, *mut i32, *mut i32) -> *const c_char;
pub type FnQwen35MtpDraftLogits =
    unsafe extern "C" fn(*mut c_void, i32, i32, *mut f32) -> *const c_char;
pub type FnQwen35VerifyStepLogits =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnQwen35MtpCommit =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, i32) -> *const c_char;
pub type FnQwen35Reset = unsafe extern "C" fn(*mut c_void) -> *const c_char;
pub type FnQwen35InitLora =
    unsafe extern "C" fn(*mut c_void, i32, f32, i32, u64) -> *const c_char;
pub type FnQwen35SetLoraEnabled = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnQwen35LoraCount = unsafe extern "C" fn(*mut c_void) -> i32;
pub type FnQwen35LoraSlice =
    unsafe extern "C" fn(*mut c_void, i32, *mut f32, i32, i32) -> *const c_char;
pub type FnQwen35LoraGradSlice =
    unsafe extern "C" fn(*mut c_void, i32, *mut f32, i32) -> *const c_char;
pub type FnQwen35ZeroGrad = unsafe extern "C" fn(*mut c_void) -> *const c_char;
pub type FnQwen35TrainSftStep = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    i32,
    f32,
    i32,
    *mut f32,
    *mut i32,
) -> *const c_char;
pub type FnQwen35TrainSftStepPacked = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    i32,
    f32,
    i32,
    *mut f32,
    *mut i32,
) -> *const c_char;
pub type FnQwen35OptimState =
    unsafe extern "C" fn(*mut c_void, *mut f32, *mut f32, i32, *mut i32, i32) -> *const c_char;
pub type FnQwen35TokenLogprobs =
    unsafe extern "C" fn(*mut c_void, *const i32, *const i32, i32, *mut f32) -> *const c_char;
pub type FnQwen35TrainGrpoSeq = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    *const f32,
    *const f32,
    i32,
    f32,
    f32,
    f32,
    f32,
    *mut f32,
    *mut f32,
    *mut f32,
) -> *const c_char;
pub type FnQwen35TrainGrpoSeqV2 = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    *const f32,
    *const f32,
    i32,
    f32,
    f32,
    f32,
    i32,
    i32,
    f32,
    f32,
    f32,
    *mut f32,
    *mut f32,
    *mut f32,
) -> *const c_char;
pub type FnQwen35OptimizerStep =
    unsafe extern "C" fn(*mut c_void, f32, f32, f32, *mut f32) -> *const c_char;
pub type FnQwen35Close = unsafe extern "C" fn(*mut c_void);
pub type FnLmLogprob =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f64) -> *const c_char;
pub type FnLmDpoGroup = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const i32,
    *const f64,
    *const f64,
    i32,
    f32,
    f32,
    f32,
    *mut f64,
    *mut f32,
) -> *const c_char;
pub type FnLmTokenLogprobs =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnLmGrpoGroup = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const f32,
    *const f32,
    *const f32,
    i32,
    f32,
    f32,
    f32,
    f32,
    i32,
    *mut f64,
    *mut f32,
    *mut f32,
) -> *const c_char;
pub type FnLmGrpoGroupV2 = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const f32,
    *const f32,
    *const f32,
    i32,
    f32,
    f32,
    f32,
    i32,
    i32,
    *const f32,
    *const f32,
    f32,
    f32,
    i32,
    *mut f64,
    *mut f32,
    *mut f32,
) -> *const c_char;
pub type FnLmSetKvQuant = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnLmSetOptimizerMode = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnLmSetArchOptions = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    f32,
    i32,
    *const i32,
    *const f32,
    i32,
    i32,
) -> *const c_char;
pub type FnLmSetGemmaPostNorms =
    unsafe extern "C" fn(*mut c_void, i32, *const f32, *const f32, i32) -> *const c_char;
pub type FnLmSetQatMode = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnLmHiddenState =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnLmPrefillEmbeds =
    unsafe extern "C" fn(*mut c_void, *const f32, i32, *mut f32) -> *const c_char;
pub type FnQwen35CreateV4 = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i32,
    *const i32,
    *const f32,
    f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const i32,
) -> *const c_char;
pub type FnQwen35SetCpuMoeLayers = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnQwen35SetQatMode = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnQwen35HiddenState =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, *mut f32) -> *const c_char;
pub type FnQwen35PrefillEmbeds =
    unsafe extern "C" fn(*mut c_void, *const f32, i32, *mut f32) -> *const c_char;
pub type FnLmWriteGgml =
    unsafe extern "C" fn(*mut c_void, i32, i32, *const c_void, usize) -> *const c_char;
pub type FnLmPagedKvInit = unsafe extern "C" fn(*mut c_void, i32, i32) -> *const c_char;
pub type FnLmPagedKvSetTable =
    unsafe extern "C" fn(*mut c_void, *const i32, i32, i32) -> *const c_char;
pub type FnLmPagedKvCopyPage = unsafe extern "C" fn(*mut c_void, i32, i32) -> *const c_char;
pub type FnSwageGgmlGemvCheck =
    unsafe extern "C" fn(i32, *const c_void, usize, *const f32, *mut f32, i32, i32) -> *const c_char;
pub type FnQwen35LoadGgml =
    unsafe extern "C" fn(*mut c_void, *const c_char, i32, *const c_void, usize) -> *const c_char;
pub type FnQwen35SetKvQuant = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnQwen35SetOptimizerMode = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub type FnLmClose = unsafe extern "C" fn(*mut c_void);

#[allow(dead_code)]
struct CudnnRuntime {
    handle: *mut c_void,
    version: usize,
    _libraries: Vec<Library>,
}

unsafe impl Send for CudnnRuntime {}
unsafe impl Sync for CudnnRuntime {}

static CUDNN_RUNTIME: OnceLock<Option<CudnnRuntime>> = OnceLock::new();

#[cfg(windows)]
static DLL_COOKIES: OnceLock<std::sync::Mutex<Vec<usize>>> = OnceLock::new();

#[cfg(windows)]
static PRELOADED_CUDA_LIBS: OnceLock<std::sync::Mutex<Vec<Library>>> = OnceLock::new();

#[cfg(windows)]
fn register_dll_dir(dir: &Path) {
    let cookies = DLL_COOKIES.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let wide = win32::wide_path(dir);
    unsafe {
        win32::SetDefaultDllDirectories(win32::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        let cookie = win32::AddDllDirectory(wide.as_ptr());
        if !cookie.is_null() {
            if let Ok(mut guard) = cookies.lock() {
                guard.push(cookie as usize);
            }
        }
    }
}

#[cfg(windows)]
fn preload_windows_cuda_dir(dir: &Path, libraries: &[String]) {
    let flags = win32::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | win32::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
    let store = PRELOADED_CUDA_LIBS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    for library_name in libraries {
        let candidate = dir.join(library_name);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(loaded) =
            unsafe { libloading::os::windows::Library::load_with_flags(&candidate, flags) }
        {
            if let Ok(mut guard) = store.lock() {
                guard.push(Library::from(loaded));
            }
        }
    }
}

#[cfg(windows)]
fn cuda_bin_dir() -> Option<PathBuf> {
    let cuda_root = env::var_os("CUDA_PATH").map(PathBuf::from)?;
    let bin = cuda_root.join("bin");
    let x64 = bin.join("x64");
    if x64.is_dir() {
        Some(x64)
    } else if bin.is_dir() {
        Some(bin)
    } else {
        None
    }
}

#[cfg(windows)]
fn load_platform_library(path: &Path) -> Result<Library> {
    if let Some(dir) = cuda_bin_dir() {
        register_dll_dir(&dir);
    }
    let requirement = crate::cuda_runtime::detect_runtime_requirement(path);
    if let Some(ref req) = requirement {
        if let Some(cached_dir) = crate::cuda_runtime::cached_runtime_dir(req) {
            register_dll_dir(&cached_dir);
        }
    }
    let flags = win32::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | win32::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
    match unsafe { libloading::os::windows::Library::load_with_flags(path, flags) } {
        Ok(library) => Ok(Library::from(library)),
        Err(initial_error) => match crate::cuda_runtime::ensure_cuda_runtime(path) {
            Ok(runtime_dir) => {
                register_dll_dir(&runtime_dir);
                if let Some(ref req) = requirement {
                    preload_windows_cuda_dir(&runtime_dir, &req.libraries);
                }
                unsafe { libloading::os::windows::Library::load_with_flags(path, flags) }
                    .map(Library::from)
                    .with_context(|| {
                        format!(
                            "Failed to load {} even after fetching CUDA runtime into {}. Confirm your NVIDIA driver is installed.",
                            path.display(),
                            runtime_dir.display()
                        )
                    })
            }
            Err(fetch_error) => bail!(
                "Failed to load {}: {initial_error}. Auto-fetch failed: {fetch_error}. Place {LIB_FILENAME} beside swage.exe, pass --lib <path>, set SWAGE_NATIVE_LIB or CUDA_PATH, or unset SWAGE_NO_AUTO_CUDA.",
                path.display()
            ),
        },
    }
}

#[cfg(not(windows))]
fn try_preload_unix_cuda_dir(
    library_path: &Path,
    candidate_dir: &Path,
    sonames: &[String],
) -> Option<Library> {
    if !candidate_dir.is_dir() {
        return None;
    }
    let mut preload_handles: Vec<libloading::os::unix::Library> = Vec::new();
    for soname in sonames {
        let shared = candidate_dir.join(soname);
        if shared.exists() {
            let flags = libloading::os::unix::RTLD_GLOBAL | libloading::os::unix::RTLD_NOW;
            if let Ok(handle) =
                unsafe { libloading::os::unix::Library::open(Some(&shared), flags) }
            {
                preload_handles.push(handle);
            }
        }
    }
    if let Ok(library) = unsafe { Library::new(library_path) } {
        std::mem::forget(preload_handles);
        Some(library)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn load_platform_library(path: &Path) -> Result<Library> {
    match unsafe { Library::new(path) } {
        Ok(library) => Ok(library),
        Err(initial_error) => {
            let requirement = crate::cuda_runtime::detect_runtime_requirement(path);
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["CUDA_HOME", "CUDA_PATH"] {
                if let Some(val) = env::var_os(var) {
                    candidates.push(PathBuf::from(val).join("lib64"));
                }
            }
            candidates.push(PathBuf::from("/usr/local/cuda/lib64"));
            if let Some(ref req) = requirement {
                if let Some(cached_dir) = crate::cuda_runtime::cached_runtime_dir(req) {
                    candidates.push(cached_dir);
                }
            }
            let mut sonames: Vec<String> = vec![
                "libcudart.so".to_string(),
                "libcublasLt.so".to_string(),
                "libcublas.so".to_string(),
            ];
            if let Some(ref req) = requirement {
                for name in &req.libraries {
                    if !sonames.contains(name) {
                        sonames.push(name.clone());
                    }
                }
            }
            for candidate in candidates {
                if let Some(library) = try_preload_unix_cuda_dir(path, &candidate, &sonames) {
                    return Ok(library);
                }
            }
            match crate::cuda_runtime::ensure_cuda_runtime(path) {
                Ok(runtime_dir) => {
                    if let Some(ref req) = requirement {
                        if let Some(library) =
                            try_preload_unix_cuda_dir(path, &runtime_dir, &req.libraries)
                        {
                            return Ok(library);
                        }
                    }
                    bail!(
                        "{initial_error}. Failed to load {} even after fetching CUDA runtime into {}.",
                        path.display(),
                        runtime_dir.display()
                    );
                }
                Err(fetch_error) => bail!(
                    "{initial_error}. Auto-fetch failed: {fetch_error}. Ensure CUDA runtime libraries (libcudart, libcublas, libcublasLt) are on LD_LIBRARY_PATH, set CUDA_HOME, or unset SWAGE_NO_AUTO_CUDA."
                ),
            }
        }
    }
}

pub fn discover_library(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        bail!("Native library not found at --lib path: {}", path.display());
    }
    if let Some(env_path) = env::var_os("SWAGE_NATIVE_LIB") {
        let path = PathBuf::from(env_path);
        if path.is_file() {
            return Ok(path);
        }
        bail!(
            "Native library not found at SWAGE_NATIVE_LIB: {}",
            path.display()
        );
    }
    let mut searched: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(LIB_FILENAME);
            searched.push(sibling.clone());
            if sibling.is_file() {
                return Ok(sibling);
            }
            let mut cursor = Some(dir);
            while let Some(current) = cursor {
                let candidate = current.join("build").join("native").join(LIB_FILENAME);
                searched.push(candidate.clone());
                if candidate.is_file() {
                    return Ok(candidate);
                }
                cursor = current.parent();
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let mut cursor = Some(cwd.as_path());
        while let Some(current) = cursor {
            let candidate = current.join("build").join("native").join(LIB_FILENAME);
            searched.push(candidate.clone());
            if candidate.is_file() {
                return Ok(candidate);
            }
            cursor = current.parent();
        }
    }
    let checked_list = searched
        .iter()
        .map(|entry| entry.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "Could not locate {LIB_FILENAME}. Place {LIB_FILENAME} next to the swage executable, pass --lib <path>, set SWAGE_NATIVE_LIB, or build with native/build.ps1 (Windows) / native/build.sh (Linux). Checked {} locations: [{checked_list}].",
        searched.len()
    );
}

fn infer_repo_root(lib_path: &Path) -> Option<PathBuf> {
    // Expect <repo>/build/native/swage_native.dll
    let native_dir = lib_path.parent()?;
    let build_dir = native_dir.parent()?;
    if native_dir.file_name()?.to_str()? == "native"
        && build_dir.file_name()?.to_str()? == "build"
    {
        return build_dir.parent().map(Path::to_path_buf);
    }
    None
}

#[cfg(windows)]
fn load_cudnn_runtime(lib_path: &Path) -> Option<CudnnRuntime> {
    let repo_root = infer_repo_root(lib_path)?;
    let root = repo_root
        .join("build")
        .join("vendor")
        .join("cudnn")
        .join("nvidia")
        .join("cudnn")
        .join("bin");
    let main_dll = root.join("cudnn64_9.dll");
    if !main_dll.is_file() {
        return None;
    }
    let name_main = win32::wide_str("cudnn64_9.dll");
    let name_graph = win32::wide_str("cudnn_graph64_9.dll");
    unsafe {
        if !win32::GetModuleHandleW(name_main.as_ptr()).is_null()
            || !win32::GetModuleHandleW(name_graph.as_ptr()).is_null()
        {
            return None;
        }
    }
    register_dll_dir(&root);
    if let Some(dir) = cuda_bin_dir() {
        register_dll_dir(&dir);
    }
    let flags = win32::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | win32::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
    let components = [
        "graph",
        "heuristic",
        "engines_runtime_compiled",
        "engines_precompiled",
        "engines_tensor_ir",
        "ops",
        "cnn",
        "adv",
        "ext",
    ];
    let mut loaded = Vec::with_capacity(components.len() + 1);
    for component in components {
        let path = root.join(format!("cudnn_{component}64_9.dll"));
        let lib = unsafe { libloading::os::windows::Library::load_with_flags(&path, flags) }.ok()?;
        loaded.push(Library::from(lib));
    }
    let main_lib =
        unsafe { libloading::os::windows::Library::load_with_flags(&main_dll, flags) }.ok()?;
    let handle = unsafe { win32::GetModuleHandleW(name_main.as_ptr()) };
    if handle.is_null() {
        return None;
    }
    let main_lib = Library::from(main_lib);
    let version = unsafe {
        let sym: Symbol<unsafe extern "C" fn() -> usize> = main_lib.get(b"cudnnGetVersion\0").ok()?;
        sym()
    };
    loaded.push(main_lib);
    Some(CudnnRuntime {
        handle,
        version,
        _libraries: loaded,
    })
}

#[cfg(not(windows))]
fn load_cudnn_runtime(_lib_path: &Path) -> Option<CudnnRuntime> {
    None
}

/// Convert a status pointer returned by `guarded(...)` into `Result<()>`.
/// Null means success; non-null points to a thread-local C error string.
pub unsafe fn check_status(status: *const c_char) -> Result<()> {
    if status.is_null() {
        Ok(())
    } else {
        let message = CStr::from_ptr(status).to_string_lossy().into_owned();
        bail!("{message}");
    }
}

/// Convert a C string pointer from `lm_sdpa` into `Option<String>`.
/// Treats both null and empty string as `None`.
pub unsafe fn cstr_non_empty(pointer: *const c_char) -> Option<String> {
    if pointer.is_null() {
        return None;
    }
    let text = CStr::from_ptr(pointer).to_string_lossy();
    if text.is_empty() {
        None
    } else {
        Some(text.into_owned())
    }
}

pub struct NativeLib {
    _library: Library,
    pub path: PathBuf,
    pub lm_identity: FnLmIdentity,
    pub lm_has_vendor: FnLmHasVendor,
    pub lm_supports_qk_norm: Option<FnLmSupportsQkNorm>,
    pub lm_gpu_memory: Option<FnLmGpuMemory>,
    pub lm_embedding_window_rows: Option<FnLmEmbeddingWindowRows>,
    pub lm_create_v13: Option<FnLmCreateV13>,
    pub lm_set_lora_enabled: Option<FnLmSetLoraEnabled>,
    pub lm_decode_graph_active: Option<FnLmDecodeGraphActive>,
    pub lm_create_v12: Option<FnLmCreateV12>,
    pub lm_create_v11: Option<FnLmCreateV11>,
    pub lm_create_v10: Option<FnLmCreateV10>,
    pub lm_create_v9: Option<FnLmCreateV9>,
    pub lm_create_v8: Option<FnLmCreateV8>,
    pub lm_create_v7: FnLmCreateV7,
    pub lm_embedding_source: Option<FnLmEmbeddingSource>,
    pub lm_table_slice: Option<FnLmTableSlice>,
    pub lm_tensor_v2: FnLmTensorV2,
    pub lm_packed_v2: Option<FnLmPackedV2>,
    pub lm_check_base: FnLmCheckBase,
    pub lm_nf4_count: FnLmNf4Count,
    pub lm_memory: FnLmMemory,
    pub lm_sdpa: FnLmSdpa,
    pub lm_profile: FnLmProfile,
    pub lm_tune_v2: FnLmTuneV2,
    pub lm_batch: FnLmBatch,
    pub lm_batch_packed: Option<FnLmBatch>,
    pub lm_group_v1: Option<FnLmGroupV1>,
    pub lm_group_packed: Option<FnLmGroupV1>,
    #[allow(dead_code)]
    pub lm_logits_at: Option<FnLmLogitsAt>,
    pub lm_prefill: Option<FnLmPrefill>,
    pub lm_prefill_append: Option<FnLmPrefillAppend>,
    pub lm_decode_step: Option<FnLmDecodeStep>,
    pub lm_decode_step_append_tap: Option<FnLmDecodeStepAppendTap>,
    pub lm_verify_step: Option<FnLmVerifyStep>,
    pub lm_verify_step_greedy: Option<FnLmVerifyStepGreedy>,
    pub lm_kv_truncate: Option<FnLmKvTruncate>,
    pub lm_kv_snapshot_bytes: Option<FnLmKvSnapshotBytes>,
    pub lm_kv_snapshot_save: Option<FnLmKvSnapshotSave>,
    pub lm_kv_snapshot_restore: Option<FnLmKvSnapshotRestore>,
    pub lm_kv_len: Option<FnLmKvLen>,
    pub lm_set_kv_quant: Option<FnLmSetKvQuant>,
    pub lm_set_optimizer_mode: Option<FnLmSetOptimizerMode>,
    pub lm_set_arch_options: Option<FnLmSetArchOptions>,
    pub lm_set_gemma_post_norms: Option<FnLmSetGemmaPostNorms>,
    pub lm_set_qat_mode: Option<FnLmSetQatMode>,
    pub lm_set_causal: Option<FnLmSetCausal>,
    pub lm_prefill_stage: Option<FnLmPrefillStage>,
    pub swage_sgemm_nt: Option<FnSwageSgemmNt>,
    pub swage_device_count: Option<FnSwageDeviceCount>,
    pub swage_set_device: Option<FnSwageSetDevice>,
    pub swage_device_info: Option<FnSwageDeviceInfo>,
    pub swage_peer_copy: Option<FnSwagePeerCopy>,
    pub lm_hidden_state: Option<FnLmHiddenState>,
    pub lm_prefill_embeds: Option<FnLmPrefillEmbeds>,
    pub lm_write_ggml: Option<FnLmWriteGgml>,
    pub lm_paged_kv_init: Option<FnLmPagedKvInit>,
    pub lm_paged_kv_set_table: Option<FnLmPagedKvSetTable>,
    pub lm_paged_kv_copy_page: Option<FnLmPagedKvCopyPage>,
    #[allow(dead_code)]
    pub swage_ggml_gemv_check: Option<FnSwageGgmlGemvCheck>,
    pub lm_set_tap_layers: Option<FnLmSetTapLayers>,
    pub dflash_create: Option<FnDflashCreate>,
    pub dflash_load_tensor: Option<FnDflashLoadTensor>,
    pub dflash_load_tensor_merged: Option<FnDflashLoadTensorMerged>,
    pub dflash_reset: Option<FnDflashReset>,
    pub dflash_ingest_ctx: Option<FnDflashIngestCtx>,
    pub dflash_kv_len: Option<FnDflashKvLen>,
    pub dflash_step: Option<FnDflashStep>,
    pub dflash_draft_and_verify_greedy: Option<FnDflashDraftAndVerifyGreedy>,
    pub dflash_init_lora: Option<FnDflashInitLora>,
    pub dflash_lora_count: Option<FnDflashLoraCount>,
    pub dflash_lora_slice: Option<FnDflashLoraSlice>,
    #[allow(dead_code)]
    pub dflash_lora_grad_slice: Option<FnDflashLoraGradSlice>,
    pub dflash_zero_grad: Option<FnDflashZeroGrad>,
    pub dflash_train_step: Option<FnDflashTrainStep>,
    pub dflash_optimizer_step: Option<FnDflashOptimizerStep>,
    pub dflash_close: Option<FnDflashClose>,
    pub qwen35_create: Option<FnQwen35Create>,
    pub qwen35_create_v2: Option<FnQwen35CreateV2>,
    pub qwen35_create_v3: Option<FnQwen35CreateV3>,
    pub qwen35_create_v4: Option<FnQwen35CreateV4>,
    pub qwen35_set_cpu_moe_layers: Option<FnQwen35SetCpuMoeLayers>,
    pub qwen35_set_qat_mode: Option<FnQwen35SetQatMode>,
    pub qwen35_hidden_state: Option<FnQwen35HiddenState>,
    pub qwen35_prefill_embeds: Option<FnQwen35PrefillEmbeds>,
    pub qwen35_load_expert_tensor: Option<FnQwen35LoadExpertTensor>,
    pub qwen35_load_expert_batch: Option<FnQwen35LoadExpertBatch>,
    pub qwen35_moe_cache_stats: Option<FnQwen35MoeCacheStats>,
    pub qwen35_load_tensor: Option<FnQwen35LoadTensor>,
    pub qwen35_load_ggml: Option<FnQwen35LoadGgml>,
    pub qwen35_set_kv_quant: Option<FnQwen35SetKvQuant>,
    pub qwen35_set_optimizer_mode: Option<FnQwen35SetOptimizerMode>,
    pub qwen35_prefill: Option<FnQwen35Prefill>,
    pub qwen35_prefill_append: Option<FnQwen35PrefillAppend>,
    pub qwen35_prefill_snap: Option<FnQwen35PrefillSnap>,
    pub qwen35_prefill_append_snap: Option<FnQwen35PrefillSnap>,
    pub qwen35_decode_step: Option<FnQwen35DecodeStep>,
    pub qwen35_batch_fork: Option<FnQwen35BatchFork>,
    pub qwen35_decode_batch: Option<FnQwen35DecodeBatch>,
    pub qwen35_batch_load_slot: Option<FnQwen35BatchLoadSlot>,
    pub qwen35_batch_save_slot: Option<FnQwen35BatchSaveSlot>,
    pub qwen35_decode_batch_ragged: Option<FnQwen35DecodeBatchRagged>,
    pub qwen35_state_bytes: Option<FnQwen35StateBytes>,
    pub qwen35_state_save: Option<FnQwen35StateSave>,
    pub qwen35_state_restore: Option<FnQwen35StateRestore>,
    pub qwen35_kv_len: Option<FnQwen35KvLen>,
    pub qwen35_has_mtp: Option<FnQwen35HasMtp>,
    pub qwen35_mtp_step_greedy: Option<FnQwen35MtpStepGreedy>,
    pub qwen35_mtp_draft_logits: Option<FnQwen35MtpDraftLogits>,
    pub qwen35_verify_step_logits: Option<FnQwen35VerifyStepLogits>,
    pub qwen35_mtp_commit: Option<FnQwen35MtpCommit>,
    pub qwen35_reset: Option<FnQwen35Reset>,
    pub qwen35_init_lora: Option<FnQwen35InitLora>,
    pub qwen35_set_lora_enabled: Option<FnQwen35SetLoraEnabled>,
    pub qwen35_lora_count: Option<FnQwen35LoraCount>,
    pub qwen35_lora_slice: Option<FnQwen35LoraSlice>,
    pub qwen35_lora_grad_slice: Option<FnQwen35LoraGradSlice>,
    pub qwen35_zero_grad: Option<FnQwen35ZeroGrad>,
    pub qwen35_train_sft_step: Option<FnQwen35TrainSftStep>,
    pub qwen35_train_sft_step_packed: Option<FnQwen35TrainSftStepPacked>,
    pub qwen35_optim_state: Option<FnQwen35OptimState>,
    pub qwen35_token_logprobs: Option<FnQwen35TokenLogprobs>,
    #[allow(dead_code)]
    pub qwen35_train_grpo_seq: Option<FnQwen35TrainGrpoSeq>,
    pub qwen35_train_grpo_seq_v2: Option<FnQwen35TrainGrpoSeqV2>,
    pub qwen35_optimizer_step: Option<FnQwen35OptimizerStep>,
    pub qwen35_close: Option<FnQwen35Close>,
    pub lm_logprob: Option<FnLmLogprob>,
    pub lm_token_logprobs: Option<FnLmTokenLogprobs>,
    pub lm_dpo_group: Option<FnLmDpoGroup>,
    #[allow(dead_code)]
    pub lm_grpo_group: Option<FnLmGrpoGroup>,
    pub lm_grpo_group_v2: Option<FnLmGrpoGroupV2>,
    pub lm_trainable_slice: Option<FnLmTrainableSlice>,
    pub lm_close: FnLmClose,
}

unsafe impl Send for NativeLib {}
unsafe impl Sync for NativeLib {}

macro_rules! load_req {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let sym: Symbol<$ty> = $lib
            .get(concat!($name, "\0").as_bytes())
            .with_context(|| format!("Missing required symbol `{}` in native library", $name))?;
        *sym
    }};
}

macro_rules! load_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        $lib.get::<$ty>(concat!($name, "\0").as_bytes())
            .ok()
            .map(|sym| *sym)
    }};
}

impl NativeLib {
    pub fn load(explicit: Option<&Path>) -> Result<Arc<Self>> {
        let path = discover_library(explicit)?;
        let library = load_platform_library(&path)?;
        let resolved = unsafe {
            Self {
                lm_identity: load_req!(library, "lm_identity", FnLmIdentity),
                lm_has_vendor: load_req!(library, "lm_has_vendor", FnLmHasVendor),
                lm_supports_qk_norm: load_opt!(library, "lm_supports_qk_norm", FnLmSupportsQkNorm),
                lm_gpu_memory: load_opt!(library, "lm_gpu_memory", FnLmGpuMemory),
                lm_embedding_window_rows: load_opt!(
                    library,
                    "lm_embedding_window_rows",
                    FnLmEmbeddingWindowRows
                ),
                lm_create_v13: load_opt!(library, "lm_create_v13", FnLmCreateV13),
                lm_set_lora_enabled: load_opt!(library, "lm_set_lora_enabled", FnLmSetLoraEnabled),
                lm_decode_graph_active: load_opt!(
                    library,
                    "lm_decode_graph_active",
                    FnLmDecodeGraphActive
                ),
                lm_create_v12: load_opt!(library, "lm_create_v12", FnLmCreateV12),
                lm_create_v11: load_opt!(library, "lm_create_v11", FnLmCreateV11),
                lm_create_v10: load_opt!(library, "lm_create_v10", FnLmCreateV10),
                lm_create_v9: load_opt!(library, "lm_create_v9", FnLmCreateV9),
                lm_create_v8: load_opt!(library, "lm_create_v8", FnLmCreateV8),
                lm_create_v7: load_req!(library, "lm_create_v7", FnLmCreateV7),
                lm_embedding_source: load_opt!(library, "lm_embedding_source", FnLmEmbeddingSource),
                lm_table_slice: load_opt!(library, "lm_table_slice", FnLmTableSlice),
                lm_tensor_v2: load_req!(library, "lm_tensor_v2", FnLmTensorV2),
                lm_packed_v2: load_opt!(library, "lm_packed_v2", FnLmPackedV2),
                lm_check_base: load_req!(library, "lm_check_base", FnLmCheckBase),
                lm_nf4_count: load_req!(library, "lm_nf4_count", FnLmNf4Count),
                lm_memory: load_req!(library, "lm_memory", FnLmMemory),
                lm_sdpa: load_req!(library, "lm_sdpa", FnLmSdpa),
                lm_profile: load_req!(library, "lm_profile", FnLmProfile),
                lm_tune_v2: load_req!(library, "lm_tune_v2", FnLmTuneV2),
                lm_batch: load_req!(library, "lm_batch", FnLmBatch),
                lm_batch_packed: load_opt!(library, "lm_batch_packed", FnLmBatch),
                lm_group_v1: load_opt!(library, "lm_group_v1", FnLmGroupV1),
                lm_group_packed: load_opt!(library, "lm_group_packed", FnLmGroupV1),
                lm_logits_at: load_opt!(library, "lm_logits_at", FnLmLogitsAt),
                lm_prefill: load_opt!(library, "lm_prefill", FnLmPrefill),
                lm_prefill_append: load_opt!(library, "lm_prefill_append", FnLmPrefillAppend),
                lm_decode_step: load_opt!(library, "lm_decode_step", FnLmDecodeStep),
                lm_decode_step_append_tap: load_opt!(
                    library,
                    "lm_decode_step_append_tap",
                    FnLmDecodeStepAppendTap
                ),
                lm_verify_step: load_opt!(library, "lm_verify_step", FnLmVerifyStep),
                lm_verify_step_greedy: load_opt!(
                    library,
                    "lm_verify_step_greedy",
                    FnLmVerifyStepGreedy
                ),
                lm_kv_truncate: load_opt!(library, "lm_kv_truncate", FnLmKvTruncate),
                lm_kv_snapshot_bytes: load_opt!(
                    library,
                    "lm_kv_snapshot_bytes",
                    FnLmKvSnapshotBytes
                ),
                lm_kv_snapshot_save: load_opt!(
                    library,
                    "lm_kv_snapshot_save",
                    FnLmKvSnapshotSave
                ),
                lm_kv_snapshot_restore: load_opt!(
                    library,
                    "lm_kv_snapshot_restore",
                    FnLmKvSnapshotRestore
                ),
                lm_kv_len: load_opt!(library, "lm_kv_len", FnLmKvLen),
                lm_set_kv_quant: load_opt!(library, "lm_set_kv_quant", FnLmSetKvQuant),
                lm_set_optimizer_mode: load_opt!(
                    library,
                    "lm_set_optimizer_mode",
                    FnLmSetOptimizerMode
                ),
                lm_set_arch_options: load_opt!(
                    library,
                    "lm_set_arch_options",
                    FnLmSetArchOptions
                ),
                lm_set_gemma_post_norms: load_opt!(
                    library,
                    "lm_set_gemma_post_norms",
                    FnLmSetGemmaPostNorms
                ),
                lm_set_qat_mode: load_opt!(library, "lm_set_qat_mode", FnLmSetQatMode),
                lm_set_causal: load_opt!(library, "lm_set_causal", FnLmSetCausal),
                lm_prefill_stage: load_opt!(library, "lm_prefill_stage", FnLmPrefillStage),
                swage_sgemm_nt: load_opt!(library, "swage_sgemm_nt", FnSwageSgemmNt),
                swage_device_count: load_opt!(library, "swage_device_count", FnSwageDeviceCount),
                swage_set_device: load_opt!(library, "swage_set_device", FnSwageSetDevice),
                swage_device_info: load_opt!(library, "swage_device_info", FnSwageDeviceInfo),
                swage_peer_copy: load_opt!(library, "swage_peer_copy", FnSwagePeerCopy),
                lm_hidden_state: load_opt!(library, "lm_hidden_state", FnLmHiddenState),
                lm_prefill_embeds: load_opt!(library, "lm_prefill_embeds", FnLmPrefillEmbeds),
                lm_write_ggml: load_opt!(library, "lm_write_ggml", FnLmWriteGgml),
                lm_paged_kv_init: load_opt!(library, "lm_paged_kv_init", FnLmPagedKvInit),
                lm_paged_kv_set_table: load_opt!(
                    library,
                    "lm_paged_kv_set_table",
                    FnLmPagedKvSetTable
                ),
                lm_paged_kv_copy_page: load_opt!(
                    library,
                    "lm_paged_kv_copy_page",
                    FnLmPagedKvCopyPage
                ),
                swage_ggml_gemv_check: load_opt!(
                    library,
                    "swage_ggml_gemv_check",
                    FnSwageGgmlGemvCheck
                ),
                lm_set_tap_layers: load_opt!(library, "lm_set_tap_layers", FnLmSetTapLayers),
                dflash_create: load_opt!(library, "dflash_create", FnDflashCreate),
                dflash_load_tensor: load_opt!(library, "dflash_load_tensor", FnDflashLoadTensor),
                dflash_load_tensor_merged: load_opt!(
                    library,
                    "dflash_load_tensor_merged",
                    FnDflashLoadTensorMerged
                ),
                dflash_reset: load_opt!(library, "dflash_reset", FnDflashReset),
                dflash_ingest_ctx: load_opt!(library, "dflash_ingest_ctx", FnDflashIngestCtx),
                dflash_kv_len: load_opt!(library, "dflash_kv_len", FnDflashKvLen),
                dflash_step: load_opt!(library, "dflash_step", FnDflashStep),
                dflash_draft_and_verify_greedy: load_opt!(
                    library,
                    "dflash_draft_and_verify_greedy",
                    FnDflashDraftAndVerifyGreedy
                ),
                dflash_init_lora: load_opt!(library, "dflash_init_lora", FnDflashInitLora),
                dflash_lora_count: load_opt!(library, "dflash_lora_count", FnDflashLoraCount),
                dflash_lora_slice: load_opt!(library, "dflash_lora_slice", FnDflashLoraSlice),
                dflash_lora_grad_slice: load_opt!(
                    library,
                    "dflash_lora_grad_slice",
                    FnDflashLoraGradSlice
                ),
                dflash_zero_grad: load_opt!(library, "dflash_zero_grad", FnDflashZeroGrad),
                dflash_train_step: load_opt!(library, "dflash_train_step", FnDflashTrainStep),
                dflash_optimizer_step: load_opt!(
                    library,
                    "dflash_optimizer_step",
                    FnDflashOptimizerStep
                ),
                dflash_close: load_opt!(library, "dflash_close", FnDflashClose),
                qwen35_create: load_opt!(library, "qwen35_create", FnQwen35Create),
                qwen35_create_v2: load_opt!(library, "qwen35_create_v2", FnQwen35CreateV2),
                qwen35_create_v3: load_opt!(library, "qwen35_create_v3", FnQwen35CreateV3),
                qwen35_load_expert_tensor: load_opt!(
                    library,
                    "qwen35_load_expert_tensor",
                    FnQwen35LoadExpertTensor
                ),
                qwen35_create_v4: load_opt!(library, "qwen35_create_v4", FnQwen35CreateV4),
                qwen35_set_cpu_moe_layers: load_opt!(
                    library,
                    "qwen35_set_cpu_moe_layers",
                    FnQwen35SetCpuMoeLayers
                ),
                qwen35_set_qat_mode: load_opt!(library, "qwen35_set_qat_mode", FnQwen35SetQatMode),
                qwen35_hidden_state: load_opt!(library, "qwen35_hidden_state", FnQwen35HiddenState),
                qwen35_prefill_embeds: load_opt!(
                    library,
                    "qwen35_prefill_embeds",
                    FnQwen35PrefillEmbeds
                ),
                qwen35_load_expert_batch: load_opt!(
                    library,
                    "qwen35_load_expert_batch",
                    FnQwen35LoadExpertBatch
                ),
                qwen35_moe_cache_stats: load_opt!(
                    library,
                    "qwen35_moe_cache_stats",
                    FnQwen35MoeCacheStats
                ),
                qwen35_load_tensor: load_opt!(library, "qwen35_load_tensor", FnQwen35LoadTensor),
                qwen35_load_ggml: load_opt!(library, "qwen35_load_ggml", FnQwen35LoadGgml),
                qwen35_set_kv_quant: load_opt!(
                    library,
                    "qwen35_set_kv_quant",
                    FnQwen35SetKvQuant
                ),
                qwen35_set_optimizer_mode: load_opt!(
                    library,
                    "qwen35_set_optimizer_mode",
                    FnQwen35SetOptimizerMode
                ),
                qwen35_prefill: load_opt!(library, "qwen35_prefill", FnQwen35Prefill),
                qwen35_prefill_append: load_opt!(
                    library,
                    "qwen35_prefill_append",
                    FnQwen35PrefillAppend
                ),
                qwen35_prefill_snap: load_opt!(
                    library,
                    "qwen35_prefill_snap",
                    FnQwen35PrefillSnap
                ),
                qwen35_prefill_append_snap: load_opt!(
                    library,
                    "qwen35_prefill_append_snap",
                    FnQwen35PrefillSnap
                ),
                qwen35_decode_step: load_opt!(library, "qwen35_decode_step", FnQwen35DecodeStep),
                qwen35_batch_fork: load_opt!(library, "qwen35_batch_fork", FnQwen35BatchFork),
                qwen35_decode_batch: load_opt!(
                    library,
                    "qwen35_decode_batch",
                    FnQwen35DecodeBatch
                ),
                qwen35_batch_load_slot: load_opt!(
                    library,
                    "qwen35_batch_load_slot",
                    FnQwen35BatchLoadSlot
                ),
                qwen35_batch_save_slot: load_opt!(
                    library,
                    "qwen35_batch_save_slot",
                    FnQwen35BatchSaveSlot
                ),
                qwen35_decode_batch_ragged: load_opt!(
                    library,
                    "qwen35_decode_batch_ragged",
                    FnQwen35DecodeBatchRagged
                ),
                qwen35_state_bytes: load_opt!(
                    library,
                    "qwen35_state_bytes",
                    FnQwen35StateBytes
                ),
                qwen35_state_save: load_opt!(
                    library,
                    "qwen35_state_save",
                    FnQwen35StateSave
                ),
                qwen35_state_restore: load_opt!(
                    library,
                    "qwen35_state_restore",
                    FnQwen35StateRestore
                ),
                qwen35_kv_len: load_opt!(library, "qwen35_kv_len", FnQwen35KvLen),
                qwen35_has_mtp: load_opt!(library, "qwen35_has_mtp", FnQwen35HasMtp),
                qwen35_mtp_step_greedy: load_opt!(
                    library,
                    "qwen35_mtp_step_greedy",
                    FnQwen35MtpStepGreedy
                ),
                qwen35_mtp_draft_logits: load_opt!(
                    library,
                    "qwen35_mtp_draft_logits",
                    FnQwen35MtpDraftLogits
                ),
                qwen35_verify_step_logits: load_opt!(
                    library,
                    "qwen35_verify_step_logits",
                    FnQwen35VerifyStepLogits
                ),
                qwen35_mtp_commit: load_opt!(library, "qwen35_mtp_commit", FnQwen35MtpCommit),
                qwen35_reset: load_opt!(library, "qwen35_reset", FnQwen35Reset),
                qwen35_init_lora: load_opt!(library, "qwen35_init_lora", FnQwen35InitLora),
                qwen35_set_lora_enabled: load_opt!(
                    library,
                    "qwen35_set_lora_enabled",
                    FnQwen35SetLoraEnabled
                ),
                qwen35_lora_count: load_opt!(library, "qwen35_lora_count", FnQwen35LoraCount),
                qwen35_lora_slice: load_opt!(library, "qwen35_lora_slice", FnQwen35LoraSlice),
                qwen35_lora_grad_slice: load_opt!(
                    library,
                    "qwen35_lora_grad_slice",
                    FnQwen35LoraGradSlice
                ),
                qwen35_zero_grad: load_opt!(library, "qwen35_zero_grad", FnQwen35ZeroGrad),
                qwen35_train_sft_step: load_opt!(
                    library,
                    "qwen35_train_sft_step",
                    FnQwen35TrainSftStep
                ),
                qwen35_train_sft_step_packed: load_opt!(
                    library,
                    "qwen35_train_sft_step_packed",
                    FnQwen35TrainSftStepPacked
                ),
                qwen35_optim_state: load_opt!(
                    library,
                    "qwen35_optim_state",
                    FnQwen35OptimState
                ),
                qwen35_token_logprobs: load_opt!(
                    library,
                    "qwen35_token_logprobs",
                    FnQwen35TokenLogprobs
                ),
                qwen35_train_grpo_seq: load_opt!(
                    library,
                    "qwen35_train_grpo_seq",
                    FnQwen35TrainGrpoSeq
                ),
                qwen35_train_grpo_seq_v2: load_opt!(
                    library,
                    "qwen35_train_grpo_seq_v2",
                    FnQwen35TrainGrpoSeqV2
                ),
                qwen35_optimizer_step: load_opt!(
                    library,
                    "qwen35_optimizer_step",
                    FnQwen35OptimizerStep
                ),
                qwen35_close: load_opt!(library, "qwen35_close", FnQwen35Close),
                lm_logprob: load_opt!(library, "lm_logprob", FnLmLogprob),
                lm_token_logprobs: load_opt!(library, "lm_token_logprobs", FnLmTokenLogprobs),
                lm_dpo_group: load_opt!(library, "lm_dpo_group", FnLmDpoGroup),
                lm_grpo_group: load_opt!(library, "lm_grpo_group", FnLmGrpoGroup),
                lm_grpo_group_v2: load_opt!(library, "lm_grpo_group_v2", FnLmGrpoGroupV2),
                lm_trainable_slice: load_opt!(library, "lm_trainable_slice", FnLmTrainableSlice),
                lm_close: load_req!(library, "lm_close", FnLmClose),
                path,
                _library: library,
            }
        };
        Ok(Arc::new(resolved))
    }

    pub fn cudnn(&self) -> Option<(*mut c_void, usize)> {
        let runtime = CUDNN_RUNTIME.get_or_init(|| load_cudnn_runtime(&self.path));
        runtime.as_ref().map(|rt| (rt.handle, rt.version))
    }

    pub fn gpu_memory_bytes(&self) -> Option<(u64, u64)> {
        let func = self.lm_gpu_memory?;
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        unsafe {
            check_status(func(&mut free_bytes, &mut total_bytes)).ok()?;
        }
        Some((free_bytes as u64, total_bytes as u64))
    }

    pub fn identity(&self) -> Result<[i32; 9]> {
        let mut id = [0i32; 9];
        unsafe {
            check_status((self.lm_identity)(id.as_mut_ptr()))?;
        }
        Ok(id)
    }

    pub fn has_vendor(&self) -> bool {
        unsafe { (self.lm_has_vendor)() != 0 }
    }
}
