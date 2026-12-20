# Run from the repository root. Each measured process owns a fresh CUDA context.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Base,
    [Parameter(Mandatory)][string]$Revision,
    [Parameter(Mandatory)][string]$Output,
    [string]$Vsfc = "data/vsfc",
    [ValidateSet(48,2048,4096,8192)][int]$Length = 48,
    [ValidateRange(5,100000)][int]$Steps = 34,
    [ValidateRange(3,100)][int]$Rounds = 3,
    [ValidateRange(0,2147483647)][int]$MaxSharedMiB = 0,
    [string]$GpuLock = $env:SWAGE_GPU_LOCK,
    [switch]$Screen,
    [switch]$Resume
)
$ErrorActionPreference = "Stop"
# Capture each native exit code below so one failed engine leaves the others runnable.
$PSNativeCommandUseErrorActionPreference = $false
if ($GpuLock) {
    if (!(Test-Path -LiteralPath $GpuLock -PathType Leaf)) { throw "GPU lock script not found" }
    $GpuLock = (Resolve-Path -LiteralPath $GpuLock).Path
}
if ($Screen) {
    if ($PSBoundParameters.ContainsKey("Rounds")) { throw "Choose -Screen or -Rounds" }
    $roundCount = 1
} else {
    $roundCount = $Rounds
}
if ($Resume) {
    if (!(Test-Path -LiteralPath $Output -PathType Container)) { throw "Missing run directory" }
} else {
    if (Test-Path -LiteralPath $Output) { throw "Use a new output directory or -Resume" }
    $null = New-Item -ItemType Directory -Path $Output
}
$common = @('run','--no-project','--python','3.13','--with-requirements',"$PSScriptRoot/requirements-lm.txt")
$reference = @('--index','https://download.pytorch.org/whl/cu128','--index-strategy','unsafe-best-match',
    '--with','torch==2.11.0+cu128','--with','transformers==5.18.0','--with','peft==0.22.0',
    '--with','accelerate==1.16.0','--with','bitsandbytes==0.51.0','--with','triton-windows==3.6.*',
    '--with','gguf==0.19.0','--with','psutil')
$extras = @{ swage=@(); torch=$reference; unsloth=($reference + @(
    '--with','torchvision==0.26.0+cu128','--with','unsloth==2026.12.11')) }
$env:HF_HUB_OFFLINE='1'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:HF_HUB_DISABLE_PROGRESS_BARS='1'
$env:UNSLOTH_DISABLE_STATISTICS='1'
$env:UNSLOTH_LORA_BASE_INT8_FROM_4BIT='0'
$env:PYTHONIOENCODING='utf-8:replace'
# Use heavy slots for long contexts. Other GPU clients can still overlap.
$env:GPU_LOCK_WEIGHT=if ($Length -ge 2048) { 'heavy' } else { 'light' }
$env:GPU_LOCK_PRIORITY='8'
$env:GPU_MIN_FREE_MB=if ($Length -eq 8192) { '10500' } else { '8200' }
$process = Get-Process -Id $PID
$priority = $process.PriorityClass
$engines = @('swage','torch','unsloth')
$failed = @{}
$paths = @()
try {
    $process.PriorityClass = 'BelowNormal'
    for ($round=1; $round -le $roundCount; ++$round) {
        for ($i=0; $i -lt 3; ++$i) {
            $engine = $engines[($round-1+$i)%3]
            if ($failed.ContainsKey($engine)) { continue }
            $dest = Join-Path $Output "s7-$Length-r$round-$engine.json"
            if (Test-Path -LiteralPath $dest) {
                if (!$Resume) { throw "Refusing to replace $dest" }
                $previous = Get-Content -Raw -LiteralPath $dest | ConvertFrom-Json
                if ($previous.base_revision -ne $Revision -or $previous.length -ne $Length -or
                    $previous.steps -ne $Steps -or $previous.engine -ne $engine -or
                    $previous.result.round -ne $round -or $previous.result.slot -ne ($i+1)) {
                    throw "Incompatible prior measurement in $dest"
                }
                if ($previous.result.error -or $previous.result.exit_code) {
                    $failed[$engine]=1
                } else {
                    $paths += $dest
                }
                continue
            }
            $opts = $common + $extras[$engine] + @('python','-u',"$PSScriptRoot/compare_nf4.py",
                $Base,$Vsfc,$dest,'--base-revision',$Revision,'--engine',$engine,'--steps',$Steps,
                '--length',$Length,'--validation-size',8,'--round',$round,'--slot',($i+1))
            if ($MaxSharedMiB) { $opts += @('--max-shared-mib',$MaxSharedMiB) }
            if ($Length -gt 48) { $opts += '--capacity' }
            if ($GpuLock) {
                $bash = Join-Path $env:ProgramFiles 'Git/bin/bash.exe'
                & $bash $GpuLock uv @opts
            } else {
                & uv @opts
            }
            if ($LASTEXITCODE -ne 0) {
                $failed[$engine]=$LASTEXITCODE
                Write-Warning "Stopping $engine for this workload after failure in round $round"
            } else {
                $paths += $dest
            }
        }
    }
    if ($failed.Count) { throw "Incomplete comparison. Check the saved runs and worker output." }
    $reportMode = @()
    if (!$Screen) { $reportMode += '--rotated' }
    uv run --no-project python "$PSScriptRoot/report_nf4.py" @reportMode @paths
    if ($LASTEXITCODE) { throw "Incompatible results" }
} finally {
    $process.PriorityClass = $priority
}
