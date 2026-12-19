# Run from a fresh process so only this workload gets the reduced priority.
param(
    [string]$Name='pilot',
    [int]$Steps=64,
    [int]$Rounds=5,
    [int]$Accumulation=1,
    [switch]$Test,
    [switch]$GraphPair,
    [switch]$ReleasePair,
    [switch]$Strict,
    [switch]$Offline
)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '..')
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:GPU_LOCK_WEIGHT='light'
$env:GPU_MIN_FREE_MB='4096'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8:replace'
$packages = @('--python','3.13','--index','https://download.pytorch.org/whl/cu128','--index-strategy','unsafe-best-match',
    '--with','torch==2.11.0+cu128','--with','numpy')
if ($Offline) { $packages += '--offline' }
if ($Test) {
    $task = @('-m','unittest','discover','-s','tests','-v')
} else {
    $packages += @('--with','torchvision==0.26.0+cu128','--with','transformers==5.18.0','--with','peft==0.22.0','--with','accelerate==1.16.0')
    $packages += @('--with','lightning-fabric==2.6.1')
    $task = @('scripts/bench_swage.py',$Name,'--steps',$Steps,'--rounds',$Rounds,'--accumulation',$Accumulation)
    if ($ReleasePair) {
        $packages += @('--with','https://github.com/codepawl/swage/releases/download/v0.1.0/swage_train-0.1.0-py3-none-any.whl')
        $task += '--release-pair'
    }
    if ($GraphPair) { $task += '--graph-pair' }
    if ($Strict) { $task += '--strict' }
}
$lock = Join-Path $HOME '.agents/tools/gpu-lock.sh'
if (Test-Path -LiteralPath $lock) {
    & 'C:/Program Files/Git/bin/bash.exe' $lock uv run --no-project @packages python -u @task
} else {
    uv run --no-project @packages python -u @task
}
exit $LASTEXITCODE
