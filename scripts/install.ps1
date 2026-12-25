#Requires -Version 5.1
param(
    [string]$Version = "",
    [string]$InstallDir = "",
    [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Resolve-Setting {
    param([string]$Explicit, [string]$EnvName, [string]$Fallback)
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) {
        return $Explicit.Trim()
    }
    $envValue = [Environment]::GetEnvironmentVariable($EnvName)
    if (-not [string]::IsNullOrWhiteSpace($envValue)) {
        return $envValue.Trim()
    }
    return $Fallback
}

function Get-RemoteFile {
    param([string]$Url, [string]$Destination, [switch]$ShowProgress)
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    $useBar = $ShowProgress.IsPresent -and (-not [Console]::IsErrorRedirected) -and ($env:SWAGE_NO_UI -ne "1")
    if ($curl) {
        if ($useBar) {
            & $curl.Source -fL --progress-bar --retry 3 --output $Destination $Url
        } else {
            & $curl.Source -fsSL --retry 3 --output $Destination $Url
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to download $Url (curl exit $LASTEXITCODE)"
        }
        return
    }
    $attempts = 3
    for ($attempt = 1; $attempt -le $attempts; $attempt++) {
        try {
            Invoke-WebRequest -UseBasicParsing -TimeoutSec 60 -Uri $Url -OutFile $Destination
            return
        } catch {
            if ($attempt -eq $attempts) {
                throw "Failed to download $Url after $attempts attempts: $($_.Exception.Message)"
            }
            Start-Sleep -Seconds ([Math]::Pow(2, $attempt - 1))
        }
    }
}

function Set-OscProgress {
    param([int]$State, [int]$Percent)
    if ([Console]::IsErrorRedirected -or ($env:SWAGE_NO_UI -eq "1")) {
        return
    }
    $esc = [char]27
    [Console]::Error.Write("${esc}]9;4;${State};${Percent}${esc}\")
}

function Get-ExpectedChecksum {
    param([string]$SumsPath, [string]$AssetName)
    foreach ($line in Get-Content -LiteralPath $SumsPath -Encoding UTF8) {
        $trimmed = $line.Trim()
        if ([string]::IsNullOrWhiteSpace($trimmed)) {
            continue
        }
        $parts = $trimmed -split '\s+'
        if ($parts.Length -ge 2) {
            $name = $parts[$parts.Length - 1].TrimStart('*')
            if ($name -eq $AssetName) {
                return $parts[0].ToLowerInvariant()
            }
        }
    }
    throw "Checksum entry for '$AssetName' not found in SHA256SUMS.txt"
}

$targetVersion = Resolve-Setting -Explicit $Version -EnvName "SWAGE_VERSION" -Fallback "latest"
$targetDir = Resolve-Setting -Explicit $InstallDir -EnvName "SWAGE_INSTALL_DIR" -Fallback (Join-Path $env:LOCALAPPDATA "swage\bin")
$skipPath = $NoPath.IsPresent -or ([Environment]::GetEnvironmentVariable("SWAGE_NO_PATH") -eq "1")
$releaseBase = [Environment]::GetEnvironmentVariable("SWAGE_RELEASE_BASE")

if (-not [string]::IsNullOrWhiteSpace($releaseBase)) {
    $baseUrl = $releaseBase.TrimEnd('/')
} elseif ($targetVersion -eq "latest") {
    $baseUrl = "https://github.com/codepawl/swage/releases/latest/download"
} else {
    $tag = if ($targetVersion.StartsWith("v")) { $targetVersion } else { "v$targetVersion" }
    $baseUrl = "https://github.com/codepawl/swage/releases/download/$tag"
}

$assetName = "swage-windows-x64.zip"
$tempRoot = Join-Path ([IO.Path]::GetTempPath()) ("swage-install-" + $PID + "-" + [Guid]::NewGuid().ToString("N"))

try {
    New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null
    $zipPath = Join-Path $tempRoot $assetName
    $sumsPath = Join-Path $tempRoot "SHA256SUMS.txt"
    $extractPath = Join-Path $tempRoot "extracted"

    Write-Host "[swage] Downloading $assetName from $baseUrl..."
    Set-OscProgress -State 3 -Percent 0
    Get-RemoteFile -Url "$baseUrl/$assetName" -Destination $zipPath -ShowProgress
    Get-RemoteFile -Url "$baseUrl/SHA256SUMS.txt" -Destination $sumsPath

    Write-Host "[swage] Verifying SHA-256 and extracting..."
    $expectedHash = Get-ExpectedChecksum -SumsPath $sumsPath -AssetName $assetName
    $actualHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) {
        throw "SHA-256 mismatch for ${assetName}: expected $expectedHash, got $actualHash"
    }

    Expand-Archive -LiteralPath $zipPath -DestinationPath $extractPath -Force
    $bundleDir = Join-Path $extractPath "swage-windows-x64"
    if (-not (Test-Path -LiteralPath (Join-Path $bundleDir "swage.exe"))) {
        $bundleDir = $extractPath
    }
    if (-not (Test-Path -LiteralPath (Join-Path $bundleDir "swage.exe"))) {
        throw "Archive $assetName does not contain swage.exe"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $bundleDir "swage_native.dll"))) {
        throw "Archive $assetName does not contain swage_native.dll"
    }

    New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
    $targetExe = Join-Path $targetDir "swage.exe"
    if (Test-Path -LiteralPath $targetExe) {
        $running = Get-Process swage -ErrorAction SilentlyContinue | Where-Object {
            try { $_.Path -ieq $targetExe } catch { $false }
        }
        if ($running) {
            throw "swage.exe is currently running from $targetDir (PID: $(($running | ForEach-Object Id) -join ', ')). Stop running swage / swage serve processes and retry."
        }
    }
    foreach ($fileName in @("swage.exe", "swage_native.dll", "README.md", "README.vi.md", "LICENSE")) {
        $sourceFile = Join-Path $bundleDir $fileName
        if (Test-Path -LiteralPath $sourceFile) {
            Copy-Item -LiteralPath $sourceFile -Destination (Join-Path $targetDir $fileName) -Force
        }
    }

    if (-not $skipPath) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $entries = @()
        if (-not [string]::IsNullOrWhiteSpace($userPath)) {
            $entries = $userPath -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
        }
        $normalizedTarget = $targetDir.TrimEnd('\')
        $alreadyPresent = $false
        foreach ($entry in $entries) {
            if ($entry.TrimEnd('\') -ieq $normalizedTarget) {
                $alreadyPresent = $true
                break
            }
        }
        if (-not $alreadyPresent) {
            $newUserPath = if ($entries.Count -gt 0) { ($entries -join ';') + ';' + $targetDir } else { $targetDir }
            [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
            Write-Host "[swage] Added $targetDir to user PATH."
        }
        if (-not (($env:Path -split ';') | Where-Object { $_.TrimEnd('\') -ieq $normalizedTarget })) {
            $env:Path = "$env:Path;$targetDir"
        }
    }

    $exePath = Join-Path $targetDir "swage.exe"
    $versionOutput = & $exePath --version
    Write-Host "[swage] Installed $versionOutput to $targetDir"
    Write-Host "[swage] Run 'swage doctor' to verify CUDA."
} finally {
    Set-OscProgress -State 0 -Percent 0
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
