<#
.SYNOPSIS
  Package Loom Windows x64 binaries into a distributable release ZIP with SHA-256 checksums.

.EXAMPLE
  # Package self-contained release zip including amdhip64_7.dll
  .\tools\package_release.ps1 -IncludeHipRuntime

.EXAMPLE
  # Package without bundling HIP runtime (requires ROCm/HIP SDK installed on target machine)
  .\tools\package_release.ps1

.EXAMPLE
  # Also compute SHA-256 checksums for .loom model files before uploading to Hugging Face
  .\tools\package_release.ps1 -IncludeHipRuntime -HashFiles @(
      "G:\Models Hip Inference\Zaya-1.5-8b\zaya-1.5-8b-mtp-int8.loom"
  )
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build\windows-release",
    [string]$OutDir = "dist",
    [string]$Version = "",
    [string]$Arch = "gfx1201",
    [string]$RocmBin = "C:\Program Files\AMD\ROCm\7.2\bin",
    [switch]$IncludeHipRuntime,
    [string[]]$HashFiles = @(),
    [switch]$SkipImportCheck
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not [System.IO.Path]::IsPathRooted($BuildDir)) {
    $BuildDir = Join-Path $repoRoot $BuildDir
}
if (-not [System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = Join-Path $repoRoot $OutDir
}

if ([string]::IsNullOrWhiteSpace($Version)) {
    $cmakePath = Join-Path $repoRoot "CMakeLists.txt"
    $cmakeText = Get-Content -Path $cmakePath -Raw
    if ($cmakeText -match "project\s*\(\s*loom[\s\S]*?VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)") {
        $Version = "$($Matches[1])-alpha"
    } else {
        throw "Could not detect VERSION from $cmakePath; pass -Version explicitly."
    }
}

$packageName = "loom-$Version-windows-x64-$Arch"
$stageDir = Join-Path $OutDir $packageName
$zipPath = Join-Path $OutDir "$packageName.zip"
$zipShaPath = "$zipPath.sha256"

if (-not (Test-Path $BuildDir)) {
    throw "Build directory not found: $BuildDir"
}

$bins = @(
    "loom_run.exe",
    "loom_serve.exe",
    "loom_pack.exe",
    "loom_inspect.exe",
    "loom_tokenize.exe"
)
$optionalBins = @(
    "loom_bench.exe"
)

if (Test-Path $stageDir) {
    Remove-Item -Path $stageDir -Recurse -Force
}
New-Item -ItemType Directory -Path $stageDir -Force | Out-Null
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

# Stage executables
$stagedExes = @()
foreach ($b in $bins) {
    $src = Join-Path $BuildDir $b
    if (-not (Test-Path $src)) {
        throw "Required binary missing: $src (build the release preset first)"
    }
    Copy-Item -Path $src -Destination (Join-Path $stageDir $b) -Force
    $stagedExes += (Join-Path $stageDir $b)
}
foreach ($b in $optionalBins) {
    $src = Join-Path $BuildDir $b
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $stageDir $b) -Force
        $stagedExes += (Join-Path $stageDir $b)
    }
}

# Optionally bundle amdhip64_7.dll (user-mode HIP runtime)
if ($IncludeHipRuntime) {
    $hipDll = Join-Path $RocmBin "amdhip64_7.dll"
    if (-not (Test-Path $hipDll)) {
        throw "amdhip64_7.dll not found at $hipDll (pass -RocmBin or omit -IncludeHipRuntime)"
    }
    Copy-Item -Path $hipDll -Destination (Join-Path $stageDir "amdhip64_7.dll") -Force
    Write-Host "[package] Bundled amdhip64_7.dll ($((Get-Item $hipDll).Length) bytes)."
    Write-Host "[package] Reminder: verify AMD ROCm redistribution terms before publishing amdhip64_7.dll."
}

# Stage license and documentation
Copy-Item -Path (Join-Path $repoRoot "LICENSE") -Destination (Join-Path $stageDir "LICENSE") -Force
Copy-Item -Path (Join-Path $repoRoot "README.md") -Destination (Join-Path $stageDir "README.md") -Force
$specPath = Join-Path $repoRoot "docs\LOOM_CONTAINER_SPEC.md"
if (Test-Path $specPath) {
    $docsStage = Join-Path $stageDir "docs"
    New-Item -ItemType Directory -Path $docsStage -Force | Out-Null
    Copy-Item -Path $specPath -Destination (Join-Path $docsStage "LOOM_CONTAINER_SPEC.md") -Force
}

# Verify static CRT linking (no VC++ Redistributable or UCRT DLL imports)
if (-not $SkipImportCheck) {
    $readobj = Join-Path $RocmBin "llvm-readobj.exe"
    if (Test-Path $readobj) {
        $forbidden = @("MSVCP140", "VCRUNTIME140", "api-ms-win-crt")
        foreach ($exePath in $stagedExes) {
            $exeName = [System.IO.Path]::GetFileName($exePath)
            $imports = (& $readobj --coff-imports $exePath) |
                Where-Object { $_ -match "^\s*Name:\s*(\S+)" } |
                ForEach-Object { $Matches[1] } |
                Sort-Object -Unique
            foreach ($imp in $imports) {
                foreach ($bad in $forbidden) {
                    if ($imp -like "*$bad*") {
                        throw "Forbidden dynamic CRT import '$imp' in $exeName. Configure with CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded."
                    }
                }
            }
            Write-Host ("[package] Imports OK {0}: {1}" -f $exeName, ($imports -join ", "))
        }
    } else {
        Write-Warning "llvm-readobj.exe not found at $readobj; skipping DLL import check."
    }
}

# Generate SHA256SUMS.txt inside the staged folder
$sumLines = @()
Get-ChildItem -Path $stageDir -Recurse -File | Sort-Object FullName | ForEach-Object {
    $rel = $_.FullName.Substring($stageDir.Length).TrimStart('\', '/').Replace('\', '/')
    $hash = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $sumLines += "$hash  $rel"
}
$sumLines | Set-Content -Path (Join-Path $stageDir "SHA256SUMS.txt") -Encoding ascii

# Build ZIP archive (ZipFile avoids Write-Progress failures in non-interactive hosts)
if (Test-Path $zipPath) {
    Remove-Item -Path $zipPath -Force
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $stageDir,
    $zipPath,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $false
)
$zipHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
"$zipHash  $([System.IO.Path]::GetFileName($zipPath))" | Set-Content -Path $zipShaPath -Encoding ascii

$zipMb = [Math]::Round(((Get-Item $zipPath).Length / 1MB), 2)
Write-Host "[package] Created $zipPath ($zipMb MB)"
Write-Host "[package] SHA256: $zipHash"

# Optional checksums for .loom model files (for Hugging Face uploads)
if ($HashFiles.Count -gt 0) {
    $modelSums = @()
    foreach ($mf in $HashFiles) {
        if (-not (Test-Path $mf)) {
            throw "Model file not found for hashing: $mf"
        }
        Write-Host "[package] Hashing $mf ..."
        $h = (Get-FileHash -Path $mf -Algorithm SHA256).Hash.ToLowerInvariant()
        $name = [System.IO.Path]::GetFileName($mf)
        $modelSums += "$h  $name"
    }
    $modelSumPath = Join-Path $OutDir "MODEL_SHA256SUMS.txt"
    $modelSums | Set-Content -Path $modelSumPath -Encoding ascii
    Write-Host "[package] Wrote $modelSumPath"
}
