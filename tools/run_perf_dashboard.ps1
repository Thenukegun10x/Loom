<#
.SYNOPSIS
  Runs sequential Loom GPU benchmarks (schema 2) for docs/perf/history.json
  and warns on kernel or model performance regressions.
.EXAMPLE
  .\tools\run_perf_dashboard.ps1
  .\tools\run_perf_dashboard.ps1 -WarnPct 5 -FailOnRegression
  .\tools\run_perf_dashboard.ps1 -NoWrite
  .\tools\run_perf_dashboard.ps1 -Publish
#>
[CmdletBinding()]
param(
    [string]$Lfm3VlModel = "G:\Models Hip Inference\LFM3-VL-2B\lfm3-vl-2b-i8.loom",
    [string]$Lfm3VlDraft = "G:\Models Hip Inference\LFM3-VL-2B-DFlash2\lfm3-vl-2b-dflash2-vl-i8.loom",
    [string]$Lfm25Model = "G:\Models Hip Inference\LFM2.5-8B-A1B\lfm2.5-8b-a1b-i4-lmh8.loom",
    [string]$Lfm25Draft = "G:\Models Hip Inference\LFM2.5-8B-A1B-DSpark\lfm2.5-8b-a1b-dspark-i8.loom",
    [string]$Prompt128k = "",
    [string]$Prompt6k = "",
    [int]$Reps = 3,
    [double]$WarnPct = 5.0,
    [string]$BaselineCommit = "",
    [switch]$FailOnRegression,
    [switch]$StrictTiny,
    [switch]$NoWrite,
    [string]$Notes = "",
    [switch]$Publish
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$loomRun = Join-Path $repoRoot "build\windows-release\loom_run.exe"
$benchAttn = Join-Path $repoRoot "build\windows-release\bench_attn.exe"
$historyPath = Join-Path $repoRoot "docs\perf\history.json"

if (-not (Test-Path $loomRun)) { throw "loom_run.exe not found at $loomRun" }
if (-not (Test-Path $historyPath)) { throw "history.json not found at $historyPath" }
if ($Reps -lt 1) { $Reps = 1 }

$commit = (git -C $repoRoot rev-parse --short HEAD).Trim()
$tagRaw = (git -C $repoRoot describe --tags --exact-match HEAD 2>$null)
$tag = if ($LASTEXITCODE -eq 0 -and $tagRaw) { $tagRaw.Trim() } else { "" }
$date = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$gpuName = "AMD Radeon RX 9070 XT"
$gpuArch = "gfx1201"

function Get-Median([double[]]$vals) {
    $valid = @($vals | Where-Object { $null -ne $_ } | Sort-Object)
    if ($valid.Count -eq 0) { return $null }
    return [double]$valid[[int][math]::Floor($valid.Count / 2)]
}

function Parse-Run([string[]]$lines) {
    $out = @{
        pf_toks = $null; pf_ms = $null; pf_n = $null
        dec_toks = $null; dec_ms = $null; dec_n = $null
        acc = $null; tok_rnd = $null; kv_mb = $null
        draft_ms = $null; markov_ms = $null; verify_ms = $null; ctx_ms = $null
        gpu = $null; arch = $null
    }
    foreach ($ln in $lines) {
        if ($ln -match "device\s+\d+:\s+(.+?)\s+\((gfx\w+)\)") {
            $out.gpu = $Matches[1].Trim()
            $out.arch = $Matches[2].Trim()
        }
        if ($ln -match "kv=([0-9.]+)\s*MB") { $out.kv_mb = [double]$Matches[1] }
        if ($ln -match "prefill=([0-9]+)\s*tok\s*\(([0-9.]+)\s*ms,\s*([0-9.]+)\s*tok/s\)\s*\|\s*decode=([0-9]+)\s*tok\s*\(([0-9.]+)\s*ms,\s*([0-9.]+)\s*ms/tok,\s*([0-9.]+)\s*tok/s\)") {
            $out.pf_n = [int]$Matches[1]; $out.pf_ms = [double]$Matches[2]; $out.pf_toks = [double]$Matches[3]
            $out.dec_n = [int]$Matches[4]; $out.dec_ms = [double]$Matches[6]; $out.dec_toks = [double]$Matches[7]
        }
        if ($ln -match "([0-9.]+)\s*tok/round,\s*([0-9.]+)%\s*acceptance") {
            $out.tok_rnd = [double]$Matches[1]; $out.acc = [double]$Matches[2]
        }
        if ($ln -match "phase avg:\s*draft=([0-9.]+)\s*ms\s*markov=([0-9.]+)\s*ms\s*verify=([0-9.]+)\s*ms\s*ctx=([0-9.]+)\s*ms") {
            $out.draft_ms = [double]$Matches[1]; $out.markov_ms = [double]$Matches[2]
            $out.verify_ms = [double]$Matches[3]; $out.ctx_ms = [double]$Matches[4]
        }
    }
    return $out
}

function Invoke-NativeCapture([string]$exe, [string[]]$exeArgs) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = & $exe @exeArgs 2>&1 | ForEach-Object { "$_" }
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    return @{ exit_code = $rc; lines = $lines }
}

function Invoke-LoomMedian([string]$label, [string[]]$loomArgs, [int]$reps) {
    $runs = @()
    # One quick warmup discarded when reps >= 3 so clocks/caches are warm.
    $doWarm = ($reps -ge 3)
    if ($doWarm) {
        Write-Host "[perf]   warm: $label"
        $w = Invoke-NativeCapture $loomRun $loomArgs
        if ($w.exit_code -ne 0) { throw "loom_run failed during warmup for $label (exit $($w.exit_code))" }
    }
    for ($i = 1; $i -le $reps; $i++) {
        Write-Host "[perf]   run $i/$reps`: $label"
        $res = Invoke-NativeCapture $loomRun $loomArgs
        if ($res.exit_code -ne 0) { throw "loom_run failed for $label (exit $($res.exit_code))" }
        $runs += (Parse-Run $res.lines)
    }
    $pfVals = @($runs | ForEach-Object { $_.pf_toks })
    $decVals = @($runs | ForEach-Object { $_.dec_toks })
    $msVals = @($runs | ForEach-Object { $_.dec_ms })
    $accVals = @($runs | ForEach-Object { $_.acc })
    $trVals = @($runs | ForEach-Object { $_.tok_rnd })
    $drVals = @($runs | ForEach-Object { $_.draft_ms })
    $mkVals = @($runs | ForEach-Object { $_.markov_ms })
    $vfVals = @($runs | ForEach-Object { $_.verify_ms })
    $cxVals = @($runs | ForEach-Object { $_.ctx_ms })
    $last = $runs[$runs.Count - 1]
    return @{
        pf_toks = Get-Median $pfVals
        dec_toks = Get-Median $decVals
        ms_tok = Get-Median $msVals
        pf_n = $last.pf_n
        dec_n = $last.dec_n
        kv_mb = $last.kv_mb
        acc = Get-Median $accVals
        tok_rnd = Get-Median $trVals
        draft_ms = Get-Median $drVals
        markov_ms = Get-Median $mkVals
        verify_ms = Get-Median $vfVals
        ctx_ms = Get-Median $cxVals
        gpu = $last.gpu
        arch = $last.arch
    }
}

function Parse-ProfileLines([string[]]$lines, [string]$sectionFilter) {
    $inSec = $false
    $rows = @()
    foreach ($ln in $lines) {
        if ($ln -match "^\[profile\s+([^\]]+)\]") {
            $secName = $Matches[1].Trim()
            $inSec = ($secName -like "*$sectionFilter*")
            continue
        }
        if (-not $inSec) { continue }
        # Format: 0.458 ms ( 31.7% events) x  5 (avg  91.62 us)  core.op@v2 (variant) [shape]
        if ($ln -match "^\s*([0-9.-]+)\s*ms\s*\([^)]*\)\s*x\s*([0-9]+)\s*\(avg\s*([0-9.-]+)\s*us\)\s+(\S+)\s+\(([^)]+)\)(?:\s+\[([^\]]+)\])?") {
            $rows += [ordered]@{
                calls = [int]$Matches[2]
                us = [math]::Round([double]$Matches[3], 2)
                op = $Matches[4]
                variant = $Matches[5]
                shape = if ($Matches[6]) { $Matches[6] } else { "" }
            }
        }
    }
    return $rows
}

function Shapes-Compatible([string]$a, [string]$b) {
    if ($a -eq $b) { return $true }
    if (-not $a -or -not $b) { return $false }
    $re = "S_k=(\d+)"
    $ma = [regex]::Match($a, $re)
    $mb = [regex]::Match($b, $re)
    if (-not $ma.Success -or -not $mb.Success) { return $false }
    if (($a -replace $re, "S_k=#") -ne ($b -replace $re, "S_k=#")) { return $false }
    $na = [double]$ma.Groups[1].Value
    $nb = [double]$mb.Groups[1].Value
    return ($na -gt 0 -and $nb -gt 0 -and ([math]::Abs($na - $nb) / [math]::Max($na, $nb) -le 0.01))
}

function Get-SpreadPct([string]$note) {
    if ($note -and $note -match "spread\s+([0-9.]+)%") {
        return [double]$Matches[1]
    }
    return 0.0
}

$kernels = [System.Collections.Generic.List[object]]::new()
$models = [System.Collections.Generic.List[object]]::new()

function Add-Kernel($id, $phase, $op, $variant, $shape, $calls, $us, $tflops, $gbs, $note) {
    $kernels.Add([ordered]@{
        id = $id; phase = $phase; op = $op; variant = $variant; shape = $shape
        calls = [int]$calls; us = [math]::Round([double]$us, 2)
        tflops = if ($null -ne $tflops) { [math]::Round([double]$tflops, 2) } else { $null }
        gbs = if ($null -ne $gbs) { [math]::Round([double]$gbs, 1) } else { $null }
        note = $note
    })
}

function Add-Model($id, $group, $name, $pfToks, $decToks, $msTok, $kvMb, $notes) {
    $models.Add([ordered]@{
        id = $id; group = $group; name = $name
        pf_toks = if ($null -ne $pfToks) { [math]::Round([double]$pfToks, 1) } else { $null }
        dec_toks = if ($null -ne $decToks) { [math]::Round([double]$decToks, 1) } else { $null }
        ms_tok = if ($null -ne $msTok) { [math]::Round([double]$msTok, 2) } else { $null }
        kv_mb = if ($null -ne $kvMb) { [math]::Round([double]$kvMb, 1) } else { $null }
        notes = $notes
    })
}

# 1. Fixed-shape deterministic attention suite (bench_attn.exe --json)
if (Test-Path $benchAttn) {
    Write-Host "[perf] Running bench_attn --json..."
    $attnRes = Invoke-NativeCapture $benchAttn @("--json")
    if ($attnRes.exit_code -ne 0) { throw "bench_attn failed (exit $($attnRes.exit_code)): $($attnRes.lines -join "`n")" }
    $attnJson = ($attnRes.lines | Out-String)
    # Extract pure JSON array from stdout/stderr mix if any banner printed.
    $sIdx = $attnJson.IndexOf("[")
    $eIdx = $attnJson.LastIndexOf("]")
    if ($sIdx -lt 0 -or $eIdx -le $sIdx) { throw "Could not parse JSON from bench_attn output" }
    $attnItems = ($attnJson.Substring($sIdx, $eIdx - $sIdx + 1)) | ConvertFrom-Json
    foreach ($it in $attnItems) {
        Add-Kernel $it.id $it.phase $it.op $it.variant $it.shape $it.calls $it.us $it.tflops $it.gbs $it.note
    }
} else {
    Write-Warning "[perf] bench_attn.exe not found at $benchAttn — skipping attention suite."
}

# 2. LFM3-VL-2B end-to-end (warmed median)
if (Test-Path $Lfm3VlModel) {
    Write-Host "[perf] Running LFM3-VL-2B benchmarks ($Reps reps)..."
    $r = Invoke-LoomMedian "LFM3-VL-2B BF16 AR" @(
        "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
        "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
        "--no-thinking", "--max-new", "128", "--temperature", "0"
    ) $Reps
    if ($r.gpu) { $gpuName = $r.gpu }
    if ($r.arch) { $gpuArch = $r.arch }
    Add-Model "lfm3vl_short_bf16_ar" "LFM3-VL-2B" "Short Code $([char]0x00B7) BF16 AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.dec_n) tok"

    $r = Invoke-LoomMedian "LFM3-VL-2B INT8 AR" @(
        "--model", $Lfm3VlModel, "--kv-dtype", "int8", "--max-seq", "4096", "--chunk-size", "768",
        "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
        "--no-thinking", "--max-new", "128", "--temperature", "0"
    ) $Reps
    Add-Model "lfm3vl_short_i8_ar" "LFM3-VL-2B" "Short Code $([char]0x00B7) INT8 KV AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.dec_n) tok"

    if (Test-Path $Lfm3VlDraft) {
        $r = Invoke-LoomMedian "LFM3-VL-2B BF16 DFlash2 (code)" @(
            "--model", $Lfm3VlModel, "--draft", $Lfm3VlDraft, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
            "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
            "--no-thinking", "--max-new", "128", "--temperature", "0"
        ) $Reps
        Add-Model "lfm3vl_short_df2_code" "LFM3-VL-2B" "Short Code $([char]0x00B7) BF16 DFlash2" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc"

        $r = Invoke-LoomMedian "LFM3-VL-2B BF16 DFlash2 (JSON)" @(
            "--model", $Lfm3VlModel, "--draft", $Lfm3VlDraft, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
            "--prompt", "Return a JSON array of 5 objects with fields id (1-5), name, and role.",
            "--no-thinking", "--max-new", "128", "--temperature", "0"
        ) $Reps
        Add-Model "lfm3vl_short_df2_json" "LFM3-VL-2B" "Short JSON $([char]0x00B7) BF16 DFlash2" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc"
    }

    if ($Prompt128k -and (Test-Path $Prompt128k)) {
        $r = Invoke-LoomMedian "LFM3-VL-2B 128k BF16 AR" @(
            "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "131072", "--chunk-size", "768",
            "--prompt-file", $Prompt128k, "--no-thinking", "--max-new", "32", "--temperature", "0"
        ) 1
        Add-Model "lfm3vl_128k_bf16_ar" "LFM3-VL-2B" "128k ctx $([char]0x00B7) BF16 KV AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.pf_n) tok"

        $r = Invoke-LoomMedian "LFM3-VL-2B 128k INT8 AR" @(
            "--model", $Lfm3VlModel, "--kv-dtype", "int8", "--max-seq", "131072", "--chunk-size", "768",
            "--prompt-file", $Prompt128k, "--no-thinking", "--max-new", "32", "--temperature", "0"
        ) 1
        Add-Model "lfm3vl_128k_i8_ar" "LFM3-VL-2B" "128k ctx $([char]0x00B7) INT8 KV AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.pf_n) tok"
    }

    # Capture LFM3 decode GEMV kernel timings for regression tracking (matches 06a2b9e IDs).
    # Run one warmup pass before profiling and average across 16 decode steps to avoid cold token-0 spikes.
    Write-Host "[perf] Profiling LFM3-VL-2B decode kernels..."
    $null = Invoke-NativeCapture $loomRun @(
        "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
        "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
        "--no-thinking", "--max-new", "16", "--temperature", "0"
    )
    $profRes = Invoke-NativeCapture $loomRun @(
        "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
        "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
        "--no-thinking", "--max-new", "16", "--temperature", "0", "--profile"
    )
    if ($profRes.exit_code -eq 0) {
        $decRows = Parse-ProfileLines $profRes.lines "decode"
        $lfm3Map = @(
            @{ id = "dec_lmhead_1x2048x128k"; shape = "1x2048->128000"; phase = "Decode GEMV"; note = "LFM3 lm_head"; bytes = 2048.0 * 128000.0; flops = 2.0 * 2048.0 * 128000.0 }
            @{ id = "dec_down_1x7680x2048";   shape = "1x7680->2048";   phase = "Decode GEMV"; note = "LFM3 down FFN"; bytes = 7680.0 * 2048.0; flops = 2.0 * 7680.0 * 2048.0 }
            @{ id = "dec_preq_1x512x6144";    shape = "1x512->6144";    phase = "Decode GEMV"; note = "LFM3 conv in_proj preq"; bytes = 2048.0 * 6144.0; flops = 2.0 * 2048.0 * 6144.0 }
            @{ id = "dec_gu_silu_1x512x7680"; shape = "1x512->7680";    phase = "Decode GEMV"; note = "LFM3 fused gate+up+SiLU"; bytes = 2.0 * 2048.0 * 7680.0; flops = 4.0 * 2048.0 * 7680.0 }
            @{ id = "dec_o_1x2048x2048";      shape = "1x2048->2048";   phase = "Decode GEMV"; note = "tiny (event-inflated)"; bytes = 2048.0 * 2048.0; flops = 2.0 * 2048.0 * 2048.0 }
        )
        foreach ($spec in $lfm3Map) {
            $hit = $decRows | Where-Object { $_.shape -eq $spec.shape } | Select-Object -First 1
            if ($hit -and $hit.us -gt 0) {
                $tflops = $spec.flops / ($hit.us * 1e-6) / 1e12
                $gbs = $spec.bytes / ($hit.us * 1e-6) / 1e9
                $dispShape = if ($spec.id -eq "dec_preq_1x512x6144") { "1x2048->6144" } elseif ($spec.id -eq "dec_gu_silu_1x512x7680") { "1x2048->2x7680" } else { $hit.shape }
                Add-Kernel $spec.id $spec.phase $hit.op $hit.variant $dispShape $hit.calls $hit.us $tflops $gbs $spec.note
            }
        }
    } else {
        Write-Warning "[perf] LFM3-VL-2B --profile exited $LASTEXITCODE"
    }
}

# 3. LFM2.5-8B-A1B + DSpark end-to-end & verify M=9 MoE kernels
if (Test-Path $Lfm25Model) {
    Write-Host "[perf] Running LFM2.5-8B-A1B benchmarks ($Reps reps)..."
    $r = Invoke-LoomMedian "LFM2.5-8B-A1B Capital AR" @(
        "--model", $Lfm25Model, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1",
        "--prompt", "The capital of France is", "--no-thinking", "--max-new", "32", "--temperature", "0"
    ) $Reps
    Add-Model "lfm25_capital_ar" "LFM2.5-8B-A1B" "Capital (in=14) $([char]0x00B7) BF16 AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.dec_n) tok"

    if (Test-Path $Lfm25Draft) {
        $r = Invoke-LoomMedian "LFM2.5-8B-A1B Capital DSpark" @(
            "--model", $Lfm25Model, "--draft", $Lfm25Draft, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1024",
            "--prompt", "The capital of France is", "--no-thinking", "--max-new", "32", "--temperature", "0"
        ) $Reps
        $roundTot = if ($null -ne $r.draft_ms -and $null -ne $r.verify_ms) { [math]::Round($r.draft_ms + $r.markov_ms + $r.verify_ms + $r.ctx_ms, 2) } else { $null }
        Add-Model "lfm25_capital_dspark" "LFM2.5-8B-A1B" "Capital (in=14) $([char]0x00B7) BF16 DSpark" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc, round=$roundTot ms"

        $r = Invoke-LoomMedian "LFM2.5-8B-A1B Python DSpark" @(
            "--model", $Lfm25Model, "--draft", $Lfm25Draft, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1024",
            "--prompt", "Write a concise Python function to compute Fibonacci numbers iteratively with memoization notes.",
            "--no-thinking", "--max-new", "256", "--temperature", "0"
        ) $Reps
        $roundTot = if ($null -ne $r.draft_ms -and $null -ne $r.verify_ms) { [math]::Round($r.draft_ms + $r.markov_ms + $r.verify_ms + $r.ctx_ms, 2) } else { $null }
        Add-Model "lfm25_python_dspark" "LFM2.5-8B-A1B" "Python (in=23) $([char]0x00B7) BF16 DSpark" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc, round=$roundTot ms"

        if ($Prompt6k -and (Test-Path $Prompt6k)) {
            $r = Invoke-LoomMedian "LFM2.5-8B-A1B 6k DSpark" @(
                "--model", $Lfm25Model, "--draft", $Lfm25Draft, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1024",
                "--prompt-file", $Prompt6k, "--no-thinking", "--max-new", "128", "--temperature", "0"
            ) 1
            $roundTot = if ($null -ne $r.draft_ms -and $null -ne $r.verify_ms) { [math]::Round($r.draft_ms + $r.markov_ms + $r.verify_ms + $r.ctx_ms, 2) } else { $null }
            Add-Model "lfm25_6k_dspark" "LFM2.5-8B-A1B" "6k ctx $([char]0x00B7) BF16 DSpark" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.pf_n) tok, $($r.tok_rnd) tok/rnd, $($r.acc)% acc, round=$roundTot ms"
        }

        Write-Host "[perf] Profiling LFM2.5-8B-A1B verify M=9 kernels..."
        $env:LOOM_PROFILE_VERIFY_M = "9"
        $env:LOOM_PROFILE_SECTIONS = "draft,verify"
        try {
            $lfm2ProfRes = Invoke-NativeCapture $loomRun @(
                "--model", $Lfm25Model, "--draft", $Lfm25Draft, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1024",
                "--prompt", "Write a concise Python function to compute Fibonacci numbers iteratively with memoization notes.",
                "--no-thinking", "--max-new", "64", "--temperature", "0", "--profile"
            )
        } finally {
            Remove-Item Env:LOOM_PROFILE_VERIFY_M -ErrorAction SilentlyContinue
            Remove-Item Env:LOOM_PROFILE_SECTIONS -ErrorAction SilentlyContinue
        }
        if ($lfm2ProfRes.exit_code -eq 0) {
            $verRows = Parse-ProfileLines $lfm2ProfRes.lines "verify"
            $guHit = $verRows | Where-Object { $_.op -like "*moe_i4_w4a8_gu_silu*" } | Select-Object -First 1
            if ($guHit) {
                Add-Kernel "lfm25_ver9_moe_gu" "MoE / CCA" $guHit.op $guHit.variant "M=9, I=1792, K=2048" $guHit.calls $guHit.us $null $null "LFM2.5 verify M=9 fastgrp"
            }
            $dnHit = $verRows | Where-Object { $_.op -like "*moe_i4_w4a8_down*" } | Select-Object -First 1
            if ($dnHit) {
                Add-Kernel "lfm25_ver9_moe_down" "MoE / CCA" $dnHit.op $dnHit.variant "M=9, I=1792->2048" $dnHit.calls $dnHit.us $null $null "LFM2.5 verify M=9 fastgrp"
            }
        }
    }
}

# 4. Load schema-2 history and run regression check
$hist = Get-Content $historyPath -Raw | ConvertFrom-Json
$priorRuns = @($hist.runs | Where-Object { $_.commit -ne $commit })

function Find-BaselineKernel($id, $variant, $calls, $shape) {
    if ($BaselineCommit) {
        $br = $priorRuns | Where-Object { $_.commit -eq $BaselineCommit } | Select-Object -First 1
        if (-not $br) { return $null }
        $cand = @($br.kernels) | Where-Object { $_.id -eq $id -and $_.variant -eq $variant -and $_.calls -eq $calls -and (Shapes-Compatible $_.shape $shape) } | Select-Object -First 1
        if ($cand) { return @{ commit = $br.commit; item = $cand } }
        return $null
    }
    for ($i = $priorRuns.Count - 1; $i -ge 0; $i--) {
        $br = $priorRuns[$i]
        $cand = @($br.kernels) | Where-Object { $_.id -eq $id -and $_.variant -eq $variant -and $_.calls -eq $calls -and (Shapes-Compatible $_.shape $shape) } | Select-Object -First 1
        if ($cand) { return @{ commit = $br.commit; item = $cand } }
    }
    return $null
}

function Find-BaselineModel($id, $name) {
    if ($BaselineCommit) {
        $br = $priorRuns | Where-Object { $_.commit -eq $BaselineCommit } | Select-Object -First 1
        if (-not $br) { return $null }
        $cand = @($br.models) | Where-Object { $_.id -eq $id -and $_.name -eq $name } | Select-Object -First 1
        if ($cand) { return @{ commit = $br.commit; item = $cand } }
        return $null
    }
    for ($i = $priorRuns.Count - 1; $i -ge 0; $i--) {
        $br = $priorRuns[$i]
        $cand = @($br.models) | Where-Object { $_.id -eq $id -and $_.name -eq $name } | Select-Object -First 1
        if ($cand) { return @{ commit = $br.commit; item = $cand } }
    }
    return $null
}

$regressions = [System.Collections.Generic.List[object]]::new()
$noisyCount = 0
$gainCount = 0

Write-Host ""
Write-Host "[perf] === Regression Check (threshold: ${WarnPct}%) ==="
foreach ($k in $kernels) {
    $b = Find-BaselineKernel $k.id $k.variant $k.calls $k.shape
    if (-not $b -or $null -eq $b.item.us -or $b.item.us -le 0) { continue }
    $pct = (($k.us - $b.item.us) / $b.item.us) * 100.0
    $spread = Get-SpreadPct $k.note
    $prevSpread = Get-SpreadPct $b.item.note
    $isNoisy = (-not $StrictTiny) -and ($b.item.us -lt 20.0 -or $spread -gt 15.0 -or $prevSpread -gt 15.0)
    if ($pct -ge $WarnPct) {
        if ($isNoisy) {
            $noisyCount++
            Write-Host ("  [NOISY] kernel {0} vs {1}: {2:N2} -> {3:N2} us (+{4:N1}%, spread={5:N1}%)" -f $k.id, $b.commit, $b.item.us, $k.us, $pct, [math]::Max($spread, $prevSpread)) -ForegroundColor DarkYellow
        } else {
            Write-Host ("  [REG]   kernel {0} vs {1}: {2:N2} -> {3:N2} us (+{4:N1}%)" -f $k.id, $b.commit, $b.item.us, $k.us, $pct) -ForegroundColor Red
            $regressions.Add([ordered]@{
                kind = "kernel"; id = $k.id; metric = "us"; baseline_commit = $b.commit
                baseline = [math]::Round([double]$b.item.us, 2); current = [math]::Round([double]$k.us, 2)
                delta_pct = [math]::Round($pct, 1)
            })
        }
    } elseif ($pct -le -$WarnPct) {
        $gainCount++
        Write-Host ("  [GAIN]  kernel {0} vs {1}: {2:N2} -> {3:N2} us ({4:N1}%)" -f $k.id, $b.commit, $b.item.us, $k.us, $pct) -ForegroundColor Green
    } else {
        Write-Host ("  [OK]    kernel {0} vs {1}: {2:N2} -> {3:N2} us ({4:+0.0;-0.0;0.0}%)" -f $k.id, $b.commit, $b.item.us, $k.us, $pct)
    }
}

foreach ($m in $models) {
    $b = Find-BaselineModel $m.id $m.name
    if (-not $b) { continue }
    foreach ($field in @("pf_toks", "dec_toks")) {
        $prevV = $b.item.$field
        $curV = $m.$field
        if ($null -eq $prevV -or $null -eq $curV -or $prevV -le 0) { continue }
        $pct = (($curV - $prevV) / $prevV) * 100.0
        $isShortPf = ($field -eq "pf_toks" -and $prevV -lt 600.0)
        if ($pct -le -$WarnPct) {
            if ($isShortPf -and (-not $StrictTiny)) {
                $noisyCount++
                Write-Host ("  [NOISY] model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s ({5:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct) -ForegroundColor DarkYellow
            } else {
                Write-Host ("  [REG]   model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s ({5:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct) -ForegroundColor Red
                $regressions.Add([ordered]@{
                    kind = "model"; id = $m.id; metric = $field; baseline_commit = $b.commit
                    baseline = [math]::Round([double]$prevV, 1); current = [math]::Round([double]$curV, 1)
                    delta_pct = [math]::Round($pct, 1)
                })
            }
        } elseif ($pct -ge $WarnPct) {
            $gainCount++
            Write-Host ("  [GAIN]  model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s (+{5:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct) -ForegroundColor Green
        } else {
            Write-Host ("  [OK]    model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s ({5:+0.0;-0.0;0.0}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct)
        }
    }
}

if ($regressions.Count -gt 0) {
    Write-Warning "[perf] $($regressions.Count) REGRESSION(S) detected (>= ${WarnPct}%), $gainCount gain(s), $noisyCount noisy skipped."
} else {
    Write-Host "[perf] No regressions >= ${WarnPct}% ($gainCount gain(s), $noisyCount noisy skipped)." -ForegroundColor Green
}

if (-not $NoWrite) {
    $runNote = if ($Notes) { $Notes } else {
        "Schema-2 dashboard run (${Reps}x warmed median); $($regressions.Count) regression(s) >= ${WarnPct}%"
    }
    $newRun = [ordered]@{
        commit = $commit
        tag = $tag
        date = $date
        gpu = $gpuName
        arch = $gpuArch
        notes = $runNote
        regression_threshold_pct = $WarnPct
        regressions = @($regressions)
        kernels = @($kernels)
        models = @($models)
    }
    $allRuns = @($priorRuns)
    $allRuns += $newRun
    $outObj = [ordered]@{
        schema = 2
        project = if ($hist.project) { $hist.project } else { "Loom Inference Engine" }
        hardware = if ($hist.hardware) { $hist.hardware } else {
            [ordered]@{ gpu = $gpuName; arch = $gpuArch; peak_bw_gbs = 640.0; peak_i8_tflops = 390.0 }
        }
        runs = $allRuns
    }
    ($outObj | ConvertTo-Json -Depth 8) | Set-Content -Path $historyPath -Encoding UTF8
    Write-Host "[perf] Updated $historyPath for $commit ($($kernels.Count) kernels, $($models.Count) models)"
} else {
    Write-Host "[perf] -NoWrite set; history.json not modified."
}

if ($Publish -and (-not $NoWrite)) {
    git -C $repoRoot add "docs/perf/history.json"
    git -C $repoRoot commit -m "chore(perf): record benchmark run for $commit"
    git -C $repoRoot push origin main
}

if ($FailOnRegression -and $regressions.Count -gt 0) {
    exit 2
}
