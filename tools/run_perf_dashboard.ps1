<#
.SYNOPSIS
  Runs sequential Loom GPU benchmarks (schema 2) for docs/perf/history.json
  and warns on kernel or model performance regressions.
.EXAMPLE
  .\tools\run_perf_dashboard.ps1
  .\tools\run_perf_dashboard.ps1 -WarnPct 5 -FailOnRegression
  .\tools\run_perf_dashboard.ps1 -NoWrite
  .\tools\run_perf_dashboard.ps1 -Publish

.NOTES
  Clock/power robustness:
  - bench_attn stabilizes the GPU, records robust noise (IQR/MAD) and runs
    adaptive rounds until noise <= 1.5%.
  - Model workloads run adaptive warmed reps (Reps..MaxReps) until the sample
    spread of prefill/decode throughput is <= AdaptiveTargetPct.
  - LFM3 decode GEMV timings are event-free ABBA isolation via
    LOOM_PROFILE_ABLATE=1 (+ LOOM_PROFILE_ABLATE_FILTER for the 5 tracked
    kernels); event-inflated profile numbers are never regression-gated.
  - Regression decisions require |delta| >= max(WarnPct, 1.25 * measured noise);
    suppressed deltas are reported as NOISY.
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
    [int]$MaxReps = 7,
    [double]$AdaptiveTargetPct = 2.0,
    [double]$UnknownNoisePct = 2.0,
    [int]$StabilizeMs = 1500,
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
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$tagRaw = (git -C $repoRoot describe --tags --exact-match HEAD 2>$null)
$tagExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
$tag = if ($tagExit -eq 0 -and $tagRaw) { $tagRaw.Trim() } else { "" }
$date = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
$gpuName = "AMD Radeon RX 9070 XT"
$gpuArch = "gfx1201"
if ($MaxReps -lt $Reps) { $MaxReps = $Reps }

function Get-Median([double[]]$vals) {
    $valid = @($vals | Where-Object { $null -ne $_ } | Sort-Object)
    if ($valid.Count -eq 0) { return $null }
    $n = $valid.Count
    if (($n % 2) -eq 1) { return [double]$valid[($n - 1) / 2] }
    return 0.5 * ([double]$valid[$n / 2 - 1] + [double]$valid[$n / 2])
}

function Get-SampleStats([double[]]$vals) {
    $valid = @($vals | Where-Object { $null -ne $_ } | Sort-Object)
    $n = $valid.Count
    if ($n -eq 0) {
        return @{ median = $null; spread_pct = $null; noise_pct = $null; mad_pct = $null; n = 0 }
    }
    $med = if (($n % 2) -eq 1) { [double]$valid[[int](($n - 1) / 2)] } else { 0.5 * ([double]$valid[[int]($n / 2 - 1)] + [double]$valid[[int]($n / 2)]) }
    if ($n -lt 2 -or $med -le 0.0) {
        return @{ median = $med; spread_pct = 0.0; noise_pct = $null; mad_pct = $null; n = $n }
    }
    $spread = [double](($valid[$n - 1] - $valid[0]) / $med * 100.0)
    if ($n -lt 3) {
        return @{ median = $med; spread_pct = $spread; noise_pct = $null; mad_pct = $null; n = $n }
    }
    $devs = @($valid | ForEach-Object { [math]::Abs([double]$_ - $med) } | Sort-Object)
    $mad = if (($n % 2) -eq 1) { [double]$devs[[int](($n - 1) / 2)] } else { 0.5 * ([double]$devs[[int]($n / 2 - 1)] + [double]$devs[[int]($n / 2)]) }
    $madPct = $mad / $med * 100.0
    # Standard error of the sample median: SE ~= 1.2533 * (1.4826 * MAD) / sqrt(n).
    $se = 1.2533 * 1.4826 * $madPct / [math]::Sqrt($n)
    $t95Table = @(0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086)
    $t95 = if ($n -le 21) { [double]$t95Table[$n - 1] } else { 1.96 + 2.0 / $n }
    $ci95Mad = $t95 * $se
    # Sparse-outlier guard: MAD can collapse when >50% of samples are identical.
    $ci95Range = $spread / (1.5 * [math]::Sqrt($n))
    $ci95 = [math]::Max($ci95Mad, $ci95Range)
    return @{ median = $med; spread_pct = $spread; noise_pct = $ci95; mad_pct = $madPct; n = $n }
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
    $maxRuns = [math]::Max($reps, $MaxReps)
    $i = 0
    while ($i -lt $maxRuns) {
        $i++
        Write-Host "[perf]   run $i/$maxRuns`: $label"
        $res = Invoke-NativeCapture $loomRun $loomArgs
        if ($res.exit_code -ne 0) { throw "loom_run failed for $label (exit $($res.exit_code))" }
        $runs += (Parse-Run $res.lines)
        if ($i -ge $reps) {
            # Single-rep workloads (e.g. expensive 128k) and -Reps 1 do not
            # adapt: they have no reliable CI and are treated as unknown noise.
            if ($reps -lt 3) { break }
            $pfNow = @($runs | ForEach-Object { $_.pf_toks })
            $decNow = @($runs | ForEach-Object { $_.dec_toks })
            $msNow = @($runs | ForEach-Object { $_.dec_ms })
            $stPf = Get-SampleStats $pfNow
            $stDec = Get-SampleStats $decNow
            $stMs = Get-SampleStats $msNow
            $ciVals = @($stPf.noise_pct, $stDec.noise_pct, $stMs.noise_pct | Where-Object { $null -ne $_ })
            if ($ciVals.Count -eq 3 -and (($ciVals | Measure-Object -Maximum).Maximum -le $AdaptiveTargetPct)) { break }
        }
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
    $stPf = Get-SampleStats $pfVals
    $stDec = Get-SampleStats $decVals
    $stMs = Get-SampleStats $msVals
    return @{
        pf_toks = $stPf.median
        dec_toks = $stDec.median
        ms_tok = $stMs.median
        pf_spread_pct = $stPf.spread_pct
        dec_spread_pct = $stDec.spread_pct
        ms_spread_pct = $stMs.spread_pct
        pf_noise_pct = $stPf.noise_pct
        dec_noise_pct = $stDec.noise_pct
        ms_noise_pct = $stMs.noise_pct
        reps = $runs.Count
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

function Add-Kernel($id, $phase, $op, $variant, $shape, $calls, $us, $tflops, $gbs, $note, $spreadPct = $null, $noisePct = $null, $eventInflated = $false) {
    $kernels.Add([ordered]@{
        id = $id; phase = $phase; op = $op; variant = $variant; shape = $shape
        calls = [int]$calls; us = [math]::Round([double]$us, 2)
        spread_pct = if ($null -ne $spreadPct) { [math]::Round([double]$spreadPct, 2) } else { $null }
        noise_pct = if ($null -ne $noisePct) { [math]::Round([double]$noisePct, 2) } else { $null }
        event_inflated = [bool]$eventInflated
        ablate_us = $null
        ablate_iso_us = $null
        ablate_noise_pct = $null
        ablate_iso_noise_pct = $null
        tflops = if ($null -ne $tflops) { [math]::Round([double]$tflops, 2) } else { $null }
        gbs = if ($null -ne $gbs) { [math]::Round([double]$gbs, 1) } else { $null }
        note = $note
    })
}

function Add-Model($id, $group, $name, $pfToks, $decToks, $msTok, $kvMb, $notes, $reps = $null, $pfSpread = $null, $decSpread = $null, $pfNoise = $null, $decNoise = $null) {
    $models.Add([ordered]@{
        id = $id; group = $group; name = $name
        pf_toks = if ($null -ne $pfToks) { [math]::Round([double]$pfToks, 1) } else { $null }
        dec_toks = if ($null -ne $decToks) { [math]::Round([double]$decToks, 1) } else { $null }
        ms_tok = if ($null -ne $msTok) { [math]::Round([double]$msTok, 2) } else { $null }
        kv_mb = if ($null -ne $kvMb) { [math]::Round([double]$kvMb, 1) } else { $null }
        pf_spread_pct = if ($null -ne $pfSpread) { [math]::Round([double]$pfSpread, 2) } else { $null }
        dec_spread_pct = if ($null -ne $decSpread) { [math]::Round([double]$decSpread, 2) } else { $null }
        pf_noise_pct = if ($null -ne $pfNoise) { [math]::Round([double]$pfNoise, 2) } else { $null }
        dec_noise_pct = if ($null -ne $decNoise) { [math]::Round([double]$decNoise, 2) } else { $null }
        reps = if ($null -ne $reps) { [int]$reps } else { $null }
        notes = $notes
    })
}

function Parse-AblateRows([string[]]$lines) {
    $rows = @()
    foreach ($ln in $lines) {
        $s = "$ln"
        if ($s -match "^\[ablate-row\]\s+delta_us=([0-9.-]+)\s+iso_us=([0-9.-]+)\s+delta_noise_pct=([0-9.-]+)\s+iso_noise_pct=([0-9.-]+)\s+calls=(\d+)\s+label=(.*)$") {
            $rows += [ordered]@{
                delta_us = [double]$Matches[1]
                iso_us = [double]$Matches[2]
                delta_noise_pct = [double]$Matches[3]
                iso_noise_pct = [double]$Matches[4]
                calls = [int]$Matches[5]
                label = $Matches[6].Trim()
            }
        }
    }
    return $rows
}

function Apply-AblationRows($ablateRows) {
    foreach ($row in $ablateRows) {
        if ($row.label -match "^(\S+)\s+\(([^)]+)\)\s+\[([^\]]+)\]$") {
            $op = $Matches[1]; $variant = $Matches[2]; $shape = $Matches[3]
            # Map profile-label shapes to the dashboard display shapes.
            if ($op -like "core.linear_i8_w8a8_preq@v2" -and $shape -eq "1x512->6144") {
                $shape = "1x2048->6144"
            } elseif ($op -like "core.linear_i8_w8a8_gu_silu_preq@v2" -and $shape -eq "1x512->7680") {
                $shape = "1x2048->2x7680"
            }
            $hit = @($kernels | Where-Object {
                $_.op -eq $op -and $_.variant -eq $variant -and $_.shape -eq $shape -and $_.calls -eq $row.calls
            }) | Select-Object -First 1
            if ($hit) {
                $hit["ablate_us"] = [math]::Round($row.delta_us, 2)
                $hit["ablate_iso_us"] = [math]::Round($row.iso_us, 2)
                $hit["ablate_noise_pct"] = [math]::Round($row.delta_noise_pct, 2)
                $hit["ablate_iso_noise_pct"] = [math]::Round($row.iso_noise_pct, 2)
            } else {
                Write-Warning "[perf] ablation row did not match any kernel: $($row.label)"
            }
        } else {
            Write-Warning "[perf] could not parse ablation label: $($row.label)"
        }
    }
}

# 1. Fixed-shape deterministic attention suite (bench_attn.exe --json)
if (Test-Path $benchAttn) {
    Write-Host "[perf] Running bench_attn --json (stabilize ${StabilizeMs} ms, adaptive rounds)..."
    $attnTmp = Join-Path ([System.IO.Path]::GetTempPath()) ("loom_bench_attn_" + $PID + ".json")
    Remove-Item $attnTmp -ErrorAction SilentlyContinue
    $attnRes = Invoke-NativeCapture $benchAttn @(
        "--json", "--json-out", $attnTmp, "--warmup", "20", "--rounds", "7", "--max-rounds", "21",
        "--target-ci", "1.5", "--stabilize-ms", "$StabilizeMs"
    )
    if ($attnRes.exit_code -ne 0) {
        Remove-Item $attnTmp -ErrorAction SilentlyContinue
        throw "bench_attn failed (exit $($attnRes.exit_code)): $($attnRes.lines -join "`n")"
    }
    if (Test-Path $attnTmp) {
        $attnJson = Get-Content $attnTmp -Raw
        Remove-Item $attnTmp -ErrorAction SilentlyContinue
        $attnItems = @($attnJson | ConvertFrom-Json)
    } else {
        # Fallback for an older binary without --json-out: extract the JSON array.
        $jsonStart = -1; $jsonEnd = -1
        for ($li = 0; $li -lt $attnRes.lines.Count; $li++) {
            if ($jsonStart -lt 0 -and $attnRes.lines[$li].Trim() -eq "[") { $jsonStart = $li }
            elseif ($jsonStart -ge 0 -and $attnRes.lines[$li].Trim() -eq "]") { $jsonEnd = $li; break }
        }
        if ($jsonStart -ge 0 -and $jsonEnd -gt $jsonStart) {
            $attnItems = @(($attnRes.lines[$jsonStart..$jsonEnd] -join "`n") | ConvertFrom-Json)
        } else {
            throw "Could not parse JSON from bench_attn output (and --json-out file was not written)"
        }
    }
    foreach ($it in $attnItems) {
        Add-Kernel $it.id $it.phase $it.op $it.variant $it.shape $it.calls $it.us $it.tflops $it.gbs $it.note $it.spread_pct $it.noise_pct $false
    }
} else {
    Write-Warning "[perf] bench_attn.exe not found at $benchAttn — skipping attention suite."
}

# 2. LFM3-VL-2B end-to-end (warmed median)
if (Test-Path $Lfm3VlModel) {
    Write-Host "[perf] Running LFM3-VL-2B benchmarks ($Reps..$MaxReps adaptive reps)..."
    $r = Invoke-LoomMedian "LFM3-VL-2B BF16 AR" @(
        "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
        "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
        "--no-thinking", "--max-new", "128", "--temperature", "0"
    ) $Reps
    if ($r.gpu) { $gpuName = $r.gpu }
    if ($r.arch) { $gpuArch = $r.arch }
    Add-Model "lfm3vl_short_bf16_ar" "LFM3-VL-2B" "Short Code $([char]0x00B7) BF16 AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.dec_n) tok" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct

    $r = Invoke-LoomMedian "LFM3-VL-2B INT8 AR" @(
        "--model", $Lfm3VlModel, "--kv-dtype", "int8", "--max-seq", "4096", "--chunk-size", "768",
        "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
        "--no-thinking", "--max-new", "128", "--temperature", "0"
    ) $Reps
    Add-Model "lfm3vl_short_i8_ar" "LFM3-VL-2B" "Short Code $([char]0x00B7) INT8 KV AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.dec_n) tok" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct

    if (Test-Path $Lfm3VlDraft) {
        $r = Invoke-LoomMedian "LFM3-VL-2B BF16 DFlash2 (code)" @(
            "--model", $Lfm3VlModel, "--draft", $Lfm3VlDraft, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
            "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
            "--no-thinking", "--max-new", "128", "--temperature", "0"
        ) $Reps
        Add-Model "lfm3vl_short_df2_code" "LFM3-VL-2B" "Short Code $([char]0x00B7) BF16 DFlash2" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct

        $r = Invoke-LoomMedian "LFM3-VL-2B BF16 DFlash2 (JSON)" @(
            "--model", $Lfm3VlModel, "--draft", $Lfm3VlDraft, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
            "--prompt", "Return a JSON array of 5 objects with fields id (1-5), name, and role.",
            "--no-thinking", "--max-new", "128", "--temperature", "0"
        ) $Reps
        Add-Model "lfm3vl_short_df2_json" "LFM3-VL-2B" "Short JSON $([char]0x00B7) BF16 DFlash2" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct
    }

    if ($Prompt128k -and (Test-Path $Prompt128k)) {
        $r = Invoke-LoomMedian "LFM3-VL-2B 128k BF16 AR" @(
            "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "131072", "--chunk-size", "768",
            "--prompt-file", $Prompt128k, "--no-thinking", "--max-new", "32", "--temperature", "0"
        ) 1
        Add-Model "lfm3vl_128k_bf16_ar" "LFM3-VL-2B" "128k ctx $([char]0x00B7) BF16 KV AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.pf_n) tok" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct

        $r = Invoke-LoomMedian "LFM3-VL-2B 128k INT8 AR" @(
            "--model", $Lfm3VlModel, "--kv-dtype", "int8", "--max-seq", "131072", "--chunk-size", "768",
            "--prompt-file", $Prompt128k, "--no-thinking", "--max-new", "32", "--temperature", "0"
        ) 1
        Add-Model "lfm3vl_128k_i8_ar" "LFM3-VL-2B" "128k ctx $([char]0x00B7) INT8 KV AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.pf_n) tok" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct
    }

    # Capture LFM3 decode GEMV kernel timings for regression tracking (matches 06a2b9e IDs).
    # Run one warmup pass before profiling and average across 16 decode steps to avoid cold token-0 spikes.
    Write-Host "[perf] Profiling LFM3-VL-2B decode kernels..."
    $null = Invoke-NativeCapture $loomRun @(
        "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
        "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
        "--no-thinking", "--max-new", "16", "--temperature", "0"
    )
    $env:LOOM_PROFILE_SECTIONS = "decode"
    $env:LOOM_PROFILE_ABLATE = "1"
    $env:LOOM_PROFILE_ABLATE_FILTER = "1x2048->128000,1x7680->2048,1x512->6144,1x512->7680,1x2048->2048"
    try {
        $profRes = Invoke-NativeCapture $loomRun @(
            "--model", $Lfm3VlModel, "--kv-dtype", "bf16", "--max-seq", "4096", "--chunk-size", "768",
            "--prompt", "Write a Python function to check if a number is prime. Return only the code.",
            "--no-thinking", "--max-new", "16", "--temperature", "0", "--profile"
        )
    } finally {
        Remove-Item Env:LOOM_PROFILE_SECTIONS -ErrorAction SilentlyContinue
        Remove-Item Env:LOOM_PROFILE_ABLATE -ErrorAction SilentlyContinue
        Remove-Item Env:LOOM_PROFILE_ABLATE_FILTER -ErrorAction SilentlyContinue
    }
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
                Add-Kernel $spec.id $spec.phase $hit.op $hit.variant $dispShape $hit.calls $hit.us $tflops $gbs $spec.note $null $null $true
            }
        }
        $ablateRows = Parse-AblateRows $profRes.lines
        if ($ablateRows.Count -gt 0) {
            Apply-AblationRows $ablateRows
            Write-Host "[perf]   attached $($ablateRows.Count) ABBA ablation measurement(s)"
        } else {
            Write-Warning "[perf]   LFM3 --profile produced no ABBA ablation rows"
        }
    } else {
        Write-Warning "[perf] LFM3-VL-2B --profile exited $LASTEXITCODE"
    }
}

# 3. LFM2.5-8B-A1B + DSpark end-to-end & verify M=9 MoE kernels
if (Test-Path $Lfm25Model) {
    Write-Host "[perf] Running LFM2.5-8B-A1B benchmarks ($Reps..$MaxReps adaptive reps)..."
    $r = Invoke-LoomMedian "LFM2.5-8B-A1B Capital AR" @(
        "--model", $Lfm25Model, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1",
        "--prompt", "The capital of France is", "--no-thinking", "--max-new", "32", "--temperature", "0"
    ) $Reps
    Add-Model "lfm25_capital_ar" "LFM2.5-8B-A1B" "Capital (in=14) $([char]0x00B7) BF16 AR" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.dec_n) tok" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct

    if (Test-Path $Lfm25Draft) {
        $r = Invoke-LoomMedian "LFM2.5-8B-A1B Capital DSpark" @(
            "--model", $Lfm25Model, "--draft", $Lfm25Draft, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1024",
            "--prompt", "The capital of France is", "--no-thinking", "--max-new", "32", "--temperature", "0"
        ) $Reps
        $roundTot = if ($null -ne $r.draft_ms -and $null -ne $r.verify_ms) { [math]::Round($r.draft_ms + $r.markov_ms + $r.verify_ms + $r.ctx_ms, 2) } else { $null }
        Add-Model "lfm25_capital_dspark" "LFM2.5-8B-A1B" "Capital (in=14) $([char]0x00B7) BF16 DSpark" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc, round=$roundTot ms" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct

        $r = Invoke-LoomMedian "LFM2.5-8B-A1B Python DSpark" @(
            "--model", $Lfm25Model, "--draft", $Lfm25Draft, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1024",
            "--prompt", "Write a concise Python function to compute Fibonacci numbers iteratively with memoization notes.",
            "--no-thinking", "--max-new", "256", "--temperature", "0"
        ) $Reps
        $roundTot = if ($null -ne $r.draft_ms -and $null -ne $r.verify_ms) { [math]::Round($r.draft_ms + $r.markov_ms + $r.verify_ms + $r.ctx_ms, 2) } else { $null }
        Add-Model "lfm25_python_dspark" "LFM2.5-8B-A1B" "Python (in=23) $([char]0x00B7) BF16 DSpark" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.tok_rnd) tok/rnd, $($r.acc)% acc, round=$roundTot ms" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct

        if ($Prompt6k -and (Test-Path $Prompt6k)) {
            $r = Invoke-LoomMedian "LFM2.5-8B-A1B 6k DSpark" @(
                "--model", $Lfm25Model, "--draft", $Lfm25Draft, "--kv-dtype", "bf16", "--max-seq", "65536", "--chunk-size", "1024",
                "--prompt-file", $Prompt6k, "--no-thinking", "--max-new", "128", "--temperature", "0"
            ) 1
            $roundTot = if ($null -ne $r.draft_ms -and $null -ne $r.verify_ms) { [math]::Round($r.draft_ms + $r.markov_ms + $r.verify_ms + $r.ctx_ms, 2) } else { $null }
            Add-Model "lfm25_6k_dspark" "LFM2.5-8B-A1B" "6k ctx $([char]0x00B7) BF16 DSpark" $r.pf_toks $r.dec_toks $r.ms_tok $r.kv_mb "$($r.pf_n) tok, $($r.tok_rnd) tok/rnd, $($r.acc)% acc, round=$roundTot ms" $r.reps $r.pf_spread_pct $r.dec_spread_pct $r.pf_noise_pct $r.dec_noise_pct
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
                Add-Kernel "lfm25_ver9_moe_gu" "MoE / CCA" $guHit.op $guHit.variant "M=9, I=1792, K=2048" $guHit.calls $guHit.us $null $null "LFM2.5 verify M=9 fastgrp (event profile)" $null 3.0 $false
            }
            $dnHit = $verRows | Where-Object { $_.op -like "*moe_i4_w4a8_down*" } | Select-Object -First 1
            if ($dnHit) {
                Add-Kernel "lfm25_ver9_moe_down" "MoE / CCA" $dnHit.op $dnHit.variant "M=9, I=1792->2048" $dnHit.calls $dnHit.us $null $null "LFM2.5 verify M=9 fastgrp (event profile)" $null 3.0 $false
            }
        }
    }
}

# 4. Load schema-2 history and run regression check
$hist = Get-Content $historyPath -Raw | ConvertFrom-Json
$priorRuns = @($hist.runs | Where-Object { $_.commit -ne $commit })

function Find-KernelInRun($run, $id, $variant, $calls, $shape) {
    $cands = @($run.kernels | Where-Object {
        $_.id -eq $id -and $_.calls -eq $calls -and (Shapes-Compatible $_.shape $shape)
    })
    if ($cands.Count -eq 0) { return $null }
    # Prefer an exact variant match within the latest compatible run, but if the
    # variant id changed (new kernel implementation) compare against it instead
    # of silently falling back to an older run's kernel.
    $exact = @($cands | Where-Object { $_.variant -eq $variant }) | Select-Object -First 1
    $item = if ($exact) { $exact } else { $cands | Select-Object -First 1 }
    return @{
        commit = $run.commit
        item = $item
        variant_mismatch = ($item.variant -ne $variant)
    }
}

function Find-BaselineKernel($id, $variant, $calls, $shape) {
    if ($BaselineCommit) {
        $br = $priorRuns | Where-Object { $_.commit -eq $BaselineCommit } | Select-Object -First 1
        if (-not $br) { return $null }
        return Find-KernelInRun $br $id $variant $calls $shape
    }
    for ($i = $priorRuns.Count - 1; $i -ge 0; $i--) {
        $r = Find-KernelInRun $priorRuns[$i] $id $variant $calls $shape
        if ($r) { return $r }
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

function Get-KernelNoisePct($item) {
    if ($null -ne $item.noise_pct) { return [double]$item.noise_pct }
    if ($null -ne $item.spread_pct) { return [double]$item.spread_pct }
    return Get-SpreadPct $item.note
}

function Get-AblateNoisePct($item) {
    if ($null -ne $item.ablate_noise_pct) { return [double]$item.ablate_noise_pct }
    return 0.0
}

function Get-ModelSpreadPct($item, [string]$field) {
    $prop = if ($field -eq "pf_toks") { "pf_spread_pct" } else { "dec_spread_pct" }
    if ($null -ne $item.$prop) { return [double]$item.$prop }
    return 0.0
}

function Get-ModelNoisePct($item, [string]$field) {
    $prop = if ($field -eq "pf_toks") { "pf_noise_pct" } else { "dec_noise_pct" }
    if ($null -ne $item.$prop) { return [double]$item.$prop }
    return [double]$UnknownNoisePct
}

$regressions = [System.Collections.Generic.List[object]]::new()
$noisyCount = 0
$gainCount = 0
$skippedAblate = 0

Write-Host ""
Write-Host "[perf] === Regression Check (threshold: ${WarnPct}%, noise-gated) ==="
foreach ($k in $kernels) {
    $b = Find-BaselineKernel $k.id $k.variant $k.calls $k.shape
    if (-not $b) { continue }
    if ($b.variant_mismatch) {
        Write-Host ("  [VARIANT] kernel {0}: {1} -> {2} (comparing timings across variants)" -f $k.id, $b.item.variant, $k.variant) -ForegroundColor DarkCyan
    }
    $metricName = "us"
    $curUs = $k.us
    $baseUs = $b.item.us
    $noiseCur = Get-KernelNoisePct $k
    $noisePrev = Get-KernelNoisePct $b.item
    $hasCurIso = ($null -ne $k.ablate_iso_us -and [double]$k.ablate_iso_us -gt 0)
    $hasPrevIso = ($null -ne $b.item.ablate_iso_us -and [double]$b.item.ablate_iso_us -gt 0)
    $hasCurAbl = ($null -ne $k.ablate_us -and [double]$k.ablate_us -gt 0)
    $hasPrevAbl = ($null -ne $b.item.ablate_us -and [double]$b.item.ablate_us -gt 0)
    if ($hasCurIso -and $hasPrevIso) {
        # Event-free ABBA isolation is the preferred metric when both runs have it
        # (avoids noisy full-minus-skip subtraction for single-call kernels).
        $metricName = "ablate_iso_us"
        $curUs = [double]$k.ablate_iso_us
        $baseUs = [double]$b.item.ablate_iso_us
        $noiseCur = if ($null -ne $k.ablate_iso_noise_pct) { [double]$k.ablate_iso_noise_pct } else { 0.0 }
        $noisePrev = if ($null -ne $b.item.ablate_iso_noise_pct) { [double]$b.item.ablate_iso_noise_pct } else { 0.0 }
    } elseif ($hasCurAbl -and $hasPrevAbl) {
        $metricName = "ablate_us"
        $curUs = [double]$k.ablate_us
        $baseUs = [double]$b.item.ablate_us
        $noiseCur = Get-AblateNoisePct $k
        $noisePrev = Get-AblateNoisePct $b.item
    } elseif ([bool]$k.event_inflated -or [bool]$b.item.event_inflated) {
        if ($StrictTiny) {
            # keep legacy event comparison only in strict mode
        } else {
            Write-Host ("  [SKIP]  kernel {0} vs {1}: event-profiled metric without matching ABBA baseline" -f $k.id, $b.commit) -ForegroundColor DarkGray
            $skippedAblate++
            continue
        }
    }
    if ($null -eq $curUs -or $null -eq $baseUs -or $baseUs -le 0) { continue }
    $pct = (($curUs - $baseUs) / $baseUs) * 100.0
    # Pre-0.0.7 history entries have no CI/noise/ablation metadata. Their single
    # measured value cannot distinguish cross-session GPU clock/power drift from
    # a code regression (e.g. short SDPA kernels swing 30-57 us across runs), so
    # do not hard-gate kernel deltas against a legacy baseline unless -StrictTiny.
    $legacyBaseline = ($null -eq $b.item.noise_pct -and $null -eq $b.item.spread_pct -and $null -eq $b.item.ablate_iso_us)
    if ($legacyBaseline -and (-not $StrictTiny)) {
        if ([math]::Abs($pct) -ge $WarnPct) {
            $noisyCount++
            Write-Host ("  [NOISY] kernel {0} vs {1}: {2:N2} -> {3:N2} us ({4:+0.0;-0.0}%, legacy baseline lacks CI metadata; skipped)" -f $k.id, $b.commit, $baseUs, $curUs, $pct) -ForegroundColor DarkYellow
        } else {
            Write-Host ("  [OK]    kernel {0} vs {1}: {2:N2} -> {3:N2} us ({4:+0.0;-0.0;0.0}%, legacy baseline)" -f $k.id, $b.commit, $baseUs, $curUs, $pct)
        }
        continue
    }
    $effNoise = [math]::Max($noiseCur, $noisePrev)
    $minDelta = [math]::Max($WarnPct, 1.25 * $effNoise)
    $isNoisy = (-not $StrictTiny) -and (
        ($metricName -eq "us" -and $baseUs -lt 20.0) -or
        ($effNoise -gt 12.0) -or
        ($effNoise -gt 0.0 -and [math]::Abs($pct) -lt $minDelta))
    if ($pct -ge $WarnPct) {
        if ($isNoisy) {
            $noisyCount++
            Write-Host ("  [NOISY] kernel {0} vs {1}: {2:N2} -> {3:N2} us (+{4:N1}%, noise={5:N1}%)" -f $k.id, $b.commit, $baseUs, $curUs, $pct, $effNoise) -ForegroundColor DarkYellow
        } else {
            Write-Host ("  [REG]   kernel {0} vs {1}: {2:N2} -> {3:N2} us (+{4:N1}%, {5}, noise={6:N1}%)" -f $k.id, $b.commit, $baseUs, $curUs, $pct, $metricName, $effNoise) -ForegroundColor Red
            $regressions.Add([ordered]@{
                kind = "kernel"; id = $k.id; metric = $metricName; baseline_commit = $b.commit
                baseline = [math]::Round([double]$baseUs, 2); current = [math]::Round([double]$curUs, 2)
                delta_pct = [math]::Round($pct, 1)
                variant_changed = [bool]$b.variant_mismatch
            })
        }
    } elseif ($pct -le -$WarnPct) {
        if ($isNoisy) {
            $noisyCount++
            Write-Host ("  [NOISY] kernel {0} vs {1}: {2:N2} -> {3:N2} us ({4:N1}%, noise={5:N1}%)" -f $k.id, $b.commit, $baseUs, $curUs, $pct, $effNoise) -ForegroundColor DarkYellow
        } else {
            $gainCount++
            Write-Host ("  [GAIN]  kernel {0} vs {1}: {2:N2} -> {3:N2} us ({4:N1}%, {5})" -f $k.id, $b.commit, $baseUs, $curUs, $pct, $metricName) -ForegroundColor Green
        }
    } else {
        Write-Host ("  [OK]    kernel {0} vs {1}: {2:N2} -> {3:N2} us ({4:+0.0;-0.0;0.0}%, {5}, noise={6:N1}%)" -f $k.id, $b.commit, $baseUs, $curUs, $pct, $metricName, $effNoise)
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
        $noiseCur = Get-ModelNoisePct $m $field
        $noisePrev = Get-ModelNoisePct $b.item $field
        $effNoise = [math]::Max($noiseCur, $noisePrev)
        $effSpread = [math]::Max((Get-ModelSpreadPct $m $field), (Get-ModelSpreadPct $b.item $field))
        $minDelta = [math]::Max($WarnPct, 1.25 * $effNoise)
        $isNoisy = (-not $StrictTiny) -and (
            ($effSpread -gt 15.0) -or
            ($effNoise -gt 0.0 -and [math]::Abs($pct) -lt $minDelta))
        if ($pct -le -$WarnPct) {
            if (($isShortPf -or $isNoisy) -and (-not $StrictTiny)) {
                $noisyCount++
                Write-Host ("  [NOISY] model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s ({5:N1}%, CI95=+/-{6:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct, $effNoise) -ForegroundColor DarkYellow
            } else {
                Write-Host ("  [REG]   model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s ({5:N1}%, CI95=+/-{6:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct, $effNoise) -ForegroundColor Red
                $regressions.Add([ordered]@{
                    kind = "model"; id = $m.id; metric = $field; baseline_commit = $b.commit
                    baseline = [math]::Round([double]$prevV, 1); current = [math]::Round([double]$curV, 1)
                    delta_pct = [math]::Round($pct, 1)
                })
            }
        } elseif ($pct -ge $WarnPct) {
            if ($isNoisy) {
                $noisyCount++
                Write-Host ("  [NOISY] model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s (+{5:N1}%, CI95=+/-{6:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct, $effNoise) -ForegroundColor DarkYellow
            } else {
                $gainCount++
                Write-Host ("  [GAIN]  model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s (+{5:N1}%, CI95=+/-{6:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct, $effNoise) -ForegroundColor Green
            }
        } else {
            Write-Host ("  [OK]    model  {0}.{1} vs {2}: {3:N1} -> {4:N1} tok/s ({5:+0.0;-0.0;0.0}%, CI95=+/-{6:N1}%)" -f $m.id, $field, $b.commit, $prevV, $curV, $pct, $effNoise)
        }
    }
}

if ($regressions.Count -gt 0) {
    Write-Warning "[perf] $($regressions.Count) REGRESSION(S) detected (>= ${WarnPct}%), $gainCount gain(s), $noisyCount noisy skipped, $skippedAblate ablation-pending skipped."
} else {
    Write-Host "[perf] No regressions >= ${WarnPct}% ($gainCount gain(s), $noisyCount noisy skipped, $skippedAblate ablation-pending skipped)." -ForegroundColor Green
}

if (-not $NoWrite) {
    $runNote = if ($Notes) { $Notes } else {
        "Schema-2 dashboard run (${Reps}-${MaxReps}x adaptive warmed median, ${StabilizeMs} ms stabilize, noise-gated); $($regressions.Count) regression(s) >= ${WarnPct}%"
    }
    $newRun = [ordered]@{
        commit = $commit
        tag = $tag
        date = $date
        gpu = $gpuName
        arch = $gpuArch
        notes = $runNote
        regression_threshold_pct = $WarnPct
        adaptive_reps = @{ min = $Reps; max = $MaxReps; target_spread_pct = $AdaptiveTargetPct }
        stabilize_ms = $StabilizeMs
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
