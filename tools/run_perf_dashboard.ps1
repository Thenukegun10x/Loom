<#
.SYNOPSIS
  Runs sequential Loom GPU benchmarks on the current commit and appends results to docs/perf/history.json.
.EXAMPLE
  .\tools\run_perf_dashboard.ps1
  .\tools\run_perf_dashboard.ps1 -Publish
#>
[CmdletBinding()]
param(
    [string]$Lfm3VlModel = "G:\Models Hip Inference\LFM3-VL-2B\lfm3-vl-2b-i8.loom",
    [string]$Lfm3VlDraft = "G:\Models Hip Inference\LFM3-VL-2B-DFlash2\lfm3-vl-2b-dflash2-vl-i8.loom",
    [string]$Prompt128k = "",
    [string]$Notes = "",
    [switch]$Publish
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$loomRun = Join-Path $repoRoot "build\windows-release\loom_run.exe"
$historyPath = Join-Path $repoRoot "docs\perf\history.json"

if (-not (Test-Path $loomRun)) { throw "loom_run.exe not found at $loomRun" }
if (-not (Test-Path $Lfm3VlModel)) { throw "Model not found: $Lfm3VlModel" }

$commit = (git -C $repoRoot rev-parse --short HEAD).Trim()
$tag = (git -C $repoRoot describe --tags --exact-match HEAD 2>$null)
$date = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")

function Parse-Run([string[]]$lines) {
    $out = @{ pf_toks = $null; pf_ms = $null; pf_n = $null; dec_toks = $null; dec_ms = $null; dec_n = $null; acc = $null; tok_rnd = $null; kv_mb = $null }
    foreach ($ln in $lines) {
        if ($ln -match "kv=([0-9.]+)\s*MB") { $out.kv_mb = [double]$Matches[1] }
        if ($ln -match "prefill=([0-9]+)\s*tok\s*\(([0-9.]+)\s*ms,\s*([0-9.]+)\s*tok/s\)\s*\|\s*decode=([0-9]+)\s*tok\s*\(([0-9.]+)\s*ms,\s*([0-9.]+)\s*ms/tok,\s*([0-9.]+)\s*tok/s\)") {
            $out.pf_n = [int]$Matches[1]; $out.pf_ms = [double]$Matches[2]; $out.pf_toks = [double]$Matches[3]
            $out.dec_n = [int]$Matches[4]; $out.dec_ms = [double]$Matches[6]; $out.dec_toks = [double]$Matches[7]
        }
        if ($ln -match "([0-9.]+)\s*tok/round,\s*([0-9.]+)%\s*acceptance") {
            $out.tok_rnd = [double]$Matches[1]; $out.acc = [double]$Matches[2]
        }
    }
    return $out
}

$metrics = [System.Collections.Generic.List[object]]::new()
function Add-M($id, $group, $name, $unit, $better, $value, $detail) {
    $metrics.Add([ordered]@{ id=$id; group=$group; name=$name; unit=$unit; better=$better; value=[math]::Round([double]$value, 2); detail=$detail })
}

Write-Host "[perf] Running LFM3-VL-2B short BF16 AR..."
$r = Parse-Run (& $loomRun --model $Lfm3VlModel --kv-dtype bf16 --max-seq 4096 --chunk-size 768 --prompt "Write a Python function to check if a number is prime. Return only the code." --no-thinking --max-new 128 --temperature 0 2>&1)
Add-M "lfm3vl_short_bf16_ar_pf" "LFM3-VL" "LFM3-VL-2B Short Code BF16 AR (prefill)" "tok/s" "higher" $r.pf_toks "$($r.pf_n) tok, $($r.pf_ms) ms"
Add-M "lfm3vl_short_bf16_ar_dec" "LFM3-VL" "LFM3-VL-2B Short Code BF16 AR (decode)" "tok/s" "higher" $r.dec_toks "$($r.dec_n) tok, $($r.dec_ms) ms/tok, $($r.kv_mb) MB KV"

Write-Host "[perf] Running LFM3-VL-2B short INT8 KV AR..."
$r = Parse-Run (& $loomRun --model $Lfm3VlModel --kv-dtype int8 --max-seq 4096 --chunk-size 768 --prompt "Write a Python function to check if a number is prime. Return only the code." --no-thinking --max-new 128 --temperature 0 2>&1)
Add-M "lfm3vl_short_i8_ar_pf" "LFM3-VL" "LFM3-VL-2B Short Code INT8 KV AR (prefill)" "tok/s" "higher" $r.pf_toks "$($r.pf_n) tok, $($r.pf_ms) ms"
Add-M "lfm3vl_short_i8_ar_dec" "LFM3-VL" "LFM3-VL-2B Short Code INT8 KV AR (decode)" "tok/s" "higher" $r.dec_toks "$($r.dec_n) tok, $($r.dec_ms) ms/tok, $($r.kv_mb) MB KV"

if (Test-Path $Lfm3VlDraft) {
    Write-Host "[perf] Running LFM3-VL-2B short BF16 DFlash2 (code)..."
    $r = Parse-Run (& $loomRun --model $Lfm3VlModel --draft $Lfm3VlDraft --kv-dtype bf16 --max-seq 4096 --chunk-size 768 --prompt "Write a Python function to check if a number is prime. Return only the code." --no-thinking --max-new 128 --temperature 0 2>&1)
    Add-M "lfm3vl_short_df2_code_dec" "DFlash2" "LFM3-VL-2B Short Code BF16 DFlash2 (decode)" "tok/s" "higher" $r.dec_toks "$($r.dec_n) tok, $($r.dec_ms) ms/tok, $($r.tok_rnd) tok/rnd, $($r.acc)% acc"

    Write-Host "[perf] Running LFM3-VL-2B short BF16 DFlash2 (JSON)..."
    $r = Parse-Run (& $loomRun --model $Lfm3VlModel --draft $Lfm3VlDraft --kv-dtype bf16 --max-seq 4096 --chunk-size 768 --prompt "Return a JSON array of 5 objects with fields id (1-5), name, and role." --no-thinking --max-new 128 --temperature 0 2>&1)
    Add-M "lfm3vl_short_df2_json_dec" "DFlash2" "LFM3-VL-2B Short JSON BF16 DFlash2 (decode)" "tok/s" "higher" $r.dec_toks "$($r.dec_n) tok, $($r.dec_ms) ms/tok, $($r.tok_rnd) tok/rnd, $($r.acc)% acc"
}

if ($Prompt128k -and (Test-Path $Prompt128k)) {
    Write-Host "[perf] Running LFM3-VL-2B 128k BF16 AR..."
    $r = Parse-Run (& $loomRun --model $Lfm3VlModel --kv-dtype bf16 --max-seq 131072 --chunk-size 768 --prompt-file $Prompt128k --no-thinking --max-new 32 --temperature 0 2>&1)
    Add-M "lfm3vl_128k_bf16_ar_pf" "LFM3-VL" "LFM3-VL-2B 128k BF16 AR (prefill)" "tok/s" "higher" $r.pf_toks "$($r.pf_n) tok, $($r.pf_ms) ms, $($r.kv_mb) MB KV"
    Add-M "lfm3vl_128k_bf16_ar_dec" "LFM3-VL" "LFM3-VL-2B 128k BF16 AR (decode)" "tok/s" "higher" $r.dec_toks "$($r.dec_n) tok, $($r.dec_ms) ms/tok"

    Write-Host "[perf] Running LFM3-VL-2B 128k INT8 KV AR..."
    $r = Parse-Run (& $loomRun --model $Lfm3VlModel --kv-dtype int8 --max-seq 131072 --chunk-size 768 --prompt-file $Prompt128k --no-thinking --max-new 32 --temperature 0 2>&1)
    Add-M "lfm3vl_128k_i8_ar_pf" "LFM3-VL" "LFM3-VL-2B 128k INT8 KV AR (prefill)" "tok/s" "higher" $r.pf_toks "$($r.pf_n) tok, $($r.pf_ms) ms, $($r.kv_mb) MB KV"
    Add-M "lfm3vl_128k_i8_ar_dec" "LFM3-VL" "LFM3-VL-2B 128k INT8 KV AR (decode)" "tok/s" "higher" $r.dec_toks "$($r.dec_n) tok, $($r.dec_ms) ms/tok"
}

$hist = Get-Content $historyPath -Raw | ConvertFrom-Json
$runs = @($hist.runs | Where-Object { $_.commit -ne $commit })
$runs += [ordered]@{
    commit = $commit
    tag = if ($tag) { $tag.Trim() } else { "" }
    date = $date
    gpu = "AMD Radeon RX 9070 XT"
    arch = "gfx1201"
    notes = $Notes
    metrics = $metrics
}
$outObj = [ordered]@{ schema = 1; project = "Loom Inference Engine"; runs = $runs }
($outObj | ConvertTo-Json -Depth 6) | Set-Content -Path $historyPath -Encoding UTF8
Write-Host "[perf] Updated $historyPath for commit $commit ($($metrics.Count) metrics)"

if ($Publish) {
    git -C $repoRoot add "docs/perf/history.json"
    git -C $repoRoot commit -m "chore(perf): record benchmark run for $commit"
    git -C $repoRoot push origin main
}
