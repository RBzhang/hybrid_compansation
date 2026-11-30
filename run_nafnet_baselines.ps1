# NAFNet single-frame baselines for 0 dB / -10 dB / -20 dB.
#
# The v3 models for these three conditions currently use N0 (b0) as the
# single-frame teacher, so the "vs pure denoising" comparison was against the
# weaker b0. This script trains the stronger NAFNet baseline at each condition
# (10k steps, same protocol as the -40/-50/-60/-70 baselines) and writes the full
# frame test dump so the comparison can be redone against NAFNet.
#
#   .\run_nafnet_baselines.ps1
#   .\run_nafnet_baselines.ps1 -Conditions '0dB'

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('0dB', '-10dB', '-20dB'),
    [int]$Steps = 10000,
    [int]$Seed = 1234
)

$ErrorActionPreference = 'Stop'
$Conditions = $Conditions | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$spec = @{
    '0dB'   = @{ safe = '0dB'; cache = 'array_cache_0dB' }
    '-10dB' = @{ safe = 'neg10'; cache = 'array_cache_mid' }
    '-20dB' = @{ safe = 'neg20'; cache = 'array_cache_mid' }
}

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $item = $spec[$condition]
    $runDir = "runs/nafnet_$($item.safe)_v1"
    Write-Host "==== NAFNet $condition -> $runDir"

    if (-not (Test-Path "$runDir/best.pt")) {
        & $Python .\train.py --data-root $DataRoot --condition=$condition --model nafnet `
            --steps $Steps --batch-size 16 --crop-size 128 --workers 0 --lr 0.0002 `
            --eval-every 1000 --val-batches 0 --seed $Seed `
            --array-cache-root ".\data/$($item.cache)" --key-source noisy --non-key-only --preload-arrays `
            --out $runDir 2>&1 | Tee-Object -FilePath "$runDir.log" | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "NAFNet training failed for $condition" }
    }

    if (-not (Test-Path "$runDir/test_best.json")) {
        & $Python .\evaluate.py --data-root $DataRoot --checkpoint "$runDir/best.pt" --model nafnet `
            --split test --condition=$condition --crop-size 0 --batch-size 16 --workers 0 `
            --array-cache-root ".\data/$($item.cache)" --key-source noisy --non-key-only --preload-arrays `
            --per-sample-out "$runDir/test_best.samples.jsonl" --out "$runDir/test_best.json" 2>&1 |
            Select-String -Pattern 'psnr_mean|ssim_mean' | ForEach-Object { $_.Line.Trim() }
        if ($LASTEXITCODE -ne 0) { throw "NAFNet evaluation failed for $condition" }
    }
    Write-Host "==== $condition done"
}
Write-Host "all NAFNet baselines complete"
