# Full pipeline for the mild/moderate conditions (-50 dB, -40 dB).
#
# For each condition, in order:
#   1. N0 single-frame baseline (b0)        -> runs/n0_<cond>_nonkey_v1
#   2. NAFNet single-frame denoiser         -> runs/nafnet_<cond>_v1
#   3. two-pass neighbour cache from NAFNet -> data/array_cache_restored_<cond>
#   4. multi-frame window v2                -> runs/window_<cond>_v2
#   5. full-frame test evaluation of NAFNet and the window model
#
# All models get the same 10,000-step budget at batch 16 / crop 128, so the
# window-vs-NAFNet comparison is budget-matched. The teacher for the two-pass
# cache here is NAFNet (the strongest single-frame model for that condition),
# which also makes pass 1 identical to the baseline being compared against.
#
#   .\run_mild_conditions.ps1
#   .\run_mild_conditions.ps1 -Conditions -40dB
#
# Notes: num_workers stays 0 (sandbox), arrays are preloaded into RAM.
# Measured cost on this machine: ~45 min NAFNet, ~35 min N0, ~85 min window,
# ~4 min cache, ~2 min evaluation.

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('-50dB', '-40dB'),
    [int]$Steps = 10000,
    [int]$BatchSize = 16,
    [int]$CropSize = 128,
    [int]$Seed = 1234
)

$ErrorActionPreference = 'Stop'

$spec = @{
    '-50dB' = @{ safe = 'neg50'; cache = 'array_cache_severe' }
    '-40dB' = @{ safe = 'neg40'; cache = 'array_cache_mild' }
}

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $safe = $spec[$condition].safe
    $cache = $spec[$condition].cache
    $n0Dir = "runs/n0_${safe}_nonkey_v1"
    $nafDir = "runs/nafnet_${safe}_v1"
    $restDir = "data/array_cache_restored_$safe"
    $winDir = "runs/window_${safe}_v2"

    # 1) N0 baseline
    if (-not (Test-Path (Join-Path $n0Dir 'best.pt'))) {
        Write-Host "== [1/5] N0 $condition"
        & $Python .\train.py --data-root $DataRoot --model b0 --condition=$condition `
            --steps $Steps --batch-size $BatchSize --crop-size $CropSize --workers 0 `
            --lr 0.0002 --eval-every 1000 --val-batches 32 `
            --array-cache-root ".\data\$cache" --key-source noisy --non-key-only --preload-arrays `
            --seed $Seed --out $n0Dir 2>&1 | Tee-Object -FilePath "$n0Dir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "N0 failed for $condition" }
    }

    # 2) NAFNet
    if (-not (Test-Path (Join-Path $nafDir 'best.pt'))) {
        Write-Host "== [2/5] NAFNet $condition"
        & $Python .\train.py --data-root $DataRoot --model nafnet --condition=$condition `
            --steps $Steps --batch-size $BatchSize --crop-size $CropSize --workers 0 `
            --lr 0.0002 --eval-every 1000 --val-batches 32 `
            --array-cache-root ".\data\$cache" --key-source noisy --non-key-only --preload-arrays `
            --seed $Seed --out $nafDir 2>&1 | Tee-Object -FilePath "$nafDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "NAFNet failed for $condition" }
    }

    # 3) two-pass neighbour cache (teacher = NAFNet)
    if (-not (Test-Path (Join-Path $restDir 'restored.npy'))) {
        Write-Host "== [3/5] restored cache $condition (teacher=NAFNet)"
        & $Python .\build_restored_cache.py --data-root $DataRoot --condition=$condition `
            --cache ".\data\$cache" --checkpoint (Join-Path $nafDir 'best.pt') --model nafnet `
            --out $restDir 2>&1 | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "cache failed for $condition" }
    }

    # 4) window v2
    if (-not (Test-Path (Join-Path $winDir 'best.pt'))) {
        Write-Host "== [4/5] window v2 $condition"
        & $Python .\train_window.py --data-root $DataRoot --condition=$condition `
            --cache ".\data\$cache" --arch v2 --neighbor-source restored --restored-cache $restDir `
            --steps $Steps --batch-size $BatchSize --crop-size $CropSize --lr 0.0002 `
            --eval-every 1000 --val-batches 0 --seed $Seed --out $winDir 2>&1 |
            Tee-Object -FilePath "$winDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "window failed for $condition" }
    }

    # 5) evaluation
    Write-Host "== [5/5] eval $condition"
    & $Python .\evaluate.py --data-root $DataRoot --checkpoint (Join-Path $nafDir 'best.pt') `
        --model nafnet --split test --condition=$condition --crop-size 0 --batch-size 16 --workers 0 `
        --array-cache-root ".\data\$cache" --key-source noisy --non-key-only --preload-arrays `
        --per-sample-out "$nafDir/test_best.samples.jsonl" --out "$nafDir/test_best.json" | Out-Null
    foreach ($ck in @('best', 'last')) {
        $pt = Join-Path $winDir "$ck.pt"
        if (-not (Test-Path $pt)) { continue }
        & $Python .\evaluate_window.py --data-root $DataRoot --condition=$condition `
            --cache ".\data\$cache" --arch v2 --neighbor-source restored --restored-cache $restDir `
            --checkpoint $pt --crop-size 0 --batch-size 8 `
            --samples-out "$winDir/test_$ck.samples.jsonl" --out "$winDir/test_$ck.json" |
            Select-String -Pattern 'psnr |ssim |ms_ssim_std |tier_c'
    }
}
Write-Host "done"
