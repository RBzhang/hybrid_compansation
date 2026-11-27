# Seed-variance runs for the two headline Warp configurations.
#
# Each seed repeats the exact two-stage protocol used for the published v2
# models: 10,000 steps at lr 2e-4 from scratch, then a continuation to 20,000
# steps at lr 1e-4 resumed from that run's best.pt.
#
#   .\run_seed_variance.ps1
#   .\run_seed_variance.ps1 -Conditions -70dB -Seeds 2024
#
# Notes
# * num_workers stays 0 because the local sandbox forbids the named pipes that
#   PyTorch DataLoader workers need on Windows.
# * The default (corrected) manifest is used, so these runs are directly
#   comparable to the re-evaluated headline numbers in runs/reaudit_2026_11_25.

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string]$OutRoot = 'runs/seed_variance_2026_11_25',
    [string[]]$Conditions = @('-70dB', '-60dB'),
    [int[]]$Seeds = @(2024, 3407),
    [int]$StepsStage1 = 10000,
    [int]$StepsStage2 = 20000,
    [int]$BatchSize = 16,
    [int]$CropSize = 128,
    [int]$EvalEvery = 1000
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

$cacheFor = @{
    '-70dB' = 'array_cache_severe'
    '-60dB' = 'array_cache_neg60_transfer'
}

foreach ($condition in $Conditions) {
    if (-not $cacheFor.ContainsKey($condition)) { throw "no array cache mapping for $condition" }
    $cache = $cacheFor[$condition]
    foreach ($seed in $Seeds) {
        $safe = $condition.Replace('-', 'neg')
        $run1 = Join-Path $OutRoot "warp_gop10_${safe}_seed${seed}_v1"
        $run2 = Join-Path $OutRoot "warp_gop10_${safe}_seed${seed}_v2_20k"
        $log1 = Join-Path $OutRoot "warp_gop10_${safe}_seed${seed}_v1.log"
        $log2 = Join-Path $OutRoot "warp_gop10_${safe}_seed${seed}_v2_20k.log"

        if (-not (Test-Path (Join-Path $run1 'best.pt'))) {
            Write-Host "== stage1 $condition seed=$seed"
            & $Python .\train.py `
                --data-root $DataRoot `
                --model warp `
                --condition=$condition `
                --steps $StepsStage1 `
                --batch-size $BatchSize `
                --crop-size $CropSize `
                --workers 0 `
                --lr 0.0002 `
                --eval-every $EvalEvery `
                --array-cache-root ".\data\$cache" `
                --key-source clean `
                --non-key-only `
                --preload-arrays `
                --seed $seed `
                --out $run1 2>&1 | Tee-Object -FilePath $log1 -Append
            if ($LASTEXITCODE -ne 0) { throw "stage1 failed: $condition seed=$seed" }
        } else {
            Write-Host "== stage1 $condition seed=$seed already done"
        }

        if (-not (Test-Path (Join-Path $run2 'best.pt'))) {
            Write-Host "== stage2 $condition seed=$seed"
            & $Python .\train.py `
                --data-root $DataRoot `
                --model warp `
                --condition=$condition `
                --steps $StepsStage2 `
                --batch-size $BatchSize `
                --crop-size $CropSize `
                --workers 0 `
                --lr 0.0001 `
                --eval-every $EvalEvery `
                --array-cache-root ".\data\$cache" `
                --key-source clean `
                --non-key-only `
                --preload-arrays `
                --seed $seed `
                --resume (Join-Path $run1 'best.pt') `
                --out $run2 2>&1 | Tee-Object -FilePath $log2 -Append
            if ($LASTEXITCODE -ne 0) { throw "stage2 failed: $condition seed=$seed" }
        } else {
            Write-Host "== stage2 $condition seed=$seed already done"
        }
    }
}
Write-Host "seed variance runs finished: $OutRoot"
