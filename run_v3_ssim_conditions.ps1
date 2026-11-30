# SSIM fine-tune for the remaining window-v3 conditions.
#
# Mirrors the wireless recipe: resume the condition's 10k checkpoint, continue a
# few thousand steps at a low learning rate with 0.15*(1-SSIM) (float32) and the
# reference-dropout augmentation, then evaluate full frame.
#
#   .\run_v3_ssim_conditions.ps1
#   .\run_v3_ssim_conditions.ps1 -Conditions '-50dB,-20dB'

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('-50dB', '-20dB', '-40dB', '-10dB', '0dB'),
    [int]$Steps = 4000,
    [double]$Lr = 0.00005,
    [double]$SsimWeight = 0.15,
    [int]$Seed = 1234
)

$ErrorActionPreference = 'Stop'
$Conditions = $Conditions | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$spec = @{
    '-50dB' = @{ safe = 'neg50'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg50'; warped = 'array_cache_warped_neg50'; base = 'runs/window_v3_neg50_v1' }
    '-40dB' = @{ safe = 'neg40'; cache = 'array_cache_mild'; restored = 'array_cache_restored_neg40'; warped = 'array_cache_warped_neg40'; base = 'runs/window_v3_neg40_v1' }
    '-20dB' = @{ safe = 'neg20'; cache = 'array_cache_mid'; restored = 'array_cache_restored_neg20'; warped = 'array_cache_warped_neg20'; base = 'runs/window_v3_neg20_v1' }
    '-10dB' = @{ safe = 'neg10'; cache = 'array_cache_mid'; restored = 'array_cache_restored_neg10'; warped = 'array_cache_warped_neg10'; base = 'runs/window_v3_neg10_v1' }
    '0dB'   = @{ safe = '0dB'; cache = 'array_cache_0dB'; restored = 'array_cache_restored_0dB'; warped = 'array_cache_warped_0dB'; base = 'runs/window_v3_0dB_v1' }
    '-60dB' = @{ safe = 'neg60'; cache = 'array_cache_neg60_transfer'; restored = 'array_cache_restored_neg60'; warped = 'array_cache_warped_neg60'; base = 'runs/window_v3_neg60_v1' }
    '-70dB' = @{ safe = 'neg70'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg70'; warped = 'array_cache_warped_neg70'; base = 'runs/window_v3_neg70_v1' }
}

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $item = $spec[$condition]
    $runDir = "runs/window_v3_$($item.safe)_ssim_v1"
    Write-Host "==== SSIM fine-tune $condition -> $runDir"

    if (-not (Test-Path "$runDir/best.pt")) {
        $total = 10000 + $Steps
        & $Python .\train_window.py --data-root $DataRoot --condition=$condition `
            --cache "data/$($item.cache)" --arch v3 `
            --restored-cache "data/$($item.restored)" --warped-cache "data/$($item.warped)" `
            --steps $total --batch-size 16 --crop-size 128 --lr $Lr --ssim-weight $SsimWeight `
            --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 `
            --eval-every 1000 --val-batches 0 --seed $Seed --no-preload `
            --resume "$($item.base)/best.pt" --out $runDir 2>&1 |
            Tee-Object -FilePath "$runDir.log" | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "fine-tune failed for $condition" }
    }

    & $Python .\evaluate_window.py --data-root $DataRoot --condition=$condition `
        --cache "data/$($item.cache)" --arch v3 `
        --restored-cache "data/$($item.restored)" --warped-cache "data/$($item.warped)" `
        --checkpoint "$runDir/best.pt" --crop-size 0 --batch-size 8 `
        --samples-out "$runDir/test_best.samples.jsonl" --out "$runDir/test_best.json" 2>&1 |
        Select-String -Pattern 'psnr |ssim |tier_' | ForEach-Object { $_.Line.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $condition" }
    Write-Host "==== $condition done"
}
Write-Host "all SSIM fine-tunes complete"


