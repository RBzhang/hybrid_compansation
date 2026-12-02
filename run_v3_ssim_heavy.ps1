# SSIM-heavy fine-tune for the conditions we keep (0 / -10 / -20 / -50).
#
# Tier B (SSIM >= 0.95) is the binding constraint for these conditions; the first
# SSIM pass used weight 0.15 for 4k steps. This pass doubles the weight and runs
# another 4k steps from the current final model, then evaluates.
#
#   .\run_v3_ssim_heavy.ps1
#   .\run_v3_ssim_heavy.ps1 -Conditions '-50dB'

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('0dB', '-10dB', '-20dB', '-50dB'),
    [int]$ExtraSteps = 4000,
    [double]$SsimWeight = 0.3,
    [double]$Lr = 0.00005,
    [int]$Seed = 1234
)

$ErrorActionPreference = 'Stop'
$Conditions = $Conditions | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

# base = the current final model of each condition
$spec = @{
    '0dB'   = @{ safe = 'nafnet_0dB'; cache = 'array_cache_0dB'; restored = 'array_cache_restored_nafnet_0dB'; warped = 'array_cache_warped_nafnet_0dB'; base = 'runs/window_v3_nafnet_0dB_ssim_v1'; steps = 14000 }
    '-10dB' = @{ safe = 'nafnet_neg10'; cache = 'array_cache_mid'; restored = 'array_cache_restored_nafnet_neg10'; warped = 'array_cache_warped_nafnet_neg10'; base = 'runs/window_v3_nafnet_neg10_ssim_v1'; steps = 14000 }
    '-20dB' = @{ safe = 'nafnet_neg20'; cache = 'array_cache_mid'; restored = 'array_cache_restored_nafnet_neg20'; warped = 'array_cache_warped_nafnet_neg20'; base = 'runs/window_v3_nafnet_neg20_ssim_v1'; steps = 14000 }
    '-50dB' = @{ safe = 'neg50'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg50'; warped = 'array_cache_warped_neg50'; base = 'runs/window_v3_neg50_ssim_v1'; steps = 14000 }
    '-60dB' = @{ safe = 'neg60'; cache = 'array_cache_neg60_transfer'; restored = 'array_cache_restored_neg60'; warped = 'array_cache_warped_neg60'; base = 'runs/window_v3_neg60_mismatch_v1'; steps = 18000 }
    '-70dB' = @{ safe = 'neg70'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg70'; warped = 'array_cache_warped_neg70'; base = 'runs/window_v3_neg70_mismatch_v1'; steps = 18000 }
}

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $item = $spec[$condition]
    $runDir = "runs/window_v3_$($item.safe)_ssim_heavy_v1"
    Write-Host "==== SSIM-heavy $condition -> $runDir"

    if (-not (Test-Path "$runDir/best.pt")) {
        & $Python .\train_window.py --data-root $DataRoot --condition=$condition `
            --cache "data/$($item.cache)" --arch v3 `
            --restored-cache "data/$($item.restored)" --warped-cache "data/$($item.warped)" `
            --steps ($item.steps + $ExtraSteps) --batch-size 16 --crop-size 128 --lr $Lr --ssim-weight $SsimWeight `
            --ref-dropout 0.2 --ref-mismatch 0.15 --key-shuffle-prob 0.1 --prior-dropout 0.05 `
            --eval-every 1000 --val-batches 0 --seed $Seed --no-preload `
            --resume "$($item.base)/best.pt" --out $runDir 2>&1 | Tee-Object -FilePath "$runDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "SSIM-heavy fine-tune failed for $condition" }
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
Write-Host "all SSIM-heavy fine-tunes complete"
