# Bring the sequence-mismatch augmentation to -40/-50/-60/-70 dB.
#
# The 0 dB / -10 dB / -20 dB / wireless final models were trained with
# --ref-mismatch 0.15 (references from another sequence). The heavier conditions
# still use models trained before that augmentation existed, so their robustness
# had the same weakness. This driver fine-tunes each of them for 4k steps at a low
# learning rate with the full augmentation set, then re-evaluates the test set and
# the sequence-mismatch robustness.
#
#   .\run_v3_mismatch_finetune.ps1
#   .\run_v3_mismatch_finetune.ps1 -Conditions '-70dB'

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('-40dB', '-50dB', '-60dB', '-70dB'),
    [int]$ExtraSteps = 4000,
    [double]$Lr = 0.00005,
    [double]$RefMismatch = 0.15,
    [int]$Seed = 1234
)

$ErrorActionPreference = 'Stop'
$Conditions = $Conditions | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$spec = @{
    '-40dB' = @{ safe = 'neg40'; cache = 'array_cache_mild'; restored = 'array_cache_restored_neg40'; warped = 'array_cache_warped_neg40'; base = 'runs/window_v3_neg40_ssim_v1' }
    '-50dB' = @{ safe = 'neg50'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg50'; warped = 'array_cache_warped_neg50'; base = 'runs/window_v3_neg50_ssim_v1' }
    '-60dB' = @{ safe = 'neg60'; cache = 'array_cache_neg60_transfer'; restored = 'array_cache_restored_neg60'; warped = 'array_cache_warped_neg60'; base = 'runs/window_v3_neg60_ssim_v1' }
    '-70dB' = @{ safe = 'neg70'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg70'; warped = 'array_cache_warped_neg70'; base = 'runs/window_v3_neg70_ssim_v1' }
}

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $item = $spec[$condition]
    $runDir = "runs/window_v3_$($item.safe)_mismatch_v1"
    Write-Host "==== mismatch fine-tune $condition -> $runDir"

    if (-not (Test-Path "$runDir/best.pt")) {
        & $Python .\train_window.py --data-root $DataRoot --condition=$condition `
            --cache "data/$($item.cache)" --arch v3 `
            --restored-cache "data/$($item.restored)" --warped-cache "data/$($item.warped)" `
            --steps (14000 + $ExtraSteps) --batch-size 16 --crop-size 128 --lr $Lr --ssim-weight 0.15 `
            --ref-dropout 0.2 --ref-mismatch $RefMismatch --key-shuffle-prob 0.1 --prior-dropout 0.05 `
            --eval-every 1000 --val-batches 0 --seed $Seed --no-preload `
            --resume "$($item.base)/best.pt" --out $runDir 2>&1 |
            Tee-Object -FilePath "$runDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "fine-tune failed for $condition" }
    }

    & $Python .\evaluate_window.py --data-root $DataRoot --condition=$condition `
        --cache "data/$($item.cache)" --arch v3 `
        --restored-cache "data/$($item.restored)" --warped-cache "data/$($item.warped)" `
        --checkpoint "$runDir/best.pt" --crop-size 0 --batch-size 8 `
        --samples-out "$runDir/test_best.samples.jsonl" --out "$runDir/test_best.json" 2>&1 |
        Select-String -Pattern 'psnr |ssim |tier_' | ForEach-Object { $_.Line.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $condition" }

    & $Python .\evaluate_v3_robustness.py --condition=$condition --cache "data/$($item.cache)" `
        --restored-cache "data/$($item.restored)" --warped-cache "data/$($item.warped)" `
        --checkpoint "$runDir/best.pt" --out "runs/diagnostics/v3_robustness_$($item.safe)_mismatch.json" 2>&1 |
        Select-String -Pattern 'clean|sequence-wrong' | ForEach-Object { $_.Line.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "robustness evaluation failed for $condition" }
    Write-Host "==== $condition done"
}
Write-Host "all mismatch fine-tunes complete"
