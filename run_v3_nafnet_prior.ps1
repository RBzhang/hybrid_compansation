# window v3 with a NAFNet prior and sequence-mismatch robustness.
#
# For each condition:
#   1. single-frame restored cache from the NAFNet baseline (stronger prior than
#      N0 / warp v1)                       -> data/array_cache_restored_nafnet_<cond>
#   2. pre-aligned reference cache from that restored target
#                                            -> data/array_cache_warped_nafnet_<cond>
#   3. window v3 training with reference dropout + key shuffle + prior dropout
#      + *sequence-level mismatch* (all references from another sample)
#   4. SSIM fine-tune (4k steps, lr 5e-5)
#   5. full-frame test evaluation + sequence-mismatch robustness evaluation
#
#   .\run_v3_nafnet_prior.ps1
#   .\run_v3_nafnet_prior.ps1 -Conditions '0dB'

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('0dB', '-10dB', '-20dB', 'wireless'),
    [int]$Steps = 10000,
    [int]$SsimSteps = 4000,
    [int]$Seed = 1234,
    [double]$RefMismatch = 0.15,
    [int]$BuildThreads = 4
)

$ErrorActionPreference = 'Stop'
$Conditions = $Conditions | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$spec = @{
    '0dB'   = @{ safe = '0dB'; cache = 'array_cache_0dB'; nafnet = 'runs/nafnet_0dB_v1' }
    '-10dB' = @{ safe = 'neg10'; cache = 'array_cache_mid'; nafnet = 'runs/nafnet_neg10_v1' }
    '-20dB' = @{ safe = 'neg20'; cache = 'array_cache_mid'; nafnet = 'runs/nafnet_neg20_v1' }
    'wireless' = @{ safe = 'wireless'; cache = 'array_cache_severe'; nafnet = 'runs/nafnet_wireless_v2_20k' }
}

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $item = $spec[$condition]
    $cache = "data/$($item.cache)"
    $restoredDir = "data/array_cache_restored_nafnet_$($item.safe)"
    $warpedDir = "data/array_cache_warped_nafnet_$($item.safe)"
    $runDir = "runs/window_v3_nafnet_$($item.safe)_v1"
    $ssimDir = "runs/window_v3_nafnet_$($item.safe)_ssim_v1"
    Write-Host "==== $condition -> $ssimDir"

    if (-not (Test-Path (Join-Path $restoredDir 'restored.npy'))) {
        Write-Host "== [1/5] NAFNet restored cache $condition"
        & $Python .\build_restored_cache.py --data-root $DataRoot --condition=$condition `
            --cache ".\$cache" --checkpoint "$($item.nafnet)/best.pt" --model nafnet --out $restoredDir 2>&1 |
            Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "restored cache failed for $condition" }
    }

    if (-not (Test-Path (Join-Path $warpedDir 'warped_neighbors.npy'))) {
        Write-Host "== [2/5] pre-aligned reference cache $condition"
        & $Python .\build_warped_reference_cache.py --data-root $DataRoot --condition=$condition `
            --cache ".\$cache" --restored-cache $restoredDir --out $warpedDir `
            --workers $BuildThreads --flow-scale 1.0 2>&1 | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "warped cache failed for $condition" }
    }

    if (-not (Test-Path "$runDir/best.pt")) {
        Write-Host "== [3/5] train v3 (NAFNet prior, sequence-mismatch augmentation)"
        & $Python .\train_window.py --data-root $DataRoot --condition=$condition `
            --cache ".\$cache" --arch v3 --restored-cache $restoredDir --warped-cache $warpedDir `
            --steps $Steps --batch-size 16 --crop-size 128 --lr 0.0002 --eval-every 1000 --val-batches 0 `
            --seed $Seed --no-preload --ref-dropout 0.2 --ref-mismatch $RefMismatch `
            --key-shuffle-prob 0.1 --prior-dropout 0.05 --out $runDir 2>&1 |
            Tee-Object -FilePath "$runDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "training failed for $condition" }
    }

    if (-not (Test-Path "$ssimDir/best.pt")) {
        Write-Host "== [4/5] SSIM fine-tune $condition"
        & $Python .\train_window.py --data-root $DataRoot --condition=$condition `
            --cache ".\$cache" --arch v3 --restored-cache $restoredDir --warped-cache $warpedDir `
            --steps $($Steps + $SsimSteps) --batch-size 16 --crop-size 128 --lr 0.00005 --ssim-weight 0.15 `
            --eval-every 1000 --val-batches 0 --seed $Seed --no-preload `
            --ref-dropout 0.2 --ref-mismatch $RefMismatch --key-shuffle-prob 0.1 --prior-dropout 0.05 `
            --resume "$runDir/best.pt" --out $ssimDir 2>&1 | Tee-Object -FilePath "$ssimDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "fine-tune failed for $condition" }
    }

    Write-Host "== [5/5] evaluate $condition"
    & $Python .\evaluate_window.py --data-root $DataRoot --condition=$condition `
        --cache ".\$cache" --arch v3 --restored-cache $restoredDir --warped-cache $warpedDir `
        --checkpoint "$ssimDir/best.pt" --crop-size 0 --batch-size 8 `
        --samples-out "$ssimDir/test_best.samples.jsonl" --out "$ssimDir/test_best.json" 2>&1 |
        Select-String -Pattern 'psnr |ssim |tier_' | ForEach-Object { $_.Line.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $condition" }

    & $Python .\evaluate_v3_robustness.py --condition=$condition --cache ".\$cache" `
        --restored-cache $restoredDir --warped-cache $warpedDir `
        --checkpoint "$ssimDir/best.pt" --out "runs/diagnostics/v3_robustness_$($item.safe)_nafnet.json" 2>&1 |
        Select-String -Pattern 'clean|sequence-wrong' | ForEach-Object { $_.Line.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "robustness evaluation failed for $condition" }
    Write-Host "==== $condition done"
}
Write-Host "all NAFNet-prior runs complete"
