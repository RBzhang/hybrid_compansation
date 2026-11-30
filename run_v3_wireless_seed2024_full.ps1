# Full second-seed replication of the final wireless v3 configuration.
#
# The final seed-1234 model follows this schedule:
#   10k base (lr 2e-4, no augmentation)
#   20k continuation (lr 1e-4)
#   26k SSIM fine-tune (lr 5e-5, 0.15*(1-SSIM), reference-dropout augmentation)
#   30k SSIM extension (lr 2e-5)
# This script repeats all four stages with seed 2024 and evaluates the result.
#
#   .\run_v3_wireless_seed2024_full.ps1

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [int]$Seed = 2024
)

$ErrorActionPreference = 'Stop'
$common = @(
    '--data-root', $DataRoot,
    '--condition', 'wireless',
    '--cache', 'data/array_cache_severe',
    '--arch', 'v3',
    '--restored-cache', 'data/array_cache_restored_wireless',
    '--warped-cache', 'data/array_cache_warped_wireless',
    '--batch-size', '16',
    '--crop-size', '128',
    '--eval-every', '1000',
    '--val-batches', '0',
    '--seed', "$Seed",
    '--no-preload'
)

$run1 = 'runs/window_v3_wireless_seed2024_v1'
$run2 = 'runs/window_v3_wireless_seed2024_20k'
$run3 = 'runs/window_v3_wireless_seed2024_ssim_26k'
$run4 = 'runs/window_v3_wireless_seed2024_ssim_30k'

if (-not (Test-Path "$run2/best.pt")) {
    Write-Host "== [1/4] seed $Seed 20k"
    & $Python .\train_window.py @common --steps 20000 --lr 0.0001 --resume "$run1/best.pt" --out $run2 2>&1 |
        Select-Object -Last 1
    if ($LASTEXITCODE -ne 0) { throw "stage 20k failed" }
}

if (-not (Test-Path "$run3/best.pt")) {
    Write-Host "== [2/4] seed $Seed SSIM 26k"
    & $Python .\train_window.py @common --steps 26000 --lr 0.00005 --ssim-weight 0.15 `
        --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 `
        --resume "$run2/best.pt" --out $run3 2>&1 | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0) { throw "stage 26k failed" }
}

if (-not (Test-Path "$run4/best.pt")) {
    Write-Host "== [3/4] seed $Seed SSIM 30k"
    & $Python .\train_window.py @common --steps 30000 --lr 0.00002 --ssim-weight 0.15 `
        --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 `
        --resume "$run3/best.pt" --out $run4 2>&1 | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0) { throw "stage 30k failed" }
}

Write-Host "== [4/4] evaluate seed $Seed"
& $Python .\evaluate_window.py --data-root $DataRoot --condition wireless `
    --cache 'data/array_cache_severe' --arch v3 `
    --restored-cache 'data/array_cache_restored_wireless' `
    --warped-cache 'data/array_cache_warped_wireless' `
    --checkpoint "$run4/best.pt" --crop-size 0 --batch-size 8 `
    --samples-out "$run4/test_best.samples.jsonl" --out "$run4/test_best.json" 2>&1 |
    Select-String -Pattern 'psnr |ssim |tier_' | ForEach-Object { $_.Line.Trim() }
if ($LASTEXITCODE -ne 0) { throw "evaluation failed" }
Write-Host "seed $Seed replication complete"
