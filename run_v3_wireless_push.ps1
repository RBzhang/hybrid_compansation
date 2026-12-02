# Push the remaining conditions (wireless first).
#
# -60 / -70 dB are out of scope now (near-lossless is not reachable), so the effort
# goes into 0 / -10 / -20 / -40 / -50 / wireless.
#
# For wireless this driver runs two cheap, independent improvements:
#   1. extend the SSIM fine-tune of the NAFNet-prior model to 20k steps
#   2. train a second seed of the same configuration (seed 2024)
#   3. evaluate the two-model ensemble (averaging outputs)
#
#   .\run_v3_wireless_push.ps1

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string]$Cache = 'data/array_cache_severe',
    [string]$Restored = 'data/array_cache_restored_nafnet_wireless',
    [string]$Warped = 'data/array_cache_warped_nafnet_wireless',
    [int]$Seed = 2024
)

$ErrorActionPreference = 'Stop'
$common = @(
    '--data-root', $DataRoot,
    '--condition', 'wireless',
    '--cache', $Cache,
    '--arch', 'v3',
    '--restored-cache', $Restored,
    '--warped-cache', $Warped,
    '--batch-size', '16',
    '--crop-size', '128',
    '--eval-every', '1000',
    '--val-batches', '0',
    # Keep the default preload: on this machine the memmap reads are the
    # bottleneck (--no-preload measured 0.8 s/step vs 0.19 s/step preloaded).
    '--ref-dropout', '0.2',
    '--ref-mismatch', '0.15',
    '--key-shuffle-prob', '0.1',
    '--prior-dropout', '0.05'
)

$extended = 'runs/window_v3_nafnet_wireless_ssim_20k'
$seedRun = 'runs/window_v3_nafnet_wireless_seed2024_v1'
$seedSsim = 'runs/window_v3_nafnet_wireless_seed2024_ssim_v1'

if (-not (Test-Path "$extended/best.pt")) {
    Write-Host "== [1/4] extend the SSIM fine-tune to 20k"
    & $Python .\train_window.py @common --steps 20000 --lr 0.00002 --ssim-weight 0.15 `
        --seed 1234 --resume 'runs/window_v3_nafnet_wireless_ssim_v1/best.pt' --out $extended 2>&1 |
        Tee-Object -FilePath "$extended.log" | Select-Object -Last 2
    if ($LASTEXITCODE -ne 0) { throw "extended fine-tune failed" }
}

if (-not (Test-Path "$seedSsim/best.pt")) {
    if (-not (Test-Path "$seedRun/best.pt")) {
        Write-Host "== [2/4] second seed base 10k"
        & $Python .\train_window.py @common --steps 10000 --lr 0.0002 --seed $Seed --out $seedRun 2>&1 |
            Tee-Object -FilePath "$seedRun.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "seed base failed" }
    }
    Write-Host "== [3/4] second seed SSIM 14k"
    & $Python .\train_window.py @common --steps 14000 --lr 0.00005 --ssim-weight 0.15 --seed $Seed `
        --resume "$seedRun/best.pt" --out $seedSsim 2>&1 | Tee-Object -FilePath "$seedSsim.log" | Select-Object -Last 2
    if ($LASTEXITCODE -ne 0) { throw "seed SSIM failed" }
}

Write-Host "== [4/4] evaluate single models and the ensemble"
foreach ($spec in @(
    @{ name = 'extended_20k'; path = $extended },
    @{ name = 'seed2024_14k'; path = $seedSsim }
)) {
    & $Python .\evaluate_window.py --data-root $DataRoot --condition wireless --cache $Cache --arch v3 `
        --restored-cache $Restored --warped-cache $Warped --checkpoint "$($spec.path)/best.pt" `
        --crop-size 0 --batch-size 8 --samples-out "$($spec.path)/test_best.samples.jsonl" `
        --out "$($spec.path)/test_best.json" 2>&1 | Select-String -Pattern 'psnr |tier_' | ForEach-Object { $_.Line.Trim() }
}

& $Python .\evaluate_ensemble.py --condition wireless --cache $Cache --restored-cache $Restored `
    --warped-cache $Warped --checkpoint "$extended/best.pt" --checkpoint "$seedSsim/best.pt" `
    --samples-out 'runs/window_v3_nafnet_wireless_ensemble/test_best.samples.jsonl' `
    --out 'runs/window_v3_nafnet_wireless_ensemble/test_best.json' 2>&1 | Select-Object -Last 2
Write-Host "wireless push complete"
