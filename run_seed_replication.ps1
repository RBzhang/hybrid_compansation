# Seed replication of the *final* recipe for the remaining conditions.
#
# The final models use seed 1234. This driver repeats the same recipe with
# seed 2024 so the seed variance of the final numbers can be measured:
#
#   0 / -10 / -20 / -50 : 10k base -> 4k SSIM(0.15) -> 4k SSIM(0.3)        (18k)
#   -40                 : 10k base -> 4k SSIM(0.15) -> 4k mismatch(0.15)  (18k)
#   -60                 : 10k base -> 4k SSIM(0.15) -> 4k mismatch -> 4k SSIM(0.3) (22k)
#
# Every stage is resumable: it skips a stage whose best.pt already exists.
#
#   .\run_seed_replication.ps1
#   .\run_seed_replication.ps1 -Conditions '0dB'

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('0dB', '-10dB', '-20dB', '-40dB', '-50dB', '-60dB'),
    [int]$Seed = 2024
)

$ErrorActionPreference = 'Stop'
$Conditions = $Conditions | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$spec = @{
    '0dB'   = @{ safe = 'nafnet_0dB'; cache = 'array_cache_0dB'; restored = 'array_cache_restored_nafnet_0dB'; warped = 'array_cache_warped_nafnet_0dB'; final = 'heavy' }
    '-10dB' = @{ safe = 'nafnet_neg10'; cache = 'array_cache_mid'; restored = 'array_cache_restored_nafnet_neg10'; warped = 'array_cache_warped_nafnet_neg10'; final = 'heavy' }
    '-20dB' = @{ safe = 'nafnet_neg20'; cache = 'array_cache_mid'; restored = 'array_cache_restored_nafnet_neg20'; warped = 'array_cache_warped_nafnet_neg20'; final = 'heavy' }
    '-40dB' = @{ safe = 'neg40'; cache = 'array_cache_mild'; restored = 'array_cache_restored_neg40'; warped = 'array_cache_warped_neg40'; final = 'mismatch' }
    '-50dB' = @{ safe = 'neg50'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg50'; warped = 'array_cache_warped_neg50'; final = 'heavy' }
    '-60dB' = @{ safe = 'neg60'; cache = 'array_cache_neg60_transfer'; restored = 'array_cache_restored_neg60'; warped = 'array_cache_warped_neg60'; final = 'mismatch-then-heavy' }
}

$baseAug = @('--ref-dropout', '0.2', '--ref-mismatch', '0.15', '--key-shuffle-prob', '0.1', '--prior-dropout', '0.05')

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $item = $spec[$condition]
    $base = "runs/window_v3_$($item.safe)_seed2024_v1"
    $ssim = "runs/window_v3_$($item.safe)_seed2024_ssim_v1"
    $final = if ($item.final -eq 'heavy') { "runs/window_v3_$($item.safe)_seed2024_ssim_heavy_v1" } else { "runs/window_v3_$($item.safe)_seed2024_mismatch_v1" }

    $common = @(
        '--data-root', $DataRoot, "--condition=$condition", '--arch', 'v3',
        '--cache', "data/$($item.cache)", '--restored-cache', "data/$($item.restored)",
        '--warped-cache', "data/$($item.warped)",
        '--batch-size', '16', '--crop-size', '128', '--eval-every', '1000',
        '--val-batches', '0', '--seed', $Seed
    ) + $baseAug

    if (-not (Test-Path "$base/best.pt")) {
        Write-Host "==== $condition base 10k -> $base"
        & $Python .\train_window.py @common --steps 10000 --lr 0.0002 --out $base 2>&1 |
            Tee-Object -FilePath "$base.log" | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "base failed for $condition" }
    }

    if (-not (Test-Path "$ssim/best.pt")) {
        Write-Host "==== $condition SSIM 14k -> $ssim"
        & $Python .\train_window.py @common --steps 14000 --lr 0.00005 --ssim-weight 0.15 `
            --resume "$base/best.pt" --out $ssim 2>&1 | Tee-Object -FilePath "$ssim.log" | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "SSIM stage failed for $condition" }
    }

    if ($item.final -eq 'mismatch') {
        if (-not (Test-Path "$final/best.pt")) {
            Write-Host "==== $condition mismatch 18k -> $final"
            & $Python .\train_window.py @common --steps 18000 --lr 0.00005 --ssim-weight 0.15 `
                --resume "$ssim/best.pt" --out $final 2>&1 | Tee-Object -FilePath "$final.log" | Select-Object -Last 1
            if ($LASTEXITCODE -ne 0) { throw "mismatch stage failed for $condition" }
        }
    } elseif ($item.final -eq 'heavy') {
        if (-not (Test-Path "$final/best.pt")) {
            Write-Host "==== $condition SSIM-heavy 18k -> $final"
            & $Python .\train_window.py @common --steps 18000 --lr 0.00005 --ssim-weight 0.3 `
                --resume "$ssim/best.pt" --out $final 2>&1 | Tee-Object -FilePath "$final.log" | Select-Object -Last 1
            if ($LASTEXITCODE -ne 0) { throw "heavy stage failed for $condition" }
        }
    } else {
        $mismatch = "runs/window_v3_$($item.safe)_seed2024_mismatch_v1"
        $heavy = "runs/window_v3_$($item.safe)_seed2024_ssim_heavy_v1"
        if (-not (Test-Path "$mismatch/best.pt")) {
            Write-Host "==== $condition mismatch 18k -> $mismatch"
            & $Python .\train_window.py @common --steps 18000 --lr 0.00005 --ssim-weight 0.15 `
                --resume "$ssim/best.pt" --out $mismatch 2>&1 | Tee-Object -FilePath "$mismatch.log" | Select-Object -Last 1
            if ($LASTEXITCODE -ne 0) { throw "mismatch stage failed for $condition" }
        }
        if (-not (Test-Path "$heavy/best.pt")) {
            Write-Host "==== $condition SSIM-heavy 22k -> $heavy"
            & $Python .\train_window.py @common --steps 22000 --lr 0.00005 --ssim-weight 0.3 `
                --resume "$mismatch/best.pt" --out $heavy 2>&1 | Tee-Object -FilePath "$heavy.log" | Select-Object -Last 1
            if ($LASTEXITCODE -ne 0) { throw "heavy stage failed for $condition" }
        }
        $final = $heavy
    }

    Write-Host "==== $condition evaluate $final"
    & $Python .\evaluate_window.py --data-root $DataRoot "--condition=$condition" `
        --cache "data/$($item.cache)" --arch v3 --restored-cache "data/$($item.restored)" `
        --warped-cache "data/$($item.warped)" --checkpoint "$final/best.pt" `
        --crop-size 0 --batch-size 8 --samples-out "$final/test_best.samples.jsonl" --out "$final/test_best.json" 2>&1 |
        Select-String -Pattern 'psnr |tier_' | ForEach-Object { $_.Line.Trim() }
}
Write-Host "seed replication complete"
