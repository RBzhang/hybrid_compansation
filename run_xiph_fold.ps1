# One fold of the 8-fold Xiph cross-validation.
#
# For fold F:
#   1. train the single-frame prior on that fold's training scenes
#   2. build restored / pre-aligned caches from that prior (all scenes)
#   3. train burstk6 on GOP=10 and evaluate at GOP=10 and GOP=5
#   4. train burstk6 on GOP=5  and evaluate at GOP=5
#
# The fold's caches are ~20 GB; they are deleted after the fold (--keep to retain).

param(
    [int]$Fold = 0,
    [switch]$Keep,
    [int]$PriorSteps = 12000,
    [int]$BurstSteps = 12000,
    [int]$SsimSteps = 16000,
    [string]$Python = 'C:\Users\ZY\.conda\envs\kun\python.exe'
)

$ErrorActionPreference = 'Stop'
$cache = 'data/xiph_cache'
$restored = "data/xiph_fold$($Fold)_restored"
$warped = "data/xiph_fold$($Fold)_warped"
$offsets = '-3,-2,-1,1,2,3'
$prior = "runs/xiph_cv_fold$($Fold)_nafnet"
$burst10 = "runs/xiph_cv_fold$($Fold)_burstk6_gop10"
$burst5 = "runs/xiph_cv_fold$($Fold)_burstk6_gop5"

Write-Host "===== fold $Fold =====" -ForegroundColor Yellow

# 1. prior on this fold's training scenes
if (-not (Test-Path "$prior/best.pt")) {
    Write-Host '[1/5] prior' -ForegroundColor Cyan
    & $Python train_analog.py --dataset xiph --fold $Fold --arch nafnet --cache-root $cache `
        --gop 10 --steps $PriorSteps --batch-size 16 --crop-size 128 --base 32 `
        --hf-weight 0.1 --fft-weight 0.05 --eval-every 2000 --val-batches 0 `
        --val-crop-size 128 --val-batch-size 8 --seed 1234 --out $prior
    if ($LASTEXITCODE -ne 0) { throw 'prior failed' }
} else { Write-Host "[1/5] reuse $prior" }

# 2. caches from this fold's prior
if (-not (Test-Path "$restored/summary.json")) {
    Write-Host '[2/5] restored cache' -ForegroundColor Cyan
    & $Python build_xiph_restored_cache.py --checkpoint "$prior/best.pt" --arch nafnet --base 32 `
        --cache-root $cache --out $restored --gop 10 --fold $Fold
    if ($LASTEXITCODE -ne 0) { throw 'restored cache failed' }
} else { Write-Host "[2/5] reuse $restored" }

if (-not (Test-Path "$warped/warped_keys_100_gop10.npy")) {
    Write-Host '[3/5] pre-aligned caches (GOP=10, 6 neighbours)' -ForegroundColor Cyan
    & $Python build_xiph_warped_cache.py --cache-root $cache --restored-root $restored --out $warped `
        --gop 10 "--offsets=$offsets" --workers 6
    if ($LASTEXITCODE -ne 0) { throw 'warped cache GOP=10 failed' }
}
if (-not (Test-Path "$warped/warped_keys_100_gop5.npy")) {
    Write-Host '[3/5] pre-aligned Key cache (GOP=5)' -ForegroundColor Cyan
    & $Python build_xiph_warped_cache.py --cache-root $cache --restored-root $restored --out $warped `
        --gop 5 "--offsets=$offsets" --workers 6 --keys-only
    if ($LASTEXITCODE -ne 0) { throw 'warped cache GOP=5 failed' }
}

# 3. burstk6 trained on GOP=10, evaluated at GOP=10 and GOP=5
if (-not (Test-Path "$burst10/best.pt")) {
    Write-Host '[4/5] burstk6 GOP=10' -ForegroundColor Cyan
    & $Python train_analog.py --dataset xiph --fold $Fold --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop 10 `
        --steps $BurstSteps --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0 --eval-every 4000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 --ref-mismatch 0.15 `
        --seed 1234 --out $burst10
    if ($LASTEXITCODE -ne 0) { throw 'burst GOP=10 failed' }
    & $Python train_analog.py --dataset xiph --fold $Fold --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop 10 `
        --steps $SsimSteps --lr 5e-5 --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0.3 --eval-every 2000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --seed 1234 --resume "$burst10/best.pt" --out "$burst10-ssim"
    if ($LASTEXITCODE -ne 0) { throw 'burst GOP=10 SSIM failed' }
} else { Write-Host "[4/5] reuse $burst10" }

$final10 = if (Test-Path "$burst10-ssim/best.pt") { "$burst10-ssim/best.pt" } else { "$burst10/best.pt" }
$out10 = Split-Path $final10 -Parent
foreach ($testGop in 10, 5) {
    $out = "$out10/test_gop$testGop.json"
    if (Test-Path $out) { Write-Host "reuse $out"; continue }
    Write-Host "  eval GOP=$testGop (model trained on GOP=10)" -ForegroundColor Cyan
    & $Python evaluate_analog.py --dataset xiph --fold $Fold --checkpoint $final10 --arch burstk --base 32 `
        --neighbors=$offsets --cache-root $cache --restored-root $restored --warped-root $warped `
        --gop $testGop --split test --batch-size 4 --samples-out "$out10/test_gop$testGop.samples.jsonl" --out $out
    if ($LASTEXITCODE -ne 0) { throw "burst eval GOP=$testGop failed" }
}

# 4. burstk6 trained on GOP=5, evaluated at GOP=5
$gop5Run = "runs/xiph_cv_fold$($Fold)_burstk6_gop5"
if (-not (Test-Path "$gop5Run/best.pt")) {
    Write-Host '[5/5] burstk6 GOP=5' -ForegroundColor Cyan
    & $Python train_analog.py --dataset xiph --fold $Fold --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop 5 `
        --steps $BurstSteps --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0 --eval-every 4000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 --ref-mismatch 0.15 `
        --seed 1234 --out $gop5Run
    if ($LASTEXITCODE -ne 0) { throw 'burst GOP=5 failed' }
    & $Python train_analog.py --dataset xiph --fold $Fold --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop 5 `
        --steps $SsimSteps --lr 5e-5 --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0.3 --eval-every 2000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --seed 1234 --resume "$gop5Run/best.pt" --out "$gop5Run-ssim"
    if ($LASTEXITCODE -ne 0) { throw 'burst GOP=5 SSIM failed' }
} else { Write-Host "[5/5] reuse $gop5Run" }

$final5 = if (Test-Path "$gop5Run-ssim/best.pt") { "$gop5Run-ssim/best.pt" } else { "$gop5Run/best.pt" }
$out5 = Split-Path $final5 -Parent
if (-not (Test-Path "$out5/test_gop5.json")) {
    & $Python evaluate_analog.py --dataset xiph --fold $Fold --checkpoint $final5 --arch burstk --base 32 `
        --neighbors=$offsets --cache-root $cache --restored-root $restored --warped-root $warped `
        --gop 5 --split test --batch-size 4 --samples-out "$out5/test_gop5.samples.jsonl" --out "$out5/test_gop5.json"
    if ($LASTEXITCODE -ne 0) { throw 'GOP=5 final eval failed' }
}

# 5. prior test evaluation (needed for the prior baseline per fold)
if (-not (Test-Path "$prior/test_best.json")) {
    Write-Host '[5/5] prior test evaluation' -ForegroundColor Cyan
    & $Python evaluate_analog.py --dataset xiph --fold $Fold --checkpoint "$prior/best.pt" --arch nafnet --base 32 `
        --cache-root $cache --gop 10 --split test --batch-size 8 --samples-out "$prior/test_samples.jsonl" --out "$prior/test_best.json"
    if ($LASTEXITCODE -ne 0) { throw 'prior eval failed' }
}

if (-not $Keep) {
    Write-Host "[cleanup] removing $restored $warped" -ForegroundColor DarkGray
    Remove-Item -Recurse -Force $restored, $warped -ErrorAction SilentlyContinue
}

Write-Host "===== fold $Fold done =====" -ForegroundColor Green
