# GOP=20 round: one fold of the 8-fold Xiph CV, reusing that fold's prior.
#
# The per-fold prior from the GOP=10 round (runs/xiph_cv_fold<F>_nafnet) is reused:
# a single-frame deblurrer is Key-density agnostic, and keeping it fixed makes the
# GOP=20 vs GOP=10 comparison a clean density ablation.
#
# For fold F:
#   1. rebuild restored / neighbour caches from the fold prior
#   2. build Key caches for GOP=20, 10, 5
#   3. train burstk6 on GOP=20, evaluate at GOP=20 / 10 / 5
#
# The fold's caches are ~70 GB; deleted after the fold unless -Keep.

param(
    [int]$Fold = 0,
    [switch]$Keep,
    [int]$BurstSteps = 12000,
    [int]$SsimSteps = 16000,
    [string]$Python = 'C:\Users\ZY\.conda\envs\kun\python.exe'
)

$ErrorActionPreference = 'Stop'
$cache = 'data/xiph_cache'
$restored = "data/xiph_gop20_fold$($Fold)_restored"
$warped = "data/xiph_gop20_fold$($Fold)_warped"
$offsets = '-3,-2,-1,1,2,3'
$prior = "runs/xiph_cv_fold$($Fold)_nafnet"
$run = "runs/xiph_cv_fold$($Fold)_burstk6_gop20"

Write-Host "===== GOP=20 fold $Fold =====" -ForegroundColor Yellow

if (-not (Test-Path "$prior/best.pt")) { throw "missing fold prior $prior/best.pt" }

if (-not (Test-Path "$restored/summary.json")) {
    Write-Host '[1/4] restored cache from fold prior' -ForegroundColor Cyan
    & $Python build_xiph_restored_cache.py --checkpoint "$prior/best.pt" --arch nafnet --base 32 `
        --cache-root $cache --out $restored --gop 20 --fold $Fold
    if ($LASTEXITCODE -ne 0) { throw 'restored cache failed' }
} else { Write-Host "[1/4] reuse $restored" }

if (-not (Test-Path "$warped/warped_neighbors_100_6ref.npy")) {
    Write-Host '[2/4] pre-aligned neighbours' -ForegroundColor Cyan
    & $Python build_xiph_warped_cache.py --cache-root $cache --restored-root $restored --out $warped `
        --gop 20 "--offsets=$offsets" --workers 6
    if ($LASTEXITCODE -ne 0) { throw 'warped cache failed' }
}
foreach ($gop in 20, 10, 5) {
    $keyFile = "$warped/warped_keys_100_gop$gop.npy"
    if (-not (Test-Path $keyFile)) {
        Write-Host "  Key cache GOP=$gop" -ForegroundColor Cyan
        & $Python build_xiph_warped_cache.py --cache-root $cache --restored-root $restored --out $warped `
            --gop $gop "--offsets=$offsets" --workers 6 --keys-only
        if ($LASTEXITCODE -ne 0) { throw "Key cache GOP=$gop failed" }
    }
}

if (-not (Test-Path "$run/best.pt")) {
    Write-Host '[3/4] burstk6 GOP=20' -ForegroundColor Cyan
    & $Python train_analog.py --dataset xiph --fold $Fold --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop 20 `
        --steps $BurstSteps --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0 --eval-every 4000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 --ref-mismatch 0.15 `
        --seed 1234 --out $run
    if ($LASTEXITCODE -ne 0) { throw 'burst GOP=20 failed' }
    & $Python train_analog.py --dataset xiph --fold $Fold --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop 20 `
        --steps $SsimSteps --lr 5e-5 --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0.3 --eval-every 2000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --seed 1234 --resume "$run/best.pt" --out "$run-ssim"
    if ($LASTEXITCODE -ne 0) { throw 'burst GOP=20 SSIM failed' }
} else { Write-Host "[3/4] reuse $run" }

$final = if (Test-Path "$run-ssim/best.pt") { "$run-ssim/best.pt" } else { "$run/best.pt" }
$outDir = Split-Path $final -Parent
Write-Host '[4/4] evaluations at GOP=20 / 10 / 5' -ForegroundColor Cyan
foreach ($testGop in 20, 10, 5) {
    $out = "$outDir/test_gop$testGop.json"
    if (Test-Path $out) { Write-Host "reuse $out"; continue }
    & $Python evaluate_analog.py --dataset xiph --fold $Fold --checkpoint $final --arch burstk --base 32 `
        --neighbors=$offsets --cache-root $cache --restored-root $restored --warped-root $warped `
        --gop $testGop --split test --batch-size 4 `
        --samples-out "$outDir/test_gop$testGop.samples.jsonl" --out $out
    if ($LASTEXITCODE -ne 0) { throw "eval GOP=$testGop failed" }
}

if (-not $Keep) {
    Write-Host "[cleanup] removing $restored $warped" -ForegroundColor DarkGray
    Remove-Item -Recurse -Force $restored, $warped -ErrorAction SilentlyContinue
}

Write-Host "===== GOP=20 fold $Fold done =====" -ForegroundColor Green
