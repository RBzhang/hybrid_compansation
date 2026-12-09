# Fill the missing per-scene dumps for fold 0 of the GOP=10 round.
#
# The fold-0 evaluations in run_xiph_fold.ps1 were produced before --samples-out
# was added, so the paired analysis could only use folds 1-7 (28 scenes).  This
# rebuilds fold 0's caches from its own prior (same prior as the original round)
# and repeats the four evaluations with sample dumps, without retraining anything.

param(
    [string]$Python = 'C:\Users\ZY\.conda\envs\kun\python.exe'
)

$ErrorActionPreference = 'Stop'
$cache = 'data/xiph_cache'
$restored = 'data/xiph_fold0fill_restored'
$warped = 'data/xiph_fold0fill_warped'
$offsets = '-3,-2,-1,1,2,3'
$prior = 'runs/xiph_cv_fold0_nafnet'
$g10 = 'runs/xiph_cv_fold0_burstk6_gop10-ssim'
$g5 = 'runs/xiph_cv_fold0_burstk6_gop5-ssim'

Write-Host '===== fold 0 dump fill =====' -ForegroundColor Yellow
if (-not (Test-Path "$prior/best.pt")) { throw "missing $prior/best.pt" }

if (-not (Test-Path "$restored/summary.json")) {
    Write-Host '[1/4] restored cache from fold-0 prior' -ForegroundColor Cyan
    & $Python build_xiph_restored_cache.py --checkpoint "$prior/best.pt" --arch nafnet --base 32 `
        --cache-root $cache --out $restored --gop 10 --fold 0
    if ($LASTEXITCODE -ne 0) { throw 'restored cache failed' }
} else { Write-Host "[1/4] reuse $restored" }

if (-not (Test-Path "$warped/warped_neighbors_100_6ref.npy")) {
    Write-Host '[2/4] pre-aligned neighbours + GOP=10 Keys' -ForegroundColor Cyan
    & $Python build_xiph_warped_cache.py --cache-root $cache --restored-root $restored --out $warped `
        --gop 10 "--offsets=$offsets" --workers 6
    if ($LASTEXITCODE -ne 0) { throw 'warped cache failed' }
}
if (-not (Test-Path "$warped/warped_keys_100_gop5.npy")) {
    Write-Host '[2/4] GOP=5 Keys' -ForegroundColor Cyan
    & $Python build_xiph_warped_cache.py --cache-root $cache --restored-root $restored --out $warped `
        --gop 5 "--offsets=$offsets" --workers 6 --keys-only
    if ($LASTEXITCODE -ne 0) { throw 'GOP=5 Key cache failed' }
}

Write-Host '[3/4] prior evaluation with dumps' -ForegroundColor Cyan
if (-not (Test-Path "$prior/test_samples.jsonl")) {
    & $Python evaluate_analog.py --dataset xiph --fold 0 --checkpoint "$prior/best.pt" --arch nafnet --base 32 `
        --cache-root $cache --gop 10 --split test --batch-size 8 `
        --samples-out "$prior/test_samples.jsonl" --out "$prior/test_best.json"
    if ($LASTEXITCODE -ne 0) { throw 'prior eval failed' }
} else { Write-Host 'reuse prior dumps' }

Write-Host '[4/4] burst evaluations with dumps' -ForegroundColor Cyan
foreach ($job in @(
        @{ name = 'gop10@10'; ckpt = "$g10/best.pt"; gop = 10; out = "$g10/test_gop10" },
        @{ name = 'gop10@5'; ckpt = "$g10/best.pt"; gop = 5; out = "$g10/test_gop5" },
        @{ name = 'gop5@5'; ckpt = "$g5/best.pt"; gop = 5; out = "$g5/test_gop5" })) {
    if (Test-Path "$($job.out).samples.jsonl") { Write-Host "reuse $($job.out).samples.jsonl"; continue }
    Write-Host "  $($job.name)" -ForegroundColor Cyan
    & $Python evaluate_analog.py --dataset xiph --fold 0 --checkpoint $job.ckpt --arch burstk --base 32 `
        --neighbors=$offsets --cache-root $cache --restored-root $restored --warped-root $warped `
        --gop $job.gop --split test --batch-size 4 `
        --samples-out "$($job.out).samples.jsonl" --out "$($job.out).json"
    if ($LASTEXITCODE -ne 0) { throw "$($job.name) eval failed" }
}

Write-Host "[cleanup] removing $restored $warped" -ForegroundColor DarkGray
Remove-Item -Recurse -Force $restored, $warped -ErrorAction SilentlyContinue
Write-Host '===== fold 0 dump fill done =====' -ForegroundColor Green
