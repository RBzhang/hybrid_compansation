# Xiph transfer validation, stage 2+: prior cache -> pre-aligned references ->
# burstk6 fusion -> test evaluation.  Stage 1 (the single-frame prior) is launched
# separately and this script waits for its checkpoint to appear.
#
# Resumable: existing caches / checkpoints are reused.

$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'

$cache = 'data/xiph_cache'
$restored = 'data/xiph_restored'
$warped = 'data/xiph_warped'
$priorRun = 'runs/xiph_nafnet_v1'
$burstRun = 'runs/xiph_burstk6_v1'
$offsets = '-3,-2,-1,1,2,3'
$gop = 5

$priorSteps = 12000
Write-Host "waiting for $priorRun/best.pt and a finished (step >= $priorSteps) prior run" -ForegroundColor Cyan
while ($true) {
    if (Test-Path "$priorRun/best.pt") {
        $argsFile = "$priorRun/config.json"
        if (Test-Path $argsFile) {
            $cfg = Get-Content $argsFile -Raw | ConvertFrom-Json
            $metrics = Get-Content "$priorRun/metrics.jsonl" -ErrorAction SilentlyContinue | Select-Object -Last 1
            if ($metrics) {
                $lastStep = ($metrics | ConvertFrom-Json).step
                if ($lastStep -ge $cfg.steps) { break }
            }
        }
    }
    Start-Sleep -Seconds 60
}

if (-not (Test-Path "$restored/summary.json")) {
    Write-Host '[2/5] teacher prior cache' -ForegroundColor Cyan
    & $py build_xiph_restored_cache.py --checkpoint "$priorRun/best.pt" --arch nafnet --base 32 `
        --cache-root $cache --out $restored --gop $gop
    if ($LASTEXITCODE -ne 0) { throw "restored cache failed" }
} else { Write-Host "[2/5] reuse $restored" }

if (-not (Test-Path "$warped/summary.json")) {
    Write-Host '[3/5] pre-aligned reference caches (GOP=5, 6 neighbours)' -ForegroundColor Cyan
    & $py build_xiph_warped_cache.py --cache-root $cache --restored-root $restored --out $warped `
        --gop $gop "--offsets=$offsets" --workers 6
    if ($LASTEXITCODE -ne 0) { throw "warped cache failed" }
} else { Write-Host "[3/5] reuse $warped" }

if (-not (Test-Path "$burstRun/best.pt")) {
    Write-Host '[4/5] burstk6 base32: 12k + 4k SSIM' -ForegroundColor Cyan
    & $py train_analog.py --dataset xiph --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop $gop `
        --steps 12000 --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0 --eval-every 4000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 --ref-mismatch 0.15 `
        --seed 1234 --out "$burstRun"
    if ($LASTEXITCODE -ne 0) { throw "burst training failed" }
    & $py train_analog.py --dataset xiph --arch burstk --cache-root $cache `
        --restored-root $restored --warped-root $warped --gop $gop `
        --steps 16000 --lr 5e-5 --batch-size 8 --crop-size 128 --base 32 --neighbors=$offsets `
        --hf-weight 0.1 --fft-weight 0.05 --ssim-weight 0.3 --eval-every 2000 `
        --val-batches 0 --val-crop-size 128 --val-batch-size 4 `
        --seed 1234 --resume "$burstRun/best.pt" --out "$burstRun-ssim"
    if ($LASTEXITCODE -ne 0) { throw "SSIM fine-tune failed" }
} else { Write-Host "[4/5] reuse $burstRun" }

Write-Host '[5/5] test evaluation: input / prior / burstk6' -ForegroundColor Cyan
& $py evaluate_analog.py --dataset xiph --checkpoint "$priorRun/best.pt" --arch nafnet --base 32 `
    --cache-root $cache --gop $gop --split test --batch-size 8 `
    --samples-out "$priorRun/test_samples.jsonl" --out "$priorRun/test_best.json"
if ($LASTEXITCODE -ne 0) { throw "prior eval failed" }

$final = if (Test-Path "$burstRun-ssim/best.pt") { "$burstRun-ssim/best.pt" } else { "$burstRun/best.pt" }
$finalDir = Split-Path $final -Parent
& $py evaluate_analog.py --dataset xiph --checkpoint $final --arch burstk --base 32 --neighbors=$offsets `
    --cache-root $cache --restored-root $restored --warped-root $warped --gop $gop `
    --split test --batch-size 4 `
    --samples-out "$finalDir/test_samples.jsonl" --out "$finalDir/test_best.json"
if ($LASTEXITCODE -ne 0) { throw "burst eval failed" }

Write-Host 'done' -ForegroundColor Green
