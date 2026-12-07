# Extra Xiph evaluations after run_xiph_pipeline.ps1:
#   1. base burstk6 (12k, no SSIM) on the test split   -> overfitting story
#   2. reference ablations on the final SSIM checkpoint (keys-off / neighbors-off / self)

$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$cache = 'data/xiph_cache'
$restored = 'data/xiph_restored'
$warped = 'data/xiph_warped'
$offsets = '-3,-2,-1,1,2,3'

$final = 'runs/xiph_burstk6_v1-ssim'
$base = 'runs/xiph_burstk6_v1'

Write-Host '== base burstk6 (12k, no SSIM) on test' -ForegroundColor Cyan
if (-not (Test-Path "$base/test_best_ema.json")) {
    $ckpt = if (Test-Path "$base/best_ema.pt") { "$base/best_ema.pt" } else { "$base/best.pt" }
    & $py evaluate_analog.py --dataset xiph --checkpoint $ckpt --arch burstk --base 32 --neighbors=$offsets `
        --cache-root $cache --restored-root $restored --warped-root $warped --gop 5 `
        --split test --batch-size 4 --out "$base/test_best_ema.json"
    if ($LASTEXITCODE -ne 0) { throw 'base eval failed' }
}

foreach ($mode in 'normal', 'keys-off', 'neighbors-off', 'self') {
    $out = "$final/ablation_$mode.json"
    if (Test-Path $out) { Write-Host "reuse $out"; continue }
    Write-Host "== ref-mode $mode" -ForegroundColor Cyan
    & $py evaluate_analog.py --dataset xiph --checkpoint "$final/best.pt" --arch burstk --base 32 --neighbors=$offsets `
        --cache-root $cache --restored-root $restored --warped-root $warped --gop 5 `
        --split test --batch-size 4 --ref-mode $mode --out $out
    if ($LASTEXITCODE -ne 0) { throw "ablation $mode failed" }
}

Write-Host '== consolidate' -ForegroundColor Cyan
& $py summarize_xiph.py --prior 'runs/xiph_nafnet_v1/test_best.json' --burst "$final/test_best.json" `
    --out 'runs/xiph_transfer_summary.json'
Write-Host 'done' -ForegroundColor Green
