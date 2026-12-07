# Reference ablation for the Xiph burst model: keys-off / neighbors-off / self.
# Run after run_xiph_pipeline.ps1 has produced the final checkpoint.

$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$cache = 'data/xiph_cache'
$restored = 'data/xiph_restored'
$warped = 'data/xiph_warped'
$offsets = '-3,-2,-1,1,2,3'
$base = 'runs/xiph_burstk6_v1-ssim'
if (-not (Test-Path "$base/best.pt")) { $base = 'runs/xiph_burstk6_v1' }
$checkpoint = "$base/best_ema.pt"
if (-not (Test-Path $checkpoint)) { $checkpoint = "$base/best.pt" }

foreach ($mode in 'normal', 'keys-off', 'neighbors-off', 'self') {
    $out = "$base/ablation_$mode.json"
    if (Test-Path $out) { Write-Host "reuse $out"; continue }
    Write-Host "== ref-mode $mode" -ForegroundColor Cyan
    & $py evaluate_analog.py --dataset xiph --checkpoint $checkpoint --arch burstk --base 32 --neighbors=$offsets `
        --cache-root $cache --restored-root $restored --warped-root $warped --gop 5 `
        --split test --batch-size 4 --ref-mode $mode --out $out
    if ($LASTEXITCODE -ne 0) { throw "ablation $mode failed" }
}
Write-Host 'done' -ForegroundColor Green
