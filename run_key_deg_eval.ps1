# Evaluate the degradation-aware model against the clean-Key baseline.
#
# 1. full test set (GOP=10, 2,160 frames/rate) on the new checkpoint
# 2. Key-degradation sweep on GOP=10 for both checkpoints (identical corruption draws)
# 3. Key-degradation sweep on GOP=5 for both checkpoints (same weights, denser Keys)
# 4. side-by-side comparison tables
#
# Everything is resumable: existing JSON outputs are reused.

$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'

$baseline = 'runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt'
$degraded = 'runs/analog_burstk6_base64_48k_deg_ssim_v1/best_ema.pt'
$common = @(
    '--arch','burstk','--base','64',
    '--cache-root','data/analog_cache',
    '--restored-root','data/analog_restored',
    '--warped-root','data/analog_warped',
    '--neighbors=-3,-2,-1,1,2,3',
    '--max-frames-per-rate','400','--batch-size','4','--seed','1234'
)

function Invoke-Step([string]$label, [scriptblock]$body) {
    Write-Host "== $label" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE -ne 0) { throw "$label failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path 'runs/analog_burstk6_base64_48k_deg_ssim_v1/test_best_ema.json')) {
    Invoke-Step 'test set: degraded checkpoint' {
        & $py evaluate_analog.py --checkpoint $degraded --arch burstk --base 64 `
            --cache-root 'data/analog_cache' --restored-root 'data/analog_restored' `
            --warped-root 'data/analog_warped' --gop 10 --neighbors=-3,-2,-1,1,2,3 `
            --batch-size 4 --samples-out 'runs/analog_burstk6_base64_48k_deg_ssim_v1/test_best_ema.samples.jsonl' `
            --out 'runs/analog_burstk6_base64_48k_deg_ssim_v1/test_best_ema.json'
    }
}

foreach ($gop in 10, 5) {
    foreach ($model in @(@{ name = 'base'; checkpoint = $baseline }, @{ name = 'deg'; checkpoint = $degraded })) {
        $out = "runs/key_robustness_gop$gop`_$($model.name).json"
        if (Test-Path $out) { Write-Host "reuse $out"; continue }
        Invoke-Step "key sweep gop$gop $($model.name)" {
            & $py evaluate_analog_key_robustness.py @common --checkpoint $model.checkpoint `
                --gop $gop --out $out
        }
    }
}

Invoke-Step 'compare gop10' {
    & $py compare_key_robustness.py `
        --inputs "base=$('runs/key_robustness_gop10_base.json')" "deg=$('runs/key_robustness_gop10_deg.json')" `
        --out 'runs/key_robustness_gop10_compare.json'
}
Invoke-Step 'compare gop5' {
    & $py compare_key_robustness.py `
        --inputs "base=$('runs/key_robustness_gop5_base.json')" "deg=$('runs/key_robustness_gop5_deg.json')" `
        --out 'runs/key_robustness_gop5_compare.json'
}

Write-Host 'done' -ForegroundColor Green
