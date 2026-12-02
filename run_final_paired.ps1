# Paired bootstrap of every final window-v3 model against its NAFNet teacher.
#
# Pure CPU: joins the two per-frame dumps on (sequence_id, frame), so it can be
# re-run at any time without GPU or model inference. Writes one JSON per
# condition to runs/paired_v3_final_vs_teacher/.
#
#   .\run_final_paired.ps1

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
)

$ErrorActionPreference = 'Stop'
$spec = @(
    @{ condition = '0dB'; key = '0dB'; baseline = 'runs/nafnet_0dB_v1/test_best.samples.jsonl'; model = 'runs/window_v3_nafnet_0dB_ssim_heavy_v1/test_best.samples.jsonl' },
    @{ condition = '-10dB'; key = 'neg10'; baseline = 'runs/nafnet_neg10_v1/test_best.samples.jsonl'; model = 'runs/window_v3_nafnet_neg10_ssim_heavy_v1/test_best.samples.jsonl' },
    @{ condition = '-20dB'; key = 'neg20'; baseline = 'runs/nafnet_neg20_v1/test_best.samples.jsonl'; model = 'runs/window_v3_nafnet_neg20_ssim_heavy_v1/test_best.samples.jsonl' },
    @{ condition = '-40dB'; key = 'neg40'; baseline = 'runs/nafnet_neg40_v1/test_best.samples.jsonl'; model = 'runs/window_v3_neg40_mismatch_v1/test_best.samples.jsonl' },
    @{ condition = '-50dB'; key = 'neg50'; baseline = 'runs/nafnet_neg50_v1/test_best.samples.jsonl'; model = 'runs/window_v3_neg50_ssim_heavy_v1/test_best.samples.jsonl' },
    @{ condition = '-60dB'; key = 'neg60'; baseline = 'runs/nafnet_neg60_nonkey_v1/test_best.samples.jsonl'; model = 'runs/window_v3_neg60_ssim_heavy_v1/test_best.samples.jsonl' },
    @{ condition = '-70dB'; key = 'neg70'; baseline = 'runs/nafnet_neg70_nonkey_v1/test_best.samples.jsonl'; model = 'runs/window_v3_neg70_mismatch_v1/test_best.samples.jsonl' },
    @{ condition = 'wireless'; key = 'wireless'; baseline = 'runs/nafnet_wireless_v2_20k/test_best.samples.jsonl'; model = 'runs/window_v3_nafnet_wireless_ssim_20k/test_best.samples.jsonl' }
)

foreach ($item in $spec) {
    & $Python .\paired_from_samples.py --baseline $item.baseline --model $item.model `
        "--condition=$($item.condition)" --out "runs/paired_v3_final_vs_teacher/$($item.key).json"
    if ($LASTEXITCODE -ne 0) { throw "paired test failed for $($item.condition)" }
}
Write-Host "final paired tests complete"
