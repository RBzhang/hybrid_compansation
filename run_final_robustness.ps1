# Sequence-mismatch robustness for the final checkpoints.
#
# The earlier robustness numbers were measured on the 14k models; the final
# table uses the SSIM-heavy (0 / -10 / -20 / -50), the 20k wireless model and
# the 22k -60 / -70 models, so re-measure them on exactly those checkpoints.
# -40 dB is not repeated here: its final model *is* the mismatch fine-tune and
# `v3_robustness_neg40_mismatch.json` was already produced from it.
#
#   .\run_final_robustness.ps1

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string[]]$Only = @()
)

$ErrorActionPreference = 'Stop'
$spec = @(
    @{ condition = '0dB'; safe = '0dB_heavy'; cache = 'array_cache_0dB'; restored = 'array_cache_restored_nafnet_0dB'; warped = 'array_cache_warped_nafnet_0dB'; checkpoint = 'runs/window_v3_nafnet_0dB_ssim_heavy_v1/best.pt' },
    @{ condition = '-10dB'; safe = 'neg10_heavy'; cache = 'array_cache_mid'; restored = 'array_cache_restored_nafnet_neg10'; warped = 'array_cache_warped_nafnet_neg10'; checkpoint = 'runs/window_v3_nafnet_neg10_ssim_heavy_v1/best.pt' },
    @{ condition = '-20dB'; safe = 'neg20_heavy'; cache = 'array_cache_mid'; restored = 'array_cache_restored_nafnet_neg20'; warped = 'array_cache_warped_nafnet_neg20'; checkpoint = 'runs/window_v3_nafnet_neg20_ssim_heavy_v1/best.pt' },
    @{ condition = '-50dB'; safe = 'neg50_heavy'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg50'; warped = 'array_cache_warped_neg50'; checkpoint = 'runs/window_v3_neg50_ssim_heavy_v1/best.pt' },
    @{ condition = '-60dB'; safe = 'neg60_heavy'; cache = 'array_cache_neg60_transfer'; restored = 'array_cache_restored_neg60'; warped = 'array_cache_warped_neg60'; checkpoint = 'runs/window_v3_neg60_ssim_heavy_v1/best.pt' },
    @{ condition = '-70dB'; safe = 'neg70_heavy'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg70'; warped = 'array_cache_warped_neg70'; checkpoint = 'runs/window_v3_neg70_ssim_heavy_v1/best.pt' },
    @{ condition = 'wireless'; safe = 'wireless_20k'; cache = 'array_cache_severe'; restored = 'array_cache_restored_nafnet_wireless'; warped = 'array_cache_warped_nafnet_wireless'; checkpoint = 'runs/window_v3_nafnet_wireless_ssim_20k/best.pt' }
)

$Only = $Only | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

foreach ($item in $spec) {
    if ($Only.Count -gt 0 -and $Only -notcontains $item.condition) { continue }
    Write-Host "==== robustness $($item.condition)"
    & $Python .\evaluate_v3_robustness.py --condition=$($item.condition) `
        --cache "data/$($item.cache)" --restored-cache "data/$($item.restored)" --warped-cache "data/$($item.warped)" `
        --checkpoint $item.checkpoint --out "runs/diagnostics/v3_robustness_final_$($item.safe).json" 2>&1 |
        Select-String -Pattern 'clean|sequence-wrong' | ForEach-Object { $_.Line.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "robustness failed for $($item.condition)" }
}
Write-Host "final robustness complete"
