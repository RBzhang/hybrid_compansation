# Re-evaluate every headline checkpoint on the corrected manifest.
#
# The default run evaluates each checkpoint twice: the legacy 128x128 centre
# crop (comparable with results reported before 2026-11-25) and the full
# 320x180 frame. Every run also writes a per-sample dump used by
# `analyze_reference_gain.py`.
#
#   .\run_eval_matrix.ps1
#   .\run_eval_matrix.ps1 -CropSizes 0

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string]$OutRoot = 'runs/reaudit_2026_11_25',
    [int[]]$CropSizes = @(128, 0),
    [int]$BatchSize = 16
)

$ErrorActionPreference = 'Stop'

# condition, model entry, run directory, array cache, key source
$matrix = @(
    @{ Cond = '0dB';      Model = 'b0';     Run = 'n0_0dB_nonkey_v2';          Cache = 'array_cache_0dB';            Key = 'noisy' },
    @{ Cond = '0dB';      Model = 'ref';    Run = 'n1_0dB_cleankey_v1';        Cache = 'array_cache_0dB';            Key = 'clean' },
    @{ Cond = '-50dB';    Model = 'b0';     Run = 'n0_neg50_nonkey_v1';        Cache = 'array_cache_severe';         Key = 'noisy' },
    @{ Cond = '-50dB';    Model = 'warp';   Run = 'warp_neg50_cleankey_v1';    Cache = 'array_cache_severe';         Key = 'clean' },
    @{ Cond = '-60dB';    Model = 'b0';     Run = 'n0_neg60_nonkey_v1';        Cache = 'array_cache_neg60_transfer'; Key = 'noisy' },
    @{ Cond = '-60dB';    Model = 'nafnet'; Run = 'nafnet_neg60_nonkey_v1';    Cache = 'array_cache_neg60_transfer'; Key = 'noisy' },
    @{ Cond = '-60dB';    Model = 'warp';   Run = 'warp_neg60_cleankey_v1';    Cache = 'array_cache_neg60_transfer'; Key = 'clean' },
    @{ Cond = '-60dB';    Model = 'warp';   Run = 'warp_neg60_cleankey_v2_20k'; Cache = 'array_cache_neg60_transfer'; Key = 'clean' },
    @{ Cond = '-70dB';    Model = 'b0';     Run = 'n0_neg70_nonkey_v1';        Cache = 'array_cache_severe';         Key = 'noisy' },
    @{ Cond = '-70dB';    Model = 'nafnet'; Run = 'nafnet_neg70_nonkey_v1';    Cache = 'array_cache_severe';         Key = 'noisy' },
    @{ Cond = '-70dB';    Model = 'warp';   Run = 'warp_neg70_cleankey_v1';    Cache = 'array_cache_severe';         Key = 'clean' },
    @{ Cond = '-70dB';    Model = 'warp';   Run = 'warp_neg70_cleankey_v2_20k'; Cache = 'array_cache_severe';         Key = 'clean' },
    @{ Cond = 'wireless'; Model = 'b0';     Run = 'n0_wireless_nonkey_v1';     Cache = 'array_cache_severe';         Key = 'noisy' },
    @{ Cond = 'wireless'; Model = 'warp';   Run = 'warp_wireless_cleankey_v1'; Cache = 'array_cache_severe';         Key = 'clean' }
)

foreach ($crop in $CropSizes) {
    $cropTag = if ($crop -le 0) { 'full' } else { "crop$crop" }
    $dir = Join-Path $OutRoot $cropTag
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($item in $matrix) {
        $tag = "$($item.Cond)_$($item.Run)"
        $metrics = Join-Path $dir "$tag.json"
        $samples = Join-Path $dir "$tag.samples.jsonl"
        Write-Host "== $cropTag :: $tag"
        & $Python .\evaluate.py `
            --data-root $DataRoot `
            --checkpoint ".\runs\$($item.Run)\best.pt" `
            --model $item.Model `
            --split test `
            --condition=$($item.Cond) `
            --crop-size $crop `
            --batch-size $BatchSize `
            --workers 0 `
            --array-cache-root ".\data\$($item.Cache)" `
            --key-source $item.Key `
            --non-key-only `
            --per-sample-out $samples `
            --out $metrics | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "evaluate.py failed for $tag (crop=$crop)" }
    }
}
Write-Host "done: $OutRoot"
