# Train + evaluate the multi-frame window prototype for one or more conditions.
#
#   .\run_window_conditions.ps1
#   .\run_window_conditions.ps1 -Conditions -70dB,-60dB
#
# Each condition gets 10,000 steps at batch 16 / crop 128 (= 160k images, the
# same image budget as the existing 10k-step single-reference runs), then a
# full-frame test evaluation with the same metrics as the fidelity report.
#
# Notes
# * num_workers stays 0 (the sandbox forbids DataLoader worker processes).
# * Measured throughput on this machine: ~30-45 img/s including data prep, so one
#   condition costs roughly 60-90 minutes.

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string]$OutRoot = 'runs/window_2026_11_25',
    [string[]]$Conditions = @('-70dB', '-60dB', '-50dB', 'wireless'),
    [int]$Steps = 10000,
    [int]$BatchSize = 16,
    [int]$CropSize = 128,
    [int]$EvalEvery = 1000,
    [int]$Seed = 1234,
    [string]$Neighbors = '-2,-1,1,2'
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

$cacheFor = @{
    '-70dB' = 'array_cache_severe'
    '-50dB' = 'array_cache_severe'
    'wireless' = 'array_cache_severe'
    '-60dB' = 'array_cache_neg60_transfer'
}

foreach ($condition in $Conditions) {
    if (-not $cacheFor.ContainsKey($condition)) { throw "no array cache mapping for $condition" }
    $cache = $cacheFor[$condition]
    $safe = $condition.Replace('-', 'neg')
    $runDir = Join-Path $OutRoot "window_gop10_${safe}_seed${Seed}_v1"
    $log = "$runDir.log"
    if (-not (Test-Path (Join-Path $runDir 'last.pt'))) {
        Write-Host "== train $condition -> $runDir"
        & $Python .\train_window.py `
            --data-root $DataRoot `
            --condition=$condition `
            --cache ".\data\$cache" `
            --steps $Steps `
            --batch-size $BatchSize `
            --crop-size $CropSize `
            --lr 0.0002 `
            --eval-every $EvalEvery `
            --val-batches 32 `
            --neighbors $Neighbors `
            --seed $Seed `
            --out $runDir 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -ne 0) { throw "training failed for $condition" }
    }
    # full-frame test evaluation (best checkpoint, same protocol as the report)
    foreach ($ckpt in @('best', 'last')) {
        $pt = Join-Path $runDir "$ckpt.pt"
        if (-not (Test-Path $pt)) { continue }
        Write-Host "== eval $condition $ckpt"
        & $Python .\evaluate_window.py `
            --data-root $DataRoot `
            --condition=$condition `
            --cache ".\data\$cache" `
            --checkpoint $pt `
            --crop-size 0 `
            --batch-size 8 `
            --neighbors $Neighbors `
            --samples-out (Join-Path $runDir "test_$ckpt.samples.jsonl") `
            --out (Join-Path $runDir "test_$ckpt.json")
        if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $condition/$ckpt" }
    }
}
Write-Host "done: $OutRoot"
