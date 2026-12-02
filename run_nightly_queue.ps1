# Overnight queue: remaining seed replications, then the mixed-condition model.
#
#   1. seed 2024 for 0 / -10 / -20 / -40 / -50 / -60 with the full final recipe
#      (resumable; each stage is skipped when its best.pt exists)
#   2. one mixed-condition v3 model over all eight conditions (10k steps)
#
# Estimated wall time on this machine: ~3.5 h per heavy-recipe condition at
# 0.7 s/step, plus ~2.4 h for the mixed model. It is meant to run unattended;
# every stage is resumable, so an interruption only loses the current stage.
#
#   .\run_nightly_queue.ps1

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset'
)

$ErrorActionPreference = 'Stop'
$started = Get-Date
Write-Host "=== nightly queue start $started"

Write-Host "=== [1/2] seed 2024 replication for the remaining conditions"
& pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_seed_replication.ps1 -Python $Python -DataRoot $DataRoot `
    -Conditions '0dB,-10dB,-20dB,-40dB,-50dB,-60dB'
if ($LASTEXITCODE -ne 0) { throw "seed replication failed" }

Write-Host "=== [2/2] mixed-condition v3 (all eight conditions, 10k steps)"
& $Python .\train_window.py --data-root $DataRoot --condition all --arch v3 `
    --cache 'data/array_cache_0dB' --restored-cache 'data/array_cache_restored_nafnet_0dB' `
    --warped-cache 'data/array_cache_warped_nafnet_0dB' `
    --steps 10000 --batch-size 16 --crop-size 128 --lr 0.0002 `
    --ref-dropout 0.2 --ref-mismatch 0.15 --key-shuffle-prob 0.1 --prior-dropout 0.05 `
    --eval-every 1000 --val-batches 0 --seed 1234 --out 'runs/window_v3_mixed_10k' 2>&1 |
    Tee-Object -FilePath 'runs/window_v3_mixed_10k.log' | Select-Object -Last 2
if ($LASTEXITCODE -ne 0) { throw "mixed training failed" }

Write-Host "=== nightly queue complete, elapsed $((Get-Date) - $started)"
