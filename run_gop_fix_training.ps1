# Formal GOP ablation on the corrected manifests (2026-11-27).
#
# The 2026-11-07/09 GOP=5/20 checkpoints were trained on the *old* manifest
# (tail frames used frame 99 as their "future Key") and only evaluated on the
# fixed views, i.e. a mixed protocol. This script retrains Warp (10k steps) for
# GOP = 5, 10 and 20 on their own corrected metadata views, so the ablation
# varies GOP and nothing else. GOP=10 uses the default corrected manifest.
#
#   .\run_gop_fix_training.ps1
#   .\run_gop_fix_training.ps1 -Gops 5,20
#   .\run_gop_fix_training.ps1 -Steps 10000 -Bootstrap 5000
#
# Every step is resumable: an existing best.pt / test_best.json / paired JSON
# is skipped. Images come from the shared array cache; the GOP views are
# metadata only.
#
# Measured cost on this machine: ~55-70 min per training run, ~2 min per
# evaluation, ~3 min per paired bootstrap.

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [int[]]$Gops = @(5, 10, 20),
    [string]$Condition = '-70dB',
    [int]$Steps = 10000,
    [int]$BatchSize = 16,
    [int]$CropSize = 128,
    [int]$Seed = 1234,
    [int]$Bootstrap = 5000
)

$ErrorActionPreference = 'Stop'

$cache = 'array_cache_severe'
$n0Checkpoint = 'runs/n0_neg70_nonkey_v1/best.pt'
if (-not (Test-Path $n0Checkpoint)) { throw "missing N0 checkpoint $n0Checkpoint" }

function Get-MetadataArgs([int]$gop) {
    if ($gop -eq 10) { return @() }  # the default manifest is the corrected GOP=10 view
    $metadata = "data/gop_metadata/gop${gop}_fix/metadata"
    if (-not (Test-Path (Join-Path $metadata 'test.jsonl'))) {
        throw "missing GOP=$gop metadata view: $metadata"
    }
    return @('--metadata-dir', $metadata)
}

foreach ($gop in $Gops) {
    $run = "runs/warp_gop${gop}fix_neg70_v1"
    $n0Dir = "runs/n0_neg70_gop${gop}fix"
    $paired = "runs/paired_significance_gop${gop}fix_neg70.json"
    $metadataArgs = Get-MetadataArgs $gop
    Write-Host "==== GOP=$gop -> $run"

    # 1) train Warp with clean keys on this GOP view
    if (-not (Test-Path (Join-Path $run 'best.pt'))) {
        Write-Host "== [1/4] train GOP=$gop"
        $trainArgs = @(
            '.\train.py',
            '--data-root', $DataRoot,
            '--model', 'warp',
            "--condition=$Condition",
            '--steps', "$Steps",
            '--batch-size', "$BatchSize",
            '--crop-size', "$CropSize",
            '--workers', '0',
            '--lr', '0.0002',
            '--eval-every', '1000',
            '--val-batches', '0',
            '--seed', "$Seed",
            '--array-cache-root', ".\data\$cache",
            '--key-source', 'clean',
            '--non-key-only',
            '--preload-arrays',
            '--out', $run
        ) + $metadataArgs
        & $Python @trainArgs 2>&1 | Tee-Object -FilePath "$run.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "training failed for GOP=$gop" }
    } else {
        Write-Host "== [1/4] skip training (best.pt exists)"
    }

    # 2) evaluate N0 on this view (N0 does not read keys, but the No-Key frame
    #    set changes with GOP, so the comparison stays paired)
    if (-not (Test-Path (Join-Path $n0Dir 'test_best.json'))) {
        Write-Host "== [2/4] evaluate N0 on GOP=$gop"
        $n0Args = @(
            '.\evaluate.py',
            '--data-root', $DataRoot,
            '--checkpoint', $n0Checkpoint,
            '--model', 'b0',
            '--split', 'test',
            "--condition=$Condition",
            '--crop-size', '0',
            '--batch-size', '16',
            '--workers', '0',
            '--array-cache-root', ".\data\$cache",
            '--key-source', 'noisy',
            '--non-key-only',
            '--preload-arrays',
            '--per-sample-out', "$n0Dir/test_best.samples.jsonl",
            '--out', "$n0Dir/test_best.json"
        ) + $metadataArgs
        & $Python @n0Args 2>&1 | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "N0 evaluation failed for GOP=$gop" }
    }

    # 3) evaluate Warp on this view (full frame, per-frame dump)
    if (-not (Test-Path (Join-Path $run 'test_best.json'))) {
        Write-Host "== [3/4] evaluate Warp on GOP=$gop"
        $warpArgs = @(
            '.\evaluate.py',
            '--data-root', $DataRoot,
            '--checkpoint', "$run/best.pt",
            '--model', 'warp',
            '--split', 'test',
            "--condition=$Condition",
            '--crop-size', '0',
            '--batch-size', '16',
            '--workers', '0',
            '--array-cache-root', ".\data\$cache",
            '--key-source', 'clean',
            '--non-key-only',
            '--preload-arrays',
            '--per-sample-out', "$run/test_best.samples.jsonl",
            '--out', "$run/test_best.json"
        ) + $metadataArgs
        & $Python @warpArgs 2>&1 | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "Warp evaluation failed for GOP=$gop" }
    }

    # 4) paired bootstrap on identical frames
    if (-not (Test-Path $paired)) {
        Write-Host "== [4/4] paired significance on GOP=$gop"
        $pairedArgs = @(
            '.\paired_significance.py',
            '--data-root', $DataRoot,
            '--n0-checkpoint', $n0Checkpoint,
            '--warp-checkpoint', "$run/best.pt",
            "--condition=$Condition",
            '--split', 'test',
            '--crop-size', '0',
            '--batch-size', '16',
            '--workers', '0',
            '--array-cache-root', ".\data\$cache",
            '--preload-arrays',
            '--bootstrap', "$Bootstrap",
            '--out', $paired
        ) + $metadataArgs
        & $Python @pairedArgs 2>&1 | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "paired significance failed for GOP=$gop" }
    }
    Write-Host "==== GOP=$gop done"
}

Write-Host "== aggregating"
& $Python .\summarize_gop_fix.py `
    --out 'runs/gop_fix_comparison_neg70.json' `
    --markdown 'runs/gop_fix_comparison_neg70.md'
if ($LASTEXITCODE -ne 0) { throw "summary failed" }
Write-Host "all GOP re-runs complete"
