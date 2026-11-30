# window v3 pipeline for the remaining conditions (2026-11-28/29).
#
# For each condition, in order:
#   1. single-frame teacher (NAFNet/b0) if it does not exist yet
#      -> runs/<model>_<cond>_v1 + full-frame test metrics
#   2. single-frame restored cache (teacher output, Key frames keep clean)
#      -> data/array_cache_restored_<cond>
#   3. pre-aligned reference cache (Farneback from the restored target, or a
#      learned FlowNet with -FlowModel)
#      -> data/array_cache_warped_<cond>
#   4. window v3 training (10k steps, batch 16, crop 128, lr 2e-4, full val)
#      -> runs/window_v3_<cond>_v1
#   5. full-frame test evaluation with per-frame dump
#
#   .\run_v3_conditions.ps1
#   .\run_v3_conditions.ps1 -Conditions '-10dB,-20dB'
#
# Every step is resumable; existing caches/checkpoints are skipped.

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe',
    [string]$DataRoot = 'data/metaiot_received_dataset',
    [string[]]$Conditions = @('-50dB', '0dB'),
    [int]$Steps = 10000,
    [int]$TeacherSteps = 10000,
    [int]$BatchSize = 16,
    [int]$CropSize = 128,
    [int]$Seed = 1234,
    [int]$BuildThreads = 4,
    [string]$FlowModel = ''
)

$ErrorActionPreference = 'Stop'

# tolerate both `-Conditions -50dB,0dB` and `-Conditions '-50dB','0dB'`
$Conditions = $Conditions | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

$spec = @{
    '-50dB' = @{ safe = 'neg50'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg50'; teacherModel = 'nafnet'; teacherCkpt = 'runs/nafnet_neg50_v1/best.pt' }
    '-40dB' = @{ safe = 'neg40'; cache = 'array_cache_mild'; restored = 'array_cache_restored_neg40'; teacherModel = 'nafnet'; teacherCkpt = 'runs/nafnet_neg40_v1/best.pt' }
    '-20dB' = @{ safe = 'neg20'; cache = 'array_cache_mid'; restored = 'array_cache_restored_neg20'; teacherModel = 'b0'; teacherCkpt = 'runs/n0_neg20_nonkey_v1/best.pt' }
    '-10dB' = @{ safe = 'neg10'; cache = 'array_cache_mid'; restored = 'array_cache_restored_neg10'; teacherModel = 'b0'; teacherCkpt = 'runs/n0_neg10_nonkey_v1/best.pt' }
    '0dB'   = @{ safe = '0dB'; cache = 'array_cache_0dB'; restored = 'array_cache_restored_0dB'; teacherModel = 'b0'; teacherCkpt = 'runs/n0_0dB_nonkey_v2/best.pt' }
    '-60dB' = @{ safe = 'neg60'; cache = 'array_cache_neg60_transfer'; restored = 'array_cache_restored_neg60'; teacherModel = 'nafnet'; teacherCkpt = 'runs/nafnet_neg60_nonkey_v1/best.pt' }
    '-70dB' = @{ safe = 'neg70'; cache = 'array_cache_severe'; restored = 'array_cache_restored_neg70'; teacherModel = 'nafnet'; teacherCkpt = 'runs/nafnet_neg70_nonkey_v1/best.pt' }
}

foreach ($condition in $Conditions) {
    if (-not $spec.ContainsKey($condition)) { throw "no spec for $condition" }
    $item = $spec[$condition]
    $cache = "data/$($item.cache)"
    $restoredDir = "data/$($item.restored)"
    $warpedDir = "data/array_cache_warped_$($item.safe)"
    $runDir = "runs/window_v3_$($item.safe)_v1"
    $teacherDir = Split-Path $item.teacherCkpt -Parent

    Write-Host "==== $condition -> $runDir"

    if (-not (Test-Path $item.teacherCkpt)) {
        Write-Host "== [0/4] train single-frame teacher $condition ($($item.teacherModel))"
        $teacherArgs = @(
            '.\train.py',
            '--data-root', $DataRoot,
            "--condition=$condition",
            '--model', $item.teacherModel,
            '--steps', "$TeacherSteps",
            '--batch-size', "$BatchSize",
            '--crop-size', "$CropSize",
            '--workers', '0',
            '--lr', '0.0002',
            '--eval-every', '1000',
            '--val-batches', '0',
            '--array-cache-root', ".\$cache",
            '--key-source', 'noisy',
            '--non-key-only',
            '--preload-arrays',
            '--seed', "$Seed",
            '--out', $teacherDir
        )
        & $Python @teacherArgs 2>&1 | Tee-Object -FilePath "$teacherDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "teacher training failed for $condition" }
        $evalTeacher = @(
            '.\evaluate.py',
            '--data-root', $DataRoot,
            '--checkpoint', $item.teacherCkpt,
            '--model', $item.teacherModel,
            '--split', 'test',
            "--condition=$condition",
            '--crop-size', '0',
            '--batch-size', '16',
            '--workers', '0',
            '--array-cache-root', ".\$cache",
            '--key-source', 'noisy',
            '--non-key-only',
            '--preload-arrays',
            '--per-sample-out', "$teacherDir/test_best.samples.jsonl",
            '--out', "$teacherDir/test_best.json"
        )
        & $Python @evalTeacher 2>&1 | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "teacher evaluation failed for $condition" }
    }

    if (-not (Test-Path (Join-Path $restoredDir 'restored.npy'))) {
        Write-Host "== [1/4] restored cache $condition (teacher $($item.teacherModel))"
        $args1 = @(
            '.\build_restored_cache.py',
            '--data-root', $DataRoot,
            "--condition=$condition",
            '--cache', ".\$cache",
            '--checkpoint', $item.teacherCkpt,
            '--model', $item.teacherModel,
            '--out', $restoredDir
        )
        & $Python @args1 2>&1 | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "restored cache failed for $condition" }
    }

    if (-not (Test-Path (Join-Path $warpedDir 'warped_neighbors.npy'))) {
        Write-Host "== [2/4] pre-aligned reference cache $condition"
        $args2 = @(
            '.\build_warped_reference_cache.py',
            '--data-root', $DataRoot,
            "--condition=$condition",
            '--cache', ".\$cache",
            '--restored-cache', $restoredDir,
            '--out', $warpedDir,
            '--workers', "$BuildThreads",
            '--flow-scale', '1.0'
        )
        if ($FlowModel) { $args2 += @('--flow-model', $FlowModel) }
        & $Python @args2 2>&1 | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "warped cache failed for $condition" }
    }

    if (-not (Test-Path (Join-Path $runDir 'best.pt'))) {
        Write-Host "== [3/4] train window v3 $condition"
        $args3 = @(
            '.\train_window.py',
            '--data-root', $DataRoot,
            "--condition=$condition",
            '--cache', ".\$cache",
            '--arch', 'v3',
            '--restored-cache', $restoredDir,
            '--warped-cache', $warpedDir,
            '--steps', "$Steps",
            '--batch-size', "$BatchSize",
            '--crop-size', "$CropSize",
            '--lr', '0.0002',
            '--eval-every', '1000',
            '--val-batches', '0',
            '--seed', "$Seed",
            '--no-preload',
            '--out', $runDir
        )
        & $Python @args3 2>&1 | Tee-Object -FilePath "$runDir.log" | Select-Object -Last 2
        if ($LASTEXITCODE -ne 0) { throw "training failed for $condition" }
    }

    Write-Host "== [4/4] evaluate $condition"
    $args4 = @(
        '.\evaluate_window.py',
        '--data-root', $DataRoot,
        "--condition=$condition",
        '--cache', ".\$cache",
        '--arch', 'v3',
        '--restored-cache', $restoredDir,
        '--warped-cache', $warpedDir,
        '--checkpoint', "$runDir/best.pt",
        '--crop-size', '0',
        '--batch-size', '8',
        '--samples-out', "$runDir/test_best.samples.jsonl",
        '--out', "$runDir/test_best.json"
    )
    & $Python @args4 2>&1 | Select-String -Pattern 'psnr |ssim |ms_ssim_std |tier_' | ForEach-Object { $_.Line.Trim() }
    if ($LASTEXITCODE -ne 0) { throw "evaluation failed for $condition" }
    Write-Host "==== $condition done"
}

Write-Host "all v3 condition runs complete"

