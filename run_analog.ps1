# End-to-end pipeline for the measured analog backscatter data.
#
#   .\run_analog.ps1 -Stages data,teacher,restored,warped,v3,eval
#
# Every stage is idempotent; existing checkpoints/caches are reused unless the
# matching -Force* switch is given.

param(
    [string]$Stages = 'data,teacher,restored,warped,v3,eval',
    [int]$TeacherSteps = 12000,
    [int]$V3Steps = 12000,
    [string]$Python = 'C:\Users\ZY\.conda\envs\kun\python.exe',
    [string]$DataRoot = 'C:\baidunetdiskdownload\receivedImage',
    [string]$CacheRoot = 'data\analog_cache',
    [string]$RestoredRoot = 'data\analog_restored',
    [string]$WarpedRoot = 'data\analog_warped',
    [string]$TeacherRun = 'runs\analog_nafnet_v1',
    [string]$V3Run = 'runs\analog_v3_v1',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$stages = $Stages.Split(',') | ForEach-Object { $_.Trim() }

function Invoke-Stage([string]$name, [scriptblock]$body) {
    if ($stages -notcontains $name) { return }
    Write-Host "=== $name ===" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE -ne 0) { throw "stage '$name' failed with exit code $LASTEXITCODE" }
}

Invoke-Stage 'data' {
    if ($Force -or -not (Test-Path "$CacheRoot\clean.npy")) {
        & $Python build_analog_cache.py --root $DataRoot --out $CacheRoot --workers 8
    } else {
        Write-Host "reusing $CacheRoot"
    }
}

Invoke-Stage 'teacher' {
    if ($Force -or -not (Test-Path "$TeacherRun\best.pt")) {
        & $Python train_analog.py --arch nafnet --cache-root $CacheRoot `
            --rates 100,200,300,400,500 --gop 5 --steps $TeacherSteps `
            --batch-size 16 --crop-size 128 --lr 2e-4 --hf-weight 0.1 `
            --eval-every 3000 --val-batches 0 --val-batch-size 8 --seed 1234 `
            --out $TeacherRun
    } else {
        Write-Host "reusing $TeacherRun\best.pt"
    }
}

Invoke-Stage 'restored' {
    if ($Force -or -not (Test-Path "$RestoredRoot\restored_500.npy")) {
        & $Python build_analog_restored_cache.py --checkpoint "$TeacherRun\best.pt" `
            --arch nafnet --cache-root $CacheRoot --out $RestoredRoot --gop 5
    } else {
        Write-Host "reusing $RestoredRoot"
    }
}

Invoke-Stage 'warped' {
    if ($Force -or -not (Test-Path "$WarpedRoot\warped_keys_500.npy")) {
        & $Python build_analog_warped_cache.py --cache-root $CacheRoot `
            --restored-root $RestoredRoot --out $WarpedRoot --gop 5 --workers 4
    } else {
        Write-Host "reusing $WarpedRoot"
    }
}

Invoke-Stage 'v3' {
    if ($Force -or -not (Test-Path "$V3Run\best.pt")) {
        & $Python train_analog.py --arch v3 --cache-root $CacheRoot `
            --restored-root $RestoredRoot --warped-root $WarpedRoot `
            --rates 100,200,300,400,500 --gop 5 --steps $V3Steps `
            --batch-size 16 --crop-size 128 --lr 2e-4 --hf-weight 0.1 `
            --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 --ref-mismatch 0.15 `
            --eval-every 3000 --val-batches 0 --val-batch-size 4 --seed 1234 `
            --out $V3Run
    } else {
        Write-Host "reusing $V3Run\best.pt"
    }
}

Invoke-Stage 'eval' {
    & $Python evaluate_analog.py --arch nafnet --checkpoint "$TeacherRun\best.pt" `
        --cache-root $CacheRoot --out "$TeacherRun\test_best.json" `
        --samples-out "$TeacherRun\test_best.samples.jsonl"
    & $Python evaluate_analog.py --arch v3 --checkpoint "$V3Run\best.pt" `
        --cache-root $CacheRoot --restored-root $RestoredRoot --warped-root $WarpedRoot `
        --out "$V3Run\test_best.json" --samples-out "$V3Run\test_best.samples.jsonl"
}

Write-Host 'done' -ForegroundColor Green
