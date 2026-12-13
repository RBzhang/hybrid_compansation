# Build the A1 teacher-only prior cache and the pre-aligned reference cache with a
# per-condition pipeline: while the GPU runs the teacher for condition N+1, the CPU
# threads build the Farneback reference cache for condition N.
#
# Every stage is provenance-checked: the teacher cache refuses to publish a partial
# array, and the warped cache records the teacher summary (checkpoint hash,
# teacher_only=true) it was built from.
param(
    [Parameter(Mandatory = $true)][string]$SfpCheckpoint,
    [string[]]$Conditions = @(
        "att_r300_a000", "att_r300_a060", "att_r300_a070", "att_r300_a080", "att_r300_a090"
    ),
    [int[]]$Gops = @(10),
    [int]$CpuWorkers = 6,
    [int]$BatchSize = 8,
    [string]$RestoredRoot = "data\multi_channel_restored",
    [string]$WarpedRoot = "data\multi_channel_warped",
    [string]$CacheRoot = "data\multi_channel_cache"
)

$ErrorActionPreference = "Stop"
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$repo = (Get-Location).Path
$jobs = @()

foreach ($cond in $Conditions) {
    Write-Host "== teacher cache: $cond =="
    & $py build_multi_channel_restored_cache.py `
        --checkpoint $SfpCheckpoint --arch nafnet --base 32 `
        --conditions $cond --gop 10 --cache-root $CacheRoot --out $RestoredRoot `
        --batch-size $BatchSize --verify-frames 20
    if ($LASTEXITCODE -ne 0) { throw "teacher cache failed for $cond" }

    Write-Host "== launch warped cache (background): $cond =="
    $gopList = ($Gops -join ",")
    $jobs += Start-Job -Name "warped_$cond" -ScriptBlock {
        param($py, $repo, $cond, $gopList, $CpuWorkers, $CacheRoot, $RestoredRoot, $WarpedRoot)
        Set-Location $repo
        & $py build_multi_channel_warped_cache.py `
            --cache-root $CacheRoot --restored-root $RestoredRoot --out $WarpedRoot `
            --conditions $cond --gops $gopList --offsets=-3,-2,-1,1,2,3 --workers $CpuWorkers
        if ($LASTEXITCODE -ne 0) { throw "warped cache failed for $cond" }
    } -ArgumentList $py, $repo, $cond, $gopList, $CpuWorkers, $CacheRoot, $RestoredRoot, $WarpedRoot
}

Write-Host "== waiting for the warped cache jobs =="
$jobs | Wait-Job | ForEach-Object {
    Write-Host "-- $($_.Name) --"
    Receive-Job $_
    if ($_.State -ne "Completed") { throw "$($_.Name) did not complete: $($_.State)" }
}
$jobs | Remove-Job
Write-Host "== caches ready =="

