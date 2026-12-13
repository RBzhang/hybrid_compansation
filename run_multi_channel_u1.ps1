# U1 (ten-condition unified model) cache pipeline: teacher-only priors, then the
# L=10 pre-aligned references for all ten conditions, then L=5/20 Key caches for the
# five new attenuations (the density comparison with A1 lives there).
#
# The historical five rates get their own U1 priors here: §4 forbids reusing the
# shipped data/analog_restored (that prior belongs to the R0 SFP), so --allow-orig
# writes a distinct root and the builder refuses to touch data/analog_*.
#
# Example:
#   .\run_multi_channel_u1.ps1 -Sfp runs\attenuation_300ksps_20261213\u1_sfp_24k\best.pt
param(
    [Parameter(Mandatory = $true)][string]$Sfp,
    [string]$Conditions = "orig_r100,orig_r200,orig_r300,orig_r400,orig_r500,att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090",
    [string]$AttConditions = "att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090",
    [int]$BatchSize = 8,
    [int]$CpuWorkers = 6,
    [string]$RestoredRoot = "data\multi_channel_restored_u1",
    [string]$WarpedRoot = "data\multi_channel_warped_u1"
)

$ErrorActionPreference = "Stop"
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'

Write-Host "== U1 teacher cache (ten conditions, teacher-only) =="
& $py build_multi_channel_restored_cache.py `
    --checkpoint $Sfp --arch nafnet --base 32 --gop 10 --allow-orig `
    --conditions $Conditions --cache-root data\multi_channel_cache --analog-cache-root data\analog_cache --out $RestoredRoot `
    --batch-size $BatchSize --verify-frames 20
if ($LASTEXITCODE -ne 0) { throw "U1 teacher cache failed" }

Write-Host "== U1 warped cache at L=10 (ten conditions) =="
& $py build_multi_channel_warped_cache.py `
    --cache-root data\multi_channel_cache --restored-root $RestoredRoot --out $WarpedRoot `
    --conditions $Conditions --gops 10 "--offsets=-3,-2,-1,1,2,3" --workers $CpuWorkers --allow-orig
if ($LASTEXITCODE -ne 0) { throw "U1 warped cache failed" }

Write-Host "== U1 Key caches at L=5/20 for the five new attenuations =="
& $py build_multi_channel_warped_cache.py `
    --cache-root data\multi_channel_cache --restored-root $RestoredRoot --out $WarpedRoot `
    --conditions $AttConditions --gops 5,20 "--offsets=-3,-2,-1,1,2,3" --workers $CpuWorkers --keys-only
if ($LASTEXITCODE -ne 0) { throw "U1 L=5/20 Key caches failed" }

Write-Host "== U1 caches ready: $RestoredRoot / $WarpedRoot =="

