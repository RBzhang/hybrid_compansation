# Full remaining queue for the conditions we keep.
#
# Stage A: sequence-mismatch fine-tune for -50 / -60 / -70 (-40 is already done)
# Stage B: wireless push (SSIM extension to 20k, second seed, ensemble)
# Stage C: SSIM-heavy fine-tune for 0 / -10 / -20 / -50
#
# Every stage is resumable: it skips work whose output already exists.
#
#   .\run_queue_all.ps1

param(
    [string]$Python = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
)

$ErrorActionPreference = 'Stop'
$started = Get-Date
Write-Host "=== queue start $started"

Write-Host "=== [A] mismatch fine-tune -50/-60/-70"
& pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_v3_mismatch_finetune.ps1 -Conditions '-50dB,-60dB,-70dB' -Python $Python
if ($LASTEXITCODE -ne 0) { throw "stage A failed" }

Write-Host "=== [B] wireless push"
& pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_v3_wireless_push.ps1 -Python $Python
if ($LASTEXITCODE -ne 0) { throw "stage B failed" }

Write-Host "=== [C] SSIM-heavy 0/-10/-20/-50"
& pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_v3_ssim_heavy.ps1 -Python $Python
if ($LASTEXITCODE -ne 0) { throw "stage C failed" }

Write-Host "=== queue complete, elapsed $((Get-Date) - $started)"
