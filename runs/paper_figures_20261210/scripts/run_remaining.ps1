# Remaining GPU work after A1: A6 (all-analog references), A2 qualitative, A7 profiling.
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$root = 'paper_out/20261210'

# --- A6: fixed-weight PRAF with no GT-derived reference pixels ------------
if (-not (Test-Path "$root/A6/praf_analog_all.json")) {
    $argv = @(
        'runs/paper_figures_20261210/scripts/evaluate_a1_flow_swap.py',
        '--mode','analog','--scope','all',
        '--cache',"$root/A6/cache",
        '--gop','5','--rates','100,200,300,400,500','--batch-size','4',
        '--baseline-samples',"$root/A2/dumps/praf_l5.samples.jsonl",
        '--samples-out',"$root/A6/praf_analog_all.samples.jsonl",
        '--out',"$root/A6/praf_analog_all.json"
    )
    Add-Content -Path "$root/A6/commands.log" -Value ('praf_analog_all : python ' + ($argv -join ' '))
    Write-Host '=== A6 ==' -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A6 failed ($LASTEXITCODE)" }
} else { Write-Host 'reuse A6' -ForegroundColor DarkGray }

# --- A2 qualitative panels ------------------------------------------------
if (-not (Test-Path "$root/A2/qualitative.json")) {
    $argv = @(
        'runs/paper_figures_20261210/scripts/a2_qualitative.py',
        '--dumps',"$root/A2/dumps",'--out',"$root/A2"
    )
    Add-Content -Path "$root/A2/commands.log" -Value ('qualitative : python ' + ($argv -join ' '))
    Write-Host '=== A2 qualitative ==' -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "qualitative failed ($LASTEXITCODE)" }
} else { Write-Host 'reuse qualitative' -ForegroundColor DarkGray }

# --- A7 profiling ---------------------------------------------------------
New-Item -ItemType Directory -Force -Path "$root/A7" | Out-Null
if (-not (Test-Path "$root/A7/profile.json")) {
    $argv = @('runs/paper_figures_20261210/scripts/a7_profile.py','--out',"$root/A7")
    Add-Content -Path "$root/A7/commands.log" -Value ('profile : python ' + ($argv -join ' '))
    Write-Host '=== A7 ==' -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A7 failed ($LASTEXITCODE)" }
} else { Write-Host 'reuse A7' -ForegroundColor DarkGray }

Write-Host 'remaining GPU work done' -ForegroundColor Green
