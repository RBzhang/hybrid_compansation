# A2 main-experiment inference at L=5 (GOP=5), fixed weights, per-frame dumps.
# Documented protocol: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md A2.
# Every command is echoed to A2/commands.log so manifest.json can record it verbatim.
#
# NOTE ON PATHS: this session's sandbox can only write into directories created
# after it started, so all artefacts go to paper_out/20261210 first and are copied
# to runs/paper_figures_20261210 by an approved final sync.

$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$root = 'paper_out/20261210'
$dumps = "$root/A2/dumps"
New-Item -ItemType Directory -Force -Path $dumps | Out-Null
$log = "$root/A2/commands.log"

function Invoke-Step([string]$name, [string[]]$argv) {
    $line = "$name : python " + ($argv -join ' ')
    Add-Content -Path $log -Value $line
    Write-Host "=== $name ===" -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
}

# PRAF = BurstK6 base64 / 52k EMA (the paper's main model)
Invoke-Step 'praf_l5' @(
    'evaluate_analog.py',
    '--arch','burstk','--base','64',
    '--neighbors=-3,-2,-1,1,2,3',
    '--gop','5','--split','test','--rates','100,200,300,400,500',
    '--cache-root','data/analog_cache',
    '--restored-root','data/analog_restored',
    '--warped-root','data/analog_warped',
    '--checkpoint','runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt',
    '--batch-size','4',
    '--samples-out',"$dumps/praf_l5.samples.jsonl",
    '--out',"$dumps/praf_l5.json"
)

# 12k single-frame prior (the pre-FFT teacher)
Invoke-Step 'prior12k_l5' @(
    'evaluate_analog.py',
    '--arch','nafnet','--base','32',
    '--gop','5','--split','test','--rates','100,200,300,400,500',
    '--cache-root','data/analog_cache',
    '--checkpoint','runs/analog_nafnet_v1/best.pt',
    '--batch-size','8',
    '--samples-out',"$dumps/prior12k_l5.samples.jsonl",
    '--out',"$dumps/prior12k_l5.json"
)

# 24k + spectral-loss single-frame prior (SFP)
Invoke-Step 'prior24k_l5' @(
    'evaluate_analog.py',
    '--arch','nafnet','--base','32',
    '--gop','5','--split','test','--rates','100,200,300,400,500',
    '--cache-root','data/analog_cache',
    '--checkpoint','runs/analog_nafnet_24k_fft_v1/best.pt',
    '--batch-size','8',
    '--samples-out',"$dumps/prior24k_l5.samples.jsonl",
    '--out',"$dumps/prior24k_l5.json"
)

Write-Host 'A2 inference done' -ForegroundColor Green
