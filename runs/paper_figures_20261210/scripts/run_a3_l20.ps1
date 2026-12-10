# A3: PRAF at L=20 (fixed weights), per-frame dump for the common-target comparison.
# The L=5 dump comes from A2, the L=10 dump is the original test_best_ema dump.
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$root = 'paper_out/20261210/A3'
New-Item -ItemType Directory -Force -Path "$root/dumps" | Out-Null
$cmd = @(
    'evaluate_analog.py',
    '--arch','burstk','--base','64',
    '--neighbors=-3,-2,-1,1,2,3',
    '--gop','20','--split','test','--rates','100,200,300,400,500',
    '--cache-root','data/analog_cache',
    '--restored-root','data/analog_restored',
    '--warped-root','data/analog_warped',
    '--checkpoint','runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt',
    '--batch-size','4',
    '--samples-out',"$root/dumps/praf_l20.samples.jsonl",
    '--out',"$root/dumps/praf_l20.json"
)
Add-Content -Path "$root/commands.log" -Value ('praf_l20 : python ' + ($cmd -join ' '))
& $py @cmd
if ($LASTEXITCODE -ne 0) { throw "L20 eval failed ($LASTEXITCODE)" }
Write-Host 'A3 L20 done' -ForegroundColor Green
