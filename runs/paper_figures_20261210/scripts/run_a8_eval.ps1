# A8: fixed-weight PRAF on the unified-degraded reference sources (L=5).
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$root = 'paper_out/A8'
New-Item -ItemType Directory -Force -Path $root | Out-Null

foreach ($cond in 'noise30','noise20','drop30') {
    $out = "$root/praf_$cond.json"
    if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; continue }
    $argv = @(
        'runs/paper_figures_20261210/scripts/evaluate_a1_flow_swap.py',
        '--mode','analog',
        '--scope','all',
        '--cache-pattern',"a8_${cond}_{rate}.npy",
        '--cache',"$root/cache",
        '--gop','5','--rates','100,200,300,400,500','--batch-size','4',
        '--baseline-samples','runs/paper_figures_20261210/A2/dumps/praf_l5.samples.jsonl',
        '--samples-out',"$root/praf_$cond.samples.jsonl",
        '--out',$out
    )
    Add-Content -Path "$root/commands.log" -Value ('praf_' + $cond + ' : python ' + ($argv -join ' '))
    Write-Host "=== A8 $cond ===" -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A8 $cond failed ($LASTEXITCODE)" }
}
Write-Host 'A8 evaluation done' -ForegroundColor Green
