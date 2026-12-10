# Stage 1: A1-R fixed-weight swaps (4 variants).
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$results = 'rev_work/results/A1R'
New-Item -ItemType Directory -Force -Path $results | Out-Null
foreach ($variant in 'raw_independent','raw_digital_derived','raw_all','gt_all') {
    $out = "$results/praf_$variant.json"
    if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; continue }
    $argv = @(
        'runs/paper_figures_revision_20261210/scripts/eval_a1r.py',
        '--variant', $variant,
        '--cache', 'rev_work/cache/a1r/cache',
        '--samples-out', "$results/praf_$variant.samples.jsonl",
        '--out', $out
    )
    Add-Content -Path 'rev_work/logs/a1r_evals.log' -Value ("A1R " + $variant + " : python " + ($argv -join ' '))
    Write-Host "=== A1R $variant ===" -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A1R $variant failed ($LASTEXITCODE)" }
}
Write-Host 'A1-R evaluations done' -ForegroundColor Green
