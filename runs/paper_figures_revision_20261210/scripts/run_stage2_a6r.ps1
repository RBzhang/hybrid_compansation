# Stage 2: A6-R GT-free reference variants (3 evaluations at L=5).
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$results = 'rev_work/results/A6R'
New-Item -ItemType Directory -Force -Path $results | Out-Null
foreach ($variant in 'a6_independent','a6_all_digital','a6_all_analog_raw') {
    $out = "$results/praf_$variant.json"
    if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; continue }
    $argv = @(
        'runs/paper_figures_revision_20261210/scripts/eval_l5_variants.py',
        '--task', 'a6', '--variant', $variant,
        '--cache', 'rev_work/cache/a6/cache',
        '--samples-out', "$results/praf_$variant.samples.jsonl",
        '--out', $out
    )
    Add-Content -Path 'rev_work/logs/a6r_evals.log' -Value ("A6R " + $variant + " : python " + ($argv -join ' '))
    Write-Host "=== A6R $variant ===" -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A6R $variant failed ($LASTEXITCODE)" }
}
Write-Host 'A6-R evaluations done' -ForegroundColor Green
