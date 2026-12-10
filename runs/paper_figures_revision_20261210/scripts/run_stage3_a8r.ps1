# Stage 3: A8-R source-consistent degradation (3 conditions x 2 flow paths).
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$results = 'rev_work/results/A8R'
New-Item -ItemType Directory -Force -Path $results | Out-Null
foreach ($cond in 'noise30','noise20','drop30') {
    foreach ($flow in 'clean_flow','deg_flow') {
        $variant = "a8_${cond}_${flow}"
        $out = "$results/praf_$variant.json"
        if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; continue }
        $argv = @(
            'runs/paper_figures_revision_20261210/scripts/eval_l5_variants.py',
            '--task', 'a8', '--variant', $variant,
            '--cache', 'rev_work/cache/a8/cache',
            '--samples-out', "$results/praf_$variant.samples.jsonl",
            '--out', $out
        )
        Add-Content -Path 'rev_work/logs/a8r_evals.log' -Value ("A8R " + $variant + " : python " + ($argv -join ' '))
        Write-Host "=== A8R $variant ===" -ForegroundColor Cyan
        & $py @argv
        if ($LASTEXITCODE -ne 0) { throw "A8R $variant failed ($LASTEXITCODE)" }
    }
}
Write-Host 'A8-R evaluations done' -ForegroundColor Green
