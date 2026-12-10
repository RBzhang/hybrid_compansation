# Revision round GPU evaluations: A1-R (4 variants), A6-R (3), A8-R (6).
# Resumable: an existing output JSON is skipped.
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$results = 'rev_work/results'
$logs = 'rev_work/logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Run-A1R([string]$variant) {
    $out = "$results/A1R/praf_$variant.json"
    if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; return }
    $argv = @(
        'runs/paper_figures_revision_20261210/scripts/eval_a1r.py',
        '--variant', $variant,
        '--cache', 'rev_work/cache/a1r/cache',
        '--samples-out', "$results/A1R/praf_$variant.samples.jsonl",
        '--out', $out
    )
    Add-Content -Path "$logs/a1r_evals.log" -Value ("A1R " + $variant + " : python " + ($argv -join ' '))
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A1R $variant failed ($LASTEXITCODE)" }
}

function Run-A6([string]$variant) {
    $out = "$results/A6R/praf_$variant.json"
    if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; return }
    $argv = @(
        'runs/paper_figures_revision_20261210/scripts/eval_l5_variants.py',
        '--task', 'a6', '--variant', $variant,
        '--cache', 'rev_work/cache/a6/cache',
        '--samples-out', "$results/A6R/praf_$variant.samples.jsonl",
        '--out', $out
    )
    Add-Content -Path "$logs/a6r_evals.log" -Value ("A6R " + $variant + " : python " + ($argv -join ' '))
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A6R $variant failed ($LASTEXITCODE)" }
}

function Run-A8([string]$cond, [string]$flow) {
    $variant = "a8_${cond}_${flow}"
    $out = "$results/A8R/praf_$variant.json"
    if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; return }
    $argv = @(
        'runs/paper_figures_revision_20261210/scripts/eval_l5_variants.py',
        '--task', 'a8', '--variant', $variant,
        '--cache', 'rev_work/cache/a8/cache',
        '--samples-out', "$results/A8R/praf_$variant.samples.jsonl",
        '--out', $out
    )
    Add-Content -Path "$logs/a8r_evals.log" -Value ("A8R " + $variant + " : python " + ($argv -join ' '))
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "A8R $variant failed ($LASTEXITCODE)" }
}

foreach ($variant in 'raw_independent','raw_digital_derived','raw_all','gt_all') { Run-A1R $variant }
foreach ($variant in 'a6_independent','a6_all_digital','a6_all_analog_raw') { Run-A6 $variant }
foreach ($cond in 'noise30','noise20','drop30') {
    foreach ($flow in 'clean_flow','deg_flow') { Run-A8 $cond $flow }
}
Write-Host 'revision evaluations done' -ForegroundColor Green
