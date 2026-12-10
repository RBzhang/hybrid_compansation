# A1 final stage: PRAF with only the reference-flow source swapped (fixed weights).
# Runs are resumable: an existing output JSON is skipped.
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$root = 'paper_out/20261210/A1'
$dumps = "$root/dumps"
New-Item -ItemType Directory -Force -Path $dumps | Out-Null

$variants = @(
    @{ Mode = 'raw'; Scope = 'all' },
    @{ Mode = 'raw'; Scope = 'keys' },
    @{ Mode = 'gt';  Scope = 'all' },
    @{ Mode = 'gt';  Scope = 'keys' }
)

foreach ($variant in $variants) {
    $mode = $variant.Mode
    $scope = $variant.Scope
    $out = "$root/praf_${mode}_${scope}.json"
    if (Test-Path $out) { Write-Host "reuse $out" -ForegroundColor DarkGray; continue }
    $argv = @(
        'runs/paper_figures_20261210/scripts/evaluate_a1_flow_swap.py',
        '--mode', $mode, '--scope', $scope,
        '--cache', "$root/cache",
        '--cache-root', 'data/analog_cache',
        '--restored-root', 'data/analog_restored',
        '--warped-root', 'data/analog_warped',
        '--checkpoint', 'runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt',
        '--base', '64', '--neighbors=-3,-2,-1,1,2,3', '--gop', '10',
        '--rates', '100,200,300,400,500', '--batch-size', '4',
        '--baseline-samples', 'runs/analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl',
        '--samples-out', "$dumps/praf_${mode}_${scope}.samples.jsonl",
        '--out', $out
    )
    Add-Content -Path "$root/commands.log" -Value ('praf_' + $mode + '_' + $scope + ' : python ' + ($argv -join ' '))
    Write-Host "=== $mode / $scope ===" -ForegroundColor Cyan
    & $py @argv
    if ($LASTEXITCODE -ne 0) { throw "swap $mode/$scope failed ($LASTEXITCODE)" }
}
Write-Host 'A1 swaps done' -ForegroundColor Green
