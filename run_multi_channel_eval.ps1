# Evaluate one trained pair (SFP + PRAF) on the multi-channel protocol and build the
# tables/figures for it.  Every step writes an auditable artifact under
# runs/attenuation_300ksps_20261213/metrics and never overwrites another tag's output.
#
# Example:
#   .\run_multi_channel_eval.ps1 -Tag a1 `
#     -Sfp runs\attenuation_300ksps_20261213\a1_sfp\best_ema.pt `
#     -Praf runs\attenuation_300ksps_20261213\a1_praf\best_ema.pt `
#     -Gops 5,10,20 -Conditions att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Sfp,
    [Parameter(Mandatory = $false)][string]$Praf = "",
    [int[]]$Gops = @(10),
    [string]$Conditions = "att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090",
    [string]$Splits = "test",
    [int]$SfpBase = 32,
    [int]$PrafBase = 64,
    [string]$RestoredRoot = "data\multi_channel_restored",
    [string]$WarpedRoot = "data\multi_channel_warped",
    [string]$CacheRoot = "data\multi_channel_cache",
    [string]$Root = "runs\attenuation_300ksps_20261213",
    [switch]$SkipAllFrames,
    [switch]$SkipSystems,
    [switch]$SkipPaired
)

$ErrorActionPreference = "Stop"
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$metrics = Join-Path $Root "metrics"
New-Item -ItemType Directory -Force -Path $metrics | Out-Null

$methods = if ($Praf) { "raw,sfp,praf" } else { "raw,sfp" }
$reportRuns = @()
$reportPaired = @()
$reportSystems = @()

foreach ($split in $Splits.Split(",")) {
    foreach ($gop in $Gops) {
        $base = "${Tag}_${split}_l${gop}"
        $evalArgs = @(
            "evaluate_multi_channel.py",
            "--split", $split,
            "--gop", "$gop",
            "--conditions", $Conditions,
            "--methods", $methods,
            "--sfp-checkpoint", $Sfp,
            "--sfp-base", "$SfpBase",
            "--samples-out", "$metrics\$base.csv.gz",
            "--out", "$metrics\$base.json"
        )
        if ($Praf) {
            $evalArgs += @(
                "--praf-checkpoint", $Praf, "--praf-base", "$PrafBase",
                "--restored-root", $RestoredRoot, "--warped-root", $WarpedRoot,
                "--cache-root", $CacheRoot
            )
        }
        Write-Host "== eval $base =="
        & $py @evalArgs
        $reportRuns += [ordered]@{
            tag   = $Tag
            split = $split
            gop   = $gop
            family = "main"
            samples = "$metrics\$base.csv.gz"
        }
        if ($Praf -and -not $SkipPaired) {
            Write-Host "== paired $base (praf vs sfp) =="
            & $py paired_multi_channel.py --samples "$metrics\$base.csv.gz" `
                --method-a praf --method-b sfp --gop $gop `
                --out "$metrics\${base}_paired_praf_vs_sfp.json"
            & $py paired_multi_channel.py --samples "$metrics\$base.csv.gz" `
                --method-a praf --method-b sfp --gop $gop --exclude-retransmitted `
                --out "$metrics\${base}_paired_praf_vs_sfp_excl_retrans.json"
            & $py paired_multi_channel.py --samples "$metrics\$base.csv.gz" `
                --method-a praf --method-b raw --gop $gop `
                --out "$metrics\${base}_paired_praf_vs_raw.json"
            $reportPaired += [ordered]@{
                tag = $Tag; split = $split; gop = $gop; family = "main"
                method_a = "praf"; method_b = "sfp"; samples = "$metrics\$base.csv.gz"
            }
        }
    }
}

if (-not $SkipAllFrames) {
    Write-Host "== eval all 100 frames (raw + sfp) =="
    & $py evaluate_multi_channel.py --split test --gop $Gops[0] `
        --conditions $Conditions --methods raw,sfp --include-keys `
        --sfp-checkpoint $Sfp --sfp-base $SfpBase --batch-size 4 `
        --samples-out "$metrics\${Tag}_test_allframes.csv.gz" `
        --out "$metrics\${Tag}_test_allframes.json"

    if ($Praf -and -not $SkipSystems) {
        foreach ($gop in $Gops) {
            Write-Host "== full-video systems L=$gop =="
            & $py build_multi_channel_systems.py `
                --all-frames "$metrics\${Tag}_test_allframes.json" `
                --all-frames-samples "$metrics\${Tag}_test_allframes.csv.gz" `
                --praf-dump "$metrics\${Tag}_test_l$gop.csv.gz" --gop $gop `
                --out "$metrics\${Tag}_full_video_l$gop.json" `
                --csv-out "$metrics\${Tag}_full_video_l$gop.csv"
            $reportSystems += "$metrics\${Tag}_full_video_l$gop.json"
        }
    }
}

$manifest = [ordered]@{
    tag        = $Tag
    generated  = (Get-Date -Format o)
    sfp        = $Sfp
    praf       = $Praf
    gops       = $Gops
    conditions = $Conditions
    runs       = $reportRuns
    paired     = $reportPaired
    systems    = $reportSystems
}
$manifestPath = "$metrics\report_manifest_$Tag.json"
$manifest | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 $manifestPath
Write-Host "wrote $manifestPath"

