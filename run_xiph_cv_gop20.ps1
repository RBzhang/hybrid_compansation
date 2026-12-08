# Run the GOP=20 round of the 8-fold Xiph CV sequentially.
#
#   .\run_xiph_cv_gop20.ps1
#   .\run_xiph_cv_gop20.ps1 -Folds 0,1

param(
    [int[]]$Folds = @(0, 1, 2, 3, 4, 5, 6, 7),
    [int]$BurstSteps = 12000,
    [int]$SsimSteps = 16000,
    [string]$Python = 'C:\Users\ZY\.conda\envs\kun\python.exe'
)

$ErrorActionPreference = 'Stop'
$log = 'runs/xiph_cv_gop20.log'
"started $(Get-Date -Format o)" | Out-File -FilePath $log -Append -Encoding utf8

foreach ($fold in $Folds) {
    "[$(Get-Date -Format o)] gop20 fold $fold start" | Out-File -FilePath $log -Append -Encoding utf8
    & pwsh -NoProfile -File "$PSScriptRoot\run_xiph_fold_gop20.ps1" -Fold $fold `
        -BurstSteps $BurstSteps -SsimSteps $SsimSteps -Python $Python *>> $log
    if ($LASTEXITCODE -ne 0) {
        "[$(Get-Date -Format o)] gop20 fold $fold FAILED exit=$LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
        throw "gop20 fold $fold failed"
    }
    "[$(Get-Date -Format o)] gop20 fold $fold done" | Out-File -FilePath $log -Append -Encoding utf8
}

"[$(Get-Date -Format o)] all gop20 folds done" | Out-File -FilePath $log -Append -Encoding utf8
