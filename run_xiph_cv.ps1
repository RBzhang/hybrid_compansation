# Run the full 8-fold Xiph cross-validation sequentially, logging each fold.
#
#   .\run_xiph_cv.ps1
#   .\run_xiph_cv.ps1 -Folds 0,1,2
#
# Each fold trains its own single-frame prior, rebuilds the caches from that prior,
# trains burstk6 on GOP=10 (evaluated at GOP=10 and GOP=5) and on GOP=5, then
# deletes the fold's caches.  Results land in runs/xiph_cv_fold*/ and are
# aggregated by summarize_xiph_cv.py afterwards.

param(
    [int[]]$Folds = @(0, 1, 2, 3, 4, 5, 6, 7),
    [int]$PriorSteps = 12000,
    [int]$BurstSteps = 12000,
    [int]$SsimSteps = 16000,
    [string]$Python = 'C:\Users\ZY\.conda\envs\kun\python.exe'
)

$ErrorActionPreference = 'Stop'
$log = 'runs/xiph_cv.log'
"started $(Get-Date -Format o)" | Out-File -FilePath $log -Append -Encoding utf8

foreach ($fold in $Folds) {
    "[$(Get-Date -Format o)] fold $fold start" | Out-File -FilePath $log -Append -Encoding utf8
    & pwsh -NoProfile -File "$PSScriptRoot\run_xiph_fold.ps1" -Fold $fold -PriorSteps $PriorSteps `
        -BurstSteps $BurstSteps -SsimSteps $SsimSteps -Python $Python *>> $log
    if ($LASTEXITCODE -ne 0) {
        "[$(Get-Date -Format o)] fold $fold FAILED exit=$LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
        throw "fold $fold failed"
    }
    "[$(Get-Date -Format o)] fold $fold done" | Out-File -FilePath $log -Append -Encoding utf8
}

"[$(Get-Date -Format o)] all folds done" | Out-File -FilePath $log -Append -Encoding utf8
