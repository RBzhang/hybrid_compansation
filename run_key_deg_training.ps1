# Key-degradation-aware training: 48k base run + 4k SSIM fine-tune (GOP=10, base64).
# Mirrors runs/analog_burstk6_base64_48k_v1 + _ssim_v1 exactly, with the only
# change being --key-degrade (Keys corrupted on the fly during training).
# Resumable: if best.pt / last.pt already exist they are picked up.

$ErrorActionPreference = 'Stop'
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
$common = @(
    '--arch','burstk',
    '--cache-root','data/analog_cache',
    '--restored-root','data/analog_restored',
    '--warped-root','data/analog_warped',
    '--gop','10',
    '--batch-size','3',
    '--crop-size','160',
    '--base','64',
    '--neighbors=-3,-2,-1,1,2,3',
    '--hf-weight','0.1',
    '--fft-weight','0.05',
    '--key-degrade'
)

$baseDir = 'runs/analog_burstk6_base64_48k_deg_v1'
$ssimDir = 'runs/analog_burstk6_base64_48k_deg_ssim_v1'
$baseArgs = $common + @(
    '--steps','48000', '--lr','2e-4', '--ssim-weight','0',
    '--ema-decay','0.999', '--ema-start','1000',
    '--eval-every','6000', '--val-batches','200', '--val-crop-size','128',
    '--val-batch-size','3', '--val-key-degrade', '--val-key-psnr','30',
    '--out',$baseDir
)

Write-Host "[1/2] base 48k -> $baseDir" -ForegroundColor Cyan
& $py train_analog.py @baseArgs
if ($LASTEXITCODE -ne 0) { throw "base run failed with exit code $LASTEXITCODE" }

Write-Host "[2/2] SSIM 4k fine-tune -> $ssimDir" -ForegroundColor Cyan
$ssimArgs = $common + @(
    '--steps','52000', '--lr','5e-5', '--ssim-weight','0.3',
    '--ema-decay','0.999', '--ema-start','48000',
    '--eval-every','5000', '--val-batches','200', '--val-crop-size','128',
    '--val-batch-size','3', '--val-key-degrade', '--val-key-psnr', '30',
    '--resume',"$baseDir/best_ema.pt", '--out',$ssimDir
)
& $py train_analog.py @ssimArgs
if ($LASTEXITCODE -ne 0) { throw "SSIM fine-tune failed with exit code $LASTEXITCODE" }

Write-Host "done" -ForegroundColor Green
