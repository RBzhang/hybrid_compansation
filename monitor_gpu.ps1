param(
    [int]$Seconds = 60,
    [int]$IntervalSeconds = 1,
    [string]$Output = ".\gpu_monitor.csv"
)

$header = "timestamp,utilization_gpu,utilization_memory,memory_used_mib,power_w,temperature_c"
Set-Content -LiteralPath $Output -Value $header
$iterations = [math]::Ceiling($Seconds / $IntervalSeconds)
for ($i = 0; $i -lt $iterations; $i++) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $values = nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits
    $values = $values -replace ", ", ","
    Add-Content -LiteralPath $Output -Value "$timestamp,$values"
    Start-Sleep -Seconds $IntervalSeconds
}
