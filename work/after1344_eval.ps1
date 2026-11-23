$ErrorActionPreference = "Continue"
$deadline = (Get-Date).AddMinutes(25)
while ((Get-Date) -lt $deadline) {
    $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like '*train_local.py*' }
    if (-not $p) { break }
    Start-Sleep -Seconds 45
}
Write-Output ("GPU_READY " + (Get-Date -Format "HH:mm:ss"))
Set-Location D:\NN
$env:PYTHONPATH = "D:\NN\baseline"
& "D:\NN\.venv\Scripts\python.exe" "D:\NN\work\auto_pipeline.py" --candidate "D:\NN\work\checkpoints\cloud-26m-1152-cont39-ep34-best.pt" --cand-imgsz 1152 --tag cloud26m-cont39-ep34 *>&1 | Tee-Object -FilePath "D:\NN\work\auto-cloud26m-cont39ep34.log"
Write-Output ("EVAL_DONE " + (Get-Date -Format "HH:mm:ss"))
