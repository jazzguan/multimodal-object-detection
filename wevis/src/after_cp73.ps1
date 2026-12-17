param([Parameter(Mandatory)][int]$TrainerId)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
$folder = Join-Path $root 'wevis/build/cp22/cp73-wevis4b-f0'
$log = Join-Path $root 'wevis/build/cp22/cp73-f0.log'
Write-Output "Waiting for training process $TrainerId"
Wait-Process -Id $TrainerId -ErrorAction SilentlyContinue
if ((Get-Content -LiteralPath $log -Tail 1) -ne 'COMPLETE 2400' -or !(Test-Path -LiteralPath (Join-Path $folder 'e6.pt'))) {
    throw 'The sixth checkpoint did not complete. Check cp73-f0.err and resume training first.'
}
Write-Output 'Running held-out evaluation'
& (Join-Path $root '.venv/Scripts/python.exe') -X utf8 -u wevis/src/eval_cp73.py --epoch 6 --batch 3
if ($LASTEXITCODE -ne 0) { throw 'Check cp73-eval.err and resume evaluation.' }
Write-Output 'Validation complete'
