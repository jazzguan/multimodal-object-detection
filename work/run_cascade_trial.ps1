$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

$experiment = 'work/cascade-convnext-t-896-v1'
$config = "$experiment/config.py"
$probe = Get-Content -Raw -LiteralPath "$experiment/preflight-cpu.json" | ConvertFrom-Json
if ($probe.status -ne 'passed') { throw 'The Cascade CPU preflight must pass' }
if (Test-Path -LiteralPath "$experiment/run") { throw 'Cascade training already has a run directory' }

$deadline = (Get-Date).AddHours(9)
$queue = "$experiment/queue.log"
$existing = 'work/codetr-swint3x-896-e12-resume-v1/train.log'
"$(Get-Date -Format s) Waiting for the scheduled Co-DETR training to finish and for the GPU to clear." |
    Set-Content -Encoding utf8 $queue
$ready = $false
while ((Get-Date) -lt $deadline) {
    $oldRunDone = Select-String -LiteralPath $existing -SimpleMatch 'Co-DETR resume exit=' -Quiet
    $gpu = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
    $status = $LASTEXITCODE
    if ($oldRunDone -and $status -eq 0 -and [int]@($gpu)[0] -lt 1800) {
        $ready = $true
        break
    }
    Start-Sleep -Seconds 20
}
if (-not $ready) { throw 'GPU did not clear before the Cascade queue deadline' }

$env:PYTHONPATH = (@('work/external/cascade-deps', 'work/external/Co-DETR', 'work') |
    ForEach-Object { (Resolve-Path -LiteralPath $_).Path }) -join [IO.Path]::PathSeparator
$env:PYTHONIOENCODING = 'utf-8'
$python = './.venv-codetr/Scripts/python.exe'
"$(Get-Date -Format s) CUDA preflight starting." | Add-Content -Encoding utf8 $queue
& $python -u work/preflight_codetr.py --config $config *> "$experiment/preflight-cuda.log"
if ($LASTEXITCODE -ne 0) { throw 'Cascade CUDA preflight failed' }
& $python -u work/run_codetr_training.py $config *> "$experiment/train.log"
if ($LASTEXITCODE -ne 0) { throw 'Cascade training failed' }

$checkpoint = "$experiment/run/epoch_4.pth"
$raw = "$experiment/epoch4.val.pkl"
$prediction = "$experiment/epoch4.val.json"
& $python -u work/external/Co-DETR/tools/test.py $config $checkpoint --out $raw --eval bbox *> "$experiment/epoch4-fusion.log"
if ($LASTEXITCODE -ne 0) { throw 'Cascade checkpoint inference failed' }
& $python -u work/export_codetr_predictions.py $config $raw $prediction *>> "$experiment/epoch4-fusion.log"
if ($LASTEXITCODE -ne 0) { throw 'Cascade prediction export failed' }
& './.venv/Scripts/python.exe' -u work/evaluate_infrared_increment.py $prediction --source cascade --small-only `
    --reference work/candidates/SALREL-AGREE-54215 --output "$experiment/epoch4-small-increment.json" *>> "$experiment/epoch4-fusion.log"
if ($LASTEXITCODE -ne 0) { throw 'Cascade ensemble evaluation failed' }
"$(Get-Date -Format s) Cascade training and validation finished." | Add-Content -Encoding utf8 $queue
