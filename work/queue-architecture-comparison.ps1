param(
    [Parameter(Mandatory)]
    [int[]]$RunningTrainingIds,
    [switch]$FasterRcnnFallback
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$python = Join-Path (Get-Location).Path '.venv/Scripts/python.exe'
$jobs = @($RunningTrainingIds | ForEach-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
Write-Output "$(Get-Date -Format s) Waiting for an existing training process to finish."
while ($jobs.Count -ge 2 -and -not ($jobs | Where-Object HasExited)) {
    Start-Sleep -Seconds 15
}

$fasterRun = 'rgbdt-faster-rcnn-768-pilot'
if ($FasterRcnnFallback -and -not (Test-Path -LiteralPath "work/runs/$fasterRun/weights/best.pt")) {
    Write-Output "$(Get-Date -Format s) Starting local $fasterRun."
    & $python -u train_faster_rcnn.py --name $fasterRun --epochs 20 --imgsz 768 --batch 2 `
        --workers 0 --gpu-memory-fraction 0.34 > work/train-faster-rcnn-768.log 2>&1
    $fasterExit = $LASTEXITCODE
    if ($fasterExit -ne 0 -and (Select-String -LiteralPath work/train-faster-rcnn-768.log -Pattern 'CUDA out of memory' -Quiet)) {
        $fasterRun += '-batch1'
        Write-Output "$(Get-Date -Format s) Retrying $fasterRun with one image per batch."
        & $python -u train_faster_rcnn.py --name $fasterRun --epochs 20 --imgsz 768 --batch 1 `
            --workers 0 --gpu-memory-fraction 0.34 > work/train-faster-rcnn-768-batch1.log 2>&1
        $fasterExit = $LASTEXITCODE
    }
    Write-Output "$(Get-Date -Format s) Faster R-CNN training exit code $fasterExit."
}

$yolo12Run = 'rgbdt-yolo12s-768-pilot'
$yolo12Weights = "work/runs/$yolo12Run/weights/best.pt"
$yolo12Results = "work/runs/$yolo12Run/results.csv"
$completed = (Test-Path -LiteralPath $yolo12Weights) -and (Test-Path -LiteralPath $yolo12Results) -and
    ((Import-Csv -LiteralPath $yolo12Results | Select-Object -Last 1).epoch -eq '20')
if ($completed) {
    Write-Output "$(Get-Date -Format s) Reusing the completed $yolo12Run checkpoint."
} else {
    Write-Output "$(Get-Date -Format s) Starting $yolo12Run."
    $trainArgs = @('train_yolo26.py', '--architecture', 'yolo12', '--scale', 's', '--epochs', '20',
        '--imgsz', '768', '--cache', 'none', '--data-yaml', 'work/splits/data.yaml', '--gpu-memory-fraction', '0.28')
    & $python -u @trainArgs --name $yolo12Run --batch 2 > work/train-yolo12s-768.log 2>&1
    $yolo12Exit = $LASTEXITCODE
    if ($yolo12Exit -ne 0 -and (Select-String -LiteralPath work/train-yolo12s-768.log -Pattern 'CUDA out of memory' -Quiet)) {
        $yolo12Run += '-batch1'
        Write-Output "$(Get-Date -Format s) Retrying $yolo12Run after CUDA ran out of memory."
        & $python -u @trainArgs --name $yolo12Run --batch 1 > work/train-yolo12s-768-batch1.log 2>&1
        $yolo12Exit = $LASTEXITCODE
    }
    Write-Output "$(Get-Date -Format s) YOLO12 training exit code $yolo12Exit."
}

foreach ($job in $jobs) {
    $job.WaitForExit()
}

$modelRuns = @('rgbdt-s-960-v1', 'rgbdt-yolo26s-960-v1', 'rgbdt-yolov8s-p2-768-pilot', $yolo12Run, $fasterRun)
$metric = 'metrics/mAP50-95(B)'
$scores = foreach ($name in $modelRuns) {
    $dir = Join-Path 'work/runs' $name
    $csv = Join-Path $dir 'results.csv'
    $rows = @(if (Test-Path -LiteralPath $csv) { Import-Csv -LiteralPath $csv })
    $best = $rows | Sort-Object { [double]$_.$metric } -Descending | Select-Object -First 1
    [pscustomobject]@{
        Model = $name
        Epochs = $rows.Count
        BestEpoch = $best.epoch
        Validation_mAP50_95 = $best.$metric
    }
}
$scores = @($scores | Sort-Object { [double]$_.Validation_mAP50_95 } -Descending)
$scores | Export-Csv -LiteralPath 'work/architecture-comparison.csv' -NoTypeInformation -Encoding UTF8
$scores | Format-Table -AutoSize

$checkpoints = @($scores | Where-Object Model -NE $fasterRun | ForEach-Object { Join-Path "work/runs/$($_.Model)" 'weights/best.pt' } |
    Where-Object { Test-Path -LiteralPath $_ })
if ($checkpoints.Count -ge 2) {
    Write-Output "$(Get-Date -Format s) Comparing all checkpoints on the same 400 validation images at 960 px, with at most 100 boxes per image."
    $fasterWeights = "work/runs/$fasterRun/weights/best.pt"
    $extraWeights = @(if (Test-Path -LiteralPath $fasterWeights) { '--faster-rcnn'; $fasterWeights })
    & $python -u ensemble.py val @checkpoints @extraWeights --imgsz 960 --device 0 --top-two > work/architecture-final-validation.log 2>&1
    Write-Output "$(Get-Date -Format s) Validation exit code $LASTEXITCODE. See work/architecture-final-validation.log."
}
