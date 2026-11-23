param(
    [Parameter(Mandatory)] [int] $Epoch
)

$ErrorActionPreference = 'Stop'
if ($Epoch -lt 1 -or $Epoch -gt 8) { throw 'Choose a completed epoch from 1 through 8.' }
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

$experiment = 'work/codetr-swint3x-896-e8-v1'
$config = "$experiment/config.py"
$checkpoint = "$experiment/run/epoch_$Epoch.pth"
$raw = "$experiment/epoch$Epoch.val.pkl"
$predictions = "$experiment/epoch$Epoch.val.json"
$report = "$experiment/epoch$Epoch.fusion.json"

if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) { throw "Missing $checkpoint" }
foreach ($output in @($raw, $predictions, $report)) {
    if (Test-Path -LiteralPath $output) { throw "Existing output at $output" }
}

$coPython = './.venv-codetr/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path -LiteralPath 'work/external/Co-DETR').Path
& $coPython -u work/external/Co-DETR/tools/test.py $config $checkpoint --out $raw --eval bbox
if ($LASTEXITCODE -ne 0) { throw 'Co-DETR inference failed.' }

& $coPython -u work/export_codetr_predictions.py $config $raw $predictions
if ($LASTEXITCODE -ne 0) { throw 'Validation prediction export failed.' }

& './.venv/Scripts/python.exe' -u work/evaluate_codetr_candidate.py $predictions --checkpoint $checkpoint --output $report
if ($LASTEXITCODE -ne 0) { throw 'Fusion validation failed.' }
