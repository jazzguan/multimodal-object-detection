param(
    [Parameter(Mandatory)] [ValidateRange(1, 4)] [int] $Epoch
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = (Resolve-Path -LiteralPath 'work/external/deimv2-deps').Path
$experiment = 'work/deimv2-l-infrared896-e4-v1'
$checkpoint = Join-Path "$experiment/run" ('checkpoint{0:D4}.pth' -f ($Epoch - 1))
$predictions = "$experiment/epoch$Epoch.native.val.json"
$report = "$experiment/epoch$Epoch.fusion.json"
if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) { throw "Missing $checkpoint" }
if (Test-Path -LiteralPath $report) { throw "Existing report at $report" }

$python = './.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $predictions)) {
    & $python -u work/export_deim_infrared.py --config "$experiment/config.yml" --checkpoint $checkpoint --output $predictions
    if ($LASTEXITCODE -ne 0) { throw 'Infrared inference failed' }
}
& $python -u work/evaluate_codetr_candidate.py $predictions --family infrared --checkpoint $checkpoint --output $report
if ($LASTEXITCODE -ne 0) { throw 'Infrared fusion validation failed' }

$official = 'work/candidates/COSWIN-E8-PROTECTED-53386/candidate-manifest.json'
if (Test-Path -LiteralPath $official) {
    $manifest = Get-Content -LiteralPath $official -Raw | ConvertFrom-Json
    if ($manifest.status -eq 'official_best_recorded') {
        & $python -u work/evaluate_infrared_increment.py $predictions --output "$experiment/epoch$Epoch.coswin-increment.json"
        if ($LASTEXITCODE -ne 0) { throw 'Infrared increment validation failed' }
    }
}
