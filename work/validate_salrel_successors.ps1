$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

$reference = 'work/candidates/SALREL-AGREE-54215/candidate-manifest.json'
$co = 'work/codetr-swint3x-896-e8-v1'
$continuation = 'work/codetr-swint3x-896-e12-resume-v1'
$deim = 'work/deimv2-l-small-person-relative896-e4-v1'
$salience = 'work/salience-convnextl-896-e4-v1'
$runs = @(
    @{ Name = 'Co8-DEIM2-Salience2'; Deim = "$deim/epoch2.native.val.json"; Salience = "$salience/epoch2.val.json" },
    @{ Name = 'Co8-DEIM1-Salience4'; Deim = "$deim/epoch1.native.val.json"; Salience = "$salience/epoch4.val.json" },
    @{ Name = 'Co8-DEIM4-Salience1'; Deim = "$deim/epoch4.native.val.json"; Salience = "$salience/epoch1.val.json" },
    @{ Name = 'Co8-DEIM4-Salience4'; Deim = "$deim/epoch4.native.val.json"; Salience = "$salience/epoch4.val.json" },
    @{ Name = 'Co12-DEIM1-Salience1'; Deim = "$deim/epoch1.native.val.json"; Salience = "$salience/epoch1.val.json";
       Query = "$continuation/epoch12-detr.val.json"; Roi = "$continuation/epoch12-two-stage.val.json" }
)
$dir = 'work/candidates/SALREL-AGREE-54215/successor-validation'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$deadline = (Get-Date).AddHours(9)
$completed = @{}

function Test-PredictionsReady([string] $Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try { $stream = [IO.File]::Open((Resolve-Path -LiteralPath $Path).Path, 'Open', 'Read', 'None') }
    catch [IO.IOException] { return $false }
    $stream.Dispose()
    return $true
}

while ($completed.Count -lt $runs.Count -and (Get-Date) -lt $deadline) {
    foreach ($run in $runs) {
        if ($completed.ContainsKey($run.Name)) { continue }
        $query = $run.Query ?? "$co/epoch8.val.json"
        $roi = $run.Roi ?? "$co/epoch8-roi.val.json"
        $report = "$dir/$($run.Name).json"
        if (Test-Path -LiteralPath $report) {
            $completed[$run.Name] = 'existing'
            continue
        }
        $pending = @($query, $roi, $run.Deim, $run.Salience) | Where-Object { -not (Test-PredictionsReady $_) }
        if ($pending) { continue }
        & './.venv/Scripts/python.exe' -u work/evaluate_codetr_agreement.py $query $roi --deim-native $run.Deim `
            --small-supplement $run.Salience --reference-manifest $reference --output $report *> "$dir/$($run.Name).log"
        $completed[$run.Name] = $LASTEXITCODE
        "$(Get-Date -Format s) $($run.Name) exit=$($completed[$run.Name])" |
            Add-Content -Encoding utf8 "$dir/queue.log"
    }
    if ($completed.Count -lt $runs.Count) { Start-Sleep -Seconds 30 }
}
if ($completed.Count -lt $runs.Count -or @($completed.Values | Where-Object { $_ -is [int] -and $_ -ne 0 })) {
    throw 'One or more successor comparisons were unavailable or failed'
}
