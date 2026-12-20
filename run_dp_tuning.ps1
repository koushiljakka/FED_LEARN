param(
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$OutputRoot = $ProjectRoot,
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
if (-not (Test-Path -LiteralPath $OutputRoot)) {
    New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
}
$OutputRoot = (Resolve-Path -LiteralPath $OutputRoot).Path
$python = Join-Path $ProjectRoot 'fl-env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Python environment not found at $python" }

& $python -u (Join-Path $ProjectRoot 'tune_dp.py') `
    --project-root $ProjectRoot `
    --data-dir (Join-Path $OutputRoot 'data/processed_grouped') `
    --baseline-results (Join-Path $OutputRoot 'results_dp/grouped') `
    --out-dir (Join-Path $OutputRoot 'results_dp/tuning_epsilon_8') `
    --seed $Seed
if ($LASTEXITCODE -ne 0) { throw 'DP validation tuning failed.' }
Write-Host "Review $OutputRoot/results_dp/tuning_epsilon_8/tuning_summary.json"
