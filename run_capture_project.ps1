param(
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$OutputRoot = $ProjectRoot
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
if (-not (Test-Path -LiteralPath $OutputRoot)) {
    New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
}
$OutputRoot = (Resolve-Path -LiteralPath $OutputRoot).Path
$python = Join-Path $ProjectRoot 'fl-env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project Python environment not found at $python"
}

$preprocess = Join-Path $ProjectRoot 'Preprocess.py'
$baseline = Join-Path $ProjectRoot 'baseline.py'
$federated = Join-Path $ProjectRoot 'federated.py'
$comparison = Join-Path $ProjectRoot 'compare_results.py'
$clientAnalysis = Join-Path $ProjectRoot 'client_analysis.py'
$raw = Join-Path $ProjectRoot 'data/raw'
$processed = Join-Path $OutputRoot 'data/processed_capture'
$results = Join-Path $OutputRoot 'results_capture'

& $python -u $preprocess --raw $raw --out $processed --split-mode capture
if ($LASTEXITCODE -ne 0) { throw 'Capture-day preprocessing failed.' }

& $python -u $baseline --data-dir $processed --out-dir $results
if ($LASTEXITCODE -ne 0) { throw 'Capture-day centralized baseline training failed.' }

& $python -u $federated --data-dir $processed --out-dir $results --partition iid
if ($LASTEXITCODE -ne 0) { throw 'Capture-day IID federated training failed.' }

& $python -u $federated --data-dir $processed --out-dir $results --partition feature-skew --alpha 0.3
if ($LASTEXITCODE -ne 0) { throw 'Capture-day feature-skew federated training failed.' }

& $python $comparison --results-dir $results --out-dir $results --data-dir $processed --split-mode capture
if ($LASTEXITCODE -ne 0) { throw 'Capture-day result comparison failed.' }

& $python $clientAnalysis --data-dir $processed --results-dir $results --out-dir $results
if ($LASTEXITCODE -ne 0) { throw 'Capture-day client partition analysis failed.' }

Write-Host "Capture-day pipeline completed. Review $results/comparison.json, data/processed_capture/data_audit.json, and client_metrics.csv."
