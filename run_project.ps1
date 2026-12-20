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
$plotResults = Join-Path $ProjectRoot 'plot_results.py'
$raw = Join-Path $ProjectRoot 'data/raw'
$processed = Join-Path $OutputRoot 'data/processed_grouped'
$results = Join-Path $OutputRoot 'results_grouped'

& $python -u $preprocess --raw $raw --out $processed
if ($LASTEXITCODE -ne 0) { throw 'Preprocessing failed.' }

& $python -u $baseline --data-dir $processed --out-dir $results
if ($LASTEXITCODE -ne 0) { throw 'Centralized baseline training failed.' }

& $python -u $federated --data-dir $processed --out-dir $results --partition iid
if ($LASTEXITCODE -ne 0) { throw 'IID federated training failed.' }

& $python -u $federated --data-dir $processed --out-dir $results --partition feature-skew --alpha 0.3
if ($LASTEXITCODE -ne 0) { throw 'Feature-skew federated training failed.' }

& $python $comparison --results-dir $results --out-dir $results
if ($LASTEXITCODE -ne 0) { throw 'Result comparison failed.' }

& $python $clientAnalysis --data-dir $processed --results-dir $results --out-dir $results
if ($LASTEXITCODE -ne 0) { throw 'Client partition analysis failed.' }

& $python $plotResults --results-dir $results --out-dir (Join-Path $results 'plots')
if ($LASTEXITCODE -ne 0) { throw 'Plot generation failed.' }
Write-Host "Project pipeline completed. Review $results/comparison.json and client_metrics.csv."
