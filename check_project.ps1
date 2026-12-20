param(
    [string]$ProjectRoot = $PSScriptRoot
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$python = Join-Path $ProjectRoot 'fl-env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project Python environment not found at $python"
}

$requiredFiles = @(
    'Preprocess.py', 'baseline.py', 'federated.py', 'predict.py',
    'federated_dp.py', 'privacy_analysis.py',
    'run_secure_dp_screen.ps1', 'setup_secure_wsl_env.ps1', 'setup_secure_wsl_env.sh',
    'data/processed_grouped/train.parquet',
    'data/processed_grouped/val.parquet',
    'data/processed_grouped/test.parquet',
    'data/processed_grouped/preproc.joblib',
    'data/processed_grouped/data_audit.json',
    'results_grouped/centralized.json',
    'results_grouped/ae_centralized.pt',
    'results_grouped/federated_iid.json',
    'results_grouped/ae_federated_iid.pt',
    'results_grouped/federated_feature-skew.json',
    'results_grouped/ae_federated_feature-skew.pt',
    'results_grouped/comparison.json',
    'results_grouped/model_comparison.csv',
    'results_grouped/client_metrics.csv',
    'results_grouped/plots/detection_metrics.png',
    'results_grouped/plots/per_attack_recall.png',
    'results_grouped/plots/training_communication.png',
    'results_capture/comparison.json',
    'results_capture/ae_centralized.pt',
    'results_capture/ae_federated_iid.pt',
    'results_capture/ae_federated_feature-skew.pt',
    'results_dp/secure_tuning/iid/epsilon_8/seed_42/metrics.json',
    'results_dp/secure_tuning/iid/epsilon_8/seed_42/model.pt',
    'results_dp/secure_tuning/baseline_rounds3/iid/epsilon_8/seed_42/metrics.json',
    'results_dp/secure_tuning/baseline_rounds3/iid/epsilon_8/seed_42/model.pt',
    'results_grouped/prediction_demo.csv',
    'results_grouped/prediction_demo_evaluation/prediction_demo_evaluation.json',
    'results_capture/model_comparison/capture_model_comparison.json'
)

$missing = @($requiredFiles | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path $ProjectRoot $_) -PathType Leaf)
})
if ($missing.Count -gt 0) {
    Write-Host 'Project check: FAILED' -ForegroundColor Red
    Write-Host 'Required project files are missing:'
    $missing | ForEach-Object { Write-Host "  - $_" }
    exit 1
}

$auditPath = Join-Path $ProjectRoot 'data/processed_grouped/data_audit.json'
$audit = Get-Content -LiteralPath $auditPath -Raw -Encoding utf8 | ConvertFrom-Json
$overlap = $audit.split_overlap_groups
if (-not $overlap) { $overlap = $audit.overlap }
if (-not $overlap) { $overlap = $audit.feature_group_overlap }
if (-not $overlap) {
    throw "No feature-group overlap section found in $auditPath"
}
$overlapValues = @($overlap.PSObject.Properties | ForEach-Object { [int]$_.Value })
if (($overlapValues | Where-Object { $_ -ne 0 }).Count -gt 0) {
    Write-Host 'Project check: FAILED' -ForegroundColor Red
    Write-Host "Train/validation/test feature-group overlap is not zero: $($overlap | ConvertTo-Json -Compress)"
    exit 1
}

$secureMetricsPath = Join-Path $ProjectRoot 'results_dp/secure_tuning/iid/epsilon_8/seed_42/metrics.json'
$secureMetrics = Get-Content -LiteralPath $secureMetricsPath -Raw -Encoding utf8 | ConvertFrom-Json
if (-not $secureMetrics.run.secure_mode -or
    -not $secureMetrics.privacy.cryptographic_rng_enabled -or
    $secureMetrics.privacy.end_to_end_record_level_guarantee -or
    -not $secureMetrics.run.validation_only) {
    Write-Host 'Project check: FAILED' -ForegroundColor Red
    Write-Host 'Secure DP metadata is missing, inconsistent, or indicates test data was loaded.'
    exit 1
}

$predictionHelp = & $python (Join-Path $ProjectRoot 'predict.py') --help 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Project check: FAILED' -ForegroundColor Red
    $predictionHelp | ForEach-Object { Write-Host $_ }
    exit $LASTEXITCODE
}

Write-Host 'Project check: PASSED' -ForegroundColor Green
Write-Host "Required files present: $($requiredFiles.Count)"
Write-Host "Grouped split feature-group overlap: $($overlap | ConvertTo-Json -Compress)"
Write-Host 'Prediction command starts and displays its options.'
Write-Host 'The check itself is read-only and does not retrain models or modify result files.'
