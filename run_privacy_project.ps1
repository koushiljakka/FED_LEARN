param(
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$OutputRoot = $ProjectRoot,
    [int[]]$Seeds = @(42, 43, 44),
    [double[]]$Epsilons = @(1, 3, 8),
    [switch]$SkipFeatureSkew,
    [switch]$SecureMode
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
$data = Join-Path $OutputRoot 'data/processed_grouped'
if (-not (Test-Path -LiteralPath (Join-Path $data 'train.parquet'))) {
    throw "Grouped processed data not found at $data. Run run_project.ps1 first."
}
$trainer = Join-Path $ProjectRoot 'federated_dp.py'
$results = Join-Path $OutputRoot 'results_dp/grouped'
$privacyArgs = @()
if ($SecureMode) { $privacyArgs += '--secure-mode' }

foreach ($epsilon in $Epsilons) {
    foreach ($seed in $Seeds) {
        Write-Host "Training IID DP-FedAvg: epsilon=$epsilon seed=$seed"
        & $python -u $trainer --data-dir $data --out-dir $results --partition iid --epsilon $epsilon --seed $seed @privacyArgs
        if ($LASTEXITCODE -ne 0) { throw "IID DP-FedAvg failed for epsilon=$epsilon seed=$seed" }
    }
}

if (-not $SkipFeatureSkew) {
    foreach ($seed in $Seeds) {
        Write-Host "Training feature-skew DP-FedAvg: epsilon=3 seed=$seed"
        & $python -u $trainer --data-dir $data --out-dir $results --partition feature-skew --epsilon 3 --seed $seed @privacyArgs
        if ($LASTEXITCODE -ne 0) { throw "Feature-skew DP-FedAvg failed for seed=$seed" }
    }
}

& $python -u (Join-Path $ProjectRoot 'privacy_analysis.py') --project-root $ProjectRoot --data-dir (Join-Path $OutputRoot 'data/processed_grouped') --results-dir (Join-Path $OutputRoot 'results_grouped') --dp-dir (Join-Path $OutputRoot 'results_dp/grouped') --out-dir $results --seeds $Seeds
if ($LASTEXITCODE -ne 0) { throw 'Privacy and utility analysis failed.' }
Write-Host "Privacy experiment finished. Review $results/privacy_analysis.json and privacy_analysis.csv."
