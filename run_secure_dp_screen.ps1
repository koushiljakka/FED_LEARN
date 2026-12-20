param(
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$OutputRoot = '',
    [ValidateSet('baseline','compact','wide')][string]$Architecture = 'baseline',
    [double]$LearningRate = 0.0005,
    [double]$ClipNorm = 0.5,
    [int]$Rounds = 5,
    [int]$LocalEpochs = 3,
    [int]$BatchSize = 512
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $ProjectRoot 'results_dp/secure_tuning'
}
if (-not (Test-Path -LiteralPath $OutputRoot)) {
    New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
}
$OutputRoot = (Resolve-Path -LiteralPath $OutputRoot).Path
$dataDir = Join-Path $ProjectRoot 'data/processed_grouped'
if (-not (Test-Path -LiteralPath (Join-Path $dataDir 'train.parquet'))) {
    throw "Grouped training data not found at $dataDir. Run run_project.ps1 first."
}

$wsl = (Get-Command wsl.exe -ErrorAction Stop).Source
$trainer = Join-Path $ProjectRoot 'federated_dp.py'
$linuxProject = (& $wsl --distribution Ubuntu-22.04 --user root --exec wslpath -a $ProjectRoot).Trim()
$linuxData = (& $wsl --distribution Ubuntu-22.04 --user root --exec wslpath -a $dataDir).Trim()
$linuxOutput = (& $wsl --distribution Ubuntu-22.04 --user root --exec wslpath -a $OutputRoot).Trim()
$linuxTrainer = "$linuxProject/federated_dp.py"
foreach ($path in @($linuxProject, $linuxData, $linuxOutput, $linuxTrainer)) {
    if ($path.Contains("'")) {
        throw "Single quotes in WSL paths are not supported by this runner: $path"
    }
}

$command = "/opt/micromamba/bin/micromamba run -p /opt/fl-secure-env python -u '$linuxTrainer' " +
    "--data-dir '$linuxData' --out-dir '$linuxOutput' --partition iid --epsilon 8 " +
    "--seed 42 --validation-only --secure-mode --max-grad-norm $ClipNorm " +
    "--learning-rate $LearningRate --architecture $Architecture --rounds $Rounds " +
    "--local-epochs $LocalEpochs --batch-size $BatchSize --device cpu"
& $wsl --distribution Ubuntu-22.04 --user root --exec bash -lc $command
if ($LASTEXITCODE -ne 0) {
    throw "Secure validation-only DP run failed with exit code $LASTEXITCODE."
}
Write-Host "Secure validation-only run saved under $OutputRoot. The test split was not loaded."
