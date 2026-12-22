# FL-NIDS API: one-shot local setup, freeze, test and serve (Windows PowerShell).
# Put this folder at:  FED LEARN\deploy\api\
# Run from it:         powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1
#
# artifacts\ already holds the served hybrid bundle (v4.0, 22 Dec 2026): autoencoder and
# classifier both trained with Flower + TLS + SecAgg+ (v2\outputs). Pass -Refreeze only to
# rebuild it; the defaults below rebuild exactly that bundle. The previous simulated-FedAvg
# hybrid is kept in artifacts_hybrid_sim\.
#
# Leaves fl-env and every V1/v2 file untouched. Builds a separate api-env and
# pins torch / scikit-learn / numpy / pandas to fl-env's versions so
# preproc.joblib and the .pt checkpoint load exactly as they do in V1.

param(
    [string]$Model   = "..\..\v2\outputs\ae_fedavg_secagg.pt",
    [string]$Classifier = "..\..\v2\outputs\clf_fedavg_secagg.pt",   # "" = autoencoder-only bundle
    [string]$Preproc = "..\..\data\processed_grouped\preproc.joblib",
    [string]$Train   = "..\..\data\processed_grouped\train.parquet",
    [string]$Val     = "..\..\data\processed_grouped\val.parquet",
    [ValidateSet("mse", "log1p_norm_residual")][string]$Scorer = "log1p_norm_residual",
    [double]$TargetFpr = 0.01,
    [string]$Name = "hybrid-fedavg-secagg",
    [string]$Version = "v4.0",
    [switch]$Refreeze,
    [switch]$NoServe,
    [int]$Port = 8080   # 8000 is used by the Flower SuperLink in v2\
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$FlEnvPy = "..\..\fl-env\Scripts\python.exe"
$ApiPy   = ".\api-env\Scripts\python.exe"

Write-Host "== 1/5 environment" -ForegroundColor Cyan
if (-not (Test-Path $ApiPy)) { & $FlEnvPy -m venv api-env }
$ErrorActionPreference = "Continue"   # PowerShell 5.1 turns redirected stderr into errors
& $ApiPy -c "import pytest, httpx, fastapi, uvicorn, torch, sklearn, pyarrow" 2>$null
$depsOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if (-not $depsOk) {
    $pins = & $FlEnvPy -m pip freeze | Select-String -Pattern '^(torch|scikit-learn|numpy|pandas|joblib|pyarrow)=='
    $pins | ForEach-Object { $_.Line -replace '\+.*$', '' } | Set-Content -Encoding ascii pins.txt
    Write-Host "pinned from fl-env:"; Get-Content pins.txt
    & $ApiPy -m pip install --upgrade pip
    $torchPin = (Get-Content pins.txt | Select-String '^torch==').Line
    if (-not $torchPin) { $torchPin = "torch" }
    & $ApiPy -m pip install $torchPin --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "torch install failed" }
    & $ApiPy -m pip install -r requirements-dev.txt -c pins.txt
    if ($LASTEXITCODE -ne 0) { throw "dependency install failed" }
} else { Write-Host "api-env ready" }

Write-Host "== 2/5 unit + API tests (synthetic bundle)" -ForegroundColor Cyan
& $ApiPy -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }

if ($Refreeze -or -not (Test-Path artifacts\bundle.json)) {
    Write-Host "== 3/5 freeze model into artifacts\" -ForegroundColor Cyan
    $clfArgs = @()
    if ($Classifier) { $clfArgs = @("--classifier", $Classifier) }
    & $ApiPy tools\fit_artifacts.py --model $Model --preproc $Preproc --train $Train --val $Val @clfArgs `
        --already-scaled yes --pre-transform signed_log1p --clip 5 --sample 0 `
        --scorer $Scorer --target-fpr $TargetFpr --name $Name --version $Version
    if ($LASTEXITCODE -ne 0) { throw "fit_artifacts failed" }
    & $ApiPy tools\evaluate_bundle.py --parquet ..\..\data\processed_grouped\test.parquet --write-card
} else { Write-Host "== 3/5 using existing artifacts\bundle.json" -ForegroundColor Cyan }

Write-Host "== 4/5 parity check vs V1 predict.py (MSE, 2000 Friday rows)" -ForegroundColor Cyan
$raw = "..\..\data\raw\Friday-WorkingHours-Morning.pcap_ISCX.csv"
if ((Test-Path $raw) -and (Test-Path "..\..\predict.py")) {
    Get-Content $raw -TotalCount 2001 | Set-Content -Encoding ascii build_golden_in.csv
    & $FlEnvPy ..\..\predict.py --input build_golden_in.csv --output build_golden_out.csv `
        --experiment grouped --model fedavg-iid --threshold p95
    $env:FLNIDS_PARITY_ARTIFACTS = "artifacts_ae_only"   # V1 FedAvg-IID AE: checks preprocessing + scoring vs predict.py
    $env:FLNIDS_PARITY_CSV = "build_golden_out.csv"
    & $ApiPy -m pytest -q tests\test_parity.py
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Parity FAILED: check 'activations' / 'pre_transform' in artifacts\bundle.json against baseline.py"
    }
    Remove-Item Env:FLNIDS_PARITY_ARTIFACTS, Env:FLNIDS_PARITY_CSV
} else { Write-Warning "raw CSV or predict.py not found; parity check skipped" }

if (-not $NoServe) {
    $busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($busy) {
        $owner = (Get-Process -Id $busy[0].OwningProcess -ErrorAction SilentlyContinue).ProcessName
        throw "Port $Port is already used by '$owner'. Stop it or run with -Port 8090"
    }
    Write-Host "== 5/5 serving on http://127.0.0.1:$Port  (docs: http://127.0.0.1:$Port/docs, Ctrl+C to stop)" -ForegroundColor Cyan
    & $ApiPy -m uvicorn app.main:app --host 127.0.0.1 --port $Port
}
