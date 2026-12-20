param(
    [string]$ProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
)

$ErrorActionPreference = 'Stop'
$destRoot = Join-Path $PSScriptRoot 'artifacts'

$files = @(
    @{ Src = 'data/processed_grouped/preproc.joblib';            Dst = 'processed_grouped/preproc.joblib' },
    @{ Src = 'results_grouped/centralized.json';                 Dst = 'results_grouped/centralized.json' },
    @{ Src = 'results_grouped/ae_centralized.pt';                Dst = 'results_grouped/ae_centralized.pt' },
    @{ Src = 'results_grouped/federated_iid.json';               Dst = 'results_grouped/federated_iid.json' },
    @{ Src = 'results_grouped/ae_federated_iid.pt';              Dst = 'results_grouped/ae_federated_iid.pt' },
    @{ Src = 'results_grouped/federated_feature-skew.json';      Dst = 'results_grouped/federated_feature-skew.json' },
    @{ Src = 'results_grouped/ae_federated_feature-skew.pt';     Dst = 'results_grouped/ae_federated_feature-skew.pt' },
    @{ Src = 'data/processed_capture/preproc.joblib';            Dst = 'processed_capture/preproc.joblib' },
    @{ Src = 'results_capture/centralized.json';                 Dst = 'results_capture/centralized.json' },
    @{ Src = 'results_capture/ae_centralized.pt';                Dst = 'results_capture/ae_centralized.pt' },
    @{ Src = 'results_capture/federated_iid.json';               Dst = 'results_capture/federated_iid.json' },
    @{ Src = 'results_capture/ae_federated_iid.pt';              Dst = 'results_capture/ae_federated_iid.pt' },
    @{ Src = 'results_capture/federated_feature-skew.json';      Dst = 'results_capture/federated_feature-skew.json' },
    @{ Src = 'results_capture/ae_federated_feature-skew.pt';     Dst = 'results_capture/ae_federated_feature-skew.pt' }
)

$totalBytes = 0
foreach ($item in $files) {
    $srcPath = Join-Path $ProjectRoot $item.Src
    if (-not (Test-Path -LiteralPath $srcPath -PathType Leaf)) {
        throw "Missing source artifact: $srcPath"
    }
    $dstPath = Join-Path $destRoot $item.Dst
    $dstDir = Split-Path -Parent $dstPath
    if (-not (Test-Path -LiteralPath $dstDir)) {
        New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
    }
    Copy-Item -LiteralPath $srcPath -Destination $dstPath -Force
    $totalBytes += (Get-Item -LiteralPath $dstPath).Length
}

$kb = [math]::Round($totalBytes / 1KB, 1)
Write-Host "Copied $($files.Count) artifacts ($kb KB total) to $destRoot" -ForegroundColor Green
Write-Host 'Original project files were NOT modified.'
