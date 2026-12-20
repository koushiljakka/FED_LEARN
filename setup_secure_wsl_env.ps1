param(
    [string]$ProjectRoot = $PSScriptRoot
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$scriptPath = Join-Path $ProjectRoot 'setup_secure_wsl_env.sh'
if (-not (Test-Path -LiteralPath $scriptPath -PathType Leaf)) {
    throw "Secure environment setup script not found at $scriptPath"
}
$wsl = (Get-Command wsl.exe -ErrorAction Stop).Source
$linuxScript = (& $wsl --distribution Ubuntu-22.04 --user root --exec wslpath -a $scriptPath).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxScript) {
    throw 'Ubuntu-22.04 WSL is unavailable. Install it with: wsl --install --distribution Ubuntu-22.04'
}
& $wsl --distribution Ubuntu-22.04 --user root --exec bash $linuxScript
if ($LASTEXITCODE -ne 0) {
    throw "Secure WSL environment setup failed with exit code $LASTEXITCODE."
}
