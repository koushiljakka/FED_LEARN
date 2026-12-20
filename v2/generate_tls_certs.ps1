param(
    [string]$OutDir = (Join-Path $PSScriptRoot 'certs'),
    [string]$ServerHost = 'localhost'
)

$ErrorActionPreference = 'Stop'
if (-not (Get-Command openssl -ErrorAction SilentlyContinue)) {
    throw 'OpenSSL is required on PATH (included with Git for Windows: C:\Program Files\Git\usr\bin\openssl.exe).'
}

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

# 1. Local Certificate Authority (CA)
openssl genrsa -out (Join-Path $OutDir 'ca.key') 4096
openssl req -x509 -new -nodes -key (Join-Path $OutDir 'ca.key') -sha256 -days 365 `
    -subj "/CN=FL-NIDS-Local-CA" -out (Join-Path $OutDir 'ca.crt')

# 2. Server certificate with Subject Alternative Name (SAN)
$extFile = Join-Path $OutDir 'server_ext.cnf'
@"
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:$ServerHost,IP:127.0.0.1
"@ | Set-Content -LiteralPath $extFile -Encoding ascii

openssl genrsa -out (Join-Path $OutDir 'server.key') 4096
openssl req -new -key (Join-Path $OutDir 'server.key') -subj "/CN=$ServerHost" `
    -out (Join-Path $OutDir 'server.csr')
openssl x509 -req -in (Join-Path $OutDir 'server.csr') -CA (Join-Path $OutDir 'ca.crt') `
    -CAkey (Join-Path $OutDir 'ca.key') -CAcreateserial -days 365 -sha256 `
    -extfile $extFile -out (Join-Path $OutDir 'server.pem')

Write-Host "TLS certificates generated in $OutDir" -ForegroundColor Green
Write-Host 'NOTE: Never commit ca.key or server.key to Git.'
