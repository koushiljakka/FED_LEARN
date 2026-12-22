param(
    [int]$NumClients = 5,
    [int]$Rounds = 5,
    [int]$LocalEpochs = 3,
    [int]$BatchSize = 512,
    [double]$LearningRate = 0.001,
    [ValidateSet('iid', 'feature-skew')][string]$Partition = 'iid',
    [ValidateSet('ae', 'clf')][string]$Model = 'ae',
    [switch]$Plain,
    [int]$SuperLinkPort = 8000,
    [int]$BaseNodePort = 9094
)

$ErrorActionPreference = 'Stop'
# Classifier defaults match hybrid/hybrid_fl.py (10 rounds x 2 local epochs, batch 1024)
if ($Model -eq 'clf') {
    if (-not $PSBoundParameters.ContainsKey('Rounds')) { $Rounds = 10 }
    if (-not $PSBoundParameters.ContainsKey('LocalEpochs')) { $LocalEpochs = 2 }
    if (-not $PSBoundParameters.ContainsKey('BatchSize')) { $BatchSize = 1024 }
}
$v2Root = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$scriptsDir = Join-Path $v2Root 'v2-env\Scripts'
$python = Join-Path $scriptsDir 'python.exe'
$superlinkExe = Join-Path $scriptsDir 'flower-superlink.exe'
$supernodeExe = Join-Path $scriptsDir 'flower-supernode.exe'
$flwrExe = Join-Path $scriptsDir 'flwr.exe'

foreach ($exe in @($python, $superlinkExe, $supernodeExe, $flwrExe)) {
    if (-not (Test-Path -LiteralPath $exe)) {
        throw "Missing executable: $exe"
    }
}

$certsDir = Join-Path $v2Root 'certs'
$caCrt = Join-Path $certsDir 'ca.crt'
$serverPem = Join-Path $certsDir 'server.pem'
$serverKey = Join-Path $certsDir 'server.key'
if (-not (Test-Path -LiteralPath $caCrt) -or
    -not (Test-Path -LiteralPath $serverPem) -or
    -not (Test-Path -LiteralPath $serverKey)) {
    & $python (Join-Path $v2Root 'generate_tls_certs.py')
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to generate TLS certificates."
    }
}

$flwrHome = Join-Path $v2Root '.flwr'
$logsDir = Join-Path $v2Root 'logs'
New-Item -ItemType Directory -Path $flwrHome -Force | Out-Null
New-Item -ItemType Directory -Path $logsDir -Force | Out-Null

$caCrtPosix = $caCrt.Replace('\', '/')
$configPath = Join-Path $flwrHome 'config.toml'
@"
[superlink]
default = "local-tls"

[superlink.local-tls]
address = "127.0.0.1:$SuperLinkPort"
root-certificates = "$caCrtPosix"
"@ | Set-Content -LiteralPath $configPath -Encoding ascii

$useSecAgg = -not $Plain.IsPresent
$useSecAggToml = if ($useSecAgg) { 'true' } else { 'false' }
$overridePath = Join-Path $flwrHome 'run_override.toml'
@"
num-server-rounds = $Rounds
min-clients = $NumClients
local-epochs = $LocalEpochs
batch-size = $BatchSize
learning-rate = $LearningRate
partition = "$Partition"
use-secagg = $useSecAggToml
model = "$Model"
"@ | Set-Content -LiteralPath $overridePath -Encoding ascii

$env:PATH = "$scriptsDir;$env:PATH"
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:FLWR_HOME = $flwrHome
$env:FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION = '1'

function Wait-TcpPort([string]$HostAddr, [int]$Port, [int]$TimeoutSeconds = 30) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        $client = New-Object System.Net.Sockets.TcpClient
        try {
            $iar = $client.BeginConnect($HostAddr, $Port, $null, $null)
            if ($iar.AsyncWaitHandle.WaitOne(500)) {
                $client.EndConnect($iar)
                return $true
            }
        } catch {
        } finally {
            $client.Close()
        }
        Start-Sleep -Milliseconds 300
    }
    return $false
}

$procs = @()
Push-Location -LiteralPath $v2Root
try {
    $slOut = Join-Path $logsDir 'superlink.out.log'
    $slErr = Join-Path $logsDir 'superlink.err.log'
    Write-Host "Starting Flower SuperLink (TLS on 127.0.0.1:$SuperLinkPort, runtime dep install disabled)..."
    $slArgs = @(
        '--host', '127.0.0.1',
        '--port', "$SuperLinkPort",
        '--ssl-certfile', "`"$serverPem`"",
        '--ssl-keyfile', "`"$serverKey`"",
        '--ssl-ca-certfile', "`"$caCrt`"",
        '--disable-runtime-dependency-installation'
    )
    $slProc = Start-Process -FilePath $superlinkExe -ArgumentList $slArgs `
        -WorkingDirectory $v2Root -RedirectStandardOutput $slOut -RedirectStandardError $slErr `
        -NoNewWindow -PassThru
    $procs += $slProc

    if (-not (Wait-TcpPort '127.0.0.1' $SuperLinkPort 30)) {
        Write-Host "--- SuperLink stderr ---"
        if (Test-Path $slErr) { Get-Content $slErr -Tail 50 }
        throw "SuperLink did not start listening on 127.0.0.1:$SuperLinkPort within 30s."
    }

    for ($i = 0; $i -lt $NumClients; $i++) {
        $nodePort = $BaseNodePort + $i
        $nOut = Join-Path $logsDir "supernode_$i.out.log"
        $nErr = Join-Path $logsDir "supernode_$i.err.log"
        Write-Host "Starting SuperNode $i (partition $i/$NumClients, runtime port $nodePort)..."
        $nArgs = @(
            '--superlink', "127.0.0.1:$SuperLinkPort",
            '--root-certificates', "`"$caCrt`"",
            '--host', '127.0.0.1',
            '--port', "$nodePort",
            '--ssl-certfile', "`"$serverPem`"",
            '--ssl-keyfile', "`"$serverKey`"",
            '--ssl-ca-certfile', "`"$caCrt`"",
            '--node-config', "`"partition-id=$i num-partitions=$NumClients`""
        )
        $nProc = Start-Process -FilePath $supernodeExe -ArgumentList $nArgs `
            -WorkingDirectory $v2Root -RedirectStandardOutput $nOut -RedirectStandardError $nErr `
            -NoNewWindow -PassThru
        $procs += $nProc
    }

    # Wait briefly for all SuperNodes to register with the SuperLink
    Start-Sleep -Seconds 5
    foreach ($p in $procs) {
        if ($p.HasExited) {
            throw "A Flower process (PID $($p.Id)) exited early with code $($p.ExitCode). Check logs under $logsDir."
        }
    }

    $modeLabel = if ($useSecAgg) { 'SecAgg+' } else { 'Plain FedAvg' }
    Write-Host "Submitting Flower run ($modeLabel, model=$Model, clients=$NumClients, rounds=$Rounds, local_epochs=$LocalEpochs, partition=$Partition)..."
    & $flwrExe run . local-tls --stream --run-config $overridePath
    $runExit = $LASTEXITCODE
    if ($runExit -ne 0) {
        Write-Host "--- SuperLink stderr (tail) ---"
        if (Test-Path $slErr) { Get-Content $slErr -Tail 40 }
        Write-Host "--- SuperNode 0 stderr (tail) ---"
        $sn0Err = Join-Path $logsDir 'supernode_0.err.log'
        if (Test-Path $sn0Err) { Get-Content $sn0Err -Tail 40 }
        throw "flwr run exited with code $runExit."
    }
} finally {
    Pop-Location
    foreach ($p in $procs) {
        if ($p -and -not $p.HasExited) {
            try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
        }
    }
    Write-Host "Stopped all Flower SuperLink/SuperNode processes."
}
