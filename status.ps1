# AIForge read-only status report (Windows / PowerShell)
# Does not start, stop, or modify any process, file, container, database, or Kubernetes resource.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$ServicesDir = Join-Path $RepoRoot 'services'
$PidFile = Join-Path $RepoRoot '.aiforge\pids.json'
$alembic = Join-Path $ServicesDir '.venv\Scripts\alembic.exe'

function Read-DotEnv {
    param([string]$Path)
    $values = @{}
    if (-not (Test-Path -LiteralPath $Path)) { return $values }
    foreach ($raw in (Get-Content -LiteralPath $Path)) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith('#')) { continue }
        $idx = $line.IndexOf('=')
        if ($idx -lt 1) { continue }
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        if ($val.Length -ge 2 -and
            (($val.StartsWith('"') -and $val.EndsWith('"')) -or
             ($val.StartsWith("'") -and $val.EndsWith("'")))) {
            $val = $val.Substring(1, $val.Length - 2)
        }
        $values[$key] = $val
    }
    return $values
}

function Get-EnvValue {
    param([string]$Name, [string]$Default = '')
    $value = [Environment]::GetEnvironmentVariable($Name, 'Process')
    if ($null -eq $value -or $value.Trim() -eq '') { return $Default }
    return $value.Trim()
}

function Test-Http {
    param([string]$Url, [scriptblock]$Validator = $null)
    try {
        $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if ($response.StatusCode -ne 200) { return $false }
        if ($null -ne $Validator) { return (& $Validator $response.Content) }
        return $true
    } catch {
        return $false
    }
}

function Get-ProcessNameById {
    param([int]$Id)
    $p = Get-CimInstance Win32_Process -Filter "ProcessId=$Id" -ErrorAction SilentlyContinue
    if ($null -eq $p) { return '<none>' }
    return "$($p.Name) (PID $($p.ProcessId))"
}

# Load .env for interpretation only (never printed) and derive the Compose PostgreSQL URL.
$envMap = Read-DotEnv -Path (Join-Path $RepoRoot '.env')
foreach ($key in $envMap.Keys) {
    if (-not [Environment]::GetEnvironmentVariable($key, 'Process')) {
        [Environment]::SetEnvironmentVariable($key, $envMap[$key], 'Process')
    }
}
$pgUser = Get-EnvValue 'POSTGRES_USER' 'aiforge'
$pgPass = Get-EnvValue 'POSTGRES_PASSWORD' 'aiforge_dev_password'
$pgDb = Get-EnvValue 'POSTGRES_DB' 'aiforge'
$pgPort = Get-EnvValue 'POSTGRES_PORT' '5432'
$dbUrl = 'postgresql+psycopg://' + [Uri]::EscapeDataString($pgUser) + ':' +
    [Uri]::EscapeDataString($pgPass) + '@127.0.0.1:' + $pgPort + '/' +
    [Uri]::EscapeDataString($pgDb)
[Environment]::SetEnvironmentVariable('AIFORGE_DATABASE_URL', $dbUrl, 'Process')
[Environment]::SetEnvironmentVariable('AIFORGE_REQUIRE_POSTGRES', 'true', 'Process')

$trackingUri = Get-EnvValue 'AIFORGE_MLFLOW_TRACKING_URI'
$mlflowServerRequired = $trackingUri -match '^https?://(127\.0\.0\.1|localhost):5000(?:[/]|$)'

Write-Host "=== AIForge status (read-only) ==="

# --- Docker / PostgreSQL ----------------------------------------------------
Write-Host ""
Write-Host "[Docker / PostgreSQL]"
$dockerCmd = Get-Command docker.exe -ErrorAction SilentlyContinue
$pgHealthy = $false
if ($null -eq $dockerCmd) {
    Write-Host "  docker.exe: NOT FOUND"
} else {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $dockerCmd.Source info --format '{{.ServerVersion}}' 2>$null | Out-Null; $dockerOk = ($LASTEXITCODE -eq 0) }
    finally { $ErrorActionPreference = $prev }
    if (-not $dockerOk) {
        Write-Host "  Docker daemon: NOT REACHABLE"
    } else {
        Write-Host "  Docker daemon: running"
        $lines = @(docker.exe compose ps --format json 2>$null | Where-Object { $_.Trim() })
        $pg = $null
        foreach ($line in $lines) {
            try {
                $item = $line | ConvertFrom-Json
                if ($item.Service -eq 'postgres') { $pg = $item }
            } catch { continue }
        }
        if ($null -eq $pg) {
            Write-Host "  Compose postgres: NOT CREATED"
        } else {
            Write-Host "  Compose postgres: $($pg.Name) | State=$($pg.State) | Health=$($pg.Health) | Status=$($pg.Status)"
            $pgHealthy = ($pg.State -eq 'running' -and $pg.Health -eq 'healthy')
        }
        $volumeRaw = & $dockerCmd.Source volume ls -q --filter 'name=aiforge_postgres_data' 2>$null
        $volume = if ($volumeRaw) { ($volumeRaw -join '').Trim() } else { '' }
        Write-Host "  Volume aiforge_postgres_data: $(if ($volume) { 'present' } else { 'not found' })"
    }
}

# --- Alembic ----------------------------------------------------------------
Write-Host ""
Write-Host "[Alembic / PostgreSQL schema]"
if ((Test-Path -LiteralPath $alembic) -and $pgHealthy) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        Push-Location -LiteralPath $ServicesDir
        $current = (& $alembic current 2>$null)
        $heads = (& $alembic heads 2>$null)
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  current: unavailable (migration check failed)"
        } else {
            $currentRev = (($current -join ' ') -split '\s+')[0]
            $headRev = (($heads -join ' ') -split '\s+')[0]
            Write-Host "  current: $($current -join ', ')"
            Write-Host "  heads:   $($heads -join ', ')"
            Write-Host "  at head: $($currentRev -eq $headRev)"
        }
    } finally {
        Pop-Location
        $ErrorActionPreference = $prev
    }
} else {
    Write-Host "  unavailable (PostgreSQL not healthy or services/.venv missing)"
}

# --- Managed processes ------------------------------------------------------
Write-Host ""
Write-Host "[AIForge-managed processes]"
if (Test-Path -LiteralPath $PidFile) {
    try {
        $parsed = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        $entries = @($parsed.PSObject.Properties)
        if ($entries.Count -eq 0) {
            Write-Host "  (none recorded)"
        } else {
            foreach ($prop in $entries) {
                $alive = [bool](Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$prop.Value.Pid)" -ErrorAction SilentlyContinue)
                Write-Host "  $($prop.Name): PID $($prop.Value.Pid) | $(if ($alive) { 'running' } else { 'not running (stale entry)' })"
            }
        }
    } catch {
        Write-Host "  could not read $PidFile"
    }
} else {
    Write-Host "  (no PID registry; no processes tracked)"
}

# --- Local HTTP endpoints ---------------------------------------------------
Write-Host ""
Write-Host "[Local endpoints]"
$apiHealth = Test-Http -Url 'http://127.0.0.1:8000/api/health' -Validator {
    param($body)
    try { return (($body | ConvertFrom-Json).database -eq 'ok') } catch { return $false }
}
$frontendUp = Test-Http -Url 'http://127.0.0.1:5173'
$mlflowUp = Test-Http -Url 'http://127.0.0.1:5000/health'
$promUp = Test-Http -Url 'http://127.0.0.1:9090/-/ready'
$grafanaUp = Test-Http -Url 'http://127.0.0.1:3000/api/health'
Write-Host "  FastAPI  http://127.0.0.1:8000/api/health : $(if ($apiHealth) { 'OK (database=ok)' } else { 'DOWN or DB unavailable' })"
Write-Host "  Vite     http://127.0.0.1:5173            : $(if ($frontendUp) { 'OK' } else { 'DOWN' })"
Write-Host "  MLflow   http://127.0.0.1:5000/health     : $(if ($mlflowUp) { 'OK' } else { 'DOWN' }) | HTTP server required by tracking URI: $mlflowServerRequired"
Write-Host "  Prometheus forward 127.0.0.1:9090         : $(if ($promUp) { 'OK' } else { 'DOWN' })"
Write-Host "  Grafana forward 127.0.0.1:3000            : $(if ($grafanaUp) { 'OK' } else { 'DOWN' })"

Write-Host ""
Write-Host "[Listening ports]"
foreach ($port in @(5432, 5000, 5173, 8000, 9090, 3000)) {
    $owners = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    if ($owners.Count -eq 0) {
        Write-Host "  $port : (free)"
    } else {
        $names = @($owners | ForEach-Object { Get-ProcessNameById -Id ([int]$_) })
        Write-Host "  $port : $($names -join ', ')"
    }
}

# --- Kubernetes (read-only) -------------------------------------------------
Write-Host ""
Write-Host "[Kubernetes (read-only)]"
$kubectlCmd = Get-Command kubectl.exe -ErrorAction SilentlyContinue
if ($null -eq $kubectlCmd) {
    Write-Host "  kubectl.exe: NOT FOUND"
} else {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $ctxRaw = & $kubectlCmd.Source config current-context 2>$null
        $ctx = if ($ctxRaw) { ($ctxRaw -join '').Trim() } else { '' }
        if ($LASTEXITCODE -ne 0 -or -not $ctx) {
            Write-Host "  context: none / unreachable"
        } else {
            Write-Host "  context: $ctx"
            $deploy = & $kubectlCmd.Source -n monitoring get deploy prometheus grafana --no-headers 2>$null
            if ($LASTEXITCODE -eq 0) {
                foreach ($row in $deploy) { Write-Host "  monitoring/$row" }
            } else {
                Write-Host "  monitoring deployments: unavailable"
            }
            $pvc = & $kubectlCmd.Source -n default get pvc aiforge-model-artifacts --no-headers 2>$null
            if ($LASTEXITCODE -eq 0) {
                Write-Host "  default/pvc aiforge-model-artifacts: $pvc"
            } else {
                Write-Host "  default/pvc aiforge-model-artifacts: not found"
            }
            $isvc = & $kubectlCmd.Source get inferenceservices -A --no-headers 2>$null
            if ($LASTEXITCODE -eq 0 -and $isvc) {
                foreach ($row in $isvc) { Write-Host "  InferenceService: $row" }
            } else {
                Write-Host "  InferenceServices: none or CRD unavailable"
            }
        }
    } finally {
        $ErrorActionPreference = $prev
    }
}

Write-Host ""
if ($pgHealthy -and $apiHealth -and $frontendUp) {
    Write-Host "Core stack: UP"
    exit 0
} else {
    Write-Host "Core stack: NOT FULLY UP (PostgreSQL healthy=$pgHealthy, API healthy=$apiHealth, Frontend=$frontendUp)"
    exit 1
}
