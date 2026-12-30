# AIForge unified local start (Windows / PowerShell)
# Starts only local development services; Kubernetes resources are never created or deleted.
[CmdletBinding()]
param(
    [switch]$SkipMigrations,
    [switch]$SkipFrontend,
    [switch]$SkipK8sPortForwards,
    [int]$TimeoutSec = 90
)

$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$RuntimeDir = Join-Path $RepoRoot '.aiforge'
$LogDir = Join-Path $RuntimeDir 'logs'
$PidFile = Join-Path $RuntimeDir 'pids.json'
$ServicesDir = Join-Path $RepoRoot 'services'
$FrontendDir = Join-Path $RepoRoot 'frontend'
$VenvScripts = Join-Path $ServicesDir '.venv\Scripts'

# ---------------------------------------------------------------------------
# Small helpers (kept inline to avoid extra files)
# ---------------------------------------------------------------------------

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

function Invoke-Native {
    param([string]$FilePath, [string[]]$Arguments = @(), [string]$WorkingDirectory = $RepoRoot)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        Push-Location -LiteralPath $WorkingDirectory
        try {
            & $FilePath @Arguments | Out-Host
            return [int]$LASTEXITCODE
        } finally {
            Pop-Location
        }
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Load-PidRegistry {
    if (-not (Test-Path -LiteralPath $PidFile)) { return @{} }
    try {
        $parsed = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        $map = @{}
        foreach ($prop in $parsed.PSObject.Properties) { $map[$prop.Name] = $prop.Value }
        return $map
    } catch {
        return @{}
    }
}

function Save-PidRegistry {
    param([hashtable]$Registry)
    if (-not (Test-Path -LiteralPath $RuntimeDir)) {
        New-Item -ItemType Directory -Path $RuntimeDir -Force | Out-Null
    }
    $Registry | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $PidFile -Encoding UTF8
}

function Get-ProcessById {
    param([int]$Id)
    return Get-CimInstance Win32_Process -Filter "ProcessId=$Id" -ErrorAction SilentlyContinue
}

function Get-RegisteredProcess {
    param([hashtable]$Registry, [string]$Name)
    if (-not $Registry.ContainsKey($Name)) { return $null }
    $entry = $Registry[$Name]
    $proc = Get-ProcessById -Id ([int]$entry.Pid)
    if ($null -eq $proc) {
        $Registry.Remove($Name)
        Save-PidRegistry -Registry $Registry
        return $null
    }
    if ($proc.CommandLine -notlike "*$($entry.Token)*") {
        $Registry.Remove($Name)
        Save-PidRegistry -Registry $Registry
        return $null
    }
    return $proc
}

function Get-PortProcesses {
    param([int]$Port)
    $owners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    $result = @()
    foreach ($pidValue in $owners) {
        $p = Get-ProcessById -Id ([int]$pidValue)
        if ($null -ne $p) { $result += $p }
    }
    return $result
}

function Wait-ForHttp {
    param(
        [string]$Url,
        [int]$Seconds = 45,
        [scriptblock]$Validator = $null
    )
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
            if ($response.StatusCode -eq 200) {
                if ($null -eq $Validator -or (& $Validator $response.Content)) { return $true }
            }
        } catch {
            # Service still starting.
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Start-TrackedProcess {
    param(
        [hashtable]$Registry,
        [string]$Name,
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$WorkingDirectory,
        [string]$Token,
        [string]$LogPrefix
    )
    if (-not (Test-Path -LiteralPath $LogDir)) {
        New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
    }
    $outLog = Join-Path $LogDir "$LogPrefix.out.log"
    $errLog = Join-Path $LogDir "$LogPrefix.err.log"
    $proc = Start-Process -FilePath $FilePath -ArgumentList $Arguments `
        -WorkingDirectory $WorkingDirectory -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    $Registry[$Name] = [ordered]@{ Pid = [int]$proc.Id; Token = $Token }
    Save-PidRegistry -Registry $Registry
    return [int]$proc.Id
}

function Ensure-PortForService {
    param(
        [hashtable]$Registry,
        [string]$Name,
        [int]$Port,
        [string]$Description
    )
    $listeners = @(Get-PortProcesses -Port $Port)
    if ($listeners.Count -eq 0) { return $true }

    $registered = Get-RegisteredProcess -Registry $Registry -Name $Name
    if ($null -ne $registered) {
        Write-Host "[start] Reusing $Description (managed PID $($registered.ProcessId), port $Port)."
        return $true
    }
    foreach ($p in $listeners) {
        Write-Host "[start] ERROR: Port $Port is already in use by PID $($p.ProcessId) ($($p.Name)), not managed by AIForge."
    }
    Write-Host "[start] Stop that process manually before starting $Description, or run stop.ps1 if it was started by these scripts."
    return $false
}

# ---------------------------------------------------------------------------
# 0. Preflight
# ---------------------------------------------------------------------------

Write-Host "[start] AIForge Windows local startup"

if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot 'docker-compose.yml'))) {
    throw "docker-compose.yml not found in $RepoRoot"
}
if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot '.env'))) {
    throw ".env not found. Copy .env.example to .env and configure it before starting."
}
$uvicorn = Join-Path $VenvScripts 'uvicorn.exe'
$alembic = Join-Path $VenvScripts 'alembic.exe'
$mlflowExe = Join-Path $VenvScripts 'mlflow.exe'
foreach ($required in @($uvicorn, $alembic)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Missing $required. Prepare services/.venv manually; this script does not install dependencies."
    }
}
if (-not $SkipFrontend) {
    if (-not (Test-Path -LiteralPath (Join-Path $FrontendDir 'node_modules'))) {
        throw "Missing frontend/node_modules. Install frontend dependencies manually before starting."
    }
    $npmCmd = (Get-Command npm.cmd -ErrorAction Stop).Source
}
$dockerCmd = (Get-Command docker.exe -ErrorAction Stop).Source
$kubectlCmd = (Get-Command kubectl.exe -ErrorAction SilentlyContinue)
if ($null -eq $kubectlCmd) { $kubectlCmd = $null } else { $kubectlCmd = $kubectlCmd.Source }

if ((Invoke-Native -FilePath $dockerCmd -Arguments @('info', '--format', '{{.ServerVersion}}')) -ne 0) {
    throw "Docker daemon is not reachable. Start Docker Desktop first."
}
Write-Host "[start] Docker daemon: OK"

# Load .env without printing any values, then derive the Compose PostgreSQL URL.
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
# Process-scoped values win over .env (Python load_dotenv uses override=False).
[Environment]::SetEnvironmentVariable('AIFORGE_DATABASE_URL', $dbUrl, 'Process')
[Environment]::SetEnvironmentVariable('AIFORGE_REQUIRE_POSTGRES', 'true', 'Process')

$registry = Load-PidRegistry

# ---------------------------------------------------------------------------
# 1. PostgreSQL via existing Docker Compose configuration
# ---------------------------------------------------------------------------

function Get-ComposePostgres {
    $lines = @(docker.exe compose ps --format json 2>$null | Where-Object { $_.Trim() })
    foreach ($line in $lines) {
        try {
            $item = $line | ConvertFrom-Json
            if ($item.Service -eq 'postgres') { return $item }
        } catch { continue }
    }
    return $null
}

$pg = Get-ComposePostgres
if ($null -eq $pg) {
    Write-Host "[start] Creating PostgreSQL container via docker compose (existing volume preserved)..."
    if ((Invoke-Native -FilePath $dockerCmd -Arguments @('compose', 'up', '-d', '--no-rebuild', 'postgres')) -ne 0) {
        throw "Failed to start PostgreSQL via docker compose."
    }
} elseif ($pg.State -ne 'running') {
    Write-Host "[start] Starting existing PostgreSQL container..."
    if ((Invoke-Native -FilePath $dockerCmd -Arguments @('compose', 'start', 'postgres')) -ne 0) {
        throw "Failed to start existing PostgreSQL container."
    }
} else {
    Write-Host "[start] Reusing running PostgreSQL container $($pg.Name)."
}

$pgDeadline = (Get-Date).AddSeconds($TimeoutSec)
$pgHealthy = $false
while ((Get-Date) -lt $pgDeadline) {
    $pg = Get-ComposePostgres
    if ($null -ne $pg -and $pg.State -eq 'running' -and $pg.Health -eq 'healthy') {
        $pgHealthy = $true
        break
    }
    Start-Sleep -Seconds 2
}
if (-not $pgHealthy) { throw "PostgreSQL did not become healthy within $TimeoutSec seconds." }
Write-Host "[start] PostgreSQL: healthy"

# ---------------------------------------------------------------------------
# 2. Kubernetes read-only health check (resources are never modified)
# ---------------------------------------------------------------------------

if ($null -ne $kubectlCmd) {
    $ctxRaw = & $kubectlCmd config current-context 2>$null
    $ctx = if ($ctxRaw) { ($ctxRaw -join '').Trim() } else { '' }
    if ($LASTEXITCODE -eq 0 -and $ctx) {
        Write-Host "[start] Kubernetes context: $ctx (read-only checks)"
        & $kubectlCmd -n monitoring get deploy prometheus grafana --no-headers 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[start] Warning: monitoring namespace / deployments not ready or not present."
        }
        & $kubectlCmd -n default get pvc aiforge-model-artifacts --no-headers 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[start] Warning: PVC aiforge-model-artifacts not found in namespace default."
        }
    } else {
        Write-Host "[start] Warning: no reachable Kubernetes context; serving/monitoring may be degraded."
    }
} else {
    Write-Host "[start] Warning: kubectl.exe not found; skipping Kubernetes checks and port-forwards."
}

# ---------------------------------------------------------------------------
# 3. Alembic migrations against PostgreSQL (blocking)
# ---------------------------------------------------------------------------

if (-not $SkipMigrations) {
    Write-Host "[start] Running Alembic upgrade head against PostgreSQL..."
    if ((Invoke-Native -FilePath $alembic -Arguments @('upgrade', 'head') -WorkingDirectory $ServicesDir) -ne 0) {
        throw "Alembic migration failed. Startup aborted before launching FastAPI."
    }
    Write-Host "[start] Alembic: up to date"
} else {
    Write-Host "[start] Skipping Alembic migrations (-SkipMigrations)."
}

# ---------------------------------------------------------------------------
# 4. MLflow server (only when the configured tracking URI requires HTTP :5000)
# ---------------------------------------------------------------------------

$trackingUri = Get-EnvValue 'AIFORGE_MLFLOW_TRACKING_URI'
if ($trackingUri -match '^https?://(127\.0\.0\.1|localhost):5000(?:[/]|$)') {
    if (-not (Ensure-PortForService -Registry $registry -Name 'mlflow' -Port 5000 -Description 'MLflow server')) {
        throw "Port 5000 is required by the configured MLflow tracking URI but is occupied."
    }
    if (-not (Test-Path -LiteralPath $mlflowExe)) {
        throw "HTTP MLflow tracking URI requires $mlflowExe, which is missing."
    }
    $existing = Get-RegisteredProcess -Registry $registry -Name 'mlflow'
    if ($null -eq $existing) {
        $listeners = @(Get-PortProcesses -Port 5000)
        if ($listeners.Count -eq 0) {
            $mlflowDb = Join-Path $ServicesDir 'mlflow.db'
            $mlflowArtifacts = Join-Path $ServicesDir 'mlruns'
            $sqliteUri = 'sqlite:///' + ($mlflowDb -replace '\\', '/')
            $mlflowArgs = @(
                'server',
                '--backend-store-uri', "`"$sqliteUri`"",
                '--default-artifact-root', "`"$mlflowArtifacts`"",
                '--host', '127.0.0.1',
                '--port', '5000'
            )
            Start-TrackedProcess -Registry $registry -Name 'mlflow' -FilePath $mlflowExe `
                -Arguments $mlflowArgs -WorkingDirectory $ServicesDir `
                -Token 'server --backend-store-uri' -LogPrefix 'mlflow' | Out-Null
            Write-Host "[start] MLflow server: launched on 127.0.0.1:5000 (existing services/mlflow.db and services/mlruns)"
        }
    } else {
        Write-Host "[start] Reusing MLflow server (managed PID $($existing.ProcessId))."
    }
    if (-not (Wait-ForHttp -Url 'http://127.0.0.1:5000/health' -Seconds 45)) {
        throw "MLflow server did not become ready. See $LogDir\mlflow.err.log"
    }
    Write-Host "[start] MLflow server: healthy"
} else {
    Write-Host "[start] MLflow: local/file tracking store configured; no MLflow server started."
}

# ---------------------------------------------------------------------------
# 5. Kubernetes port-forwards (idempotent; only script-launched ones are tracked)
# ---------------------------------------------------------------------------

if (-not $SkipK8sPortForwards -and $null -ne $kubectlCmd) {
    $forwards = @(
        [ordered]@{
            Name = 'prometheus-forward'; Port = 9090; Svc = 'svc/prometheus';
            Url = 'http://127.0.0.1:9090/-/ready'; Required = $true
        },
        [ordered]@{
            Name = 'grafana-forward'; Port = 3000; Svc = 'svc/grafana';
            Url = 'http://127.0.0.1:3000/api/health'; Required = $false
        }
    )
    foreach ($f in $forwards) {
        $listeners = @(Get-PortProcesses -Port $f.Port)
        if ($listeners.Count -gt 0) {
            $existing = Get-RegisteredProcess -Registry $registry -Name $f.Name
            if ($null -ne $existing) {
                Write-Host "[start] Reusing $($f.Svc) port-forward (managed PID $($existing.ProcessId))."
                continue
            }
            $matching = @($listeners | Where-Object {
                $_.CommandLine -like "*port-forward*$($f.Svc) $($f.Port):$($f.Port)*"
            })
            if ($matching.Count -gt 0) {
                Write-Host "[start] Reusing pre-existing $($f.Svc) port-forward (PID $($matching[0].ProcessId)); not tracking it."
                continue
            }
            Write-Host "[start] Warning: port $($f.Port) is in use by an unrelated process; skipping $($f.Svc) port-forward."
            continue
        }
        $argLine = @('-n', 'monitoring', 'port-forward', $f.Svc, "$($f.Port):$($f.Port)")
        Start-TrackedProcess -Registry $registry -Name $f.Name -FilePath $kubectlCmd `
            -Arguments $argLine -WorkingDirectory $RepoRoot `
            -Token "-n monitoring port-forward $($f.Svc) $($f.Port):$($f.Port)" `
            -LogPrefix $f.Name | Out-Null
        if (Wait-ForHttp -Url $f.Url -Seconds 20) {
            Write-Host "[start] $($f.Svc) port-forward: ready on 127.0.0.1:$($f.Port)"
        } else {
            Write-Host "[start] Warning: $($f.Svc) port-forward started but $($f.Url) is not responding yet."
        }
    }
}

# ---------------------------------------------------------------------------
# 6. FastAPI backend (single instance, from services/, 0.0.0.0:8000)
# ---------------------------------------------------------------------------

if (-not (Ensure-PortForService -Registry $registry -Name 'api' -Port 8000 -Description 'FastAPI backend')) {
    throw "Port 8000 is occupied by an unmanaged process. Stop the duplicate API manually before starting."
}
$existingApi = Get-RegisteredProcess -Registry $registry -Name 'api'
if ($null -eq $existingApi) {
    $apiArgs = @('api.main:app', '--host', '0.0.0.0', '--port', '8000', '--reload')
    Start-TrackedProcess -Registry $registry -Name 'api' -FilePath $uvicorn `
        -Arguments $apiArgs -WorkingDirectory $ServicesDir `
        -Token 'api.main:app --host 0.0.0.0 --port 8000' -LogPrefix 'api' | Out-Null
    Write-Host "[start] FastAPI: launched from services/ (managed PID recorded)"
} else {
    Write-Host "[start] Reusing FastAPI backend (managed PID $($existingApi.ProcessId))."
}
$apiReady = Wait-ForHttp -Url 'http://127.0.0.1:8000/api/health' -Seconds 60 -Validator {
    param($body)
    try { return (($body | ConvertFrom-Json).database -eq 'ok') } catch { return $false }
}
if (-not $apiReady) {
    throw "FastAPI /api/health did not report database=ok. See $LogDir\api.err.log"
}
Write-Host "[start] FastAPI: healthy (http://127.0.0.1:8000/api/health)"

# ---------------------------------------------------------------------------
# 7. Vite frontend
# ---------------------------------------------------------------------------

if (-not $SkipFrontend) {
    if (-not (Ensure-PortForService -Registry $registry -Name 'frontend' -Port 5173 -Description 'Vite frontend')) {
        throw "Port 5173 is occupied by an unmanaged process. Stop it manually or use -SkipFrontend."
    }
    $existingFrontend = Get-RegisteredProcess -Registry $registry -Name 'frontend'
    if ($null -eq $existingFrontend) {
        $cmdExe = Join-Path $env:WINDIR 'System32\cmd.exe'
        $frontendArgs = @('/c', "`"$npmCmd`" run dev -- --host 127.0.0.1 --port 5173")
        Start-TrackedProcess -Registry $registry -Name 'frontend' -FilePath $cmdExe `
            -Arguments $frontendArgs -WorkingDirectory $FrontendDir `
            -Token 'npm.cmd' -LogPrefix 'frontend' | Out-Null
        Write-Host "[start] Vite frontend: launched from frontend/"
    } else {
        Write-Host "[start] Reusing Vite frontend (managed PID $($existingFrontend.ProcessId))."
    }
    if (-not (Wait-ForHttp -Url 'http://127.0.0.1:5173' -Seconds 45)) {
        throw "Vite frontend did not become ready. See $LogDir\frontend.err.log"
    }
    Write-Host "[start] Frontend: ready (http://127.0.0.1:5173)"
}

Write-Host ""
Write-Host "[start] AIForge is ready:"
Write-Host "  Frontend:  http://127.0.0.1:5173"
Write-Host "  API:       http://127.0.0.1:8000/docs"
Write-Host "  Health:    http://127.0.0.1:8000/api/health"
Write-Host "  Postgres:  127.0.0.1:$pgPort (existing volume aiforge_postgres_data preserved)"
Write-Host "  Managed PIDs and logs: $RuntimeDir"
Write-Host "  Run .\status.ps1 for details or .\stop.ps1 to stop AIForge-managed processes."
