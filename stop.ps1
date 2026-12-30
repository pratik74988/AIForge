# AIForge unified local stop (Windows / PowerShell)
# Stops ONLY processes launched by start.ps1 and stops the Compose PostgreSQL container.
# Never deletes Kubernetes resources, PVCs, InferenceServices, containers, or volumes.
[CmdletBinding()]
param(
    [switch]$KeepPostgres,
    [int]$TimeoutSec = 20
)

$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$PidFile = Join-Path $RepoRoot '.aiforge\pids.json'

function Load-PidRegistry {
    if (-not (Test-Path -LiteralPath $PidFile)) { return @{} }
    try {
        $parsed = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        $map = @{}
        foreach ($prop in $parsed.PSObject.Properties) { $map[$prop.Name] = $prop.Value }
        return $map
    } catch {
        Write-Host "[stop] Warning: could not read managed PID registry $PidFile"
        return @{}
    }
}

function Save-PidRegistry {
    param([hashtable]$Registry)
    $Registry | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $PidFile -Encoding UTF8
}

function Get-ProcessTreeIds {
    param([int]$RootPid)
    $all = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $childrenByParent = @{}
    foreach ($p in $all) {
        $key = [string]$p.ParentProcessId
        if (-not $childrenByParent.ContainsKey($key)) {
            $childrenByParent[$key] = [System.Collections.Generic.List[int]]::new()
        }
        $childrenByParent[$key].Add([int]$p.ProcessId)
    }
    $queue = [System.Collections.Generic.Queue[int]]::new()
    $queue.Enqueue($RootPid)
    $seen = [System.Collections.Generic.HashSet[int]]::new()
    while ($queue.Count -gt 0) {
        $current = $queue.Dequeue()
        if (-not $seen.Add($current)) { continue }
        if ($childrenByParent.ContainsKey([string]$current)) {
            foreach ($child in $childrenByParent[[string]$current]) { $queue.Enqueue($child) }
        }
    }
    return @($seen)
}

Write-Host "[stop] Stopping AIForge-managed processes"
$registry = Load-PidRegistry

if ($registry.Count -eq 0) {
    Write-Host "[stop] No AIForge-managed processes recorded."
} else {
    foreach ($name in @($registry.Keys)) {
        $entry = $registry[$name]
        $rootPid = [int]$entry.Pid
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue
        if ($null -eq $proc) {
            Write-Host "[stop] $name (PID $rootPid): already stopped."
            $registry.Remove($name)
            continue
        }
        # Verify the PID still belongs to the process start.ps1 launched before stopping it.
        if ($proc.CommandLine -notlike "*$($entry.Token)*") {
            Write-Host "[stop] $name (PID $rootPid): PID was reused by another process; skipping for safety."
            $registry.Remove($name)
            continue
        }
        $tree = @(Get-ProcessTreeIds -RootPid $rootPid | Where-Object { $_ -ne $rootPid })
        foreach ($childPid in $tree) {
            Stop-Process -Id $childPid -Force -ErrorAction SilentlyContinue
        }
        Stop-Process -Id $rootPid -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 400
        if (Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue) {
            Stop-Process -Id $rootPid -Force -ErrorAction SilentlyContinue
        }
        Write-Host "[stop] $name (PID $rootPid): stopped."
        $registry.Remove($name)
    }
    Save-PidRegistry -Registry $registry
}

if (-not $KeepPostgres) {
    $dockerCmd = (Get-Command docker.exe -ErrorAction SilentlyContinue)
    if ($null -ne $dockerCmd) {
        $lines = @(docker.exe compose ps --format json 2>$null | Where-Object { $_.Trim() })
        $hasPostgres = $false
        foreach ($line in $lines) {
            try {
                if (($line | ConvertFrom-Json).Service -eq 'postgres') { $hasPostgres = $true }
            } catch { continue }
        }
        if ($hasPostgres) {
            Write-Host "[stop] Stopping PostgreSQL container (data volume aiforge_postgres_data preserved)..."
            $ErrorActionPreference = 'Continue'
            try { & $dockerCmd.Source compose stop postgres | Out-Host } finally { $ErrorActionPreference = 'Stop' }
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[stop] Warning: docker compose stop postgres returned exit code $LASTEXITCODE"
            }
        } else {
            Write-Host "[stop] No Compose PostgreSQL container found."
        }
    } else {
        Write-Host "[stop] Warning: docker.exe not found; PostgreSQL container was not stopped."
    }
} else {
    Write-Host "[stop] Keeping PostgreSQL running (-KeepPostgres)."
}

Write-Host ""
Write-Host "[stop] Done. Kubernetes resources, PVCs, InferenceServices, Prometheus/Grafana deployments,"
Write-Host "       existing port-forwards, PostgreSQL data, MLflow data and deployed models were not modified."
