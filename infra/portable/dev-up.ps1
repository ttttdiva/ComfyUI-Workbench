<##
.SYNOPSIS
  Start the loopback fake ComfyUI boundary used by Foundation development.

.DESCRIPTION
  The script owns only the process recorded in its PID state file. It never
  searches for or terminates processes by name, wildcard, or port owner. If a
  different process already owns the requested port, startup fails and leaves
  that process untouched.
##>
[CmdletBinding()]
param(
  [Alias('Host')]
  [string]$BindHost = '127.0.0.1',
  [ValidateRange(1, 65535)]
  [int]$Port = 8188,
  [ValidateRange(0, 3600)]
  [double]$DelaySeconds = 0.05,
  [string]$PidFile = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))

function Resolve-RepoPath([string]$Path, [string]$Label) {
  $candidate = [IO.Path]::GetFullPath($Path)
  $root = $RepoRoot.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
  $prefix = $root + [IO.Path]::DirectorySeparatorChar
  if (($candidate -ne $root) -and (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase))) {
    throw "$Label must resolve under the Workbench repository"
  }
  return $candidate
}

if ($BindHost -notin @('127.0.0.1', 'localhost', '::1')) {
  throw 'Host must be loopback (127.0.0.1, localhost, or ::1)'
}

$serverPath = Resolve-RepoPath (Join-Path $RepoRoot 'tests/fake_comfy/server.py') 'fake server path'
if (-not (Test-Path -LiteralPath $serverPath -PathType Leaf)) {
  throw "fake server not found: $serverPath"
}

$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $pythonCommand) {
  throw 'python command was not found; install Python before running dev-up.ps1'
}
$pythonPath = [IO.Path]::GetFullPath($pythonCommand.Source)

if ([string]::IsNullOrWhiteSpace($PidFile)) {
  $PidFile = Join-Path $RepoRoot '.runtime/foundation/fake-comfy.pid.json'
}
$pidPath = Resolve-RepoPath $PidFile 'PID file'
$pidDirectory = Split-Path -Parent $pidPath
New-Item -ItemType Directory -Force -Path $pidDirectory | Out-Null
$logDirectory = Resolve-RepoPath (Join-Path $RepoRoot 'artifacts/foundation') 'artifact directory'
New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
$stdoutPath = Join-Path $logDirectory 'fake-comfy.stdout.log'
$stderrPath = Join-Path $logDirectory 'fake-comfy.stderr.log'

function Get-ManagedProcess([int]$ProcessId, [string]$ExpectedPython, [string]$ExpectedServer) {
  if ($ProcessId -le 0) { return $null }
  $process = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction SilentlyContinue
  if ($null -eq $process) { return $null }
  $actualPython = if ($process.ExecutablePath) { [IO.Path]::GetFullPath([string]$process.ExecutablePath) } else { '' }
  $commandLine = [string]$process.CommandLine
  $normalisedCommand = $commandLine.Replace('/', '\')
  $normalisedServer = $ExpectedServer.Replace('/', '\')
  if (($actualPython -ne $ExpectedPython) -or ($normalisedCommand.IndexOf($normalisedServer, [StringComparison]::OrdinalIgnoreCase) -lt 0)) {
    return $null
  }
  return $process
}

# Reuse a live process only when its executable and script path match exactly.
if (Test-Path -LiteralPath $pidPath -PathType Leaf) {
  try {
    $saved = Get-Content -LiteralPath $pidPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $savedPid = [int]$saved.pid
    if ((Get-ManagedProcess $savedPid $pythonPath $serverPath) -ne $null) {
      Write-Output ("already running pid={0} host={1} port={2}" -f $savedPid, $saved.host, $saved.port)
      exit 0
    }
  } catch {
    # A stale or malformed state file is removed only after its path was
    # resolved under the repo root; no process is touched in this branch.
  }
  Remove-Item -LiteralPath $pidPath -Force
}

# Protect an existing ComfyUI (or any other service) on the requested port.
$listeners = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
if ($listeners.Count -gt 0) {
  $owners = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
  $ownerText = ($owners -join ',')
  throw "port $Port is already listening (process $ownerText); existing process was not stopped"
}

$arguments = @($serverPath, '--host', $BindHost, '--port', [string]$Port, '--delay', [string]$DelaySeconds)
$started = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory $RepoRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
Start-Sleep -Milliseconds 150
$managed = Get-ManagedProcess $started.Id $pythonPath $serverPath
if ($null -eq $managed) {
  throw "started process $($started.Id) failed path validation; it was not stopped automatically"
}

$state = [ordered]@{
  schema_version = '1.0'
  pid = [int]$started.Id
  host = $BindHost
  port = [int]$Port
  process_path = $pythonPath
  script_path = $serverPath
  started_at = [DateTime]::UtcNow.ToString('o')
}
$state | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $pidPath -Encoding UTF8
Write-Output ("started fake ComfyUI pid={0} url=http://{1}:{2}" -f $started.Id, $BindHost, $Port)
