<##
.SYNOPSIS
  Stop only the fake ComfyUI process owned by dev-up.ps1.

.DESCRIPTION
  The PID file and process command line are validated before Stop-Process is
  called. No process-name, wildcard, taskkill, or port-wide termination is
  used; an existing ComfyUI process is therefore never stopped accidentally.
##>
[CmdletBinding(SupportsShouldProcess)]
param([string]$PidFile = '')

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

if ([string]::IsNullOrWhiteSpace($PidFile)) {
  $PidFile = Join-Path $RepoRoot '.runtime/foundation/fake-comfy.pid.json'
}
$pidPath = Resolve-RepoPath $PidFile 'PID file'
if (-not (Test-Path -LiteralPath $pidPath -PathType Leaf)) {
  Write-Output 'not running (PID file does not exist)'
  exit 0
}

try {
  $saved = Get-Content -LiteralPath $pidPath -Raw -Encoding UTF8 | ConvertFrom-Json
  $savedPid = [int]$saved.pid
  $expectedPython = [IO.Path]::GetFullPath([string]$saved.process_path)
  $expectedServer = Resolve-RepoPath ([string]$saved.script_path) 'server path'
} catch {
  throw 'PID file is malformed or contains an invalid path; refusing to stop any process'
}

if (-not (Test-Path -LiteralPath $expectedPython -PathType Leaf) -or -not (Test-Path -LiteralPath $expectedServer -PathType Leaf)) {
  throw 'PID file executable or server path no longer exists; refusing to stop any process'
}
$process = Get-CimInstance Win32_Process -Filter "ProcessId=$savedPid" -ErrorAction SilentlyContinue
if ($null -eq $process) {
  Remove-Item -LiteralPath $pidPath -Force
  Write-Output 'stale PID file removed; no process was running'
  exit 0
}
$actualPython = if ($process.ExecutablePath) { [IO.Path]::GetFullPath([string]$process.ExecutablePath) } else { '' }
$commandLine = ([string]$process.CommandLine).Replace('/', '\')
$normalisedServer = $expectedServer.Replace('/', '\')
if (($actualPython -ne $expectedPython) -or ($commandLine.IndexOf($normalisedServer, [StringComparison]::OrdinalIgnoreCase) -lt 0)) {
  throw "PID $savedPid does not match the recorded fake server; refusing to stop any process"
}

if ($PSCmdlet.ShouldProcess("PID $savedPid", 'Stop managed fake ComfyUI process')) {
  Stop-Process -Id $savedPid -Force
  Wait-Process -Id $savedPid -Timeout 5 -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $pidPath -Force
  Write-Output "stopped fake ComfyUI pid=$savedPid"
}
