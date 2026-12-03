<##
.SYNOPSIS
  Generation Studio production launcher for Windows.

.DESCRIPTION
  This is the only process orchestrator used by the root setup/run/stop
  wrappers.  It deliberately keeps runtime configuration, PID ownership, and
  logs below ``runtime/generation-studio`` (which is ignored by Git).  A PID is
  acted on only after the executable and a component-specific command-line
  marker have been checked.  In particular, stop never kills a port owner or
  a process by name, and it never touches AoiTalk's PostgreSQL service on
  port 5432.

  ``setup`` prepares dependencies and stable local configuration.  It does
  not start a service.  ``start`` (the default) performs the runtime checks,
  applies Alembic, starts/reuses loopback services and exposes Caddy HTTPS
  port 6003 (authenticated) and port 6013 (direct, private-peer only).
  ``stop`` stops only components recorded as owned by this
  launcher.  ``status`` is read-only.
  ``restart-apps`` は queue の空確認後、所有 API / direct API / worker のみを停止し、
  Alembic 適用後に再起動する。その他のサービスと supervisor は維持する。
  ``restart-worker`` は active Run がない場合だけ所有workerへ設定を反映する。
  ``restart-comfy`` は active Run と ComfyUI queue が空の場合だけ所有ComfyUIへ
  補助モデルパス設定を反映する。明示したGPU handoff窓で使用し、新規submitとの
  原子的な遮断は保証しない。
  API / migration / 他serviceは操作しない。
  ``api-start-existing`` は backup-db mode の既存 PostgreSQL に対して、
  migration / bootstrap / worker / 他serviceを実行せずAPIだけを復旧する。
##>
[CmdletBinding()]
param(
    # ``supervise`` is an internal action used only by the independent visible
    # control process.  It deliberately does not start any service; the
    # parent ``start`` action owns startup and this child reads operator input
    # only after the startup lock has been released.
    [ValidateSet('setup', 'start', 'restart-apps', 'restart-api-graceful', 'restart-direct-api', 'resume-api', 'restart-worker', 'restart-comfy', 'recover-comfy-h3-old', 'recover-comfy-qwen-image21-old', 'api-start-existing', 'local-start', 'local-stop', 'local-status', 'stop', 'status', 'supervise', 'watch-control', 'backup-db-start', 'backup-db-stop')]
    [string]$Action = 'start',
    [switch]$NoBrowser,
    # Normal startup launches a separate operator-visible control process after
    # the owned services have been launched.  CI/detached callers must opt out
    # explicitly so they never spawn or wait for console input.
    [switch]$NonInteractive,
    # Internal marker used by the independent control process when the parent
    # reports a startup failure.  It is deliberately a switch rather than a
    # free-form message so command-line paths/secrets cannot reach the
    # visible control surface.
    [switch]$StartupFailed,
    # Internal watchdog target. Used only by the hidden watch-control action.
    [int]$ControlPid = 0,
    # 明示するworker project選択。restart-workerだけが受け付け、runtime
    # configやprocessを変更する前にmembershipを検証する。
    [string]$WorkerProjectId = '',
    [switch]$UpdateH3Hook,
    [switch]$H3MaintenanceConfirmed,
    [switch]$UpdateQwenImage21Hook,
    [switch]$QwenImage21MaintenanceConfirmed
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($UpdateH3Hook -and $Action -ne 'restart-comfy') { throw 'H3 更新 switch は restart-comfy 専用です' }
if ($H3MaintenanceConfirmed -and $Action -notin @('restart-comfy','recover-comfy-h3-old')) { throw 'H3 確認 switch が不正です' }
if ($UpdateQwenImage21Hook -and $Action -ne 'restart-comfy') { throw 'Qwen 更新 switch は restart-comfy 専用です' }
if ($QwenImage21MaintenanceConfirmed -and $Action -notin @('restart-comfy','recover-comfy-qwen-image21-old')) { throw 'Qwen 確認 switch が不正です' }
if ($UpdateH3Hook -and $UpdateQwenImage21Hook) { throw 'H3 更新と Qwen 更新の同時指定はできません' }

$RepoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$RuntimeRoot = Join-Path $RepoRoot 'runtime/generation-studio'
$StatePath = Join-Path $RuntimeRoot 'runtime.json'
# Credential-free direct entry.  The direct Caddy site is the only proxy to
# the direct API listener; the authenticated public site (:6003) keeps
# proxying to the public API (:8000).  infra/caddy/Caddyfile uses the same
# literals and tests/launcher/test_entry_routing_contract.py pins them.
$DirectApiHost = '127.0.0.1'
$DirectApiPort = 8001
$DirectSitePort = 6013
$ConfigPath = Join-Path $RuntimeRoot 'config.json'
$ComfySupplementaryPathsPath = Join-Path $RuntimeRoot 'comfy-extra-model-paths.yaml'
$FingerprintPath = Join-Path $RuntimeRoot 'frontend-fingerprint.json'
$LogRoot = Join-Path $RuntimeRoot 'logs'
$BinRoot = Join-Path $RuntimeRoot 'bin'
$PostgresRoot = Join-Path $RuntimeRoot 'postgres'
$CasRoot = Join-Path $RuntimeRoot 'cas'
$IibDefaultRoot = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $RepoRoot) '82_Infinite-Image-Browsing'))
$BackupOrchestratorDefaultRoot = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $RepoRoot) '58_BackupOrchestrator'))
$GeneratedExportDefaultRoot = [IO.Path]::GetFullPath((Join-Path ([IO.Path]::GetPathRoot($RepoRoot)) 'AI\generated'))
$LockPath = Join-Path $RuntimeRoot 'launcher.lock'
$StopRequestPath = Join-Path $RuntimeRoot 'stop.request'
$BodyRepairSam3dModelId = 'sam_3d_body_dinov3_int8_convrot.safetensors'

# The local planner is a server-owned llama.cpp profile.  Keep the selected
# file, model root, and binary explicit here instead of scanning a host model
# directory or accepting a browser-provided path.  These values mirror the
# normal Qwen profile registered by the Python runtime.
$LocalLlmDefaultProfileId = 'qwen3.8-27b'
$LocalLlmDefaultModelFile = 'Qwen3.8-27B-UD-Q4_K_XL.gguf'
$LocalLlmDefaultModelRoot = 'D:\AI\models\Hot\llm\Qwen3.8-27B'
$LocalLlmDefaultModelPath = Join-Path $LocalLlmDefaultModelRoot $LocalLlmDefaultModelFile
$LocalLlmDefaultHfRepo = 'unsloth/Qwen3.8-27B-GGUF'
$LocalLlmDefaultSourceUrl = 'https://huggingface.co/unsloth/Qwen3.8-27B-GGUF'
$LocalLlmDefaultLlamaCppMinVersion = 'b10405'
$LocalLlmDefaultServerPath = Join-Path $BinRoot 'llama.cpp/b10405-cuda13.3/llama-server.exe'
$LegacyDefaultLlmProvider = 'deepinfra'
$LegacyDefaultLlmModel = 'deepseek-ai/DeepSeek-V4-Flash-0731'

# These are the only legacy Heretic paths that the launcher may migrate.  A
# matching profile/file alone is not enough: an arbitrary operator-selected
# Heretic root must remain untouched.  The current runtime config may carry a
# stale Heretic directory under the Hot model root, while older generated
# configs used D:\AI\models\llm and a direct file path.
$LegacyHereticModelFile = 'Qwen3.8-27B-Heretic-Q4_K_M.gguf'
$LegacyHereticKnownModelRoots = @(
    'D:\AI\models\llm',
    'D:\AI\models\Hot\llm\Qwen3.8-27B-Heretic'
)
$LegacyHereticKnownModelPaths = @(
    'D:\AI\models\llm\Qwen3.8-27B-Heretic-Q4_K_M.gguf',
    'D:\AI\models\Hot\llm\Qwen3.8-27B-Heretic',
    'D:\AI\models\Hot\llm\Qwen3.8-27B-Heretic\Qwen3.8-27B-Heretic-Q4_K_M.gguf'
)

# Provider values have one human-maintained source: the root .env.
$ProviderEnvironmentNames = @(
    'NOVELAI_PERSISTENT_API_TOKEN', 'OPENAI_API_KEY', 'GEMINI_API_KEY',
    'DEEPINFRA_API_KEY', 'MINIMAX_H3_V2_API_KEY', 'AI_GATEWAY_API_KEY',
    'BFL_API_KEY', 'FAL_KEY', 'COMFY_API_KEY'
)

# AoiTalk delivery has one canonical root whitelist. The root .env parser
# still imports every valid non-VITE key, but only the public API may opt into
# this exact set. Credential and identity data are passed as owner-managed
# file references; raw values are never copied into a child environment.
$AoiTalkEnvironmentNames = @(
    'GENERATION_STUDIO_AOITALK_AUTH_ENABLED',
    'GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED',
    'GENERATION_STUDIO_AOITALK_AUTH_ISSUER',
    'GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID',
    'GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE',
    'GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI',
    'GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE',
    'GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE',
    'GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH'
)
$AoiTalkRequiredEnvironmentNames = @(
    'GENERATION_STUDIO_AOITALK_AUTH_ISSUER',
    'GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID',
    'GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE',
    'GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI',
    'GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE',
    'GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE'
)
$script:RootAoiTalkEnvironment = @{}
foreach ($name in $AoiTalkEnvironmentNames) { $script:RootAoiTalkEnvironment[$name] = '' }

function New-AoiTalkDisabledEnvironment {
    $environment = @{}
    foreach ($name in $AoiTalkEnvironmentNames) {
        $environment[$name] = if ($name -eq 'GENERATION_STUDIO_AOITALK_AUTH_ENABLED') { 'false' } else { '' }
    }
    return $environment
}

function Import-RootEnvironment {
    # A deliberately small, literal KEY=value format: UTF-8/BOM, comments,
    # optional export and single/double quotes. Never evaluate shell expressions,
    # expand variables, print values, or write another credential file.
    # Reset both the process boundary and the published snapshot before
    # parsing.  A failed or repeated import must never retain an earlier
    # secret or consult the caller's AOI_* environment values.
    $script:RootAoiTalkEnvironment = New-AoiTalkDisabledEnvironment
    foreach ($name in $AoiTalkEnvironmentNames) {
        $disabledValue = if ($name -eq 'GENERATION_STUDIO_AOITALK_AUTH_ENABLED') { 'false' } else { '' }
        [Environment]::SetEnvironmentVariable($name, $disabledValue, 'Process')
    }
    $values = @{}
    foreach ($name in $ProviderEnvironmentNames) { $values[$name] = '' }
    foreach ($entry in (New-AoiTalkDisabledEnvironment).GetEnumerator()) { $values[$entry.Key] = [string]$entry.Value }
    $path = Join-Path $RepoRoot '.env'
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $seen = @{}
        $lineNumber = 0
        foreach ($line in [IO.File]::ReadAllLines($path, [Text.Encoding]::UTF8)) {
            $lineNumber += 1
            if ($line -match '^\s*(?:#.*)?$') { continue }
            if ($line -notmatch '^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
                throw "Invalid root .env syntax at line $lineNumber; use KEY=value."
            }
            $name = $Matches[1]
            $raw = $Matches[2].Trim()
            if ($name.StartsWith('VITE_', [StringComparison]::OrdinalIgnoreCase)) {
                throw "Root .env is server-side only; VITE_ entries are not supported (line $lineNumber)."
            }
            if ($seen.ContainsKey($name)) { throw "Duplicate root .env entry at line $lineNumber." }
            $seen[$name] = $true
            if ($raw.StartsWith('"') -or $raw.StartsWith("'")) {
                if ($raw -notmatch '^(?:"([^"]*)"|''([^'']*)'')\s*(?:#.*)?$') {
                    throw "Invalid root .env quoting at line $lineNumber; use one literal line per value."
                }
                $value = if ($raw.StartsWith('"')) { $Matches[1] } else { $Matches[2] }
            } else {
                $value = ($raw -replace '\s+#.*$', '').Trim()
            }
            if ($value.IndexOf([char]0) -ge 0) { throw "Invalid root .env value at line $lineNumber." }
            $values[$name] = $value
        }
    }
    # Publish the exact AOI root snapshot only after the complete file has been
    # parsed.  Missing/blank entries intentionally disable the adapter rather
    # than falling back to a value from the caller's shell or machine settings.
    $aoiSnapshot = @{}
    foreach ($name in $AoiTalkEnvironmentNames) { $aoiSnapshot[$name] = [string]$values[$name] }
    $script:RootAoiTalkEnvironment = $aoiSnapshot
    # Missing/blank provider entries intentionally disable that provider rather
    # than falling back to a value from the caller's shell or machine settings.
    foreach ($name in $values.Keys) {
        [Environment]::SetEnvironmentVariable($name, [string]$values[$name], 'Process')
    }
}

function Get-AoiTalkRootEnvironment {
    # Only the snapshot produced by Import-RootEnvironment is authoritative.
    # This function deliberately never reads the ambient process environment.
    $environment = New-AoiTalkDisabledEnvironment
    if ($null -ne $script:RootAoiTalkEnvironment) {
        foreach ($name in $AoiTalkEnvironmentNames) {
            if ($script:RootAoiTalkEnvironment.ContainsKey($name)) {
                $environment[$name] = [string]$script:RootAoiTalkEnvironment[$name]
            }
        }
    }
    return $environment
}

function Get-AoiTalkPublicEnvironment {
    # This is the only explicit opt-in map for the public API.  The launcher
    # checks delivery completeness only; AoiTalkAuthConfig.from_env remains
    # authoritative for issuer, URI, audience, and identity semantics.
    # All launcher failures use a fixed message so values never enter output.
    $invalidMessage = 'AoiTalk auth configuration is invalid; adapter remains disabled'
    $source = Get-AoiTalkRootEnvironment
    $enabled = ([string]$source['GENERATION_STUDIO_AOITALK_AUTH_ENABLED']).Trim().ToLowerInvariant()
    if ([string]::IsNullOrWhiteSpace($enabled) -or $enabled -in @('0', 'false', 'no', 'off')) {
        return New-AoiTalkDisabledEnvironment
    }
    if ($enabled -notin @('1', 'true', 'yes', 'on')) { throw $invalidMessage }

    foreach ($name in $AoiTalkRequiredEnvironmentNames) {
        $value = [string]$source[$name]
        if ([string]::IsNullOrWhiteSpace($value) -or $value -match '[\x00-\x1F\x7F]') {
            throw $invalidMessage
        }
    }
    $entryPath = [string]$source['GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH']
    if ([string]::IsNullOrWhiteSpace($entryPath)) { $entryPath = '/' }

    $public = New-AoiTalkDisabledEnvironment
    $public['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] = 'true'
    foreach ($name in $AoiTalkRequiredEnvironmentNames) { $public[$name] = [string]$source[$name] }
    $public['GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH'] = $entryPath
    # Optional consumer exchange is delivered only to the public receiver.
    # Its boolean semantics remain owned by AoiTalkAuthConfig.from_env.
    $public['GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED'] = [string]$source['GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED']
    return $public
}

function Resolve-RepoPath([string]$Path, [string]$Label) {
    $candidate = [IO.Path]::GetFullPath($Path)
    $root = $RepoRoot.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    $prefix = $root + [IO.Path]::DirectorySeparatorChar
    if (($candidate -ne $root) -and (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase))) {
        throw "$Label must resolve under the Workbench repository"
    }
    return $candidate
}

function Resolve-RuntimePath([string]$Path, [string]$Label) {
    # Runtime-owned resources (notably the PostgreSQL cluster) must remain
    # below runtime/generation-studio.  A repository-relative path alone is
    # not sufficient: a modified config could otherwise point pg_ctl at an
    # arbitrary checked-in directory or another user's data directory.
    if ([string]::IsNullOrWhiteSpace($Path)) { throw "$Label is required" }
    $candidate = Resolve-RepoPath $Path $Label
    $runtime = [IO.Path]::GetFullPath($RuntimeRoot).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    $prefix = $runtime + [IO.Path]::DirectorySeparatorChar
    if (($candidate -eq $runtime) -or (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase))) {
        throw "$Label must resolve under the Workbench runtime directory"
    }
    return $candidate
}

function Test-BackupOrchestratorRuntime([string]$Root, [string]$PythonPath, [string]$EntrypointPath) {
    # The backup child is an explicit sibling runtime, not an arbitrary command
    # found through PATH.  Validate all three paths before exposing the event
    # adapter to the worker, and keep both files below the configured root.
    if ([string]::IsNullOrWhiteSpace($Root) -or
        [string]::IsNullOrWhiteSpace($PythonPath) -or
        [string]::IsNullOrWhiteSpace($EntrypointPath)) { return $false }
    try {
        if (-not [IO.Path]::IsPathRooted($Root) -or
            -not [IO.Path]::IsPathRooted($PythonPath) -or
            -not [IO.Path]::IsPathRooted($EntrypointPath)) { return $false }
        $rootFull = [IO.Path]::GetFullPath($Root)
        $pythonFull = [IO.Path]::GetFullPath($PythonPath)
        $entrypointFull = [IO.Path]::GetFullPath($EntrypointPath)
        $root = Get-Item -LiteralPath $rootFull -Force
        if (-not $root.PSIsContainer -or ([bool]($root.Attributes -band [IO.FileAttributes]::ReparsePoint))) { return $false }
        $prefix = $root.FullName.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
        foreach ($candidate in @($pythonFull, $entrypointFull)) {
            $item = Get-Item -LiteralPath $candidate -Force
            if ($item.PSIsContainer -or ([bool]($item.Attributes -band [IO.FileAttributes]::ReparsePoint))) { return $false }
            if (-not $item.FullName.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { return $false }
        }
        return $true
    } catch {
        return $false
    }
}

function Ensure-Directories {
    foreach ($path in @($RuntimeRoot, $LogRoot, $BinRoot, $CasRoot)) {
        New-Item -ItemType Directory -Force -Path $path | Out-Null
    }
}

function Get-LanSiteHost {
    # Prefer an explicit host/IP for machines with multiple NICs.  Otherwise
    # choose the first non-loopback IPv4 address so a phone can connect to the
    # same URL that Caddy uses for its internal certificate SAN.
    $override = [string]$env:GENERATION_STUDIO_SITE_HOST
    if (-not [string]::IsNullOrWhiteSpace($override)) {
        $override = $override.Trim()
        if ($override -notmatch '^[A-Za-z0-9][A-Za-z0-9.-]*$') { throw 'GENERATION_STUDIO_SITE_HOST must be a hostname or IPv4 address' }
        return $override
    }
    try {
        # Resolve the interface behind the default IPv4 route first, then read
        # its unicast address.  Never use NextHop itself (that is the router's
        # address, not this PC's LAN address).
        $routes = @(Get-NetRoute -AddressFamily IPv4 -DestinationPrefix '0.0.0.0/0' -ErrorAction Stop |
            Sort-Object RouteMetric, InterfaceMetric)
        foreach ($route in $routes) {
            $local = @(Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex ([int]$route.InterfaceIndex) -ErrorAction SilentlyContinue |
                Where-Object { -not $_.SkipAsSource -and $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' }) |
                Select-Object -First 1
            if ($local) { return [string]$local.IPAddress }
        }
        $routed = @(Get-NetIPConfiguration -ErrorAction Stop |
            Where-Object { $_.IPv4DefaultGateway -and $_.IPv4Address } |
            Sort-Object InterfaceIndex)
        foreach ($config in $routed) {
            foreach ($address in @($config.IPv4Address)) {
                $candidate = [string]$address.IPAddress
                if ($candidate -and $candidate -notlike '127.*' -and $candidate -notlike '169.254.*') { return $candidate }
            }
        }
        $addresses = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
            Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' } |
            Sort-Object InterfaceIndex, SkipAsSource)
        if ($addresses.Count -gt 0) { return [string]$addresses[0].IPAddress }
    } catch { }
    try {
        $hostname = [System.Net.Dns]::GetHostName()
        if ($hostname -and $hostname -match '^[A-Za-z0-9][A-Za-z0-9.-]*$') { return $hostname }
    } catch { }
    return 'localhost'
}

function Write-JsonAtomic([string]$Path, [object]$Value) {
    $directory = Split-Path -Parent $Path
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    # Keep both files in the destination directory so the commit can stay on
    # one volume.  File.Replace is used for an existing destination because
    # Move-Item -Force cannot replace a file whose ACL does not grant Delete.
    $temporary = "$Path.$([guid]::NewGuid().ToString('N')).tmp"
    $backup = "$Path.$([guid]::NewGuid().ToString('N')).bak"
    $committed = $false
    try {
        $Value | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $temporary -Encoding UTF8
        if ([IO.File]::Exists($Path)) {
            # The backup path is required by the Windows PowerShell/.NET
            # overload; retain it until the replacement has committed.
            [IO.File]::Replace($temporary, $Path, $backup, $false)
            $committed = $true
        } else {
            try {
                [IO.File]::Move($temporary, $Path)
                $committed = $true
            } catch {
                # A concurrent writer may have created the destination after
                # the existence check.  Retry with the atomic replacement API
                # only when both paths are still present.
                if (-not [IO.File]::Exists($Path) -or -not [IO.File]::Exists($temporary)) { throw }
                [IO.File]::Replace($temporary, $Path, $backup, $false)
                $committed = $true
            }
        }
    } finally {
        # Never leave a partially written JSON file behind.  If Replace failed
        # after moving the old file to its backup, restore that backup rather
        # than deleting the only known-good configuration.
        if ([IO.File]::Exists($temporary)) {
            Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
        }
        if ([IO.File]::Exists($backup)) {
            if (-not [IO.File]::Exists($Path)) {
                try { [IO.File]::Move($backup, $Path) } catch { }
            } elseif ($committed -or [IO.File]::Exists($Path)) {
                Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

function Protect-LocalFile([string]$Path) {
    # ACL hardening is best effort on non-NTFS worktrees.  A failure here does
    # not cause a secret to be printed; the file remains in the Git-ignored
    # runtime directory and is never copied into logs or tracked artifacts.
    try {
        $target = Get-Item -LiteralPath $Path -ErrorAction SilentlyContinue
        # A file must retain Delete/Modify for File.Replace to atomically
        # replace it on the next launcher run.  The grant remains restricted
        # to the current user for launcher runtime files.
        $rights = if ($target -and $target.PSIsContainer) { "${env:USERNAME}:(OI)(CI)(F)" } else { "${env:USERNAME}:(M)" }
        & icacls.exe $Path /inheritance:r /grant:r $rights 2>$null | Out-Null
    } catch {
        Write-Warning 'could not tighten local runtime ACL; keep .runtime on a private workstation'
    }
}

function New-RandomHex([int]$Bytes = 24) {
    $buffer = New-Object byte[] $Bytes
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($buffer) } finally { $rng.Dispose() }
    return ([BitConverter]::ToString($buffer) -replace '-', '').ToLowerInvariant()
}

function New-OpaqueId([string]$Prefix) {
    return "$Prefix$(New-RandomHex 12)"
}

function Get-CommandPath([string[]]$Names) {
    foreach ($name in $Names) {
        $command = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $command) {
            return [IO.Path]::GetFullPath($command.Source)
        }
    }
    return $null
}

function Get-PythonPath {
    $venvPython = Join-Path $RepoRoot '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
        try {
            $version = & $venvPython --version 2>&1
            if ($version -match 'Python\s+3\.13\.') { return [IO.Path]::GetFullPath($venvPython) }
        } catch { }
    }
    # py.exe lets us select the manifest's supported runtime without changing
    # a user's default Python.  Do not silently downgrade to Python 3.10/3.12.
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -ne $py) {
        try {
            $candidate = (& $py.Source -3.13 -c "import sys; print(sys.executable)" 2>$null | Select-Object -Last 1)
            if ($candidate -and (Test-Path -LiteralPath $candidate)) {
                return [IO.Path]::GetFullPath($candidate.Trim())
            }
        } catch { }
    }
    $python = Get-CommandPath @('python.exe', 'python')
    if ($python) {
        try {
            $version = & $python --version 2>&1
            if ($version -match 'Python\s+3\.13\.') { return $python }
        } catch { }
    }
    $uv = Get-CommandPath @('uv.exe', 'uv')
    if ($uv) {
        try {
            $candidate = (& $uv 'python' 'find' '3.13' 2>$null | Select-Object -Last 1)
            if ($candidate -and (Test-Path -LiteralPath $candidate.Trim())) {
                return [IO.Path]::GetFullPath($candidate.Trim())
            }
        } catch { }
    }
    throw 'Python 3.13 was not found; install the project runtime and run setup.bat again'
}

function Get-PnpmPath {
    $path = Get-CommandPath @('pnpm.cmd', 'pnpm.exe', 'pnpm')
    if (-not $path) { throw 'pnpm was not found; install pnpm 8 and run setup.bat again' }
    return $path
}

function Get-CaddyPath {
    $configured = Join-Path $BinRoot 'caddy.exe'
    if (Test-Path -LiteralPath $configured -PathType Leaf) { return [IO.Path]::GetFullPath($configured) }
    $path = Get-CommandPath @('caddy.exe', 'caddy')
    if ($path) { return $path }
    return $null
}

function Quote-ProcessArgument([string]$Value) {
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + $Value.Replace('"', '\"') + '"'
}

function Join-ProcessArguments([string[]]$Arguments) {
    # Windows PowerShell 5 wraps each element passed in an ArgumentList array
    # and can insert spaces inside already-quoted paths.  Supplying one
    # correctly quoted command line avoids that parser trap while retaining
    # support for repository/portable roots containing spaces.
    return (($Arguments | ForEach-Object {
        $value = [string]$_
        if ($value -match '^".*"$') { $value } else { Quote-ProcessArgument $value }
    }) -join ' ')
}

function Get-Config {
    if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
        throw 'runtime configuration is missing; run setup.bat before run.bat'
    }
    try { return Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { throw 'runtime configuration is malformed; run setup.bat to repair it' }
}

function Get-LocalLlmDefaultSettings {
    # Keep this table server-owned and deterministic.  In particular, do not
    # probe or enumerate D:\AI\models at launcher time: a missing configured
    # file must remain an explicit unavailable state rather than selecting a
    # different model behind the operator's back.
    return [ordered]@{
        local_llm_endpoint = 'http://127.0.0.1:8091/v1'
        local_llm_provider_id = 'local_openai'
        local_llm_profile_id = $LocalLlmDefaultProfileId
        local_llm_model_id = $LocalLlmDefaultProfileId
        local_llm_hf_repo = $LocalLlmDefaultHfRepo
        local_llm_source_url = $LocalLlmDefaultSourceUrl
        local_llm_model_file = $LocalLlmDefaultModelFile
        local_llm_model_path = $LocalLlmDefaultModelPath
        local_llm_model_root = $LocalLlmDefaultModelRoot
        local_llm_llama_cpp_root = (Join-Path $BinRoot 'llama.cpp')
        local_llm_llama_cpp_min_version = $LocalLlmDefaultLlamaCppMinVersion
        local_llm_reasoning_tools_min_build = '10227'
        local_llm_required_args = '--jinja'
        local_llm_default_context_size = 32768
        local_llm_native_context_size = 262144
        local_llm_llama_server_path = $LocalLlmDefaultServerPath
        local_llm_host = '127.0.0.1'
        local_llm_port = 8091
        local_llm_lazy_start = 'true'
        local_llm_idle_unload_seconds = 120
        local_llm_sleep_unload = 'true'
        local_llm_cuda_required = 'true'
        local_llm_gpu_required = 'RTX5090'
        local_llm_timeout_seconds = 120
        local_llm_max_retries = 0
        local_llm_log_max_bytes = 1048576
        # API owns the public opaque projection.  The launcher passes only
        # this internal pair to the API/worker, never a client-supplied path.
        assistant_llm_provider = 'local_openai'
        assistant_llm_model = $LocalLlmDefaultProfileId
        canvas_agent_provider = 'local_openai'
        canvas_agent_model = $LocalLlmDefaultProfileId
    }
}

function Normalize-ConfiguredPath([string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value)) { return '' }
    try {
        return ([IO.Path]::GetFullPath($Value)).Replace('/', '\').TrimEnd('\')
    } catch {
        # A malformed path is not a legacy default.  Returning a normalized
        # best-effort value here keeps the migration fail-closed and leaves
        # the operator's explicit setting untouched.
        return $Value.Replace('/', '\').TrimEnd('\')
    }
}

function Test-LegacyHereticLocalLlmConfig($Config) {
    if ($null -eq $Config) { return $false }
    $properties = @($Config.PSObject.Properties.Name)
    $profile = if ($properties -contains 'local_llm_profile_id') { [string]$Config.local_llm_profile_id } else { '' }
    $modelId = if ($properties -contains 'local_llm_model_id') { [string]$Config.local_llm_model_id } else { '' }
    $modelFile = if ($properties -contains 'local_llm_model_file') { [string]$Config.local_llm_model_file } else { '' }
    if ($profile -ne 'qwen3.8-27b-heretic-uncensored' -or
        $modelId -ne 'qwen3.8-27b-heretic-uncensored' -or
        $modelFile -ne $LegacyHereticModelFile) {
        return $false
    }

    # Keep explicit provider/endpoint overrides intact.  A legacy config is
    # recognized only when it still points at this launcher-owned loopback
    # service and one of the exact roots emitted by prior setup versions.
    $provider = if ($properties -contains 'local_llm_provider_id') { [string]$Config.local_llm_provider_id } else { '' }
    $endpoint = if ($properties -contains 'local_llm_endpoint') { [string]$Config.local_llm_endpoint } else { '' }
    if ($provider -and $provider -ne 'local_openai') { return $false }
    if ($endpoint -and $endpoint -ne 'http://127.0.0.1:8091/v1') { return $false }

    $configuredRoot = Normalize-ConfiguredPath $(if ($properties -contains 'local_llm_model_root') { [string]$Config.local_llm_model_root } else { '' })
    $configuredPath = Normalize-ConfiguredPath $(if ($properties -contains 'local_llm_model_path') { [string]$Config.local_llm_model_path } else { '' })
    $knownRoots = @($LegacyHereticKnownModelRoots | ForEach-Object { Normalize-ConfiguredPath $_ })
    $knownPaths = @($LegacyHereticKnownModelPaths | ForEach-Object { Normalize-ConfiguredPath $_ })
    return ($knownRoots -contains $configuredRoot) -or ($knownPaths -contains $configuredPath)
}

function Migrate-LegacyHereticLocalLlmConfig($Config) {
    if (-not (Test-LegacyHereticLocalLlmConfig $Config)) { return $false }
    $changed = $false
    $defaults = Get-LocalLlmDefaultSettings
    # Only model identity/location metadata is migrated.  Service knobs and
    # any unknown properties remain untouched, preserving explicit operator
    # policy while repairing the launcher-generated Heretic default.
    foreach ($name in @(
        'local_llm_profile_id', 'local_llm_model_id', 'local_llm_hf_repo',
        'local_llm_source_url', 'local_llm_model_file', 'local_llm_model_path',
        'local_llm_model_root', 'local_llm_llama_cpp_min_version',
        'local_llm_llama_server_path'
    )) {
        $value = $defaults[$name]
        if (($Config.PSObject.Properties.Name -contains $name) -and [string]$Config.$name -ne [string]$value) {
            $Config.$name = $value
            $changed = $true
        } elseif (-not ($Config.PSObject.Properties.Name -contains $name)) {
            Add-Member -InputObject $Config -MemberType NoteProperty -Name $name -Value $value
            $changed = $true
        }
    }
    # Remove only the exact stale Muse artifact metadata that older setup
    # generated before the Heretic profile was introduced.  Arbitrary
    # operator-provided provenance is never deleted by this migration.
    foreach ($entry in @{
        local_llm_hf_revision = 'faa5b025c584459c13febfa5c59883516710ae39'
        local_llm_model_bytes = '15878222368'
        local_llm_model_sha256 = '82bece304887a313ece08400bc030f6066c7bff5b906b0cd40308ec8a409fd38'
    }.GetEnumerator()) {
        if (($Config.PSObject.Properties.Name -contains $entry.Key) -and [string]$Config.($entry.Key) -eq [string]$entry.Value) {
            $Config.PSObject.Properties.Remove($entry.Key)
            $changed = $true
        }
    }
    return $changed
}

function New-Config {
    Ensure-Directories
    $existing = $null
    if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) {
        try { $existing = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $existing = $null }
    }
    if ($null -ne $existing -and [string]$existing.schema_version -eq '1') {
        # Upgrade an older runtime config in place without rotating any
        # existing database password, token pepper, or opaque IDs.
        $changed = $false
        $legacyComfyRoot = $env:GENERATION_STUDIO_COMFY_ROOT
        if ([string]::IsNullOrWhiteSpace($legacyComfyRoot)) { $legacyComfyRoot = $env:COMFYUI_PORTABLE_ROOT }
        if ([string]::IsNullOrWhiteSpace($legacyComfyRoot)) { $legacyComfyRoot = 'D:\tool\ComfyUI_windows_portable' }
        $add = @{
            launcher_id = (New-OpaqueId 'lch_')
            created_at = [DateTime]::UtcNow.ToString('o')
            token_pepper = (New-RandomHex 48)
            bootstrap_token = "bst_$(New-RandomHex 32)"
            principal_id = (New-OpaqueId 'prn_')
            worker_workspace_id = (New-OpaqueId 'wsp_')
            worker_project_id = (New-OpaqueId 'prj_')
            cas_root = $CasRoot
            body_repair_sam3d_model = $BodyRepairSam3dModelId
            comfy_host = '127.0.0.1'; comfy_port = 8188
            iib_enabled = $false
            iib_root = $IibDefaultRoot
            iib_host = '127.0.0.1'; iib_port = 7860
            iib_base = '/iib'
            iib_secret_key = (New-RandomHex 48)
            iib_extra_paths = @((Join-Path ([IO.Path]::GetPathRoot($RepoRoot)) 'AI\generated'), (Join-Path ([IO.Path]::GetFullPath($legacyComfyRoot)) 'ComfyUI\output'))
            generated_export_root = $GeneratedExportDefaultRoot
            hf_asset_backup_enabled = $false
            hf_asset_backup_event_dir = (Join-Path $BackupOrchestratorDefaultRoot '.backup_state\hf_asset_events\inbox')
            hf_asset_backup_destination = 'private-assets'
            hf_media_publication_enabled = $false
            hf_media_publication_destination = 'public-media'
            hf_asset_backup_orchestrator_root = $BackupOrchestratorDefaultRoot
            hf_asset_backup_orchestrator_python = (Join-Path $BackupOrchestratorDefaultRoot 'venv\Scripts\python.exe')
            hf_asset_backup_orchestrator_entrypoint = (Join-Path $BackupOrchestratorDefaultRoot 'main.py')
            api_host = '127.0.0.1'; api_port = 8000
            local_direct_enabled = $false
            local_api_port = 18073
            local_frontend_root = (Join-Path $RepoRoot 'apps\web\dist')
            local_tls_certfile = ''
            local_tls_keyfile = ''
            local_principal_id = ''
            local_workspace_id = ''
            local_project_id = ''
            # Empty pair means the optional binding is disabled.  A configured
            # pair is added to the isolated child only after exact validation.
            local_auth_service = ''
            local_auth_audience = ''
            caddy_host = '0.0.0.0'; caddy_port = 6003
            site_host = (Get-LanSiteHost)
            worker_id = (New-OpaqueId 'wrk_')
            worker_principal_id = (New-OpaqueId 'prn_')
            worker_session_id = (New-OpaqueId 'ses_')
            comfy_root = ([IO.Path]::GetFullPath($legacyComfyRoot))
            comfy_disable_compiler = $false
            caddy_path = (Join-Path $BinRoot 'caddy.exe')
            llm_default_provider = 'local_openai'
            llm_default_model = $LocalLlmDefaultProfileId
            image_provider_id = 'novelai'
            # Browser image readiness is a server-owned operator/MCP
            # projection.  It contains no cookies, tokens, or page data.
            browser_status_json = '{}'
            # Practical NovelAI Opus candidate.  Keep this non-secret and
            # overrideable until a deployment preflight verifies the model.
            novelai_api_model_id = 'nai-diffusion-5-full'
        }
        foreach ($entry in (Get-LocalLlmDefaultSettings).GetEnumerator()) {
            $add[$entry.Key] = $entry.Value
        }
        foreach ($entry in $add.GetEnumerator()) {
            if (-not ($existing.PSObject.Properties.Name -contains $entry.Key)) {
                Add-Member -InputObject $existing -MemberType NoteProperty -Name $entry.Key -Value $entry.Value
                $changed = $true
            }
        }
        if ($existing.PSObject.Properties.Name -contains 'novelai_api_model_id' -and [string]::IsNullOrWhiteSpace([string]$existing.novelai_api_model_id)) {
            # Older runtime configs used an empty placeholder.  Migrate that
            # non-secret setting to the practical candidate while retaining
            # explicit operator overrides.
            $existing.novelai_api_model_id = 'nai-diffusion-5-full'
            $changed = $true
        }
        # An explicit operator override is allowed to move the public site
        # host (for example after a DHCP/NIC change); otherwise retain the
        # existing host so local certificates and bookmarks stay stable.
        if (-not [string]::IsNullOrWhiteSpace($env:GENERATION_STUDIO_SITE_HOST)) {
            $siteHost = Get-LanSiteHost
            if ([string]$existing.site_host -ne $siteHost) { $existing.site_host = $siteHost; $changed = $true }
        }
        if (-not ($existing.PSObject.Properties.Name -contains 'workspace_id')) {
            Add-Member -InputObject $existing -MemberType NoteProperty -Name workspace_id -Value ([string]$existing.worker_workspace_id)
            $changed = $true
        }
        if (-not ($existing.PSObject.Properties.Name -contains 'project_id')) {
            Add-Member -InputObject $existing -MemberType NoteProperty -Name project_id -Value ([string]$existing.worker_project_id)
            $changed = $true
        }
        if (-not ($existing.PSObject.Properties.Name -contains 'database')) { throw 'runtime configuration has no database section; remove it and rerun setup.bat' }
        foreach ($dbEntry in @{
            host = '127.0.0.1'; port = 55432; name = 'generation_studio'; user = 'generation_studio'
            password = (New-RandomHex 32); admin_user = 'postgres'; admin_password = (New-RandomHex 32)
            cluster_root = $PostgresRoot
        }.GetEnumerator()) {
            if (-not ($existing.database.PSObject.Properties.Name -contains $dbEntry.Key)) {
                Add-Member -InputObject $existing.database -MemberType NoteProperty -Name $dbEntry.Key -Value $dbEntry.Value
                $changed = $true
            }
        }
        $llmDefaults = @{
            llm_default_provider = 'local_openai'; llm_default_model = $LocalLlmDefaultProfileId
        }
        foreach ($entry in (Get-LocalLlmDefaultSettings).GetEnumerator()) {
            $llmDefaults[$entry.Key] = $entry.Value
        }
        foreach ($llmEntry in $llmDefaults.GetEnumerator()) {
            if (-not ($existing.PSObject.Properties.Name -contains $llmEntry.Key)) {
                Add-Member -InputObject $existing -MemberType NoteProperty -Name $llmEntry.Key -Value $llmEntry.Value
                $changed = $true
            }
        }
        # The old generated pair pointed generic Assistant defaults at
        # DeepInfra.  Migrate only that exact launcher-owned default; an
        # operator who explicitly selected another provider/model keeps it.
        if (($existing.PSObject.Properties.Name -contains 'llm_default_provider') -and
            ($existing.PSObject.Properties.Name -contains 'llm_default_model') -and
            [string]$existing.llm_default_provider -eq $LegacyDefaultLlmProvider -and
            [string]$existing.llm_default_model -eq $LegacyDefaultLlmModel) {
            $existing.llm_default_provider = 'local_openai'
            $existing.llm_default_model = $LocalLlmDefaultProfileId
            $changed = $true
        }
        if (Migrate-LegacyHereticLocalLlmConfig $existing) { $changed = $true }
        if ($changed) {
            # Older configs were protected with read/write-only ACLs.  Repair
            # that file ACL before File.Replace needs Delete/Modify access;
            # protect it again after the atomic migration writes the new file.
            Protect-LocalFile $ConfigPath
            Write-JsonAtomic $ConfigPath $existing
            Protect-LocalFile $ConfigPath
        }
        return $existing
    }
    $comfyRoot = $env:GENERATION_STUDIO_COMFY_ROOT
    if ([string]::IsNullOrWhiteSpace($comfyRoot)) { $comfyRoot = $env:COMFYUI_PORTABLE_ROOT }
    if ([string]::IsNullOrWhiteSpace($comfyRoot)) { $comfyRoot = 'D:\tool\ComfyUI_windows_portable' }
    $comfyRoot = [IO.Path]::GetFullPath($comfyRoot)
    $dbPassword = New-RandomHex 32
    $adminPassword = New-RandomHex 32
    $workspaceId = New-OpaqueId 'wsp_'
    $projectId = New-OpaqueId 'prj_'
    $config = [ordered]@{
        schema_version = '1'
        launcher_id = New-OpaqueId 'lch_'
        created_at = [DateTime]::UtcNow.ToString('o')
        database = [ordered]@{
            host = '127.0.0.1'; port = 55432; name = 'generation_studio'; user = 'generation_studio'
            password = $dbPassword; admin_user = 'postgres'; admin_password = $adminPassword
            cluster_root = $PostgresRoot
        }
        token_pepper = New-RandomHex 48
        bootstrap_token = "bst_$(New-RandomHex 32)"
        principal_id = New-OpaqueId 'prn_'
        cas_root = $CasRoot
        comfy_root = $comfyRoot
        comfy_models_directory = $(if (Test-Path -LiteralPath 'F:\AI\models\Cold_F\shared\ComfyUI' -PathType Container) { 'F:\AI\models\Cold_F\shared\ComfyUI' } else { '' })
        comfy_disable_compiler = $false
        comfy_host = '127.0.0.1'; comfy_port = 8188
        iib_enabled = $false
        iib_root = $IibDefaultRoot
        iib_host = '127.0.0.1'; iib_port = 7860
        iib_base = '/iib'
        iib_secret_key = (New-RandomHex 48)
        iib_extra_paths = @((Join-Path ([IO.Path]::GetPathRoot($RepoRoot)) 'AI\generated'), (Join-Path $comfyRoot 'ComfyUI\output'))
        generated_export_root = $GeneratedExportDefaultRoot
        hf_asset_backup_enabled = $false
        hf_asset_backup_event_dir = (Join-Path $BackupOrchestratorDefaultRoot '.backup_state\hf_asset_events\inbox')
        hf_asset_backup_destination = 'private-assets'
        hf_media_publication_enabled = $false
        hf_media_publication_destination = 'public-media'
        hf_asset_backup_orchestrator_root = $BackupOrchestratorDefaultRoot
        hf_asset_backup_orchestrator_python = (Join-Path $BackupOrchestratorDefaultRoot 'venv\Scripts\python.exe')
        hf_asset_backup_orchestrator_entrypoint = (Join-Path $BackupOrchestratorDefaultRoot 'main.py')
        api_host = '127.0.0.1'; api_port = 8000
        local_direct_enabled = $false
        local_api_port = 18073
        local_frontend_root = (Join-Path $RepoRoot 'apps\web\dist')
        local_tls_certfile = ''
        local_tls_keyfile = ''
        local_principal_id = ''
        local_workspace_id = ''
        local_project_id = ''
        # Empty pair keeps local session-check at its source-level 503 gate.
        local_auth_service = ''
        local_auth_audience = ''
        caddy_host = '0.0.0.0'; caddy_port = 6003
        site_host = (Get-LanSiteHost)
        worker_id = New-OpaqueId 'wrk_'
        worker_principal_id = New-OpaqueId 'prn_'
        worker_session_id = New-OpaqueId 'ses_'
        workspace_id = $workspaceId
        project_id = $projectId
        worker_workspace_id = $workspaceId
        worker_project_id = $projectId
        body_repair_sam3d_model = $BodyRepairSam3dModelId
        llm_default_provider = 'local_openai'
        llm_default_model = $LocalLlmDefaultProfileId
        local_llm_endpoint = 'http://127.0.0.1:8091/v1'
        local_llm_provider_id = 'local_openai'
        local_llm_profile_id = $LocalLlmDefaultProfileId
        local_llm_model_id = $LocalLlmDefaultProfileId
        local_llm_hf_repo = $LocalLlmDefaultHfRepo
        local_llm_source_url = $LocalLlmDefaultSourceUrl
        local_llm_model_file = $LocalLlmDefaultModelFile
        local_llm_model_path = $LocalLlmDefaultModelPath
        local_llm_model_root = $LocalLlmDefaultModelRoot
        local_llm_llama_cpp_root = (Join-Path $BinRoot 'llama.cpp')
        local_llm_llama_cpp_min_version = $LocalLlmDefaultLlamaCppMinVersion
        local_llm_reasoning_tools_min_build = '10227'
        local_llm_required_args = '--jinja'
        local_llm_default_context_size = 32768
        local_llm_native_context_size = 262144
        local_llm_llama_server_path = $LocalLlmDefaultServerPath
        local_llm_host = '127.0.0.1'
        local_llm_port = 8091
        local_llm_lazy_start = 'true'
        local_llm_idle_unload_seconds = 120
        local_llm_sleep_unload = 'true'
        local_llm_cuda_required = 'true'
        local_llm_gpu_required = 'RTX5090'
        local_llm_timeout_seconds = 120
        local_llm_max_retries = 0
        local_llm_log_max_bytes = 1048576
        assistant_llm_provider = 'local_openai'
        assistant_llm_model = $LocalLlmDefaultProfileId
        canvas_agent_provider = 'local_openai'
        canvas_agent_model = $LocalLlmDefaultProfileId
        image_provider_id = 'novelai'
        # Browser image readiness is a server-owned operator/MCP projection.
        browser_status_json = '{}'
        # Practical NovelAI Opus candidate.  Keep this non-secret and
        # overrideable until a deployment preflight verifies the model.
        novelai_api_model_id = 'nai-diffusion-5-full'
        caddy_path = (Join-Path $BinRoot 'caddy.exe')
    }
    Write-JsonAtomic $ConfigPath $config
    Protect-LocalFile $ConfigPath
    return $config
}

function Get-DatabaseUrl($Config, [switch]$ConfigOnly) {
    if (-not $ConfigOnly -and -not [string]::IsNullOrWhiteSpace($env:GENERATION_STUDIO_DATABASE_URL)) {
        return $env:GENERATION_STUDIO_DATABASE_URL.Trim()
    }
    $password = [uri]::EscapeDataString([string]$Config.database.password)
    return "postgresql+asyncpg://$($Config.database.user):$password@$($Config.database.host):$($Config.database.port)/$($Config.database.name)"
}

function Get-NonSecretSetting($Config, [string]$EnvironmentName, [string]$ConfigName, [string]$DefaultValue) {
    $override = [string][Environment]::GetEnvironmentVariable($EnvironmentName)
    if (-not [string]::IsNullOrWhiteSpace($override)) { return $override.Trim() }
    if ($null -ne $Config -and ($Config.PSObject.Properties.Name -contains $ConfigName) -and $null -ne $Config.$ConfigName) {
        return [string]$Config.$ConfigName
    }
    return $DefaultValue
}

function Get-WorkerPollSettings($Config) {
    $raw = Get-NonSecretSetting $Config 'GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS' 'worker_max_poll_seconds' '1800'
    $seconds = 0.0
    if (-not [double]::TryParse([string]$raw, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$seconds) -or
        [double]::IsNaN($seconds) -or [double]::IsInfinity($seconds) -or $seconds -le 0) {
        throw 'GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS must be a finite positive number'
    }

    # apps/worker/main.py currently defaults to a 0.25 second poll interval.
    # H3 production counts both elapsed seconds and poll attempts; keep the
    # attempt bound from shortening the configured time bound.
    $requiredAttempts = [Math]::Ceiling($seconds / 0.25)
    if ($requiredAttempts -gt [int]::MaxValue) {
        throw 'GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS exceeds the supported poll-attempt range'
    }
    $attempts = [int][Math]::Max(7200, $requiredAttempts)
    return [ordered]@{
        max_poll_seconds = $seconds.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
        max_poll_attempts = $attempts.ToString([Globalization.CultureInfo]::InvariantCulture)
    }
}

function Get-LocalDirectEnabled($Config) {
    $value = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_DIRECT_ENABLED' 'local_direct_enabled' 'false').Trim().ToLowerInvariant()
    if ($value -in @('1', 'true', 'yes', 'on', 'enabled')) { return $true }
    if ($value -in @('', '0', 'false', 'no', 'off', 'disabled')) { return $false }
    throw 'GENERATION_STUDIO_LOCAL_DIRECT_ENABLED must be an explicit boolean'
}

function Get-LocalApiPort($Config) {
    $raw = Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_API_PORT' 'local_api_port' '18073'
    $port = 0
    if (-not [int]::TryParse($raw, [Globalization.NumberStyles]::Integer, [Globalization.CultureInfo]::InvariantCulture, [ref]$port) -or $port -lt 1024 -or $port -gt 65535) {
        throw 'GENERATION_STUDIO_LOCAL_API_PORT must be a valid user-space TCP port'
    }
    return $port
}

function Assert-LocalDirectStartupConfig($Config) {
    # Validate the trusted local listener's explicit TLS and identity mapping
    # before the normal launcher starts or mutates any service state.
    $null = Get-LocalApiArguments $Config
    $certfile = Get-LocalApiTlsPath $Config 'GENERATION_STUDIO_LOCAL_TLS_CERTFILE' 'local_tls_certfile'
    $keyfile = Get-LocalApiTlsPath $Config 'GENERATION_STUDIO_LOCAL_TLS_KEYFILE' 'local_tls_keyfile'
    if (-not (Test-Path -LiteralPath $certfile -PathType Leaf)) {
        throw 'configured local TLS certificate file is missing'
    }
    if (-not (Test-Path -LiteralPath $keyfile -PathType Leaf)) {
        throw 'configured local TLS key file is missing'
    }
    $null = Get-LocalIdentity $Config 'GENERATION_STUDIO_LOCAL_PRINCIPAL_ID' 'local_principal_id' 'prn'
    $null = Get-LocalIdentity $Config 'GENERATION_STUDIO_LOCAL_WORKSPACE_ID' 'local_workspace_id' 'wsp'
    $null = Get-LocalIdentity $Config 'GENERATION_STUDIO_LOCAL_PROJECT_ID' 'local_project_id' 'prj'
    $null = Get-LocalAuthBinding $Config
}

function Get-LocalIdentity($Config, [string]$EnvironmentName, [string]$ConfigName, [string]$Prefix) {
    $value = (Get-NonSecretSetting $Config $EnvironmentName $ConfigName '').Trim()
    if ($value -notmatch "^$([regex]::Escape($Prefix))_[A-Za-z0-9_-]{8,160}$") {
        throw "$EnvironmentName must name an existing $Prefix identity"
    }
    return $value
}

function Get-LocalApiTlsPath($Config, [string]$EnvironmentName, [string]$ConfigName) {
    $value = (Get-NonSecretSetting $Config $EnvironmentName $ConfigName '').Trim()
    if ([string]::IsNullOrWhiteSpace($value)) { return '' }
    if (-not [IO.Path]::IsPathRooted($value)) { throw "$EnvironmentName must be an explicit absolute TLS path" }
    try { return [IO.Path]::GetFullPath($value) } catch { throw "$EnvironmentName must be an explicit absolute TLS path" }
}

function Get-TrustedLocalAuthBinding($Config, [string]$ConfigName) {
    # Unlike ordinary non-secret settings, local auth service/audience values
    # never consult the caller's environment.  The isolated child receives
    # them only when both values are present in the launcher-owned config.
    if ($null -eq $Config -or -not ($Config.PSObject.Properties.Name -contains $ConfigName)) { return $null }
    $value = $Config.$ConfigName
    if ($null -eq $value) { return '' }
    return [string]$value
}

function Get-LocalAuthBinding($Config) {
    $service = Get-TrustedLocalAuthBinding $Config 'local_auth_service'
    $audience = Get-TrustedLocalAuthBinding $Config 'local_auth_audience'
    if (($null -eq $service) -xor ($null -eq $audience)) {
        throw 'local auth service and audience must be configured together'
    }
    if ($null -eq $service) { return $null }
    if ($service -eq '' -and $audience -eq '') { return $null }
    foreach ($entry in @(@('local_auth_service', $service), @('local_auth_audience', $audience))) {
        $name = [string]$entry[0]
        $value = [string]$entry[1]
        if ([string]::IsNullOrWhiteSpace($value) -or $value -ne $value.Trim() -or $value.IndexOf([char]0) -ge 0 -or $value -match '[\r\n]') {
            throw "$name is invalid"
        }
    }
    if ($service -notmatch '^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$') { throw 'local_auth_service is invalid' }
    if ($audience.Length -gt 255 -or $audience -notmatch '^(urn:[^\s<>"'']+|https://[^\s<>"'']+)$') { throw 'local_auth_audience is invalid' }
    return @{ service = $service; audience = $audience }
}

function Get-LocalApiArguments($Config) {
    $certfile = Get-LocalApiTlsPath $Config 'GENERATION_STUDIO_LOCAL_TLS_CERTFILE' 'local_tls_certfile'
    $keyfile = Get-LocalApiTlsPath $Config 'GENERATION_STUDIO_LOCAL_TLS_KEYFILE' 'local_tls_keyfile'
    if ([string]::IsNullOrWhiteSpace($certfile) -or [string]::IsNullOrWhiteSpace($keyfile)) {
        throw 'local direct API requires explicit TLS certificate and key paths'
    }
    $arguments = @(
        '-m', 'uvicorn', 'apps.api.local_main:app',
        '--host', '127.0.0.1',
        '--port', [string](Get-LocalApiPort $Config),
        '--no-proxy-headers',
        '--ssl-certfile', $certfile,
        '--ssl-keyfile', $keyfile
    )
    return $arguments
}

function Get-LocalApiEnvironment($Config) {
    # Start-Managed's isolated mode clears inherited process variables.  Pass
    # only the local auth contract plus the same non-secret Comfy/catalog/CAS
    # settings used by the normal API.  Provider/bootstrap credentials and
    # unrelated parent-shell values remain excluded.
    $frontendRoot = Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_FRONTEND_ROOT' 'local_frontend_root' (Join-Path $RepoRoot 'apps\web\dist')
    $frontendRoot = Resolve-RepoPath $frontendRoot 'local frontend root'
    $workerPollSettings = Get-WorkerPollSettings $Config
    $environment = @{
        GENERATION_STUDIO_DATABASE_URL = (Get-DatabaseUrl $Config -ConfigOnly)
        GENERATION_STUDIO_TOKEN_PEPPER = [string]$Config.token_pepper
        PYTHONPATH = [IO.Path]::GetFullPath((Join-Path $RepoRoot 'packages'))
        GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP = 'false'
        GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS = $workerPollSettings.max_poll_seconds
        GENERATION_STUDIO_COMFY_URL = "http://$($Config.comfy_host):$([int]$Config.comfy_port)"
        GENERATION_STUDIO_COMFY_ALLOWED_HOSTS = "$($Config.comfy_host),localhost"
        GENERATION_STUDIO_COMFY_ROOT = [string]$Config.comfy_root
        GENERATION_STUDIO_COMFY_MODELS_DIRECTORY = [string](Get-RuntimeProperty $Config 'comfy_models_directory' '')
        GENERATION_STUDIO_H3_TURBO_PROVIDER_FACTORY = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_H3_TURBO_PROVIDER_FACTORY' 'h3_turbo_provider_factory' '')
        GENERATION_STUDIO_CAS_ROOT = [string]$Config.cas_root
        GENERATION_STUDIO_BODY_REPAIR_SAM3D_MODEL = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_BODY_REPAIR_SAM3D_MODEL' 'body_repair_sam3d_model' $BodyRepairSam3dModelId)
        GENERATION_STUDIO_MMH3_UPSCALE_PROFILE_CERTIFIED = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_MMH3_UPSCALE_PROFILE_CERTIFIED' 'generation_studio_mmh3_upscale_profile_certified' '')
        GENERATION_STUDIO_IMAGE_PROVIDER_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_IMAGE_PROVIDER_ID' 'image_provider_id' 'novelai')
        GENERATION_STUDIO_IMAGE_MODEL_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_IMAGE_MODEL_ID' 'image_model_id' 'xai/grok-imagine-image-2.0-preview')
        GENERATION_STUDIO_LOCAL_API_PORT = [string](Get-LocalApiPort $Config)
        GENERATION_STUDIO_LOCAL_DIRECT_ENABLED = 'true'
        GENERATION_STUDIO_LOCAL_FRONTEND_ROOT = $frontendRoot
        GENERATION_STUDIO_PROCESS_ENTRYPOINT = 'local'
        GENERATION_STUDIO_LOCAL_PRINCIPAL_ID = (Get-LocalIdentity $Config 'GENERATION_STUDIO_LOCAL_PRINCIPAL_ID' 'local_principal_id' 'prn')
        GENERATION_STUDIO_LOCAL_WORKSPACE_ID = (Get-LocalIdentity $Config 'GENERATION_STUDIO_LOCAL_WORKSPACE_ID' 'local_workspace_id' 'wsp')
        GENERATION_STUDIO_LOCAL_PROJECT_ID = (Get-LocalIdentity $Config 'GENERATION_STUDIO_LOCAL_PROJECT_ID' 'local_project_id' 'prj')
    }
    $authBinding = Get-LocalAuthBinding $Config
    if ($null -ne $authBinding) {
        $environment.GENERATION_STUDIO_LOCAL_AUTH_SERVICE = [string]$authBinding.service
        $environment.GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE = [string]$authBinding.audience
    }
    return $environment
}

function Get-ChildEnvironment($Config, [bool]$IncludeProviderCredentials = $false, [bool]$IncludeAoiTalkAuth = $false) {
    $map = @{
        GENERATION_STUDIO_DATABASE_URL = (Get-DatabaseUrl $Config)
        GENERATION_STUDIO_COMFY_URL = "http://$($Config.comfy_host):$($Config.comfy_port)"
        GENERATION_STUDIO_COMFY_ALLOWED_HOSTS = "$($Config.comfy_host),localhost"
        GENERATION_STUDIO_COMFY_ROOT = [string]$Config.comfy_root
        GENERATION_STUDIO_COMFY_MODELS_DIRECTORY = [string](Get-RuntimeProperty $Config 'comfy_models_directory' '')
        GENERATION_STUDIO_H3_TURBO_PROVIDER_FACTORY = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_H3_TURBO_PROVIDER_FACTORY' 'h3_turbo_provider_factory' '')
        GENERATION_STUDIO_BODY_REPAIR_SAM3D_MODEL = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_BODY_REPAIR_SAM3D_MODEL' 'body_repair_sam3d_model' $BodyRepairSam3dModelId)
        # Optional operator acceptance marker.  It is empty by default and
        # must exactly match the server-owned profile ID before MMH3 v2 can be
        # advertised; the launcher never infers acceptance from object_info.
        GENERATION_STUDIO_MMH3_UPSCALE_PROFILE_CERTIFIED = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_MMH3_UPSCALE_PROFILE_CERTIFIED' 'generation_studio_mmh3_upscale_profile_certified' '')
        GENERATION_STUDIO_CAS_ROOT = [string]$Config.cas_root
        GENERATION_STUDIO_TOKEN_PEPPER = [string]$Config.token_pepper
        GENERATION_STUDIO_BOOTSTRAP_TOKEN = [string]$Config.bootstrap_token
        GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID = [string]$Config.principal_id
        GENERATION_STUDIO_WORKSPACE_ID = [string]$Config.workspace_id
        GENERATION_STUDIO_PROJECT_ID = [string]$Config.project_id
        GENERATION_STUDIO_WORKER_ID = [string]$Config.worker_id
        GENERATION_STUDIO_WORKER_PRINCIPAL_ID = [string]$Config.worker_principal_id
        GENERATION_STUDIO_WORKER_SESSION_ID = [string]$Config.worker_session_id
        GENERATION_STUDIO_WORKER_WORKSPACE_ID = [string]$Config.worker_workspace_id
        GENERATION_STUDIO_WORKER_PROJECT_ID = [string]$Config.worker_project_id
        GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP = 'true'
        GENERATION_STUDIO_LLM_DEFAULT_PROVIDER = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LLM_DEFAULT_PROVIDER' 'llm_default_provider' 'local_openai')
        GENERATION_STUDIO_LLM_DEFAULT_MODEL = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LLM_DEFAULT_MODEL' 'llm_default_model' $LocalLlmDefaultProfileId)
        GENERATION_STUDIO_LOCAL_LLM_ENDPOINT = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_ENDPOINT' 'local_llm_endpoint' 'http://127.0.0.1:8091/v1')
        GENERATION_STUDIO_LOCAL_LLM_PROVIDER_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_PROVIDER_ID' 'local_llm_provider_id' 'local_openai')
        GENERATION_STUDIO_LOCAL_LLM_PROFILE_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_PROFILE_ID' 'local_llm_profile_id' $LocalLlmDefaultProfileId)
        GENERATION_STUDIO_LOCAL_LLM_MODEL_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_MODEL_ID' 'local_llm_model_id' $LocalLlmDefaultProfileId)
        GENERATION_STUDIO_LOCAL_LLM_HF_REPO = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_HF_REPO' 'local_llm_hf_repo' $LocalLlmDefaultHfRepo)
        GENERATION_STUDIO_LOCAL_LLM_SOURCE_URL = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_SOURCE_URL' 'local_llm_source_url' $LocalLlmDefaultSourceUrl)
        GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE' 'local_llm_model_file' $LocalLlmDefaultModelFile)
        GENERATION_STUDIO_LOCAL_LLM_MODEL_PATH = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_MODEL_PATH' 'local_llm_model_path' $LocalLlmDefaultModelPath)
        GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT' 'local_llm_model_root' $LocalLlmDefaultModelRoot)
        GENERATION_STUDIO_LOCAL_LLM_LLAMA_CPP_ROOT = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_LLAMA_CPP_ROOT' 'local_llm_llama_cpp_root' (Join-Path $BinRoot 'llama.cpp'))
        GENERATION_STUDIO_LOCAL_LLM_LLAMA_CPP_MIN_VERSION = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_LLAMA_CPP_MIN_VERSION' 'local_llm_llama_cpp_min_version' $LocalLlmDefaultLlamaCppMinVersion)
        GENERATION_STUDIO_LOCAL_LLM_REASONING_TOOLS_MIN_BUILD = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_REASONING_TOOLS_MIN_BUILD' 'local_llm_reasoning_tools_min_build' '10227')
        GENERATION_STUDIO_LOCAL_LLM_REQUIRED_ARGS = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_REQUIRED_ARGS' 'local_llm_required_args' '--jinja')
        GENERATION_STUDIO_LOCAL_LLM_DEFAULT_CONTEXT_SIZE = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_DEFAULT_CONTEXT_SIZE' 'local_llm_default_context_size' '32768')
        GENERATION_STUDIO_LOCAL_LLM_NATIVE_CONTEXT_SIZE = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_NATIVE_CONTEXT_SIZE' 'local_llm_native_context_size' '262144')
        GENERATION_STUDIO_LOCAL_LLM_LLAMA_SERVER_PATH = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_LLAMA_SERVER_PATH' 'local_llm_llama_server_path' $LocalLlmDefaultServerPath)
        GENERATION_STUDIO_LOCAL_LLM_SERVER = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_SERVER' 'local_llm_llama_server_path' $LocalLlmDefaultServerPath)
        GENERATION_STUDIO_LOCAL_LLM_SERVER_PATH = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_SERVER_PATH' 'local_llm_llama_server_path' $LocalLlmDefaultServerPath)
        GENERATION_STUDIO_LOCAL_LLM_HOST = '127.0.0.1'
        GENERATION_STUDIO_LOCAL_LLM_PORT = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_PORT' 'local_llm_port' '8091')
        GENERATION_STUDIO_LOCAL_LLM_LAZY_START = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_LAZY_START' 'local_llm_lazy_start' 'true')
        GENERATION_STUDIO_LOCAL_LLM_IDLE_UNLOAD_SECONDS = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_IDLE_UNLOAD_SECONDS' 'local_llm_idle_unload_seconds' '120')
        GENERATION_STUDIO_LOCAL_LLM_IDLE_SECONDS = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_IDLE_SECONDS' 'local_llm_idle_unload_seconds' '120')
        GENERATION_STUDIO_LOCAL_LLM_SLEEP_UNLOAD = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_SLEEP_UNLOAD' 'local_llm_sleep_unload' 'true')
        GENERATION_STUDIO_LOCAL_LLM_CUDA_REQUIRED = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_CUDA_REQUIRED' 'local_llm_cuda_required' 'true')
        GENERATION_STUDIO_LOCAL_LLM_GPU_REQUIRED = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_GPU_REQUIRED' 'local_llm_gpu_required' 'RTX5090')
        GENERATION_STUDIO_LOCAL_LLM_TIMEOUT_SECONDS = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_TIMEOUT_SECONDS' 'local_llm_timeout_seconds' '120')
        GENERATION_STUDIO_LOCAL_LLM_STARTUP_TIMEOUT_SECONDS = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_STARTUP_TIMEOUT_SECONDS' 'local_llm_timeout_seconds' '120')
        GENERATION_STUDIO_LOCAL_LLM_HEALTH_TIMEOUT_SECONDS = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_HEALTH_TIMEOUT_SECONDS' 'local_llm_timeout_seconds' '120')
        GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED' 'shared_local_llm_enabled' 'false')
        GENERATION_STUDIO_SHARED_LOCAL_LLM_ORIGIN = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_SHARED_LOCAL_LLM_ORIGIN' 'shared_local_llm_origin' 'http://127.0.0.1:47641')
        GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID' 'shared_local_llm_profile_id' '')
        GENERATION_STUDIO_LOCAL_LLM_MAX_RETRIES = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_MAX_RETRIES' 'local_llm_max_retries' '0')
        GENERATION_STUDIO_LOCAL_LLM_LOG_MAX_BYTES = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_LLM_LOG_MAX_BYTES' 'local_llm_log_max_bytes' '1048576')
        # Assistant and Canvas Agent defaults are server-owned provider/model
        # pairs.  The API resolves these internal IDs against its catalog and
        # never accepts a client-supplied endpoint or local path.
        GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER' 'assistant_llm_provider' 'local_openai')
        GENERATION_STUDIO_ASSISTANT_LLM_MODEL = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_ASSISTANT_LLM_MODEL' 'assistant_llm_model' $LocalLlmDefaultProfileId)
        GENERATION_STUDIO_CANVAS_AGENT_PROVIDER = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_CANVAS_AGENT_PROVIDER' 'canvas_agent_provider' 'local_openai')
        GENERATION_STUDIO_CANVAS_AGENT_MODEL = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_CANVAS_AGENT_MODEL' 'canvas_agent_model' $LocalLlmDefaultProfileId)
        GENERATION_STUDIO_IMAGE_PROVIDER_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_IMAGE_PROVIDER_ID' 'image_provider_id' 'novelai')
        GENERATION_STUDIO_BROWSER_STATUS_JSON = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_BROWSER_STATUS_JSON' 'browser_status_json' '{}')
        GENERATION_STUDIO_NOVELAI_API_MODEL_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_NOVELAI_API_MODEL_ID' 'novelai_api_model_id' 'nai-diffusion-5-full')
        # Keep the explicit Vercel/Grok compatibility contract intact.  These
        # values are ignored by the NovelAI worker unless the provider ID is
        # explicitly set to vercel_ai_gateway.
        GENERATION_STUDIO_IMAGE_MODEL_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_IMAGE_MODEL_ID' 'image_model_id' 'xai/grok-imagine-image-2.0-preview')
        GENERATION_STUDIO_IMAGE_DRIVER_PATH = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_IMAGE_DRIVER_PATH' 'image_driver_path' 'packages/vercel-image-driver/dist/cli.js')
        GENERATION_STUDIO_IMAGE_DRIVER_CWD = $RepoRoot
        GENERATION_STUDIO_NODE_EXECUTABLE = 'node'
    }
    # Native Muse auth references belong only to provider-enabled API/worker children.
    $map['GENERATION_STUDIO_MUSE_NATIVE_COOKIE_FILE'] = if ($IncludeProviderCredentials) { Get-NonSecretSetting $Config 'GENERATION_STUDIO_MUSE_NATIVE_COOKIE_FILE' 'muse_native_cookie_file' '' } else { '' }
    $map['GENERATION_STUDIO_MUSE_NATIVE_NODE_ID'] = if ($IncludeProviderCredentials) { Get-NonSecretSetting $Config 'GENERATION_STUDIO_MUSE_NATIVE_NODE_ID' 'muse_native_node_id' '' } else { '' }
    $map['GENERATION_STUDIO_MUSE_NATIVE_VM_ID'] = if ($IncludeProviderCredentials) { Get-NonSecretSetting $Config 'GENERATION_STUDIO_MUSE_NATIVE_VM_ID' 'muse_native_vm_id' '' } else { '' }
    # API uses presence only; the worker uses values for provider requests.
    # Other children (build, migrations, ComfyUI, Caddy) do not receive them.
    foreach ($name in $ProviderEnvironmentNames) {
        $map[$name] = if ($IncludeProviderCredentials) { [string][Environment]::GetEnvironmentVariable($name, 'Process') } else { '' }
    }
    # AoiTalk is opt-in for the public API only.  Keep the disabled map in all
    # ordinary child environments so a root .env value cannot arrive through
    # Start-Process inheritance.
    foreach ($name in $AoiTalkEnvironmentNames) {
        $map[$name] = if ($name -eq 'GENERATION_STUDIO_AOITALK_AUTH_ENABLED') { 'false' } else { '' }
    }
    if ($IncludeAoiTalkAuth) {
        foreach ($entry in (Get-AoiTalkPublicEnvironment).GetEnumerator()) {
            $map[$entry.Key] = [string]$entry.Value
        }
    }
    return $map
}

function Get-ProcessIdentity($Process) {
    if ($null -eq $Process) { return $null }
    return [ordered]@{
        pid = [int]$Process.ProcessId
        parent_pid = [int]$Process.ParentProcessId
        creation_date = [string]$Process.CreationDate
        executable = [string]$Process.ExecutablePath
        command_line = [string]$Process.CommandLine
    }
}

function Test-ProcessIdentity($Process, $Identity) {
    if ($null -eq $Process -or $null -eq $Identity) { return $false }
    if ([int]$Process.ProcessId -ne [int]$Identity.pid) { return $false }
    if ([int]$Process.ParentProcessId -ne [int]$Identity.parent_pid) { return $false }
    if ($Identity.creation_date -and ([string]$Process.CreationDate -ne [string]$Identity.creation_date)) { return $false }
    if ($Identity.executable -and ([string]$Process.ExecutablePath -ne [string]$Identity.executable)) { return $false }
    if ($Identity.command_line -and ([string]$Process.CommandLine -ne [string]$Identity.command_line)) { return $false }
    return $true
}

function Test-ProcessIdentityAfterReparent($Process, $Identity) {
    if ($null -eq $Process -or $null -eq $Identity) { return $false }
    if ([int]$Process.ProcessId -ne [int]$Identity.pid) { return $false }
    if ($Identity.creation_date -and ([string]$Process.CreationDate -ne [string]$Identity.creation_date)) { return $false }
    if ($Identity.executable -and ([string]$Process.ExecutablePath -ne [string]$Identity.executable)) { return $false }
    if ($Identity.command_line -and ([string]$Process.CommandLine -ne [string]$Identity.command_line)) { return $false }
    return $true
}

function Test-ProcessTerminating($Process, $Identity) {
    # 終了処理中の process（大容量 RAM/VRAM の解放中など）は、WMI が
    # ExecutablePath と CommandLine を空で返す。PID と作成時刻が一致し、
    # 実行パスとコマンドラインが両方空の場合だけ「同一 process の終了中」とみなす。
    # PID 再利用では作成時刻が必ず変わるため、別 process を誤認しない。
    if ($null -eq $Process -or $null -eq $Identity) { return $false }
    if (-not $Identity.creation_date) { return $false }
    if ([int]$Process.ProcessId -ne [int]$Identity.pid) { return $false }
    if ([string]$Process.CreationDate -ne [string]$Identity.creation_date) { return $false }
    return [string]::IsNullOrEmpty([string]$Process.ExecutablePath) -and [string]::IsNullOrEmpty([string]$Process.CommandLine)
}

function Test-ProcessPidReused($Process, $Identity) {
    # 記録時と作成時刻が異なる同じ PID は、元の process が終了して PID が別 process に
    # 再利用された状態。元の process は既に存在しないので「停止済み」とみなし、
    # 再利用先の無関係な process は kill しない。
    if ($null -eq $Process -or $null -eq $Identity) { return $false }
    if (-not $Identity.creation_date) { return $false }
    if ([int]$Process.ProcessId -ne [int]$Identity.pid) { return $false }
    return [string]$Process.CreationDate -ne [string]$Identity.creation_date
}

function Get-ProcessIdentityById([int]$ProcessId, [int]$Retries = 20) {
    for ($attempt = 0; $attempt -lt $Retries; $attempt++) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction SilentlyContinue
        if ($null -ne $process) { return Get-ProcessIdentity $process }
        Start-Sleep -Milliseconds 100
    }
    return $null
}

function Get-ProcessTreeIdentities([int]$RootPid) {
    $ids = @($RootPid) + @(Get-DescendantProcessIds $RootPid)
    $identities = New-Object System.Collections.Generic.List[object]
    foreach ($processId in ($ids | Select-Object -Unique)) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$processId)" -ErrorAction SilentlyContinue
        if ($null -ne $process) { $identities.Add((Get-ProcessIdentity $process)) }
    }
    # Do not wrap a generic List in @(...): Windows PowerShell 5.1 can throw
    # "Argument types do not match" while converting that collection.  ToArray
    # preserves the captured order and gives callers a normal PS/.NET array.
    return $identities.ToArray()
}

function Get-KnownProcessIdentity($Known, [int]$ProcessId) {
    if ($null -eq $Known -or -not $Known.ContainsKey($ProcessId)) { return $null }
    return $Known[$ProcessId]
}

function Get-LiveKnownProcessIds($Known, [int]$RootPid) {
    $live = New-Object System.Collections.Generic.List[int]
    foreach ($key in @($Known.Keys)) {
        $processId = [int]$key
        $current = Get-CimInstance Win32_Process -Filter "ProcessId=$processId" -ErrorAction SilentlyContinue
        if ($null -eq $current) { continue }
        $identity = Get-KnownProcessIdentity $Known $processId
        if (Test-ProcessPidReused $current $identity) { continue }
        if (-not (Test-ProcessIdentityAfterReparent $current $identity) -and
            -not (Test-ProcessTerminating $current $identity)) {
            throw 'owned process identity changed while stopping'
        }
        if ($processId -ne $RootPid) { $live.Add($processId) }
    }
    return $live.ToArray()
}

function Stop-OwnedProcessTree([int]$RootPid, $RootIdentity, $Component, [switch]$AllowAnyDescendant, [int]$TimeoutSeconds = 20) {
    if ($null -eq $RootIdentity -or -not $RootIdentity.pid) { throw 'owned process tree has no startup root identity' }
    $known = @{}
    $known[[int]$RootIdentity.pid] = $RootIdentity
    if ($null -ne $Component -and ($Component.PSObject.Properties.Name -contains 'tree_identities')) {
        foreach ($identity in @($Component.tree_identities)) {
            if ($null -ne $identity -and $identity.pid) { $known[[int]$identity.pid] = $identity }
        }
    }
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        $root = Get-CimInstance Win32_Process -Filter "ProcessId=$RootPid" -ErrorAction SilentlyContinue
        # root が終了済みで PID だけ再利用されている場合は停止済みとして扱う。
        if (Test-ProcessPidReused $root $RootIdentity) { $root = $null }
        if ($null -ne $root -and -not (Test-ProcessIdentity $root $RootIdentity) -and
            -not (Test-ProcessTerminating $root $RootIdentity)) {
            throw 'owned process tree root identity changed before stop'
        }
        # Never enumerate an unknown tree by PID after the owned root has
        # disappeared: Windows may already have reused that PID.  Reparented
        # owned children are handled exclusively through persisted identities.
        $rootIsLive = $null -ne $root
        $descendantIds = if ($rootIsLive) { @(Get-DescendantProcessIds $RootPid) } else { @() }
        if (@($descendantIds).Count -gt 1) { [array]::Reverse($descendantIds) }
        $freshDescendantIds = if ($rootIsLive) { @(Get-DescendantProcessIds $RootPid) } else { @() }
        $killFailure = $false
        foreach ($descendantPid in $descendantIds) {
            if (-not ($freshDescendantIds -contains [int]$descendantPid)) { continue }
            $snapshot = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$descendantPid)" -ErrorAction SilentlyContinue
            if ($null -eq $snapshot) { continue }
            $identity = Get-ProcessIdentity $snapshot
            $wasKnown = $known.ContainsKey([int]$descendantPid)
            if ($wasKnown -and (Test-ProcessPidReused $snapshot $known[[int]$descendantPid])) {
                # 記録済み process は終了済み。同じ PID の現 process は記録外として判定し直す。
                $known.Remove([int]$descendantPid)
                $wasKnown = $false
            }
            if ($wasKnown -and -not (Test-ProcessIdentity $snapshot $known[[int]$descendantPid])) {
                # 停止済みで終了処理中の既知 descendant は消えるまで待つ。
                if (Test-ProcessTerminating $snapshot $known[[int]$descendantPid]) { continue }
                throw 'owned descendant identity changed before stop'
            }
            $allowed = $AllowAnyDescendant -or $wasKnown -or (Test-ManagedDescendant $snapshot $Component)
            if (-not $allowed) { $killFailure = $true; continue }
            if (-not $wasKnown) { $known[[int]$descendantPid] = $identity }
            $beforeKill = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$descendantPid)" -ErrorAction SilentlyContinue
            if ($null -eq $beforeKill) { continue }
            $expected = Get-KnownProcessIdentity $known ([int]$descendantPid)
            if (-not (Test-ProcessIdentityAfterReparent $beforeKill $expected)) {
                if ((Test-ProcessTerminating $beforeKill $expected) -or (Test-ProcessPidReused $beforeKill $expected)) { continue }
                throw 'owned descendant identity changed at kill boundary'
            }
            if (-not (@(Get-DescendantProcessIds $RootPid) -contains [int]$descendantPid)) { continue }
            try { Stop-Process -Id ([int]$descendantPid) -Force -ErrorAction Stop } catch { $killFailure = $true }
        }
        # A child can be reparented when cmd.exe exits.  Once its startup
        # identity was observed, ancestry is no longer required to authorize
        # the kill; re-read its identity and terminate it as a known member of
        # this tree.  This is what prevents a Python child from becoming an
        # orphan when the cmd root disappears between two WMI snapshots.
        foreach ($knownPid in @(Get-LiveKnownProcessIds $known $RootPid)) {
            $knownSnapshot = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$knownPid)" -ErrorAction SilentlyContinue
            if ($null -eq $knownSnapshot) { continue }
            $expected = Get-KnownProcessIdentity $known ([int]$knownPid)
            if (-not (Test-ProcessIdentityAfterReparent $knownSnapshot $expected)) {
                if ((Test-ProcessTerminating $knownSnapshot $expected) -or (Test-ProcessPidReused $knownSnapshot $expected)) { continue }
                throw 'owned descendant identity changed at kill boundary'
            }
            try { Stop-Process -Id ([int]$knownPid) -Force -ErrorAction Stop } catch { $killFailure = $true }
        }
        $remainingDescendants = if ($rootIsLive) { @(Get-DescendantProcessIds $RootPid) } else { @() }
        $remainingKnown = @(Get-LiveKnownProcessIds $known $RootPid)
        if (@($remainingDescendants).Count -gt 0 -or @($remainingKnown).Count -gt 0) {
            Start-Sleep -Milliseconds 100
            continue
        }
        $root = Get-CimInstance Win32_Process -Filter "ProcessId=$RootPid" -ErrorAction SilentlyContinue
        if (Test-ProcessPidReused $root $RootIdentity) { $root = $null }
        if ($null -eq $root) {
            # The root may have exited before the first stop snapshot.  Do not
            # treat that as success until every identity captured at startup
            # has also disappeared (including reparented descendants).
            if (@(Get-LiveKnownProcessIds $known $RootPid).Count -eq 0) { return }
            Start-Sleep -Milliseconds 100
            continue
        }
        if (-not (Test-ProcessIdentity $root $RootIdentity)) {
            # 停止要求後の root が終了処理中なら、再 kill せず消えるまで待つ。
            if (Test-ProcessTerminating $root $RootIdentity) { Start-Sleep -Milliseconds 100; continue }
            throw 'owned process tree root identity changed before root stop'
        }
        try { Stop-Process -Id $RootPid -Force -ErrorAction Stop } catch { $killFailure = $true }
        Start-Sleep -Milliseconds 100
    }
    $remainingRoot = Get-CimInstance Win32_Process -Filter "ProcessId=$RootPid" -ErrorAction SilentlyContinue
    if (Test-ProcessPidReused $remainingRoot $RootIdentity) { $remainingRoot = $null }
    if ($null -ne $remainingRoot -and ((Test-ProcessIdentity $remainingRoot $RootIdentity) -or (Test-ProcessTerminating $remainingRoot $RootIdentity))) { throw 'owned process tree root did not stop' }
    if ($null -ne $remainingRoot) { throw 'owned process tree root identity changed while stopping' }
    $remainingDescendants = @()
    $remainingKnown = @(Get-LiveKnownProcessIds $known $RootPid)
    if (@($remainingDescendants).Count -gt 0 -or @($remainingKnown).Count -gt 0) { throw 'owned process tree descendants did not stop' }
}

function Stop-ProcessTreeForCancellation([int]$RootPid, $RootIdentity) {
    Stop-OwnedProcessTree $RootPid $RootIdentity ([pscustomobject]@{ marker = ''; tree_identities = @() }) -AllowAnyDescendant -TimeoutSeconds 20
}

function Get-SanitizedChildEnvironment([hashtable]$Environment = @{}) {
    # Start-Process on Windows PowerShell 5 inherits the parent environment.
    # Clear provider values by default; only API/worker explicitly receive them.
    # Blank every ambient AoiTalk-prefixed key before allowing the known public
    # map to override its exact eight names.
    $sanitized = @{}
    foreach ($name in $ProviderEnvironmentNames) { $sanitized[$name] = '' }
    foreach ($entry in [Environment]::GetEnvironmentVariables('Process').GetEnumerator()) {
        $name = [string]$entry.Key
        if ($name.StartsWith('GENERATION_STUDIO_AOITALK_AUTH_', [StringComparison]::OrdinalIgnoreCase)) {
            $sanitized[$name] = ''
        }
    }
    foreach ($name in $AoiTalkEnvironmentNames) {
        $sanitized[$name] = if ($name -eq 'GENERATION_STUDIO_AOITALK_AUTH_ENABLED') { 'false' } else { '' }
    }
    foreach ($key in $Environment.Keys) {
        $keyName = [string]$key
        if ($keyName.StartsWith('GENERATION_STUDIO_AOITALK_AUTH_', [StringComparison]::OrdinalIgnoreCase) -and
            $AoiTalkEnvironmentNames -notcontains $keyName) { continue }
        $sanitized[$keyName] = [string]$Environment[$key]
    }
    return $sanitized
}

function Get-IsolatedProcessEnvironment([hashtable]$ExplicitEnvironment = @{}) {
    # The local API is the only child that receives a cleared process
    # environment.  Keep the small Windows/Python runtime allowlist needed to
    # start an absolute Python executable, then layer the explicit server-owned
    # local map on top.  Provider, bootstrap, and inherited shell values never
    # enter this environment unless the caller explicitly names them.
    $allowlist = @(
        'ALLUSERSPROFILE', 'APPDATA', 'CommonProgramFiles', 'CommonProgramFiles(x86)',
        'COMSPEC', 'HOMEDRIVE', 'HOMEPATH', 'LOCALAPPDATA', 'NUMBER_OF_PROCESSORS',
        'OS', 'PATH', 'PATHEXT', 'PROCESSOR_ARCHITECTURE', 'PROGRAMDATA',
        'ProgramFiles', 'ProgramFiles(x86)', 'PROGRAMW6432', 'SYSTEMDRIVE',
        'SYSTEMROOT', 'TEMP', 'TMP', 'USERPROFILE', 'WINDIR'
    )
    $isolated = @{}
    foreach ($name in $allowlist) {
        $value = [Environment]::GetEnvironmentVariable($name, 'Process')
        if ($null -ne $value) { $isolated[$name] = [string]$value }
    }
    foreach ($key in $ExplicitEnvironment.Keys) {
        # The local direct child has no AoiTalk delivery path.  Even a caller
        # that accidentally includes any AOI-prefixed key cannot reintroduce it.
        if ([string]$key -like 'GENERATION_STUDIO_AOITALK_AUTH_*') { continue }
        $isolated[[string]$key] = [string]$ExplicitEnvironment[$key]
    }
    return $isolated
}

function Invoke-Checked([string]$FilePath, [string[]]$Arguments, [hashtable]$Environment = @{}, [string]$WorkingDirectory = $RepoRoot, [switch]$CaptureOutput, [int]$TimeoutSeconds = 300, [switch]$CancelOnStopRequest) {
    $childEnvironment = Get-SanitizedChildEnvironment $Environment
    $stdout = Join-Path $LogRoot ("command-{0}.out.log" -f ([guid]::NewGuid().ToString('N')))
    $stderr = Join-Path $LogRoot ("command-{0}.err.log" -f ([guid]::NewGuid().ToString('N')))
    if ([IO.Path]::GetFileName($FilePath) -ieq 'pg_ctl.exe') {
        # Windows pg_ctl leaves a helper cmd.exe attached to the postmaster;
        # Start-Process -Wait consequently waits forever even though pg_ctl has
        # completed.  Launch asynchronously and let the caller's bounded
        # listener/cluster check decide success.  The helper is never killed by
        # port/name; ownership remains represented by the cluster postmaster.
        $saved = @{}
        try {
            foreach ($key in $childEnvironment.Keys) {
                $saved[$key] = [Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key, [string]$childEnvironment[$key])
            }
            $process = Start-Process -FilePath $FilePath -ArgumentList (Join-ProcessArguments $Arguments) -WorkingDirectory $WorkingDirectory -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
        } finally {
            foreach ($key in $childEnvironment.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
        }
        Start-Sleep -Milliseconds 200
        $process.Refresh()
        # pg_ctl's Windows helper can report a transient non-zero code even
        # after the requested cluster transition completed.  Start callers
        # verify listener/readiness and stop callers verify postmaster/listener
        # disappearance below; do not reject the transition on this shim code.
        return
    }
    $saved = @{}
    try {
        foreach ($key in $childEnvironment.Keys) {
            $saved[$key] = [Environment]::GetEnvironmentVariable($key)
            [Environment]::SetEnvironmentVariable($key, [string]$childEnvironment[$key])
        }
        $process = Start-Process -FilePath $FilePath -ArgumentList (Join-ProcessArguments $Arguments) -WorkingDirectory $WorkingDirectory -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
        $identity = Get-ProcessIdentity (Get-CimInstance Win32_Process -Filter "ProcessId=$($process.Id)" -ErrorAction SilentlyContinue)
        $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
        while (-not $process.HasExited -and [DateTime]::UtcNow -lt $deadline) {
            if ($CancelOnStopRequest -and (Test-StopRequested)) {
                Stop-ProcessTreeForCancellation ([int]$process.Id) $identity
                throw 'startup was canceled by stop.bat'
            }
            Start-Sleep -Milliseconds 100
            $process.Refresh()
        }
        if (-not $process.HasExited) {
            Stop-ProcessTreeForCancellation ([int]$process.Id) $identity
            throw "$([IO.Path]::GetFileName($FilePath)) timed out after ${TimeoutSeconds}s; see runtime logs"
        }
        $exitCode = [int]$process.ExitCode
        if ($exitCode -ne 0) { throw "$([IO.Path]::GetFileName($FilePath)) failed (exit $exitCode); see runtime logs" }
        if ($CaptureOutput -and (Test-Path -LiteralPath $stdout)) { return Get-Content -LiteralPath $stdout -Raw -Encoding UTF8 }
    } finally {
        foreach ($key in $childEnvironment.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
    }
}

function Start-BackgroundProcess([string]$FilePath, [string[]]$Arguments, [hashtable]$Environment = @{}, [string]$WorkingDirectory = $RepoRoot, [string]$StdoutPath, [string]$StderrPath) {
    $childEnvironment = Get-SanitizedChildEnvironment $Environment
    $saved = @{}
    try {
        # Windows PowerShell 5 has no Start-Process -Environment.  Keep the
        # temporary environment change scoped to this child so BROWSER (used
        # to suppress ComfyUI's standalone auto-launch) never leaks into the
        # API, worker, or launcher shell.
        foreach ($key in $childEnvironment.Keys) {
            $saved[$key] = [Environment]::GetEnvironmentVariable($key)
            [Environment]::SetEnvironmentVariable($key, [string]$childEnvironment[$key])
        }
        $parameters = @{
            FilePath = $FilePath
            ArgumentList = (Join-ProcessArguments $Arguments)
            WorkingDirectory = $WorkingDirectory
            WindowStyle = 'Hidden'
            PassThru = $true
        }
        if ($StdoutPath) { $parameters.RedirectStandardOutput = $StdoutPath }
        if ($StderrPath) { $parameters.RedirectStandardError = $StderrPath }
        return Start-Process @parameters
    } finally {
        foreach ($key in $childEnvironment.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
    }
}

function Start-Managed([string]$Name, [string]$FilePath, [string[]]$Arguments, [hashtable]$Environment, [string]$Marker, [string]$WorkingDirectory = $RepoRoot, [switch]$VisibleConsole, [switch]$IsolatedEnvironment) {
    $childEnvironment = if ($IsolatedEnvironment) { Get-IsolatedProcessEnvironment $Environment } else { Get-SanitizedChildEnvironment $Environment }
    $stdout = Join-Path $LogRoot "$Name.stdout.log"
    $stderr = Join-Path $LogRoot "$Name.stderr.log"
    $saved = @{}
    if ($IsolatedEnvironment) {
        if ($VisibleConsole) { throw 'isolated managed processes cannot use a visible console' }
        $startInfo = New-Object System.Diagnostics.ProcessStartInfo
        $startInfo.FileName = $FilePath
        $outputRunner = Join-Path $RepoRoot 'scripts\isolated_process_runner.py'
        if (-not (Test-Path -LiteralPath $outputRunner -PathType Leaf)) { throw 'isolated process output runner is unavailable' }
        # The launcher exits after startup, so the isolated child must own its
        # file redirection.  PowerShell scriptblock handlers on .NET's async
        # stream callbacks can execute without a runspace and crash the host.
        $runnerArguments = @($outputRunner, $stdout, $stderr, '--', $FilePath) + @($Arguments)
        $startInfo.Arguments = Join-ProcessArguments $runnerArguments
        $startInfo.WorkingDirectory = $WorkingDirectory
        $startInfo.UseShellExecute = $false
        $startInfo.CreateNoWindow = $true
        $startInfo.RedirectStandardOutput = $false
        $startInfo.RedirectStandardError = $false
        if ($startInfo.PSObject.Properties.Name -contains 'Environment') {
            $startInfo.Environment.Clear()
            foreach ($key in $childEnvironment.Keys) { $startInfo.Environment[$key] = [string]$childEnvironment[$key] }
        } else {
            # Windows PowerShell 5 exposes the legacy EnvironmentVariables
            # collection instead of ProcessStartInfo.Environment.
            $startInfo.EnvironmentVariables.Clear()
            foreach ($key in $childEnvironment.Keys) { $startInfo.EnvironmentVariables[$key] = [string]$childEnvironment[$key] }
        }
        $process = New-Object System.Diagnostics.Process
        $process.StartInfo = $startInfo
        if (-not $process.Start()) { throw "$Name process could not be started" }
    } else {
        try {
            # PowerShell 5 has no Start-Process -Environment.  Temporarily setting
            # the parent environment gives the child exactly the same isolation,
            # then restores it before the next component is launched.
            foreach ($key in $childEnvironment.Keys) {
                $saved[$key] = [Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key, [string]$childEnvironment[$key])
            }
            if ($VisibleConsole) {
                $process = Start-Process -FilePath $FilePath -ArgumentList (Join-ProcessArguments $Arguments) -WorkingDirectory $WorkingDirectory -WindowStyle Normal -PassThru
            } else {
                $process = Start-Process -FilePath $FilePath -ArgumentList (Join-ProcessArguments $Arguments) -WorkingDirectory $WorkingDirectory -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
            }
        } finally {
            foreach ($key in $childEnvironment.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
        }
    }
    $identity = $null
    for ($attempt = 0; $attempt -lt 20 -and $null -eq $identity; $attempt += 1) {
        Start-Sleep -Milliseconds 100
        $identity = Get-ProcessIdentityById ([int]$process.Id)
    }
    if ($null -eq $identity) {
        try { if (-not $process.HasExited) { $process.Kill() } } catch { }
        throw "$Name process identity could not be observed after launch; startup was not retained"
    }
    try {
        if (Test-StopRequested) {
            Stop-ProcessTreeForCancellation ([int]$process.Id) $identity
            throw 'startup was canceled by stop.bat'
        }
        $observed = Get-CimInstance Win32_Process -Filter "ProcessId=$($process.Id)" -ErrorAction SilentlyContinue
        $normalMarker = $Marker.Replace('/', '\')
        if ($null -eq $observed -or ([string]$observed.CommandLine).Replace('/', '\').IndexOf($normalMarker, [StringComparison]::OrdinalIgnoreCase) -lt 0) {
            Stop-ProcessTreeForCancellation ([int]$process.Id) $identity
            throw "$Name process failed ownership validation and was not retained"
        }
        $treeIdentities = @(Get-ProcessTreeIdentities ([int]$process.Id))
        if (Test-StopRequested) {
            Stop-ProcessTreeForCancellation ([int]$process.Id) $identity
            throw 'startup was canceled by stop.bat'
        }
        return [ordered]@{
            pid = [int]$process.Id
            root_pid = [int]$process.Id
            root_identity = $identity
            tree_identities = $treeIdentities
            owned = $true
            status = 'starting'
            marker = $Marker
            executable = [IO.Path]::GetFullPath($FilePath)
        }
    } catch {
        # Preserve the original failure only after an ownership-validated tree
        # has been synchronously removed.  A stop request or marker mismatch
        # must never leave an unrecorded API/worker/Caddy process behind.
        if (Test-Path -LiteralPath $StopRequestPath -PathType Leaf) {
            if ($identity) { Stop-ProcessTreeForCancellation ([int]$process.Id) $identity }
        }
        throw
    }
}

function Get-ManagedProcess($Component) {
    if ($null -eq $Component -or -not $Component.pid -or [int]$Component.pid -le 0) { return $null }
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$Component.pid)" -ErrorAction SilentlyContinue
    if ($null -eq $process) { return $null }
    $command = [string]$process.CommandLine
    $normalMarker = ([string]$Component.marker).Replace('/', '\')
    $markerMatchesCommand = (-not $normalMarker) -or ($command.Replace('/', '\').IndexOf($normalMarker, [StringComparison]::OrdinalIgnoreCase) -ge 0)
    $markerMatchesExecutable = $false
    if (-not $markerMatchesCommand -and $process.ExecutablePath) {
        try { $markerMatchesExecutable = ([IO.Path]::GetFullPath([string]$process.ExecutablePath)).StartsWith($normalMarker, [StringComparison]::OrdinalIgnoreCase) } catch { }
    }
    if (-not $markerMatchesCommand -and -not $markerMatchesExecutable) { return $null }
    if ([string]$Component.executable -and $process.ExecutablePath) {
        if ([IO.Path]::GetFullPath([string]$process.ExecutablePath) -ne [IO.Path]::GetFullPath([string]$Component.executable)) { return $null }
    }
    if ($Component.PSObject.Properties.Name -contains 'root_identity' -and $Component.root_identity) {
        if (-not (Test-ProcessIdentity $process $Component.root_identity)) { return $null }
    }
    return $process
}

function Get-DescendantProcessIds([int]$RootPid) {
    # Start-Process may return a venv/launcher shim while the actual service
    # process is its child (notably uv-managed Python on Windows).  Enumerate
    # only descendants of an already ownership-validated root so stop never
    # scans or terminates unrelated system/AoiTalk processes.
    $all = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $found = New-Object System.Collections.Generic.List[int]
    $queue = New-Object System.Collections.Generic.Queue[int]
    $queue.Enqueue($RootPid)
    while ($queue.Count -gt 0) {
        $parent = $queue.Dequeue()
        foreach ($child in @($all | Where-Object { [int]$_.ParentProcessId -eq $parent })) {
            $childPid = [int]$child.ProcessId
            if ($childPid -le 0 -or $found.Contains($childPid)) { continue }
            $found.Add($childPid)
            $queue.Enqueue($childPid)
        }
    }
    return $found.ToArray()
}

function Test-ManagedDescendant($Process, $Component) {
    if ($null -eq $Process -or $null -eq $Component) { return $false }
    $marker = ([string]$Component.marker).Replace('/', '\')
    if (-not $marker) { return $false }
    $command = ([string]$Process.CommandLine).Replace('/', '\')
    if ($command.IndexOf($marker, [StringComparison]::OrdinalIgnoreCase) -ge 0) { return $true }
    if ($Process.ExecutablePath) {
        try { return ([IO.Path]::GetFullPath([string]$Process.ExecutablePath)).StartsWith($marker, [StringComparison]::OrdinalIgnoreCase) } catch { }
    }
    return $false
}

function Test-Listening([int]$Port, [string]$BindHost = '127.0.0.1') {
    try {
        $result = Test-NetConnection -ComputerName $BindHost -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue
        return [bool]$result
    } catch { return $false }
}

function Wait-Listening([int]$Port, [int]$TimeoutSeconds = 30, [string]$BindHost = '127.0.0.1', [switch]$CancelOnStopRequest) {
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($CancelOnStopRequest) { Assert-StartNotCanceled }
        if (Test-Listening $Port $BindHost) { return }
        Start-Sleep -Milliseconds 250
    }
    throw "service did not listen on $BindHost`:$Port within ${TimeoutSeconds}s"
}

function Get-FrontendFingerprint {
    # 共通会話UIとworkspace解決もproduction frontendの入力に含める。
    # 生成distとTypeScript build infoはbuild後に変わるため、fingerprintへ含めない。
    $files = @(
        foreach ($directory in @('apps/web', 'packages/agent-chat/src')) {
            $path = Join-Path $RepoRoot $directory
            if (Test-Path -LiteralPath $path -PathType Container) {
                Get-ChildItem -LiteralPath $path -Recurse -File |
                    Where-Object {
                        $_.FullName -notmatch '\\(dist|node_modules|\.vite)\\' -and
                        $_.Name -notlike '*.tsbuildinfo'
                    }
            }
        }
        foreach ($relative in @(
            'packages/agent-chat/styles.css', 'packages/agent-chat/contract.schema.json',
            'packages/agent-chat/package.json', 'packages/agent-chat/tsconfig.json',
            'package.json', 'pnpm-lock.yaml', 'pnpm-workspace.yaml', 'tsconfig.json'
        )) {
            $path = Join-Path $RepoRoot $relative
            if (Test-Path -LiteralPath $path -PathType Leaf) { Get-Item -LiteralPath $path }
        }
    ) | Sort-Object FullName -Unique
    $builder = [Text.StringBuilder]::new()
    foreach ($file in $files) {
        $relative = $file.FullName.Substring($RepoRoot.Length).TrimStart('\', '/')
        $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
        [void]$builder.Append($relative).Append(':').Append($hash).Append("`n")
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $digest = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($builder.ToString())) } finally { $sha.Dispose() }
    return ("SHA256:" + ([Convert]::ToBase64String($digest)))
}

function Ensure-FrontendBuild([string]$PnpmPath) {
    $dist = Join-Path $RepoRoot 'apps/web/dist/index.html'
    $fingerprint = Get-FrontendFingerprint
    $old = $null
    if (Test-Path -LiteralPath $FingerprintPath) { try { $old = Get-Content -LiteralPath $FingerprintPath -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $old = $null } }
    if (-not (Test-Path -LiteralPath $dist -PathType Leaf) -or $null -eq $old -or [string]$old.fingerprint -ne $fingerprint) {
        Invoke-Checked $PnpmPath @('--filter', '@generation-studio/web', 'build') @{} $RepoRoot -CancelOnStopRequest
        if (-not (Test-Path -LiteralPath $dist -PathType Leaf)) { throw 'frontend build completed without apps/web/dist/index.html' }
        Write-JsonAtomic $FingerprintPath ([ordered]@{ schema_version = '1'; fingerprint = $fingerprint; built_at = [DateTime]::UtcNow.ToString('o') })
    }
    return [IO.Path]::GetFullPath((Join-Path $RepoRoot 'apps/web/dist'))
}

function Setup-Dependencies {
    Ensure-Directories
    $python = Get-PythonPath
    $uv = Get-CommandPath @('uv.exe', 'uv')
    if (-not $uv) { throw 'uv was not found; install uv and run setup.bat again' }
    # The lockfile is the single Python dependency source of truth.  This is
    # intentionally setup-only; run.bat never installs or upgrades.
    Invoke-Checked $uv @('sync', '--locked')
    $python = Get-PythonPath
    $pnpm = Get-PnpmPath
    if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot 'node_modules/.modules.yaml') -PathType Leaf)) {
        Invoke-Checked $pnpm @('install', '--frozen-lockfile')
    }
    $config = New-Config
    if (-not (Get-CaddyPath)) {
        $url = if ($env:GENERATION_STUDIO_CADDY_DOWNLOAD_URL) { $env:GENERATION_STUDIO_CADDY_DOWNLOAD_URL } else { 'https://github.com/caddyserver/caddy/releases/download/v2.9.1/caddy_2.9.1_windows_amd64.zip' }
        $zip = Join-Path $RuntimeRoot 'caddy.zip'
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
        $extract = Join-Path $RuntimeRoot 'caddy-extract'
        if (Test-Path $extract) { Remove-Item -LiteralPath $extract -Recurse -Force }
        Expand-Archive -LiteralPath $zip -DestinationPath $extract -Force
        $binary = Get-ChildItem -LiteralPath $extract -Filter caddy.exe -Recurse -File | Select-Object -First 1
        if ($null -eq $binary) { throw 'Caddy download did not contain caddy.exe' }
        Copy-Item -LiteralPath $binary.FullName -Destination (Join-Path $BinRoot 'caddy.exe') -Force
        Remove-Item -LiteralPath $zip,$extract -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Output 'Generation Studio setup complete (no services were started)'
}

function Invoke-Psql($Config, [string]$Sql, [string]$Database = 'postgres', [switch]$Admin) {
    $psql = Get-CommandPath @('psql.exe', 'psql')
    if (-not $psql) { throw 'PostgreSQL 16 psql.exe was not found' }
    $user = if ($Admin) { [string]$Config.database.admin_user } else { [string]$Config.database.user }
    $password = if ($Admin) { [string]$Config.database.admin_password } else { [string]$Config.database.password }
    $env = @{ PGPASSWORD = $password; PGHOST = [string]$Config.database.host; PGPORT = [string]$Config.database.port; PGUSER = $user }
    Invoke-Checked $psql @('-v', 'ON_ERROR_STOP=1', '-Atq', '-d', $Database, '-c', (Quote-ProcessArgument $Sql)) $env $RepoRoot -CaptureOutput -CancelOnStopRequest
}

function Ensure-DatabaseObjects($Config) {
    # Idempotently create only the dedicated role/database.  Existing rows and
    # schemas are never dropped, and port 5432 is never queried or changed.
    $role = [string]$Config.database.user
    $db = [string]$Config.database.name
    $password = ([string]$Config.database.password).Replace("'", "''")
    $roleSql = "DO `$`$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '$role') THEN CREATE ROLE $role LOGIN PASSWORD '$password'; END IF; END `$`$;"
    Invoke-Psql $Config $roleSql -Admin | Out-Null
    $exists = Invoke-Psql $Config "SELECT 1 FROM pg_database WHERE datname = '$db'" -Admin
    if (-not ($exists -match '1')) { Invoke-Psql $Config "CREATE DATABASE $db OWNER $role" -Admin | Out-Null }
}

function Get-PostgresPostmasterPid([string]$PostmasterPath) {
    if (-not (Test-Path -LiteralPath $PostmasterPath -PathType Leaf)) { return 0 }
    try {
        [int]$postmasterPid = 0
        $line = (Get-Content -LiteralPath $PostmasterPath -TotalCount 1 -ErrorAction Stop).Trim()
        if ([int]::TryParse($line, [ref]$postmasterPid) -and $postmasterPid -gt 0) { return $postmasterPid }
    } catch { }
    return 0
}

function Get-PostgresListener([int]$Port, [string]$BindHost = '127.0.0.1') {
    # Return only a listener compatible with the configured loopback bind.  A
    # missing LocalAddress is tolerated for older Windows/CIM shims, but an
    # explicit unrelated address must never be used as an ownership proof.
    foreach ($listener in @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)) {
        $localAddress = [string]$listener.LocalAddress
        if ($localAddress -and $BindHost -and $localAddress -notin @($BindHost, '0.0.0.0', '::', '::0')) { continue }
        return $listener
    }
    return $null
}

function Test-PostgresProcessForCluster($Process, [string]$ClusterRoot) {
    if ($null -eq $Process) { return $false }
    # PostgreSQL's postmaster is the only process allowed to own this cluster.
    # Keep the check optional for fields hidden by restricted CIM permissions,
    # while rejecting an explicitly different executable or data directory.
    if ($Process.ExecutablePath) {
        try {
            $executableName = [IO.Path]::GetFileName([string]$Process.ExecutablePath)
            if ($executableName -and $executableName -notmatch '^postgres(?:\.exe)?$') { return $false }
        } catch { return $false }
    }
    $command = ([string]$Process.CommandLine).Replace('/', '\')
    if ($command) {
        $marker = ([IO.Path]::GetFullPath($ClusterRoot)).Replace('/', '\').TrimEnd('\')
        if ($command.IndexOf($marker, [StringComparison]::OrdinalIgnoreCase) -lt 0) { return $false }
    }
    return $true
}

function Wait-PostgresIdentity($Config, [int]$TimeoutSeconds = 30) {
    if ($TimeoutSeconds -le 0) { throw 'PostgreSQL identity wait timeout must be positive' }
    $clusterRoot = Resolve-RuntimePath ([string]$Config.database.cluster_root) 'PostgreSQL cluster root'
    $postmasterPath = Join-Path $clusterRoot 'postmaster.pid'
    $port = [int]$Config.database.port
    $bindHost = [string]$Config.database.host
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        Assert-StartNotCanceled
        $postmasterPid = Get-PostgresPostmasterPid $postmasterPath
        if ($postmasterPid -gt 0) {
            $postmaster = Get-CimInstance Win32_Process -Filter "ProcessId=$postmasterPid" -ErrorAction SilentlyContinue
            $listener = Get-PostgresListener $port $bindHost
            $listenerPid = if ($listener) { [int]$listener.OwningProcess } else { 0 }
            if ($null -ne $postmaster -and $listenerPid -eq $postmasterPid -and (Test-PostgresProcessForCluster $postmaster $clusterRoot)) {
                # Capture and immediately re-check the identity at the kill
                # boundary.  This closes the PID-reuse race between reading
                # postmaster.pid and proving the listener owner.
                $identity = Get-ProcessIdentity $postmaster
                $confirm = Get-CimInstance Win32_Process -Filter "ProcessId=$postmasterPid" -ErrorAction SilentlyContinue
                if ($null -ne $confirm -and (Test-ProcessIdentity $confirm $identity) -and (Test-PostgresProcessForCluster $confirm $clusterRoot)) {
                    return [pscustomobject]@{
                        cluster_root = $clusterRoot
                        postmaster_path = $postmasterPath
                        pid = $postmasterPid
                        identity = $identity
                        listener_pid = $listenerPid
                    }
                }
            }
        }
        Start-Sleep -Milliseconds 200
    }
    throw "dedicated PostgreSQL started without an observable postmaster identity within ${TimeoutSeconds}s"
}

function Stop-StartedPostgresCluster([string]$ClusterRoot, [int]$Port, $ExpectedIdentity, [int]$TimeoutSeconds = 30) {
    if ($TimeoutSeconds -le 0) { throw 'PostgreSQL cleanup timeout must be positive' }
    $root = Resolve-RuntimePath $ClusterRoot 'PostgreSQL cluster root'
    $postmasterPath = Join-Path $root 'postmaster.pid'
    $pgCtl = Get-CommandPath @('pg_ctl.exe', 'pg_ctl')
    $postmasterPid = Get-PostgresPostmasterPid $postmasterPath
    $listener = Get-PostgresListener $Port '127.0.0.1'
    $listenerPid = if ($listener) { [int]$listener.OwningProcess } else { 0 }
    $expectedPid = if ($ExpectedIdentity -and $ExpectedIdentity.pid) { [int]$ExpectedIdentity.pid } else { 0 }

    if ($expectedPid -le 0 -and $postmasterPid -gt 0) {
        $candidate = Get-CimInstance Win32_Process -Filter "ProcessId=$postmasterPid" -ErrorAction SilentlyContinue
        if ($null -ne $candidate -and (Test-PostgresProcessForCluster $candidate $root)) {
            $ExpectedIdentity = Get-ProcessIdentity $candidate
            $expectedPid = $postmasterPid
        }
    }
    # Never issue pg_ctl stop when the data directory's PID cannot be tied to a
    # live postgres process.  In particular, a stale/reused postmaster.pid or a
    # listener owned by another PostgreSQL instance remains untouched.
    if ($expectedPid -le 0) {
        if ($listenerPid -gt 0) { throw 'PostgreSQL cleanup refused an unverified listener' }
        return
    }
    if ($postmasterPid -gt 0 -and $postmasterPid -ne $expectedPid) { throw 'PostgreSQL cleanup refused a changed postmaster PID' }
    if ($listenerPid -gt 0 -and $listenerPid -ne $expectedPid) { throw 'PostgreSQL cleanup refused an unrelated listener' }
    $postmaster = Get-CimInstance Win32_Process -Filter "ProcessId=$expectedPid" -ErrorAction SilentlyContinue
    if ($postmasterPid -gt 0 -and $null -eq $postmaster) {
        # The process already exited; do not hand a stale PID file to pg_ctl,
        # which could otherwise target a reused unrelated PID.  A live
        # listener would still be unsafe without a process identity proof.
        if ($listenerPid -gt 0) { throw 'PostgreSQL cleanup refused an unobservable postmaster' }
        return
    }
    if ($null -ne $postmaster -and (-not (Test-ProcessIdentity $postmaster $ExpectedIdentity) -or -not (Test-PostgresProcessForCluster $postmaster $root))) {
        throw 'PostgreSQL cleanup refused a changed postmaster identity'
    }
    if (-not $pgCtl) { throw 'owned PostgreSQL cleanup requires pg_ctl.exe' }
    Invoke-Checked $pgCtl @('-D', $root, '-m', 'fast', 'stop')
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        $currentPid = Get-PostgresPostmasterPid $postmasterPath
        $currentListener = Get-PostgresListener $Port '127.0.0.1'
        $currentListenerPid = if ($currentListener) { [int]$currentListener.OwningProcess } else { 0 }
        if ($currentPid -gt 0 -and $currentPid -ne $expectedPid) { throw 'PostgreSQL cleanup observed a changed postmaster PID' }
        if ($currentListenerPid -gt 0 -and $currentListenerPid -ne $expectedPid) { throw 'PostgreSQL cleanup observed an unrelated listener' }
        if ($currentPid -le 0 -and $currentListenerPid -le 0) { return }
        Start-Sleep -Milliseconds 200
    }
    throw "owned PostgreSQL cluster did not stop within ${TimeoutSeconds}s"
}

function Wait-PostgresReady($Config, [int]$TimeoutSeconds = 60) {
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        Assert-StartNotCanceled
        try {
            $version = (Invoke-Psql $Config 'SHOW server_version_num' -Database 'postgres' -Admin | Select-Object -Last 1).Trim()
            if ($version.StartsWith('16')) { return $version }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    throw "PostgreSQL did not become ready within ${TimeoutSeconds}s"
}

function Ensure-Postgres($Config, $State, [switch]$ExistingOnly) {
    $port = [int]$Config.database.port
    $clusterRoot = Resolve-RuntimePath ([string]$Config.database.cluster_root) 'PostgreSQL cluster root'
    $versionFile = Join-Path $clusterRoot 'PG_VERSION'
    $clusterExists = Test-Path -LiteralPath $clusterRoot -PathType Container
    $versionExists = Test-Path -LiteralPath $versionFile -PathType Leaf
    # Existing-only recovery must fail before command discovery, directory
    # creation, or initdb probing when the configured cluster is incomplete.
    if ($ExistingOnly -and (-not $clusterExists -or -not $versionExists)) {
        throw 'backup mode requires an existing PostgreSQL cluster (existing-only recovery)'
    }
    Write-Verbose "postgres: checking listen $port"
    if (Test-Listening $port ([string]$Config.database.host)) {
        Write-Verbose 'postgres: existing listener; proving launcher ownership before any database mutation'
        # A port owner is not a safe ownership proof.  Only a prior state file,
        # the same in-repo cluster root, and a matching postmaster/listener PID
        # authorize role/database preparation.  An external PostgreSQL 16 on
        # 55432 must never receive migrations or bootstrap writes.
        $previous = $State.components.postgres
        $postmasterPath = Join-Path $clusterRoot 'postmaster.pid'
        $postmasterPid = 0
        if (Test-Path -LiteralPath $postmasterPath) {
            try { $postmasterPid = [int](Get-Content -LiteralPath $postmasterPath -TotalCount 1) } catch { $postmasterPid = 0 }
        }
        $listener = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue | Select-Object -First 1
        $listenerPid = if ($listener) { [int]$listener.OwningProcess } else { 0 }
        $listenerProcess = if ($listenerPid -gt 0) { Get-CimInstance Win32_Process -Filter "ProcessId=$listenerPid" -ErrorAction SilentlyContinue } else { $null }
        $previousRootIdentity = if ($previous -and $previous.PSObject.Properties.Name -contains 'root_identity') { $previous.root_identity } else { $null }
        $identityMatches = $null -ne $listenerProcess -and $null -ne $previousRootIdentity -and (Test-ProcessIdentity $listenerProcess $previousRootIdentity)
        $previousRoot = if ($previous -and $previous.PSObject.Properties.Name -contains 'cluster_root' -and $previous.cluster_root) { [IO.Path]::GetFullPath([string]$previous.cluster_root) } else { '' }
        $preserveOwned = [bool]($previous -and $previous.owned -and $postmasterPid -gt 0 -and $listenerPid -eq $postmasterPid -and $identityMatches -and $previousRoot -and $previousRoot -eq $clusterRoot)
        if (-not $preserveOwned) {
            $State.components.postgres = [ordered]@{ pid = 0; owned = $false; external = $true; status = 'external'; marker = ''; executable = ''; cluster_root = $clusterRoot; port = $port }
            Save-State $State
            throw "port $port is occupied by an unowned PostgreSQL listener; existing process was not changed"
        }
        $version = ''
        try { $version = Wait-PostgresReady $Config } catch { throw "owned PostgreSQL on port $port is not ready; existing process was not changed" }
        if (-not $version.StartsWith('16')) { throw "Generation Studio requires PostgreSQL major version 16 on port $port" }
        if (-not $ExistingOnly) {
            Write-Verbose 'postgres: ensuring role/database on the previously owned cluster'
            try { Ensure-DatabaseObjects $Config } catch { throw 'dedicated PostgreSQL is reachable but role/database preparation failed; existing process was not stopped' }
        }
        $State.components.postgres.pid = $postmasterPid
        $State.components.postgres.owned = $true
        $State.components.postgres.status = 'running'
        $State.components.postgres.cluster_root = $clusterRoot
        $State.components.postgres.port = $port
        $State.components.postgres.root_identity = $previousRootIdentity
        Save-State $State
        return
    }
    $pgCtl = Get-CommandPath @('pg_ctl.exe', 'pg_ctl')
    # initdb is needed only for a brand-new normal start.  An existing cluster
    # must not depend on initdb being installed or probed during recovery.
    $initdb = if ($versionExists) { $null } else { Get-CommandPath @('initdb.exe', 'initdb') }
    if (-not $pgCtl -or ((-not $versionExists) -and -not $initdb)) { throw 'PostgreSQL 16 pg_ctl/initdb was not found' }
    Write-Verbose 'postgres: starting dedicated cluster'
    if (-not $clusterExists) { New-Item -ItemType Directory -Force -Path $clusterRoot | Out-Null }
    if (-not $versionExists) {
        $passwordFile = Join-Path $RuntimeRoot 'postgres-admin-password.tmp'
        Set-Content -LiteralPath $passwordFile -Value ([string]$Config.database.admin_password) -Encoding ASCII -NoNewline
        try { Invoke-Checked $initdb @('-D', (Quote-ProcessArgument $clusterRoot), '-U', [string]$Config.database.admin_user, '--auth=scram-sha-256', "--pwfile=$(Quote-ProcessArgument $passwordFile)") -CancelOnStopRequest } finally { Remove-Item -LiteralPath $passwordFile -Force -ErrorAction SilentlyContinue }
    }
    # Test-Listening can miss a listener during a short bind transition.  Do
    # a second ownership-neutral probe immediately before pg_ctl so a running
    # cluster or an external listener is never adopted by this start attempt.
    $preexistingPostmasterPath = Join-Path $clusterRoot 'postmaster.pid'
    $preexistingPid = Get-PostgresPostmasterPid $preexistingPostmasterPath
    $preexistingProcess = if ($preexistingPid -gt 0) { Get-CimInstance Win32_Process -Filter "ProcessId=$preexistingPid" -ErrorAction SilentlyContinue } else { $null }
    $preexistingListener = Get-PostgresListener $port ([string]$Config.database.host)
    if ($preexistingListener) {
        $State.components.postgres = [ordered]@{ pid = 0; owned = $false; external = $true; status = 'external'; marker = ''; executable = ''; cluster_root = $clusterRoot; port = $port }
        Save-State $State
        throw "port $port is occupied by a PostgreSQL listener; existing process was not changed"
    }
    if ($null -ne $preexistingProcess) {
        throw 'dedicated PostgreSQL data directory already has an active postmaster; existing process was not changed'
    }
    $log = Join-Path $LogRoot 'postgres.log'
    $pgStarted = $false
    $ownedIdentity = $null
    try {
        Invoke-Checked $pgCtl @('-D', (Quote-ProcessArgument $clusterRoot), '-o', (Quote-ProcessArgument "-h $($Config.database.host) -p $port"), '-l', (Quote-ProcessArgument $log), 'start') -CancelOnStopRequest
        $pgStarted = $true
        # pg_ctl on Windows returns before postmaster.pid and the process table
        # are populated.  Wait for the exact data-dir PID, process identity,
        # and listener owner instead of treating that transient window as a
        # failed start.
        $observation = Wait-PostgresIdentity $Config -TimeoutSeconds 30
        $ownedPid = [int]$observation.pid
        $ownedIdentity = $observation.identity
        $State.components.postgres = [ordered]@{ pid = $ownedPid; owned = $true; status = 'starting'; marker = $clusterRoot; executable = [IO.Path]::GetFullPath($pgCtl); cluster_root = $clusterRoot; port = $port; root_identity = $ownedIdentity }
        # Persist ownership as soon as identity is proven so a concurrent
        # stop.bat can observe and safely clean the exact cluster.
        Save-State $State
        Assert-StartNotCanceled
        Write-Verbose 'postgres: listener is up; ensuring role/database'
        Wait-Listening $port 30 ([string]$Config.database.host) -CancelOnStopRequest
        Wait-PostgresReady $Config | Out-Null
        if (-not $ExistingOnly) {
            try { Ensure-DatabaseObjects $Config } catch { throw 'dedicated PostgreSQL started but role/database preparation failed; inspect runtime logs' }
        }
        $State.components.postgres.status = 'running'
        Save-State $State
    } catch {
        if ($pgStarted) {
            # Cleanup is identity-gated and data-dir-specific.  If the PID was
            # never observable, refuse to issue a broad process/port kill;
            # leave only a sanitized failed state for a safe retry.
            try { Stop-StartedPostgresCluster $clusterRoot $port $ownedIdentity -TimeoutSeconds 30 } catch { Write-Warning 'PostgreSQL startup cleanup was refused by ownership validation; inspect runtime logs before retrying' }
            if ($State.components.postgres -and $State.components.postgres.owned) {
                $State.components.postgres.status = 'failed'
                if ($State.components.postgres -is [System.Collections.IDictionary]) {
                    $State.components.postgres['failure_code'] = 'startup_failed'
                } elseif ($null -ne $State.components.postgres.PSObject.Properties['failure_code']) {
                    $State.components.postgres.failure_code = 'startup_failed'
                } else {
                    $State.components.postgres | Add-Member -NotePropertyName 'failure_code' -NotePropertyValue 'startup_failed'
                }
                try { Save-State $State } catch { }
            }
        }
        throw
    }
}

function Invoke-Migrations($Config, [string]$PythonPath) {
    $env = Get-ChildEnvironment $Config
    Invoke-Checked $PythonPath @('-m', 'alembic', '-c', 'db/migrations/alembic.ini', 'upgrade', 'head') $env -CancelOnStopRequest
}

function Write-TextAtomic([string]$Path, [string]$Content) {
    $directory = Split-Path -Parent $Path
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    $temporary = "$Path.$([guid]::NewGuid().ToString('N')).tmp"
    $backup = "$Path.$([guid]::NewGuid().ToString('N')).bak"
    $committed = $false
    try {
        $utf8 = [Text.UTF8Encoding]::new($false)
        [IO.File]::WriteAllText($temporary, $Content, $utf8)
        if ([IO.File]::Exists($Path)) {
            [IO.File]::Replace($temporary, $Path, $backup, $false)
        } else {
            [IO.File]::Move($temporary, $Path)
        }
        $committed = $true
    } finally {
        if ([IO.File]::Exists($temporary)) {
            Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
        }
        if ([IO.File]::Exists($backup)) {
            if (-not [IO.File]::Exists($Path)) {
                try { [IO.File]::Move($backup, $Path) } catch { }
            } elseif ($committed -or [IO.File]::Exists($Path)) {
                Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

function Quote-ComfyYamlScalar([string]$Value) {
    return "'" + $Value.Replace("'", "''") + "'"
}

function Get-ComfySupplementaryPathEntries($Config) {
    # 追加パスは明示された非秘密設定だけを受け取り、実在するディレクトリ
    # 以外を起動へ渡さない。portable 側の設定やモデル実体は変更しない。
    $raw = Get-RuntimeProperty $Config 'comfy_extra_model_paths' $null
    if ($null -eq $raw) { return @() }
    if ($raw -is [string] -or $raw -is [Array] -or
        (-not ($raw -is [Collections.IDictionary]) -and @($raw.PSObject.Properties).Count -eq 0)) {
        throw 'comfy_extra_model_pathsはカテゴリからディレクトリへのマッピングで指定してください'
    }

    $categories = if ($raw -is [Collections.IDictionary]) {
        @($raw.Keys | ForEach-Object { [string]$_ })
    } else {
        @($raw.PSObject.Properties.Name | ForEach-Object { [string]$_ })
    }
    $entries = @()
    $seen = @{}
    foreach ($category in $categories) {
        if ($category -notmatch '^[A-Za-z][A-Za-z0-9_]*$' -or $category -in @('base_path', 'is_default')) {
            throw 'comfy_extra_model_pathsに不正なモデルカテゴリがあります'
        }
        $refs = Get-RuntimeProperty $raw $category $null
        if ($null -eq $refs) { throw 'comfy_extra_model_pathsに空のディレクトリ参照があります' }
        foreach ($ref in @($refs)) {
            if ($ref -isnot [string] -or [string]::IsNullOrWhiteSpace([string]$ref)) {
                throw 'comfy_extra_model_pathsのディレクトリ参照は文字列で指定してください'
            }
            $value = ([string]$ref).Trim()
            if ($value.IndexOf([char]0) -ge 0 -or $value -match '[\r\n\x00-\x1F]') {
                throw 'comfy_extra_model_pathsに不正なディレクトリ参照があります'
            }
            if (-not [IO.Path]::IsPathRooted($value)) {
                throw 'comfy_extra_model_pathsのディレクトリ参照は絶対パスで指定してください'
            }
            try { $full = [IO.Path]::GetFullPath($value) } catch { throw 'comfy_extra_model_pathsに不正なディレクトリ参照があります' }
            $item = Get-Item -LiteralPath $full -Force -ErrorAction SilentlyContinue
            if ($null -eq $item -or -not $item.PSIsContainer) {
                throw 'comfy_extra_model_pathsのディレクトリ参照が存在しません'
            }
            if ([bool]($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw 'comfy_extra_model_pathsのディレクトリ参照にreparse pointは指定できません'
            }
            $key = "$category|$($item.FullName.ToLowerInvariant())"
            if ($seen.ContainsKey($key)) { continue }
            $seen[$key] = $true
            $entries += [pscustomobject]@{ category = $category; path = [IO.Path]::GetFullPath($item.FullName) }
        }
    }
    return $entries
}

function New-ComfySupplementaryPathsConfig($Config) {
    $entries = @(Get-ComfySupplementaryPathEntries $Config)
    if ($entries.Count -eq 0) { return $null }
    $lines = @(
        '# Workbench管理の補助モデルパス。'
        '# runtime/generation-studioに生成し、portable側は読み取り専用とする。'
    )
    $index = 0
    foreach ($entry in $entries) {
        $index += 1
        $section = "workbench_owned_$($entry.category)_$index"
        $lines += "$($section):"
        $lines += "    base_path: $(Quote-ComfyYamlScalar $entry.path)"
        $lines += "    $($entry.category): '.'"
    }
    $content = ($lines -join [Environment]::NewLine) + [Environment]::NewLine
    Write-TextAtomic $ComfySupplementaryPathsPath $content
    return [IO.Path]::GetFullPath($ComfySupplementaryPathsPath)
}

function Get-ComfyDisableCompiler($Config) {
    $value = Get-RuntimeProperty $Config 'comfy_disable_compiler' $false
    if ($value -isnot [bool]) { throw 'comfy_disable_compiler must be a boolean' }
    return $value
}

function Test-ComfyDisableCompilerArgument([string]$CommandLine) {
    return [regex]::IsMatch([string]$CommandLine, '(?<!\S)--disable-comfy-compiler(?!\S)')
}

function Ensure-Comfy($Config, $State, $VerifiedH3Plan = $null, $VerifiedQwenPlan = $null) {
    Assert-H3HookStartAllowed $VerifiedH3Plan
    Assert-QwenHookStartAllowed $VerifiedQwenPlan
    # A previous owned cmd root is authoritative while ComfyUI is still
    # loading.  Do not probe /system_stats here: a slow HTTP handler would
    # turn the optional 8188 TCP listener check into an accidental Studio
    # startup gate.
    $previous = $State.components.comfy
    if ($previous -and $previous.owned -and (Get-ManagedProcess $previous)) { return }
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort ([int]$Config.comfy_port) -ErrorAction SilentlyContinue)
    if ($listeners.Count -gt 0) {
        # A listener that is not our previously owned process is external.  It
        # is deliberately left alone; API/Caddy still start and can use the
        # endpoint when it becomes healthy.
        $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; external = $true; status = 'external'; marker = [string]$Config.comfy_root; executable = ''; root = [string]$Config.comfy_root }
        Save-State $State
        Write-Warning "ComfyUI port $($Config.comfy_port) is already occupied; keeping the existing process and continuing Studio startup"
        return
    }
    $root = [IO.Path]::GetFullPath([string]$Config.comfy_root)
    if (-not (Test-Path -LiteralPath $root -PathType Container)) {
        $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; status = 'unavailable'; failure_code = 'root_missing'; marker = $root; executable = ''; root = $root }
        Save-State $State
        Write-Warning 'ComfyUI portable root is unavailable; continuing Studio startup without ComfyUI'
        return
    }
    # Prefer ``run_nvidia_gpu.bat``, but keep a deterministic CPU fallback for
    # installations where that GPU shortcut is absent and only ``run_cpu.bat``
    # shipped (or the shortcut was removed during a portable update).  This selection is
    # existence-only: do not execute or mutate either external batch file
    # while probing, and never infer ownership from TCP 8188.
    $launcher = $null
    $launcherVariant = $null
    foreach ($candidateName in @('run_nvidia_gpu.bat', 'run_cpu.bat')) {
        $candidate = Join-Path $root $candidateName
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $launcher = [IO.Path]::GetFullPath($candidate)
            $launcherVariant = $candidateName
            break
        }
    }
    if (-not $launcher) {
        $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; status = 'unavailable'; failure_code = 'launcher_missing'; marker = $root; executable = ''; root = $root }
        Save-State $State
        Write-Warning 'ComfyUI portable GPU/CPU launcher was not found; continuing Studio startup without ComfyUI'
        return
    }
    if ($launcherVariant -eq 'run_cpu.bat') {
        Write-Warning 'ComfyUI GPU launcher was not found; using the portable CPU launcher fallback'
    }
    $supplementaryConfig = $null
    try {
        $disableCompiler = Get-ComfyDisableCompiler $Config
        $modelsDirectory = [string](Get-RuntimeProperty $Config 'comfy_models_directory' '')
        if (-not [string]::IsNullOrWhiteSpace($modelsDirectory)) {
            if ($modelsDirectory -notmatch '^[A-Za-z]:[\\/]') { throw 'comfy_models_directory must be absolute' }
            $modelsDirectory = [IO.Path]::GetFullPath($modelsDirectory)
            if (-not (Test-Path -LiteralPath $modelsDirectory -PathType Container)) { throw 'comfy_models_directory does not exist' }
            $portableModels = [IO.Path]::GetFullPath((Join-Path $root 'ComfyUI\models'))
            if ($modelsDirectory.TrimEnd('\') -ieq $portableModels.TrimEnd('\') -or $modelsDirectory.StartsWith($portableModels.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'comfy_models_directory must be outside the portable models directory' }
        }
        $supplementaryConfig = New-ComfySupplementaryPathsConfig $Config
    } catch {
        $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; status = 'failed'; failure_code = 'extra_model_paths_invalid'; marker = $root; executable = ''; root = $root }
        Save-State $State
        Write-Warning 'Workbench管理のComfyUI補助モデルパス設定が不正です。ComfyUIなしでStudio起動を継続します'
        return
    }
    $directPython = $null -ne $supplementaryConfig -or -not [string]::IsNullOrWhiteSpace($modelsDirectory)
    if ($disableCompiler -and -not $directPython) {
        $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; status = 'failed'; failure_code = 'compiler_flag_requires_direct_python'; marker = $root; executable = ''; root = $root }
        Save-State $State
        Write-Warning 'comfy_disable_compilerにはWorkbench管理のportable Python起動経路が必要です。ComfyUIなしでStudio起動を継続します'
        return
    }

    $cmd = $null
    $portablePython = $null
    if (-not $directPython) {
        $cmd = Get-CommandPath @('cmd.exe', 'cmd')
        if (-not $cmd) {
            $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; status = 'unavailable'; failure_code = 'cmd_missing'; marker = $root; executable = ''; root = $root }
            Save-State $State
            Write-Warning 'cmd.exe was not found; continuing Studio startup without ComfyUI'
            return
        }
    } else {
        $portablePython = [IO.Path]::GetFullPath((Join-Path $root 'python_embeded\python.exe'))
        if (-not (Test-Path -LiteralPath $portablePython -PathType Leaf)) {
            $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; status = 'unavailable'; failure_code = 'python_missing'; marker = $root; executable = ''; root = $root }
            Save-State $State
            Write-Warning 'ComfyUI portable Pythonが見つかりません。ComfyUIなしでStudio起動を継続します'
            return
        }
    }

    # ``--windows-standalone-build`` in the portable launcher enables
    # ComfyUI's browser auto-launch.  This is the same effect as
    # ``--disable-auto-launch`` without patching the portable batch.  The portable tree is read-only for this
    # repository, so provide Python's webbrowser module with a successful
    # no-op command instead of changing run_nvidia_gpu.bat or opening a second
    # standard WebUI window.  The process itself remains the exact portable
    # selected portable launcher child requested by the operator.
    $comfyEnvironment = @{ BROWSER = 'cmd.exe /d /c exit 0 %s' }
    # 保守起動では stage の検証済み source だけを使い、未検証 cache を生成させない。
    if ($null -ne $VerifiedH3Plan -or $null -ne $VerifiedQwenPlan) { $comfyEnvironment.PYTHONDONTWRITEBYTECODE = '1' }
    if ($directPython) {
        $comfyEnvironment.PYTHONIOENCODING = 'utf-8'
        $comfyEnvironment.PYTHONUTF8 = '1'
    }
    $launcherMarker = $launcher
    $launcherExecutable = $cmd
    if ($null -ne $VerifiedH3Plan -and (Get-RuntimeProperty $VerifiedH3Plan 'Mode' '') -eq 'old-recovery') {
        Assert-H3OldRecoveryBoundary $VerifiedH3Plan $Config $State
    }
    if ($null -ne $VerifiedQwenPlan -and (Get-RuntimeProperty $VerifiedQwenPlan 'Mode' '') -eq 'old-recovery') {
        Assert-QwenHookOldRecoveryBoundary $VerifiedQwenPlan $Config $State
    }
    try {
        if ($directPython) {
            # 設定が明示された場合だけ、portable Python に既存 bat と同じ
            # 起動引数を渡し、Workbench 所有の補助 YAML を追加する。
            $portableArguments = @('-s', 'ComfyUI\main.py')
            if ($launcherVariant -eq 'run_cpu.bat') { $portableArguments += '--cpu' }
            $portableArguments += @('--windows-standalone-build', '--enable-manager')
            if ($null -ne $supplementaryConfig) { $portableArguments += @('--extra-model-paths-config', $supplementaryConfig) }
            if ($disableCompiler) { $portableArguments += '--disable-comfy-compiler' }
            if (-not [string]::IsNullOrWhiteSpace($modelsDirectory)) { $portableArguments += @('--models-directory', $modelsDirectory) }
            $launcherMarker = $portablePython
            $launcherExecutable = $portablePython
            $started = Start-BackgroundProcess $portablePython $portableArguments $comfyEnvironment $root (Join-Path $LogRoot 'comfy.stdout.log') (Join-Path $LogRoot 'comfy.stderr.log')
        } else {
            # Portable batch files commonly end in ``pause`` so a user can read a
            # crash when launched manually.  That pause must never leave a hidden
            # child waiting forever after an immediate failure: feed the cmd root
            # EOF through NUL while preserving the batch as an opaque external
            # artifact.  The root/descendant identities below remain the sole stop
            # authority; stdin redirection does not broaden ownership.
            $started = Start-BackgroundProcess $cmd @('/d', '/c', $launcher, '<', 'NUL') $comfyEnvironment $root (Join-Path $LogRoot 'comfy.stdout.log') (Join-Path $LogRoot 'comfy.stderr.log')
        }
    } catch {
        $State.components.comfy = [ordered]@{ pid = 0; launcher_pid = 0; owned = $false; status = 'failed'; failure_code = 'start_failed'; marker = $root; executable = ''; root = $root }
        Save-State $State
        Write-Warning 'ComfyUI launcher could not be started; continuing Studio startup without ComfyUI'
        return
    }

    # Record the cmd root immediately.  Do not wait for 127.0.0.1:8188 here:
    # custom-node/model loading may take minutes and must not gate API/Caddy or
    # turn a slow/failed ComfyUI start into a Studio shutdown.  Persist the
    # root and every descendant identity before returning so a concurrent stop
    # can clean a partially initialized tree even if cmd exits first.
    $identity = $null
    $treeIdentities = @()
    try {
        Start-Sleep -Milliseconds 200
        $identity = Get-ProcessIdentityById ([int]$started.Id)
        if ($null -eq $identity) { throw 'ComfyUI launcher identity could not be observed after launch' }
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$started.Id)" -ErrorAction SilentlyContinue
        $treeIdentities = @(Get-ProcessTreeIdentities ([int]$started.Id))
        $launcherMarker = $launcherMarker.Replace('/', '\')
        $command = if ($process) { ([string]$process.CommandLine).Replace('/', '\') } else { '' }
        $commandHasLauncher = $command.IndexOf($launcherMarker, [StringComparison]::OrdinalIgnoreCase) -ge 0
        $executableHasRoot = $false
        if ($process -and $process.ExecutablePath) { $executableHasRoot = ([IO.Path]::GetFullPath([string]$process.ExecutablePath)).StartsWith($root, [StringComparison]::OrdinalIgnoreCase) }
        $ownershipObserved = $commandHasLauncher -or $executableHasRoot
        if (-not $ownershipObserved) {
            # The process was started by this launcher but its marker/executable
            # could not be proven.  Never abandon it as an external process:
            # clean the captured identity-validated tree, or retain an owned
            # record for a safe stop.bat retry if cleanup cannot finish.
            if ($identity) {
                try {
                    Stop-ProcessTreeForCancellation ([int]$started.Id) $identity
                    $State.components.comfy = [ordered]@{ pid = [int]$started.Id; launcher_pid = [int]$started.Id; owned = $false; status = 'failed'; failure_code = 'identity_failed'; marker = $root; executable = ''; root = $root; browser_suppressed = $true; ownership_observed = $false }
                    Save-State $State
                    Write-Warning 'ComfyUI launcher ownership could not be validated; the unverified tree was cleaned and Studio will continue without ComfyUI'
                    return
                } catch {
                    $State.components.comfy = [ordered]@{ pid = [int]$started.Id; root_pid = [int]$started.Id; root_identity = $identity; tree_identities = $treeIdentities; launcher_pid = [int]$started.Id; launcher_marker = $launcherMarker; launcher_variant = $launcherVariant; launcher_executable = [IO.Path]::GetFullPath($launcherExecutable); owned = $true; status = 'failed'; failure_code = 'identity_failed'; marker = $root; executable = [IO.Path]::GetFullPath($launcherExecutable); root = $root; browser_suppressed = $true; ownership_observed = $false }
                    Save-State $State
                    Write-Warning 'ComfyUI launcher ownership could not be validated; cleanup is pending through the owned stop.bat path'
                    return
                }
            }
            $State.components.comfy = [ordered]@{ pid = [int]$started.Id; root_pid = [int]$started.Id; root_identity = $null; tree_identities = $treeIdentities; launcher_pid = [int]$started.Id; launcher_marker = $launcherMarker; launcher_variant = $launcherVariant; launcher_executable = [IO.Path]::GetFullPath($launcherExecutable); owned = $true; status = 'failed'; failure_code = 'identity_failed'; marker = $root; executable = [IO.Path]::GetFullPath($launcherExecutable); root = $root; browser_suppressed = $true; ownership_observed = $false }
            Save-State $State
            Write-Warning 'ComfyUI launcher identity could not be observed; retaining an owned record for safe cleanup'
            return
        }
        $State.components.comfy = [ordered]@{
            # Keep the cmd root as pid for the entire startup lifetime.  Using
            # the eventual 8188 listener PID would lose the parent-child
            # relationship and let Python be orphaned during initialization.
            pid = [int]$started.Id
            root_pid = [int]$started.Id
            root_identity = $identity
            tree_identities = $treeIdentities
            launcher_pid = [int]$started.Id
            launcher_marker = $launcherMarker
            launcher_variant = $launcherVariant
            launcher_executable = [IO.Path]::GetFullPath($launcherExecutable)
            owned = $true
            status = 'starting'
            marker = $root
            executable = if ($process) { [string]$process.ExecutablePath } else { [IO.Path]::GetFullPath($launcherExecutable) }
            root = $root
            browser_suppressed = $true
            disable_comfy_compiler = $disableCompiler
            ownership_observed = $ownershipObserved
            started_at = [DateTime]::UtcNow.ToString('o')
        }
        Save-State $State
        Assert-StartNotCanceled
        Write-Verbose 'ComfyUI launcher started in background; 8188 TCP listener is not a Studio startup gate'
    } catch {
        if (Test-StopRequested) {
            if ($identity) {
                try { Stop-ProcessTreeForCancellation ([int]$started.Id) $identity } catch {
                    $State.components.comfy = [ordered]@{ pid = [int]$started.Id; root_pid = [int]$started.Id; root_identity = $identity; tree_identities = $treeIdentities; launcher_pid = [int]$started.Id; launcher_marker = $launcherMarker; launcher_variant = $launcherVariant; launcher_executable = [IO.Path]::GetFullPath($launcherExecutable); owned = $true; status = 'failed'; failure_code = 'identity_failed'; marker = $root; executable = [IO.Path]::GetFullPath($launcherExecutable); root = $root; browser_suppressed = $true }
                    Save-State $State
                }
            } else {
                # Retain the unverified launch PID instead of silently losing
                # the only handle to a process that raced the first WMI read.
                $State.components.comfy = [ordered]@{ pid = [int]$started.Id; root_pid = [int]$started.Id; root_identity = $null; tree_identities = @(); launcher_pid = [int]$started.Id; launcher_marker = $launcherMarker; launcher_variant = $launcherVariant; launcher_executable = [IO.Path]::GetFullPath($launcherExecutable); owned = $true; status = 'failed'; failure_code = 'identity_failed'; marker = $root; executable = [IO.Path]::GetFullPath($launcherExecutable); root = $root; browser_suppressed = $true }
                Save-State $State
            }
            throw
        }
        if ($identity) {
            try { Stop-ProcessTreeForCancellation ([int]$started.Id) $identity } catch {
                # Preserve an ownership record when cleanup itself fails so a
                # later stop.bat can retry without guessing from port 8188.
                $State.components.comfy = [ordered]@{ pid = [int]$started.Id; root_pid = [int]$started.Id; root_identity = $identity; tree_identities = $treeIdentities; launcher_pid = [int]$started.Id; launcher_marker = $launcherMarker; launcher_variant = $launcherVariant; launcher_executable = [IO.Path]::GetFullPath($launcherExecutable); owned = $true; status = 'failed'; failure_code = 'identity_failed'; marker = $root; executable = [IO.Path]::GetFullPath($launcherExecutable); root = $root; browser_suppressed = $true }
                Save-State $State
                Write-Warning 'ComfyUI startup cleanup could not finish; ownership was retained for stop.bat and Studio startup will continue'
                return
            }
        }
        $State.components.comfy = [ordered]@{ pid = [int]$started.Id; root_pid = [int]$started.Id; root_identity = $null; tree_identities = @(); launcher_pid = [int]$started.Id; launcher_marker = $launcherMarker; launcher_variant = $launcherVariant; launcher_executable = [IO.Path]::GetFullPath($launcherExecutable); owned = $true; status = 'failed'; failure_code = 'identity_failed'; marker = $root; executable = [IO.Path]::GetFullPath($launcherExecutable); root = $root; browser_suppressed = $true }
        Save-State $State
        Write-Warning 'ComfyUI launcher identity could not be recorded; retaining its launch PID for stop.bat and continuing Studio startup'
        return
    }
}

function Test-IibConfiguredEnabled($Config) {
    $value = Get-RuntimeProperty $Config 'iib_enabled' $false
    if ($value -eq $true) { return $true }
    return ([string]$value).Trim().ToLowerInvariant() -in @('1', 'true', 'yes', 'on', 'enabled')
}

function Get-IibExistingExtraPaths($Config) {
    $paths = New-Object System.Collections.Generic.List[string]
    foreach ($candidate in @(Get-RuntimeProperty $Config 'iib_extra_paths' @())) {
        if ([string]::IsNullOrWhiteSpace([string]$candidate)) { continue }
        try { $full = [IO.Path]::GetFullPath([string]$candidate) } catch { continue }
        if (Test-Path -LiteralPath $full -PathType Container) { $paths.Add($full) }
    }
    return $paths.ToArray()
}

function Ensure-Iib($Config, $State) {
    $components = Get-RuntimeProperty $State 'components' $null
    $current = Get-RuntimeProperty $components 'iib' $null
    if ($current -and [bool](Get-RuntimeProperty $current 'owned' $false) -and (Get-ManagedProcess $current)) { return }

    if (-not (Test-IibConfiguredEnabled $Config)) {
        Set-RuntimeProperty $components 'iib' ([pscustomobject]@{ owned = $false; status = 'disabled'; failure_code = 'disabled'; marker = 'app.py' })
        Save-State $State
        return
    }

    $hostValue = [string](Get-RuntimeProperty $Config 'iib_host' '127.0.0.1')
    $baseValue = [string](Get-RuntimeProperty $Config 'iib_base' '/iib')
    $portValue = 0
    try { $portValue = [int](Get-RuntimeProperty $Config 'iib_port' 7860) } catch { $portValue = 0 }
    if ($hostValue -ne '127.0.0.1' -or $portValue -lt 1 -or $portValue -gt 65535 -or
        $baseValue -notmatch '^/[A-Za-z0-9][A-Za-z0-9/_-]{0,127}$' -or $baseValue.Contains('..') -or $baseValue.Contains('//')) {
        Set-RuntimeProperty $components 'iib' ([pscustomobject]@{ owned = $false; status = 'unavailable'; failure_code = 'invalid_config'; marker = 'app.py' })
        Save-State $State
        return
    }

    $rootValue = [string](Get-RuntimeProperty $Config 'iib_root' $IibDefaultRoot)
    try { $root = [IO.Path]::GetFullPath($rootValue) } catch { $root = '' }
    $python = if ($root) { Join-Path $root '.venv\Scripts\python.exe' } else { '' }
    $app = if ($root) { Join-Path $root 'app.py' } else { '' }
    if (-not $root -or -not (Test-Path -LiteralPath $root -PathType Container) -or
        -not (Test-Path -LiteralPath $python -PathType Leaf) -or -not (Test-Path -LiteralPath $app -PathType Leaf)) {
        Set-RuntimeProperty $components 'iib' ([pscustomobject]@{ owned = $false; status = 'unavailable'; failure_code = 'runtime_missing'; marker = 'app.py' })
        Save-State $State
        return
    }
    if (Test-Listening $portValue $hostValue) {
        Set-RuntimeProperty $components 'iib' ([pscustomobject]@{ owned = $false; status = 'unavailable'; failure_code = 'port_in_use'; marker = 'app.py' })
        Save-State $State
        return
    }

    $arguments = @('app.py', '--host', $hostValue, '--port', [string]$portValue, '--base', $baseValue, '--export_fe_fn')
    $extraPaths = @(Get-IibExistingExtraPaths $Config)
    if ($extraPaths.Count -gt 0) {
        $arguments += '--extra_paths'
        $arguments += $extraPaths
    }
    $environment = @{
        IIB_SECRET_KEY = [string](Get-RuntimeProperty $Config 'iib_secret_key' '')
        IIB_ACCESS_CONTROL_PERMISSION = 'read-write'
        OPENAI_BASE_URL = ''
        AI_MODEL = ''
        EMBEDDING_MODEL = ''
        TWELVELABS_API_KEY = ''
        TWELVE_LABS_API_KEY = ''
    }
    if ([string]::IsNullOrWhiteSpace($environment.IIB_SECRET_KEY)) {
        Set-RuntimeProperty $components 'iib' ([pscustomobject]@{ owned = $false; status = 'unavailable'; failure_code = 'secret_missing'; marker = 'app.py' })
        Save-State $State
        return
    }

    $started = $null
    try {
        $started = Start-Managed 'iib' $python $arguments $environment 'app.py' $root -VisibleConsole:(-not $NonInteractive)
        Set-RuntimeProperty $components 'iib' $started
        Save-State $State
        $deadline = [DateTime]::UtcNow.AddSeconds(30)
        $ready = $false
        while ([DateTime]::UtcNow -lt $deadline) {
            Assert-StartNotCanceled
            try {
                $response = Invoke-WebRequest -Uri "http://${hostValue}:${portValue}${baseValue}" -UseBasicParsing -TimeoutSec 2
                if ($response.StatusCode -eq 200) { $ready = $true; break }
            } catch { }
            Start-Sleep -Milliseconds 300
        }
        if (-not $ready) { throw 'IIB readiness timeout' }
        $started.status = 'running'
        Set-RuntimeProperty $components 'iib' $started
        Save-State $State
    } catch {
        if ($started -and [bool](Get-RuntimeProperty $started 'owned' $false)) {
            try { Stop-Component 'iib' $started } catch { }
        }
        Set-RuntimeProperty $components 'iib' ([pscustomobject]@{ owned = $false; status = 'failed'; failure_code = 'start_failed'; marker = 'app.py' })
        Save-State $State
        Write-Warning 'IIB companion failed to start; Generation Studio will continue without the optional browser'
    }
}

function Ensure-Api($Config, [string]$PythonPath, $State, [switch]$ExistingApiOnly) {
    $current = $State.components.api
    if ($current -and (Get-ManagedProcess $current)) { return }
    if (Test-Listening ([int]$Config.api_port) ([string]$Config.api_host)) { throw "API port $($Config.api_port) is occupied by another process" }
    # The public API is the sole caller allowed to receive the complete
    # AoiTalk delivery map.  Canonical semantic validation remains in Python;
    # worker delivery below remains provider-only.
    $env = Get-ChildEnvironment $Config $true $true
    $env['GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS'] = (Get-WorkerPollSettings $Config).max_poll_seconds
    # Existing-database recovery retains the configured authentication
    # environment but disables only the API startup provisioning hook.  The
    # normal production path remains explicitly enabled for backwards
    # compatible startup behavior.
    $env['GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP'] = if ($ExistingApiOnly) { 'false' } else { 'true' }
    if ($ExistingApiOnly) {
        # Recovery must never let a caller's inherited DSN redirect the API
        # to another database.  The protected runtime config is the only DSN
        # authority for this action.
        $env['GENERATION_STUDIO_DATABASE_URL'] = Get-DatabaseUrl $Config -ConfigOnly
    }
    $iibComponent = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'iib' $null
    $iibReady = $iibComponent -and [bool](Get-RuntimeProperty $iibComponent 'owned' $false) -and [string](Get-RuntimeProperty $iibComponent 'status' '') -eq 'running' -and $null -ne (Get-ManagedProcess $iibComponent)
    $env['GENERATION_STUDIO_IIB_ENABLED'] = if ($iibReady) { 'true' } else { 'false' }
    $env['GENERATION_STUDIO_IIB_HOST'] = [string](Get-RuntimeProperty $Config 'iib_host' '127.0.0.1')
    $env['GENERATION_STUDIO_IIB_PORT'] = [string](Get-RuntimeProperty $Config 'iib_port' 7860)
    $env['GENERATION_STUDIO_IIB_BASE'] = [string](Get-RuntimeProperty $Config 'iib_base' '/iib')
    $env['GENERATION_STUDIO_IIB_SECRET_KEY'] = if ($iibReady) { [string](Get-RuntimeProperty $Config 'iib_secret_key' '') } else { '' }
    $State.components.api = Start-Managed 'api' $PythonPath @('-m', 'apps.api.launcher', '--host', [string]$Config.api_host, '--port', [string]$Config.api_port) $env 'apps.api.launcher'
    $State.components.api.marker = 'apps.api.launcher'
    Save-State $State
    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    while ([DateTime]::UtcNow -lt $deadline) {
        Assert-StartNotCanceled
        try {
            $health = Invoke-WebRequest -Uri "http://$($Config.api_host):$($Config.api_port)/api/v1/health" -UseBasicParsing -TimeoutSec 3
            if ($health.StatusCode -eq 200) {
                $State.components.api.status = 'running'
                Save-State $State
                return
            }
        } catch { }
        Start-Sleep -Milliseconds 300
    }
    $State.components.api.status = 'failed'
    $State.components.api.failure_code = 'health_timeout'
    Save-State $State
    throw 'Generation Studio API did not become healthy; inspect runtime/generation-studio/logs/api.stderr.log'
}

function Ensure-LocalApi($Config, [string]$PythonPath, $State) {
    if (-not (Get-LocalDirectEnabled $Config)) { throw 'local direct API is disabled by default; enable it explicitly before local-start' }
    $current = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'local_api' $null
    if ($current -and (Get-ManagedProcess $current)) { return }
    $port = Get-LocalApiPort $Config
    if (Test-Listening $port '127.0.0.1') { throw "local API port $port is occupied by another process" }
    # local-start is intentionally independent from Start-All: it does not
    # invoke PostgreSQL startup, migrations, bootstrap provisioning, worker,
    # ComfyUI, GPU, or Caddy.  The existing database listener and schema are
    # prerequisites owned by the normal runtime.
    if (-not (Test-Listening ([int]$Config.database.port) '127.0.0.1')) {
        throw 'local direct API requires the existing PostgreSQL listener'
    }
    $environment = Get-LocalApiEnvironment $Config
    $arguments = Get-LocalApiArguments $Config
    $started = Start-Managed 'local_api' $PythonPath $arguments $environment 'apps.api.local_main' $RepoRoot -IsolatedEnvironment
    Set-RuntimeProperty $started 'marker' 'apps.api.local_main'
    Set-RuntimeProperty $State.components 'local_api' $started
    Save-State $State
    try {
        Wait-Listening $port 45 '127.0.0.1' -CancelOnStopRequest
    } catch {
        try { Stop-Component 'local_api' $started } catch { }
        Set-RuntimeProperty $started 'status' 'failed'
        Set-RuntimeProperty $started 'failure_code' 'listener_timeout'
        Save-State $State
        throw
    }
    Set-RuntimeProperty (Get-RuntimeProperty $State.components 'local_api' $null) 'status' 'running'
    Save-State $State
}

function Ensure-Worker($Config, [string]$PythonPath, $State) {
    $current = $State.components.worker
    if ($current -and (Get-ManagedProcess $current)) { return }
    $env = Get-ChildEnvironment $Config $true
    $workerPollSettings = Get-WorkerPollSettings $Config
    $env['GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS'] = $workerPollSettings.max_poll_seconds
    $env['GENERATION_STUDIO_WORKER_MAX_POLL_ATTEMPTS'] = $workerPollSettings.max_poll_attempts
    $exportRoot = [string](Get-RuntimeProperty $Config 'generated_export_root' $GeneratedExportDefaultRoot)
    try { $exportRoot = [IO.Path]::GetFullPath($exportRoot) } catch { $exportRoot = '' }
    $env['GENERATION_STUDIO_GENERATED_EXPORT_ROOT'] = $exportRoot
    $backupEnabledValue = Get-RuntimeProperty $Config 'hf_asset_backup_enabled' $false
    $backupEnabled = ($backupEnabledValue -eq $true) -or (([string]$backupEnabledValue).Trim().ToLowerInvariant() -in @('1', 'true', 'yes', 'on', 'enabled'))
    $publicationValue = Get-RuntimeProperty $Config 'hf_media_publication_enabled' $false
    $publicationEnabled = ($publicationValue -eq $true) -or (([string]$publicationValue).Trim().ToLowerInvariant() -in @('1', 'true', 'yes', 'on', 'enabled'))
    if ($publicationEnabled) { $backupEnabled = $true }
    $backupOrchestratorRoot = [string](Get-RuntimeProperty $Config 'hf_asset_backup_orchestrator_root' $BackupOrchestratorDefaultRoot)
    $backupOrchestratorPython = [string](Get-RuntimeProperty $Config 'hf_asset_backup_orchestrator_python' (Join-Path $BackupOrchestratorDefaultRoot 'venv\Scripts\python.exe'))
    $backupOrchestratorEntrypoint = [string](Get-RuntimeProperty $Config 'hf_asset_backup_orchestrator_entrypoint' (Join-Path $BackupOrchestratorDefaultRoot 'main.py'))
    $backupAdapter = Join-Path $RepoRoot 'scripts\emit-output-backup-event.ps1'
    # Event durability and CLI dispatch are separate capabilities.  A missing
    # venv/python/entrypoint must not suppress a valid durable event; it only
    # disables the optional short-lived dispatcher.  Resolve the config from
    # the configured root so custom BackupOrchestrator installations do not
    # accidentally depend on the default sibling path.
    $backupOrchestratorRootFull = ''
    $backupConfigPath = ''
    try {
        if ([IO.Path]::IsPathRooted($backupOrchestratorRoot)) {
            $backupOrchestratorRootFull = [IO.Path]::GetFullPath($backupOrchestratorRoot)
            $backupConfigPath = Join-Path $backupOrchestratorRootFull '.backup_state\hf_assets.config.json'
        }
    } catch {
        $backupOrchestratorRootFull = ''
        $backupConfigPath = ''
    }
    $backupEventDirDefault = if ($backupOrchestratorRootFull) {
        Join-Path $backupOrchestratorRootFull '.backup_state\hf_asset_events\inbox'
    } else { '' }
    $backupEventDir = [string](Get-RuntimeProperty $Config 'hf_asset_backup_event_dir' $backupEventDirDefault)
    $backupDestination = [string](Get-RuntimeProperty $Config 'hf_asset_backup_destination' 'private-assets')
    if ($publicationEnabled) {
        $backupDestination = [string](Get-RuntimeProperty $Config 'hf_media_publication_destination' 'public-media')
    }
    # 公開指定からprivateバックアップへ暗黙fallbackしない。
    $env['GENERATION_STUDIO_HF_EVENT_PURPOSE'] = if ($publicationEnabled) { 'media-publication' } else { 'backup' }
    $eventReady = $backupEnabled -and
        $backupConfigPath -and
        (Test-Path -LiteralPath $backupConfigPath -PathType Leaf) -and
        (Test-Path -LiteralPath $backupAdapter -PathType Leaf) -and
        [IO.Path]::IsPathRooted($backupEventDir) -and
        $backupDestination -match '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$'
    $dispatchReady = $eventReady -and
        (Test-BackupOrchestratorRuntime $backupOrchestratorRoot $backupOrchestratorPython $backupOrchestratorEntrypoint)
    $env['GENERATION_STUDIO_HF_BACKUP_EVENT_DIR'] = if ($eventReady) { [IO.Path]::GetFullPath($backupEventDir) } else { '' }
    $env['GENERATION_STUDIO_HF_BACKUP_DESTINATION'] = if ($eventReady) { $backupDestination } else { '' }
    $env['GENERATION_STUDIO_HF_BACKUP_ADAPTER'] = if ($eventReady) { $backupAdapter } else { '' }
    $env['GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ROOT'] = if ($dispatchReady) { $backupOrchestratorRootFull } else { '' }
    $env['GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_PYTHON'] = if ($dispatchReady) { [IO.Path]::GetFullPath($backupOrchestratorPython) } else { '' }
    $env['GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ENTRYPOINT'] = if ($dispatchReady) { [IO.Path]::GetFullPath($backupOrchestratorEntrypoint) } else { '' }
    # Run the package module from repo root (not the legacy apps/worker/main.py
    # path, which breaks relative imports); the legacy path is retained here
    # only as an ownership/contract marker.
    $State.components.worker = Start-Managed 'worker' $PythonPath @('-m', 'apps.worker.main') $env 'apps.worker.main'
    $State.components.worker.status = 'running'
    Save-State $State
    Write-Host ("Worker poll limits passed to the owned worker: max_poll_seconds={0}; max_poll_attempts={1}" -f $workerPollSettings.max_poll_seconds, $workerPollSettings.max_poll_attempts)
}

function Get-DirectIdentity($Config, [string]$ConfigName, [string]$Prefix) {
    # The direct execution context reuses the launcher-owned owner identity
    # that auth_bootstrap already provisioned.  It is not a credential.
    $value = ([string](Get-RuntimeProperty $Config $ConfigName '')).Trim()
    if ($value -notmatch "^$([regex]::Escape($Prefix))_[A-Za-z0-9_-]{8,160}$") {
        throw "direct entry requires an existing $ConfigName in the runtime config"
    }
    return $value
}

function Get-DirectApiEnvironment($Config, $State, [switch]$ExistingApiOnly) {
    # Same provider/Comfy/CAS environment as the public API so the direct
    # entry offers the full application.  Credential issuing inputs
    # (bootstrap token, AoiTalk receiver) are never delivered to it.
    $env = Get-ChildEnvironment $Config $true $false
    $env['GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS'] = (Get-WorkerPollSettings $Config).max_poll_seconds
    $env['GENERATION_STUDIO_BOOTSTRAP_TOKEN'] = ''
    $env['GENERATION_STUDIO_PROCESS_ENTRYPOINT'] = 'direct'
    $env['GENERATION_STUDIO_DIRECT_API_PORT'] = [string]$DirectApiPort
    $env['GENERATION_STUDIO_DIRECT_PRINCIPAL_ID'] = Get-DirectIdentity $Config 'principal_id' 'prn'
    $env['GENERATION_STUDIO_DIRECT_WORKSPACE_ID'] = Get-DirectIdentity $Config 'workspace_id' 'wsp'
    $env['GENERATION_STUDIO_DIRECT_PROJECT_ID'] = Get-DirectIdentity $Config 'project_id' 'prj'
    # Startup provisioning belongs to the public API process only.
    $env['GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP'] = 'false'
    if ($ExistingApiOnly) {
        $env['GENERATION_STUDIO_DATABASE_URL'] = Get-DatabaseUrl $Config -ConfigOnly
    }
    $iibComponent = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'iib' $null
    $iibReady = $iibComponent -and [bool](Get-RuntimeProperty $iibComponent 'owned' $false) -and [string](Get-RuntimeProperty $iibComponent 'status' '') -eq 'running' -and $null -ne (Get-ManagedProcess $iibComponent)
    $env['GENERATION_STUDIO_IIB_ENABLED'] = if ($iibReady) { 'true' } else { 'false' }
    $env['GENERATION_STUDIO_IIB_HOST'] = [string](Get-RuntimeProperty $Config 'iib_host' '127.0.0.1')
    $env['GENERATION_STUDIO_IIB_PORT'] = [string](Get-RuntimeProperty $Config 'iib_port' 7860)
    $env['GENERATION_STUDIO_IIB_BASE'] = [string](Get-RuntimeProperty $Config 'iib_base' '/iib')
    $env['GENERATION_STUDIO_IIB_SECRET_KEY'] = if ($iibReady) { [string](Get-RuntimeProperty $Config 'iib_secret_key' '') } else { '' }
    return $env
}

function Ensure-DirectApi($Config, [string]$PythonPath, $State, [switch]$ExistingApiOnly) {
    $components = Get-RuntimeProperty $State 'components' $null
    $current = Get-RuntimeProperty $components 'direct_api' $null
    if ($current -and (Get-ManagedProcess $current)) { return }
    if (Test-Listening $DirectApiPort $DirectApiHost) { throw "direct API port $DirectApiPort is occupied by another process" }
    $env = Get-DirectApiEnvironment $Config $State -ExistingApiOnly:$ExistingApiOnly
    $started = Start-Managed 'direct_api' $PythonPath @('-m', 'uvicorn', 'apps.api.direct_main:app', '--host', $DirectApiHost, '--port', [string]$DirectApiPort) $env 'apps.api.direct_main'
    Set-RuntimeProperty $started 'marker' 'apps.api.direct_main'
    Set-RuntimeProperty $components 'direct_api' $started
    Save-State $State
    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    while ([DateTime]::UtcNow -lt $deadline) {
        Assert-StartNotCanceled
        try {
            $health = Invoke-WebRequest -Uri "http://$($DirectApiHost):$DirectApiPort/api/v1/health" -UseBasicParsing -TimeoutSec 3
            if ($health.StatusCode -eq 200) {
                Set-RuntimeProperty $started 'status' 'running'
                Save-State $State
                return
            }
        } catch { }
        Start-Sleep -Milliseconds 300
    }
    Set-RuntimeProperty $started 'status' 'failed'
    Set-RuntimeProperty $started 'failure_code' 'health_timeout'
    Save-State $State
    throw 'Generation Studio direct API did not become healthy; inspect runtime/generation-studio/logs/direct_api.stderr.log'
}

function Get-DirectEntryUrl($Config) {
    return "https://$($Config.site_host):$DirectSitePort/"
}

function Ensure-Caddy($Config, [string]$CaddyPath, [string]$Dist, $State) {
    $current = $State.components.caddy
    if ($current -and (Get-ManagedProcess $current)) { return }
    if (Test-Listening ([int]$Config.caddy_port) ([string]$Config.caddy_host)) { throw "Caddy port $($Config.caddy_port) is occupied by another process" }
    $iibComponent = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'iib' $null
    $iibReady = $iibComponent -and [bool](Get-RuntimeProperty $iibComponent 'owned' $false) -and [string](Get-RuntimeProperty $iibComponent 'status' '') -eq 'running' -and $null -ne (Get-ManagedProcess $iibComponent)
    $env = @{
        GENERATION_STUDIO_WEB_DIST = $Dist
        GENERATION_STUDIO_ACCESS_LOG = (Join-Path $LogRoot 'caddy-access.log')
        GENERATION_STUDIO_SITE_HOST = [string]$Config.site_host
        GENERATION_STUDIO_IIB_UPSTREAM = if ($iibReady) { "$([string](Get-RuntimeProperty $Config 'iib_host' '127.0.0.1')):$([int](Get-RuntimeProperty $Config 'iib_port' 7860))" } else { '127.0.0.1:1' }
    }
    $configPath = Join-Path $RepoRoot 'infra/caddy/Caddyfile'
    $State.components.caddy = Start-Managed 'caddy' $CaddyPath @('run', '--config', (Quote-ProcessArgument $configPath), '--adapter', 'caddyfile') $env 'infra/caddy/Caddyfile'
    Save-State $State
    try {
        Wait-Listening ([int]$Config.caddy_port) 30 '127.0.0.1' -CancelOnStopRequest
        Wait-Listening $DirectSitePort 30 '127.0.0.1' -CancelOnStopRequest
    } catch {
        $State.components.caddy.status = 'failed'
        $State.components.caddy.failure_code = 'listener_timeout'
        Save-State $State
        throw
    }
    $State.components.caddy.status = 'running'
    Save-State $State
}

function Save-State($State) { Write-JsonAtomic $StatePath $State }

function Test-StopRequested {
    return Test-Path -LiteralPath $StopRequestPath -PathType Leaf
}

function Assert-StartNotCanceled {
    if (Test-StopRequested) { throw 'startup was canceled by stop.bat' }
}

function Request-Stop {
    Ensure-Directories
    Set-Content -LiteralPath $StopRequestPath -Value ([DateTime]::UtcNow.ToString('o')) -Encoding ASCII -NoNewline
}

function New-State($Config) {
    # ``launcher_mode`` and ``control`` are deliberately separate from the
    # owned service records.  A normal start process is short lived; the
    # visible ``supervise`` process is the durable operator control surface.
    # Only process identities and stable markers are persisted here--never
    # credentials, tokens, or arbitrary caller text.
    return [ordered]@{
        schema_version = '1'
        launcher_id = [string]$Config.launcher_id
        launcher_mode = 'starting'
        started_at = [DateTime]::UtcNow.ToString('o')
        control = $null
        components = [ordered]@{ postgres = $null; comfy = $null; iib = $null; api = $null; direct_api = $null; local_api = $null; worker = $null; caddy = $null }
        ports = [ordered]@{ postgres = [int]$Config.database.port; comfy = [int]$Config.comfy_port; iib = [int](Get-RuntimeProperty $Config 'iib_port' 7860); api = [int]$Config.api_port; direct_api = $DirectApiPort; local_api = [int](Get-RuntimeProperty $Config 'local_api_port' 18073); caddy = [int]$Config.caddy_port }
    }
}

function Get-ControlProcess($Control) {
    # Reuse is allowed only for a live process whose persisted creation,
    # executable, command-line marker, and startup identity still match.  The
    # parent start process exits immediately, so parent_pid is intentionally
    # ignored after launch (the control child is normally reparented).
    if ($null -eq $Control) { return $null }
    $identity = Get-RuntimeProperty $Control 'root_identity' $null
    $rootPid = [int](Get-RuntimeProperty $Control 'root_pid' (Get-RuntimeProperty $Control 'pid' 0))
    if ($rootPid -le 0 -or $null -eq $identity) { return $null }
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue
    if ($null -eq $process) { return $null }
    if (-not (Test-ProcessIdentityAfterReparent $process $identity)) { return $null }
    $marker = [string](Get-RuntimeProperty $Control 'marker' '')
    $line = ([string]$process.CommandLine).Replace('/', '\')
    if ([string]::IsNullOrWhiteSpace($line) -or ($marker -and $line.IndexOf($marker.Replace('/', '\'), [StringComparison]::OrdinalIgnoreCase) -lt 0)) { return $null }
    # The process image is pinned by root_identity. The launcher path recorded
    # on the control record can be a WindowsApps alias of that same pwsh.
    $identityExecutable = [string](Get-RuntimeProperty $identity 'executable' '')
    if ([string]::IsNullOrWhiteSpace($identityExecutable)) {
        $expectedExecutable = [string](Get-RuntimeProperty $Control 'executable' '')
        if ($expectedExecutable -and $process.ExecutablePath) {
            try {
                if ([IO.Path]::GetFullPath([string]$process.ExecutablePath) -ne [IO.Path]::GetFullPath($expectedExecutable)) { return $null }
            } catch { return $null }
        }
    }
    return $process
}

function Stop-ControlProcess($Control) {
    if ($null -eq $Control -or -not [bool](Get-RuntimeProperty $Control 'owned' $false)) { return }
    $identity = Get-RuntimeProperty $Control 'root_identity' $null
    $rootPid = [int](Get-RuntimeProperty $Control 'root_pid' (Get-RuntimeProperty $Control 'pid' 0))
    if ($rootPid -le 0 -or $null -eq $identity) { throw 'owned control process has no startup root identity' }
    $current = Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue
    if ($null -eq $current) { return }
    # Validate the exact control command before allowing a stop.  A reused PID
    # or a process whose command line changed is external and must remain
    # untouched; retaining runtime state makes the failed stop retryable.
    if (-not (Test-ProcessIdentityAfterReparent $current $identity)) { throw 'owned control process identity changed before stop' }
    $marker = [string](Get-RuntimeProperty $Control 'marker' '')
    $line = ([string]$current.CommandLine).Replace('/', '\')
    if ([string]::IsNullOrWhiteSpace($line) -or ($marker -and $line.IndexOf($marker.Replace('/', '\'), [StringComparison]::OrdinalIgnoreCase) -lt 0)) { throw 'owned control process command identity changed before stop' }
    # root_identity.executable is the observed image. control.executable may be
    # only the alias used to launch it, so it must not veto a matching image.
    $identityExecutable = [string](Get-RuntimeProperty $identity 'executable' '')
    if ([string]::IsNullOrWhiteSpace($identityExecutable)) {
        $expectedExecutable = [string](Get-RuntimeProperty $Control 'executable' '')
        if ($expectedExecutable -and $current.ExecutablePath -and ([IO.Path]::GetFullPath([string]$current.ExecutablePath) -ne [IO.Path]::GetFullPath($expectedExecutable))) { throw 'owned control process executable identity changed before stop' }
    }

    # The parent launcher has already exited, so adjust only the transient
    # parent_pid field for the root identity used by the tree stopper.  PID,
    # creation time, executable, and command line remain exact.
    $validatedRoot = [ordered]@{}
    foreach ($name in @('pid', 'parent_pid', 'creation_date', 'executable', 'command_line')) {
        $validatedRoot[$name] = Get-RuntimeProperty $identity $name $null
    }
    $validatedRoot.parent_pid = [int]$current.ParentProcessId
    Stop-OwnedProcessTree $rootPid ([pscustomobject]$validatedRoot) $Control -AllowAnyDescendant -TimeoutSeconds 20
}

function Start-ControlProcess($Config, $State, [switch]$StartupFailure) {
    if ($NonInteractive) {
        # ``-NonInteractive`` is the only bounded mode.  It never creates a
        # control terminal, but the mode remains explicit in runtime state.
        if ($null -ne $State) {
            Set-RuntimeProperty $State 'launcher_mode' 'noninteractive'
            Save-State $State
        }
        return $null
    }
    if ($null -eq $State) { $State = Load-State }
    $existing = if ($null -ne $State) { Get-RuntimeProperty $State 'control' $null } else { $null }
    if ($null -ne (Get-ControlProcess $existing)) {
        # A double run reuses the same live operator surface.  Do not spawn a
        # second terminal or mutate the service process trees.
        $mode = if ([Console]::IsInputRedirected) { 'redirected' } else { 'interactive' }
        Set-RuntimeProperty $State 'launcher_mode' $mode
        Save-State $State
        return $existing
    }
    if ($null -ne $State) {
        # Stale control records are discarded without touching the PID that
        # may now belong to an unrelated process.  Only the control child is
        # regenerated below; owned services are left intact.
        Set-RuntimeProperty $State 'control' $null
        Set-RuntimeProperty $State 'launcher_mode' 'starting'
        Save-State $State
    }

    $shell = Get-CommandPath @('pwsh.exe', 'powershell.exe')
    if (-not $shell) { throw 'PowerShell executable was not found for the visible control process' }
    $scriptPath = [IO.Path]::GetFullPath($PSCommandPath)
    $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $scriptPath, '-Action', 'supervise')
    if ($StartupFailure) { $arguments += '-StartupFailed' }
    # Do not redirect standard streams or attach this child to the parent.  A normal
    # Start-Process window gives the control child its own visible console and
    # independent stdin even after this short-lived parent exits.
    # The control child does not need provider credentials.  Mask the known
    # secret-bearing environment names during this Start-Process call so a
    # developer shell token cannot be inherited by the visible terminal.
    $controlEnvironment = Get-SanitizedChildEnvironment @{
        GENERATION_STUDIO_DATABASE_URL = ''
        GENERATION_STUDIO_BOOTSTRAP_TOKEN = ''
        GENERATION_STUDIO_TOKEN_PEPPER = ''
    }
    $savedControlEnvironment = @{}
    try {
        foreach ($key in $controlEnvironment.Keys) {
            $savedControlEnvironment[$key] = [Environment]::GetEnvironmentVariable($key)
            [Environment]::SetEnvironmentVariable($key, [string]$controlEnvironment[$key])
        }
        $process = Start-Process -FilePath $shell -ArgumentList (Join-ProcessArguments $arguments) -WorkingDirectory $RepoRoot -WindowStyle Normal -PassThru
    } finally {
        foreach ($key in $controlEnvironment.Keys) { [Environment]::SetEnvironmentVariable($key, $savedControlEnvironment[$key]) }
    }
    $identity = $null
    $observed = $null
    for ($attempt = 0; $attempt -lt 30 -and $null -eq $identity; $attempt += 1) {
        Start-Sleep -Milliseconds 100
        $observed = Get-CimInstance Win32_Process -Filter "ProcessId=$($process.Id)" -ErrorAction SilentlyContinue
        if ($null -eq $observed) { continue }
        $line = ([string]$observed.CommandLine).Replace('/', '\')
        if ($line -and $line.IndexOf('-Action supervise', [StringComparison]::OrdinalIgnoreCase) -ge 0) { $identity = Get-ProcessIdentity $observed }
    }
    if ($null -eq $identity) { throw 'visible control process identity could not be observed after launch' }
    if ($null -eq $State -and $null -ne $Config) { $State = New-State $Config }
    if ($null -eq $State) {
        # Configuration can be missing during an early startup failure.  Keep
        # the visible child alive with its sanitized failure surface even
        # though there is no safe runtime state in which to persist identity.
        return $null
    }
    $control = [ordered]@{
        pid = [int]$process.Id
        root_pid = [int]$process.Id
        root_identity = $identity
        tree_identities = @(Get-ProcessTreeIdentities ([int]$process.Id))
        owned = $true
        status = 'running'
        mode = 'supervise'
        marker = '-Action supervise'
        executable = [IO.Path]::GetFullPath($shell)
    }
    Set-RuntimeProperty $State 'control' $control
    $mode = if ([Console]::IsInputRedirected) { 'redirected' } else { 'interactive' }
    Set-RuntimeProperty $State 'launcher_mode' $mode
    Save-State $State
    return $control
}

function Start-ControlWatchdog([int]$WatchedPid) {
    if ($WatchedPid -le 0) { throw 'control watchdog requires a valid supervisor PID' }
    $shell = Get-CommandPath @('pwsh.exe', 'powershell.exe')
    if (-not $shell) { throw 'PowerShell executable was not found for the control watchdog' }
    $scriptPath = [IO.Path]::GetFullPath($PSCommandPath)
    $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $scriptPath, '-Action', 'watch-control', '-ControlPid', [string]$WatchedPid)
    return Start-Process -FilePath $shell -ArgumentList (Join-ProcessArguments $arguments) -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
}

function Watch-Control([int]$WatchedPid) {
    if ($WatchedPid -le 0) { throw 'control watchdog requires a valid supervisor PID' }

    while ($true) {
        $state = Load-State
        if ($null -eq $state) { return }
        $control = Get-RuntimeProperty $state 'control' $null
        $recordedPid = [int](Get-RuntimeProperty $control 'root_pid' (Get-RuntimeProperty $control 'pid' 0))
        $mode = [string](Get-RuntimeProperty $state 'launcher_mode' '')

        # Q intentionally detaches the operator console. A newer supervisor
        # also supersedes this watchdog, so neither case may stop services.
        if ($null -eq $control -or $mode -eq 'detached' -or $recordedPid -ne $WatchedPid) { return }
        if ($null -eq (Get-ControlProcess $control)) { break }
        Start-Sleep -Milliseconds 300
    }

    # The recorded supervisor vanished without taking the intentional Q/S
    # paths. Acquire the operation lock before publishing cancellation: Q can
    # still be committing ``launcher_mode = detached`` after this observation.
    # Reuse the normal ownership-validated stop path rather than killing by
    # process name or port. Stop-All publishes stop.request only after this
    # final state check proves that the exit was not an intentional detach.
    $watchLock = $null
    try {
        $watchLock = Acquire-Lock -WaitSeconds 180
        $latest = Load-State
        if ($null -eq $latest) { return }
        $control = Get-RuntimeProperty $latest 'control' $null
        $recordedPid = [int](Get-RuntimeProperty $control 'root_pid' (Get-RuntimeProperty $control 'pid' 0))
        $mode = [string](Get-RuntimeProperty $latest 'launcher_mode' '')
        if ($null -eq $control -or $mode -eq 'detached' -or $recordedPid -ne $WatchedPid) { return }
        if ($null -ne (Get-ControlProcess $control)) { return }
        Stop-All
    } finally {
        if ($null -ne $watchLock) { $watchLock.Dispose() }
    }
}

function Load-State {
    if (-not (Test-Path -LiteralPath $StatePath -PathType Leaf)) { return $null }
    try { return Get-Content -LiteralPath $StatePath -Raw -Encoding UTF8 | ConvertFrom-Json } catch { return $null }
}

function Get-RuntimeProperty($Object, [string]$Name, $Default = $null) {
    if ($Object -is [Collections.IDictionary] -and $Object.Contains($Name)) {
        return $Object[$Name]
    }
    if ($null -ne $Object -and $Object.PSObject.Properties.Name -contains $Name) {
        return $Object.$Name
    }
    return $Default
}

function Set-RuntimeProperty($Object, [string]$Name, $Value) {
    if ($null -eq $Object) { return }
    if ($Object -is [Collections.IDictionary]) {
        $Object[$Name] = $Value
        return
    }
    if ($Object.PSObject.Properties.Name -contains $Name) {
        $Object.$Name = $Value
    } else {
        Add-Member -InputObject $Object -MemberType NoteProperty -Name $Name -Value $Value -Force | Out-Null
    }
}

function Get-SafeControlHost($Config) {
    $siteHost = [string](Get-RuntimeProperty $Config 'site_host' '')
    if ($siteHost -match '^[A-Za-z0-9][A-Za-z0-9.-]*$') { return $siteHost }
    return '<configured-host>'
}

function Get-ControlComponentStatus([string]$Name, $Component, $Config) {
    # The control surface intentionally emits a small, human-readable status
    # model.  It never serializes runtime state, command lines, opaque IDs,
    # credentials, or absolute paths.  Ownership is shown separately from
    # lifecycle status so an external listener can be distinguished from a
    # launcher-owned service without suggesting that it is safe to stop.
    $ownership = 'unavailable'
    $status = 'unavailable'
    $reason = 'not configured'
    $probe = $null
    $owned = [bool](Get-RuntimeProperty $Component 'owned' $false)
    $recordedStatus = [string](Get-RuntimeProperty $Component 'status' '')
    $failureCode = [string](Get-RuntimeProperty $Component 'failure_code' '')

    if ($Name -eq 'postgres') {
        $listening = $false
        if ($null -ne $Config) {
            try { $listening = Test-Listening ([int]$Config.database.port) '127.0.0.1' } catch { $listening = $false }
        }
        if ($listening) {
            if ($owned) {
                $ownership = 'owned'; $status = 'running'; $reason = 'dedicated PostgreSQL is ready'
            } else {
                $ownership = 'external'; $status = 'external'; $reason = 'an existing PostgreSQL listener is in use; it is not managed here'
            }
        } elseif ($owned) {
            $ownership = 'owned'; $status = 'failed'; $reason = 'owned PostgreSQL is not listening'
        } else {
            $status = if ($recordedStatus -in @('starting', 'failed')) { $recordedStatus } else { 'unavailable' }
            $reason = if ($status -eq 'failed') { 'dedicated PostgreSQL did not become ready' } else { 'dedicated PostgreSQL is unavailable' }
        }
        return [pscustomobject]@{ name = $Name; status = $status; ownership = $ownership; reason = $reason; probe = $probe }
    }


    if ($Name -eq 'iib') {
        if ($owned) {
            $ownership = 'owned'
            $process = $null
            try { $process = Get-ManagedProcess $Component } catch { $process = $null }
            if ($null -ne $process -and $recordedStatus -eq 'running') {
                $status = 'running'; $reason = 'IIB companion browser is running on loopback'
            } else {
                $status = 'failed'; $reason = 'owned IIB companion is no longer running'
            }
        } elseif ($recordedStatus -eq 'disabled') {
            $status = 'disabled'; $reason = 'IIB companion is disabled'
        } elseif ($recordedStatus -eq 'failed') {
            $status = 'failed'; $reason = 'IIB companion failed to start'
        } else {
            $status = 'unavailable'
            $reason = switch ($failureCode) {
                'runtime_missing' { 'IIB source runtime or virtual environment is unavailable' }
                'port_in_use' { 'IIB loopback port is occupied by an unowned process' }
                'invalid_config' { 'IIB companion configuration is invalid' }
                'secret_missing' { 'IIB companion authentication is not configured' }
                default { 'IIB companion is unavailable' }
            }
        }
        return [pscustomobject]@{ name = $Name; status = $status; ownership = $ownership; reason = $reason; probe = $probe }
    }

    if ($Name -eq 'comfy') {
        # 8188 is an optional TCP-listener diagnostic only.  It must never gate
        # API, worker, or Caddy startup; a slow custom-node/model load remains
        # visible as starting rather than failing the whole Studio launch.
        try { $probe = Test-Listening 8188 '127.0.0.1' } catch { $probe = $false }
        if ($owned) {
            $ownership = 'owned'
            $process = $null
            try { $process = Get-ManagedProcess $Component } catch { $process = $null }
            if ($null -eq $process) {
                $status = 'failed'; $reason = 'owned ComfyUI launcher is no longer running'
            } elseif ($probe) {
                $status = 'running'; $reason = 'ComfyUI TCP listener is listening on 8188 (optional diagnostic)'
            } elseif ($recordedStatus -eq 'failed') {
                $status = 'failed'; $reason = 'ComfyUI failed before the optional 8188 TCP-listener probe'
            } else {
                $status = 'starting'; $reason = 'ComfyUI is still loading; 8188 TCP listener is not a Studio startup gate'
            }
        } elseif ([bool](Get-RuntimeProperty $Component 'external' $false) -or $recordedStatus -eq 'external') {
            $ownership = 'external'; $status = 'external'
            $reason = if ($probe) { 'an external ComfyUI TCP listener is listening on 8188' } else { 'an external process owns TCP 8188; it is not managed here' }
        } elseif ($recordedStatus -eq 'failed') {
            $status = 'failed'
            $reason = switch ($failureCode) {
                'launcher_missing' { 'ComfyUI portable launcher was not found' }
                'root_missing' { 'ComfyUI portable root is unavailable' }
                'start_failed' { 'ComfyUI portable launcher could not be started' }
                'identity_failed' { 'ComfyUI launcher ownership could not be validated' }
                'cmd_missing' { 'cmd.exe was not found to start ComfyUI' }
                default { 'ComfyUI is unavailable; inspect the ComfyUI log' }
            }
        } elseif ($recordedStatus -eq 'unavailable') {
            $status = 'unavailable'
            $reason = switch ($failureCode) {
                'launcher_missing' { 'ComfyUI portable launcher was not found' }
                'root_missing' { 'ComfyUI portable root is unavailable' }
                'cmd_missing' { 'cmd.exe was not found to start ComfyUI' }
                default { 'ComfyUI is unavailable' }
            }
        }
        return [pscustomobject]@{ name = $Name; status = $status; ownership = $ownership; reason = $reason; probe = $probe }
    }

    # API/Caddy have loopback listeners that can be inspected even when a
    # previous launcher never wrote a component record.  Report those as
    # external rather than implying that this supervisor may stop them.
    if ($null -eq $Component -and $null -ne $Config -and $Name -in @('api', 'direct_api', 'local_api', 'caddy')) {
        $port = switch ($Name) {
            'api' { [int]$Config.api_port }
            'direct_api' { $DirectApiPort }
            'local_api' { [int](Get-RuntimeProperty $Config 'local_api_port' 18073) }
            default { [int]$Config.caddy_port }
        }
        $listener = $false
        try { $listener = Test-Listening $port '127.0.0.1' } catch { $listener = $false }
        if ($listener) {
            return [pscustomobject]@{ name = $Name; status = 'external'; ownership = 'external'; reason = "an existing $Name listener is in use; it is not managed here"; probe = $probe }
        }
    }

    if ($owned) {
        $ownership = 'owned'
        $process = $null
        try { $process = Get-ManagedProcess $Component } catch { $process = $null }
        if ($null -eq $process) {
            $status = 'failed'; $reason = "$Name is no longer running"
        } elseif ($recordedStatus -in @('starting', 'failed')) {
            $status = $recordedStatus
            $reason = if ($status -eq 'starting') { "$Name is starting" } else { "$Name reported a startup failure" }
        } else {
            $status = 'running'; $reason = "$Name is running"
        }
    } elseif ([bool](Get-RuntimeProperty $Component 'external' $false) -or $recordedStatus -eq 'external') {
        $ownership = 'external'; $status = 'external'; $reason = "$Name is provided by an external process; it is not managed here"
    } elseif ($recordedStatus -eq 'failed') {
        $status = 'failed'; $reason = "$Name failed to start"
    }
    return [pscustomobject]@{ name = $Name; status = $status; ownership = $ownership; reason = $reason; probe = $probe }
}

function Write-ControlSurface($Config, $State, [string]$FailureReason = '') {
    Write-Output ''
    Write-Output '=== Generation Studio supervisor ==='
    if ($null -ne $Config) {
        # site_host is constrained to a hostname/IP by Get-LanSiteHost and is
        # the only runtime value safe to expose as a public URL.
        $publicUrl = "https://$(Get-SafeControlHost $Config):$([int]$Config.caddy_port)"
        Write-Output ("Studio URL (no sign-in): https://{0}:{1}/" -f (Get-SafeControlHost $Config), $DirectSitePort)
        Write-Output "Public URL (authenticated entry): $publicUrl"
        $localApi = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'local_api' $null
        if ($localApi -and [string](Get-RuntimeProperty $localApi 'status' '') -in @('starting', 'running')) {
            Write-Output ("Local browser URL: https://127.0.0.1:{0}/ (loopback only)" -f (Get-LocalApiPort $Config))
        }
    } else {
        Write-Output 'Public URL: unavailable (runtime configuration is not ready)'
    }
    # Never print an absolute machine-specific runtime path: it may contain a
    # user name or operator-specific detail.  This stable repository-relative
    # label is enough to direct an operator to the ignored runtime logs.
    Write-Output 'Log directory: runtime/generation-studio/logs (Workbench-relative)'
    if (-not [string]::IsNullOrWhiteSpace($FailureReason)) {
        Write-Output "Startup/stop result: $FailureReason"
    }
    Write-Output 'Services:'
    $components = if ($null -ne $State) { Get-RuntimeProperty $State 'components' $null } else { $null }
    foreach ($name in @('postgres', 'api', 'direct_api', 'local_api', 'worker', 'iib', 'caddy', 'comfy')) {
        $component = Get-RuntimeProperty $components $name $null
        $summary = Get-ControlComponentStatus $name $component $Config
        $suffix = ''
        if ($name -eq 'comfy') {
            $probeLabel = if ($summary.probe) { 'listening' } else { 'not-listening' }
            $suffix = "; 8188 TCP listener=$probeLabel"
        }
        Write-Output ("  {0}: {1} ({2}) - {3}{4}" -f $name, $summary.status, $summary.ownership, $summary.reason, $suffix)
    }
    Write-Output 'Stop: press S then Enter to stop owned services safely, or run stop.bat.'
    Write-Output 'External services and processes are never stopped by name or port.'
}

function Invoke-SupervisorStop {
    # Supervisor stop follows exactly the same external stop contract: publish
    # cancellation, acquire the operation lock, validate identities, stop only
    # owned trees, then release the lock before returning to the console.
    Request-Stop
    $stopLock = $null
    try {
        $stopLock = Acquire-Lock -WaitSeconds 180
        Stop-All
    } finally {
        if ($null -ne $stopLock) { $stopLock.Dispose() }
    }
}

function Start-Supervisor($Config, $State, [string]$FailureReason = '') {
    $script:SupervisorExitCode = 0
    if ($NonInteractive) {
        # Explicit ``-NonInteractive`` is the only mode that intentionally
        # suppresses the control console.  Emit one sanitized snapshot for CI
        # or detached callers, then return without Read-Host.
        $snapshot = Load-State
        if ($null -eq $snapshot) { $snapshot = $State }
        Write-ControlSurface $Config $snapshot $FailureReason
        return
    }
    if ([Console]::IsInputRedirected) {
        # The normal start path never reaches this branch: Start-ControlProcess
        # creates a new visible PowerShell console with its own stdin.  Keep a
        # direct ``-Action supervise`` invocation bounded when a host refuses
        # to allocate a console, but do not translate a Read-Host exception to
        # Q or attempt recursive child spawning.
        $snapshot = Load-State
        if ($null -eq $snapshot) { $snapshot = $State }
        Write-ControlSurface $Config $snapshot $FailureReason
        Write-Warning 'operator console stdin is redirected; use stop.bat to stop owned services'
        return
    }
    while ($true) {
        $latestState = Load-State
        if ($null -eq $latestState) { $latestState = $State }
        Write-ControlSurface $Config $latestState $FailureReason
        $command = Read-Host '操作: [S] 停止 / [R] 再表示 / [Q] コンソール終了'
        if ($command -match '^(?i)s(?:top)?$') {
            try {
                Invoke-SupervisorStop
                $script:SupervisorExitCode = 0
                Write-ControlSurface $Config (Load-State) 'owned services stopped'
                return
            } catch {
                $script:SupervisorExitCode = 1
                $FailureReason = 'stop failed; runtime state was retained for a safe stop.bat retry'
                Write-Error 'owned service stop failed; use stop.bat to retry safely'
                continue
            }
        }
        if ($command -match '^(?i)q(?:uit)?$') {
            $detachedState = Load-State
            if ($null -ne $detachedState) {
                # Q is an intentional detach: services continue, but this
                # control process is no longer live and must not be reused as
                # a phantom identity on the next run.
                Set-RuntimeProperty $detachedState 'launcher_mode' 'detached'
                Set-RuntimeProperty $detachedState 'control' $null
                Save-State $detachedState
            }
            Write-Output 'Supervisor console closed; services continue. Run stop.bat to stop owned services.'
            return
        }
        # Any other input (including R or an empty line) simply redraws the
        # sanitized status surface; it never invokes a process/port kill.
        $FailureReason = ''
    }
}

function Acquire-Lock([int]$WaitSeconds = 0) {
    Ensure-Directories
    $deadline = if ($WaitSeconds -gt 0) { [DateTime]::UtcNow.AddSeconds($WaitSeconds) } else { $null }
    while ($true) {
        try { return [IO.File]::Open($LockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None) }
        catch {
            if ($null -eq $deadline -or [DateTime]::UtcNow -ge $deadline) {
                throw 'another Generation Studio launcher operation is already in progress'
            }
            Start-Sleep -Milliseconds 100
        }
    }
}

function Stop-Component($Name, $Component) {
    if ($null -eq $Component -or -not $Component.owned) { return }
    if ($Name -eq 'postgres') {
        $root = Resolve-RuntimePath ([string]$Component.cluster_root) 'PostgreSQL cluster root'
        $pgCtl = Get-CommandPath @('pg_ctl.exe', 'pg_ctl')
        $postmasterPath = Join-Path $root 'postmaster.pid'
        $postmasterPid = Get-PostgresPostmasterPid $postmasterPath
        $expected = if ($Component.PSObject.Properties.Name -contains 'root_identity') { $Component.root_identity } else { $null }
        if ($postmasterPid -gt 0 -and $null -ne $expected) {
            $postmaster = Get-CimInstance Win32_Process -Filter "ProcessId=$postmasterPid" -ErrorAction SilentlyContinue
            if ($null -ne $postmaster -and -not (Test-ProcessIdentity $postmaster $expected)) { throw 'owned PostgreSQL postmaster identity changed before stop' }
        } elseif (Test-Path -LiteralPath $postmasterPath) {
            throw 'owned PostgreSQL state has no verifiable postmaster identity'
        }
        $componentPort = if ($Component.PSObject.Properties.Name -contains 'port' -and $Component.port) { [int]$Component.port } else { 55432 }
        $listenerPresent = Test-Listening $componentPort '127.0.0.1'
        if (-not $pgCtl) {
            if ((Test-Path -LiteralPath $postmasterPath) -or $listenerPresent) { throw 'owned PostgreSQL cannot be stopped because pg_ctl is unavailable' }
            return
        }
        if (-not (Test-Path -LiteralPath $postmasterPath)) {
            if ($listenerPresent) { throw "owned PostgreSQL listener remains on port $componentPort without a verifiable postmaster" }
            return
        }
        Invoke-Checked $pgCtl @('-D', $root, '-m', 'fast', 'stop')
        $deadline = [DateTime]::UtcNow.AddSeconds(30)
        while (((Test-Path -LiteralPath $postmasterPath) -or (Test-Listening $componentPort '127.0.0.1')) -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 200 }
        if ((Test-Path -LiteralPath $postmasterPath) -or (Test-Listening $componentPort '127.0.0.1')) { throw "owned PostgreSQL did not stop within 30s on port $componentPort" }
        return
    }
    $process = Get-ManagedProcess $Component
    $rootIdentity = $null
    if ($Component.PSObject.Properties.Name -contains 'root_identity') { $rootIdentity = $Component.root_identity }
    $rootPid = if ($rootIdentity -and $rootIdentity.pid) { [int]$rootIdentity.pid } elseif ($Component.PSObject.Properties.Name -contains 'root_pid' -and $Component.root_pid) { [int]$Component.root_pid } elseif ($Component.pid) { [int]$Component.pid } else { 0 }
    # Legacy state without a captured startup identity is deliberately
    # untrusted.  Never adopt the identity currently occupying a reused PID.
    if ($rootPid -le 0 -or $null -eq $rootIdentity) {
        $unverified = if ($rootPid -gt 0) { Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue } else { $null }
        if ($null -eq $unverified) { return }
        # Without the identity captured at launch there is no safe way to
        # distinguish a stale/reused PID.  Keep runtime state for a retry
        # rather than returning success and potentially orphaning a child.
        throw "owned $Name process has no startup root identity"
    }
    if ($null -ne $process -and -not (Test-ProcessIdentity $process $rootIdentity)) { throw "owned $Name root identity changed before stop" }

    # Descendants are stopped before the ownership-validated root.  ComfyUI's
    # cmd /c ComfyUI, worker runtimes, and the isolated local API runner own
    # their complete child trees.  Other Studio processes retain their marker
    # filter so a shim cannot broaden ownership.  The helper also verifies
    # identities after each WMI snapshot and tracks children after reparenting.
    # Worker may lazily spawn the server-owned local Qwen/llama.cpp runtime
    # after startup.  Ancestry is still rooted in the identity-validated worker
    # process, but the late child command does not carry apps.worker.main;
    # permit that owned subtree while keeping unrelated process trees out.
    # Previous contract spelling (kept here as a review/search marker):
    # Stop-OwnedProcessTree $rootPid $rootIdentity $Component ($Name -eq 'comfy')
    Stop-OwnedProcessTree $rootPid $rootIdentity $Component (($Name -eq 'comfy') -or ($Name -eq 'worker') -or ($Name -eq 'local_api')) -TimeoutSeconds 20

    # States written by older launcher revisions represented a separate
    # launcher PID.  Clean that legacy process only when its identity was
    # observed now; new states keep it inside the root tree above.
    if ($Name -eq 'comfy' -and ($Component.PSObject.Properties.Name -contains 'launcher_pid')) {
        $launcherPid = [int]$Component.launcher_pid
        if ($launcherPid -gt 0 -and $launcherPid -ne $rootPid) {
            $launcher = Get-CimInstance Win32_Process -Filter "ProcessId=$launcherPid" -ErrorAction SilentlyContinue
            if ($null -ne $launcher) {
                $launcherIdentity = Get-ProcessIdentity $launcher
                $marker = if ($Component.PSObject.Properties.Name -contains 'launcher_marker') { ([string]$Component.launcher_marker).Replace('/', '\') } else { '' }
                $line = ([string]$launcher.CommandLine).Replace('/', '\')
                $exeOk = $true
                if (($Component.PSObject.Properties.Name -contains 'launcher_executable') -and $Component.launcher_executable -and $launcher.ExecutablePath) { $exeOk = ([IO.Path]::GetFullPath([string]$launcher.ExecutablePath) -eq [IO.Path]::GetFullPath([string]$Component.launcher_executable)) }
                if (-not $exeOk -or ($marker -and $line.IndexOf($marker, [StringComparison]::OrdinalIgnoreCase) -lt 0)) { throw 'legacy ComfyUI launcher identity could not be validated' }
                $beforeKill = Get-CimInstance Win32_Process -Filter "ProcessId=$launcherPid" -ErrorAction SilentlyContinue
                if ($null -ne $beforeKill -and -not (Test-ProcessIdentity $beforeKill $launcherIdentity)) { throw 'legacy ComfyUI launcher identity changed before stop' }
                try { Stop-Process -Id $launcherPid -Force -ErrorAction Stop } catch { throw 'legacy ComfyUI launcher did not stop' }
                $deadline = [DateTime]::UtcNow.AddSeconds(10)
                while ([DateTime]::UtcNow -lt $deadline) {
                    $remainingLauncher = Get-CimInstance Win32_Process -Filter "ProcessId=$launcherPid" -ErrorAction SilentlyContinue
                    if ($null -eq $remainingLauncher) { break }
                    if (-not (Test-ProcessIdentity $remainingLauncher $launcherIdentity)) { throw 'legacy ComfyUI launcher identity changed while stopping' }
                    Start-Sleep -Milliseconds 100
                }
                $remainingLauncher = Get-CimInstance Win32_Process -Filter "ProcessId=$launcherPid" -ErrorAction SilentlyContinue
                if ($null -ne $remainingLauncher) { throw 'legacy ComfyUI launcher did not stop' }
            }
        }
    }
}

function Stop-All {
    # Signal a concurrent start before touching any owned process.  The start
    # path checks this marker between components so a stop cannot be followed
    # by a late API/Caddy relaunch after the ComfyUI tree was terminated.
    Request-Stop
    $state = Load-State
    if ($null -eq $state) {
        Remove-Item -LiteralPath $StopRequestPath -Force -ErrorAction SilentlyContinue
        Write-Output 'Generation Studio is not running (no runtime state)'
        return
    }
    $stopFailed = $false
    $components = Get-RuntimeProperty $state 'components' $null
    foreach ($name in @('caddy', 'worker', 'api', 'direct_api', 'local_api', 'iib', 'comfy', 'postgres')) {
        $component = Get-RuntimeProperty $components $name $null
        try { Stop-Component $name $component } catch { $stopFailed = $true; Write-Warning "could not stop owned $name; ownership validation prevented an unsafe termination" }
    }
    $control = Get-RuntimeProperty $state 'control' $null
    # S from inside the visible control process must stop services and then
    # return without killing the process that is currently executing this
    # function.  External stop.bat has a different PID and may stop the owned
    # control tree after service cleanup.  A reused/unverifiable PID is never
    # terminated and keeps state for a safe retry.
    $controlPid = [int](Get-RuntimeProperty $control 'root_pid' (Get-RuntimeProperty $control 'pid' 0))
    $isControlSelf = ($Action -eq 'supervise' -and $controlPid -gt 0 -and $controlPid -eq $PID)
    if ($null -ne $control -and $controlPid -gt 0 -and -not $isControlSelf) {
        try { Stop-ControlProcess $control } catch { $stopFailed = $true; Write-Warning 'could not stop owned control process; identity validation prevented an unsafe termination' }
    }
    if ($stopFailed) {
        Write-Warning 'one or more owned services remain; runtime state was retained so stop.bat can be retried safely'
        throw 'one or more owned services could not be stopped'
    } else {
        Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $StopRequestPath -Force -ErrorAction SilentlyContinue
        Write-Output 'Generation Studio owned services stopped; external services were left untouched'
    }
}

function Assert-BackupWritersStopped($Config, $State) {
    # A DR snapshot is intentionally conservative: no API, worker, ComfyUI,
    # IIB, Caddy or supervisor process may remain live while the database-only
    # backup mode is entered.  This makes the DB->CAS checksum set immutable for
    # the duration of pg_dump and CAS staging, and disables worker orphan GC.
    if ($null -ne $State) {
        $components = Get-RuntimeProperty $State 'components' $null
        foreach ($name in @('api', 'direct_api', 'worker', 'comfy', 'iib', 'caddy')) {
            $component = Get-RuntimeProperty $components $name $null
            if ($component -and (Get-ManagedProcess $component)) {
                throw "backup database mode requires Generation Studio writers to be stopped"
            }
        }
        $control = Get-RuntimeProperty $State 'control' $null
        if ($control -and (Get-ControlProcess $control)) {
            throw "backup database mode requires the Generation Studio supervisor to be stopped"
        }
    }
    if (Test-Listening ([int]$Config.api_port) ([string]$Config.api_host)) {
        throw "backup database mode refuses a live Generation Studio API listener"
    }
    if (Test-Listening $DirectApiPort $DirectApiHost) {
        throw "backup database mode refuses a live Generation Studio direct API listener"
    }
}

function Start-BackupDatabase {
    Ensure-Directories
    if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
        throw 'Generation Studio backup mode requires an existing runtime config'
    }
    $config = Get-Config
    $state = Load-State
    Assert-BackupWritersStopped $config $state
    if ($null -eq $state) { $state = New-State $config }
    $state.launcher_mode = 'backup-db'
    Ensure-Postgres $config $state -ExistingOnly
    $state.started_at = [DateTime]::UtcNow.ToString('o')
    Save-State $state

    # Machine-readable and secret-free. BackupOrchestrator reads credentials
    # from the protected local config in-process; they are never emitted here.
    [ordered]@{
        schema_version = 1
        mode = 'backup-db'
        postgres = [ordered]@{
            host = [string]$config.database.host
            port = [int]$config.database.port
            name = [string]$config.database.name
            user = [string]$config.database.user
            cluster_root = [string]$config.database.cluster_root
        }
        cas_root = [string]$config.cas_root
    } | ConvertTo-Json -Compress
}

function Stop-BackupDatabase {
    $state = Load-State
    if ($null -eq $state) {
        Write-Output '{"schema_version":1,"mode":"stopped"}'
        return
    }
    $mode = [string](Get-RuntimeProperty $state 'launcher_mode' '')
    if ($mode -ne 'backup-db') {
        throw 'refusing backup-db-stop outside backup database mode'
    }
    $components = Get-RuntimeProperty $state 'components' $null
    $postgres = Get-RuntimeProperty $components 'postgres' $null
    if ($postgres -and [bool](Get-RuntimeProperty $postgres 'owned' $false)) {
        Stop-Component 'postgres' $postgres
    }
    Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $StopRequestPath -Force -ErrorAction SilentlyContinue
    Write-Output '{"schema_version":1,"mode":"stopped"}'
}

function Assert-RecoveryPostgresIdentity($Config, $State) {
    $components = Get-RuntimeProperty $State 'components' $null
    $postgres = Get-RuntimeProperty $components 'postgres' $null
    $owned = Get-RuntimeProperty $postgres 'owned' $null
    if ($owned -isnot [bool] -or -not $owned) {
        throw 'existing-database API recovery requires strictly owned PostgreSQL state'
    }
    $expected = Get-RuntimeProperty $postgres 'root_identity' $null
    if ($null -eq $expected -or [int](Get-RuntimeProperty $expected 'pid' 0) -le 0) {
        throw 'existing-database API recovery requires a PostgreSQL startup identity'
    }
    $observation = Wait-PostgresIdentity $Config -TimeoutSeconds 30
    if ([int]$observation.listener_pid -ne [int]$observation.pid) {
        throw 'existing-database API recovery observed a mismatched PostgreSQL listener identity'
    }
    $postmaster = Get-CimInstance Win32_Process -Filter "ProcessId=$([int]$observation.pid)" -ErrorAction SilentlyContinue
    if ($null -eq $postmaster -or -not (Test-ProcessIdentity $postmaster $expected) -or
        -not (Test-ProcessIdentity $postmaster $observation.identity)) {
        throw 'existing-database API recovery observed a changed PostgreSQL identity'
    }
    return $observation
}

function Assert-RecoveryApiIdentity($Config, $State) {
    $components = Get-RuntimeProperty $State 'components' $null
    $api = Get-RuntimeProperty $components 'api' $null
    $owned = Get-RuntimeProperty $api 'owned' $null
    if ($owned -isnot [bool] -or -not $owned) {
        throw 'existing-database API recovery did not retain strict API ownership'
    }
    $rootPid = [int](Get-RuntimeProperty $api 'root_pid' (Get-RuntimeProperty $api 'pid' 0))
    if ($rootPid -le 0) { throw 'existing-database API recovery has no API root identity' }
    $root = Get-ManagedProcess $api
    if ($null -eq $root) { throw 'existing-database API recovery API root identity is not live' }
    $listener = @(Get-NetTCPConnection -State Listen -LocalPort ([int]$Config.api_port) -ErrorAction SilentlyContinue |
        Where-Object { [string]$_.LocalAddress -eq '127.0.0.1' } |
        Select-Object -First 1)
    if ($listener.Count -eq 0) { throw 'existing-database API recovery API listener is missing' }
    $listenerPid = [int]$listener[0].OwningProcess
    $knownPids = @(
        [int]$rootPid
        @(Get-RuntimeProperty $api 'tree_identities' @() | ForEach-Object { [int](Get-RuntimeProperty $_ 'pid' 0) })
    ) | Where-Object { $_ -gt 0 } | Select-Object -Unique
    $descendantPids = @(Get-DescendantProcessIds $rootPid)
    if (($knownPids -notcontains $listenerPid) -and ($descendantPids -notcontains $listenerPid)) {
        throw 'existing-database API recovery listener is outside the owned API tree'
    }
    $listenerProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$listenerPid" -ErrorAction SilentlyContinue
    if ($null -eq $listenerProcess -or -not (Test-ManagedDescendant $listenerProcess $api)) {
        throw 'existing-database API recovery listener identity is not owned'
    }
}

function Start-ApiExisting {
    # Narrow recovery path for a database that was already brought up by
    # backup-db-start.  It deliberately keeps the configured auth/scope
    # environment, but asks the API to skip its startup provisioning hook so
    # this action cannot create accounts, catalog rows, or credentials.
    Ensure-Directories
    if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
        throw 'existing-database API recovery requires an existing runtime config'
    }
    $config = Get-Config
    $state = Load-State
    if ($null -eq $state) {
        throw 'existing-database API recovery requires existing runtime state'
    }
    $database = Get-RuntimeProperty $config 'database' $null
    $apiHost = [string](Get-RuntimeProperty $config 'api_host' '')
    $apiPort = 0
    $dbHost = [string](Get-RuntimeProperty $database 'host' '')
    $dbName = [string](Get-RuntimeProperty $database 'name' '')
    $dbUser = [string](Get-RuntimeProperty $database 'user' '')
    $dbPort = 0
    try {
        $apiPort = [int](Get-RuntimeProperty $config 'api_port' 0)
        $dbPort = [int](Get-RuntimeProperty $database 'port' 0)
    } catch {
        throw 'existing-database API recovery has invalid configured ports'
    }
    if ($apiHost -ne '127.0.0.1' -or $apiPort -ne 8000) {
        throw 'existing-database API recovery requires API 127.0.0.1:8000'
    }
    if ($dbHost -ne '127.0.0.1' -or $dbName -ne 'generation_studio' -or $dbUser -ne 'generation_studio') {
        throw 'existing-database API recovery requires the canonical dedicated database identity'
    }
    if ($dbPort -lt 1 -or $dbPort -gt 65535 -or $dbPort -eq 5432 -or $dbPort -eq $apiPort) {
        throw 'existing-database API recovery requires a dedicated loopback database port'
    }
    $configClusterRoot = Resolve-RuntimePath ([string](Get-RuntimeProperty $database 'cluster_root' '')) 'PostgreSQL cluster root'
    $components = Get-RuntimeProperty $state 'components' $null
    $postgres = Get-RuntimeProperty $components 'postgres' $null
    $stateClusterRoot = Resolve-RuntimePath ([string](Get-RuntimeProperty $postgres 'cluster_root' '')) 'PostgreSQL state cluster root'
    $statePort = 0
    try { $statePort = [int](Get-RuntimeProperty $postgres 'port' 0) } catch { throw 'existing-database API recovery has invalid PostgreSQL state port' }
    if ($stateClusterRoot -ne $configClusterRoot -or $statePort -ne $dbPort) {
        throw 'existing-database API recovery PostgreSQL state does not match runtime config'
    }
    $postgresOwned = Get-RuntimeProperty $postgres 'owned' $null
    if ($postgresOwned -isnot [bool] -or -not $postgresOwned) {
        throw 'existing-database API recovery requires strictly owned PostgreSQL state'
    }

    $launcherId = [string](Get-RuntimeProperty $config 'launcher_id' '')
    if (-not $launcherId -or [string](Get-RuntimeProperty $state 'launcher_id' '') -ne $launcherId) {
        throw 'existing-database API recovery owner does not match runtime state'
    }
    $mode = [string](Get-RuntimeProperty $state 'launcher_mode' '')
    if ($mode -notin @('backup-db', 'api-recovery')) {
        throw 'existing-database API recovery requires backup-db mode'
    }

    # Refuse any live writer or companion before changing the mode.  This also
    # rejects a second api-start-existing invocation while API8000 is live.
    Assert-BackupWritersStopped $config $state
    $python = Get-PythonPath
    # ExistingOnly proves the configured listener/postmaster identity and does
    # not create a cluster, role/database, or schema objects.
    Ensure-Postgres $config $state -ExistingOnly
    $null = Assert-RecoveryPostgresIdentity $config $state
    Set-RuntimeProperty $state 'launcher_mode' 'api-recovery'
    Save-State $state
    Assert-StartNotCanceled

    # This is the only application service started by this action.  It does
    # not invoke credential provisioning, migrations, worker, ComfyUI, IIB, Caddy, or
    # any external provider.
    $null = Assert-RecoveryPostgresIdentity $config $state
    Ensure-Api $config $python $state -ExistingApiOnly
    Assert-RecoveryApiIdentity $config $state
    # The credential-free direct API is part of the same application
    # recovery; without it only the authenticated entry would answer.
    Ensure-DirectApi $config $python $state -ExistingApiOnly
    # The bounded API health wait can last 45 seconds.  Re-prove the DB
    # identity immediately before publishing successful recovery state.
    $null = Assert-RecoveryPostgresIdentity $config $state
    Set-RuntimeProperty $state 'launcher_mode' 'api-recovery'
    Save-State $state

    [ordered]@{
        schema_version = 1
        mode = 'api-recovery'
        postgres = [ordered]@{
            host = [string]$config.database.host
            port = [int]$config.database.port
            status = 'running'
        }
        api = [ordered]@{
            host = [string]$config.api_host
            port = [int]$config.api_port
            status = [string](Get-RuntimeProperty $state.components.api 'status' 'running')
        }
    } | ConvertTo-Json -Compress
}

function Assert-WorkerQueueIdle($Config, [string]$PythonPath, [switch]$ForWorkerRestart) {
    if (-not $ForWorkerRestart) {
        $legacyProbe = @'
import asyncio, os, sys
import asyncpg
async def main():
    connection = await asyncpg.connect(os.environ['GENERATION_STUDIO_DATABASE_URL'].replace('postgresql+asyncpg://', 'postgresql://', 1), timeout=10)
    try:
        active = await connection.fetchval("SELECT count(*) FROM runs WHERE status IN ('queued','claimed','running','output_pending')")
        print('worker再起動前のactive Run件数:', active)
        return 1 if active else 0
    finally:
        await connection.close()
try:
    sys.exit(asyncio.run(main()))
except Exception:
    print('worker再起動前のqueue確認に失敗しました')
    sys.exit(1)
'@
        Invoke-Checked $PythonPath @('-c', $legacyProbe) (Get-ChildEnvironment $Config $false) -TimeoutSeconds 30 -CancelOnStopRequest
        return
    }
    $workspace = [string](Get-RuntimeProperty $Config 'worker_workspace_id' '')
    $project = [string](Get-RuntimeProperty $Config 'worker_project_id' '')
    if ($workspace -notmatch '^wsp_[A-Za-z0-9_-]{8,160}$' -or $project -notmatch '^prj_[A-Za-z0-9_-]{8,160}$') {
        throw 'worker queue scope is invalid; restart was not performed'
    }
    $probe = @'
import asyncio, os, sys
import asyncpg

# claim は RunAttempt と RunLease を同一 transaction で保存する。
# queued の attempt は公開上 1 の場合もあるため claim の証拠に使わない。
SQL = """
SELECT count(*) FROM runs r
WHERE r.workspace_id = $1 AND r.project_id = $2 AND (
    r.status IN ('claimed', 'running', 'output_pending')
    OR EXISTS (SELECT 1 FROM run_leases l WHERE l.run_id = r.id AND l.lease_expires_at > CURRENT_TIMESTAMP)
    OR (r.status = 'queued' AND (
        EXISTS (SELECT 1 FROM run_leases l WHERE l.run_id = r.id)
        OR EXISTS (SELECT 1 FROM run_attempts a WHERE a.run_id = r.id)
        OR r.prompt_id IS NOT NULL OR r.provider_generation_id IS NOT NULL
        OR r.provider_generation_state IS NOT NULL OR r.provider_execution_receipt IS NOT NULL
        OR r.provider_next_reconcile_at IS NOT NULL OR r.output_pending
        OR r.output_version_id IS NOT NULL OR r.updated_at <> r.created_at
    ))
)
"""
PROMPT_SQL = """
SELECT count(*) FROM llm_prompt_generation_jobs j
WHERE j.workspace_id = $1 AND j.project_id = $2 AND (
    j.status IN ('running', 'recovering')
    OR j.lease_expires_at > CURRENT_TIMESTAMP
    OR (j.status = 'queued' AND (
        j.lease_owner IS NOT NULL OR j.claimed_by IS NOT NULL
        OR j.lease_expires_at IS NOT NULL OR j.heartbeat_at IS NOT NULL
        OR j.fencing_token <> 0 OR j.recovered_from IS NOT NULL
        OR j.recovering OR j.recovery_count <> 0 OR j.last_recovered_at IS NOT NULL
        OR j.provider_generation_id IS NOT NULL OR j.muse_native_state IS NOT NULL
        OR j.output_json IS NOT NULL
    ))
)
"""
async def main():
    connection = await asyncpg.connect(os.environ['GENERATION_STUDIO_DATABASE_URL'].replace('postgresql+asyncpg://', 'postgresql://', 1), timeout=10)
    try:
        scope = (os.environ['GENERATION_STUDIO_WORKER_WORKSPACE_ID'], os.environ['GENERATION_STUDIO_WORKER_PROJECT_ID'])
        active = await connection.fetchval(SQL, *scope)
        active += await connection.fetchval(PROMPT_SQL, *scope)
        print('worker再起動前の保護対象件数:', active)
        return 1 if active else 0
    finally:
        await connection.close()
try:
    sys.exit(asyncio.run(main()))
except Exception:
    print('worker再起動前のqueue確認に失敗しました')
    sys.exit(1)
'@
    Invoke-Checked $PythonPath @('-c', $probe) (Get-ChildEnvironment $Config $false) -TimeoutSeconds 30 -CancelOnStopRequest
}

function Assert-WorkerProjectMembership($Config, [string]$TargetProjectId, [string]$PythonPath) {
    if ([string]::IsNullOrWhiteSpace($TargetProjectId) -or $TargetProjectId -notmatch '^prj_[A-Za-z0-9_-]{8,160}$') {
        throw 'worker target project id is invalid'
    }
    $workerPrincipalId = [string](Get-RuntimeProperty $Config 'worker_principal_id' '')
    $workerWorkspaceId = [string](Get-RuntimeProperty $Config 'worker_workspace_id' '')
    if ($workerPrincipalId -notmatch '^prn_[A-Za-z0-9_-]{8,160}$' -or $workerWorkspaceId -notmatch '^wsp_[A-Za-z0-9_-]{8,160}$') {
        throw 'worker identity scope is invalid'
    }
    $probe = @'
import asyncio, os, sys
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from generation_studio.worker_scope import has_worker_project_membership

async def main():
    engine = create_async_engine(os.environ['GENERATION_STUDIO_DATABASE_URL'])
    try:
        factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
        async with factory() as session:
            allowed = await has_worker_project_membership(
                session,
                principal_id=os.environ['GENERATION_STUDIO_WORKER_PRINCIPAL_ID'],
                workspace_id=os.environ['GENERATION_STUDIO_WORKER_WORKSPACE_ID'],
                project_id=os.environ['GENERATION_STUDIO_WORKER_TARGET_PROJECT_ID'],
            )
            return 0 if allowed else 2
    finally:
        await engine.dispose()

try:
    sys.exit(asyncio.run(main()))
except Exception:
    sys.exit(3)
'@
    $environment = Get-ChildEnvironment $Config $false
    $environment['PYTHONPATH'] = [IO.Path]::GetFullPath((Join-Path $RepoRoot 'packages'))
    $environment['GENERATION_STUDIO_WORKER_TARGET_PROJECT_ID'] = $TargetProjectId
    try {
        Invoke-Checked $PythonPath @('-c', $probe) $environment -TimeoutSeconds 30 -CancelOnStopRequest
    } catch {
        throw 'worker target project is not an existing worker membership'
    }
}

function Get-ComfyQueueList($Payload, [string[]]$Names) {
    $property = $null
    foreach ($name in $Names) {
        if ($null -ne $Payload -and @($Payload.PSObject.Properties.Name) -contains $name) {
            $property = $Payload.PSObject.Properties[$name]
            break
        }
    }
    if ($null -eq $property) { throw 'ComfyUI queue status is invalid; restart was not performed' }
    $value = $property.Value
    if ($value -is [string] -or ($value -isnot [Array] -and $value -isnot [Collections.IList])) {
        throw 'ComfyUI queue status is invalid; restart was not performed'
    }
    return $value
}

function Assert-ComfyQueueIdle($Config) {
    $hostValue = [string](Get-RuntimeProperty $Config 'comfy_host' '127.0.0.1')
    $portValue = 0
    try { $portValue = [int](Get-RuntimeProperty $Config 'comfy_port' 8188) } catch { throw 'ComfyUI queue probe has an invalid port' }
    if ($hostValue -notin @('127.0.0.1', 'localhost') -or $portValue -lt 1 -or $portValue -gt 65535) {
        throw 'ComfyUI queue restart requires a loopback endpoint'
    }
    $uri = 'http://{0}:{1}/queue' -f $hostValue, $portValue
    try {
        $payload = Invoke-RestMethod -Uri $uri -Method Get -TimeoutSec 5 -ErrorAction Stop
    } catch {
        throw 'ComfyUI queue status is unavailable; restart was not performed'
    }
    $running = @(Get-ComfyQueueList $payload @('queue_running', 'running'))
    $pending = @(Get-ComfyQueueList $payload @('queue_pending', 'pending'))
    Write-Host ("ComfyUI queue preflight: running={0} pending={1}" -f $running.Count, $pending.Count)
    if ($running.Count -gt 0 -or $pending.Count -gt 0) {
        throw 'ComfyUI queue is busy; restart was not performed'
    }
}

function Assert-ComfyRestartIdle($Config, [string]$PythonPath) {
    # Studioのactive RunとComfyUI固有queueを別々に確認し、どちらか一方でも
    # 実行中ならプロセス停止へ進まない。既存のRun queue確認を再利用する。
    Assert-WorkerQueueIdle $Config $PythonPath
    Assert-ComfyQueueIdle $Config
}

function Stop-ApiGracefully($Config, $Api, [int]$TimeoutSeconds = 60) {
    if ($null -eq $Api -or -not [bool](Get-RuntimeProperty $Api 'owned' $false)) {
        throw 'API graceful stop requires an owned API runtime identity'
    }
    $rootPid = [int](Get-RuntimeProperty $Api 'root_pid' (Get-RuntimeProperty $Api 'pid' 0))
    $identity = Get-RuntimeProperty $Api 'root_identity' $null
    if ($rootPid -le 0 -or $null -eq $identity -or [int](Get-RuntimeProperty $identity 'pid' 0) -ne $rootPid -or -not [string](Get-RuntimeProperty $identity 'creation_date' '')) {
        throw 'API graceful stop has no trusted startup identity; API was left running'
    }
    $hostValue = [string]$Config.api_host
    if ($hostValue -notin @('127.0.0.1', 'localhost', '::1')) {
        throw 'API graceful stop requires a loopback listener; API was left running'
    }
    $port = [int]$Config.api_port
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue
    if ($null -eq $process) {
        if (Test-Listening $port $hostValue) { throw 'API PID exited but its port is occupied; refusing restart' }
        return
    }
    if (-not (Test-ProcessIdentity $process $identity)) {
        throw 'API process identity changed before graceful stop; API was left running'
    }
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
    if ($listeners.Count -eq 0) { throw 'API identity does not own its configured listener; API was left running' }
    foreach ($listener in $listeners) {
        $currentPid = [int]$listener.OwningProcess
        $seen = @{}
        $childCreation = $null
        $verified = $false
        # PID reuse and broken or cyclic ancestry must fail closed.  Select only
        # the fields needed for the ancestry check, never process command lines.
        for ($depth = 0; $depth -lt 64 -and $currentPid -gt 0; $depth++) {
            if ($seen.ContainsKey($currentPid)) { break }
            $seen[$currentPid] = $true
            $ancestor = Get-CimInstance Win32_Process -Filter "ProcessId=$currentPid" -Property ProcessId,ParentProcessId,CreationDate -ErrorAction SilentlyContinue
            if ($null -eq $ancestor -or [int]$ancestor.ProcessId -ne $currentPid -or $null -eq $ancestor.CreationDate) { break }
            try { $creation = [DateTime]$ancestor.CreationDate } catch { break }
            if ($null -ne $childCreation -and $creation -gt $childCreation) { break }
            if ($currentPid -eq $rootPid) {
                # Recheck the complete recorded root identity at the boundary.
                $root = Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue
                if ($null -ne $root -and (Test-ProcessIdentity $root $identity)) { $verified = $true }
                break
            }
            $childCreation = $creation
            $currentPid = [int]$ancestor.ParentProcessId
        }
        if (-not $verified) { throw 'API identity does not own its configured listener; API was left running' }
    }

    $uri = 'http://{0}:{1}/api/v1/internal/launcher/shutdown' -f $hostValue, $port
    $statusCode = 0
    try {
        $response = Invoke-WebRequest -Uri $uri -Method Post -Body '' -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
        $statusCode = [int]$response.StatusCode
    }
    catch {
        if ($null -ne $_.Exception.Response) {
            try { $statusCode = [int]$_.Exception.Response.StatusCode } catch { $statusCode = 0 }
        }
    }
    if ($statusCode -ne 202) {
        throw "API did not accept graceful shutdown (status=$statusCode); process was left running"
    }

    Write-Host 'API graceful shutdown accepted; waiting for Uvicorn cleanup.'
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        $current = Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue
        if ($null -eq $current) {
            $owner = @(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
            if ($owner.Count -eq 0) { return }
            throw 'API process exited but its port was claimed before restart; refusing to start a duplicate'
        }
        if (-not (Test-ProcessIdentity $current $identity)) {
            throw 'API PID identity changed while waiting; refusing to stop or replace another process'
        }
        Start-Sleep -Milliseconds 250
    }
    throw "API did not stop gracefully within $TimeoutSeconds seconds; process was left running"
}

function Restart-ApiGracefully {
    Assert-StartNotCanceled
    $config = Get-Config
    $state = Load-State
    if ($null -eq $state) { throw 'API graceful restart requires existing runtime state' }
    $launcherId = [string](Get-RuntimeProperty $config 'launcher_id' '')
    if (-not $launcherId -or [string](Get-RuntimeProperty $state 'launcher_id' '') -ne $launcherId) {
        throw 'API graceful restart launcher ownership does not match'
    }
    $components = Get-RuntimeProperty $state 'components' $null
    $api = Get-RuntimeProperty $components 'api' $null
    $python = Get-PythonPath
    # API自身の進行中リクエストはUvicornの通常終了で処理を待つ。
    # 永続queueを処理するworkerとComfyUIは停止しない。
    Assert-StartNotCanceled
    Stop-ApiGracefully $config $api
    Assert-StartNotCanceled
    Ensure-Api $config $python $state
    Save-State $state
    Write-ControlSurface $config $state
}

function Assert-DirectApiRestartSafe($Config, $State, $Component) {
    $owner = [string](Get-RuntimeProperty $Config 'launcher_id' '')
    if (-not $owner -or [string](Get-RuntimeProperty $State 'launcher_id' '') -ne $owner) { throw 'direct API launcher ownership mismatch' }
    if ([string](Get-RuntimeProperty $State 'launcher_mode' '') -notin @('starting', 'noninteractive', 'detached', 'interactive', 'redirected', 'control')) { throw 'direct API requires normal launcher mode' }
    $owned = Get-RuntimeProperty $Component 'owned' $false
    $identity = Get-RuntimeProperty $Component 'root_identity' $null
    $rootPid = [int](Get-RuntimeProperty $Component 'root_pid' 0)
    if ($owned -isnot [bool] -or -not $owned -or $rootPid -le 0 -or
        [int](Get-RuntimeProperty $Component 'pid' 0) -ne $rootPid -or
        [int](Get-RuntimeProperty $identity 'pid' 0) -ne $rootPid -or
        -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
        [string](Get-RuntimeProperty $Component 'marker' '') -ne 'apps.api.direct_main' -or
        -not [string](Get-RuntimeProperty $Component 'executable' '')) { throw 'direct API ownership record is incomplete' }
    if ($null -eq (Get-ManagedProcess $Component)) { throw 'direct API root identity is not live' }
    $descendants = @(Get-DescendantProcessIds $rootPid)
    foreach ($childPid in $descendants) {
        $child = Get-CimInstance Win32_Process -Filter "ProcessId=$childPid" -ErrorAction SilentlyContinue
        $recorded = @(Get-RuntimeProperty $Component 'tree_identities' @() | Where-Object { [int](Get-RuntimeProperty $_ 'pid' 0) -eq [int]$childPid })
        if ($null -eq $child -or $recorded.Count -ne 1 -or -not (Test-ProcessIdentity $child $recorded[0])) { throw 'direct API contains an unverified descendant' }
    }
    $connections = @(Get-NetTCPConnection -LocalPort $DirectApiPort -ErrorAction Stop)
    $listeners = @($connections | Where-Object { [string]$_.State -eq 'Listen' })
    if ($listeners.Count -ne 1 -or [string]$listeners[0].LocalAddress -ne $DirectApiHost) { throw 'direct API listener is ambiguous' }
    $listenerPid = [int]$listeners[0].OwningProcess
    if ($listenerPid -ne $rootPid -and $descendants -notcontains $listenerPid) { throw 'direct API listener is outside the owned tree' }
    if (@($connections | Where-Object { [string]$_.State -ne 'Listen' }).Count -ne 0) { throw 'direct API has active or closing connections' }
    if ($null -eq (Get-ManagedProcess $Component)) { throw 'direct API root identity changed before stop' }
}

function Restart-DirectApi {
    Assert-StartNotCanceled
    $config = Get-Config
    $state = Load-State
    if ($null -eq $state) { throw 'direct API restart requires existing runtime state' }
    $components = Get-RuntimeProperty $state 'components' $null
    $direct = Get-RuntimeProperty $components 'direct_api' $null
    $python = Get-PythonPath
    Assert-DirectApiRestartSafe $config $state $direct
    Assert-StartNotCanceled
    Stop-Component 'direct_api' $direct
    Set-RuntimeProperty $components 'direct_api' $null
    Save-State $state
    Assert-StartNotCanceled
    Ensure-DirectApi $config $python $state
    Save-State $state
    Write-Output 'Direct API restart completed'
}

function Resume-Api {
    Assert-StartNotCanceled
    $config = Get-Config
    $state = Load-State
    if ($null -eq $state -or -not [string]$config.launcher_id -or [string]$state.launcher_id -ne [string]$config.launcher_id) { throw 'API resume owner mismatch' }
    if ([string](Get-RuntimeProperty $state 'launcher_mode' '') -notin @('starting', 'noninteractive', 'detached', 'interactive', 'redirected')) { throw 'API resume requires normal launcher mode' }
    $api = Get-RuntimeProperty $state.components 'api' $null
    $identity = Get-RuntimeProperty $api 'root_identity' $null
    $rootPid = [int](Get-RuntimeProperty $api 'root_pid' 0)
    $owned = Get-RuntimeProperty $api 'owned' $false
    if ($owned -isnot [bool] -or -not $owned -or $rootPid -le 0 -or [int](Get-RuntimeProperty $identity 'pid' 0) -ne $rootPid -or -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or [string](Get-RuntimeProperty $api 'marker' '') -notin @('apps.api.launcher', 'apps.api.main')) { throw 'API resume requires recorded ownership' }
    if ($null -ne (Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction SilentlyContinue)) { throw 'API resume recorded PID is occupied' }
    if (@(Get-NetTCPConnection -State Listen -LocalPort ([int]$config.api_port) -ErrorAction SilentlyContinue).Count -ne 0) { throw 'API resume port is occupied' }
    Ensure-Api $config (Get-PythonPath) $state
    Save-State $state
    Write-ControlSurface $config $state
}

function Restart-Apps {
    # queue が空であることを運用側で確認してから呼び出す限定再起動。
    # 既存 DB、ComfyUI、IIB、Caddy、supervisor の起動・停止は行わない。
    Assert-StartNotCanceled
    $config = Get-Config
    $state = Load-State
    if ($null -eq $state) { throw 'API / worker の再起動には既存 runtime state が必要です' }
    $launcherId = [string](Get-RuntimeProperty $config 'launcher_id' '')
    if (-not $launcherId -or [string](Get-RuntimeProperty $state 'launcher_id' '') -ne $launcherId) {
        throw 'API / worker の再起動対象の launcher 所有者を確認できません'
    }
    $python = Get-PythonPath
    $components = Get-RuntimeProperty $state 'components' $null
    # 全対象のidentityを停止前に検証する。旧stateにdirect APIが無い場合は追加起動しない。
    $hasDirectApi = $null -ne (Get-RuntimeProperty $components 'direct_api' $null)
    $restartTargets = if ($hasDirectApi) { @('worker', 'direct_api', 'api') } else { @('worker', 'api') }
    foreach ($name in $restartTargets) {
        $component = Get-RuntimeProperty $components $name $null
        $identity = Get-RuntimeProperty $component 'root_identity' $null
        $owned = Get-RuntimeProperty $component 'owned' $false
        $marker = [string](Get-RuntimeProperty $component 'marker' '')
        # Both forms were emitted by Ensure-Api: the current supervised
        # launcher and the legacy uvicorn entrypoint.  Match the actual module
        # invocation as well as the persisted marker and process identity.
        $commandLine = [string](Get-RuntimeProperty $identity 'command_line' '')
        $markerValid = if ($name -eq 'api') {
            ($marker -eq 'apps.api.launcher' -and $commandLine -match '(?i)^\s*(?:"[^"]+"|\S+)\s+-m\s+["'']?apps\.api\.launcher["'']?(?:\s|$)') -or
            ($marker -eq 'apps.api.main' -and $commandLine -match '(?i)^\s*(?:"[^"]+"|\S+)\s+-m\s+["'']?uvicorn["'']?\s+["'']?apps\.api\.main:app["'']?(?:\s|$)')
        } elseif ($name -eq 'direct_api') {
            $marker -eq 'apps.api.direct_main' -and $commandLine -match '(?i)^\s*(?:"[^"]+"|\S+)\s+-m\s+["'']?uvicorn["'']?\s+["'']?apps\.api\.direct_main:app["'']?(?:\s|$)'
        } else { $marker -eq 'apps.worker.main' }
        if ($null -eq $component -or $owned -isnot [bool] -or -not $owned -or
            -not $markerValid -or
            $null -eq $identity -or [int](Get-RuntimeProperty $identity 'pid' 0) -le 0 -or
            [int](Get-RuntimeProperty $component 'pid' 0) -ne [int](Get-RuntimeProperty $identity 'pid' 0) -or
            -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
            -not [string](Get-RuntimeProperty $identity 'executable' '') -or
            -not [string](Get-RuntimeProperty $identity 'command_line' '') -or
            $null -eq (Get-ManagedProcess $component)) {
            throw 'API / worker の再起動対象の起動時 identity を確認できません'
        }
    }
    foreach ($name in $restartTargets) {
        Assert-StartNotCanceled
        Stop-Component $name (Get-RuntimeProperty $components $name $null)
        # direct の停止済みidentityは途中失敗時の復旧対象として保持する。
        # Ensure-DirectApi は生存identityとportを再確認してから新しいstateへ置換する。
        if ($name -eq 'direct_api') {
            Set-RuntimeProperty (Get-RuntimeProperty $components $name $null) 'status' 'stopped'
        } else {
            Set-RuntimeProperty $components $name $null
        }
        Save-State $state
    }
    Assert-StartNotCanceled
    Invoke-Migrations $config $python
    Assert-StartNotCanceled
    Ensure-Api $config $python $state
    Save-State $state
    if ($hasDirectApi) {
        Assert-StartNotCanceled
        Ensure-DirectApi $config $python $state
        Save-State $state
    }
    Assert-StartNotCanceled
    Ensure-Worker $config $python $state
    Save-State $state
    Assert-StartNotCanceled
    Write-ControlSurface $config $state
}

# H3 hook の一回限りの固定対象更新。新 SHA は親が最終 source 適用後に固定する。
function Assert-H3HookStartAllowed($VerifiedPlan = $null) {
    $marker = Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance/in-progress.marker'
    if (-not (Test-Path -LiteralPath $marker)) {
        if ($null -ne $VerifiedPlan) { throw 'H3 更新 marker が失われました。正規復旧が必要です' }
        return
    }
    if ($null -ne $VerifiedPlan -and (Get-RuntimeProperty $VerifiedPlan 'Mode' '') -eq 'old-recovery') {
        Assert-H3OldRecoveryFiles $VerifiedPlan
        return
    }
    if ($null -eq $VerifiedPlan -or $VerifiedPlan.Marker -ne $marker -or
        (Get-FileHash -LiteralPath $VerifiedPlan.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $VerifiedPlan.NewHash -or
        (Get-FileHash -LiteralPath $VerifiedPlan.Destination -Algorithm SHA256 -ErrorAction Stop).Hash -ne $VerifiedPlan.NewHash) {
        throw 'H3 更新が未完了です。marker、hook、backup と所有状態を確認し正規復旧してください'
    }
    if ($null -eq $VerifiedPlan.AliasPlan) { throw 'H3 alias plan がありません' }
    Assert-H3AliasSources $VerifiedPlan.AliasPlan
    Assert-H3AliasPackage $VerifiedPlan.AliasPlan $VerifiedPlan.AliasPlan.Destination
}

function Initialize-H3HookUpdate($Config) {
    $oldHash = 'F9CB9CA8D3E36CCB691C402139E09D119599130C0B496A664704F8B59AD535D1'
    $newHash = 'DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0'
    $source = Join-Path $RepoRoot 'packages/generation_studio/h3_turbo_attestation_legacy.py'
    $destination = Join-Path ([IO.Path]::GetFullPath([string]$Config.comfy_root)) 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'
    $backupRoot = Join-Path ([IO.Path]::GetFullPath([string]$Config.comfy_root)) 'ComfyUI/backup/73-h3-hook-lifecycle-20261105'
    $backup = Join-Path $backupRoot 'hook-old.py'
    $markerRoot = Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance'
    $marker = Join-Path $markerRoot 'in-progress.marker'
    if (Test-Path -LiteralPath $marker) { throw 'H3更新の前回結果が未確定です。marker と backup、実際の状態を確認し正規復旧してください' }
    if ((Get-FileHash -LiteralPath $source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $newHash) { throw 'H3 source hash が固定値と一致しません' }
    $installedHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($installedHash -notin @($oldHash, $newHash)) { throw 'H3 installed hash が旧新いずれとも一致しません' }
    if ((Test-Path -LiteralPath $backup) -and (Get-FileHash -LiteralPath $backup -Algorithm SHA256 -ErrorAction Stop).Hash -ne $oldHash) { throw 'H3 backup hash が旧固定値と一致しません' }
    return [pscustomobject]@{ Source=$source; Destination=$destination; BackupRoot=$backupRoot; Backup=$backup; MarkerRoot=$markerRoot; Marker=$marker; OldHash=$oldHash; NewHash=$newHash; InstalledHash=$installedHash }
}

function Begin-H3HookUpdate($Plan) {
    [void](New-Item -ItemType Directory -Path $Plan.MarkerRoot -Force -ErrorAction Stop)
    # CreateNew は競合や未確定の前回作業を上書きしない。失敗時は自動削除しない。
    $stream = [IO.File]::Open($Plan.Marker, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $bytes = [Text.Encoding]::UTF8.GetBytes('H3 maintenance incomplete; inspect state and backup before recovery'); $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
}

function Install-H3HookAfterStop($Plan) {
    if ((Get-FileHash -LiteralPath $Plan.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw '停止後に H3 source hash が変化しました' }
    $actual = (Get-FileHash -LiteralPath $Plan.Destination -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($actual -ne $Plan.InstalledHash) { throw '停止後に H3 installed hash が変化しました' }
    if ($actual -eq $Plan.NewHash) { Write-Host 'H3 hook は新 hash と一致するためコピーしません'; return }
    if (Test-Path -LiteralPath $Plan.Backup) {
        if ((Get-FileHash -LiteralPath $Plan.Backup -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'H3 backup hash が変化しました' }
    } else {
        # 停止成功後に対象だけ portable backup に保存する。
        [void](New-Item -ItemType Directory -Path $Plan.BackupRoot -Force -ErrorAction Stop)
        [IO.File]::Copy($Plan.Destination, $Plan.Backup, $false)
        if ((Get-FileHash -LiteralPath $Plan.Backup -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'H3 backup hash が一致しません' }
    }
    # 読み取った bytes 自体も固定 SHA に一致させる。
    $bytes = [IO.File]::ReadAllBytes($Plan.Source)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $bytesHash = ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '') } finally { $sha.Dispose() }
    if ($bytesHash -ne $Plan.NewHash) { throw 'H3 source bytes が変化しました' }
    if ((Get-FileHash -LiteralPath $Plan.Destination -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'コピー直前に H3 installed hash が変化しました' }
    # destination と同じディレクトリで CreateNew。中断しても旧 hook は無傷。
    # 失敗時の stage は marker と共に残し、勝手に再試行しない。
    $stage = Join-Path (Split-Path -Parent $Plan.Destination) '.__73_h3_hook_stage'
    $stream = [IO.File]::Open($stage, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
    if ((Get-FileHash -LiteralPath $stage -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw 'H3 stage hash が一致しません' }
    if ((Get-FileHash -LiteralPath $Plan.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash -or
        (Get-FileHash -LiteralPath $Plan.Destination -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash -or
        (Get-FileHash -LiteralPath $Plan.Backup -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'H3 置換直前の hash が一致しません' }
    # Windows の同一 volume 上の File.Replace は既存 destination を原子的に置換する。
    # Windows PowerShell 5.1 は $null を空文字に変換するため NullString を明示する。
    [IO.File]::Replace($stage, $Plan.Destination, [System.Management.Automation.Language.NullString]::Value)
    if ((Get-FileHash -LiteralPath $Plan.Destination -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw 'H3 copy 後の hash が一致しません' }
}

function Assert-H3ComfyReady($Config, $Comfy) {
    $hostValue = [string](Get-RuntimeProperty $Config 'comfy_host' '127.0.0.1')
    $portValue = [int](Get-RuntimeProperty $Config 'comfy_port' 8188)
    if ($hostValue -notin @('127.0.0.1', 'localhost') -or $portValue -lt 1 -or $portValue -gt 65535) { throw 'H3 health endpoint が不正です' }
    $rootPid = [int](Get-RuntimeProperty $Comfy 'root_pid' 0)
    if ($rootPid -le 0 -or $null -eq (Get-ManagedProcess $Comfy)) { throw 'H3 ComfyUI ownership が不明です' }
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort $portValue -ErrorAction Stop)
    if ($listeners.Count -eq 0) { throw 'H3 ComfyUI listener がありません' }
    foreach ($listener in $listeners) {
        $currentPid = [int]$listener.OwningProcess
        $seen = @{}
        $childCreation = $null
        $verified = $false
        for ($depth = 0; $depth -lt 64 -and $currentPid -gt 0; $depth++) {
            if ($seen.ContainsKey($currentPid)) { break }
            $seen[$currentPid] = $true
            $process = Get-CimInstance Win32_Process -Filter "ProcessId=$currentPid" -ErrorAction Stop
            if ($null -eq $process -or $null -eq $process.CreationDate) { break }
            $creation = [DateTime]$process.CreationDate
            if ($null -ne $childCreation -and $creation -gt $childCreation) { break }
            if ($currentPid -eq $rootPid) {
                if ($null -ne (Get-ManagedProcess $Comfy)) { $verified = $true }
                break
            }
            $childCreation = $creation
            $currentPid = [int]$process.ParentProcessId
        }
        if (-not $verified) { throw 'H3 listener の ownership を確認できません' }
    }
    $health = Invoke-RestMethod -Uri ('http://{0}:{1}/system_stats' -f $hostValue, $portValue) -Method Get -TimeoutSec 3 -ErrorAction Stop
    if ($null -eq $health -or $null -eq (Get-RuntimeProperty $health 'system' $null)) { throw 'H3 ComfyUI health が不明です' }
    if ($null -eq (Get-ManagedProcess $Comfy)) { throw 'H3 health 後の所有 identity を確認できません' }
}

function Wait-H3ComfyHealth($Config, $State) {
    $comfy = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'comfy' $null
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    do {
        Assert-StartNotCanceled
        if ($null -eq (Get-ManagedProcess $comfy)) { throw 'H3 起動後の所有 identity を確認できません' }
        try { Assert-H3ComfyReady $Config $comfy; return } catch {
            if ($null -eq (Get-ManagedProcess $comfy)) { throw 'H3 起動後の所有 identity が変化しました' }
        }
        Start-Sleep -Milliseconds 500
    } while ([DateTime]::UtcNow -lt $deadline)
    throw 'H3 更新後の ComfyUI health を確認できません。自動復旧しません'
}

function Assert-H3AttestationRoutes($Config) {
    # 認証ヘッダーを付けない拒否応答で固定 route の到達性を確認する。
    # 重いモデル読取りや推論は発生させない。
    $hostValue = [string](Get-RuntimeProperty $Config 'comfy_host' '127.0.0.1')
    $portValue = [int](Get-RuntimeProperty $Config 'comfy_port' 8188)
    if ($hostValue -notin @('127.0.0.1', 'localhost') -or $portValue -lt 1 -or $portValue -gt 65535) { throw 'H3 route endpoint が不正です' }
    foreach ($route in @('/73-internal/ph3-image-roots', '/73-internal/h3-turbo-attestation', '/73-internal/h3-official-alias-attestation')) {
        $status = 0
        try { $response = Invoke-WebRequest -Uri ('http://127.0.0.1:{0}{1}' -f $portValue, $route) -Method Post -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop; $status = [int]$response.StatusCode }
        catch { if ($null -ne $_.Exception.Response) { $status = [int]$_.Exception.Response.StatusCode } }
        if ($status -ne 403) { throw 'H3 attestation route の応答を確認できません' }
    }
}

function Complete-H3HookUpdate($Plan) {
    if ((Get-FileHash -LiteralPath $Plan.Destination -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw 'H3 完了時 installed hash が一致しません' }
    Remove-Item -LiteralPath $Plan.Marker -ErrorAction Stop
}

# 固定 source のみから初回 alias package を構築する。任意 path は受け付けない。
function Assert-H3AliasSafePath([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    while ($null -ne $item) {
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'H3 alias path に reparse point があります' }
        $parent = Split-Path -Parent $item.FullName
        if (-not $parent -or $parent -eq $item.FullName) { break }
        $item = Get-Item -LiteralPath $parent -Force -ErrorAction Stop
    }
}

function Assert-H3AliasAbsent([string]$Path) {
    $parent = Split-Path -Parent $Path
    Assert-H3AliasSafePath $parent
    if ($null -ne (Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue)) { throw 'H3 alias destination または stage が既に存在します' }
}

function Assert-H3AliasSources($Plan) {
    foreach ($entry in $Plan.Entries) {
        Assert-H3AliasSafePath $entry.Source
        if ((Get-FileHash -LiteralPath $entry.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $entry.Hash) { throw 'H3 alias source hash が一致しません' }
    }
}

function Assert-H3AliasPackage($Plan, [string]$Path) {
    Assert-H3AliasSafePath $Path
    $expected = @('__init__.py', 'alias_support', 'alias_support/__init__.py', 'alias_support/h3_official_alias_attestation.py', 'alias_support/h3_turbo_attestation.py')
    foreach ($item in @(Get-ChildItem -LiteralPath $Path -Force -Recurse -ErrorAction Stop)) {
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'H3 alias package に reparse point があります' }
        $relative = $item.FullName.Substring($Path.Length + 1).Replace('\', '/')
        if ($relative -notin $expected) { throw 'H3 alias package に予期しない entry があります' }
    }
    foreach ($entry in $Plan.Entries) {
        $target = Join-Path $Path $entry.Relative
        Assert-H3AliasSafePath $target
        if ((Get-FileHash -LiteralPath $target -Algorithm SHA256 -ErrorAction Stop).Hash -ne $entry.Hash) { throw 'H3 alias package hash が一致しません' }
    }
}

function Initialize-H3AliasUpdate($Config) {
    $root = Join-Path ([IO.Path]::GetFullPath([string]$Config.comfy_root)) 'ComfyUI/custom_nodes'
    $plan = [pscustomobject]@{
        Destination = Join-Path $root '73_official_alias_attestation'
        Stage = Join-Path $root '.__73_official_alias_stage'
        Entries = @(
            [pscustomobject]@{Relative='__init__.py'; Source=(Join-Path $RepoRoot 'packages/generation_studio/h3_alias_package/wrapper.py'); Hash='AF2E8C8703002AC1E3ED03884E7539A8889D9C6C38FC5D86C85C4E5183758785'}
            [pscustomobject]@{Relative='alias_support/__init__.py'; Source=(Join-Path $RepoRoot 'packages/generation_studio/h3_alias_package/support_init.py'); Hash='E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855'}
            [pscustomobject]@{Relative='alias_support/h3_official_alias_attestation.py'; Source=(Join-Path $RepoRoot 'packages/generation_studio/h3_official_alias_attestation.py'); Hash='8194410CBF68DA789EB103476E523696D34F2C7E14FE2F0F16985135D483E61B'}
            [pscustomobject]@{Relative='alias_support/h3_turbo_attestation.py'; Source=(Join-Path $RepoRoot 'packages/generation_studio/h3_turbo_attestation_legacy.py'); Hash='DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0'}
        )
    }
    Assert-H3AliasAbsent $plan.Destination
    Assert-H3AliasAbsent $plan.Stage
    Assert-H3AliasSources $plan
    return $plan
}

function Install-H3AliasAfterStop($Plan) {
    Assert-H3AliasSources $Plan
    Assert-H3AliasAbsent $Plan.Destination
    Assert-H3AliasAbsent $Plan.Stage
    [void](New-Item -ItemType Directory -Path $Plan.Stage -ErrorAction Stop)
    [void](New-Item -ItemType Directory -Path (Join-Path $Plan.Stage 'alias_support') -ErrorAction Stop)
    foreach ($entry in $Plan.Entries) {
        [IO.File]::Copy($entry.Source, (Join-Path $Plan.Stage $entry.Relative), $false)
    }
    Assert-H3AliasSources $Plan
    Assert-H3AliasPackage $Plan $Plan.Stage
    Assert-H3AliasAbsent $Plan.Destination
    Assert-H3AliasSafePath $Plan.Stage
    # Directory.Move は同一 volume の rename であり既存 destination を置換しない。
    [IO.Directory]::Move($Plan.Stage, $Plan.Destination)
    Assert-H3AliasPackage $Plan $Plan.Destination
}

# 旧 hook のまま停止した今回の状態のみを対象にする。任意の復旧先は受け付けない。
function Assert-H3OldRecoveryFiles($Plan) {
    $marker = Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance/in-progress.marker'
    if ($Plan.Marker -ne $marker) { throw '復旧 marker が不正です' }
    foreach ($path in @($Plan.Marker, $Plan.Source, $Plan.Destination)) { Assert-H3AliasSafePath $path }
    $expected = [Text.Encoding]::UTF8.GetBytes('H3 maintenance incomplete; inspect state and backup before recovery')
    $actual = [IO.File]::ReadAllBytes($Plan.Marker)
    if ($actual.Length -ne $expected.Length -or [Convert]::ToBase64String($actual) -cne [Convert]::ToBase64String($expected)) { throw '復旧 marker 内容が不正です' }
    if ((Get-FileHash -LiteralPath $Plan.Source -Algorithm SHA256).Hash -ne $Plan.NewHash -or
        (Get-FileHash -LiteralPath $Plan.Destination -Algorithm SHA256).Hash -ne $Plan.OldHash) { throw '復旧 hook hash が不正です' }
    foreach ($path in @($Plan.Backup, $Plan.HookStage, $Plan.AliasPlan.Destination, $Plan.AliasPlan.Stage)) {
        try { $item = Get-Item -LiteralPath $path -Force -ErrorAction Stop } catch [System.Management.Automation.ItemNotFoundException] { $item = $null }
        if ($null -ne $item) { throw '復旧対象に部分更新が存在します' }
        $parent = Split-Path -Parent $path
        while ($true) {
            try { $item = Get-Item -LiteralPath $parent -Force -ErrorAction Stop } catch [System.Management.Automation.ItemNotFoundException] { $item = $null }
            if ($null -ne $item) { break }
            $next = Split-Path -Parent $parent
            if (-not $next -or $next -eq $parent) { throw '復旧 path が不正です' }
            $parent = $next
        }
        Assert-H3AliasSafePath $parent
    }
    Assert-H3AliasSources $Plan.AliasPlan
}

function Assert-H3OldRecoveryAdmission($Config, [string]$PythonPath) {
    Assert-WorkerQueueIdle $Config $PythonPath
    $probe = @'
import asyncio, os, sys
import asyncpg
async def main():
    c = await asyncpg.connect(os.environ['GENERATION_STUDIO_DATABASE_URL'].replace('postgresql+asyncpg://', 'postgresql://', 1), timeout=10)
    try:
        n = await c.fetchval("""SELECT count(*) FROM llm_prompt_generation_jobs j WHERE
          j.status IN ('running', 'recovering') OR j.lease_expires_at > CURRENT_TIMESTAMP OR
          (j.status = 'queued' AND (j.lease_owner IS NOT NULL OR j.claimed_by IS NOT NULL OR
          j.lease_expires_at IS NOT NULL OR j.heartbeat_at IS NOT NULL OR j.fencing_token <> 0 OR
          j.recovered_from IS NOT NULL OR j.recovering OR j.recovery_count <> 0 OR
          j.last_recovered_at IS NOT NULL OR j.provider_generation_id IS NOT NULL OR
          j.muse_native_state IS NOT NULL OR j.output_json IS NOT NULL))""")
        return 1 if n else 0
    finally:
        await c.close()
try:
    sys.exit(asyncio.run(main()))
except Exception:
    sys.exit(1)
'@
    Invoke-Checked $PythonPath @('-c', $probe) (Get-ChildEnvironment $Config $false) -TimeoutSeconds 30 -CancelOnStopRequest
}

function Assert-H3OldRecoveryBoundary($Plan, $Config, $State) {
    Assert-H3OldRecoveryFiles $Plan
    if ([int](Get-RuntimeProperty $Config 'comfy_port' 0) -ne 8188 -or [string](Get-RuntimeProperty $Config 'comfy_host' '') -notin @('127.0.0.1','localhost')) { throw '復旧 endpoint が不正です' }
    $id = [string](Get-RuntimeProperty $Config 'launcher_id' '')
    $c = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'comfy' $null
    $root = [IO.Path]::GetFullPath([string](Get-RuntimeProperty $Config 'comfy_root' ''))
    $identity = Get-RuntimeProperty $c 'root_identity' $null
    $pidValue = [int](Get-RuntimeProperty $c 'root_pid' 0)
    $launcherPid = [int](Get-RuntimeProperty $c 'launcher_pid' 0)
    $exe = [string](Get-RuntimeProperty $c 'launcher_executable' '')
    if (-not $id -or [string](Get-RuntimeProperty $State 'launcher_id' '') -ne $id -or
        (Get-RuntimeProperty $c 'owned' $false) -isnot [bool] -or -not $c.owned -or
        [string](Get-RuntimeProperty $c 'status' '') -notin @('starting','running') -or
        $pidValue -le 0 -or $launcherPid -le 0 -or [int](Get-RuntimeProperty $c 'pid' 0) -ne $pidValue -or
        [int](Get-RuntimeProperty $identity 'pid' 0) -ne $pidValue -or
        -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $identity 'command_line' '') -or
        [string](Get-RuntimeProperty $c 'marker' '') -ne $root -or [string](Get-RuntimeProperty $c 'root' '') -ne $root -or
        $launcherPid -ne $pidValue -or [string](Get-RuntimeProperty $c 'launcher_variant' '') -ne 'run_nvidia_gpu.bat' -or
        $exe -ne (Join-Path $root 'python_embeded/python.exe') -or [string](Get-RuntimeProperty $identity 'executable' '') -ne $exe -or
        [string](Get-RuntimeProperty $identity 'command_line' '') -notmatch '(?i)ComfyUI[\\/]main\.py' -or
        [string](Get-RuntimeProperty $c 'launcher_marker' '') -ne $exe -or
        -not $exe.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) { throw '保存された所有 identity が不正です' }
    Assert-H3AliasSafePath $exe
    $pids = @($pidValue, $launcherPid)
    $tree = @(Get-RuntimeProperty $c 'tree_identities' @())
    if ($tree.Count -eq 0) { throw '保存された process tree がありません' }
    $rootEntries = 0
    foreach ($entry in $tree) {
        $p = [int](Get-RuntimeProperty $entry 'pid' 0)
        if ($p -le 0 -or -not [string](Get-RuntimeProperty $entry 'creation_date' '') -or -not [string](Get-RuntimeProperty $entry 'executable' '')) { throw '保存された子 identity が不正です' }
        if ($p -eq $pidValue -and [string]$entry.creation_date -eq [string]$identity.creation_date -and [string]$entry.executable -eq $exe) { $rootEntries++ }
        $pids += $p
    }
    if ($rootEntries -ne 1) { throw '保存された root tree identity が不正です' }
    foreach ($p in ($pids | Select-Object -Unique)) {
        if (@(Get-CimInstance Win32_Process -Filter "ProcessId=$p" -ErrorAction Stop).Count -ne 0) { throw '保存 PID が使用中です' }
    }
    if (@(Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { [int]$_.LocalPort -eq 8188 }).Count -ne 0) { throw '復旧 port が使用中です' }
    Assert-H3OldRecoveryAdmission $Config (Get-PythonPath)
    Assert-StartNotCanceled
}
function Import-QwenHookHelper([string]$HelperPath = '') {
    # fixture は script 変数 QwenHookHelperPath に実 helper の path を入れて呼ぶ。
    # 通常は launcher と同じ scripts/ の helper を使う。
    $helper = $HelperPath
    if (-not $helper) {
        # Set-StrictMode -Version Latest 下で未定義の script 変数を直接読むと
        # 停止するため、Get-Variable で安全に取得する。未定義なら既定 path を使う。
        $overrideVar = Get-Variable -Name 'QwenHookHelperPath' -Scope Script -ErrorAction SilentlyContinue
        if ($null -ne $overrideVar) { $helper = $overrideVar.Value }
    }
    if (-not $helper) { $helper = Join-Path $PSScriptRoot 'qwen-image21-comfy-hook.ps1' }
    if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) { throw 'Qwen hook helper が見つかりません' }
    # `. $helper` だけでは関数がこの関数の scope に定義され、return と共に
    # 消える。dot-source した直後に script scope へ昇格させる。
    $before = @(Get-ChildItem Function: | Select-Object -ExpandProperty Name)
    . $helper
    foreach ($item in @(Get-ChildItem Function:)) {
        if ($item.Name -notin $before) {
            Set-Item -Path "Function:script:$($item.Name)" -Value $item.ScriptBlock
        }
    }
    foreach ($name in @('New-QwenHookProductionPlan', 'Get-QwenHookRecoveryState', 'New-QwenHookRecoveryPlan')) {
        if (-not (Test-Path "Function:script:$name")) { throw "Qwen hook helper の script scope 昇格に失敗しました: $name" }
    }
}
function Assert-QwenHookStartAllowed($VerifiedQwenPlan = $null) {
    Import-QwenHookHelper
    $marker = Join-Path $RepoRoot '.runtime/qwen-image21-hook-maintenance/in-progress.marker'
    $maintenanceRecord = Join-Path $RepoRoot '.runtime/qwen-image21-hook-maintenance/maintenance.json'
    Assert-QwenHookNoReparseAncestor $marker
    if (-not (Test-Path -LiteralPath $marker)) {
        if (Test-Path -LiteralPath $maintenanceRecord) { throw 'Qwen hook maintenance 記録が残っています。marker と記録を確認し正規復旧してください' }
        if ($null -ne $VerifiedQwenPlan) { throw 'Qwen 更新 marker が失われました。正規復旧が必要です' }
        return
    }
    if ($null -ne $VerifiedQwenPlan -and (Get-RuntimeProperty $VerifiedQwenPlan 'Mode' '') -eq 'old-recovery') {
        # 旧回復の起動ガードは、混在を許す事前検証ではなく完了条件を要求する。
        # 片方だけ新 hash の計画はここで止める。
        Assert-QwenHookOldRecoveryComplete $VerifiedQwenPlan
        return
    }
    if ($null -eq $VerifiedQwenPlan -or $VerifiedQwenPlan.Marker -ne $marker -or
        (Get-FileHash -LiteralPath $VerifiedQwenPlan.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $VerifiedQwenPlan.NewHash -or
        (Get-FileHash -LiteralPath $VerifiedQwenPlan.Targets[0] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $VerifiedQwenPlan.NewHash -or
        (Get-FileHash -LiteralPath $VerifiedQwenPlan.Targets[1] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $VerifiedQwenPlan.NewHash) {
        throw 'Qwen 更新が未完了です。marker、hook、backup と所有状態を確認し正規復旧してください'
    }
}
function Begin-QwenHookUpdate($Plan) {
    Import-QwenHookHelper
    Assert-QwenHookNoReparseAncestor $Plan.Marker
    [void](New-Item -ItemType Directory -Path $Plan.MarkerRoot -Force -ErrorAction Stop)
    # CreateNew は競合や未確定の前回作業を上書きしない。失敗時は自動削除しない。
    $stream = [IO.File]::Open($Plan.Marker, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $bytes = [Text.Encoding]::UTF8.GetBytes([string]$Plan.MarkerText); $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
}
function Install-QwenHookAfterStop($Plan) {
    Import-QwenHookHelper
    foreach ($stage in $Plan.Stages) { Assert-QwenHookNoReparseAncestor $stage }
    foreach ($backup in $Plan.Backups) { Assert-QwenHookNoReparseAncestor $backup }
    Assert-QwenHookRegularFile $Plan.Source
    foreach ($target in $Plan.Targets) { Assert-QwenHookRegularFile $target }
    if ((Get-FileHash -LiteralPath $Plan.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw '停止後に Qwen hook source hash が変化しました' }
    $installed = @($Plan.InstalledHashes)
    if ($installed.Count -ne 2 -or @($Plan.Targets).Count -ne 2 -or @($Plan.Backups).Count -ne 2 -or @($Plan.Stages).Count -ne 2) { throw 'Qwen hook plan の対象数が不正です' }
    $actual = @()
    for ($i = 0; $i -lt 2; $i++) {
        $h = (Get-FileHash -LiteralPath $Plan.Targets[$i] -Algorithm SHA256 -ErrorAction Stop).Hash
        if ($h -ne $installed[$i]) { throw '停止後に Qwen hook installed hash が変化しました' }
        $actual += $h
    }
    if ($actual[0] -eq $Plan.NewHash -and $actual[1] -eq $Plan.NewHash) { Write-Host 'Qwen hook は新 hash と一致するためコピーしません'; return }
    # 読み取った bytes 自体も固定 SHA に一致させる。
    $bytes = [IO.File]::ReadAllBytes($Plan.Source)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $bytesHash = ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '') } finally { $sha.Dispose() }
    if ($bytesHash -ne $Plan.NewHash) { throw 'Qwen hook source bytes が変化しました' }
    # 第1段階：両 target の旧 backup を先に作り hash 検証する。ここでは
    # target を一つも置換しない。片方の backup だけでは回復できない。
    for ($i = 0; $i -lt 2; $i++) {
        if ($actual[$i] -eq $Plan.NewHash) { continue }
        if ($actual[$i] -ne $Plan.OldHash) { throw 'Qwen hook installed hash が旧新いずれとも一致しません' }
        if (Test-Path -LiteralPath $Plan.Backups[$i]) {
            if ((Get-FileHash -LiteralPath $Plan.Backups[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook backup hash が変化しました' }
        } else {
            # 停止成功後に対象だけ portable backup に保存する。CreateNew は
            # 既存 backup を上書きしない。失敗時は marker/backup/stage を残す。
            [void](New-Item -ItemType Directory -Path $Plan.BackupRoot -Force -ErrorAction Stop)
            Assert-QwenHookNoReparseAncestor $Plan.Backups[$i]
            $oldBytes = [IO.File]::ReadAllBytes($Plan.Targets[$i])
            $oldSha = [Security.Cryptography.SHA256]::Create()
            try { $oldBytesHash = ([BitConverter]::ToString($oldSha.ComputeHash($oldBytes))).Replace('-', '') } finally { $oldSha.Dispose() }
            if ($oldBytesHash -ne $Plan.OldHash) { throw 'Qwen hook 旧 target bytes が一致しません' }
            $backupStream = [IO.File]::Open($Plan.Backups[$i], [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
            try { $backupStream.Write($oldBytes, 0, $oldBytes.Length); $backupStream.Flush($true) } finally { $backupStream.Dispose() }
            if ((Get-FileHash -LiteralPath $Plan.Backups[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook backup hash が一致しません' }
        }
    }
    # 両 backup の hash を改めて検証してから、初めて target を置換する。
    for ($i = 0; $i -lt 2; $i++) {
        if ($actual[$i] -eq $Plan.NewHash) { continue }
        if (-not (Test-Path -LiteralPath $Plan.Backups[$i] -PathType Leaf)) { throw 'Qwen hook backup がありません' }
        if ((Get-FileHash -LiteralPath $Plan.Backups[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook backup hash が一致しません' }
    }
    # 第2段階：stage/CreateNew/File.Replace で target を置換する。
    # 失敗時の stage は marker と共に残し、勝手に再試行・rollback しない。
    for ($i = 0; $i -lt 2; $i++) {
        if ($actual[$i] -eq $Plan.NewHash) { continue }
        if ($actual[$i] -ne $Plan.OldHash) { throw 'Qwen hook installed hash が旧新いずれとも一致しません' }
        if ((Get-FileHash -LiteralPath $Plan.Targets[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'コピー直前に Qwen hook installed hash が変化しました' }
        # destination と同じディレクトリで CreateNew。中断しても旧 hook は無傷。
        $stage = $Plan.Stages[$i]
        $stream = [IO.File]::Open($stage, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        try { $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
        if ((Get-FileHash -LiteralPath $stage -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw 'Qwen hook stage hash が一致しません' }
        if ((Get-FileHash -LiteralPath $Plan.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash -or
            (Get-FileHash -LiteralPath $Plan.Targets[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash -or
            (Get-FileHash -LiteralPath $Plan.Backups[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook 置換直前の hash が一致しません' }
        # Windows の同一 volume 上の File.Replace は既存 destination を原子的に置換する。
        # Windows PowerShell 5.1 は $null を空文字に変換するため NullString を明示する。
        [IO.File]::Replace($stage, $Plan.Targets[$i], [System.Management.Automation.Language.NullString]::Value)
        if ((Get-FileHash -LiteralPath $Plan.Targets[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw 'Qwen hook copy 後の hash が一致しません' }
    }
}
function Install-QwenHookOldAfterStop($Plan) {
    Import-QwenHookHelper
    foreach ($stage in $Plan.Stages) { Assert-QwenHookNoReparseAncestor $stage }
    foreach ($backup in $Plan.Backups) { Assert-QwenHookNoReparseAncestor $backup }
    foreach ($target in $Plan.Targets) { Assert-QwenHookRegularFile $target }
    if (@($Plan.Targets).Count -ne 2 -or @($Plan.Backups).Count -ne 2 -or @($Plan.Stages).Count -ne 2) { throw 'Qwen hook plan の対象数が不正です' }
    for ($i = 0; $i -lt 2; $i++) {
        $destHash = (Get-FileHash -LiteralPath $Plan.Targets[$i] -Algorithm SHA256 -ErrorAction Stop).Hash
        if ($destHash -eq $Plan.OldHash) { continue }
        if ($destHash -ne $Plan.NewHash) { throw 'Qwen hook の対象 hash が不明です' }
        if (-not (Test-Path -LiteralPath $Plan.Backups[$i] -PathType Leaf)) { throw 'Qwen hook 旧 backup がありません' }
        if ((Get-FileHash -LiteralPath $Plan.Backups[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook 旧 backup hash が一致しません' }
        $bytes = [IO.File]::ReadAllBytes($Plan.Backups[$i])
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $bytesHash = ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '') } finally { $sha.Dispose() }
        if ($bytesHash -ne $Plan.OldHash) { throw 'Qwen hook 旧 backup bytes が変化しました' }
        $stage = $Plan.Stages[$i]
        $stream = [IO.File]::Open($stage, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        try { $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
        if ((Get-FileHash -LiteralPath $stage -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook 復旧 stage hash が一致しません' }
        if ((Get-FileHash -LiteralPath $Plan.Targets[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash -or
            (Get-FileHash -LiteralPath $Plan.Backups[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook 復旧直前の hash が一致しません' }
        [IO.File]::Replace($stage, $Plan.Targets[$i], [System.Management.Automation.Language.NullString]::Value)
        if ((Get-FileHash -LiteralPath $Plan.Targets[$i] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.OldHash) { throw 'Qwen hook 復旧後の hash が一致しません' }
    }
}
function Assert-QwenAttestationRoutes($Config) {
    # 認証ヘッダーを付けない拒否応答で固定 route の到達性を確認する。
    # 重いモデル読取りや推論は発生させない。Qwen runtime の hash/nonce gate は
    # 別モジュール (qwen_image21_comfy_runtime) の責務で launcher は扱わない。
    $hostValue = [string](Get-RuntimeProperty $Config 'comfy_host' '127.0.0.1')
    $portValue = [int](Get-RuntimeProperty $Config 'comfy_port' 8188)
    if ($hostValue -notin @('127.0.0.1', 'localhost') -or $portValue -lt 1 -or $portValue -gt 65535) { throw 'Qwen route endpoint が不正です' }
    foreach ($route in @('/73-internal/ph3-image-roots', '/73-internal/h3-turbo-attestation', '/73-internal/h3-official-alias-attestation', '/73-internal/qwen-image21-roots')) {
        $status = 0
        try { $response = Invoke-WebRequest -Uri ('http://127.0.0.1:{0}{1}' -f $portValue, $route) -Method Post -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop; $status = [int]$response.StatusCode }
        catch { if ($null -ne $_.Exception.Response) { $status = [int]$_.Exception.Response.StatusCode } }
        if ($status -ne 403) { throw 'Qwen attestation route の応答を確認できません' }
    }
}
function Complete-QwenHookUpdate($Plan) {
    if ((Get-FileHash -LiteralPath $Plan.Targets[0] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash -or
        (Get-FileHash -LiteralPath $Plan.Targets[1] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash) { throw 'Qwen 完了時 installed hash が一致しません' }
    Clear-QwenHookMaintenance $Plan
}

function Get-QwenHookMaintenanceRecordPath($Plan) {
    return (Join-Path $Plan.MarkerRoot 'maintenance.json')
}

function ConvertTo-QwenHookCreationString($Value) {
    # maintenance 記録の creation_date を ISO-8601 文字列へ正規化する。
    # DateTime / DateTimeOffset 入力は 'o' 形式（精度・offset 込み）へ変換し、
    # 文字列入力はそのまま残す。ConvertTo-Json に DateTime を渡すと shell に
    # よって書式が変わる（Windows PowerShell 5.1 は /Date(...)/ 形式になる）
    # ため、JSON には常に ISO 文字列だけを書く。Qwen maintenance の狭い範囲
    # だけの処理で、他の保存経路は変えない。
    if ($null -eq $Value) { return '' }
    if ($Value -is [DateTimeOffset]) { return $Value.ToString('o') }
    if ($Value -is [DateTime]) { return ([DateTimeOffset]$Value).ToString('o') }
    return [string]$Value
}

function Save-QwenHookMaintenanceRecord($Plan, $Config, $State) {
    # 停止前の検証済み ownership を maintenance 記録に保持する。Restart-Comfy
    # は停止後に components.comfy=null を Save-State するため、state だけでは
    # 途中失敗からの回復に必要な旧 identity が失われる。記録は停止前の所有
    # 状態のみを保持し、外部/unowned/running process を回復が止める根拠にはしない。
    Import-QwenHookHelper
    $comfy = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'comfy' $null
    $identity = Get-RuntimeProperty $comfy 'root_identity' $null
    $root = [IO.Path]::GetFullPath([string](Get-RuntimeProperty $Config 'comfy_root' ''))
    $exe = [string](Get-RuntimeProperty $comfy 'launcher_executable' '')
    if ($null -eq $comfy -or (Get-RuntimeProperty $comfy 'owned' $false) -isnot [bool] -or -not $comfy.owned -or
        [string](Get-RuntimeProperty $comfy 'status' '') -notin @('starting','running') -or
        [int](Get-RuntimeProperty $comfy 'root_pid' 0) -le 0 -or
        [int](Get-RuntimeProperty $comfy 'pid' 0) -ne [int](Get-RuntimeProperty $comfy 'root_pid' 0) -or
        $null -eq $identity -or [int](Get-RuntimeProperty $identity 'pid' 0) -ne [int](Get-RuntimeProperty $comfy 'root_pid' 0) -or
        -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $identity 'executable' '') -or
        -not [string](Get-RuntimeProperty $identity 'command_line' '') -or
        [string](Get-RuntimeProperty $comfy 'marker' '') -ne $root -or [string](Get-RuntimeProperty $comfy 'root' '') -ne $root -or
        $exe -ne (Join-Path $root 'python_embeded/python.exe') -or
        [string](Get-RuntimeProperty $identity 'executable' '') -ne $exe -or
        [string](Get-RuntimeProperty $identity 'command_line' '') -notmatch '(?i)ComfyUI[\\/]main\.py' -or
        -not $exe.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase) -or
        @(Get-RuntimeProperty $comfy 'tree_identities' @()).Count -eq 0) { throw 'Qwen hook maintenance 記録に対象の所有 identity を保存できません' }
    # tree の各 entry も root と同じ ISO 文字列へ正規化する。entry 自体は
    # 形を保ったまま写し、呼出側の state は変えない（DateTime 入力は
    # Load-State の往復で生じる）。
    $treeIdentities = @()
    foreach ($entry in @(Get-RuntimeProperty $comfy 'tree_identities' @())) {
        if ($null -eq $entry) { $treeIdentities += $null; continue }
        $treeCreation = ConvertTo-QwenHookCreationString (Get-RuntimeProperty $entry 'creation_date' '')
        if ($entry -is [Collections.IDictionary]) {
            $treeCopy = [ordered]@{}
            foreach ($key in @($entry.Keys)) { $treeCopy[$key] = $entry[$key] }
            $treeCopy['creation_date'] = $treeCreation
            $treeIdentities += $treeCopy
        } else {
            $treeCopy = $entry.PSObject.Copy()
            $treeCopy.creation_date = $treeCreation
            $treeIdentities += $treeCopy
        }
    }
    $record = [pscustomobject]@{
        version=1; kind='qwen-hook-maintenance'
        launcher_id=[string](Get-RuntimeProperty $Config 'launcher_id' '')
        comfy_root=$root; comfy_host=[string](Get-RuntimeProperty $Config 'comfy_host' '127.0.0.1'); comfy_port=[int](Get-RuntimeProperty $Config 'comfy_port' 8188)
        root_pid=[int](Get-RuntimeProperty $comfy 'root_pid' 0); launcher_pid=[int](Get-RuntimeProperty $comfy 'launcher_pid' 0)
        launcher_executable=$exe; launcher_variant=[string](Get-RuntimeProperty $comfy 'launcher_variant' ''); launcher_marker=[string](Get-RuntimeProperty $comfy 'launcher_marker' '')
        marker=[string](Get-RuntimeProperty $comfy 'marker' ''); root=[string](Get-RuntimeProperty $comfy 'root' '')
        status=[string](Get-RuntimeProperty $comfy 'status' '')
        root_identity=[pscustomobject]@{
            pid=[int](Get-RuntimeProperty $identity 'pid' 0)
            # creation_date は ISO 文字列へ正規化して置く。DateTime のまま
            # ConvertTo-Json へ渡すと shell によって書式が変わり（5.1 は
            # /Date(...)/ 形式）、[string] はカルチャ形式へ変えて精度・
            # offset を落とす。文字列入力はそのまま残す。
            creation_date=(ConvertTo-QwenHookCreationString (Get-RuntimeProperty $identity 'creation_date' ''))
            executable=[string](Get-RuntimeProperty $identity 'executable' '')
            command_line=[string](Get-RuntimeProperty $identity 'command_line' '')
        }
        tree_identities=$treeIdentities
        maintenance_marker=$Plan.Marker
        created_utc=([DateTime]::UtcNow.ToString('o'))
    }
    $recordPath = Get-QwenHookMaintenanceRecordPath $Plan
    Assert-QwenHookNoReparseAncestor $recordPath
    [void](New-Item -ItemType Directory -Path $Plan.MarkerRoot -Force -ErrorAction Stop)
    $json = $record | ConvertTo-Json -Depth 6
    $stream = [IO.File]::Open($recordPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $bytes = [Text.Encoding]::UTF8.GetBytes($json); $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
}

function Get-QwenHookMaintenanceCreationValues($RawText) {
    # maintenance 記録の creation_date を、raw JSON の構造から path ごとに
    # 取り出す。ConvertFrom-Json は ISO 文字列を DateTime へ変えて精度・
    # offset を落とすため、date 取得には使わない。shell に応じて利用可能な
    # 既存の構造parserを選ぶ（5.1 は標準 .NET JavaScriptSerializer、
    # 6 以降は標準 System.Text.Json）。新依存の install はしない。
    # root_identity.creation_date と tree_identities[i].creation_date の
    # それぞれについて JSON 型が文字列であることを確認し、デコードした値を
    # 返す。property 順・escape・別階層の同名 key には依存しない。ISO 形式
    # は必須にせず、既存の文字列表現（culture 形式など）はそのまま返す。
    # 欠落・非文字列・構造不正は拒否する。既存 Load-State は変更しない。
    if ($PSVersionTable.PSVersion.Major -ge 6) {
        $doc = [System.Text.Json.JsonDocument]::Parse($RawText)
        try {
            # TryGetProperty は [ref] の out 引数と overload の組合せで
            # PowerShell の overload 解決が失敗するため使わない。単一の
            # string 引数を持つ GetProperty を使い、欠落は catch で拒否する。
            try { $rootElement = $doc.RootElement.GetProperty('root_identity') } catch { throw 'Qwen hook maintenance 記録が不正です' }
            if ($rootElement.ValueKind -ne [System.Text.Json.JsonValueKind]::Object) { throw 'Qwen hook maintenance 記録が不正です' }
            try { $rootCreation = $rootElement.GetProperty('creation_date') } catch { throw 'Qwen hook maintenance 記録が不正です' }
            if ($rootCreation.ValueKind -ne [System.Text.Json.JsonValueKind]::String) { throw 'Qwen hook maintenance 記録が不正です' }
            try { $treeElement = $doc.RootElement.GetProperty('tree_identities') } catch { throw 'Qwen hook maintenance 記録が不正です' }
            if ($treeElement.ValueKind -ne [System.Text.Json.JsonValueKind]::Array) { throw 'Qwen hook maintenance 記録が不正です' }
            $treeValues = @()
            foreach ($item in $treeElement.EnumerateArray()) {
                if ($item.ValueKind -ne [System.Text.Json.JsonValueKind]::Object) { throw 'Qwen hook maintenance 記録が不正です' }
                try { $itemCreation = $item.GetProperty('creation_date') } catch { throw 'Qwen hook maintenance 記録が不正です' }
                if ($itemCreation.ValueKind -ne [System.Text.Json.JsonValueKind]::String) { throw 'Qwen hook maintenance 記録が不正です' }
                $treeValues += $itemCreation.GetString()
            }
            return @{ Root = $rootCreation.GetString(); Tree = $treeValues }
        } finally {
            if ($null -ne $doc) { $doc.Dispose() }
        }
    } else {
        Add-Type -AssemblyName System.Web.Extensions -ErrorAction Stop
        $serializer = New-Object System.Web.Script.Serialization.JavaScriptSerializer -ErrorAction Stop
        $parsed = $serializer.DeserializeObject($RawText)
        $parsedDict = $parsed -as [Collections.IDictionary]
        if ($null -eq $parsedDict) { throw 'Qwen hook maintenance 記録が不正です' }
        if ('root_identity' -notin @($parsedDict.Keys)) { throw 'Qwen hook maintenance 記録が不正です' }
        $rootElement = $parsedDict['root_identity'] -as [Collections.IDictionary]
        if ($null -eq $rootElement -or 'creation_date' -notin @($rootElement.Keys)) { throw 'Qwen hook maintenance 記録が不正です' }
        $rootCreation = $rootElement['creation_date']
        if ($rootCreation -isnot [string]) { throw 'Qwen hook maintenance 記録が不正です' }
        if ('tree_identities' -notin @($parsedDict.Keys)) { throw 'Qwen hook maintenance 記録が不正です' }
        $treeElement = $parsedDict['tree_identities']
        if ($treeElement -isnot [System.Collections.IList]) { throw 'Qwen hook maintenance 記録が不正です' }
        $treeValues = @()
        foreach ($item in $treeElement) {
            $itemDict = $item -as [Collections.IDictionary]
            if ($null -eq $itemDict -or 'creation_date' -notin @($itemDict.Keys)) { throw 'Qwen hook maintenance 記録が不正です' }
            $itemCreation = $itemDict['creation_date']
            if ($itemCreation -isnot [string]) { throw 'Qwen hook maintenance 記録が不正です' }
            $treeValues += $itemCreation
        }
        return @{ Root = $rootCreation; Tree = $treeValues }
    }
}

function Get-QwenHookMaintenanceRecord($Plan) {
    # maintenance 記録を disk から fresh に読み直し、schema と plan との
    # 一致を検証する。所有の再検証は呼出側（境界関数）が行う。
    Import-QwenHookHelper
    $recordPath = Get-QwenHookMaintenanceRecordPath $Plan
    Assert-QwenHookNoReparseAncestor $recordPath
    if (-not (Test-Path -LiteralPath $recordPath -PathType Leaf)) { throw 'Qwen hook maintenance 記録がありません' }
    Assert-QwenHookRegularFile $recordPath
    # ConvertFrom-Json は shell によって ISO-8601 らしい文字列を DateTime へ
    # 変換する（Windows PowerShell 5.1 には -DateKind が無く、変換後の
    # [string] はカルチャ形式になる）。creation_date は構造parserで raw
    # JSON から path ごとに取り出す。ConvertFrom-Json は他field用に残し、
    # date 取得だけを構造解析で行う（正規表現の一覧・出現順・件数一致に
    # よる割当てはしない）。JSON 型が文字列であることを確認し、デコード
    # した値を同じ root/tree 要素へ戻す。ISO 形式は必須にせず、既存の
    # 文字列表現（culture 形式など）はそのまま保持する。TryParse は対応
    # 関係・精度保持の証明にならないため使わない。
    $rawText = [IO.File]::ReadAllText($recordPath)
    $record = $rawText | ConvertFrom-Json -ErrorAction Stop
    $creationValues = Get-QwenHookMaintenanceCreationValues $rawText
    $treeCreationEntries = @(Get-RuntimeProperty $record 'tree_identities' @())
    if ($creationValues.Tree.Count -ne $treeCreationEntries.Count) { throw 'Qwen hook maintenance 記録が不正です' }
    $record.root_identity.creation_date = $creationValues.Root
    for ($treeCreationIndex = 0; $treeCreationIndex -lt $creationValues.Tree.Count; $treeCreationIndex++) {
        $record.tree_identities[$treeCreationIndex].creation_date = $creationValues.Tree[$treeCreationIndex]
    }
    $recordIdentity = Get-RuntimeProperty $record 'root_identity' $null
    if ([int](Get-RuntimeProperty $record 'version' 0) -ne 1 -or [string](Get-RuntimeProperty $record 'kind' '') -ne 'qwen-hook-maintenance' -or
        -not [string](Get-RuntimeProperty $record 'launcher_id' '') -or
        [string](Get-RuntimeProperty $record 'comfy_root' '') -eq '' -or
        [IO.Path]::GetFullPath([string](Get-RuntimeProperty $record 'comfy_root' '')) -ne [IO.Path]::GetFullPath($Plan.ComfyRoot) -or
        [string](Get-RuntimeProperty $record 'maintenance_marker' '') -ne $Plan.Marker -or
        [int](Get-RuntimeProperty $record 'root_pid' 0) -le 0 -or
        $null -eq $recordIdentity -or
        -not [string](Get-RuntimeProperty $recordIdentity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $recordIdentity 'executable' '') -or
        -not [string](Get-RuntimeProperty $recordIdentity 'command_line' '') -or
        @(Get-RuntimeProperty $record 'tree_identities' @()).Count -eq 0) { throw 'Qwen hook maintenance 記録が不正です' }
    return $record
}

function Clear-QwenHookMaintenance($Plan) {
    # 記録を先に除去し、次に marker を除去する。記録の除去に失敗したら
    # marker は残し、起動 guard が未確定として止める。
    Import-QwenHookHelper
    $recordPath = Get-QwenHookMaintenanceRecordPath $Plan
    Assert-QwenHookNoReparseAncestor $recordPath
    if (Test-Path -LiteralPath $recordPath) { Remove-Item -LiteralPath $recordPath -ErrorAction Stop }
    Assert-QwenHookNoReparseAncestor $Plan.Marker
    Remove-Item -LiteralPath $Plan.Marker -ErrorAction Stop
}

function Assert-QwenHookOldRecoveryComplete($Plan) {
    Import-QwenHookHelper
    if ((Get-QwenHookRecoveryCompletionState $Plan) -ne 'Recovered') { throw 'Qwen hook 復旧が完了していません' }
}
function Assert-QwenHookOldRecoveryFiles($Plan) {
    $marker = Join-Path $RepoRoot '.runtime/qwen-image21-hook-maintenance/in-progress.marker'
    if ($Plan.Marker -ne $marker) { throw 'Qwen 復旧 marker が不正です' }
    if ((Get-RuntimeProperty $Plan 'Mode' '') -ne 'old-recovery') { throw 'Qwen hook 復旧 plan ではありません' }
    Import-QwenHookHelper
    if ((Get-QwenHookRecoveryState $Plan) -ne 'Recover') { throw 'Qwen hook 復旧の事前検証に失敗しました' }
}
function Assert-QwenHookOldRecoveryBoundary($Plan, $Config, $State) {
    Assert-QwenHookOldRecoveryFiles $Plan
    if ([int](Get-RuntimeProperty $Config 'comfy_port' 0) -ne 8188 -or [string](Get-RuntimeProperty $Config 'comfy_host' '') -notin @('127.0.0.1','localhost')) { throw '復旧 endpoint が不正です' }
    $id = [string](Get-RuntimeProperty $Config 'launcher_id' '')
    $root = [IO.Path]::GetFullPath([string](Get-RuntimeProperty $Config 'comfy_root' ''))
    if (-not $id -or [string](Get-RuntimeProperty $State 'launcher_id' '') -ne $id) { throw '保存された所有 identity が不正です' }
    $c = Get-RuntimeProperty (Get-RuntimeProperty $State 'components' $null) 'comfy' $null
    if ($null -ne $c) {
        $identity = Get-RuntimeProperty $c 'root_identity' $null
        $pidValue = [int](Get-RuntimeProperty $c 'root_pid' 0)
        $launcherPid = [int](Get-RuntimeProperty $c 'launcher_pid' 0)
        $exe = [string](Get-RuntimeProperty $c 'launcher_executable' '')
        if ((Get-RuntimeProperty $c 'owned' $false) -isnot [bool] -or -not $c.owned -or
            [string](Get-RuntimeProperty $c 'status' '') -notin @('starting','running') -or
            $pidValue -le 0 -or $launcherPid -le 0 -or [int](Get-RuntimeProperty $c 'pid' 0) -ne $pidValue -or
            [int](Get-RuntimeProperty $identity 'pid' 0) -ne $pidValue -or
            -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
            -not [string](Get-RuntimeProperty $identity 'command_line' '') -or
            [string](Get-RuntimeProperty $c 'marker' '') -ne $root -or [string](Get-RuntimeProperty $c 'root' '') -ne $root -or
            $launcherPid -ne $pidValue -or [string](Get-RuntimeProperty $c 'launcher_variant' '') -ne 'run_nvidia_gpu.bat' -or
            $exe -ne (Join-Path $root 'python_embeded/python.exe') -or [string](Get-RuntimeProperty $identity 'executable' '') -ne $exe -or
            [string](Get-RuntimeProperty $identity 'command_line' '') -notmatch '(?i)ComfyUI[\\/]main\.py' -or
            [string](Get-RuntimeProperty $c 'launcher_marker' '') -ne $exe -or
            -not $exe.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) { throw '保存された所有 identity が不正です' }
        Assert-H3AliasSafePath $exe
        $pids = @($pidValue, $launcherPid)
        $tree = @(Get-RuntimeProperty $c 'tree_identities' @())
        if ($tree.Count -eq 0) { throw '保存された process tree がありません' }
        $rootEntries = 0
        foreach ($entry in $tree) {
            $p = [int](Get-RuntimeProperty $entry 'pid' 0)
            if ($p -le 0 -or -not [string](Get-RuntimeProperty $entry 'creation_date' '') -or -not [string](Get-RuntimeProperty $entry 'executable' '')) { throw '保存された子 identity が不正です' }
            if ($p -eq $pidValue -and [string]$entry.creation_date -eq [string]$identity.creation_date -and [string]$entry.executable -eq $exe) { $rootEntries++ }
            $pids += $p
        }
        if ($rootEntries -ne 1) { throw '保存された root tree identity が不正です' }
    } else {
        # state の comfy が null（Restart-Comfy の停止後 Save-State で失われた
        # 場合）は、停止前に保存した maintenance 記録を fresh に読み直し、
        # state 経路と同じ所有条件で検証する。記録は停止前の所有状態のみを
        # 保持し、ここでは旧 process の停止を再検証する。外部/unowned/
        # running process を回復が止める根拠にはしない。
        $record = Get-QwenHookMaintenanceRecord $Plan
        $identity = Get-RuntimeProperty $record 'root_identity' $null
        $pidValue = [int](Get-RuntimeProperty $record 'root_pid' 0)
        $launcherPid = [int](Get-RuntimeProperty $record 'launcher_pid' 0)
        $exe = [string](Get-RuntimeProperty $record 'launcher_executable' '')
        if ([string](Get-RuntimeProperty $record 'launcher_id' '') -ne $id -or
            [int](Get-RuntimeProperty $record 'comfy_port' 0) -ne 8188 -or [string](Get-RuntimeProperty $record 'comfy_host' '') -notin @('127.0.0.1','localhost') -or
            [string](Get-RuntimeProperty $record 'status' '') -notin @('starting','running') -or
            $pidValue -le 0 -or $launcherPid -le 0 -or $launcherPid -ne $pidValue -or
            [int](Get-RuntimeProperty $identity 'pid' 0) -ne $pidValue -or
            -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
            -not [string](Get-RuntimeProperty $identity 'command_line' '') -or
            [string](Get-RuntimeProperty $record 'marker' '') -ne $root -or [string](Get-RuntimeProperty $record 'root' '') -ne $root -or
            [string](Get-RuntimeProperty $record 'launcher_variant' '') -ne 'run_nvidia_gpu.bat' -or
            $exe -ne (Join-Path $root 'python_embeded/python.exe') -or [string](Get-RuntimeProperty $identity 'executable' '') -ne $exe -or
            [string](Get-RuntimeProperty $identity 'command_line' '') -notmatch '(?i)ComfyUI[\\/]main\.py' -or
            [string](Get-RuntimeProperty $record 'launcher_marker' '') -ne $exe -or
            -not $exe.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) { throw '保存された所有 identity が不正です' }
        Assert-H3AliasSafePath $exe
        $pids = @($pidValue, $launcherPid)
        $tree = @(Get-RuntimeProperty $record 'tree_identities' @())
        if ($tree.Count -eq 0) { throw '保存された process tree がありません' }
        $rootEntries = 0
        foreach ($entry in $tree) {
            $p = [int](Get-RuntimeProperty $entry 'pid' 0)
            if ($p -le 0 -or -not [string](Get-RuntimeProperty $entry 'creation_date' '') -or -not [string](Get-RuntimeProperty $entry 'executable' '')) { throw '保存された子 identity が不正です' }
            if ($p -eq $pidValue -and [string]$entry.creation_date -eq [string]$identity.creation_date -and [string]$entry.executable -eq $exe) { $rootEntries++ }
            $pids += $p
        }
        if ($rootEntries -ne 1) { throw '保存された root tree identity が不正です' }
    }
    foreach ($p in ($pids | Select-Object -Unique)) {
        if (@(Get-CimInstance Win32_Process -Filter "ProcessId=$p" -ErrorAction Stop).Count -ne 0) { throw '保存 PID が使用中です' }
    }
    if (@(Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { [int]$_.LocalPort -eq 8188 }).Count -ne 0) { throw '復旧 port が使用中です' }
    Assert-H3OldRecoveryAdmission $Config (Get-PythonPath)
    Assert-StartNotCanceled
}
function Recover-ComfyQwenImage21Old {
    Assert-StartNotCanceled
    $config = Get-Config
    $state = Load-State
    $root = [IO.Path]::GetFullPath([string]$config.comfy_root)
    Import-QwenHookHelper
    $plan = New-QwenHookRecoveryPlan $RepoRoot $root
    Assert-QwenHookOldRecoveryBoundary $plan $config $state
    # state.comfy が null の境界（停止直後の停止失敗時）では、実在する旧 PID
    # を境界検証済みの maintenance 記録から取得する。保存されていない
    # 直接アクセスは StrictMode 下で停止する。
    $oldPid = 0
    $stateComponents = Get-RuntimeProperty $state 'components' $null
    if ($null -ne $stateComponents) {
        $stateComfy = Get-RuntimeProperty $stateComponents 'comfy' $null
        if ($null -ne $stateComfy) {
            $oldPid = [int](Get-RuntimeProperty $stateComfy 'root_pid' (Get-RuntimeProperty $stateComfy 'pid' 0))
        }
    }
    if ($oldPid -le 0) {
        $oldRecord = Get-QwenHookMaintenanceRecord $plan
        $oldPid = [int](Get-RuntimeProperty $oldRecord 'root_pid' 0)
    }
    if ($oldPid -le 0) {
        throw '旧 Comfy プロセスの PID が取得できませんでした'
    }
    Install-QwenHookOldAfterStop $plan
    # 旧版への復旧が完了してから起動する。混在のまま Ensure-Comfy へ進まない。
    Assert-QwenHookOldRecoveryComplete $plan
    Ensure-Comfy $config $state $null $plan
    Save-State $state
    $comfy = Get-RuntimeProperty (Get-RuntimeProperty $state 'components' $null) 'comfy' $null
    $freshPid = [int](Get-RuntimeProperty $comfy 'root_pid' 0)
    $freshIdentity = Get-RuntimeProperty $comfy 'root_identity' $null
    if ((Get-RuntimeProperty $comfy 'owned' $false) -isnot [bool] -or -not $comfy.owned -or
        $freshPid -le 0 -or $freshPid -eq $oldPid -or [int](Get-RuntimeProperty $comfy 'pid' 0) -ne $freshPid -or
        [int](Get-RuntimeProperty $freshIdentity 'pid' 0) -ne $freshPid -or
        -not [string](Get-RuntimeProperty $freshIdentity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $freshIdentity 'executable' '') -or
        -not [string](Get-RuntimeProperty $freshIdentity 'command_line' '') -or
        [string](Get-RuntimeProperty $comfy 'marker' '') -ne $root -or
        $null -eq (Get-ManagedProcess $comfy)) { throw '復旧後の所有 identity が不正です' }
    Wait-H3ComfyHealth $config $state
    foreach ($route in @('/73-internal/ph3-image-roots','/73-internal/h3-turbo-attestation','/73-internal/h3-official-alias-attestation')) {
        $status = 0
        try { $response = Invoke-WebRequest -Uri ('http://127.0.0.1:8188' + $route) -Method Post -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop; $status = [int]$response.StatusCode }
        catch { if ($null -ne $_.Exception.Response) { $status = [int]$_.Exception.Response.StatusCode } }
        if ($status -ne 403) { throw '旧 Qwen route が不正です' }
    }
    Assert-ComfyQueueIdle $config
    Assert-H3OldRecoveryAdmission $config (Get-PythonPath)
    Assert-QwenHookOldRecoveryComplete $plan
    if ($null -eq (Get-ManagedProcess $comfy)) { throw '復旧後の所有 identity が変化しました' }
    Clear-QwenHookMaintenance $plan
    Write-ControlSurface $config $state
}

function Recover-ComfyH3Old {
    Assert-StartNotCanceled
    $config = Get-Config
    $state = Load-State
    $root = [IO.Path]::GetFullPath([string]$config.comfy_root)
    $plan = [pscustomobject]@{
        Mode='old-recovery'; Marker=(Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance/in-progress.marker')
        Source=(Join-Path $RepoRoot 'packages/generation_studio/h3_turbo_attestation_legacy.py')
        Destination=(Join-Path $root 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py')
        Backup=(Join-Path $root 'ComfyUI/backup/73-h3-hook-lifecycle-20261105/hook-old.py')
        HookStage=(Join-Path $root 'ComfyUI/custom_nodes/73_h3_turbo_attestation/.__73_h3_hook_stage')
        OldHash='F9CB9CA8D3E36CCB691C402139E09D119599130C0B496A664704F8B59AD535D1'
        NewHash='DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0'
        AliasPlan=(Initialize-H3AliasUpdate $config)
    }
    Assert-H3OldRecoveryBoundary $plan $config $state
    $oldPid = [int]$state.components.comfy.root_pid
    Ensure-Comfy $config $state $plan
    Save-State $state
    $comfy = Get-RuntimeProperty (Get-RuntimeProperty $state 'components' $null) 'comfy' $null
    $freshPid = [int](Get-RuntimeProperty $comfy 'root_pid' 0)
    $freshIdentity = Get-RuntimeProperty $comfy 'root_identity' $null
    if ((Get-RuntimeProperty $comfy 'owned' $false) -isnot [bool] -or -not $comfy.owned -or
        $freshPid -le 0 -or $freshPid -eq $oldPid -or [int](Get-RuntimeProperty $comfy 'pid' 0) -ne $freshPid -or
        [int](Get-RuntimeProperty $freshIdentity 'pid' 0) -ne $freshPid -or
        -not [string](Get-RuntimeProperty $freshIdentity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $freshIdentity 'executable' '') -or
        -not [string](Get-RuntimeProperty $freshIdentity 'command_line' '') -or
        [string](Get-RuntimeProperty $comfy 'marker' '') -ne $root -or
        $null -eq (Get-ManagedProcess $comfy)) { throw '復旧後の所有 identity が不正です' }
    Wait-H3ComfyHealth $config $state
    foreach ($route in @('/73-internal/ph3-image-roots','/73-internal/h3-turbo-attestation')) {
        $status = 0
        try { $response = Invoke-WebRequest -Uri ('http://127.0.0.1:8188' + $route) -Method Post -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop; $status = [int]$response.StatusCode }
        catch { if ($null -ne $_.Exception.Response) { $status = [int]$_.Exception.Response.StatusCode } }
        if ($status -ne 403) { throw '旧 H3 route が不正です' }
    }
    Assert-ComfyQueueIdle $config
    Assert-H3OldRecoveryAdmission $config (Get-PythonPath)
    Assert-H3OldRecoveryFiles $plan
    if ($null -eq (Get-ManagedProcess $comfy)) { throw '復旧後の所有 identity が変化しました' }
    Remove-Item -LiteralPath $plan.Marker -ErrorAction Stop
    Write-ControlSurface $config $state
}

function Restart-Comfy([switch]$UpdateHook, [switch]$UpdateQwenHook) {
    Assert-StartNotCanceled
    Assert-H3HookStartAllowed
    Assert-QwenHookStartAllowed
    if ($UpdateHook -and $UpdateQwenHook) { throw 'H3 更新と Qwen 更新の同時指定はできません' }
    $config = Get-Config
    $expectedDisableCompiler = Get-ComfyDisableCompiler $config
    $state = Load-State
    $launcherId = [string](Get-RuntimeProperty $config 'launcher_id' '')
    if ($null -eq $state -or -not $launcherId -or
        [string](Get-RuntimeProperty $state 'launcher_id' '') -ne $launcherId) {
        throw 'ComfyUI再起動対象のlauncher所有者を確認できません'
    }
    $components = Get-RuntimeProperty $state 'components' $null
    $comfy = Get-RuntimeProperty $components 'comfy' $null
    $owned = Get-RuntimeProperty $comfy 'owned' $false
    $identity = Get-RuntimeProperty $comfy 'root_identity' $null
    $rootPid = [int](Get-RuntimeProperty $comfy 'root_pid' (Get-RuntimeProperty $comfy 'pid' 0))
    $marker = [string](Get-RuntimeProperty $comfy 'marker' '')
    $expectedRoot = [IO.Path]::GetFullPath([string](Get-RuntimeProperty $config 'comfy_root' ''))
    if ($null -eq $comfy -or $owned -isnot [bool] -or -not $owned -or
        [string](Get-RuntimeProperty $comfy 'status' '') -eq 'external' -or
        $rootPid -le 0 -or $null -eq $identity -or
        [int](Get-RuntimeProperty $identity 'pid' 0) -ne $rootPid -or
        [int](Get-RuntimeProperty $comfy 'pid' 0) -ne $rootPid -or
        -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $identity 'executable' '') -or
        -not [string](Get-RuntimeProperty $identity 'command_line' '') -or
        $marker -ne $expectedRoot -or
        $null -eq (Get-ManagedProcess $comfy)) {
        throw 'ComfyUI再起動対象の所有identityを確認できません。外部processは停止しません'
    }
    try {
        # 再起動前に補助設定を生成・検証する。通常startのoptional継続とは分け、
        # 不正な明示設定で現行ComfyUIを先に停止しない。
        $validatedSupplementaryConfig = New-ComfySupplementaryPathsConfig $config
    } catch {
        throw 'ComfyUI補助モデルパス設定が不正なため、再起動を中止しました'
    }
    if ($expectedDisableCompiler -and $null -eq $validatedSupplementaryConfig) {
        throw 'comfy_disable_compilerにはWorkbench管理のportable Python起動経路が必要です'
    }
    $hookPlan = $null
    $aliasPlan = $null
    if ($UpdateHook) {
        $hookPlan = Initialize-H3HookUpdate $config
        $aliasPlan = Initialize-H3AliasUpdate $config
        $hookPlan | Add-Member -NotePropertyName AliasPlan -NotePropertyValue $aliasPlan
        $observedStatus = Get-ControlComponentStatus 'comfy' $comfy $config
        if ([string]$observedStatus.status -ne 'running' -or [string]$observedStatus.ownership -ne 'owned') { throw 'H3 更新前 ComfyUI は起動中または状態不明です' }
        Assert-H3ComfyReady $config $comfy
    }
    $qwenPlan = $null
    if ($UpdateQwenHook) {
        Import-QwenHookHelper
        $qwenPlan = New-QwenHookProductionPlan $RepoRoot ([IO.Path]::GetFullPath([string]$config.comfy_root))
        $qwenPlanState = Get-QwenHookPlanState $qwenPlan
        if ($qwenPlanState -eq 'NoOp') { Write-Host 'Qwen hook は既に新 hash です。更新は不要のため停止・コピー・再起動しません'; return }
        if ($qwenPlanState -ne 'Update') { throw 'Qwen hook の対象 hash が不明または不一致です' }
        $observedStatus = Get-ControlComponentStatus 'comfy' $comfy $config
        if ([string]$observedStatus.status -ne 'running' -or [string]$observedStatus.ownership -ne 'owned') { throw 'Qwen 更新前 ComfyUI は起動中または状態不明です' }
        Assert-H3ComfyReady $config $comfy
    }
    $python = Get-PythonPath
    Assert-ComfyRestartIdle $config $python
    Assert-StartNotCanceled
    if ($UpdateHook) {
        if ($null -eq (Get-ManagedProcess $comfy)) { throw '停止直前の ComfyUI ownership が変化しました' }
        Begin-H3HookUpdate $hookPlan
    }
    if ($UpdateQwenHook) {
        if ($null -eq (Get-ManagedProcess $comfy)) { throw '停止直前の ComfyUI ownership が変化しました' }
        Begin-QwenHookUpdate $qwenPlan
        Save-QwenHookMaintenanceRecord $qwenPlan $config $state
    }
    $script:H3MaintenancePhase = 'stop_component'
    if ($UpdateQwenHook) { $script:QwenHookMaintenancePhase = 'stop_component' }
    Stop-Component 'comfy' $comfy
    if ($UpdateHook) {
        $script:H3MaintenancePhase = 'confirm_stopped'
        $remaining = @(Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction Stop)
        if ($remaining.Count -ne 0) { throw '停止後 PID が残存または再利用されています。H3 copy は実施しません' }
        if (@(Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { [int]$_.LocalPort -eq [int]$config.comfy_port }).Count -ne 0) { throw '停止後 listener が残存しています。H3 copy は実施しません' }
    }
    if ($UpdateQwenHook) {
        $script:QwenHookMaintenancePhase = 'confirm_stopped'
        $remaining = @(Get-CimInstance Win32_Process -Filter "ProcessId=$rootPid" -ErrorAction Stop)
        if ($remaining.Count -ne 0) { throw '停止後 PID が残存または再利用されています。Qwen copy は実施しません' }
        if (@(Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { [int]$_.LocalPort -eq [int]$config.comfy_port }).Count -ne 0) { throw '停止後 listener が残存しています。Qwen copy は実施しません' }
    }
    $script:H3MaintenancePhase = 'save_stopped_state'
    if ($UpdateQwenHook) { $script:QwenHookMaintenancePhase = 'save_stopped_state' }
    Set-RuntimeProperty $components 'comfy' $null
    Save-State $state
    if ($UpdateHook) {
        $script:H3MaintenancePhase = 'install_hook'
        Install-H3HookAfterStop $hookPlan
        $script:H3MaintenancePhase = 'install_alias'
        Install-H3AliasAfterStop $aliasPlan
        Assert-H3AliasSources $aliasPlan
        Assert-H3AliasPackage $aliasPlan $aliasPlan.Destination
    }
    if ($UpdateQwenHook) {
        $script:QwenHookMaintenancePhase = 'install_hook'
        Install-QwenHookAfterStop $qwenPlan
    }
    Assert-StartNotCanceled
    if ($UpdateHook) { Ensure-Comfy $config $state $hookPlan } elseif ($UpdateQwenHook) { Ensure-Comfy $config $state $null $qwenPlan } else { Ensure-Comfy $config $state }
    Save-State $state
    $restarted = Get-RuntimeProperty (Get-RuntimeProperty $state 'components' $null) 'comfy' $null
    $restartedIdentity = Get-RuntimeProperty $restarted 'root_identity' $null
    $restartedPid = [int](Get-RuntimeProperty $restarted 'root_pid' (Get-RuntimeProperty $restarted 'pid' 0))
    $restartedMarker = [string](Get-RuntimeProperty $restarted 'marker' '')
    $restartedStatus = [string](Get-RuntimeProperty $restarted 'status' '')
    if ($null -eq $restarted -or
        (Get-RuntimeProperty $restarted 'owned' $false) -isnot [bool] -or
        -not [bool](Get-RuntimeProperty $restarted 'owned' $false) -or
        $restartedStatus -notin @('starting', 'running') -or
        $restartedPid -le 0 -or $null -eq $restartedIdentity -or
        [int](Get-RuntimeProperty $restartedIdentity 'pid' 0) -ne $restartedPid -or
        [int](Get-RuntimeProperty $restarted 'pid' 0) -ne $restartedPid -or
        -not [string](Get-RuntimeProperty $restartedIdentity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $restartedIdentity 'executable' '') -or
        -not [string](Get-RuntimeProperty $restartedIdentity 'command_line' '') -or
        $restartedMarker -ne $expectedRoot -or
        $null -eq (Get-ManagedProcess $restarted)) {
        throw 'ComfyUI再起動後のowned live stateを確認できません'
    }
    $recordedDisableCompiler = Get-RuntimeProperty $restarted 'disable_comfy_compiler' $null
    if ($recordedDisableCompiler -isnot [bool] -or $recordedDisableCompiler -ne $expectedDisableCompiler) {
        throw 'ComfyUI再起動後のcompiler設定identityを確認できません'
    }
    if ($null -ne $validatedSupplementaryConfig) {
        $actualDisableCompiler = Test-ComfyDisableCompilerArgument ([string](Get-RuntimeProperty $restartedIdentity 'command_line' ''))
        if ($actualDisableCompiler -ne $expectedDisableCompiler) {
            throw 'ComfyUI再起動後のcompiler起動引数を確認できません'
        }
    }
    if ($UpdateHook) {
        Wait-H3ComfyHealth $config $state
        Assert-H3AttestationRoutes $config
        Assert-H3AliasSources $aliasPlan
        Assert-H3AliasPackage $aliasPlan $aliasPlan.Destination
        Complete-H3HookUpdate $hookPlan
    }
    if ($UpdateQwenHook) {
        Wait-H3ComfyHealth $config $state
        Assert-QwenAttestationRoutes $config
        Complete-QwenHookUpdate $qwenPlan
    }
    Write-ControlSurface $config $state
}

function Restart-Worker([string]$TargetProjectId = '') {
    Assert-StartNotCanceled
    $config = Get-Config
    $state = Load-State
    $launcherId = [string](Get-RuntimeProperty $config 'launcher_id' '')
    if ($null -eq $state -or -not $launcherId -or
        [string](Get-RuntimeProperty $state 'launcher_id' '') -ne $launcherId) {
        throw 'worker再起動対象のlauncher所有者を確認できません'
    }
    $worker = Get-RuntimeProperty $state.components 'worker' $null
    $identity = Get-RuntimeProperty $worker 'root_identity' $null
    $owned = Get-RuntimeProperty $worker 'owned' $false
    if ($null -eq $worker -or $owned -isnot [bool] -or -not $owned -or
        [string](Get-RuntimeProperty $worker 'marker' '') -ne 'apps.worker.main' -or
        $null -eq $identity -or [int](Get-RuntimeProperty $identity 'pid' 0) -le 0 -or
        [int](Get-RuntimeProperty $worker 'pid' 0) -ne [int](Get-RuntimeProperty $identity 'pid' 0) -or
        -not [string](Get-RuntimeProperty $identity 'creation_date' '') -or
        -not [string](Get-RuntimeProperty $identity 'executable' '') -or
        -not [string](Get-RuntimeProperty $identity 'command_line' '') -or
        $null -eq (Get-ManagedProcess $worker)) {
        throw 'worker再起動対象の起動時identityを確認できません'
    }
    $python = Get-PythonPath
    if (-not [string]::IsNullOrWhiteSpace($TargetProjectId)) {
        Assert-WorkerProjectMembership $config $TargetProjectId $python
    }
    Assert-WorkerQueueIdle $config $python -ForWorkerRestart
    Assert-StartNotCanceled
    Stop-Component 'worker' $worker
    # 旧worker停止成功を先にstateへ記録し、config保存失敗時もowned PIDを残さない。
    Set-RuntimeProperty $state.components 'worker' $null
    Save-State $state
    if (-not [string]::IsNullOrWhiteSpace($TargetProjectId)) {
        # 旧workerの停止成功後にだけtarget scopeを永続化する。
        $previousWorkerProjectId = [string](Get-RuntimeProperty $config 'worker_project_id' '')
        try {
            $config.worker_project_id = $TargetProjectId
            Protect-LocalFile $ConfigPath
            Write-JsonAtomic $ConfigPath $config
            Protect-LocalFile $ConfigPath
        } catch {
            $config.worker_project_id = $previousWorkerProjectId
            throw
        }
    }
    Assert-StartNotCanceled
    Ensure-Worker $config $python $state
    Save-State $state
    Write-ControlSurface $config $state
}

function Start-LocalApi {
    Ensure-Directories
    $config = Get-Config
    if (-not (Get-LocalDirectEnabled $config)) { throw 'local direct API is disabled by default; enable it explicitly before local-start' }
    $python = Get-PythonPath
    $old = Load-State
    $state = if ($old) { $old } else { New-State $config }
    Ensure-LocalApi $config $python $state
    Save-State $state
    Write-Output ("Local direct API is running on https://127.0.0.1:{0}" -f (Get-LocalApiPort $config))
}

function Stop-LocalApi {
    Ensure-Directories
    $state = Load-State
    if ($null -eq $state) {
        Write-Output 'Local direct API is not running (no runtime state)'
        return
    }
    $components = Get-RuntimeProperty $state 'components' $null
    $component = Get-RuntimeProperty $components 'local_api' $null
    if ($null -eq $component) {
        Write-Output 'Local direct API is not running'
        return
    }
    Stop-Component 'local_api' $component
    Set-RuntimeProperty $components 'local_api' $null
    $remaining = @('postgres', 'comfy', 'iib', 'api', 'direct_api', 'worker', 'caddy') | Where-Object {
        $candidate = Get-RuntimeProperty $components $_ $null
        $candidate -and [bool](Get-RuntimeProperty $candidate 'owned' $false)
    }
    if (@($remaining).Count -eq 0) {
        Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
    } else {
        Save-State $state
    }
    Write-Output 'Local direct API stopped; other owned services were left untouched'
}

function Start-All {
    Assert-H3HookStartAllowed
    Assert-QwenHookStartAllowed
    Ensure-Directories
    # Stop requests are cleared only by the lock-owning stop operation after
    # every owned process has been stopped.  Never delete this marker here:
    # doing so races with stop.bat between lock acquisition and this function.
    Assert-StartNotCanceled
    $config = New-Config
    $python = Get-PythonPath
    $pnpm = Get-PnpmPath
    $caddy = Get-CaddyPath
    if (-not $caddy) { throw 'Caddy was not found; run setup.bat before run.bat' }
    $dist = Ensure-FrontendBuild $pnpm
    Assert-StartNotCanceled
    $old = Load-State
    $state = if ($old) { $old } else { New-State $config }
    Write-Verbose 'start: postgres'
    Ensure-Postgres $config $state
    Assert-StartNotCanceled
    Save-State $state
    Write-Verbose 'start: migrations'
    Invoke-Migrations $config $python
    # Provision durable owner/service identities before API startup.  The
    # command emits only opaque IDs; secrets remain in the child environment
    # and the ignored runtime config, never in launcher output or logs.
    Invoke-Checked $python @('-m', 'apps.api.auth_bootstrap') (Get-ChildEnvironment $config $false) -CancelOnStopRequest
    Assert-StartNotCanceled
    Write-Verbose 'start: comfy'
    Ensure-Comfy $config $state
    Assert-StartNotCanceled
    Save-State $state
    Write-Verbose 'start: iib'
    Ensure-Iib $config $state
    Assert-StartNotCanceled
    Save-State $state
    Write-Verbose 'start: api'
    Ensure-Api $config $python $state
    Assert-StartNotCanceled
    Save-State $state
    # The credential-free direct entry is the normal way to use Studio.  It
    # is started on every run, independent of -NoBrowser/-NonInteractive.
    Write-Verbose 'start: direct_api'
    Ensure-DirectApi $config $python $state
    Assert-StartNotCanceled
    Save-State $state
    Write-Verbose 'start: worker'
    Ensure-Worker $config $python $state
    Assert-StartNotCanceled
    Save-State $state
    Write-Verbose 'start: caddy'
    Ensure-Caddy $config $caddy $dist $state
    Assert-StartNotCanceled
    $state.started_at = if ($old -and $old.started_at) { $old.started_at } else { [DateTime]::UtcNow.ToString('o') }
    Save-State $state
    $publicUrl = "https://$($config.site_host):$($config.caddy_port)"
    $browserUrl = Get-DirectEntryUrl $config
    Write-Host "Generation Studio is running at $browserUrl (no sign-in; Caddy HTTPS, trust the local CA on first use)"
    Write-Host "Authenticated public entry remains $publicUrl"
    # A non-interactive launch is also detached/CI-safe: do not open a browser
    # unless the operator selected the normal interactive path.  Explicit
    # -NoBrowser remains supported and continues to suppress it in either
    # mode.
    if (-not $NoBrowser -and -not $NonInteractive) {
        $browserEnvironment = Get-SanitizedChildEnvironment @{}
        $savedBrowserEnvironment = @{}
        try {
            foreach ($key in $browserEnvironment.Keys) {
                $savedBrowserEnvironment[$key] = [Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key, [string]$browserEnvironment[$key])
            }
            try { Start-Process $browserUrl | Out-Null } catch { }
        } finally {
            foreach ($key in $browserEnvironment.Keys) { [Environment]::SetEnvironmentVariable($key, $savedBrowserEnvironment[$key]) }
        }
    }
    return [pscustomobject]@{ config = $config; state = $state; public_url = $publicUrl; browser_url = $browserUrl }
}

function Show-Status {
    $config = if (Test-Path $ConfigPath) { Get-Config } else { $null }
    $state = Load-State
    if ($null -eq $state) {
        Write-ControlSurface $config $null 'Generation Studio is stopped'
        return
    }
    foreach ($name in @('postgres', 'comfy', 'iib', 'api', 'worker', 'caddy')) {
        $components = Get-RuntimeProperty $state 'components' $null
        $component = Get-RuntimeProperty $components $name $null
        # Keep the explicit PostgreSQL listener branch: status must remain
        # useful even if the state file is stale after an unclean shutdown.
        $live = if ($name -eq 'postgres' -and $config) { Test-Listening ([int]$config.database.port) '127.0.0.1' } elseif ($component -and $component.owned) { $null -ne (Get-ManagedProcess $component) } else { $false }
        $null = $live
    }
    Write-ControlSurface $config $state
}

$lock = $null
$startResult = $null
$controlLaunchAttempted = $false
$exitCode = 0
try {
    if (-not [string]::IsNullOrWhiteSpace($WorkerProjectId) -and $Action -ne 'restart-worker') {
        throw 'WorkerProjectId is supported only for restart-worker'
    }
    if ($Action -in @('setup', 'start', 'api-start-existing')) { Import-RootEnvironment }
    if ($Action -eq 'supervise') {
        # Internal child action: startup has already completed in the parent,
        # so only load the persisted control state and wait for S/R/Q input.
        # It never acquires the startup lock or launches API/worker/ComfyUI.
        $supervisorConfig = $null
        try { if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) { $supervisorConfig = Get-Config } } catch { }
        $supervisorState = Load-State
        if (-not $StartupFailed) {
            # The parent must observe and persist this child identity before a
            # very fast Q/S keystroke can mutate runtime state.  The bounded
            # handoff also prevents a transient empty state from being shown
            # as the durable control record.
            for ($attempt = 0; $attempt -lt 50; $attempt += 1) {
                $candidateState = Load-State
                $candidateControl = Get-RuntimeProperty $candidateState 'control' $null
                $candidateMode = [string](Get-RuntimeProperty $candidateState 'launcher_mode' '')
                if ($null -ne $candidateControl -and $candidateMode -in @('interactive', 'redirected', 'control')) {
                    $supervisorState = $candidateState
                    break
                }
                Start-Sleep -Milliseconds 100
            }
        }
        $supervisorFailure = if ($StartupFailed) { 'startup failed' } else { '' }
        if (-not $StartupFailed) {
            $recordedControl = Get-RuntimeProperty $supervisorState 'control' $null
            $recordedControlPid = [int](Get-RuntimeProperty $recordedControl 'root_pid' (Get-RuntimeProperty $recordedControl 'pid' 0))
            if ($recordedControlPid -eq $PID) {
                try { $null = Start-ControlWatchdog $PID }
                catch { Write-Warning 'control watchdog could not start; use S or stop.bat to stop owned services' }
            }
        }
        Start-Supervisor $supervisorConfig $supervisorState $supervisorFailure
        if ($script:SupervisorExitCode -ne 0) { $exitCode = 1 }
    } elseif ($Action -eq 'watch-control') {
        Watch-Control $ControlPid
    } elseif ($Action -eq 'setup') {
        Setup-Dependencies
    } elseif ($Action -eq 'status') {
        Show-Status
    } elseif ($Action -eq 'restart-apps') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        Restart-Apps
    } elseif ($Action -eq 'restart-api-graceful') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        Restart-ApiGracefully
    } elseif ($Action -eq 'restart-direct-api') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        Restart-DirectApi
    } elseif ($Action -eq 'resume-api') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        Resume-Api
    } elseif ($Action -eq 'restart-worker') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        Restart-Worker $WorkerProjectId
    } elseif ($Action -eq 'restart-comfy') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        if ($UpdateH3Hook -ne $H3MaintenanceConfirmed) { throw 'H3 更新には両 switch と運用事前確認が必要です' }
        if ($UpdateQwenImage21Hook -ne $QwenImage21MaintenanceConfirmed) { throw 'Qwen 更新には両 switch と運用事前確認が必要です' }
        if ($UpdateH3Hook -and $UpdateQwenImage21Hook) { throw 'H3 更新と Qwen 更新の同時指定はできません' }
        Restart-Comfy -UpdateHook:$UpdateH3Hook -UpdateQwenHook:$UpdateQwenImage21Hook
    } elseif ($Action -eq 'recover-comfy-h3-old') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        if (-not $H3MaintenanceConfirmed) { throw 'H3 旧状態復旧には明示確認が必要です' }
        Recover-ComfyH3Old
    } elseif ($Action -eq 'recover-comfy-qwen-image21-old') {
        $lock = Acquire-Lock
        Import-RootEnvironment
        if ($UpdateQwenImage21Hook) { throw 'Qwen 更新と Qwen 旧状態復旧の同時指定はできません' }
        if (-not $QwenImage21MaintenanceConfirmed) { throw 'Qwen 旧状態復旧には明示確認が必要です' }
        Recover-ComfyQwenImage21Old
    } elseif ($Action -eq 'api-start-existing') {
        $lock = Acquire-Lock
        Start-ApiExisting
    } elseif ($Action -eq 'local-start') {
        $lock = Acquire-Lock
        Start-LocalApi
    } elseif ($Action -eq 'local-stop') {
        $lock = Acquire-Lock
        Stop-LocalApi
    } elseif ($Action -eq 'local-status') {
        Show-Status
    } elseif ($Action -eq 'backup-db-start') {
        $lock = Acquire-Lock
        Start-BackupDatabase
    } elseif ($Action -eq 'backup-db-stop') {
        $lock = Acquire-Lock
        Stop-BackupDatabase
    } elseif ($Action -eq 'stop') {
        # Publish the cancellation before waiting for the lock.  A concurrent
        # run observes this marker, aborts its startup, releases the lock, and
        # only then can this stop operation snapshot/clean all owned state.
        Request-Stop
        $lock = Acquire-Lock -WaitSeconds 180
        Stop-All
    } else {
        $lock = Acquire-Lock
        $startResult = Start-All
        # The normal start action is bounded: it launches one independent
        # visible control child and exits.  Only the child executes the
        # Read-Host loop; -NonInteractive records its bounded mode and returns
        # without creating a terminal.
        $controlLaunchAttempted = $true
        $null = Start-ControlProcess $startResult.config $startResult.state
        if ($NonInteractive) {
            # Keep the bounded path useful to CI/operators: a successful
            # noninteractive start emits the same sanitized service snapshot,
            # while the normal path returns immediately after the child spawn.
            Write-ControlSurface $startResult.config (Load-State)
        }
    }
} catch {
    $caughtFailure = $_
    $exitCode = 1
    if ($Action -eq 'restart-comfy' -and $UpdateH3Hook) {
        # 固定の段階名と行番号のみ保存する。例外本文や process 引数は保存しない。
        try {
            $phase = Get-Variable -Name H3MaintenancePhase -Scope Script -ValueOnly -ErrorAction SilentlyContinue
            if ($phase -notin @('stop_component','confirm_stopped','save_stopped_state','install_hook','install_alias')) { $phase = 'other' }
            $line = [int]$caughtFailure.InvocationInfo.ScriptLineNumber
            [void](New-Item -ItemType Directory -Path $LogRoot -Force -ErrorAction Stop)
            [IO.File]::WriteAllText((Join-Path $LogRoot 'h3-maintenance-failure.json'), ('{{"phase":"{0}","line":{1}}}' -f $phase, $line), [Text.Encoding]::ASCII)
        } catch { Write-Warning 'H3 maintenance diagnostic could not be retained' }
    }
    if ($Action -eq 'restart-comfy' -and $UpdateQwenImage21Hook) {
        # 固定の段階名と行番号のみ保存する。例外本文や process 引数は保存しない。
        try {
            $phase = Get-Variable -Name QwenHookMaintenancePhase -Scope Script -ValueOnly -ErrorAction SilentlyContinue
            if ($phase -notin @('stop_component','confirm_stopped','save_stopped_state','install_hook')) { $phase = 'other' }
            $line = [int]$caughtFailure.InvocationInfo.ScriptLineNumber
            [void](New-Item -ItemType Directory -Path $LogRoot -Force -ErrorAction Stop)
            [IO.File]::WriteAllText((Join-Path $LogRoot 'qwen-hook-maintenance-failure.json'), ('{{"phase":"{0}","line":{1}}}' -f $phase, $line), [Text.Encoding]::ASCII)
        } catch { Write-Warning 'Qwen maintenance diagnostic could not be retained' }
    }
    # Do not expose exception text verbatim: process arguments and paths can
    # contain operator-specific details.  Keep the actionable message fixed
    # and leave full diagnostics in the ignored runtime log directory.
    if ($Action -eq 'start') {
        Write-Error 'Generation Studio startup failed; inspect the Workbench-relative logs directory'
        # A normal startup failure still gets an independent visible control
        # surface so the operator can inspect the sanitized state and use S or
        # stop.bat.  Explicit -NonInteractive is the only snapshot-only path.
        if (-not $NonInteractive -and -not $controlLaunchAttempted -and -not (Test-StopRequested)) {
            $controlLaunchAttempted = $true
            $failureConfig = $null
            try { if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) { $failureConfig = Get-Config } } catch { }
            $failureState = Load-State
            try { $null = Start-ControlProcess $failureConfig $failureState -StartupFailure } catch { Write-Error 'startup status could not be rendered; run stop.bat to stop owned services safely' }
        }
    } elseif ($Action -eq 'stop') {
        Write-Error 'Generation Studio stop failed; owned runtime state was retained for a safe retry'
    } elseif ($Action -in @('restart-apps', 'restart-worker')) {
        # 例外本文や設定値を表示せず、保存済み component 状態だけを表示する。
        Write-Error 'Generation Studio API / worker の再起動に失敗しました。所有 state と runtime/generation-studio/logs を確認してください' -ErrorAction Continue
        $failureConfig = $null
        try { $failureConfig = Get-Config } catch { }
        try { Write-ControlSurface $failureConfig (Load-State) 'API / worker の再起動失敗' } catch { }
    } elseif ($Action -in @('restart-api-graceful', 'resume-api')) {
        Write-Error 'Generation Studio API graceful restart failed; no process was force-stopped. Check the safe runtime state and API health.' -ErrorAction Continue
        $failureConfig = $null
        try { $failureConfig = Get-Config } catch { }
        try { Write-ControlSurface $failureConfig (Load-State) 'API graceful restart failed' } catch { }
    } elseif ($Action -eq 'restart-direct-api') {
        Write-Error 'Direct API restart failed; inspect ownership and connection state before retrying' -ErrorAction Continue
    } elseif ($Action -eq 'restart-comfy') {
        if ($UpdateH3Hook) {
            Write-Error 'H3 更新は未完了です。再試行せず所有 state、hook hash、.runtime/ph3-hook-lifecycle-maintenance の marker と backup を確認し、正規手順で復旧してください' -ErrorAction Continue
        }
        if ($UpdateQwenImage21Hook) {
            Write-Error 'Qwen 更新は未完了です。再試行せず所有 state、hook hash、.runtime/qwen-image21-hook-maintenance の marker と backup を確認し、正規手順で復旧してください' -ErrorAction Continue
        }
        Write-Error 'ComfyUIの再起動に失敗しました。所有 state と runtime/generation-studio/logs を確認してください' -ErrorAction Continue
        $failureConfig = $null
        try { $failureConfig = Get-Config } catch { }
        try { Write-ControlSurface $failureConfig (Load-State) 'ComfyUIの再起動失敗' } catch { }
    } elseif ($Action -eq 'api-start-existing') {
        Write-Error '既存DBのAPI復旧に失敗しました。Workbench-relative logs と runtime state を確認してください' -ErrorAction Continue
    } elseif ($Action -in @('local-start', 'local-stop')) {
        Write-Error 'local direct APIの起動・停止に失敗しました。Workbench-relative logs と runtime state を確認してください' -ErrorAction Continue
    } else {
        Write-Error $_.Exception.Message
    }
} finally {
    if ($null -ne $lock) {
        # The control child never waits while this lock is held.  It may only
        # start an S stop request after this short startup handoff releases the
        # lock, so stop.bat cannot race a late component launch.
        $lock.Dispose()
        $lock = $null
    }
}

if ($Action -eq 'start' -and $exitCode -ne 0 -and $NonInteractive) {
    # Explicit -NonInteractive remains bounded and emits one sanitized
    # snapshot only.  Normal failures already spawned the independent child
    # in the catch block above.
    $failureConfig = $null
    try { if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) { $failureConfig = Get-Config } } catch { }
    $failureState = Load-State
    try { Write-ControlSurface $failureConfig $failureState 'startup failed' } catch { Write-Error 'startup status could not be rendered' }
} elseif ($Action -eq 'stop' -and $exitCode -ne 0) {
    # Stop failures are also rendered through the sanitized surface so the
    # operator sees which owned records remain and can retry with stop.bat.
    $failureConfig = $null
    try { if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) { $failureConfig = Get-Config } } catch { }
    try { Write-ControlSurface $failureConfig (Load-State) 'stop failed; retry with stop.bat' } catch { Write-Error 'stop status could not be rendered' }
}
exit $exitCode
