[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputPath,

    [Parameter(Mandatory = $true)]
    [string[]]$AllowedSourceRoot,

    [string[]]$CompanionPath = @(),

    [string]$EventInbox = $env:COMFYUI_HF_BACKUP_EVENT_DIR,

    [string]$Destination = $env:COMFYUI_HF_BACKUP_DESTINATION,

    [ValidateSet('backup', 'media-publication')]
    [string]$Purpose = 'backup',

    [string]$ExternalId,

    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')]
    [string]$SourceSystem = 'comfyui-workbench',

    [ValidateRange(0, 60)]
    [int]$StabilitySeconds = 3,

    [switch]$IncludeMetadata,

    [switch]$Rebackup,

    [switch]$DryRun,

    # The producer passes these explicit sibling-runtime paths.  Manual
    # callers may use the equivalent COMFYUI_* environment variables.  The
    # adapter never accepts a token or repository credential here.
    [string]$BackupOrchestratorRoot = $env:COMFYUI_HF_BACKUP_ORCHESTRATOR_ROOT,

    [string]$BackupOrchestratorPython = $env:COMFYUI_HF_BACKUP_ORCHESTRATOR_PYTHON,

    [string]$BackupOrchestratorEntrypoint = $env:COMFYUI_HF_BACKUP_ORCHESTRATOR_ENTRYPOINT,

    # Generation Studio starts the CLI itself with Python's explicit
    # CREATE_NO_WINDOW flag.  Keeping this switch lets the shared adapter
    # validate/write the event without starting a duplicate CLI.  Manual
    # callers omit it and get the same short-lived dispatch from this script.
    [switch]$SkipDispatch
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$mediaExtensions = @(
    '.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.avif',
    '.mp4', '.webm', '.mov', '.mkv', '.avi'
)
$metadataExtensions = @('.json', '.yaml', '.yml', '.txt')

# 公開は画像・動画単体の別契約。旧consumerはschema v2を拒否する。
if ($Purpose -eq 'media-publication') {
    if ($IncludeMetadata -or $CompanionPath.Count -gt 0) {
        throw 'Public media publication cannot include sidecars or companions.'
    }
    if ([IO.Path]::GetExtension($OutputPath).ToLowerInvariant() -notin $mediaExtensions) {
        throw 'Public media publication accepts only image or video files.'
    }
}
$partialSuffixes = @('.tmp', '.temp', '.part', '.partial', '.crdownload', '.download')

function Test-ReparsePoint {
    param([Parameter(Mandatory = $true)][System.IO.FileSystemInfo]$Item)
    return [bool]($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
}

function Get-ValidatedRoots {
    param([Parameter(Mandatory = $true)][string[]]$Roots)
    $validated = @()
    foreach ($rootValue in $Roots) {
        if (-not [System.IO.Path]::IsPathRooted($rootValue)) {
            throw 'AllowedSourceRoot must contain absolute paths only.'
        }
        $root = Get-Item -LiteralPath $rootValue -Force
        if (-not $root.PSIsContainer -or (Test-ReparsePoint -Item $root)) {
            throw 'AllowedSourceRoot must be a normal directory, not a reparse point.'
        }
        $validated += $root.FullName.TrimEnd([System.IO.Path]::DirectorySeparatorChar)
    }
    if ($validated.Count -eq 0) {
        throw 'At least one AllowedSourceRoot is required.'
    }
    return @($validated | Select-Object -Unique)
}

function Resolve-SafeFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string[]]$Roots
    )
    if (-not [System.IO.Path]::IsPathRooted($Path)) {
        throw 'Output and companion paths must be absolute.'
    }
    $item = Get-Item -LiteralPath $Path -Force
    if ($item.PSIsContainer -or (Test-ReparsePoint -Item $item)) {
        throw 'Output and companion paths must be normal files.'
    }
    foreach ($root in $Roots) {
        $prefix = $root + [System.IO.Path]::DirectorySeparatorChar
        $inside = $item.FullName.Equals($root, [System.StringComparison]::OrdinalIgnoreCase) -or
            $item.FullName.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
        if (-not $inside) {
            continue
        }
        $cursor = $item.Directory
        $safe = $true
        while ($null -ne $cursor -and -not $cursor.FullName.Equals($root, [System.StringComparison]::OrdinalIgnoreCase)) {
            if (Test-ReparsePoint -Item $cursor) {
                $safe = $false
                break
            }
            $cursor = $cursor.Parent
        }
        if ($safe -and $null -ne $cursor) {
            return $item.FullName
        }
    }
    throw 'Output or companion path is outside AllowedSourceRoot.'
}

function Assert-CompleteFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][int]$WaitSeconds
    )
    $lowerName = [System.IO.Path]::GetFileName($Path).ToLowerInvariant()
    foreach ($suffix in $partialSuffixes) {
        if ($lowerName.EndsWith($suffix, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'Partial/temp output filenames cannot be emitted.'
        }
    }
    $before = Get-Item -LiteralPath $Path -Force
    if ($WaitSeconds -gt 0) {
        Start-Sleep -Seconds $WaitSeconds
    }
    $after = Get-Item -LiteralPath $Path -Force
    if ($before.Length -ne $after.Length -or $before.LastWriteTimeUtc.Ticks -ne $after.LastWriteTimeUtc.Ticks) {
        throw 'Output changed during the stability window.'
    }
    $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    $final = Get-Item -LiteralPath $Path -Force
    if ($after.Length -ne $final.Length -or $after.LastWriteTimeUtc.Ticks -ne $final.LastWriteTimeUtc.Ticks) {
        throw 'Output changed while hashing.'
    }
    return [pscustomobject]@{
        Path = $final.FullName
        Size = [int64]$final.Length
        Sha256 = $hash
    }
}

function Test-BackupReparsePoint {
    param([Parameter(Mandatory = $true)][System.IO.FileSystemInfo]$Item)
    return [bool]($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
}

function Get-BackupOrchestratorPaths {
    if ([string]::IsNullOrWhiteSpace($BackupOrchestratorRoot) -or
        [string]::IsNullOrWhiteSpace($BackupOrchestratorPython) -or
        [string]::IsNullOrWhiteSpace($BackupOrchestratorEntrypoint)) {
        throw 'BackupOrchestrator root, python, and entrypoint must be configured together.'
    }
    foreach ($candidate in @($BackupOrchestratorRoot, $BackupOrchestratorPython, $BackupOrchestratorEntrypoint)) {
        if (-not [System.IO.Path]::IsPathRooted($candidate)) {
            throw 'BackupOrchestrator paths must be absolute.'
        }
    }
    $root = Get-Item -LiteralPath $BackupOrchestratorRoot -Force
    if (-not $root.PSIsContainer -or (Test-BackupReparsePoint -Item $root)) {
        throw 'BackupOrchestrator root must be a normal directory.'
    }
    $python = Get-Item -LiteralPath $BackupOrchestratorPython -Force
    $entrypoint = Get-Item -LiteralPath $BackupOrchestratorEntrypoint -Force
    foreach ($item in @($python, $entrypoint)) {
        if ($item.PSIsContainer -or (Test-BackupReparsePoint -Item $item)) {
            throw 'BackupOrchestrator python and entrypoint must be normal files.'
        }
        $prefix = $root.FullName.TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
        if (-not $item.FullName.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw 'BackupOrchestrator files must remain below its configured root.'
        }
    }
    return [pscustomobject]@{
        Root = $root.FullName
        Python = $python.FullName
        Entrypoint = $entrypoint.FullName
    }
}

function Start-BackupOrchestratorRun {
    $paths = Get-BackupOrchestratorPaths
    # Start-Process on Windows PowerShell 5 inherits the adapter's complete
    # process environment.  Remove every non-runtime variable while spawning
    # the child, then restore it immediately.  BackupOrchestrator reads its
    # own protected .env/config from the explicit working directory.
    $allowedNames = @(
        'ALLUSERSPROFILE', 'APPDATA', 'COMSPEC', 'HOMEDRIVE', 'HOMEPATH',
        'LOCALAPPDATA', 'NUMBER_OF_PROCESSORS', 'OS', 'PATH', 'PATHEXT',
        'PROCESSOR_ARCHITECTURE', 'PROGRAMDATA', 'SystemDrive', 'SystemRoot',
        'TEMP', 'TMP', 'USERPROFILE', 'USERNAME', 'WINDIR'
    )
    $saved = @{}
    try {
        foreach ($entry in [Environment]::GetEnvironmentVariables('Process').GetEnumerator()) {
            $name = [string]$entry.Key
            if ($allowedNames -notcontains $name.ToUpperInvariant()) {
                $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
                [Environment]::SetEnvironmentVariable($name, $null, 'Process')
            }
        }
        $entrypointArgument = '"{0}" hf-assets run' -f $paths.Entrypoint.Replace('"', '\"')
        # PowerShell rejects identical redirect strings even though both are
        # the Windows null device.  The canonical device spelling keeps both
        # streams detached without creating runtime log files.
        [void](Start-Process -FilePath $paths.Python -ArgumentList $entrypointArgument -WorkingDirectory $paths.Root -WindowStyle Hidden -RedirectStandardOutput 'NUL' -RedirectStandardError '\\.\NUL' -PassThru)
    }
    finally {
        foreach ($name in $saved.Keys) {
            [Environment]::SetEnvironmentVariable($name, [string]$saved[$name], 'Process')
        }
    }
    return $true
}

if (-not $Destination -or $Destination -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$') {
    throw 'Destination must be a configured BackupOrchestrator alias.'
}
if (-not $EventInbox -or -not [System.IO.Path]::IsPathRooted($EventInbox)) {
    throw 'EventInbox must be an absolute path (or COMFYUI_HF_BACKUP_EVENT_DIR).'
}

$roots = Get-ValidatedRoots -Roots $AllowedSourceRoot
$primaryPath = Resolve-SafeFile -Path $OutputPath -Roots $roots
$primary = Assert-CompleteFile -Path $primaryPath -WaitSeconds $StabilitySeconds
$primaryExtension = [System.IO.Path]::GetExtension($primaryPath).ToLowerInvariant()
if ($mediaExtensions -notcontains $primaryExtension) {
    throw 'OutputPath must be a supported image or video.'
}

$candidateCompanions = @($CompanionPath)
if ($IncludeMetadata) {
    $stem = [System.IO.Path]::Combine(
        [System.IO.Path]::GetDirectoryName($primary.Path),
        [System.IO.Path]::GetFileNameWithoutExtension($primary.Path)
    )
    $candidateCompanions += @(
        "$stem.json",
        "$stem.metadata.json",
        "$stem.workflow.json",
        "$stem.yaml",
        "$stem.yml"
    )
}

$companions = @()
$seen = @{}
foreach ($candidate in $candidateCompanions) {
    if (-not $candidate -or -not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        continue
    }
    $safePath = Resolve-SafeFile -Path $candidate -Roots $roots
    if ($safePath.Equals($primary.Path, [System.StringComparison]::OrdinalIgnoreCase)) {
        continue
    }
    $extension = [System.IO.Path]::GetExtension($safePath).ToLowerInvariant()
    $isMetadata = $metadataExtensions -contains $extension
    if ($isMetadata -and -not $IncludeMetadata) {
        continue
    }
    if (-not $isMetadata -and $mediaExtensions -notcontains $extension) {
        throw 'CompanionPath must be supported media or opt-in metadata.'
    }
    $identity = $safePath.ToLowerInvariant()
    if (-not $seen.ContainsKey($identity)) {
        [void](Assert-CompleteFile -Path $safePath -WaitSeconds $StabilitySeconds)
        $seen[$identity] = $true
        $companions += $safePath
    }
}

if (-not $ExternalId) {
    $ExternalId = "sha256-$($primary.Sha256)"
}
if ($ExternalId -notmatch '^[A-Za-z0-9][A-Za-z0-9._:-]{0,191}$') {
    throw 'ExternalId is invalid.'
}

$eventId = [guid]::NewGuid().ToString('N')
$event = [ordered]@{
    schema_version = 1
    event_id = $eventId
    action = $(if ($Rebackup) { 'rebackup' } else { 'enqueue' })
    source_system = $SourceSystem
    external_id = $ExternalId
    status_key = $ExternalId
    destination = $Destination
    primary_path = $primary.Path
    companion_paths = @($companions)
    include_metadata = [bool]$IncludeMetadata
    inline_metadata = @{}
    expected_sha256 = $primary.Sha256
    expected_size = $primary.Size
    force = [bool]$Rebackup
}

if ($Purpose -eq 'media-publication') {
    $event.schema_version = 2
    $event.purpose = 'media-publication'
    $event.required_visibility = 'public'
    $event.status_key = "public-media-$ExternalId"
    if ($event.status_key.Length -gt 192) { throw 'Public media status key is too long.' }
}

$targetPath = $null
$dispatchStarted = $false
if (-not $DryRun) {
    [void][System.IO.Directory]::CreateDirectory($EventInbox)
    $eventDirectory = Get-Item -LiteralPath $EventInbox -Force
    if (-not $eventDirectory.PSIsContainer -or (Test-ReparsePoint -Item $eventDirectory)) {
        throw 'EventInbox must be a normal directory, not a reparse point.'
    }
    $temporaryPath = Join-Path $eventDirectory.FullName ".comfyui-$eventId.tmp"
    $targetPath = Join-Path $eventDirectory.FullName "comfyui-$eventId.json"
    $json = ($event | ConvertTo-Json -Depth 20 -Compress) + [Environment]::NewLine
    $encoding = [System.Text.UTF8Encoding]::new($false)
    $bytes = $encoding.GetBytes($json)
    $stream = [System.IO.FileStream]::new(
        $temporaryPath,
        [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write,
        [System.IO.FileShare]::None
    )
    try {
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Flush($true)
    }
    finally {
        $stream.Dispose()
    }
    try {
        [System.IO.File]::Move($temporaryPath, $targetPath)
    }
    catch {
        Remove-Item -LiteralPath $temporaryPath -Force -ErrorAction SilentlyContinue
        throw
    }
}

# The move above is the durability boundary.  A failed or unavailable CLI
# therefore leaves the committed event in the inbox for a later run.
$dispatchValues = @($BackupOrchestratorRoot, $BackupOrchestratorPython, $BackupOrchestratorEntrypoint | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
if (-not $DryRun -and -not $SkipDispatch -and $dispatchValues.Count -gt 0) {
    [void](Start-BackupOrchestratorRun)
    $dispatchStarted = $true
}

[pscustomobject]@{
    schema_version = $event.schema_version
    purpose = $Purpose
    publication_state = $(if ($Purpose -eq 'media-publication') { 'enqueued' } else { $null })
    event_id = $eventId
    source_system = $SourceSystem
    external_id = $ExternalId
    destination = $Destination
    include_metadata = [bool]$IncludeMetadata
    companion_count = $companions.Count
    expected_sha256 = $primary.Sha256
    expected_size = $primary.Size
    dry_run = [bool]$DryRun
    backup_cli_started = $dispatchStarted
    event_file = $(if ($targetPath) { [System.IO.Path]::GetFileName($targetPath) } else { $null })
}
