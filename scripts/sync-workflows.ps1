[CmdletBinding()]
param(
    [ValidateSet('Status', 'Initialize', 'RepoToRuntime', 'RuntimeToRepo')]
    [string]$Mode = 'Status',
    [string]$RepositoryWorkflowRoot = (Join-Path $PSScriptRoot '..\workflows'),
    [string]$RuntimeWorkflowRoot = 'D:\tool\ComfyUI_windows_portable\ComfyUI\user\default\workflows',
    [string]$StatePath = (Join-Path $PSScriptRoot '..\.runtime\workflow-sync-state.json'),
    [string]$RuntimeBackupRoot = 'D:\tool\ComfyUI_windows_portable\ComfyUI\backup\workflow-sync',
    [switch]$Apply,
    [switch]$IncludeDeletes,
    [switch]$IncludeRuntimeExtras,
    [string[]]$RelativePath
)

$ErrorActionPreference = 'Stop'
$utf8Strict = New-Object System.Text.UTF8Encoding($false, $true)

function Resolve-Directory {
    param([Parameter(Mandatory = $true)][string]$Path, [switch]$Create)

    if ($Create -and -not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path -Force | Out-Null
    }
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        throw "Directory does not exist: $Path"
    }
    return (Resolve-Path -LiteralPath $Path).Path.TrimEnd('\')
}

function Resolve-FileParent {
    param([Parameter(Mandatory = $true)][string]$Path)

    $parent = Split-Path -Parent $Path
    if ($parent -and -not (Test-Path -LiteralPath $parent -PathType Container)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
}

function Get-RelativePath {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Path
    )

    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $pathFull = [IO.Path]::GetFullPath($Path)
    $prefix = "$rootFull\"
    if (-not $pathFull.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path is outside root: $Path"
    }
    return $pathFull.Substring($prefix.Length).Replace('\', '/')
}

function Convert-RelativeToNative {
    param([Parameter(Mandatory = $true)][string]$RelativePath)

    if ([IO.Path]::IsPathRooted($RelativePath) -or $RelativePath -match '(^|/|\\)\.{1,2}(/|\\|$)') {
        throw "Unsafe relative workflow path: $RelativePath"
    }
    foreach ($segment in ($RelativePath -split '[\\/]')) {
        if ([string]::IsNullOrWhiteSpace($segment) -or
            $segment.IndexOfAny([char[]]('<>:"|?*')) -ge 0 -or
            $segment -match '[\x00-\x1F]') {
            throw "Unsafe workflow path segment: $RelativePath"
        }
    }
    return ($RelativePath -replace '/', '\')
}

function Assert-NoReparsePointInPath {
    param(
        [Parameter(Mandatory = $true)][string]$RootPath,
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][string]$Label
    )

    $rootFull = [IO.Path]::GetFullPath($RootPath)
    $volumeRoot = [IO.Path]::GetPathRoot($rootFull)
    if ([string]::IsNullOrEmpty($volumeRoot)) {
        throw "Unable to resolve selective workflow $Label root: $RootPath"
    }

    # Walk the lexical path from the volume root so a configured root that is
    # itself below a junction is rejected before any workflow bytes are read.
    $current = $volumeRoot
    $rootRemainder = $rootFull.Substring($volumeRoot.Length).Trim('\')
    if ($rootRemainder) {
        foreach ($segment in ($rootRemainder -split '\\')) {
            $current = Join-Path $current $segment
            if (-not (Test-Path -LiteralPath $current)) {
                break
            }
            $item = Get-Item -LiteralPath $current -Force -ErrorAction Stop
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Selective workflow sync refused reparse point in $Label root path: $current"
            }
        }
    }

    $current = if ($rootFull.Equals($volumeRoot, [StringComparison]::OrdinalIgnoreCase)) {
        $volumeRoot
    }
    else {
        $rootFull.TrimEnd('\')
    }
    foreach ($segment in ($RelativePath -split '\\')) {
        $current = Join-Path $current $segment
        if (-not (Test-Path -LiteralPath $current)) {
            break
        }
        $item = Get-Item -LiteralPath $current -Force -ErrorAction Stop
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Selective workflow sync refused reparse point in $Label selected path: $current"
        }
    }
}

function Assert-SelectiveWorkflowPathsSafe {
    param(
        [Parameter(Mandatory = $true)][string]$RepositoryRoot,
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string[]]$RelativePaths
    )

    if ($null -eq $RelativePaths -or $RelativePaths.Count -eq 0) {
        throw 'RelativePath requires at least one canonical repository-relative file path.'
    }
    foreach ($relative in $RelativePaths) {
        if ($null -eq $relative -or [string]::IsNullOrWhiteSpace($relative)) {
            throw 'RelativePath cannot contain an empty path.'
        }
        if ($relative.IndexOfAny([char[]]@('*', '?', '[', ']')) -ge 0) {
            throw "RelativePath does not accept wildcard patterns: $relative"
        }
        $native = Convert-RelativeToNative -RelativePath $relative
        Assert-NoReparsePointInPath -RootPath $RepositoryRoot -RelativePath $native -Label 'repository'
        Assert-NoReparsePointInPath -RootPath $RuntimeRoot -RelativePath $native -Label 'runtime'
    }
}

function Get-Sha256 {
    param([Parameter(Mandatory = $true)][byte[]]$Bytes)

    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        return (($sha.ComputeHash($Bytes) | ForEach-Object { $_.ToString('x2') }) -join '')
    }
    finally {
        $sha.Dispose()
    }
}

function Get-RawFileHash {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $null
    }
    return Get-Sha256 -Bytes ([IO.File]::ReadAllBytes($Path))
}

function Get-RawTreeFingerprint {
    param([Parameter(Mandatory = $true)][string]$Root)

    $resolvedRoot = Resolve-Directory -Path $Root
    $rows = @(
        Get-ChildItem -LiteralPath $resolvedRoot -File -Force -Recurse |
            Sort-Object FullName |
            ForEach-Object {
                $relative = Get-RelativePath -Root $resolvedRoot -Path $_.FullName
                $hash = Get-Sha256 -Bytes ([IO.File]::ReadAllBytes($_.FullName))
                "$relative`0$hash"
            }
    )
    return Get-Sha256 -Bytes ([Text.Encoding]::UTF8.GetBytes(($rows -join "`n")))
}

function Read-WorkflowBytes {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$Canonical
    )

    $rawBytes = [IO.File]::ReadAllBytes($Path)
    $rawHash = Get-Sha256 -Bytes $rawBytes
    $hasBom = $rawBytes.Length -ge 3 -and $rawBytes[0] -eq 0xEF -and $rawBytes[1] -eq 0xBB -and $rawBytes[2] -eq 0xBF
    if ($hasBom) {
        if ($rawBytes.Length -eq 3) {
            $rawBytes = [byte[]]@()
        }
        else {
            $rawBytes = [byte[]]$rawBytes[3..($rawBytes.Length - 1)]
        }
    }
    try {
        $text = $utf8Strict.GetString($rawBytes)
    }
    catch {
        throw "Invalid UTF-8 workflow file: $Path ($($_.Exception.Message))"
    }
    if ($Canonical -and $hasBom) {
        throw "Canonical workflow files must not contain a UTF-8 BOM: $Path"
    }
    if ($Canonical -and $text.Contains("`r")) {
        throw "Canonical workflow files must use LF line endings: $Path"
    }
    $text = $text -replace "`r`n", "`n" -replace "`r", "`n"
    $bytes = [Text.Encoding]::UTF8.GetBytes($text)
    return [pscustomobject]@{
        Bytes = $bytes
        Text = $text
        Hash = Get-Sha256 -Bytes $bytes
        RawHash = $rawHash
        HadBom = $hasBom
    }
}

function Get-WorkflowRecords {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [switch]$Canonical,
        [switch]$AllowMissing
    )

    if (-not (Test-Path -LiteralPath $Root -PathType Container)) {
        if ($AllowMissing) { return @() }
        throw "Workflow directory does not exist: $Root"
    }
    $resolvedRoot = Resolve-Directory -Path $Root
    $nestedGit = @(Get-ChildItem -LiteralPath $resolvedRoot -Force -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -eq '.git' })
    if ($nestedGit.Count -gt 0) {
        throw "Nested Git metadata is not allowed below workflow root: $($nestedGit.FullName -join ', ')"
    }

    $unsupported = @(Get-ChildItem -LiteralPath $resolvedRoot -File -Force -Recurse |
            Where-Object { $_.Extension.ToLowerInvariant() -notin @('.json', '.txt') })
    if ($Canonical -and $unsupported.Count -gt 0) {
        throw "Unsupported files below canonical workflow root: $($unsupported.FullName -join ', ')"
    }

    $records = @()
    $files = @(Get-ChildItem -LiteralPath $resolvedRoot -File -Force -Recurse |
            Where-Object { $_.Extension.ToLowerInvariant() -in @('.json', '.txt') } |
            Sort-Object FullName)
    foreach ($file in $files) {
        $read = Read-WorkflowBytes -Path $file.FullName -Canonical:$Canonical
        $records += [pscustomobject]@{
            RelativePath = Get-RelativePath -Root $resolvedRoot -Path $file.FullName
            FullPath = $file.FullName
            Name = $file.Name
            Extension = $file.Extension.ToLowerInvariant()
            Bytes = $read.Bytes
            Text = $read.Text
            Hash = $read.Hash
            RawHash = $read.RawHash
            HadBom = $read.HadBom
        }
    }
    return $records
}

function New-Map {
    return New-Object System.Collections.Hashtable
}

function Convert-ToMap {
    param([object[]]$Records)

    $map = New-Map
    foreach ($record in @($Records)) {
        $map[$record.RelativePath] = $record
    }
    return $map
}

function Resolve-SelectedWorkflowPaths {
    param(
        [Parameter(Mandatory = $true)][bool]$SelectorProvided,
        [AllowNull()][string[]]$RequestedPaths,
        [Parameter(Mandatory = $true)][string]$RepositoryRoot,
        [Parameter(Mandatory = $true)][object[]]$RepositoryRecords
    )

    if (-not $SelectorProvided) {
        return @($RepositoryRecords | ForEach-Object { $_.RelativePath } | Sort-Object)
    }
    if ($null -eq $RequestedPaths -or $RequestedPaths.Count -eq 0) {
        throw 'RelativePath requires at least one canonical repository-relative file path.'
    }

    $selected = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::Ordinal)
    $resolved = New-Object System.Collections.ArrayList
    foreach ($requested in $RequestedPaths) {
        if ($null -eq $requested -or [string]::IsNullOrWhiteSpace($requested)) {
            throw 'RelativePath cannot contain an empty path.'
        }
        if ($requested.IndexOfAny([char[]]@('*', '?', '[', ']')) -ge 0) {
            throw "RelativePath does not accept wildcard patterns: $requested"
        }

        $native = Convert-RelativeToNative -RelativePath $requested
        $normalized = $native.Replace('\', '/')
        $candidate = Join-Path $RepositoryRoot $native
        if (Test-Path -LiteralPath $candidate -PathType Container) {
            throw "RelativePath must name a workflow file, not a directory: $requested"
        }
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            throw "Unknown repository workflow path in RelativePath: $requested"
        }

        $matches = @($RepositoryRecords | Where-Object { $_.RelativePath -ceq $normalized })
        if ($matches.Count -ne 1) {
            throw "Unknown repository workflow path in RelativePath: $requested"
        }
        $canonical = [string]$matches[0].RelativePath
        if (-not $selected.Add($canonical)) {
            throw "Duplicate RelativePath selector: $canonical"
        }
        [void]$resolved.Add($canonical)
    }
    return @($resolved)
}

function Get-UnionPaths {
    param(
        [hashtable]$First,
        [hashtable]$Second,
        [hashtable]$Third
    )

    $paths = New-Map
    foreach ($map in @($First, $Second, $Third)) {
        if ($null -eq $map) { continue }
        foreach ($path in $map.Keys) { $paths[$path] = $true }
    }
    return @($paths.Keys | Sort-Object)
}

function Read-SyncState {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $null
    }
    try {
        $stateDocument = (Get-Content -LiteralPath $Path -Raw -Encoding UTF8) | ConvertFrom-Json
    }
    catch {
        throw "Unable to parse workflow sync state: $Path ($($_.Exception.Message))"
    }
    if ($null -eq $stateDocument.schema_version -or [int]$stateDocument.schema_version -ne 1) {
        throw "Unsupported workflow sync state schema (expected schema_version=1): $Path"
    }
    if ($null -eq $stateDocument.repository_root -or $null -eq $stateDocument.runtime_root) {
        throw "Workflow sync state is missing repository_root/runtime_root: $Path"
    }
    $files = New-Map
    if ($null -ne $stateDocument.files) {
        foreach ($property in $stateDocument.files.PSObject.Properties) {
            $relative = [string]$property.Name
            Convert-RelativeToNative -RelativePath $relative | Out-Null
            $hash = [string]$property.Value
            if ($hash -notmatch '^[0-9a-fA-F]{64}$') {
                throw "Invalid hash in workflow sync state for $relative"
            }
            $files[$relative.Replace('\', '/')] = $hash.ToLowerInvariant()
        }
    }
    return [pscustomobject]@{
        SchemaVersion = 1
        RepositoryRoot = [IO.Path]::GetFullPath([string]$stateDocument.repository_root).TrimEnd('\')
        RuntimeRoot = [IO.Path]::GetFullPath([string]$stateDocument.runtime_root).TrimEnd('\')
        Files = $files
    }
}

function Write-AtomicBytes {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][byte[]]$Bytes
    )

    Resolve-FileParent -Path $Path
    $fullPath = [IO.Path]::GetFullPath($Path)
    $tempPath = "$fullPath.codex-$([guid]::NewGuid().ToString('N')).tmp"
    $replaceBackupPath = "$fullPath.codex-$([guid]::NewGuid().ToString('N')).bak"
    try {
        [IO.File]::WriteAllBytes($tempPath, $Bytes)
        if (Test-Path -LiteralPath $fullPath -PathType Leaf) {
            # File.Replace performs an atomic same-volume replacement. A
            # temporary backup path is required by the Windows overload; the
            # durable backup was already created by Invoke-Operations.
            [IO.File]::Replace($tempPath, $fullPath, $replaceBackupPath)
        }
        else {
            [IO.File]::Move($tempPath, $fullPath)
        }
    }
    finally {
        if (Test-Path -LiteralPath $tempPath) {
            Remove-Item -LiteralPath $tempPath -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $replaceBackupPath) {
            Remove-Item -LiteralPath $replaceBackupPath -Force -ErrorAction SilentlyContinue
        }
    }
}

function New-BackupContext {
    param([Parameter(Mandatory = $true)][string]$Root)

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $path = Join-Path $Root "$stamp-$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Path $path -Force | Out-Null
    return (Resolve-Path -LiteralPath $path).Path
}

function Backup-ExistingFile {
    param(
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$SourceRoot,
        [Parameter(Mandatory = $true)][string]$BackupPath
    )

    if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) { return }
    $relative = Convert-RelativeToNative -RelativePath (Get-RelativePath -Root $SourceRoot -Path $SourcePath)
    $destination = Join-Path $BackupPath $relative
    Resolve-FileParent -Path $destination
    [IO.File]::Copy($SourcePath, $destination, $false)
}

function Write-SyncState {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$RepositoryRoot,
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][hashtable]$Files
    )

    $orderedFiles = [ordered]@{}
    foreach ($relative in @($Files.Keys | Sort-Object)) {
        $orderedFiles[$relative] = [string]$Files[$relative]
    }
    $document = [ordered]@{
        schema_version = 1
        repository_root = [IO.Path]::GetFullPath($RepositoryRoot).TrimEnd('\')
        runtime_root = [IO.Path]::GetFullPath($RuntimeRoot).TrimEnd('\')
        files = $orderedFiles
    }
    $json = $document | ConvertTo-Json -Depth 10
    $bytes = [Text.Encoding]::UTF8.GetBytes("$json`n")
    Write-AtomicBytes -Path $Path -Bytes $bytes
}

function Get-StateHash {
    param([hashtable]$Files, [string]$Path)

    if ($null -ne $Files -and $Files.ContainsKey($Path)) { return [string]$Files[$Path] }
    return $null
}

function Get-TreeHashes {
    param([hashtable]$Map)

    $hashes = New-Map
    foreach ($path in $Map.Keys) { $hashes[$path] = [string]$Map[$path].Hash }
    return $hashes
}

function Test-TreeEqual {
    param([hashtable]$First, [hashtable]$Second)

    $paths = Get-UnionPaths -First $First -Second $Second
    foreach ($path in $paths) {
        if (-not $First.ContainsKey($path) -or -not $Second.ContainsKey($path)) { return $false }
        if ($First[$path].Hash -ne $Second[$path].Hash) { return $false }
    }
    return $true
}

function Get-ComparableRuntimeMap {
    param(
        [hashtable]$Repository,
        [hashtable]$Runtime
    )

    $comparable = New-Map
    foreach ($path in $Runtime.Keys) {
        if ($Repository.ContainsKey($path)) {
            $comparable[$path] = $Runtime[$path]
        }
        elseif ($path -notlike '*.index.json') {
            # Unknown runtime workflow files are not adopted implicitly.
            # They remain untouched and are reported as extras.
        }
    }
    return $comparable
}

function Add-Operation {
    param(
        [System.Collections.ArrayList]$Operations,
        [ValidateSet('Copy', 'Delete')][string]$Action,
        [string]$RelativePath,
        [string]$SourcePath,
        [string]$DestinationPath,
        [byte[]]$Bytes,
        [string]$SourceRoot,
        [string]$DestinationRoot,
        [bool]$ExpectedSourceExists = $false,
        [string]$ExpectedSourceHash = '',
        [string]$ExpectedSourceRawHash = '',
        [bool]$ExpectedDestinationExists = $false,
        [string]$ExpectedDestinationHash = '',
        [string]$ExpectedDestinationRawHash = ''
    )

    [void]$Operations.Add([pscustomobject]@{
            Action = $Action
            RelativePath = $RelativePath
            SourcePath = $SourcePath
            DestinationPath = $DestinationPath
            Bytes = $Bytes
            SourceRoot = $SourceRoot
            DestinationRoot = $DestinationRoot
            ExpectedSourceExists = $ExpectedSourceExists
            ExpectedSourceHash = $ExpectedSourceHash
            ExpectedSourceRawHash = $ExpectedSourceRawHash
            ExpectedDestinationExists = $ExpectedDestinationExists
            ExpectedDestinationHash = $ExpectedDestinationHash
            ExpectedDestinationRawHash = $ExpectedDestinationRawHash
        })
}

function Assert-FileExpectation {
    param([Parameter(Mandatory = $true)][object]$Operation)

    $sourceAny = $false
    $sourceLeaf = $false
    if ($Operation.SourcePath) {
        $sourceAny = Test-Path -LiteralPath $Operation.SourcePath
        $sourceLeaf = Test-Path -LiteralPath $Operation.SourcePath -PathType Leaf
    }
    if ([bool]$Operation.ExpectedSourceExists) {
        if (-not $sourceLeaf) {
            throw "Workflow sync precondition failed (source appeared/disappeared): $($Operation.RelativePath)"
        }
        $sourceRead = Read-WorkflowBytes -Path $Operation.SourcePath
        if ($Operation.ExpectedSourceHash -and $sourceRead.Hash -ne $Operation.ExpectedSourceHash) {
            throw "Workflow sync precondition failed (source normalized content changed): $($Operation.RelativePath)"
        }
        if ($Operation.ExpectedSourceRawHash -and $sourceRead.RawHash -ne $Operation.ExpectedSourceRawHash) {
            throw "Workflow sync precondition failed (source raw bytes changed): $($Operation.RelativePath)"
        }
    }
    elseif ($sourceAny) {
        throw "Workflow sync precondition failed (source appeared): $($Operation.RelativePath)"
    }

    $destinationAny = Test-Path -LiteralPath $Operation.DestinationPath
    $destinationLeaf = Test-Path -LiteralPath $Operation.DestinationPath -PathType Leaf
    if ([bool]$Operation.ExpectedDestinationExists) {
        if (-not $destinationLeaf) {
            throw "Workflow sync precondition failed (destination appeared/disappeared): $($Operation.RelativePath)"
        }
        $destinationRead = Read-WorkflowBytes -Path $Operation.DestinationPath
        if ($Operation.ExpectedDestinationHash -and $destinationRead.Hash -ne $Operation.ExpectedDestinationHash) {
            throw "Workflow sync precondition failed (destination normalized content changed): $($Operation.RelativePath)"
        }
        if ($Operation.ExpectedDestinationRawHash -and $destinationRead.RawHash -ne $Operation.ExpectedDestinationRawHash) {
            throw "Workflow sync precondition failed (destination raw bytes changed): $($Operation.RelativePath)"
        }
    }
    elseif ($destinationAny) {
        throw "Workflow sync precondition failed (destination appeared): $($Operation.RelativePath)"
    }
}

function Assert-OperationPreconditions {
    param([Parameter(Mandatory = $true)][System.Collections.ArrayList]$Operations)

    # Re-read every source and destination after the complete plan has been
    # built, immediately before creating backups or writing any file. This
    # closes the race between the initial scan and the first mutation.
    foreach ($operation in $Operations) {
        Assert-FileExpectation -Operation $operation
    }
}

function Assert-PlanSnapshotUnchanged {
    param(
        [Parameter(Mandatory = $true)][string]$RepositoryRoot,
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string]$StatePath,
        [Parameter(Mandatory = $true)][string]$ExpectedRepositoryFingerprint,
        [Parameter(Mandatory = $true)][string]$ExpectedRuntimeFingerprint,
        [Parameter(Mandatory = $false)][AllowNull()][AllowEmptyString()][string]$ExpectedStateFingerprint
    )

    $repositoryFingerprint = Get-RawTreeFingerprint -Root $RepositoryRoot
    $runtimeFingerprint = Get-RawTreeFingerprint -Root $RuntimeRoot
    $stateFingerprint = Get-RawFileHash -Path $StatePath
    if ($repositoryFingerprint -ne $ExpectedRepositoryFingerprint) {
        throw 'Workflow sync plan invalidated: repository tree changed after planning.'
    }
    if ($runtimeFingerprint -ne $ExpectedRuntimeFingerprint) {
        throw 'Workflow sync plan invalidated: runtime tree changed after planning.'
    }
    $stateMatches =
        ([string]::IsNullOrEmpty([string]$stateFingerprint) -and
         [string]::IsNullOrEmpty([string]$ExpectedStateFingerprint)) -or
        ($stateFingerprint -eq $ExpectedStateFingerprint)
    if (-not $stateMatches) {
        throw 'Workflow sync plan invalidated: sync state changed after planning.'
    }
}

function Open-SyncLock {
    param([Parameter(Mandatory = $true)][string]$Path)

    Resolve-FileParent -Path $Path
    try {
        return [IO.File]::Open(
            [IO.Path]::GetFullPath($Path),
            [IO.FileMode]::OpenOrCreate,
            [IO.FileAccess]::ReadWrite,
            [IO.FileShare]::None
        )
    }
    catch {
        throw "Another workflow sync is already running or lock cannot be acquired: $Path"
    }
}

function Invoke-Operations {
    param(
        [Parameter(Mandatory = $true)][System.Collections.ArrayList]$Operations,
        [Parameter(Mandatory = $true)][string]$BackupRoot,
        [Parameter(Mandatory = $true)][string]$RepositoryRoot,
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string]$StatePath,
        [Parameter(Mandatory = $true)][string]$ExpectedRepositoryFingerprint,
        [Parameter(Mandatory = $true)][string]$ExpectedRuntimeFingerprint,
        [Parameter(Mandatory = $false)][AllowEmptyString()][string]$ExpectedStateFingerprint,
        [Parameter(Mandatory = $false)][bool]$SelectivePaths = $false,
        [Parameter(Mandatory = $false)][string]$RepositoryRootInput,
        [Parameter(Mandatory = $false)][string]$RuntimeRootInput
    )

    if ($Operations.Count -eq 0) {
        return $null
    }
    if ($SelectivePaths) {
        foreach ($operation in $Operations) {
            Assert-SelectiveWorkflowPathsSafe `
                -RepositoryRoot $RepositoryRootInput `
                -RuntimeRoot $RuntimeRootInput `
                -RelativePaths @($operation.RelativePath)
        }
    }
    Assert-OperationPreconditions -Operations $Operations
    $backupPath = New-BackupContext -Root $BackupRoot
    # Re-check the complete raw snapshot after the backup directory is created
    # and before the first mutation. State will not be advanced on failure.
    Assert-PlanSnapshotUnchanged `
        -RepositoryRoot $RepositoryRoot `
        -RuntimeRoot $RuntimeRoot `
        -StatePath $StatePath `
        -ExpectedRepositoryFingerprint $ExpectedRepositoryFingerprint `
        -ExpectedRuntimeFingerprint $ExpectedRuntimeFingerprint `
        -ExpectedStateFingerprint $ExpectedStateFingerprint
    foreach ($operation in $Operations) {
        # Check each source/destination immediately before its write/delete so
        # a concurrent ComfyUI autosave cannot be silently overwritten.
        if ($SelectivePaths) {
            Assert-SelectiveWorkflowPathsSafe `
                -RepositoryRoot $RepositoryRootInput `
                -RuntimeRoot $RuntimeRootInput `
                -RelativePaths @($operation.RelativePath)
        }
        Assert-FileExpectation -Operation $operation
        if ($operation.Action -eq 'Copy') {
            Backup-ExistingFile -SourcePath $operation.DestinationPath -SourceRoot $operation.DestinationRoot -BackupPath $backupPath
            Write-AtomicBytes -Path $operation.DestinationPath -Bytes ([byte[]]$operation.Bytes)
            $actual = [IO.File]::ReadAllBytes($operation.DestinationPath)
            if (-not [Linq.Enumerable]::SequenceEqual($actual, [byte[]]$operation.Bytes)) {
                throw "Workflow sync postcondition failed (bytes differ): $($operation.RelativePath)"
            }
        }
        else {
            Backup-ExistingFile -SourcePath $operation.DestinationPath -SourceRoot $operation.DestinationRoot -BackupPath $backupPath
            if (Test-Path -LiteralPath $operation.DestinationPath -PathType Leaf) {
                Remove-Item -LiteralPath $operation.DestinationPath -Force
            }
            if (Test-Path -LiteralPath $operation.DestinationPath) {
                throw "Workflow sync postcondition failed (file still exists): $($operation.RelativePath)"
            }
        }
    }
    return $backupPath
}

function Format-Operation {
    param([object]$Operation)

    if ($Operation.Action -eq 'Copy') { return "copy $($Operation.RelativePath)" }
    return "delete $($Operation.RelativePath)"
}

$selectorProvided = $PSBoundParameters.ContainsKey('RelativePath')
if ($selectorProvided) {
    Assert-SelectiveWorkflowPathsSafe `
        -RepositoryRoot $RepositoryWorkflowRoot `
        -RuntimeRoot $RuntimeWorkflowRoot `
        -RelativePaths $RelativePath
}

$repositoryRoot = Resolve-Directory -Path $RepositoryWorkflowRoot
$runtimeRoot = Resolve-Directory -Path $RuntimeWorkflowRoot
if ($selectorProvided) {
    # Re-check after resolving the roots so a junction swap between the
    # initial preflight and the first tree read cannot redirect the scan.
    Assert-SelectiveWorkflowPathsSafe `
        -RepositoryRoot $RepositoryWorkflowRoot `
        -RuntimeRoot $RuntimeWorkflowRoot `
        -RelativePaths $RelativePath
}
$stateFullPath = [IO.Path]::GetFullPath($StatePath)
$backupRoot = [IO.Path]::GetFullPath($RuntimeBackupRoot)
$repoRecords = @(Get-WorkflowRecords -Root $repositoryRoot -Canonical)
$runtimeRecords = @(Get-WorkflowRecords -Root $runtimeRoot)
$runtimeUnsupported = @(Get-ChildItem -LiteralPath $runtimeRoot -File -Force -Recurse |
        Where-Object { $_.Extension.ToLowerInvariant() -notin @('.json', '.txt') } |
        ForEach-Object { Get-RelativePath -Root $runtimeRoot -Path $_.FullName })
$repoMap = Convert-ToMap -Records $repoRecords
$runtimeMap = Convert-ToMap -Records $runtimeRecords
$selectedPaths = @(Resolve-SelectedWorkflowPaths `
        -SelectorProvided $selectorProvided `
        -RequestedPaths $RelativePath `
        -RepositoryRoot $repositoryRoot `
        -RepositoryRecords $repoRecords)
$state = Read-SyncState -Path $stateFullPath

if ($null -ne $state) {
    if (-not [IO.Path]::GetFullPath($state.RepositoryRoot).Equals([IO.Path]::GetFullPath($repositoryRoot), [StringComparison]::OrdinalIgnoreCase)) {
        throw "Workflow sync state repository_root does not match current repository root. Re-run Initialize explicitly."
    }
    if (-not [IO.Path]::GetFullPath($state.RuntimeRoot).Equals([IO.Path]::GetFullPath($runtimeRoot), [StringComparison]::OrdinalIgnoreCase)) {
        throw "Workflow sync state runtime_root does not match current runtime root. Re-run Initialize explicitly."
    }
}

# Capture a raw, whole-tree snapshot for the plan. This includes canonical
# files, runtime metadata/extras, and unsupported runtime files so a change
# anywhere in either tree invalidates an apply operation instead of being
# silently lost. The state file is checked separately by its raw SHA-256.
$planRepositoryFingerprint = Get-RawTreeFingerprint -Root $repositoryRoot
$planRuntimeFingerprint = Get-RawTreeFingerprint -Root $runtimeRoot
$planStateFingerprint = Get-RawFileHash -Path $stateFullPath

$runtimeExtras = @($runtimeRecords | Where-Object { -not $repoMap.ContainsKey($_.RelativePath) })
$operations = New-Object System.Collections.ArrayList
$stateFilesAfter = New-Map
$conflicts = @()
$notes = @()
$pathsToProcess = if ($selectorProvided) {
    @($selectedPaths)
}
else {
    @(Get-UnionPaths -First $state.Files -Second $repoMap -Third $runtimeMap)
}

if ($selectorProvided) {
    $notes += "selected paths: $($selectedPaths -join ', ')"
}
else {
    $notes += "selected paths: all repository workflow files ($($repoRecords.Count))"
}

if ($selectorProvided -and $null -ne $state -and $Mode -in @('RepoToRuntime', 'RuntimeToRepo')) {
    # A selective sync carries the existing baseline forward verbatim. Only
    # selected paths are allowed to be added, updated, or removed below.
    foreach ($path in $state.Files.Keys) { $stateFilesAfter[$path] = $state.Files[$path] }
}

switch ($Mode) {
    'Status' {
        $notes += "repository files: $($repoRecords.Count)"
        $notes += "runtime files: $($runtimeRecords.Count)"
        if ($runtimeExtras.Count -gt 0) {
            $notes += "runtime extras (preserved): $($runtimeExtras.RelativePath -join ', ')"
        }
        if ($runtimeUnsupported.Count -gt 0) {
            $notes += "runtime unsupported extras (preserved): $($runtimeUnsupported -join ', ')"
        }
        if ($null -eq $state) {
            $notes += 'baseline state: missing (Initialize before destructive sync)'
        }
        else {
            $statePaths = New-Map
            foreach ($path in $state.Files.Keys) { $statePaths[$path] = $true }
            $repoHashes = Get-TreeHashes -Map $repoMap
            $runtimeHashes = Get-TreeHashes -Map $runtimeMap
            $changedRepo = @()
            $changedRuntime = @()
            $statusPaths = if ($selectorProvided) { @($selectedPaths) } else { @(Get-UnionPaths -First $state.Files -Second $repoMap -Third $runtimeMap) }
            foreach ($path in $statusPaths) {
                $baselineHash = Get-StateHash -Files $state.Files -Path $path
                if ($null -eq $baselineHash -and -not $repoHashes.ContainsKey($path)) {
                    continue
                }
                $repoHash = if ($repoHashes.ContainsKey($path)) { $repoHashes[$path] } else { $null }
                $runtimeHash = if ($runtimeHashes.ContainsKey($path)) { $runtimeHashes[$path] } else { $null }
                if ($repoHash -ne $baselineHash) { $changedRepo += $path }
                if ($runtimeHash -ne $baselineHash) { $changedRuntime += $path }
            }
            $notes += "baseline state: present ($($state.Files.Count) files)"
            $notes += "repository changes vs baseline: $($changedRepo.Count)"
            $notes += "runtime changes vs baseline: $($changedRuntime.Count)"
            if ($changedRepo.Count -gt 0) { $notes += "repository changed paths: $($changedRepo -join ', ')" }
            if ($changedRuntime.Count -gt 0) { $notes += "runtime changed paths: $($changedRuntime -join ', ')" }
        }
    }
    'Initialize' {
        if ($selectorProvided) {
            throw 'Initialize does not support RelativePath; initialize the complete equal repository/runtime tree first.'
        }
        # Initialization is intentionally stricter than later sync: no
        # runtime-only metadata or unsupported files may already exist, since
        # the initial managed set must be unambiguous.
        $runtimeUnexpected = @($runtimeMap.Keys | Where-Object { -not $repoMap.ContainsKey($_) })
        if (-not (Test-TreeEqual -First $repoMap -Second $runtimeMap) -or
            $runtimeUnexpected.Count -gt 0 -or
            $runtimeUnsupported.Count -gt 0) {
            throw 'Initialize requires repository and runtime managed workflow trees to be equal.'
        }
        foreach ($record in $repoRecords) { $stateFilesAfter[$record.RelativePath] = $record.Hash }
        $notes += "initialization ready for $($repoRecords.Count) files"
    }
    'RepoToRuntime' {
        if ($null -eq $state) {
            throw 'RepoToRuntime requires an initialized baseline; run Initialize -Apply after confirming equal trees.'
        }
        else {
            foreach ($path in $pathsToProcess) {
                $baselineHash = Get-StateHash -Files $state.Files -Path $path
                $repoRecord = if ($repoMap.ContainsKey($path)) { $repoMap[$path] } else { $null }
                $runtimeRecord = if ($runtimeMap.ContainsKey($path)) { $runtimeMap[$path] } else { $null }
                if ($null -eq $baselineHash -and $null -eq $repoRecord) {
                    # Runtime-only extras (for example ComfyUI's .index.json)
                    # are never part of the sync baseline.
                    continue
                }
                $repoHash = if ($null -ne $repoRecord) { $repoRecord.Hash } else { $null }
                $runtimeHash = if ($null -ne $runtimeRecord) { $runtimeRecord.Hash } else { $null }
                $repoChanged = $repoHash -ne $baselineHash
                $runtimeChanged = $runtimeHash -ne $baselineHash

                if ($null -ne $repoRecord -and $null -ne $runtimeRecord -and
                    $repoHash -eq $runtimeHash -and
                    $repoRecord.RawHash -ne $runtimeRecord.RawHash) {
                    # The managed content is already semantically equal, but
                    # the runtime still has CRLF/BOM bytes. Normalize it to
                    # the canonical repository bytes without treating it as
                    # an edit conflict.
                    Add-Operation -Operations $operations -Action Copy -RelativePath $path -SourcePath $repoRecord.FullPath -DestinationPath (Join-Path $runtimeRoot (Convert-RelativeToNative -RelativePath $path)) -Bytes $repoRecord.Bytes -SourceRoot $repositoryRoot -DestinationRoot $runtimeRoot -ExpectedSourceExists $true -ExpectedSourceHash $repoRecord.Hash -ExpectedSourceRawHash $repoRecord.RawHash -ExpectedDestinationExists $true -ExpectedDestinationHash $runtimeRecord.Hash -ExpectedDestinationRawHash $runtimeRecord.RawHash
                    continue
                }

                if ($repoChanged -and $runtimeChanged) {
                    if ($repoHash -eq $runtimeHash) {
                        # Both sides converged to the same normalized bytes
                        # (including a simultaneous deletion); accept the
                        # merged result rather than manufacturing a conflict.
                        continue
                    }
                    $conflicts += "$path (repository and runtime both changed)"
                    continue
                }
                if (-not $repoChanged -and $runtimeChanged) {
                    # Runtime edits/deletions are never silently overwritten.
                    $conflicts += "$path (runtime changed)"
                    continue
                }
                if ($repoChanged -and -not $runtimeChanged) {
                    if ($null -eq $repoRecord) {
                        if (-not $IncludeDeletes) {
                            $conflicts += "$path (repository deletion requires -IncludeDeletes)"
                        }
                        else {
                            Add-Operation -Operations $operations -Action Delete -RelativePath $path -SourcePath (Join-Path $repositoryRoot (Convert-RelativeToNative -RelativePath $path)) -DestinationPath $runtimeRecord.FullPath -SourceRoot $repositoryRoot -DestinationRoot $runtimeRoot -ExpectedDestinationExists $true -ExpectedDestinationHash $runtimeRecord.Hash -ExpectedDestinationRawHash $runtimeRecord.RawHash
                        }
                    }
                    else {
                        Add-Operation -Operations $operations -Action Copy -RelativePath $path -SourcePath $repoRecord.FullPath -DestinationPath (Join-Path $runtimeRoot (Convert-RelativeToNative -RelativePath $path)) -Bytes $repoRecord.Bytes -SourceRoot $repositoryRoot -DestinationRoot $runtimeRoot -ExpectedSourceExists $true -ExpectedSourceHash $repoRecord.Hash -ExpectedSourceRawHash $repoRecord.RawHash -ExpectedDestinationExists ($null -ne $runtimeRecord) -ExpectedDestinationHash $(if ($null -ne $runtimeRecord) { $runtimeRecord.Hash } else { '' }) -ExpectedDestinationRawHash $(if ($null -ne $runtimeRecord) { $runtimeRecord.RawHash } else { '' })
                    }
                }
            }
            if ($conflicts.Count -gt 0) { throw "RepoToRuntime refused: $($conflicts -join ', ')" }
            if ($selectorProvided) {
                foreach ($path in $selectedPaths) {
                    if ($repoMap.ContainsKey($path)) { $stateFilesAfter[$path] = $repoMap[$path].Hash }
                    else { [void]$stateFilesAfter.Remove($path) }
                }
            }
            else {
                foreach ($record in $repoRecords) { $stateFilesAfter[$record.RelativePath] = $record.Hash }
            }
        }
        if ($runtimeExtras.Count -gt 0) {
            $notes += "runtime extras (preserved): $($runtimeExtras.RelativePath -join ', ')"
        }
        if ($runtimeUnsupported.Count -gt 0) {
            $notes += "runtime unsupported extras (preserved): $($runtimeUnsupported -join ', ')"
        }
    }
    'RuntimeToRepo' {
        if ($null -eq $state) {
            throw 'RuntimeToRepo requires an initialized baseline; run Initialize -Apply before capturing runtime edits.'
        }
        else {
            foreach ($path in $pathsToProcess) {
                $baselineHash = Get-StateHash -Files $state.Files -Path $path
                $repoRecord = if ($repoMap.ContainsKey($path)) { $repoMap[$path] } else { $null }
                $runtimeRecord = if ($runtimeMap.ContainsKey($path)) { $runtimeMap[$path] } else { $null }
                if ($null -eq $baselineHash -and $null -eq $repoRecord) {
                    if ($IncludeRuntimeExtras -and $null -ne $runtimeRecord -and $runtimeRecord.Name -notlike '*.index.json') {
                        Add-Operation -Operations $operations -Action Copy -RelativePath $path -SourcePath $runtimeRecord.FullPath -DestinationPath (Join-Path $repositoryRoot (Convert-RelativeToNative -RelativePath $path)) -Bytes $runtimeRecord.Bytes -SourceRoot $runtimeRoot -DestinationRoot $repositoryRoot -ExpectedSourceExists $true -ExpectedSourceHash $runtimeRecord.Hash -ExpectedSourceRawHash $runtimeRecord.RawHash -ExpectedDestinationExists ($null -ne $repoRecord) -ExpectedDestinationHash $(if ($null -ne $repoRecord) { $repoRecord.Hash } else { '' }) -ExpectedDestinationRawHash $(if ($null -ne $repoRecord) { $repoRecord.RawHash } else { '' })
                    }
                    continue
                }
                $repoHash = if ($null -ne $repoRecord) { $repoRecord.Hash } else { $null }
                $runtimeHash = if ($null -ne $runtimeRecord) { $runtimeRecord.Hash } else { $null }
                $repoChanged = $repoHash -ne $baselineHash
                $runtimeChanged = $runtimeHash -ne $baselineHash

                if ($repoChanged -and $runtimeChanged) {
                    if ($repoHash -eq $runtimeHash) {
                        # Concurrent edits that converge to identical
                        # normalized bytes are already merged.
                        continue
                    }
                    $conflicts += "$path (repository and runtime both changed)"
                    continue
                }
                if ($repoChanged -and -not $runtimeChanged) {
                    $conflicts += "$path (repository changed; capture would overwrite a newer repository file)"
                    continue
                }
                if ($runtimeChanged -and -not $repoChanged) {
                    if ($null -eq $runtimeRecord) {
                        if (-not $IncludeDeletes) {
                            $conflicts += "$path (runtime deletion requires -IncludeDeletes)"
                        }
                        elseif ($null -ne $repoRecord) {
                            Add-Operation -Operations $operations -Action Delete -RelativePath $path -SourcePath (Join-Path $runtimeRoot (Convert-RelativeToNative -RelativePath $path)) -DestinationPath $repoRecord.FullPath -SourceRoot $runtimeRoot -DestinationRoot $repositoryRoot -ExpectedDestinationExists $true -ExpectedDestinationHash $repoRecord.Hash -ExpectedDestinationRawHash $repoRecord.RawHash
                        }
                    }
                    else {
                        Add-Operation -Operations $operations -Action Copy -RelativePath $path -SourcePath $runtimeRecord.FullPath -DestinationPath (Join-Path $repositoryRoot (Convert-RelativeToNative -RelativePath $path)) -Bytes $runtimeRecord.Bytes -SourceRoot $runtimeRoot -DestinationRoot $repositoryRoot -ExpectedSourceExists $true -ExpectedSourceHash $runtimeRecord.Hash -ExpectedSourceRawHash $runtimeRecord.RawHash -ExpectedDestinationExists ($null -ne $repoRecord) -ExpectedDestinationHash $(if ($null -ne $repoRecord) { $repoRecord.Hash } else { '' }) -ExpectedDestinationRawHash $(if ($null -ne $repoRecord) { $repoRecord.RawHash } else { '' })
                    }
                }
            }
            if ($conflicts.Count -gt 0) { throw "RuntimeToRepo refused: $($conflicts -join ', ')" }
            # Re-read after capture below so state reflects the canonical bytes.
            if ($selectorProvided) {
                foreach ($path in $selectedPaths) {
                    if ($repoMap.ContainsKey($path)) { $stateFilesAfter[$path] = $repoMap[$path].Hash }
                    else { [void]$stateFilesAfter.Remove($path) }
                }
            }
            else {
                foreach ($record in $repoRecords) { $stateFilesAfter[$record.RelativePath] = $record.Hash }
            }
        }
        if ($runtimeExtras.Count -gt 0) {
            $ignoredExtras = @($runtimeExtras | Where-Object { $_.Name -like '*.index.json' })
            $captureExtras = @($runtimeExtras | Where-Object { $_.Name -notlike '*.index.json' })
            if ($ignoredExtras.Count -gt 0) {
                $notes += "runtime metadata extras (ignored): $($ignoredExtras.RelativePath -join ', ')"
            }
            if ($captureExtras.Count -gt 0) {
                $notes += "runtime extras (capture candidates): $($captureExtras.RelativePath -join ', ')"
            }
        }
        if ($runtimeUnsupported.Count -gt 0) {
            $notes += "runtime unsupported extras (preserved): $($runtimeUnsupported -join ', ')"
        }
    }
}

foreach ($note in $notes) { Write-Output $note }
foreach ($operation in $operations) { Write-Output (Format-Operation -Operation $operation) }

$mutatingMode = $Mode -in @('Initialize', 'RepoToRuntime', 'RuntimeToRepo')
if ($mutatingMode -and -not $Apply) {
    Write-Output 'dry-run: no files or state changed (rerun with -Apply to commit the planned operation)'
    exit 0
}

$backupPath = $null
$lockStream = $null
try {
    if ($mutatingMode) {
        # Serialize writers in this workspace. The lock is acquired only for
        # -Apply, after dry-run planning has completed.
        $lockPath = Join-Path (Split-Path -Parent $stateFullPath) 'workflow-sync.lock'
        $lockStream = Open-SyncLock -Path $lockPath
        Assert-PlanSnapshotUnchanged `
            -RepositoryRoot $repositoryRoot `
            -RuntimeRoot $runtimeRoot `
            -StatePath $stateFullPath `
            -ExpectedRepositoryFingerprint $planRepositoryFingerprint `
            -ExpectedRuntimeFingerprint $planRuntimeFingerprint `
            -ExpectedStateFingerprint $planStateFingerprint
    }

    if ($Mode -eq 'Initialize') {
        # State creation is itself a write. Re-read both trees immediately
        # before recording the baseline so an edit during planning cannot
        # create a stale state file. Initialization does not tolerate any
        # runtime extra, including .index.json.
        $repoBeforeState = @(Get-WorkflowRecords -Root $repositoryRoot -Canonical)
        $runtimeBeforeState = @(Get-WorkflowRecords -Root $runtimeRoot)
        $runtimeUnsupportedBeforeState = @(Get-ChildItem -LiteralPath $runtimeRoot -File -Force -Recurse |
                Where-Object { $_.Extension.ToLowerInvariant() -notin @('.json', '.txt') })
        $repoBeforeStateMap = Convert-ToMap -Records $repoBeforeState
        $runtimeBeforeStateMap = Convert-ToMap -Records $runtimeBeforeState
        if (-not (Test-TreeEqual -First $repoBeforeStateMap -Second $runtimeBeforeStateMap) -or
            $runtimeUnsupportedBeforeState.Count -gt 0) {
            throw 'Initialize precondition failed: repository/runtime trees changed during planning.'
        }
        Assert-PlanSnapshotUnchanged `
            -RepositoryRoot $repositoryRoot `
            -RuntimeRoot $runtimeRoot `
            -StatePath $stateFullPath `
            -ExpectedRepositoryFingerprint $planRepositoryFingerprint `
            -ExpectedRuntimeFingerprint $planRuntimeFingerprint `
            -ExpectedStateFingerprint $planStateFingerprint
        $stateFilesAfter = New-Map
        foreach ($record in $repoBeforeState) { $stateFilesAfter[$record.RelativePath] = $record.Hash }
    }

    if ($operations.Count -gt 0) {
        $backupPath = Invoke-Operations `
            -Operations $operations `
            -BackupRoot $backupRoot `
            -RepositoryRoot $repositoryRoot `
            -RuntimeRoot $runtimeRoot `
            -StatePath $stateFullPath `
            -ExpectedRepositoryFingerprint $planRepositoryFingerprint `
            -ExpectedRuntimeFingerprint $planRuntimeFingerprint `
            -ExpectedStateFingerprint $planStateFingerprint `
            -SelectivePaths $selectorProvided `
            -RepositoryRootInput $RepositoryWorkflowRoot `
            -RuntimeRootInput $RuntimeWorkflowRoot
        Write-Output "backup: $backupPath"
    }

    if ($Mode -eq 'RuntimeToRepo' -and $operations.Count -gt 0) {
        # Captured runtime content was normalized before writing. Re-read the
        # repo tree to ensure state records the exact canonical bytes now on
        # disk.
        $repoRecords = @(Get-WorkflowRecords -Root $repositoryRoot -Canonical)
        $repoMap = Convert-ToMap -Records $repoRecords
        if ($selectorProvided) {
            foreach ($path in $selectedPaths) {
                if ($repoMap.ContainsKey($path)) { $stateFilesAfter[$path] = $repoMap[$path].Hash }
                else { [void]$stateFilesAfter.Remove($path) }
            }
        }
        else {
            $stateFilesAfter = New-Map
            foreach ($record in $repoRecords) { $stateFilesAfter[$record.RelativePath] = $record.Hash }
        }
    }

    if ($mutatingMode) {
        # State will not be advanced if any snapshot, file expectation, write,
        # or postcondition above fails.
        Write-SyncState -Path $stateFullPath -RepositoryRoot $repositoryRoot -RuntimeRoot $runtimeRoot -Files $stateFilesAfter
        Write-Output "state: $stateFullPath"
    }
    Write-Output "mode: $Mode"
    Write-Output "repository files: $($repoMap.Count)"
    Write-Output "runtime files: $($runtimeMap.Count)"
}
finally {
    if ($null -ne $lockStream) {
        $lockStream.Dispose()
    }
}
