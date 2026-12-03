[CmdletBinding()]
param(
    [string]$WorkflowRoot = "",
    [string]$InventoryPath = "",
    [string]$RuntimeRoot = "D:\tool\ComfyUI_windows_portable\ComfyUI\user\default\workflows",
    [switch]$CompareRuntime,
    [switch]$RequireExactRuntimeBytes,
    [switch]$RequireClean,
    [switch]$RequirePushed,
    [ValidateRange(0, 1000000)]
    [int]$ExpectedCount = 0
)

$ErrorActionPreference = "Stop"

# Windows PowerShellのparam既定値ではPSScriptRootが未確定の場合がある。
# script本体へ入ってから正本rootを解決し、明示したrootはそのまま使う。
if ([string]::IsNullOrWhiteSpace($WorkflowRoot)) {
    $WorkflowRoot = Join-Path $PSScriptRoot "..\workflows"
}

$utf8Strict = New-Object System.Text.UTF8Encoding($false, $true)
$secretPattern = '(?i)(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer\s+[A-Za-z0-9._-]{20,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}|"(api[_-]?key|access[_-]?token|secret|password|cookie)"\s*:\s*"[^"]{8,}")'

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

function Read-CanonicalText {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$AllowBom,
        [switch]$NormalizeLineEndings
    )

    $bytes = [IO.File]::ReadAllBytes($Path)
    $hasBom = $bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF
    if ($hasBom -and -not $AllowBom) {
        throw "UTF-8 BOM is not allowed: $Path"
    }
    if ($hasBom) {
        if ($bytes.Length -eq 3) {
            $bytes = [byte[]]@()
        }
        else {
            $bytes = [byte[]]$bytes[3..($bytes.Length - 1)]
        }
    }

    try {
        $text = $utf8Strict.GetString($bytes)
    }
    catch {
        throw "Invalid UTF-8: $Path ($($_.Exception.Message))"
    }
    if ($NormalizeLineEndings) {
        $text = $text -replace "`r`n", "`n" -replace "`r", "`n"
    }
    return [pscustomobject]@{
        Text = $text
        Bytes = [Text.Encoding]::UTF8.GetBytes($text)
        RawHash = Get-Sha256 -Bytes ([IO.File]::ReadAllBytes($Path))
        HadBom = $hasBom
    }
}

function Get-WorkflowFiles {
    param(
    [Parameter(Mandatory = $true)][string]$Root,
        [switch]$Runtime,
        [switch]$AllowUnsupported
    )

    $resolvedRoot = Resolve-Directory -Path $Root
    $nestedGit = @(Get-ChildItem -LiteralPath $resolvedRoot -Force -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -eq '.git' })
    if ($nestedGit.Count -gt 0) {
        throw "Nested Git metadata is not allowed below workflow root: $($nestedGit.FullName -join ', ')"
    }

    $unsupported = @(Get-ChildItem -LiteralPath $resolvedRoot -File -Force -Recurse |
            Where-Object { $_.Extension.ToLowerInvariant() -notin @('.json', '.txt') })
    if ($unsupported.Count -gt 0 -and -not $AllowUnsupported) {
        throw "Unsupported files below canonical workflow root: $($unsupported.FullName -join ', ')"
    }

    $records = @()
    $files = @(Get-ChildItem -LiteralPath $resolvedRoot -File -Force -Recurse |
            Where-Object { $_.Extension.ToLowerInvariant() -in @('.json', '.txt') } |
            Sort-Object FullName)
    foreach ($file in $files) {
        $read = Read-CanonicalText -Path $file.FullName -AllowBom:$Runtime -NormalizeLineEndings:$Runtime
        if (-not $Runtime -and $read.Text.Contains("`r")) {
            throw "CR line ending is not allowed: $($file.FullName)"
        }
        $records += [pscustomobject]@{
            RelativePath = Get-RelativePath -Root $resolvedRoot -Path $file.FullName
            FullPath = $file.FullName
            Name = $file.Name
            Extension = $file.Extension.ToLowerInvariant()
            Text = $read.Text
            Bytes = $read.Bytes
            Hash = Get-Sha256 -Bytes $read.Bytes
            RawHash = $read.RawHash
            HadBom = $read.HadBom
        }
    }
    return $records
}

if (-not $InventoryPath) {
    $InventoryPath = Join-Path $PSScriptRoot "..\docs\workflow-inventory.md"
}

$resolvedWorkflowRoot = Resolve-Directory -Path $WorkflowRoot
$resolvedInventory = (Resolve-Path -LiteralPath $InventoryPath).Path
$repoRoot = (& git -C (Split-Path -Parent $resolvedWorkflowRoot) rev-parse --show-toplevel 2>$null | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $repoRoot) {
    throw "Workflow root is not inside a Git repository: $resolvedWorkflowRoot"
}
$repoRoot = (Resolve-Path -LiteralPath $repoRoot).Path.TrimEnd('\')

$workflowFiles = @(Get-WorkflowFiles -Root $resolvedWorkflowRoot)
$expectedCountMismatch = $ExpectedCount -gt 0 -and $workflowFiles.Count -ne $ExpectedCount
if ($expectedCountMismatch) {
    throw "Expected $ExpectedCount canonical workflow files, got $($workflowFiles.Count)."
}
$jsonFiles = @($workflowFiles | Where-Object Extension -eq '.json')
$textFiles = @($workflowFiles | Where-Object Extension -eq '.txt')
$parseErrors = @()
$linkErrors = @()
$secretLikeFiles = @()

foreach ($file in $workflowFiles) {
    if ($file.Text -match $secretPattern) {
        $secretLikeFiles += "worktree:$($file.RelativePath)"
    }
    if ($file.Extension -ne '.json') {
        continue
    }

    try {
        $document = $file.Text | ConvertFrom-Json
    }
    catch {
        $parseErrors += $file.RelativePath
        continue
    }

    $propertyNames = @($document.PSObject.Properties.Name)
    if ($propertyNames -notcontains 'nodes' -or $propertyNames -notcontains 'links') {
        continue
    }
    $nodeIds = @{}
    foreach ($node in @($document.nodes)) {
        if ($null -eq $node -or $null -eq $node.id) {
            $linkErrors += "$($file.RelativePath): node is missing id"
            continue
        }
        $nodeIds[[string]$node.id] = $true
    }
    foreach ($link in @($document.links)) {
        $linkValues = @($link)
        if ($linkValues.Count -lt 4) {
            $linkErrors += "$($file.RelativePath): invalid link format"
            continue
        }
        $originId = [string]$linkValues[1]
        $targetId = [string]$linkValues[3]
        if (-not $nodeIds.ContainsKey($originId) -or -not $nodeIds.ContainsKey($targetId)) {
            $linkErrors += "$($file.RelativePath): missing node reference"
        }
    }
}

$inventoryLines = Get-Content -LiteralPath $resolvedInventory -Encoding UTF8
$inventoryFiles = @(
    $inventoryLines |
        Where-Object { $_ -match '^\|\s*[^|]+\.(json|txt)\s*\|' } |
        ForEach-Object { (($_ -split '\|')[1].Trim()).Replace('\', '/') } |
        Sort-Object -Unique
)
$actualFiles = @($workflowFiles | ForEach-Object RelativePath | Sort-Object -Unique)
$inventoryDiff = @(Compare-Object -ReferenceObject $actualFiles -DifferenceObject $inventoryFiles)

$previousOutputEncoding = $OutputEncoding
$previousConsoleOutputEncoding = [Console]::OutputEncoding
$utf8NativeOutputEncoding = New-Object System.Text.UTF8Encoding($false, $true)
try {
    # Windows PowerShell 5 may decode native Git output with the caller's
    # codepage.  Keep the change scoped to this ls-files read so Japanese
    # workflow paths compare by their actual UTF-8 names.
    $OutputEncoding = $utf8NativeOutputEncoding
    [Console]::OutputEncoding = $utf8NativeOutputEncoding
    $tracked = @(& git -C $repoRoot -c core.quotepath=false ls-files -- 'workflows' 2>$null |
            Where-Object { $_ -match '(?i)\.(json|txt)$' } |
            ForEach-Object { $_.Replace('\', '/') })
}
finally {
    $OutputEncoding = $previousOutputEncoding
    [Console]::OutputEncoding = $previousConsoleOutputEncoding
}
$trackedSet = @{}
foreach ($path in $tracked) { $trackedSet[$path] = $true }
$indexMismatches = @()
$actualRepoPaths = @{}
foreach ($file in $workflowFiles) {
    $repoRelative = Get-RelativePath -Root $repoRoot -Path $file.FullPath
    $repoRelative = $repoRelative.Replace('\', '/')
    $actualRepoPaths[$repoRelative] = $true
    if (-not $trackedSet.ContainsKey($repoRelative)) {
        $indexMismatches += $repoRelative
    }
    else {
        $indexHash = (& git -C $repoRoot rev-parse ":$repoRelative" 2>$null | Out-String).Trim()
        $workingHash = (& git -C $repoRoot hash-object --no-filters -- $file.FullPath 2>$null | Out-String).Trim()
        if ($LASTEXITCODE -ne 0 -or -not $indexHash -or $indexHash -ne $workingHash) {
            $indexMismatches += "$repoRelative (index bytes differ)"
        }
    }
    & git -C $repoRoot check-ignore -q -- $repoRelative 2>$null
    if ($LASTEXITCODE -eq 0) {
        $indexMismatches += "$repoRelative (ignored)"
    }
}
foreach ($path in $tracked) {
    if (-not $actualRepoPaths.ContainsKey($path)) {
        $indexMismatches += "$path (tracked but missing)"
    }
}

$runtimeDiff = @()
$runtimeExtras = @()
if ($CompareRuntime) {
    if (-not (Test-Path -LiteralPath $RuntimeRoot -PathType Container)) {
        throw "Runtime workflow directory does not exist: $RuntimeRoot"
    }
    $runtimeFiles = @(Get-WorkflowFiles -Root $RuntimeRoot -Runtime -AllowUnsupported)
    $runtimeUnsupported = @(Get-ChildItem -LiteralPath (Resolve-Path -LiteralPath $RuntimeRoot).Path -File -Force -Recurse |
            Where-Object { $_.Extension.ToLowerInvariant() -notin @('.json', '.txt') } |
            ForEach-Object { Get-RelativePath -Root $RuntimeRoot -Path $_.FullName })
    $repoMap = @{}
    foreach ($file in $workflowFiles) { $repoMap[$file.RelativePath] = $file }
    $runtimeMap = @{}
    foreach ($file in $runtimeFiles) { $runtimeMap[$file.RelativePath] = $file }
    foreach ($file in $runtimeFiles) {
        if (-not $repoMap.ContainsKey($file.RelativePath)) {
            $runtimeExtras += $file.RelativePath
        }
    }
    foreach ($path in $repoMap.Keys) {
        if (-not $runtimeMap.ContainsKey($path)) {
            $runtimeDiff += "$path (missing at runtime)"
        }
        elseif ($repoMap[$path].Hash -ne $runtimeMap[$path].Hash) {
            $runtimeDiff += "$path (normalized hash differs)"
        }
        elseif ($RequireExactRuntimeBytes -and $repoMap[$path].RawHash -ne $runtimeMap[$path].RawHash) {
            $runtimeDiff += "$path (raw bytes differ)"
        }
    }
}

if ($parseErrors.Count -gt 0) {
    throw "JSON parse failed: $($parseErrors -join ', ')"
}
if ($linkErrors.Count -gt 0) {
    throw "UI workflow link validation failed: $($linkErrors -join ', ')"
}
if ($secretLikeFiles.Count -gt 0) {
    throw "Potential secret values detected: $($secretLikeFiles -join ', ')"
}
if ($indexMismatches.Count -gt 0) {
    throw "Workflow Git tracking differs from canonical files: $($indexMismatches -join ', ')"
}
if ($inventoryDiff.Count -gt 0) {
    throw "Inventory does not match workflow files: $($inventoryDiff | Out-String)"
}
if ($runtimeDiff.Count -gt 0) {
    throw "Runtime workflow copy differs from canonical files: $($runtimeDiff -join ', ')"
}

$status = @(& git -C $repoRoot status --porcelain 2>$null)
if ($RequireClean -and $status.Count -gt 0) {
    throw "Workbench working tree has uncommitted changes."
}

if ($RequirePushed) {
    $head = (& git -C $repoRoot rev-parse HEAD).Trim()
    $upstream = (& git -C $repoRoot rev-parse '@{u}' 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $upstream) {
        throw "Workbench repository has no upstream."
    }
    if ($head -ne $upstream) {
        throw "Workbench HEAD does not match upstream."
    }
    $branch = (& git -C $repoRoot symbolic-ref --short HEAD).Trim()
    if ($branch -ne 'main') {
        throw "Workbench must be on main for this workflow operation (current: $branch)."
    }
    $remoteName = (& git -C $repoRoot config --get "branch.$branch.remote" 2>$null | Out-String).Trim()
    if (-not $remoteName) {
        throw "Workbench branch has no configured remote."
    }
    $remoteUrl = (& git -C $repoRoot remote get-url $remoteName 2>$null | Out-String).Trim()
    if (-not $remoteUrl -or $remoteUrl -match '73[-_]ComfyUI[-_]Workflows') {
        throw "Workbench upstream must not use the retired workflow repository: $remoteUrl"
    }
}

Write-Output "canonical workflow files: $($workflowFiles.Count)"
Write-Output "JSON parse: $($jsonFiles.Count)/$($jsonFiles.Count) OK"
Write-Output "prompt text: $($textFiles.Count)"
Write-Output "UI link references: OK"
Write-Output "inventory: $($inventoryFiles.Count)/$($actualFiles.Count) OK"
Write-Output "secret-like values: 0"
Write-Output "Workbench Git tracking: $($workflowFiles.Count)/$($workflowFiles.Count) OK"
if ($CompareRuntime) {
    Write-Output "runtime comparison: $($workflowFiles.Count)/$($workflowFiles.Count) OK"
    if ($runtimeExtras.Count -gt 0) {
        Write-Output "runtime extras (preserved): $($runtimeExtras -join ', ')"
    }
    if ($runtimeUnsupported.Count -gt 0) {
        Write-Output "runtime unsupported extras (preserved): $($runtimeUnsupported -join ', ')"
    }
}
if ($RequireClean) {
    Write-Output "workflow working tree: clean"
}
if ($RequirePushed) {
    Write-Output "Workbench upstream: synchronized"
}
