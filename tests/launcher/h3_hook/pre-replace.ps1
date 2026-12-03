$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$candidate = Join-Path $repo 'scripts/generation-studio.ps1'
$FixtureRoot = Join-Path $repo ('.runtime/launcher-h3-regression-' + [guid]::NewGuid().ToString('N'))
if (Test-Path -LiteralPath $FixtureRoot) { throw 'fixture already exists' }
New-Item -ItemType Directory -Path $FixtureRoot -ErrorAction Stop | Out-Null
$tokens=$null; $errors=$null
$ast=[System.Management.Automation.Language.Parser]::ParseFile($candidate,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw 'candidate parse error' }
function Import-Actual([string]$name, [string]$inject='') {
    $node=$ast.Find({param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$true)
    if (!$node) { throw "missing $name" }
    $text=$node.Extent.Text.Replace("function $name", "function script:$name")
    if ($inject) {
        $anchor='if ((Get-FileHash -LiteralPath $Plan.Source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash -or'
        if (($text.Split(@($anchor),[StringSplitOptions]::None).Count -ne 2)) { throw 'boundary anchor mismatch' }
        $text=$text.Replace($anchor, "Invoke-FixtureMutation `$Plan; $anchor")
        $replace='[IO.File]::Replace($stage, $Plan.Destination, [System.Management.Automation.Language.NullString]::Value)'
        if (!$text.Contains($replace)) { throw 'replace anchor missing' }
        $text=$text.Replace($replace, "`$script:replaceReached++; $replace")
    }
    . ([scriptblock]::Create($text))
}
function Assert-That($value,[string]$message) { if (!$value) { throw $message } }
function Assert-StartNotCanceled { }
function Ensure-Directories { $script:startCalls++; throw 'unexpected start' }
function Get-Config { $script:startCalls++; throw 'unexpected start' }
function Invoke-FixtureMutation($plan) {
    $script:boundaryCalls++
    if ($script:kind -ne 'positive') {
        $target=switch ($script:kind) { source {$plan.Source} destination {$plan.Destination} backup {$plan.Backup} }
        [IO.File]::WriteAllText($target,"mutated $script:kind bytes")
    }
}
foreach ($name in @('Assert-H3HookStartAllowed','Begin-H3HookUpdate','Start-All','Restart-Comfy')) { Import-Actual $name }
Import-Actual 'Install-H3HookAfterStop' 'boundary'
$fixture=Join-Path $FixtureRoot ('fixture-pre-replace-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $fixture -ErrorAction Stop | Out-Null
foreach ($kind in @('source','destination','backup','positive')) {
    $script:kind=$kind; $script:boundaryCalls=0; $script:replaceReached=0; $script:startCalls=0
    $case=Join-Path $fixture $kind; $script:RepoRoot=Join-Path $case 'repo'
    $markerRoot=Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance'
    $src=Join-Path $case 'source.py'; $dst=Join-Path $case 'hook/destination.py'; $backup=Join-Path $case 'backup/old.py'
    New-Item -ItemType Directory -Path $case,(Split-Path $dst),(Split-Path $backup) -Force | Out-Null
    [IO.File]::WriteAllText($src,'fresh new fixture bytes'); [IO.File]::WriteAllText($dst,'fresh old fixture bytes'); [IO.File]::WriteAllText($backup,'fresh old fixture bytes')
    $old=(Get-FileHash $dst -Algorithm SHA256).Hash; $new=(Get-FileHash $src -Algorithm SHA256).Hash
    $plan=[pscustomobject]@{Source=$src;Destination=$dst;BackupRoot=(Split-Path $backup);Backup=$backup;MarkerRoot=$markerRoot;Marker=(Join-Path $markerRoot 'in-progress.marker');OldHash=$old;NewHash=$new;InstalledHash=$old}
    Begin-H3HookUpdate $plan
    $failure=''; try { Install-H3HookAfterStop $plan } catch { $failure=$_.Exception.Message }
    Assert-That ($script:boundaryCalls -eq 1) "$kind boundary not reached once"
    if ($kind -eq 'positive') {
        Assert-That (!$failure -and $script:replaceReached -eq 1) "positive replace failed: $failure"
        Assert-That ((Get-FileHash $dst).Hash -eq $new) 'positive destination mismatch'
        Assert-That ((Get-FileHash $backup).Hash -eq $old) 'positive backup mismatch'
        Write-Output 'PASS positive: atomic replace reached once; destination new; backup old'
        continue
    }
    Assert-That ($failure -like '*置換直前の hash*') "$kind wrong failure: $failure"
    Assert-That ($script:replaceReached -eq 0) "$kind reached replace"
    $changedPath=switch ($kind) {source {$src} destination {$dst} backup {$backup}}
    Assert-That ((Get-FileHash $changedPath).Hash -ne $(if ($kind -eq 'source') {$new} else {$old})) "$kind mutation missing"
    if ($kind -ne 'destination') { Assert-That ((Get-FileHash $dst).Hash -eq $old) "$kind changed old destination" }
    else { Assert-That ([IO.File]::ReadAllText($dst) -eq 'mutated destination bytes') 'destination changed beyond injected mutation' }
    Assert-That (Test-Path -LiteralPath $plan.Marker) "$kind marker missing"
    foreach ($operation in @('start','restart')) {
        $message=''; try { if ($operation -eq 'start') { Start-All } else { Restart-Comfy } } catch { $message=$_.Exception.Message }
        Assert-That ($message -like '*H3 更新が未完了*') "$kind $operation not blocked by marker: $message"
    }
    Assert-That ($script:startCalls -eq 0) "$kind unexpected service/mock start"
    Write-Output "PASS $kind : mutation detected at pre-replace guard; replace=0; destination safe; marker retained; start/restart blocked; starts=0"
}
Write-Output "FIXTURE $fixture"
