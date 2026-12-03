$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$candidate = Join-Path $repo 'scripts/generation-studio.ps1'
$FixtureRoot = Join-Path $repo ('.runtime/launcher-h3-regression-' + [guid]::NewGuid().ToString('N'))
if (Test-Path -LiteralPath $FixtureRoot) { throw 'fixture already exists' }
New-Item -ItemType Directory -Path $FixtureRoot -ErrorAction Stop | Out-Null
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($candidate, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw "候補の構文エラー: $($errors[0])" }
function Import-CandidateFunction([string]$name) {
    $node = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
    if ($null -eq $node) { throw "関数がありません: $name" }
    . ([scriptblock]::Create($node.Extent.Text.Replace("function $name", "function script:$name")))
}
Import-CandidateFunction 'Restart-Comfy'
# 実 guard が必要とする実 helper を明示 path で解決する（既定の $PSScriptRoot 隣は
# AST 抽出では fixture 側にないため使えない。製品 helper は凍結・読取のみ）。
$script:QwenHookHelperPath = Join-Path $repo 'scripts/qwen-image21-comfy-hook.ps1'
# 実 guard は $RepoRoot 配下の marker を見る。後半と同じ合成 repo を先に指す。
$script:RepoRoot = Join-Path $FixtureRoot 'fixture-repo'
function Import-CandidateFunctionAs([string]$name, [string]$asName) {
    $node = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
    if ($null -eq $node) { throw "関数がありません: $name" }
    . ([scriptblock]::Create($node.Extent.Text.Replace("function $name", "function script:$asName")))
}
Import-CandidateFunction 'Import-QwenHookHelper'
Import-CandidateFunctionAs 'Assert-QwenHookStartAllowed' 'Assert-QwenHookStartAllowedReal'
Import-CandidateFunctionAs 'Assert-H3HookStartAllowed' 'Assert-H3HookStartAllowedReal'
$script:trace = [Collections.Generic.List[string]]::new()
$script:case = ''
$script:managedCalls = 0
$script:root = [IO.Path]::GetFullPath((Join-Path $FixtureRoot 'fixture-comfy'))
function Get-RuntimeProperty($obj, $name, $default) {
    if ($null -eq $obj) { return $default }
    if ($obj -is [System.Collections.IDictionary]) { if ($obj.Contains($name)) { return $obj[$name] }; return $default }
    $p = $obj.PSObject.Properties[$name]; if ($null -eq $p) { return $default }; return $p.Value
}
function Set-RuntimeProperty($obj, $name, $value) { $obj[$name] = $value }
function Assert-H3HookStartAllowed($VerifiedPlan = $null) { $script:trace.Add('guard'); Assert-H3HookStartAllowedReal $VerifiedPlan }
function Assert-QwenHookStartAllowed($VerifiedQwenPlan = $null) { $script:trace.Add('guard'); Assert-QwenHookStartAllowedReal $VerifiedQwenPlan }
function Assert-StartNotCanceled { $script:trace.Add('cancel-check') }
function Get-Config { return @{ launcher_id='test'; comfy_root=$script:root; comfy_port=8188 } }
function Get-ComfyDisableCompiler($config) { return $false }
function Load-State { return $script:state }
function Get-ManagedProcess($component) {
    $script:managedCalls++
    if ($script:case -eq 'owner-change' -and $script:managedCalls -ge 2) { return $null }
    return @{ pid = 123 }
}
function New-ComfySupplementaryPathsConfig($config) { return $null }
function Get-PythonPath { return 'mock-python' }
function Assert-ComfyRestartIdle($config, $python) { $script:trace.Add('idle'); if ($script:case -eq 'busy') { throw 'busy' } }
function Initialize-H3HookUpdate($config) { $script:trace.Add('initialize'); if ($script:case -eq 'hash-mismatch') { throw 'hash mismatch' }; return [pscustomobject]@{ ok = $true } }
function Get-ControlComponentStatus($name, $comfy, $config) { $script:trace.Add('observed'); if ($script:case -eq 'starting') { return @{ status='starting'; ownership='owned' } }; return @{ status='running'; ownership='owned' } }
function Assert-H3ComfyReady($config, $comfy) { $script:trace.Add('ready') }
function Initialize-H3AliasUpdate($config) { return @{ Destination='fixture' } }
function Install-H3AliasAfterStop($plan) { }
function Assert-H3AliasSources($plan) { }
function Assert-H3AliasPackage($plan, $path, [switch]$Started) { }
function Get-NetTCPConnection { return }
function Begin-H3HookUpdate($plan) { $script:trace.Add('begin') }
function Get-CimInstance { return }
function Stop-Component($name, $component) { $script:trace.Add('stop'); if ($script:case -eq 'stop-failure') { throw 'stop failure' } }
function Install-H3HookAfterStop($plan) { $script:trace.Add('copy'); if ($script:case -eq 'copy-failure') { throw 'copy failure' } }
function Complete-H3HookUpdate($plan) { $script:trace.Add('complete') }
function Assert-H3AttestationRoutes($c) { if ($script:case -eq "route-fail") { throw "route failed" } }
function Wait-H3ComfyHealth($config, $state) { $script:trace.Add('health') }
function Save-State($state) { $script:trace.Add('save') }
function Ensure-Comfy($config, $state) {
    $script:trace.Add('start')
    if ($script:case -eq 'start-failure') { throw 'start failure' }
    $state.components.comfy = New-TestComfy
}
function Test-ComfyDisableCompilerArgument($line) { return $false }
function Write-ControlSurface($config, $state) { $script:trace.Add('surface') }
function New-TestComfy { return @{ owned=$true; status='running'; root_pid=123; pid=123; marker=$script:root; root_identity=@{pid=123;creation_date='date';executable='exe';command_line='line'}; disable_comfy_compiler=$false } }
function Assert-Condition($condition, [string]$message) { if (-not $condition) { throw $message } }
function Run-Flow([string]$case, [bool]$update, [bool]$shouldFail, [string[]]$must, [string[]]$mustNot) {
    $script:case=$case; $script:trace.Clear(); $script:managedCalls=0
    $script:state=@{launcher_id='test';components=@{comfy=(New-TestComfy)}}
    $failed=$false
    try { if ($update) { Restart-Comfy -UpdateHook } else { Restart-Comfy } } catch { $failed=$true }
    Assert-Condition ($failed -eq $shouldFail) "${case}: failure=$failed trace=$($script:trace -join ',')"
    foreach ($event in $must) { Assert-Condition ($script:trace.Contains($event)) "${case}: missing $event trace=$($script:trace -join ',')" }
    foreach ($event in $mustNot) { Assert-Condition (-not $script:trace.Contains($event)) "${case}: unexpected $event trace=$($script:trace -join ',')" }
    Write-Output "PASS flow $case"
}
# 実 H3 guard は marker の存在で拒否するため、normal-marker の直前に合成 marker を作る。
$h3MarkerDir = Join-Path $script:RepoRoot '.runtime/ph3-hook-lifecycle-maintenance'
$h3Marker = Join-Path $h3MarkerDir 'in-progress.marker'
[void](New-Item -ItemType Directory -Path $h3MarkerDir -Force -ErrorAction Stop)
[IO.File]::WriteAllText($h3Marker, 'H3 maintenance incomplete; inspect state and backup before recovery')
Run-Flow 'normal-marker' $false $true @('guard') @('idle','stop','start')
Remove-Item -LiteralPath $h3Marker -Force -ErrorAction Stop
Run-Flow 'normal' $false $false @('idle','stop','start','surface') @('initialize','copy','health','complete')
Run-Flow 'success' $true $false @('idle','initialize','stop','copy','start','health','complete','surface') @()
Run-Flow 'starting' $true $true @('initialize','observed') @('idle','stop','copy','start')
Run-Flow 'busy' $true $true @('idle') @('stop','copy','start')
Run-Flow 'owner-change' $true $true @('idle') @('copy','start')
Run-Flow 'hash-mismatch' $true $true @('initialize') @('stop','copy','start')
Run-Flow 'stop-failure' $true $true @('stop') @('copy','start')
Run-Flow 'copy-failure' $true $true @('stop','copy') @('start','complete')
Run-Flow 'start-failure' $true $true @('stop','copy','start') @('complete')


# fixture
$RepoRoot = Join-Path $FixtureRoot 'fixture-repo'
$script:RepoRoot = $RepoRoot
$fixtureComfy = Join-Path $FixtureRoot 'fixture-comfy'
foreach ($fixture in @($RepoRoot, $fixtureComfy)) { if (Test-Path -LiteralPath $fixture) { $archive = $fixture + '-' + [guid]::NewGuid().ToString('N'); Move-Item -LiteralPath $fixture -Destination $archive } }
$src = Join-Path $RepoRoot 'packages/generation_studio/h3_turbo_attestation_legacy.py'
$dst = Join-Path $fixtureComfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'
New-Item -ItemType Directory -Force (Split-Path $src), (Split-Path $dst) | Out-Null
[IO.File]::WriteAllText($src, 'new fixture bytes')
[IO.File]::WriteAllText($dst, 'old fixture bytes')
$oldFixtureHash = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash
$newFixtureHash = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash
foreach ($name in @('Assert-H3HookStartAllowed','Initialize-H3HookUpdate','Begin-H3HookUpdate','Install-H3HookAfterStop','Complete-H3HookUpdate')) {
    $node = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
    $definition = $node.Extent.Text.Replace("function $name", "function script:$name").Replace('F9CB9CA8D3E36CCB691C402139E09D119599130C0B496A664704F8B59AD535D1', $oldFixtureHash).Replace('DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0', $newFixtureHash)
    . ([scriptblock]::Create($definition))
}
$config = @{comfy_root=$fixtureComfy}
$plan = Initialize-H3HookUpdate $config; $plan | Add-Member -NotePropertyName AliasPlan -NotePropertyValue @{Destination='fixture'}
Begin-H3HookUpdate $plan
Install-H3HookAfterStop $plan
Assert-Condition ((Get-FileHash -LiteralPath $dst).Hash -eq $newFixtureHash) 'copy hash mismatch'
Assert-Condition ((Get-FileHash -LiteralPath $plan.Backup).Hash -eq $oldFixtureHash) 'backup hash mismatch'
Complete-H3HookUpdate $plan
Assert-Condition (-not (Test-Path -LiteralPath $plan.Marker)) 'marker remains after completion'
Write-Output 'PASS helper copy, backup, hash, complete'
$plan = Initialize-H3HookUpdate $config; $plan | Add-Member -NotePropertyName AliasPlan -NotePropertyValue @{Destination='fixture'}
Begin-H3HookUpdate $plan
$before = (Get-Item -LiteralPath $dst).LastWriteTimeUtc
Install-H3HookAfterStop $plan
Assert-Condition ((Get-Item -LiteralPath $dst).LastWriteTimeUtc -eq $before) 'idempotent unexpectedly wrote destination'
Complete-H3HookUpdate $plan
Write-Output 'PASS helper idempotent no overwrite'
[IO.File]::WriteAllText($dst, 'unexpected bytes')
$failed=$false; try { $null = Initialize-H3HookUpdate $config } catch { $failed=$true }
Assert-Condition $failed 'unexpected destination hash accepted'
Write-Output 'PASS helper hash mismatch'
[IO.File]::WriteAllText($dst, 'old fixture bytes')
$plan = Initialize-H3HookUpdate $config; $plan | Add-Member -NotePropertyName AliasPlan -NotePropertyValue @{Destination='fixture'}
Begin-H3HookUpdate $plan
$lock = [IO.File]::Open($dst, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
try { $failed=$false; try { Install-H3HookAfterStop $plan } catch { $failed=$true }; Assert-Condition $failed 'locked copy unexpectedly succeeded' } finally { $lock.Dispose() }
Assert-Condition (Test-Path -LiteralPath $plan.Marker) 'copy failure lost marker'
$failed=$false; try { $null = Initialize-H3HookUpdate $config } catch { $failed=$true }
Assert-Condition $failed 'uncertain previous attempt allowed retry'
Write-Output 'PASS helper copy failure and blocked retry'

function Set-InstallFault([string]$kind) {
    $node = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Install-H3HookAfterStop' }, $true)
    $definition = $node.Extent.Text.Replace('function Install-H3HookAfterStop', 'function script:Install-H3HookAfterStop')
    if ($kind -eq 'interrupt') {
        $original = '$stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true)'
        $replacement = '$stream.Write($bytes, 0, 1); $stream.Flush($true); throw "injected stage interruption"'
    } elseif ($kind -eq 'replace') {
        $original = '[IO.File]::Replace($stage, $Plan.Destination, [System.Management.Automation.Language.NullString]::Value)'
        $replacement = 'throw "injected replace failure"'
    } elseif ($kind -eq 'stage-hash') {
        $original = 'if ((Get-FileHash -LiteralPath $stage -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash)'
        $replacement = '[IO.File]::WriteAllText($stage, "corrupt"); if ((Get-FileHash -LiteralPath $stage -Algorithm SHA256 -ErrorAction Stop).Hash -ne $Plan.NewHash)'
    } else { throw 'unknown injected fault' }
    Assert-Condition ($definition.Contains($original)) "fault injection point missing: $kind"
    . ([scriptblock]::Create($definition.Replace($original, $replacement)))
}
foreach ($fault in @('interrupt','replace','stage-hash')) {
    foreach ($fixture in @($RepoRoot, $fixtureComfy)) { if (Test-Path -LiteralPath $fixture) { $archive = $fixture + '-' + [guid]::NewGuid().ToString('N'); Move-Item -LiteralPath $fixture -Destination $archive } }
    New-Item -ItemType Directory -Force (Split-Path $src), (Split-Path $dst) | Out-Null
    [IO.File]::WriteAllText($src, 'new fixture bytes'); [IO.File]::WriteAllText($dst, 'old fixture bytes')
    $plan = Initialize-H3HookUpdate $config; $plan | Add-Member -NotePropertyName AliasPlan -NotePropertyValue @{Destination='fixture'}; Begin-H3HookUpdate $plan
    Set-InstallFault $fault
    $failed=$false; try { Install-H3HookAfterStop $plan } catch { $failed=$true }
    Assert-Condition $failed "$fault unexpectedly succeeded"
    Assert-Condition ((Get-FileHash -LiteralPath $dst).Hash -eq $oldFixtureHash) "$fault changed old hook"
    Assert-Condition ((Get-FileHash -LiteralPath $plan.Backup).Hash -eq $oldFixtureHash) "$fault backup changed"
    Assert-Condition (Test-Path -LiteralPath $plan.Marker) "$fault lost marker"
    $failed=$false; try { Assert-H3HookStartAllowed } catch { $failed=$true }
    Assert-Condition $failed "$fault allowed normal start"
    $failed=$false; try { $null = Initialize-H3HookUpdate $config } catch { $failed=$true }
    Assert-Condition $failed "$fault allowed retry"
    Write-Output "PASS fault $fault preserves old hook and blocks start/retry"
}
foreach ($fixture in @($RepoRoot, $fixtureComfy)) { if (Test-Path -LiteralPath $fixture) { $archive = $fixture + '-' + [guid]::NewGuid().ToString('N'); Move-Item -LiteralPath $fixture -Destination $archive } }
New-Item -ItemType Directory -Force (Split-Path $src), (Split-Path $dst) | Out-Null
[IO.File]::WriteAllText($src, 'new fixture bytes'); [IO.File]::WriteAllText($dst, 'old fixture bytes')
Import-CandidateFunction 'Install-H3HookAfterStop'
$plan = Initialize-H3HookUpdate $config; $plan | Add-Member -NotePropertyName AliasPlan -NotePropertyValue @{Destination='fixture'}; Begin-H3HookUpdate $plan; Install-H3HookAfterStop $plan
Assert-H3HookStartAllowed $plan
$failed=$false; try { Assert-H3HookStartAllowed } catch { $failed=$true }; Assert-Condition $failed 'normal start allowed marker'
Import-CandidateFunction 'Ensure-Comfy'
Import-CandidateFunction 'Start-All'
$guardState = @{ components=@{ comfy=(New-TestComfy) } }
foreach ($operation in @('ensure','start-all','restart')) {
    $failed=$false
    try {
        switch ($operation) {
            'ensure' { Ensure-Comfy $config $guardState }
            'start-all' { Start-All }
            'restart' { Restart-Comfy }
        }
    } catch { $failed=($_.Exception.Message -like '*H3*') }
    Assert-Condition $failed "$operation allowed marker"
}
$script:case='normal'; $script:managedCalls=0
Ensure-Comfy $config $guardState $plan
Write-Output 'PASS actual start entry guards and verified update Ensure-Comfy'
[IO.File]::WriteAllText($src, 'changed source')
$failed=$false; try { Assert-H3HookStartAllowed $plan } catch { $failed=$true }; Assert-Condition $failed 'unknown source allowed update start'
[IO.File]::WriteAllText($src, 'new fixture bytes'); [IO.File]::WriteAllText($dst, 'changed destination')
$failed=$false; try { Assert-H3HookStartAllowed $plan } catch { $failed=$true }; Assert-Condition $failed 'unknown destination allowed update start'
Write-Output 'PASS guard verified update start and rejects normal/unknown hashes'





foreach ($fixture in @($RepoRoot, $fixtureComfy)) { if (Test-Path -LiteralPath $fixture) { $archive = $fixture + '-' + [guid]::NewGuid().ToString('N'); Move-Item -LiteralPath $fixture -Destination $archive } }
