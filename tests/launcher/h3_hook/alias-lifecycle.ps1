$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$fixture=Join-Path $repo ('.runtime/h3-alias-fixture-' + [guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Path $fixture)
$tokens=$null; $errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile((Join-Path $repo 'scripts/generation-studio.ps1'),[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw $errors[0] }
function Import-Actual([string]$name, [string]$mutation='') {
    $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$true)
    if (!$node) { throw "missing $name" }
    $text=$node.Extent.Text.Replace("function $name", "function script:$name")
    if ($mutation) {
        $anchor='[IO.Directory]::Move($Plan.Stage, $Plan.Destination)'
        if (!$text.Contains($anchor)) { throw 'rename boundary missing' }
        $text=$text.Replace($anchor, 'Invoke-Race $Plan; ' + $anchor)
    }
    . ([scriptblock]::Create($text))
}
foreach ($name in @('Assert-H3AliasSafePath','Assert-H3AliasAbsent','Assert-H3AliasSources','Assert-H3AliasPackage','Initialize-H3AliasUpdate','Install-H3AliasAfterStop','Assert-H3HookStartAllowed','Begin-H3HookUpdate','Complete-H3HookUpdate','Restart-Comfy')) { Import-Actual $name }
# 実 Qwen guard を AST 抽出し、実 helper を明示 path で解決する（製品 helper は凍結・読取のみ）。
$script:QwenHookHelperPath = Join-Path $repo 'scripts/qwen-image21-comfy-hook.ps1'
Import-Actual 'Import-QwenHookHelper'
Import-Actual 'Assert-QwenHookStartAllowed'
function Assert-That($value,[string]$message) { if (!$value) { throw $message } }
function Get-RuntimeProperty($o,$n,$d) { if ($null -eq $o) { return $d }; if ($o -is [Collections.IDictionary]) { if ($o.Contains($n)) { return $o[$n] }; return $d }; $p=$o.PSObject.Properties[$n]; if ($null -eq $p) { return $d }; return $p.Value }
function Set-RuntimeProperty($o,$n,$v) { $o[$n]=$v }
function Assert-StartNotCanceled { }
function Get-Config { return @{launcher_id='fixture';comfy_root=$script:comfy;comfy_port=8188} }
function Load-State { return $script:state }
function Get-ComfyDisableCompiler($c) { return $false }
function New-ComfySupplementaryPathsConfig($c) { return $null }
function Get-ManagedProcess($c) { return @{pid=123} }
function Get-ControlComponentStatus($n,$c,$x) { return @{status='running';ownership='owned'} }
function Assert-H3ComfyReady($c,$o) { }
function Get-PythonPath { return 'fixture' }
function Assert-ComfyRestartIdle($c,$p) { }
function Get-CimInstance { if ($script:kind -eq 'stop-pid') { return @{pid=123} }; return }
function Get-NetTCPConnection { if ($script:kind -eq 'stop-port') { return @{LocalPort=8188} }; return }
function Stop-Component($n,$c) { $script:stopped=$true }
function Save-State($s) { }
function Initialize-H3HookUpdate($config) {
    $src=Join-Path $script:RepoRoot 'hook.py'
    return [pscustomobject]@{Source=$src;Destination=$src;NewHash=(Get-FileHash $src).Hash;MarkerRoot=(Join-Path $script:RepoRoot '.runtime/ph3-hook-lifecycle-maintenance');Marker=(Join-Path $script:RepoRoot '.runtime/ph3-hook-lifecycle-maintenance/in-progress.marker')}
}
function Install-H3HookAfterStop($p) { if (!$script:stopped) { throw 'copy while running' } }
function New-Comfy { return @{owned=$true;status='running';root_pid=123;pid=123;marker=$script:comfy;root_identity=@{pid=123;creation_date='fixture';executable='fixture';command_line='fixture'};disable_comfy_compiler=$false} }
function Ensure-Comfy($c,$s,$p) { Assert-H3HookStartAllowed $p; $script:starts++; if ($script:kind -eq 'start-fail') { throw 'start failed' }; $s.components.comfy=New-Comfy }
function Assert-H3AttestationRoutes($c) { $script:routeVerifications++; if ($script:kind -eq "route-fail") { throw "route failed" } }
function Wait-H3ComfyHealth($c,$s) { if ($script:kind -eq 'health-fail') { throw 'health failed' } }
function Write-ControlSurface($c,$s) { }
function Invoke-Race($p) { if ($script:kind -eq 'race') { [void](New-Item -ItemType Directory -Path $p.Destination); [IO.File]::WriteAllText((Join-Path $p.Destination 'owner.txt'),'preserve') } }
foreach ($kind in @('happy','source','existing','race','partial','start-fail','health-fail','extra','stop-pid','stop-port','stage-corrupt','source-race','route-fail','reparse')) {
    $script:kind=$kind; $script:starts=0; $script:routeVerifications=0; $script:stopped=$false
    $case=Join-Path $fixture $kind; $script:RepoRoot=Join-Path $case 'repo'; $script:comfy=Join-Path $case 'comfy'
    $sourceDir=Join-Path $RepoRoot 'packages/generation_studio'; $custom=Join-Path $comfy 'ComfyUI/custom_nodes'
    [void](New-Item -ItemType Directory -Path $sourceDir,$custom -Force)
    Copy-Item (Join-Path $repo 'packages/generation_studio/h3_turbo_attestation_legacy.py') $sourceDir
    Copy-Item (Join-Path $repo 'packages/generation_studio/h3_official_alias_attestation.py') $sourceDir
    Copy-Item (Join-Path $repo 'packages/generation_studio/h3_alias_package') $sourceDir -Recurse
    [IO.File]::WriteAllText((Join-Path $RepoRoot 'hook.py'),'hook')
    $script:state=@{launcher_id='fixture';components=@{comfy=(New-Comfy)}}
    $dest=Join-Path $custom '73_official_alias_attestation'; $stage=Join-Path $custom '.__73_official_alias_stage'
    if ($kind -eq 'reparse') {
        $real=Join-Path $case 'actual-custom'; Move-Item -LiteralPath $custom -Destination $real
        [void](New-Item -ItemType Junction -Path $custom -Target $real -ErrorAction Stop)
    }
    if ($kind -eq 'source') { [IO.File]::AppendAllText((Join-Path $sourceDir 'h3_official_alias_attestation.py'),'wrong') }
    if ($kind -eq 'existing') { [void](New-Item -ItemType Directory $dest); [IO.File]::WriteAllText((Join-Path $dest 'owner.txt'),'preserve') }
    if ($kind -eq 'partial') {
        $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Install-H3AliasAfterStop'},$true)
        $text=$node.Extent.Text.Replace('function Install-H3AliasAfterStop','function script:Install-H3AliasAfterStop')
        $anchor='foreach ($entry in $Plan.Entries) {'
        $text=$text.Replace($anchor, 'throw "injected partial failure"; ' + $anchor)
        . ([scriptblock]::Create($text))
    } elseif ($kind -in @('stage-corrupt','source-race')) {
        $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Install-H3AliasAfterStop'},$true)
        $text=$node.Extent.Text.Replace('function Install-H3AliasAfterStop','function script:Install-H3AliasAfterStop')
        $anchor='    Assert-H3AliasSources $Plan'
        $at=$text.LastIndexOf($anchor); if ($at -lt 0) { throw 'source check missing' }
        $mutation=if ($kind -eq 'stage-corrupt') { '[IO.File]::WriteAllText((Join-Path $Plan.Stage ''__init__.py''),''corrupt''); ' } else { '[IO.File]::AppendAllText($Plan.Entries[0].Source,''corrupt''); ' }
        $text=$text.Insert($at,$mutation); . ([scriptblock]::Create($text))
    } elseif ($kind -eq 'race') { Import-Actual 'Install-H3AliasAfterStop' 'race' } else { Import-Actual 'Install-H3AliasAfterStop' }
    $failure=''; try { Restart-Comfy -UpdateHook } catch { $failure=$_.Exception.Message }
    $marker=Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance/in-progress.marker'
    if ($kind -eq 'happy') {
        Assert-That (!$failure -and $script:stopped -and $script:starts -eq 1 -and !(Test-Path $marker)) "happy failed: $failure"
        Assert-That ((Get-Item (Join-Path $dest 'alias_support/__init__.py')).Length -eq 0) 'initializer not empty'
    } elseif ($kind -eq 'extra') {
        Assert-That (!$failure) "setup failed: $failure"
        [IO.File]::WriteAllText((Join-Path $dest 'unexpected.py'),'unexpected')
        $plan=Initialize-H3HookUpdate @{}; $plan | Add-Member -NotePropertyName AliasPlan -NotePropertyValue ([pscustomobject]@{Destination=$dest;Entries=@()})
        $failed=$false; try { Assert-H3AliasPackage $plan.AliasPlan $dest } catch { $failed=$true }; Assert-That $failed 'extra accepted'
    } else {
        Assert-That ([bool]$failure) "$kind unexpectedly succeeded"
        if ($kind -in @('source','existing','reparse')) { Assert-That (!$script:stopped -and !(Test-Path $marker)) "$kind stopped before admission" }
        else {
            Assert-That ($script:stopped -and (Test-Path $marker)) "$kind lost marker"
            for ($i=0; $i -lt 2; $i++) { $blocked=$false; try { Assert-H3HookStartAllowed } catch { $blocked=$true }; Assert-That $blocked "$kind start not blocked" }
        }
        if ($kind -eq 'route-fail') {
            Assert-That ((Test-Path -LiteralPath $dest -PathType Container) -and $script:starts -eq 1 -and $script:routeVerifications -eq 1 -and $failure -eq 'route failed') 'route failure did not reach post-start verification'
            for ($i=0; $i -lt 2; $i++) { $blocked=$false; try { Restart-Comfy } catch { $blocked=$true }; Assert-That $blocked 'route failure allowed normal restart' }
            Assert-That ($script:starts -eq 1 -and (Test-Path $marker)) 'normal restart changed failed route state'
        }
        if ($kind -in @('existing','race')) { Assert-That ([IO.File]::ReadAllText((Join-Path $dest 'owner.txt')) -eq 'preserve') "$kind overwritten" }
        if ($kind -in @('stop-pid','stop-port')) { Assert-That (!(Test-Path $stage) -and !(Test-Path $dest) -and $script:starts -eq 0) 'copy after unconfirmed stop' }
        if ($kind -eq 'partial') { Assert-That ((Test-Path $stage) -and !(Test-Path $dest)) 'partial stage lost or installed' }
    }
    Write-Output "PASS $kind"
}
Import-Actual 'Assert-H3AttestationRoutes'
$script:routeCalls=0; $script:routeStatus=403
function Invoke-WebRequest { $script:routeCalls++; return @{StatusCode=$script:routeStatus} }
Assert-H3AttestationRoutes @{comfy_port=8188}
Assert-That ($script:routeCalls -eq 3) 'route verification count mismatch'
Write-Output 'PASS routes present'
$script:routeStatus=404; $blocked=$false
try { Assert-H3AttestationRoutes @{comfy_port=8188} } catch { $blocked=$true }
Assert-That $blocked 'missing route accepted'
Write-Output 'PASS route missing rejected'
Write-Output "FIXTURE $fixture"
