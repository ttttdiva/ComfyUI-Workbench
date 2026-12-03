$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$fixture=Join-Path $repo ('.runtime/h3-old-recovery-fixture-' + [guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Path $fixture)
$tokens=$null; $errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile((Join-Path $repo 'scripts/generation-studio.ps1'),[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw $errors[0] }
function Import-Actual([string]$name) {
    $node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$true)
    if (!$node) { throw "missing $name" }
    $text=$node.Extent.Text.Replace("function $name", "function script:$name")
    if ($name -eq 'Recover-ComfyH3Old') {
        $text=$text.Replace('F9CB9CA8D3E36CCB691C402139E09D119599130C0B496A664704F8B59AD535D1',$script:oldHash)
        $text=$text.Replace('DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0',$script:newHash)
    }
    . ([scriptblock]::Create($text))
}
function Get-RuntimeProperty($o,$n,$d=$null) { if ($null -eq $o) { return $d }; if ($o -is [Collections.IDictionary]) { if ($o.Contains($n)) { return $o[$n] }; return $d }; $p=$o.PSObject.Properties[$n]; if ($null -eq $p) { return $d }; return $p.Value }
foreach ($name in @('Assert-H3AliasSafePath','Assert-H3AliasSources','Assert-H3OldRecoveryFiles','Assert-H3OldRecoveryBoundary','Assert-H3HookStartAllowed')) { Import-Actual $name }
function Get-Config { return @{launcher_id='fixture';comfy_root=$script:comfy;comfy_host='127.0.0.1';comfy_port=8188} }
function Load-State { return $script:state }
function Get-PythonPath { return 'fixture' }
function Assert-StartNotCanceled { }
function Assert-H3OldRecoveryAdmission($c,$p) { if ($script:kind -eq 'admission') { throw 'busy' } }
function Get-CimInstance($ClassName,$Filter,$ErrorAction) { if ($script:kind -eq 'pid' -or ($script:kind -eq 'child-pid' -and $Filter -eq 'ProcessId=43')) { return @{ProcessId=42} } }
function Get-NetTCPConnection { if ($script:kind -eq 'port') { return @{LocalPort=8188} } }
function Initialize-H3AliasUpdate($c) { return @{Destination=(Join-Path $script:comfy 'ComfyUI/custom_nodes/73_official_alias_attestation');Stage=(Join-Path $script:comfy 'ComfyUI/custom_nodes/.__73_official_alias_stage');Entries=@()} }
function Get-ManagedProcess($c) { if ($script:kind -eq 'identity-fail') { return $null }; return @{pid=99} }
function Ensure-Comfy($c,$s,$p) {
    Assert-H3HookStartAllowed $p
    if ($script:kind -eq 'boundary-race') { [IO.File]::AppendAllText($p.Destination,'race') }
    Assert-H3OldRecoveryBoundary $p $c $s
    $script:starts++
    if ($script:kind -eq 'start-fail') { throw 'start failure' }
    $s.components.comfy=@{owned=$true;pid=99;root_pid=99;marker=$script:comfy;root_identity=@{pid=99;creation_date='new';executable='new';command_line='new'}}
}
function Save-State($s) { }
function Wait-H3ComfyHealth($c,$s) { if ($script:kind -eq 'health') { throw 'health' }; if ($script:kind -eq 'post-start-race') { [IO.File]::AppendAllText((Join-Path $script:comfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'),'race') } }
function Invoke-WebRequest { if ($script:kind -eq 'route') { throw 'route' }; return @{StatusCode=403} }
function Assert-ComfyQueueIdle($c) { if ($script:kind -eq 'queue') { throw 'queue' } }
function Write-ControlSurface($c,$s) { }
try {
    foreach ($kind in @('happy','missing-marker','bad-marker','source','installed','backup','hook-stage','alias','alias-stage','pid','child-pid','port','admission','ownership','start-fail','identity-fail','health','route','queue','reparse','boundary-race','post-start-race')) {
        $script:kind=$kind; $script:starts=0
        $case=Join-Path $fixture $kind; $script:RepoRoot=Join-Path $case 'repo'; $script:comfy=Join-Path $case 'comfy'
        $src=Join-Path $RepoRoot 'packages/generation_studio'; $hook=Join-Path $comfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation'; $markerDir=Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance'
        [void](New-Item -ItemType Directory -Path $src,$hook,$markerDir -Force)
        $source=Join-Path $src 'h3_turbo_attestation_legacy.py'; $installed=Join-Path $hook '__init__.py'; $marker=Join-Path $markerDir 'in-progress.marker'
        [IO.File]::WriteAllText($source,'new fixture'); [IO.File]::WriteAllText($installed,'old fixture')
        [IO.File]::WriteAllText($marker,'H3 maintenance incomplete; inspect state and backup before recovery')
        $script:newHash=(Get-FileHash $source).Hash; $script:oldHash=(Get-FileHash $installed).Hash
        $exe=Join-Path $comfy 'python_embeded/python.exe'
        [void](New-Item -ItemType Directory (Split-Path -Parent $exe) -Force); [IO.File]::WriteAllText($exe,'fixture')
        $script:state=@{launcher_id='fixture';components=@{comfy=@{owned=$true;status='starting';pid=42;root_pid=42;launcher_pid=42;marker=$comfy;root=$comfy;launcher_variant='run_nvidia_gpu.bat';launcher_executable=$exe;launcher_marker=$exe;root_identity=@{pid=42;creation_date='old';executable=$exe;command_line='ComfyUI\main.py'};tree_identities=@(@{pid=42;creation_date='old';executable=$exe},@{pid=43;creation_date='old';executable='child'})}}}
        switch ($kind) {
            'missing-marker' { Remove-Item $marker }
            'bad-marker' { [IO.File]::AppendAllText($marker,'x') }
            'source' { [IO.File]::AppendAllText($source,'x') }
            'installed' { [IO.File]::AppendAllText($installed,'x') }
            'backup' { $p=Join-Path $comfy 'ComfyUI/backup/73-h3-hook-lifecycle-20261105'; [void](New-Item -ItemType Directory $p -Force); [IO.File]::WriteAllText((Join-Path $p 'hook-old.py'),'x') }
            'hook-stage' { [IO.File]::WriteAllText((Join-Path $hook '.__73_h3_hook_stage'),'x') }
            'alias' { [void](New-Item -ItemType Directory (Join-Path $comfy 'ComfyUI/custom_nodes/73_official_alias_attestation')) }
            'alias-stage' { [void](New-Item -ItemType Directory (Join-Path $comfy 'ComfyUI/custom_nodes/.__73_official_alias_stage')) }
            'ownership' { $state.launcher_id='other' }
            'reparse' { $real=Join-Path $case 'hook-real'; Move-Item $hook $real; [void](New-Item -ItemType Junction -Path $hook -Target $real) }
        }
        Import-Actual 'Recover-ComfyH3Old'
        $failed=$false; $errorText=''; try { Recover-ComfyH3Old } catch { $failed=$true; $errorText=$_.Exception.Message }
        if ($kind -eq 'happy') { if ($failed -or $starts -ne 1 -or (Test-Path $marker) -or (Get-FileHash $installed).Hash -ne $oldHash) { throw "happy: $errorText" } }
        else { if (!$failed -or ($kind -ne 'missing-marker' -and !(Test-Path $marker))) { throw "$kind did not fail closed: $errorText" } }
        if ($kind -notin @('happy','missing-marker')) { $blocked=$false; try { Assert-H3HookStartAllowed } catch { $blocked=$true }; if (!$blocked) { throw "$kind allowed normal start" } }
        Write-Output "PASS $kind"
    }
    # 実 admission 関数が全 scope の Run と保護 prompt の両方を照会し、
    # probe 失敗を握りつぶさないことを隔離して検証する。
    Import-Actual 'Assert-H3OldRecoveryAdmission'
    function Assert-WorkerQueueIdle($c,$p) { $script:runProbe++ }
    function Get-ChildEnvironment($c,$b) { return @{} }
    function Invoke-Checked($p,$a,$e,$TimeoutSeconds,[switch]$CancelOnStopRequest) {
        $script:promptProbe=[string]$a[1]
        if ($script:probeFails) { throw 'busy' }
    }
    $script:runProbe=0; $script:promptProbe=''; $script:probeFails=$false
    Assert-H3OldRecoveryAdmission @{} 'fixture'
    if ($runProbe -ne 1 -or $promptProbe -notmatch 'llm_prompt_generation_jobs' -or $promptProbe -match 'workspace_id\s*=' -or $promptProbe -notmatch 'lease_expires_at') { throw 'admission probe incomplete' }
    $script:probeFails=$true; $failed=$false; try { Assert-H3OldRecoveryAdmission @{} 'fixture' } catch { $failed=$true }; if (!$failed) { throw 'prompt admission failure ignored' }
    Write-Output 'PASS admission-probes'

    # launcher catch の診断部分そのものを実行し、例外本文を記録しない。
    $launcher=[IO.File]::ReadAllText((Join-Path $repo 'scripts/generation-studio.ps1'))
    $start=$launcher.IndexOf('    $caughtFailure = $_', [StringComparison]::Ordinal)
    $end=$launcher.IndexOf('    # Do not expose exception text verbatim', $start, [StringComparison]::Ordinal)
    if ($start -lt 0 -or $end -le $start) { throw 'diagnostic block missing' }
    $block=$launcher.Substring($start,$end-$start)
    $script:LogRoot=Join-Path $fixture 'diagnostic'; $Action='restart-comfy'; $UpdateH3Hook=$true; $UpdateQwenImage21Hook=$false
    $script:H3MaintenancePhase='confirm_stopped'
    try { throw 'fixture secret exception' } catch { . ([scriptblock]::Create($block)) }
    $diagnostic=Get-Content -Raw (Join-Path $LogRoot 'h3-maintenance-failure.json') | ConvertFrom-Json
    if ($diagnostic.phase -ne 'confirm_stopped' -or $diagnostic.line -le 0 -or @($diagnostic.PSObject.Properties).Count -ne 2) { throw 'diagnostic persistence invalid' }
    Write-Output 'PASS diagnostic'
} finally { Remove-Item -LiteralPath $fixture -Recurse -Force }
