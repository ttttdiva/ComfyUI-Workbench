param([string]$Helper, [string]$FixtureRoot, [string]$Scenario = 'Preflight', [string]$Launcher = '')
$ErrorActionPreference = 'Stop'
# launcher から実 Import-QwenHookHelper を抽出し、実 import 経路で helper を読む。
# helper 関数を fixture 自身の scope に直接定義しない（import 欠陥を隠すため禁止）。
# Launcher を渡さない場合は helper と同じ scripts/ の generation-studio.ps1 を使う。
if (-not $Launcher) { $Launcher = Join-Path (Split-Path -Parent $Helper) 'generation-studio.ps1' }
$script:QwenHookHelperPath = $Helper
$tokens = $null; $errors = $null
$launcherAst = [System.Management.Automation.Language.Parser]::ParseFile($Launcher, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw 'launcher parse error' }
$importFn = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Import-QwenHookHelper' }, $true)
if ($importFn.Count -ne 1) { throw 'launcher function Import-QwenHookHelper が見つかりません' }
. ([scriptblock]::Create($importFn[0].Extent.Text))
Import-QwenHookHelper
# Get-RuntimeProperty は launcher の accessor の最小 stub。実 Restart/回復経路
# では Ensure-Comfy が components を ordered dict で置くため、IDictionary も読む。
function Get-RuntimeProperty($Object, [string]$Name, $Default) {
    if ($null -eq $Object) { return $Default }
    if ($Object -is [Collections.IDictionary] -and $Object.Contains($Name)) { return $Object[$Name] }
    $prop = $Object.PSObject.Properties[$Name]
    if ($null -eq $prop) { return $Default }
    return $prop.Value
}
$script:Spy = @{}
$script:FakeRunning = @{}
$script:FakeNextPid = 91000
$script:FakeExe = ''
$script:FakeLauncher = ''
function Initialize-QwenHookLiveHarness([string]$TargetContent) {
    # 実 Restart-Comfy / Recover-ComfyQwenImage21Old を呼ぶ live 経路ハーネス。
    # OS プロセス・ヘルス・通信の外部境界だけを stub/spy し、launcher の実関数を
    # AST から抽出して呼ぶ。実プロセス・実 install・実サービスは一切触らない。
    # stub は Set-Item Function:script: で定義する（関数内で function 定義すると
    # return と共に消えるため）。計数 wrapper も同様。
    $liveNames = @(
        'Assert-StartNotCanceled', 'Test-StopRequested',
        'Assert-H3HookStartAllowed', 'Assert-QwenHookStartAllowed',
        'Get-Config', 'Get-ComfyDisableCompiler',
        'Load-State', 'Save-State', 'Write-JsonAtomic', 'Set-RuntimeProperty',
        'New-ComfySupplementaryPathsConfig', 'Get-ComfySupplementaryPathEntries',
        'Quote-ComfyYamlScalar', 'Write-TextAtomic',
        'Get-ControlComponentStatus', 'Get-SafeControlHost', 'Write-ControlSurface',
        'Get-CommandPath',
        'Restart-Comfy', 'Recover-ComfyQwenImage21Old', 'Ensure-Comfy',
        'Begin-QwenHookUpdate', 'Save-QwenHookMaintenanceRecord',
        # Save-QwenHookMaintenanceRecord が呼ぶ creation 正規化 helper。
        # live ハーネスは一覧の関数だけを抽出するため、ここに無いと
        # Save 内で「認識されません」となり Restart 経路ごと止まる。
        'ConvertTo-QwenHookCreationString',
        # Get-QwenHookMaintenanceRecord が呼ぶ creation 構造decoder。
        # 同じ理由で一覧に含める（無いと Get 内で認識されず失敗する）。
        'Get-QwenHookMaintenanceCreationValues',
        'Get-QwenHookMaintenanceRecord', 'Get-QwenHookMaintenanceRecordPath',
        'Clear-QwenHookMaintenance',
        'Install-QwenHookAfterStop', 'Install-QwenHookOldAfterStop',
        'Assert-QwenHookOldRecoveryBoundary', 'Assert-QwenHookOldRecoveryFiles',
        'Assert-QwenHookOldRecoveryComplete',
        # Assert-QwenHookOldRecoveryBoundary が実 launcher L4621/L4659 で呼ぶ
        # path 安全検査。実関数を launcher から抽出する（空 stub にしない）。
        'Assert-H3AliasSafePath'
    )
    foreach ($name in $liveNames) {
        $found = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
        if ($found.Count -ne 1) { throw "launcher function $name が見つかりません" }
        . ([scriptblock]::Create($found[0].Extent.Text))
        # 関数内で dot-source しただけでは定義がこの関数の scope に留まり、
        # return と共に消える。Import-QwenHookHelper と同じく script scope へ
        # 明示的に昇格させる。wrapper 対象の2関数以外も同じ扱いにする。
        $defined = Get-Command $name -ErrorAction Stop
        if ($null -eq $defined.ScriptBlock) { throw "launcher function $name の scriptblock が取得できません" }
        Set-Item -Path "Function:script:$name" -Value $defined.ScriptBlock
    }
    # 計数 wrapper：実関数を *-Real へ退避し、呼出回数を数えて委譲する。
    foreach ($wrapName in @('Install-QwenHookAfterStop', 'Ensure-Comfy')) {
        $realBlock = (Get-Command $wrapName -ErrorAction Stop).ScriptBlock
        Set-Item -Path "Function:script:$wrapName-Real" -Value $realBlock
        $wrapperText = '$script:Spy[' + "'" + $wrapName + "'" + ']++; & ' + "'" + $wrapName + '-Real' + "' @args"
        Set-Item -Path "Function:script:$wrapName" -Value ([scriptblock]::Create($wrapperText))
    }
    # 呼出側（この関数の return 後＝script scope）から実関数が解決できることを
    # 確認する。script scope に保持されていない関数があればここで止める。
    # 出力は増やさない（PASS件数を変えないため失敗時のみ throw する）。
    foreach ($name in $liveNames) {
        if (-not (Test-Path "Function:script:$name")) { throw "live 関数 $name が script scope に保持されていません" }
        if ($null -eq (Get-Command $name -ErrorAction Stop).ScriptBlock) { throw "live 関数 $name の scriptblock が解決できません" }
    }
    foreach ($key in @('Stop-Component', 'Get-ManagedProcess', 'Start-BackgroundProcess', 'Get-ProcessIdentityById', 'Get-ProcessTreeIdentities', 'Get-CimInstance', 'Get-NetTCPConnection', 'Invoke-WebRequest', 'Test-Listening', 'Get-PythonPath', 'Assert-H3ComfyReady', 'Assert-ComfyRestartIdle', 'Wait-H3ComfyHealth', 'Assert-QwenAttestationRoutes', 'Assert-ComfyQueueIdle', 'Assert-H3OldRecoveryAdmission', 'Stop-ProcessTreeForCancellation', 'Install-QwenHookAfterStop', 'Ensure-Comfy')) { $script:Spy[$key] = 0 }
    # --- 外部境界の stub/spy ---
    Set-Item -Path 'Function:script:Stop-Component' -Value {
        param($Name, $Component)
        $script:Spy['Stop-Component']++
        if ($null -eq $Component -or -not [bool](Get-RuntimeProperty $Component 'owned' $false)) { return }
        $pidValue = [int](Get-RuntimeProperty $Component 'root_pid' (Get-RuntimeProperty $Component 'pid' 0))
        if ($pidValue -gt 0) { $script:FakeRunning.Remove($pidValue) }
    }
    Set-Item -Path 'Function:script:Get-ManagedProcess' -Value {
        param($Component)
        $script:Spy['Get-ManagedProcess']++
        if ($null -eq $Component) { return $null }
        $pidValue = [int](Get-RuntimeProperty $Component 'pid' 0)
        if ($pidValue -le 0 -or -not $script:FakeRunning.ContainsKey($pidValue)) { return $null }
        $identity = $script:FakeRunning[$pidValue]
        return [pscustomobject]@{ ProcessId=$pidValue; CommandLine=[string]$identity.command_line; ExecutablePath=[string]$identity.executable; CreationDate=[string]$identity.creation_date; ParentProcessId=0 }
    }
    Set-Item -Path 'Function:script:Start-BackgroundProcess' -Value {
        param([string]$FilePath, [string[]]$Arguments, [hashtable]$Environment = @{}, [string]$WorkingDirectory = '', [string]$StdoutPath, [string]$StderrPath)
        $script:Spy['Start-BackgroundProcess']++
        $script:FakeNextPid++
        $pidValue = $script:FakeNextPid
        $identity = [pscustomobject]@{ pid=$pidValue; creation_date='2026-11-07T00:00:00.000000+09:00'; executable=$script:FakeExe; command_line="$script:FakeExe ComfyUI/main.py" }
        $script:FakeRunning[$pidValue] = $identity
        return [pscustomobject]@{ Id = $pidValue }
    }
    Set-Item -Path 'Function:script:Get-ProcessIdentityById' -Value {
        param([int]$ProcessId, [int]$Retries = 20)
        $script:Spy['Get-ProcessIdentityById']++
        if (-not $script:FakeRunning.ContainsKey($ProcessId)) { return $null }
        return $script:FakeRunning[$ProcessId]
    }
    Set-Item -Path 'Function:script:Get-ProcessTreeIdentities' -Value {
        param([int]$RootPid)
        $script:Spy['Get-ProcessTreeIdentities']++
        if (-not $script:FakeRunning.ContainsKey($RootPid)) { return @() }
        return @($script:FakeRunning[$RootPid])
    }
    Set-Item -Path 'Function:script:Get-CimInstance' -Value {
        [CmdletBinding()]
        param([string]$ClassName, [string]$Filter)
        $script:Spy['Get-CimInstance']++
        $pidValue = 0
        if ($Filter -match 'ProcessId=(\d+)') { $pidValue = [int]$Matches[1] }
        if ($pidValue -le 0 -or -not $script:FakeRunning.ContainsKey($pidValue)) { return @() }
        $identity = $script:FakeRunning[$pidValue]
        return [pscustomobject]@{ ProcessId=$pidValue; Name='cmd.exe'; CommandLine="$script:FakeExe /d /c $script:FakeLauncher < NUL"; ExecutablePath=$script:FakeExe; CreationDate=[string]$identity.creation_date; ParentProcessId=0 }
    }
    Set-Item -Path 'Function:script:Get-NetTCPConnection' -Value {
        [CmdletBinding()]
        param([string]$State, [int]$LocalPort = 0)
        $script:Spy['Get-NetTCPConnection']++
        return @()
    }
    Set-Item -Path 'Function:script:Invoke-WebRequest' -Value {
        [CmdletBinding()]
        param([string]$Uri, [string]$Method, [switch]$UseBasicParsing, [int]$TimeoutSec = 0)
        $script:Spy['Invoke-WebRequest']++
        return [pscustomobject]@{ StatusCode = 403 }
    }
    Set-Item -Path 'Function:script:Test-Listening' -Value {
        param([int]$Port, [string]$BindHost = '127.0.0.1')
        $script:Spy['Test-Listening']++
        return $Port -eq 8188
    }
    Set-Item -Path 'Function:script:Get-PythonPath' -Value {
        $script:Spy['Get-PythonPath']++
        return 'C:\fake\python.exe'
    }
    Set-Item -Path 'Function:script:Assert-H3ComfyReady' -Value { $script:Spy['Assert-H3ComfyReady']++ }
    Set-Item -Path 'Function:script:Assert-ComfyRestartIdle' -Value { $script:Spy['Assert-ComfyRestartIdle']++ }
    Set-Item -Path 'Function:script:Wait-H3ComfyHealth' -Value { $script:Spy['Wait-H3ComfyHealth']++ }
    Set-Item -Path 'Function:script:Assert-QwenAttestationRoutes' -Value { $script:Spy['Assert-QwenAttestationRoutes']++ }
    Set-Item -Path 'Function:script:Assert-ComfyQueueIdle' -Value { $script:Spy['Assert-ComfyQueueIdle']++ }
    Set-Item -Path 'Function:script:Assert-H3OldRecoveryAdmission' -Value { $script:Spy['Assert-H3OldRecoveryAdmission']++ }
    Set-Item -Path 'Function:script:Stop-ProcessTreeForCancellation' -Value { $script:Spy['Stop-ProcessTreeForCancellation']++ }
    # --- repo/comfy レイアウト＋config/state（合成データのみ） ---
    $liveRoot = Join-Path $FixtureRoot 'live'
    $liveRepo = Join-Path $liveRoot 'repo'
    $liveComfy = Join-Path $liveRoot 'comfy'
    $liveSource = Join-Path $liveRepo 'packages/generation_studio/h3_turbo_attestation.py'
    $liveTargets = @(
        (Join-Path $liveComfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'),
        (Join-Path $liveComfy 'ComfyUI/custom_nodes/73_official_alias_attestation/alias_support/h3_turbo_attestation.py')
    )
    $liveBackupRoot = Join-Path $liveComfy 'ComfyUI/backup/73-qwen-image21-hook-lifecycle-20261107'
    $liveBackups = @((Join-Path $liveBackupRoot 'h3-old.py'), (Join-Path $liveBackupRoot 'alias-old.py'))
    $liveStages = @($liveTargets | ForEach-Object { Join-Path (Split-Path -Parent $_) '.__73_qwen_image21_hook_stage' })
    $liveMarkerRoot = Join-Path $liveRepo '.runtime/qwen-image21-hook-maintenance'
    $liveMarker = Join-Path $liveMarkerRoot 'in-progress.marker'
    $liveRecordPath = Join-Path $liveMarkerRoot 'maintenance.json'
    $liveExe = Join-Path $liveComfy 'python_embeded/python.exe'
    $liveLauncher = Join-Path $liveComfy 'run_nvidia_gpu.bat'
    [void](New-Item -ItemType Directory -Path (Split-Path -Parent $liveSource) -Force)
    [IO.File]::WriteAllText($liveSource, 'new')
    foreach ($t in $liveTargets) { [void](New-Item -ItemType Directory -Path (Split-Path -Parent $t) -Force); [IO.File]::WriteAllText($t, $TargetContent) }
    [void](New-Item -ItemType Directory -Path (Split-Path -Parent $liveExe) -Force)
    [IO.File]::WriteAllText($liveExe, '')
    [IO.File]::WriteAllText($liveLauncher, '@echo off')
    # 合成hashの注入（fixture専用の狭い builder seam）。
    # live source/targets は文字列 new/old のため実固定pin（E3FD/DD002）とは
    # 一致せず、実 New-QwenHookProductionPlan は最初のplanで必ず拒否する。
    # 製品 helper の New-QwenHookFixedLayout は固定pinのみを返すため、
    # 合成計画は fixture 側の wrapper だけが用意する。wrapper は実 layout
    # を呼び、hash 2項目だけをここで検証済みの合成 hash へ置き換える。
    # 以後の GetPlan/Restart/Recovery は同じ合成planを使う。hash 検査・
    # 実 Restart/Recovery 経路はそのまま（検証全体を stub 化しない）。
    # wrapper は Import-QwenHookHelper の再 import でも消えない。再 import は
    # 昇格済みの名前を $before に含むため、実 helper の再定義はこの wrapper
    # を上書きしない。
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $syntheticOld = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes('old')))).Replace('-', '')
        $syntheticNew = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes('new')))).Replace('-', '')
    } finally { $sha.Dispose() }
    # 計算した hash が実ファイルの hash と一致することを確認する
    # （書込が BOM なし UTF8 である前提をここで検証する）。
    if ((Get-FileHash -LiteralPath $liveSource -Algorithm SHA256 -ErrorAction Stop).Hash -ne $syntheticNew) { throw '合成 NewHash が live source と一致しません' }
    if ($TargetContent -eq 'old' -and (Get-FileHash -LiteralPath $liveTargets[0] -Algorithm SHA256 -ErrorAction Stop).Hash -ne $syntheticOld) { throw '合成 OldHash が live target と一致しません' }
    $script:QwenHookSyntheticLayoutHashes = @{ OldHash=$syntheticOld; NewHash=$syntheticNew }
    # 実 FixedLayout を退避し、fixture 専用の builder seam を script scope へ置く。
    # 以後の New-QwenHookProductionPlan / New-QwenHookRecoveryPlan（実 Restart /
    # 実 Recover 内の呼出を含む）はこの wrapper 経由で合成planを使う。
    $script:QwenHookRealFixedLayout = (Get-Command New-QwenHookFixedLayout -ErrorAction Stop).ScriptBlock
    Set-Item -Path 'Function:script:New-QwenHookFixedLayout' -Value {
        param([string]$RepositoryRoot, [string]$ComfyRoot)
        $layout = & $script:QwenHookRealFixedLayout $RepositoryRoot $ComfyRoot
        if ($null -ne $script:QwenHookSyntheticLayoutHashes) {
            $layout.OldHash = $script:QwenHookSyntheticLayoutHashes.OldHash
            $layout.NewHash = $script:QwenHookSyntheticLayoutHashes.NewHash
        }
        return $layout
    }
    $script:FakeExe = Get-CommandPath @('cmd.exe', 'cmd')
    if (-not $script:FakeExe) { $script:FakeExe = 'C:\Windows\System32\cmd.exe' }
    $script:FakeLauncher = $liveLauncher
    $script:RepoRoot = $liveRepo
    $script:RuntimeRoot = Join-Path $liveRepo 'runtime/generation-studio'
    $script:StatePath = Join-Path $script:RuntimeRoot 'runtime.json'
    $script:ConfigPath = Join-Path $script:RuntimeRoot 'config.json'
    $script:LogRoot = Join-Path $script:RuntimeRoot 'logs'
    $script:BinRoot = Join-Path $script:RuntimeRoot 'bin'
    $script:CasRoot = Join-Path $script:RuntimeRoot 'cas'
    $script:StopRequestPath = Join-Path $script:RuntimeRoot 'stop.request'
    $script:LockPath = Join-Path $script:RuntimeRoot 'launcher.lock'
    $script:DirectApiPort = 8001
    $script:DirectSitePort = 6013
    $script:ComfySupplementaryPathsPath = Join-Path $script:RuntimeRoot 'comfy-extra-model-paths.yaml'
    $liveIdentity = [pscustomobject]@{ pid=1234; creation_date='2026-11-07T00:00:00.000000+09:00'; executable=$liveExe; command_line="$liveExe ComfyUI/main.py" }
    $liveComfyState = [pscustomobject]@{ owned=$true; status='running'; root_pid=1234; launcher_pid=1234; pid=1234; launcher_executable=$liveExe; launcher_variant='run_nvidia_gpu.bat'; launcher_marker=$liveExe; marker=$liveComfy; root=$liveComfy; root_identity=$liveIdentity; tree_identities=@($liveIdentity) }
    $liveConfig = [pscustomobject]@{ launcher_id='test-launcher'; comfy_root=$liveComfy; comfy_host='127.0.0.1'; comfy_port=8188; comfy_disable_compiler=$false; api_port=8001; caddy_port=6003 }
    $liveState = [pscustomobject]@{ launcher_id='test-launcher'; components=[pscustomobject]@{ comfy=$liveComfyState } }
    [void](New-Item -ItemType Directory -Path $script:RuntimeRoot -Force)
    $liveConfig | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $script:ConfigPath -Encoding UTF8
    $liveState | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $script:StatePath -Encoding UTF8
    $script:FakeRunning[1234] = $liveIdentity
    return [pscustomobject]@{
        Repo=$liveRepo; ComfyRoot=$liveComfy; Source=$liveSource; Targets=$liveTargets
        Backups=$liveBackups; Stages=$liveStages; BackupRoot=$liveBackupRoot
        MarkerRoot=$liveMarkerRoot; Marker=$liveMarker; RecordPath=$liveRecordPath
        Exe=$liveExe; Launcher=$liveLauncher
    }
}
$source = Join-Path $FixtureRoot 'source'
$targets = @((Join-Path $FixtureRoot 'first'), (Join-Path $FixtureRoot 'second'))
$backups = @((Join-Path $FixtureRoot 'backup1'), (Join-Path $FixtureRoot 'backup2'))
$stages = @((Join-Path $FixtureRoot 'stage1'), (Join-Path $FixtureRoot 'stage2'))
[IO.File]::WriteAllText($source, 'new')
foreach ($target in $targets) { [IO.File]::WriteAllText($target, 'old') }
$plan = [pscustomobject]@{ Source=$source; Targets=$targets; Backups=$backups; Stages=$stages; Marker=(Join-Path $FixtureRoot 'marker'); OldHash=(Get-FileHash $targets[0]).Hash; NewHash=(Get-FileHash $source).Hash }
function Expect-Failure([scriptblock]$Action) {
    $failed = $false
    try { & $Action } catch { $failed = $true }
    if (-not $failed) { throw 'expected rejection' }
}
if ($Scenario -eq 'Preflight') {
    if ((Get-QwenHookPlanState $plan) -ne 'Update') { throw 'expected update' }; Write-Output 'PASS old'
    [IO.File]::WriteAllText($targets[0], 'new')
    Expect-Failure { Get-QwenHookPlanState $plan }; Write-Output 'PASS partial'
    [IO.File]::WriteAllText($targets[1], 'new')
    if ((Get-QwenHookPlanState $plan) -ne 'NoOp') { throw 'expected no-op' }; Write-Output 'PASS noop'
    [IO.File]::WriteAllText($backups[0], 'bad')
    Expect-Failure { Get-QwenHookPlanState $plan }; Write-Output 'PASS backup'
    [IO.File]::Delete($backups[0]); [IO.File]::WriteAllText($plan.Marker, 'incomplete')
    Expect-Failure { Get-QwenHookPlanState $plan }; Write-Output 'PASS marker'
    [IO.File]::Delete($plan.Marker); [IO.File]::WriteAllText($source, 'changed')
    Expect-Failure { Get-QwenHookPlanState $plan }; Write-Output 'PASS source'
}
if ($Scenario -eq 'Extended') {
    # 2-file 更新の stage 中断と明示回復の合成検証。helper の純粋関数のみを使う。
    if ((Get-QwenHookPlanState $plan) -ne 'Update') { throw 'expected update' }
    [IO.File]::WriteAllText($stages[0], 'stage')
    Expect-Failure { Get-QwenHookPlanState $plan }; Write-Output 'PASS stage'
    [IO.File]::Delete($stages[0])
    $extRoot = Join-Path $FixtureRoot 'ext'
    [void](New-Item -ItemType Directory -Path $extRoot -Force)
    $extSource = Join-Path $extRoot 'source'
    $extTargets = @((Join-Path $extRoot 'first'), (Join-Path $extRoot 'second'))
    $extBackups = @((Join-Path $extRoot 'backup1'), (Join-Path $extRoot 'backup2'))
    $extStages = @((Join-Path $extRoot 'stage1'), (Join-Path $extRoot 'stage2'))
    $extMarker = Join-Path $extRoot 'marker'
    $markerText = 'Qwen hook maintenance incomplete; inspect state and backup before recovery'
    [IO.File]::WriteAllText($extSource, 'new')
    foreach ($t in $extTargets) { [IO.File]::WriteAllText($t, 'old') }
    foreach ($b in $extBackups) { [IO.File]::WriteAllText($b, 'old') }
    [IO.File]::WriteAllText($extMarker, $markerText)
    $recPlan = [pscustomobject]@{
        Mode='old-recovery'; Source=$extSource; Targets=$extTargets; Backups=$extBackups; Stages=$extStages
        Marker=$extMarker; MarkerText=$markerText
        OldHash=(Get-FileHash $extTargets[0]).Hash; NewHash=(Get-FileHash $extSource).Hash
    }
    if ((Get-QwenHookRecoveryState $recPlan) -ne 'Recover') { throw 'expected recover' }; Write-Output 'PASS recovery'
    [IO.File]::WriteAllText($extTargets[0], 'new')
    if ((Get-QwenHookRecoveryState $recPlan) -ne 'Recover') { throw 'expected mixed recover' }; Write-Output 'PASS recovery-mixed'
    [IO.File]::WriteAllText($extTargets[0], 'old')
    [IO.File]::WriteAllText($extBackups[0], 'bad')
    Expect-Failure { Get-QwenHookRecoveryState $recPlan }; Write-Output 'PASS recovery-backup'
    [IO.File]::WriteAllText($extBackups[0], 'old')
    [IO.File]::Delete($extBackups[1])
    # 旧 hash の対象は対応 backup が無くても回復できる（要点5）。
    if ((Get-QwenHookRecoveryState $recPlan) -ne 'Recover') { throw 'expected recover with missing backup for old target' }; Write-Output 'PASS recovery-backup-missing'
    # 新 hash の対象は対応 backup が無いと回復できない。
    [IO.File]::WriteAllText($extTargets[0], 'new')
    [IO.File]::Delete($extBackups[0])
    Expect-Failure { Get-QwenHookRecoveryState $recPlan }; Write-Output 'PASS recovery-new-backup-missing'
    [IO.File]::WriteAllText($extTargets[0], 'old')
    [IO.File]::WriteAllText($extBackups[0], 'old')
    [IO.File]::WriteAllText($extBackups[1], 'old')
    [IO.File]::Delete($extMarker)
    Expect-Failure { Get-QwenHookRecoveryState $recPlan }; Write-Output 'PASS recovery-marker'
    [IO.File]::WriteAllText($extMarker, $markerText)
    [IO.File]::WriteAllText($extMarker, 'wrong')
    Expect-Failure { Get-QwenHookRecoveryState $recPlan }; Write-Output 'PASS recovery-marker-content'
    [IO.File]::WriteAllText($extMarker, $markerText)
    [IO.File]::WriteAllText($extTargets[1], 'unknown')
    Expect-Failure { Get-QwenHookRecoveryState $recPlan }; Write-Output 'PASS recovery-unknown'
    [IO.File]::WriteAllText($extTargets[1], 'old')
    [IO.File]::WriteAllText($extStages[1], 'stage')
    Expect-Failure { Get-QwenHookRecoveryState $recPlan }; Write-Output 'PASS recovery-stage'
    [IO.File]::Delete($extStages[1])
}
if ($Scenario -eq 'MarkerBlock') {
    # launcher の Assert-QwenHookStartAllowed / Assert-QwenHookOldRecoveryComplete を
    # AST から抽出する。helper は冒頭で実 Import-QwenHookHelper を通して読込済みのため、
    # Import-QwenHookHelper の空 stub は置かない。
    foreach ($name in @('Assert-QwenHookStartAllowed', 'Assert-QwenHookOldRecoveryComplete')) {
        $found = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
        if ($found.Count -ne 1) { throw "launcher function $name が見つかりません" }
        . ([scriptblock]::Create($found[0].Extent.Text))
    }
    $RepoRoot = $FixtureRoot
    $guardMarker = Join-Path $FixtureRoot '.runtime/qwen-image21-hook-maintenance/in-progress.marker'
    [void](New-Item -ItemType Directory -Path (Split-Path -Parent $guardMarker) -Force)
    [IO.File]::WriteAllText($guardMarker, 'Qwen hook maintenance incomplete; inspect state and backup before recovery')
    Expect-Failure { Assert-QwenHookStartAllowed }; Write-Output 'PASS marker-block'
    [IO.File]::Delete($guardMarker)
    Assert-QwenHookStartAllowed; Write-Output 'PASS marker-absent'
    [IO.File]::WriteAllText($guardMarker, 'Qwen hook maintenance incomplete; inspect state and backup before recovery')
    $badPlan = [pscustomobject]@{ Mode='update'; Marker=(Join-Path $FixtureRoot 'other-marker'); Source=$source; Targets=$targets; NewHash=(Get-FileHash $source).Hash }
    Expect-Failure { Assert-QwenHookStartAllowed $badPlan }; Write-Output 'PASS marker-mismatch'
    $markerText = 'Qwen hook maintenance incomplete; inspect state and backup before recovery'
    foreach ($b in $backups) { [IO.File]::WriteAllText($b, 'old') }
    $recPlan = [pscustomobject]@{
        Mode='old-recovery'; Source=$source; Targets=$targets; Backups=$backups; Stages=$stages
        Marker=$guardMarker; MarkerText=$markerText
        OldHash=(Get-FileHash $targets[0]).Hash; NewHash=(Get-FileHash $source).Hash
    }
    Assert-QwenHookStartAllowed $recPlan; Write-Output 'PASS marker-recovery'
    # 開始ガードは混在を許さない。片方だけ新 hash の計画は起動を止める（要点3）。
    [IO.File]::WriteAllText($targets[0], 'new')
    Expect-Failure { Assert-QwenHookStartAllowed $recPlan }; Write-Output 'PASS marker-recovery-mixed'
}
if ($Scenario -eq 'MaintenanceRecord') {
    # 実 launcher import → 更新途中失敗 → 保存 state 再読 → 明示回復の合成検証。
    # launcher 関数も AST から抽出し、helper と同じく実経路で呼ぶ。
    # ConvertTo-QwenHookCreationString は Save-QwenHookMaintenanceRecord が
    # 呼ぶため、Get-QwenHookMaintenanceCreationValues は
    # Get-QwenHookMaintenanceRecord が呼ぶため一覧に含める（無いと
    # 呼出先で認識されず失敗する）。
    foreach ($name in @('Begin-QwenHookUpdate', 'Save-QwenHookMaintenanceRecord', 'ConvertTo-QwenHookCreationString', 'Get-QwenHookMaintenanceCreationValues', 'Get-QwenHookMaintenanceRecord', 'Get-QwenHookMaintenanceRecordPath', 'Install-QwenHookOldAfterStop', 'Assert-QwenHookOldRecoveryComplete', 'Clear-QwenHookMaintenance')) {
        $found = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
        if ($found.Count -ne 1) { throw "launcher function $name が見つかりません" }
        . ([scriptblock]::Create($found[0].Extent.Text))
    }
    if ($null -eq (Get-Command New-QwenHookProductionPlan -ErrorAction SilentlyContinue)) { throw '実 import で helper 関数が見えません' }
    Write-Output 'PASS real-import'
    $mrRoot = Join-Path $FixtureRoot 'mr'
    $mrRepo = Join-Path $mrRoot 'repo'
    $mrComfy = Join-Path $mrRoot 'comfy'
    $mrSource = Join-Path $mrRepo 'packages/generation_studio/h3_turbo_attestation.py'
    $mrTargets = @(
        (Join-Path $mrComfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'),
        (Join-Path $mrComfy 'ComfyUI/custom_nodes/73_official_alias_attestation/alias_support/h3_turbo_attestation.py')
    )
    $mrBackupRoot = Join-Path $mrComfy 'ComfyUI/backup/73-qwen-image21-hook-lifecycle-20261107'
    $mrBackups = @((Join-Path $mrBackupRoot 'h3-old.py'), (Join-Path $mrBackupRoot 'alias-old.py'))
    $mrStages = @($mrTargets | ForEach-Object { Join-Path (Split-Path -Parent $_) '.__73_qwen_image21_hook_stage' })
    $mrMarkerRoot = Join-Path $mrRepo '.runtime/qwen-image21-hook-maintenance'
    $mrMarker = Join-Path $mrMarkerRoot 'in-progress.marker'
    $markerText = 'Qwen hook maintenance incomplete; inspect state and backup before recovery'
    [void](New-Item -ItemType Directory -Path (Split-Path -Parent $mrSource) -Force)
    [IO.File]::WriteAllText($mrSource, 'new')
    foreach ($t in $mrTargets) { [void](New-Item -ItemType Directory -Path (Split-Path -Parent $t) -Force); [IO.File]::WriteAllText($t, 'old') }
    $mrPlan = [pscustomobject]@{
        Mode='old-recovery'; RepositoryRoot=$mrRepo; ComfyRoot=$mrComfy
        Source=$mrSource; Targets=$mrTargets; Backups=$mrBackups; Stages=$mrStages
        BackupRoot=$mrBackupRoot; MarkerRoot=$mrMarkerRoot; Marker=$mrMarker; MarkerText=$markerText
        OldHash=(Get-FileHash $mrTargets[0]).Hash; NewHash=(Get-FileHash $mrSource).Hash
    }
    if ((Get-QwenHookPlanState $mrPlan) -ne 'Update') { throw 'expected update' }; Write-Output 'PASS plan-update'
    $mrExe = Join-Path $mrComfy 'python_embeded/python.exe'
    $mrIdentity = [pscustomobject]@{ pid=1234; creation_date='2026-11-07T00:00:00.000000+09:00'; executable=$mrExe; command_line="$mrExe ComfyUI/main.py" }
    $mrComfyState = [pscustomobject]@{ owned=$true; status='running'; root_pid=1234; launcher_pid=1234; pid=1234; launcher_executable=$mrExe; launcher_variant='run_nvidia_gpu.bat'; launcher_marker=$mrExe; marker=$mrComfy; root=$mrComfy; root_identity=$mrIdentity; tree_identities=@($mrIdentity) }
    $mrConfig = [pscustomobject]@{ launcher_id='test-launcher'; comfy_root=$mrComfy; comfy_host='127.0.0.1'; comfy_port=8188 }
    $mrState = [pscustomobject]@{ launcher_id='test-launcher'; components=[pscustomobject]@{ comfy=$mrComfyState } }
    Begin-QwenHookUpdate $mrPlan
    if (-not (Test-Path -LiteralPath $mrMarker -PathType Leaf)) { throw 'expected marker' }; Write-Output 'PASS marker-created'
    Save-QwenHookMaintenanceRecord $mrPlan $mrConfig $mrState
    $mrRecordPath = Join-Path $mrMarkerRoot 'maintenance.json'
    if (-not (Test-Path -LiteralPath $mrRecordPath -PathType Leaf)) { throw 'expected maintenance record' }; Write-Output 'PASS maintenance-saved'
    # 2 backup が揃う前の失敗でも、両 target が OldHash なら回復できる（要点5）。
    # backup1 だけの状態で回復対象になる。
    [void](New-Item -ItemType Directory -Path $mrBackupRoot -Force)
    [IO.File]::Copy($mrTargets[0], $mrBackups[0], $false)
    if ((Get-QwenHookRecoveryState $mrPlan) -ne 'Recover') { throw 'expected recover before 2 backups' }; Write-Output 'PASS recovery-before-2-backups'
    # 2 backup 完了＋片方だけ置換（部分更新）では old/new 混在の回復が通る。
    [IO.File]::Copy($mrTargets[1], $mrBackups[1], $false)
    [IO.File]::WriteAllText($mrTargets[0], 'new')
    if ((Get-QwenHookRecoveryState $mrPlan) -ne 'Recover') { throw 'expected mixed recover' }; Write-Output 'PASS recovery-mixed'
    # 保存 state を disk から fresh に読み直す。
    $reread = Get-QwenHookMaintenanceRecord $mrPlan
    if ([int]$reread.root_pid -ne 1234 -or [string]$reread.root_identity.creation_date -ne '2026-11-07T00:00:00.000000+09:00' -or [string]$reread.root_identity.executable -ne $mrExe) { throw 'expected maintenance reread' }; Write-Output 'PASS maintenance-reread'
    # 回帰：root/tree の creation 文字列は型・精度・offset を保持する。
    if ($reread.root_identity.creation_date -isnot [string] -or $reread.tree_identities[0].creation_date -isnot [string] -or [string]$reread.tree_identities[0].creation_date -ne '2026-11-07T00:00:00.000000+09:00') { throw 'expected maintenance creation string type' }; Write-Output 'PASS maintenance-creation-string'
    # 回帰：既存shell（Windows PowerShell 5.1）でも creation 文字列を
    # 精度・offset 込みでそのまま読み戻せること。合成recordの読込だけを
    # powershell.exe で行い、実サービスには触れない。probe は実
    # Get-QwenHookMaintenanceRecord の定義を launcher から抽出して使う。
    # 正式pathは dots の独立RO確認済み（5.1.26100.9168、DateKindなし）。
    # PATH解決ではなく正式pathで実行し、確認対象のbinaryを固定する。
    $ps51Path = 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'
    if (-not (Test-Path -LiteralPath $ps51Path -PathType Leaf)) { throw 'powershell.exe が見つかりません' }
    # 製品 helper は元 bytes をそのまま copy して検査する（copy だけを補正して
    # 通さない）。製品 helper 自体が UTF-8 BOM 付きであることを確認する
    # （BOM なしだと 5.1 が ANSI として誤デコードし parse 失敗する）。
    $mrHelperBytes = [IO.File]::ReadAllBytes($Helper)
    if ($mrHelperBytes.Length -lt 3 -or $mrHelperBytes[0] -ne 0xEF -or $mrHelperBytes[1] -ne 0xBB -or $mrHelperBytes[2] -ne 0xBF) { throw 'expected product helper to carry UTF-8 BOM' }
    [IO.File]::WriteAllBytes((Join-Path $FixtureRoot 'qwen-image21-comfy-hook.ps1'), $mrHelperBytes)
    $compatProbePath = Join-Path $FixtureRoot 'maintenance-compat51-probe.ps1'
    $getRecordFn = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-QwenHookMaintenanceRecord' }, $true)
    $getPathFn = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-QwenHookMaintenanceRecordPath' }, $true)
    $getRuntimeFn = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-RuntimeProperty' }, $true)
    $getCreationFn = $launcherAst.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Get-QwenHookMaintenanceCreationValues' }, $true)
    if ($getRecordFn.Count -ne 1 -or $getPathFn.Count -ne 1 -or $getRuntimeFn.Count -ne 1 -or $getCreationFn.Count -ne 1) { throw 'launcher function が見つかりません' }
    $compatProbeBody = @'
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Import-QwenHookHelper
$compatPlan = [pscustomobject]@{ MarkerRoot=$MarkerRoot; ComfyRoot=$ComfyRoot; Marker=$Marker }
$compatRec = Get-QwenHookMaintenanceRecord $compatPlan
if ([string]$compatRec.root_identity.creation_date -ne $ExpectedRoot) { throw "compat51 root creation mismatch: '$($compatRec.root_identity.creation_date)'" }
if ($compatRec.root_identity.creation_date -isnot [string] -or $compatRec.tree_identities[0].creation_date -isnot [string] -or [string]$compatRec.tree_identities[0].creation_date -ne $ExpectedTree) { throw 'compat51 tree creation mismatch' }
Write-Output 'PROBE-OK'
'@
    $compatProbeText = "param([string]`$MarkerRoot, [string]`$ComfyRoot, [string]`$Marker, [string]`$ExpectedRoot, [string]`$ExpectedTree)`n" + $importFn[0].Extent.Text + "`n" + $getPathFn[0].Extent.Text + "`n" + $getRuntimeFn[0].Extent.Text + "`n" + $getCreationFn[0].Extent.Text + "`n" + $getRecordFn[0].Extent.Text + "`n" + $compatProbeBody
    # powershell.exe 5.1 は BOM なし .ps1 を ANSI として読むため、日本語コメント
    # を含む probe は UTF-8 BOM 付きで書く（BOM なしだと誤デコードで parse 失敗）。
    [IO.File]::WriteAllText($compatProbePath, $compatProbeText, [Text.UTF8Encoding]::new($true))
    $compatOut = & $ps51Path -NoProfile -NonInteractive -File $compatProbePath $mrMarkerRoot $mrComfy $mrMarker '2026-11-07T00:00:00.000000+09:00' '2026-11-07T00:00:00.000000+09:00' 2>&1
    if ($LASTEXITCODE -ne 0) { throw "compat51 maintenance read probe failed: $compatOut" }
    if (-not ($compatOut -match 'PROBE-OK')) { throw "compat51 maintenance read probe unexpected output: $compatOut" }
    Write-Output 'PASS maintenance-compat51-read'
    # 回帰：root/tree の JSON プロパティ順を入れ替えても同じ creation 値を保つ。
    # 作成済み record の bytes を保存し、順序を入れ替えた record を書いて Get
    # で読み直す。順序入替は Save の書込順と逆（tree を先、creation_date を
    # 各 identity の先頭）にし、created_utc は Get が検証しないため省く。
    # 検証後は元の bytes へ戻す。
    $mrOrigRecordBytes = [IO.File]::ReadAllBytes($mrRecordPath)
    $mrIdentitySwap = [pscustomobject]@{ creation_date='2026-11-07T00:00:00.000000+09:00'; pid=1234; executable=$mrExe; command_line="$mrExe ComfyUI/main.py" }
    $mrSwapRecord = [ordered]@{
        tree_identities=@($mrIdentitySwap)
        root_identity=$mrIdentitySwap
        version=1; kind='qwen-hook-maintenance'; launcher_id='test-launcher'
        comfy_root=$mrComfy; maintenance_marker=$mrMarker; root_pid=1234
    }
    [IO.File]::WriteAllText($mrRecordPath, ($mrSwapRecord | ConvertTo-Json -Depth 6))
    $mrSwapReread = Get-QwenHookMaintenanceRecord $mrPlan
    if ([string]$mrSwapReread.root_identity.creation_date -ne '2026-11-07T00:00:00.000000+09:00' -or [string]$mrSwapReread.tree_identities[0].creation_date -ne '2026-11-07T00:00:00.000000+09:00' -or [int]$mrSwapReread.root_pid -ne 1234) { throw 'expected maintenance order swap reread' }; Write-Output 'PASS maintenance-order-swap'
    [IO.File]::WriteAllBytes($mrRecordPath, $mrOrigRecordBytes)
    # 回帰：別階層の同名 key（nested_review_metadata.creation_date）があっても
    # root_identity.creation_date は正しい path の値を保持する。dots の実反例
    # （1794157499）と同じ配置：nested を root 内の先頭、値は 11/7、
    # root 自身は 11/8 01:02:03.123456+09:00、tree は 11/7。
    $mrNestedRoot = [pscustomobject]@{
        nested_review_metadata=[pscustomobject]@{ creation_date='2026-11-07T00:00:00.000000+09:00' }
        pid=1234; creation_date='2026-11-08T01:02:03.123456+09:00'; executable=$mrExe; command_line="$mrExe ComfyUI/main.py"
    }
    $mrNestedRecord = [ordered]@{
        version=1; kind='qwen-hook-maintenance'; launcher_id='test-launcher'
        comfy_root=$mrComfy; maintenance_marker=$mrMarker; root_pid=1234
        root_identity=$mrNestedRoot
        tree_identities=@($mrIdentitySwap)
    }
    [IO.File]::WriteAllText($mrRecordPath, ($mrNestedRecord | ConvertTo-Json -Depth 6))
    $mrNestedReread = Get-QwenHookMaintenanceRecord $mrPlan
    if ([string]$mrNestedReread.root_identity.creation_date -ne '2026-11-08T01:02:03.123456+09:00' -or $mrNestedReread.root_identity.creation_date -isnot [string] -or [string]$mrNestedReread.tree_identities[0].creation_date -ne '2026-11-07T00:00:00.000000+09:00' -or $mrNestedReread.tree_identities[0].creation_date -isnot [string] -or [int]$mrNestedReread.root_pid -ne 1234) { throw 'expected maintenance nested same key reread' }; Write-Output 'PASS maintenance-nested-same-key'
    # 回帰：同じ別階層同名 key の record を既存 shell（5.1）でも正しく読めること。
    # 5.1 probe は期待値を引数で受け取る（上記の compat51-read と同じ probe）。
    $compatNestedOut = & $ps51Path -NoProfile -NonInteractive -File $compatProbePath $mrMarkerRoot $mrComfy $mrMarker '2026-11-08T01:02:03.123456+09:00' '2026-11-07T00:00:00.000000+09:00' 2>&1
    if ($LASTEXITCODE -ne 0) { throw "compat51 nested same key probe failed: $compatNestedOut" }
    if (-not ($compatNestedOut -match 'PROBE-OK')) { throw "compat51 nested same key probe unexpected output: $compatNestedOut" }
    Write-Output 'PASS maintenance-compat51-nested-key'
    [IO.File]::WriteAllBytes($mrRecordPath, $mrOrigRecordBytes)
    # 回帰：非文字列・欠落の creation_date は拒否する。culture 形式などの
    # 既存文字列はそのまま通るため、拒否対象は型・欠落だけにする。
    $mrBadRecord = [ordered]@{
        version=1; kind='qwen-hook-maintenance'; launcher_id='test-launcher'
        comfy_root=$mrComfy; maintenance_marker=$mrMarker; root_pid=1234
        root_identity=[pscustomobject]@{ pid=1234; creation_date=12345; executable=$mrExe; command_line="$mrExe ComfyUI/main.py" }
        tree_identities=@($mrIdentitySwap)
    }
    [IO.File]::WriteAllText($mrRecordPath, ($mrBadRecord | ConvertTo-Json -Depth 6))
    Expect-Failure { Get-QwenHookMaintenanceRecord $mrPlan }; Write-Output 'PASS maintenance-reject-nonstring'
    [IO.File]::WriteAllBytes($mrRecordPath, $mrOrigRecordBytes)
    $mrBadTreeRecord = [ordered]@{
        version=1; kind='qwen-hook-maintenance'; launcher_id='test-launcher'
        comfy_root=$mrComfy; maintenance_marker=$mrMarker; root_pid=1234
        root_identity=$mrIdentitySwap
        tree_identities=@([pscustomobject]@{ pid=1234; executable=$mrExe; command_line="$mrExe ComfyUI/main.py" })
    }
    [IO.File]::WriteAllText($mrRecordPath, ($mrBadTreeRecord | ConvertTo-Json -Depth 6))
    Expect-Failure { Get-QwenHookMaintenanceRecord $mrPlan }; Write-Output 'PASS maintenance-reject-missing-tree'
    [IO.File]::WriteAllBytes($mrRecordPath, $mrOrigRecordBytes)
    $mrBadRootRecord = [ordered]@{
        version=1; kind='qwen-hook-maintenance'; launcher_id='test-launcher'
        comfy_root=$mrComfy; maintenance_marker=$mrMarker; root_pid=1234
        root_identity=[pscustomobject]@{ pid=1234; executable=$mrExe; command_line="$mrExe ComfyUI/main.py" }
        tree_identities=@($mrIdentitySwap)
    }
    [IO.File]::WriteAllText($mrRecordPath, ($mrBadRootRecord | ConvertTo-Json -Depth 6))
    Expect-Failure { Get-QwenHookMaintenanceRecord $mrPlan }; Write-Output 'PASS maintenance-reject-missing-root'
    [IO.File]::WriteAllBytes($mrRecordPath, $mrOrigRecordBytes)
    # 明示回復：実 Install で両 target を旧へ戻し、完了判定が通る。
    Install-QwenHookOldAfterStop $mrPlan
    if ((Get-QwenHookRecoveryCompletionState $mrPlan) -ne 'Recovered') { throw 'expected recovered' }; Write-Output 'PASS recovery-complete'
    # 完了判定は混在を許さない。
    [IO.File]::WriteAllText($mrTargets[0], 'new')
    Expect-Failure { Get-QwenHookRecoveryCompletionState $mrPlan }; Write-Output 'PASS recovery-complete-mixed'
    [IO.File]::WriteAllText($mrTargets[0], 'old')
    Clear-QwenHookMaintenance $mrPlan
    if ((Test-Path -LiteralPath $mrMarker) -or (Test-Path -LiteralPath $mrRecordPath)) { throw 'expected maintenance cleared' }; Write-Output 'PASS maintenance-cleared'
}
if ($Scenario -eq 'NoOpStop') {
    # 両 target 新 hash の更新再実行は、実 Restart-Comfy の早期 return による
    # 正常 no-op。停止・コピー・再起動のいずれも呼ばれない（要点4）。
    $h = Initialize-QwenHookLiveHarness 'new'
    $noopPlan = New-QwenHookProductionPlan $script:RepoRoot $h.ComfyRoot
    if ((Get-QwenHookPlanState $noopPlan) -ne 'NoOp') { throw 'expected no-op' }; Write-Output 'PASS noop-state'
    Restart-Comfy -UpdateQwenHook
    Write-Output 'PASS noop-restart'
    if ([int]$script:Spy['Stop-Component'] -ne 0) { throw 'no-op must not stop' }; Write-Output 'PASS noop-no-stop'
    if ([int]$script:Spy['Install-QwenHookAfterStop'] -ne 0) { throw 'no-op must not install' }; Write-Output 'PASS noop-no-install'
    if ([int]$script:Spy['Ensure-Comfy'] -ne 0) { throw 'no-op must not ensure' }; Write-Output 'PASS noop-no-ensure'
    if (Test-Path -LiteralPath $h.Marker) { throw 'no-op must not create marker' }; Write-Output 'PASS noop-no-marker'
    foreach ($b in $h.Backups) { if (Test-Path -LiteralPath $b) { throw 'no-op must not create backup' } }
    foreach ($s in $h.Stages) { if (Test-Path -LiteralPath $s) { throw 'no-op must not create stage' } }
    Write-Output 'PASS noop-no-backup-stage'
    $afterState = Load-State
    $afterComfy = Get-RuntimeProperty (Get-RuntimeProperty $afterState 'components' $null) 'comfy' $null
    if ([int](Get-RuntimeProperty $afterComfy 'root_pid' 0) -ne 1234 -or -not $script:FakeRunning.ContainsKey(1234)) { throw 'no-op must not change state' }; Write-Output 'PASS noop-state-unchanged'
}
if ($Scenario -eq 'ReparseBlock') {
    # marker/backup/stage の祖先 reparse point を拒否する。junction は
    # 管理者権限なしで作成できる。
    $linkTarget = Join-Path $FixtureRoot 'reparse-target'
    [void](New-Item -ItemType Directory -Path $linkTarget -Force)
    $link = Join-Path $FixtureRoot 'reparse-link'
    [void](New-Item -ItemType Junction -Path $link -Target $linkTarget)
    try {
        Expect-Failure { Assert-QwenHookNoReparseAncestor (Join-Path $link 'marker') }; Write-Output 'PASS reparse-marker-ancestor'
        Expect-Failure { Assert-QwenHookNoReparseAncestor (Join-Path $link 'backup1') }; Write-Output 'PASS reparse-backup-ancestor'
        Expect-Failure { Assert-QwenHookNoReparseAncestor (Join-Path $link 'stage1') }; Write-Output 'PASS reparse-stage-ancestor'
        Assert-QwenHookNoReparseAncestor (Join-Path $FixtureRoot 'plain-marker'); Write-Output 'PASS reparse-plain-ok'
    } finally {
        [IO.Directory]::Delete($link)
    }
}
if ($Scenario -eq 'RecoveryComplete') {
    # 回復後の完了判定は両 target OldHash が必須。開始時の混在許容とは別。
    $markerText = 'Qwen hook maintenance incomplete; inspect state and backup before recovery'
    foreach ($b in $backups) { [IO.File]::WriteAllText($b, 'old') }
    [IO.File]::WriteAllText($plan.Marker, $markerText)
    $recPlan = [pscustomobject]@{
        Mode='old-recovery'; Source=$source; Targets=$targets; Backups=$backups; Stages=$stages
        Marker=$plan.Marker; MarkerText=$markerText
        OldHash=(Get-FileHash $targets[0]).Hash; NewHash=(Get-FileHash $source).Hash
    }
    if ((Get-QwenHookRecoveryCompletionState $recPlan) -ne 'Recovered') { throw 'expected recovered' }; Write-Output 'PASS completion-both-old'
    # 旧 hash の対象は対応 backup が無くても完了とみなす（要点5）。
    [IO.File]::Delete($backups[1])
    if ((Get-QwenHookRecoveryCompletionState $recPlan) -ne 'Recovered') { throw 'expected recovered with missing backup for old target' }; Write-Output 'PASS completion-backup-missing'
    [IO.File]::WriteAllText($backups[1], 'old')
    [IO.File]::WriteAllText($targets[0], 'new')
    Expect-Failure { Get-QwenHookRecoveryCompletionState $recPlan }; Write-Output 'PASS completion-mixed'
    [IO.File]::WriteAllText($targets[0], 'old')
    [IO.File]::WriteAllText($targets[1], 'unknown')
    Expect-Failure { Get-QwenHookRecoveryCompletionState $recPlan }; Write-Output 'PASS completion-unknown'
    [IO.File]::WriteAllText($targets[1], 'old')
    [IO.File]::WriteAllText($backups[0], 'bad')
    Expect-Failure { Get-QwenHookRecoveryCompletionState $recPlan }; Write-Output 'PASS completion-backup'
    [IO.File]::WriteAllText($backups[0], 'old')
    [IO.File]::WriteAllText($stages[1], 'stage')
    Expect-Failure { Get-QwenHookRecoveryCompletionState $recPlan }; Write-Output 'PASS completion-stage'
    [IO.File]::Delete($stages[1])
}
if ($Scenario -eq 'StrictDefaultImport') {
    # Set-StrictMode -Version Latest 下で、override 未定義の初回 import が
    # 既定 helper path で通ること（要点1）。probe は別プロセスで走らせ、
    # fixture の $script:QwenHookHelperPath を見ないようにする。
    # Import 関数を ScriptBlock.Create で定義すると $PSScriptRoot が空に
    # なり既定 path が解決できないため、launcher から抽出した実 Import
    # 関数の定義そのものを probe ファイルのトップレベルへ埋め込む。
    # probe は実ファイルとして実行され、$PSScriptRoot は probe の置かれた
    # FixtureRoot になる（helper は既存通り probe の隣へ copy）。
    Copy-Item -LiteralPath $Helper -Destination (Join-Path $FixtureRoot 'qwen-image21-comfy-hook.ps1')
    $probePath = Join-Path $FixtureRoot 'strict-default-import-probe.ps1'
    $probeBody = @'
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
# override は未定義のまま。既定 path ($PSScriptRoot 直下の helper) で import する。
Import-QwenHookHelper
if ($null -eq (Get-Command Get-QwenHookRecoveryState -ErrorAction SilentlyContinue)) { throw 'helper が見えません' }
Write-Output 'PROBE-OK'
'@
    # param は呼出形の互換のため残す。probe 本体は Launcher を使わない
    # （実 Import 定義を埋め込み済み。launcher の parse・存在確認は
    # この fixture の先頭で済ませている）。
    $probeText = "param([string]`$Launcher)`n" + $importFn[0].Extent.Text + "`n" + $probeBody
    Set-Content -LiteralPath $probePath -Value $probeText -Encoding UTF8
    $probeOut = & pwsh -NoProfile -NonInteractive -File $probePath -Launcher $Launcher 2>&1
    if ($LASTEXITCODE -ne 0) { throw "strict default import probe failed: $probeOut" }
    if (-not ($probeOut -match 'PROBE-OK')) { throw "strict default import probe unexpected output: $probeOut" }
    Write-Output 'PASS strict-default-import'
}
if ($Scenario -eq 'RecoveryMainPath') {
    # 実 Restart-Comfy の停止→保存→install 失敗→実 Recover の live 経路（要点4）。
    # 停止失敗は BackupRoot をファイルで塞いで注入する。実プロセスは一切起動しない。
    $h = Initialize-QwenHookLiveHarness 'old'
    if ((Get-QwenHookPlanState (New-QwenHookProductionPlan $script:RepoRoot $h.ComfyRoot)) -ne 'Update') { throw 'expected update' }; Write-Output 'PASS live-plan-update'
    [void](New-Item -ItemType Directory -Path (Join-Path $h.ComfyRoot 'ComfyUI/backup') -Force)
    [IO.File]::WriteAllText($h.BackupRoot, 'block')
    $restartError = ''
    try { Restart-Comfy -UpdateQwenHook } catch { $restartError = $_.Exception.Message }
    if (-not $restartError) { throw 'expected Restart-Comfy to fail at install' }
    if ([int]$script:Spy['Stop-Component'] -ne 1) { throw 'expected exactly one stop' }; Write-Output 'PASS live-restart-stopped'
    if ([int]$script:Spy['Install-QwenHookAfterStop'] -ne 1 -or [int]$script:Spy['Ensure-Comfy'] -ne 0) { throw 'expected one install attempt and no ensure' }; Write-Output 'PASS live-install-failed'
    $stoppedState = Load-State
    $stoppedComfy = Get-RuntimeProperty (Get-RuntimeProperty $stoppedState 'components' $null) 'comfy' $null
    if ($null -ne $stoppedComfy) { throw 'expected comfy null after failed restart' }; Write-Output 'PASS live-state-null-reread'
    if (-not (Test-Path -LiteralPath $h.Marker -PathType Leaf) -or -not (Test-Path -LiteralPath $h.RecordPath -PathType Leaf)) { throw 'expected marker and maintenance record kept' }
    foreach ($t in $h.Targets) { if ([IO.File]::ReadAllText($t) -ne 'old') { throw 'expected targets unchanged after failed restart' } }
    Write-Output 'PASS live-marker-record-kept'
    Recover-ComfyQwenImage21Old
    if ([int]$script:Spy['Ensure-Comfy'] -ne 1) { throw 'expected exactly one ensure in recovery' }; Write-Output 'PASS live-recovered'
    foreach ($t in $h.Targets) { if ([IO.File]::ReadAllText($t) -ne 'old') { throw 'expected targets old after recovery' } }; Write-Output 'PASS live-targets-old'
    $freshState = Load-State
    $freshComfy = Get-RuntimeProperty (Get-RuntimeProperty $freshState 'components' $null) 'comfy' $null
    $freshPid = [int](Get-RuntimeProperty $freshComfy 'root_pid' 0)
    if ($null -eq $freshComfy -or $freshPid -le 0 -or $freshPid -eq 1234 -or -not [bool](Get-RuntimeProperty $freshComfy 'owned' $false) -or [string](Get-RuntimeProperty $freshComfy 'status' '') -notin @('starting', 'running') -or [string](Get-RuntimeProperty $freshComfy 'marker' '') -ne $h.ComfyRoot) { throw 'expected new owned comfy identity' }; Write-Output 'PASS live-new-identity'
    if ((Test-Path -LiteralPath $h.Marker) -or (Test-Path -LiteralPath $h.RecordPath)) { throw 'expected marker and maintenance record cleared' }; Write-Output 'PASS live-maintenance-cleared'
    if ($script:FakeRunning.ContainsKey(1234) -or -not $script:FakeRunning.ContainsKey($freshPid)) { throw 'expected old pid stopped and new pid running' }; Write-Output 'PASS live-old-stopped'
}

