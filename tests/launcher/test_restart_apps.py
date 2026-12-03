"""実プロセスを操作せず、限定再起動の dispatch と状態遷移を検証する。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
SHELLS = [path for name in ("pwsh", "powershell") if (path := shutil.which(name))]


STUBS = r'''
$script:Events = [Collections.Generic.List[string]]::new()
$script:Snapshots = [Collections.Generic.List[object]]::new()
$script:Processes = @{}
function New-TestComponent([string]$Name, [int]$ProcessId) {
    $marker = if ($Name -eq 'api') { 'apps.api.launcher' } elseif ($Name -eq 'direct_api') { 'apps.api.direct_main' } else { 'apps.worker.main' }
    $command = if ($Name -eq 'direct_api') { 'python -m uvicorn apps.api.direct_main:app --host 127.0.0.1' } else { "python -m $marker" }
    $process = [pscustomobject]@{
        ProcessId = $ProcessId; ParentProcessId = 99; CreationDate = 'initial-creation'
        ExecutablePath = 'C:\test\python.exe'; CommandLine = $command
    }
    $script:Processes[$ProcessId] = $process
    return [pscustomobject]@{
        owned = $true; pid = $ProcessId; root_pid = $ProcessId
        root_identity = [pscustomobject](Get-ProcessIdentity $process)
        marker = $marker; executable = 'C:\test\python.exe'; status = 'running'
    }
}
$script:TestConfig = [pscustomobject]@{ launcher_id = 'test-owner'; bootstrap_token = 'private-config-value' }
$script:TestState = [pscustomobject]@{
    launcher_id = 'test-owner'; launcher_mode = 'interactive'; started_at = 'original-time'
    control = [pscustomobject]@{ pid = 500; owned = $true; marker = 'control' }
    components = [pscustomobject]@{
        api = New-TestComponent 'api' 101; worker = New-TestComponent 'worker' 102
        comfy = [pscustomobject]@{ pid = 600; note = 'preserve-comfy' }
        caddy = [pscustomobject]@{ pid = 700; note = 'preserve-caddy' }
        iib = [pscustomobject]@{ pid = 800; note = 'preserve-iib' }
        postgres = [pscustomobject]@{ pid = 900; note = 'preserve-postgres' }
    }
    ports = [pscustomobject]@{ api = 8000; comfy = 8188 }
}
$script:OriginalState = $script:TestState | ConvertTo-Json -Depth 16 | ConvertFrom-Json
if ($env:TEST_RESTART_SCENARIO -like 'direct-*') {
    $script:TestState.components | Add-Member -NotePropertyName direct_api -NotePropertyValue (New-TestComponent 'direct_api' 103)
}
switch ($env:TEST_RESTART_SCENARIO) {
    'direct-unowned' { $script:TestState.components.direct_api.owned = $false }
    'direct-spoofed' {
        $script:Processes[103].CommandLine = 'python -m other -m uvicorn apps.api.direct_main:app'
        $script:TestState.components.direct_api.root_identity.command_line = $script:Processes[103].CommandLine
    }
    'direct-reused-pid' { $script:Processes[103].CreationDate = 'reused-creation' }
    'direct-missing-identity' { $script:TestState.components.direct_api.root_identity = $null }
    'legacy-api' {
        $script:TestState.components.api.marker = 'apps.api.main'
        $script:Processes[101].CommandLine = 'python -m uvicorn apps.api.main:app --host 127.0.0.1'
        $script:TestState.components.api.root_identity.command_line = $script:Processes[101].CommandLine
    }
    'spoofed-command' {
        $script:Processes[101].CommandLine = 'python -m other apps.api.launcher'
        $script:TestState.components.api.root_identity.command_line = $script:Processes[101].CommandLine
    }
    'marker-suffix' {
        $script:Processes[101].CommandLine = 'python -m apps.api.launcher_unrelated'
        $script:TestState.components.api.root_identity.command_line = $script:Processes[101].CommandLine
    }
    'spoofed-second-module' {
        $script:Processes[101].CommandLine = 'python -m other -m apps.api.launcher'
        $script:TestState.components.api.root_identity.command_line = $script:Processes[101].CommandLine
    }
    'spoofed-code' {
        $script:Processes[101].CommandLine = 'python -c "print(''-m apps.api.launcher '')"'
        $script:TestState.components.api.root_identity.command_line = $script:Processes[101].CommandLine
    }
    'missing-state' { $script:TestState = $null }
    'missing-api' { $script:TestState.components.api = $null }
    'missing-worker' { $script:TestState.components.worker = $null }
    'unowned-api' { $script:TestState.components.api.owned = $false }
    'unowned-worker' { $script:TestState.components.worker.owned = $false }
    'string-owned' { $script:TestState.components.api.owned = 'true' }
    'wrong-launcher' { $script:TestState.launcher_id = 'other-owner' }
    'wrong-marker' { $script:TestState.components.api.marker = 'other.application' }
    'missing-identity' { $script:TestState.components.api.root_identity = $null }
    'incomplete-identity' { $script:TestState.components.api.root_identity.creation_date = '' }
    'reused-pid' { $script:Processes[101].CreationDate = 'reused-creation' }
    'dead-worker' { $script:Processes.Remove(102) }
    'canceled' { Request-Stop }
}
function Assert-TestLock {
    $other = $null
    try { $other = [IO.File]::Open($LockPath, 'OpenOrCreate', 'ReadWrite', 'None') } catch { return }
    $other.Dispose()
    throw 'launcher lock was not held'
}
function Get-Config { return $script:TestConfig }
function Load-State { return $script:TestState }
function Get-PythonPath { return 'C:\test\python.exe' }
function Get-CimInstance {
    param($ClassName, $Filter, $ErrorAction)
    if ($ClassName -ne 'Win32_Process' -or $Filter -notmatch '^ProcessId=(\d+)$') { throw 'unexpected process lookup' }
    return $script:Processes[[int]$Matches[1]]
}
function Save-State($State) {
    Assert-TestLock
    $script:TestState = $State
    $script:Events.Add('save')
    $script:Snapshots.Add(($State | ConvertTo-Json -Depth 16 | ConvertFrom-Json))
}
function Stop-Component($Name, $Component) {
    Assert-TestLock
    if ($Name -notin @('worker', 'api', 'direct_api') -or -not $Component.owned) { throw 'unexpected stop target' }
    $script:Events.Add("stop:$Name")
    if ($env:TEST_RESTART_SCENARIO -in @("stop-$Name-failure", "direct-stop-$Name-failure")) { throw 'private-stop-value' }
    if ($env:TEST_RESTART_SCENARIO -eq 'cancel-after-worker' -and $Name -eq 'worker') { Request-Stop }
}
function Invoke-Migrations($Config, $PythonPath) {
    Assert-TestLock
    if ($script:TestState.components.worker -or $script:TestState.components.api) { throw 'apps were not cleared' }
    $script:Events.Add('migrate')
    if ($env:TEST_RESTART_SCENARIO -in @('migration-failure', 'direct-migration-failure')) { throw 'private-migration-value' }
}
function Ensure-Api($Config, $PythonPath, $State) {
    Assert-TestLock
    if ($env:TEST_RESTART_SCENARIO -eq 'direct-api-start-failure') { throw 'private-start-value' }
    if ($env:NOVELAI_PERSISTENT_API_TOKEN -ne 'private-env-value') { throw 'root environment was not imported' }
    $script:Events.Add('start:api')
    $State.components.api = New-TestComponent 'api' 201
}
function Ensure-Worker($Config, $PythonPath, $State) {
    Assert-TestLock
    $script:Events.Add('start:worker')
    $State.components.worker = New-TestComponent 'worker' 202
}
function Ensure-DirectApi($Config, $PythonPath, $State) {
    Assert-TestLock
    $script:Events.Add('start:direct_api')
    $State.components.direct_api = New-TestComponent 'direct_api' 203
}
function Write-ControlSurface($Config, $State, $FailureReason) {
    $script:Events.Add('status')
    Write-Output 'SANITIZED_STATUS'
}
function Start-All { throw 'unexpected full start' }
function Stop-All { throw 'unexpected full stop' }
function Start-ControlProcess { throw 'unexpected supervisor launch' }
'''


def run_restart(tmp_path: Path, shell: str, scenario: str):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (tmp_path / ".env").write_text(
        "NOVELAI_PERSISTENT_API_TOKEN=private-env-value\n", encoding="utf-8"
    )
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    source = source.replace("\n$lock = $null", STUBS + "\n$lock = $null", 1)
    source = source.replace(
        "\nexit $exitCode",
        """
[ordered]@{
    events = $script:Events.ToArray(); state = $script:TestState
    original = $script:OriginalState; snapshots = $script:Snapshots.ToArray()
    lock_released = $null -eq $lock
} | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $RepoRoot 'receipt.json') -Encoding UTF8
exit $exitCode""",
        1,
    )
    script = scripts / "generation-studio.ps1"
    script.write_text(source, encoding="utf-8-sig")
    env = dict(os.environ)
    env["TEST_RESTART_SCENARIO"] = scenario
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-Action", "restart-apps"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
        encoding="utf-8", errors="replace", timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    receipt_path = tmp_path / "receipt.json"
    assert receipt_path.exists(), result.stdout + result.stderr
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    assert receipt["lock_released"]
    assert "private-" not in result.stdout + result.stderr
    return result, receipt


def assert_preserved(receipt):
    for key in ("launcher_id", "launcher_mode", "started_at", "control", "ports"):
        assert receipt["state"][key] == receipt["original"][key]
    for name in ("comfy", "caddy", "iib", "postgres"):
        assert receipt["state"]["components"][name] == receipt["original"]["components"][name]


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("scenario", ["success", "legacy-api"])
def test_restart_apps_orders_stop_migrate_start_and_preserves_other_state(tmp_path, shell, scenario):
    result, receipt = run_restart(tmp_path, shell, scenario)
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt["events"] == [
        "stop:worker", "save", "stop:api", "save", "migrate",
        "start:api", "save", "start:worker", "save", "status",
    ]
    assert receipt["snapshots"][0]["components"]["worker"] is None
    assert receipt["snapshots"][0]["components"]["api"]["pid"] == 101
    assert receipt["snapshots"][1]["components"]["api"] is None
    assert receipt["state"]["components"]["api"]["pid"] == 201
    assert receipt["state"]["components"]["worker"]["pid"] == 202
    assert_preserved(receipt)


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("scenario", [
    "missing-state", "missing-api", "missing-worker", "unowned-api", "unowned-worker",
    "string-owned", "wrong-launcher", "wrong-marker", "missing-identity",
    "incomplete-identity", "reused-pid", "dead-worker", "canceled", "spoofed-command", "marker-suffix",
    "spoofed-second-module", "spoofed-code",
])
def test_restart_apps_rejects_unverified_targets_before_any_mutation(tmp_path, shell, scenario):
    result, receipt = run_restart(tmp_path, shell, scenario)
    assert result.returncode == 1
    assert receipt["events"] == ["status"]
    assert receipt["snapshots"] == []


@pytest.mark.parametrize("shell", SHELLS)
def test_restart_apps_updates_owned_direct_before_worker(tmp_path, shell):
    result, receipt = run_restart(tmp_path, shell, "direct-success")
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt["events"] == [
        "stop:worker", "save", "stop:direct_api", "save", "stop:api", "save", "migrate",
        "start:api", "save", "start:direct_api", "save", "start:worker", "save", "status",
    ]
    assert receipt["state"]["components"]["direct_api"]["pid"] == 203
    assert_preserved(receipt)


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("scenario", ["direct-unowned", "direct-spoofed", "direct-reused-pid", "direct-missing-identity"])
def test_restart_apps_refuses_untrusted_direct_before_stopping_anything(tmp_path, shell, scenario):
    result, receipt = run_restart(tmp_path, shell, scenario)
    assert result.returncode == 1
    assert receipt["events"] == ["status"]
    assert receipt["snapshots"] == []


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("scenario", ["direct-stop-api-failure", "direct-migration-failure", "direct-api-start-failure"])
def test_direct_stopped_identity_survives_later_failure(tmp_path, shell, scenario):
    result, receipt = run_restart(tmp_path, shell, scenario)
    assert result.returncode == 1
    direct = receipt["state"]["components"]["direct_api"]
    assert direct["status"] == "stopped"
    assert direct["pid"] == 103 and direct["owned"] is True
    assert "start:direct_api" not in receipt["events"]
    assert_preserved(receipt)


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("scenario,expected_events,api_pid,worker_pid", [
    ("stop-worker-failure", ["stop:worker", "status"], 101, 102),
    ("stop-api-failure", ["stop:worker", "save", "stop:api", "status"], 101, None),
    ("migration-failure", ["stop:worker", "save", "stop:api", "save", "migrate", "status"], None, None),
    ("cancel-after-worker", ["stop:worker", "save", "status"], 101, None),
])
def test_restart_apps_keeps_partial_failure_state_and_does_not_continue(
    tmp_path, shell, scenario, expected_events, api_pid, worker_pid,
):
    result, receipt = run_restart(tmp_path, shell, scenario)
    assert result.returncode == 1
    assert receipt["events"] == expected_events
    for name, expected_pid in (("api", api_pid), ("worker", worker_pid)):
        component = receipt["state"]["components"][name]
        assert (component["pid"] if component else None) == expected_pid
    assert_preserved(receipt)
