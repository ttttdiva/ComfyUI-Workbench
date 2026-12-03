from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "generation-studio.ps1"


def test_api_restart_does_not_gate_on_worker_or_comfy_and_only_restarts_api() -> None:
    source = LAUNCHER.read_text(encoding="utf-8-sig")
    restart = source.split("function Restart-ApiGracefully", 1)[1].split("\nfunction ", 1)[0]
    assert "Assert-WorkerQueueIdle" not in restart
    assert "Assert-ComfyRestartIdle" not in restart
    assert restart.index("Stop-ApiGracefully $config $api") < restart.index("Ensure-Api $config $python $state")
    assert "Ensure-Api $config $python $state" in restart
    assert "Ensure-Worker" not in restart
    assert "Ensure-Comfy" not in restart
    assert "Stop-Component" not in restart


def test_graceful_stop_waits_for_loopback_ack_and_never_forces_the_api() -> None:
    source = LAUNCHER.read_text(encoding="utf-8-sig")
    stop = source.split("function Stop-ApiGracefully", 1)[1].split("function Restart-ApiGracefully", 1)[0]
    assert "/api/v1/internal/launcher/shutdown" in stop
    assert "statusCode -ne 202" in stop
    assert "AddSeconds($TimeoutSeconds)" in stop
    assert "API did not stop gracefully" in stop
    assert "Stop-Process" not in stop
    assert ".Kill(" not in stop


def test_api_child_uses_supervised_graceful_uvicorn_entrypoint() -> None:
    source = LAUNCHER.read_text(encoding="utf-8-sig")
    ensure_api = source.split("function Ensure-Api(", 1)[1].split("\nfunction ", 1)[0]
    assert "apps.api.launcher" in ensure_api
    assert "apps.api.main:app" not in ensure_api
    assert "$State.components.api.marker = 'apps.api.launcher'" in ensure_api


def test_graceful_stop_accepts_only_verified_listener_ancestry() -> None:
    import json
    import os
    import shutil
    import subprocess

    import pytest

    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    source = LAUNCHER.read_text(encoding="utf-8-sig")
    functions = "\n".join(
        "function " + name + source.split("function " + name, 1)[1].split("\nfunction ", 1)[0]
        for name in ("Get-RuntimeProperty", "Test-ProcessIdentity", "Stop-ApiGracefully")
    )
    harness = r'''
$script:processes = @{}
function Add-Process([int]$id, [int]$parent, [string]$created) {
    $script:processes[$id] = [pscustomobject]@{ ProcessId=$id; ParentProcessId=$parent; CreationDate=[datetime]$created; ExecutablePath='test'; CommandLine='' }
}
Add-Process 10 1 '2026-01-01T00:00:00'
Add-Process 11 10 '2026-01-01T00:00:01'
Add-Process 12 11 '2026-01-01T00:00:02'
Add-Process 20 1 '2026-01-01T00:00:01'
$identity = [pscustomobject]@{ pid=10; parent_pid=1; creation_date=[string]$script:processes[10].CreationDate; executable='test'; command_line='' }
$api = [pscustomobject]@{ owned=$true; root_pid=10; root_identity=$identity }
$config = [pscustomobject]@{ api_host='127.0.0.1'; api_port=8000 }
$script:listener = 10
$script:posts = 0
function Get-CimInstance { param($ClassName, $Filter, $Property, $ErrorAction) return $script:processes[[int]($Filter -replace 'ProcessId=', '')] }
function Get-NetTCPConnection { param($State, $LocalPort, $ErrorAction) if ($script:posts -eq 0) { return [pscustomobject]@{ OwningProcess=$script:listener } } }
function Invoke-WebRequest { param($Uri, $Method, $Body, [switch]$UseBasicParsing, $TimeoutSec, $ErrorAction) $script:posts++; if ($env:TEST_LISTENER_SCENARIO -eq 'non202') { return [pscustomobject]@{ StatusCode=404 } }; if ($env:TEST_LISTENER_SCENARIO -ne 'timeout') { $script:processes.Remove(10) }; return [pscustomobject]@{ StatusCode=202 } }
function Test-Listening { return $false }
$scenario = $env:TEST_LISTENER_SCENARIO
switch ($scenario) {
    'child' { $script:listener=11 }
    'descendant' { $script:listener=12 }
    'other' { $script:listener=20 }
    'unknown' { $script:listener=30 }
    'unowned' { $api.owned=$false; $script:listener=11 }
    'reused-root' { $script:processes[10].CreationDate=[datetime]'2026-01-02' }
    'reused-parent' { $script:listener=12; $script:processes[11].CreationDate=[datetime]'2026-01-03' }
    'missing-creation' { $identity.creation_date='' }
    'cycle' { $script:listener=12; $script:processes[11].ParentProcessId=12 }
}
try { Stop-ApiGracefully $config $api 1; $accepted=$true } catch { Write-Host $_.Exception.Message; $accepted=$false }
@{ accepted=$accepted; posts=$script:posts } | ConvertTo-Json -Compress
'''
    for scenario in ("root", "child", "descendant", "other", "unknown", "unowned", "reused-root", "reused-parent", "missing-creation", "cycle", "non202", "timeout"):
        env = dict(os.environ, TEST_LISTENER_SCENARIO=scenario)
        result = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-Command", "-"],
            input=functions + "\n" + harness + "\n", capture_output=True, text=True,
            encoding="utf-8", errors="replace", env=env, timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        assert result.returncode == 0, result.stderr
        receipt = json.loads(result.stdout.strip().splitlines()[-1])
        expected = scenario in ("root", "child", "descendant")
        assert receipt == {"accepted": expected, "posts": int(expected or scenario in ("non202", "timeout"))}, (scenario, result.stdout, result.stderr)


def test_restart_controller_keeps_worker_and_comfy_and_stops_on_failure() -> None:
    import json
    import os
    import shutil
    import subprocess

    import pytest

    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    source = LAUNCHER.read_text(encoding="utf-8-sig")
    restart = "function Restart-ApiGracefully" + source.split("function Restart-ApiGracefully", 1)[1].split("\nfunction ", 1)[0]
    harness = r'''
$script:events = [System.Collections.Generic.List[string]]::new()
$state = [pscustomobject]@{ launcher_id='test'; components=[pscustomobject]@{ api='api'; worker='active-worker'; comfy='active-comfy' } }
function Assert-StartNotCanceled {}
function Get-Config { return [pscustomobject]@{ launcher_id='test' } }
function Load-State { return $state }
function Get-RuntimeProperty($object, $name, $default) { if ($null -eq $object.$name) { return $default }; return $object.$name }
function Get-PythonPath { return 'python' }
function Stop-ApiGracefully { $script:events.Add('api-stop'); if ($env:API_TEST_FAILURE -eq '1') { throw 'shutdown failed' } }
function Ensure-Api { $script:events.Add('api-ensure') }
function Save-State { }
function Write-ControlSurface { }
try { Restart-ApiGracefully } catch { }
@{ events=@($script:events.ToArray()); worker=$state.components.worker; comfy=$state.components.comfy } | ConvertTo-Json -Compress
'''
    for failure in (False, True):
        result = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-Command", "-"],
            input=restart + "\n" + harness, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=15,
            env=dict(os.environ, API_TEST_FAILURE="1" if failure else "0"),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        assert result.returncode == 0, result.stderr
        receipt = json.loads(result.stdout.strip().splitlines()[-1])
        assert receipt == {"events": ["api-stop"] + ([] if failure else ["api-ensure"]),
                           "worker": "active-worker", "comfy": "active-comfy"}


def test_resume_api_refuses_untrusted_or_live_state() -> None:
    import json
    import os
    import shutil
    import subprocess
    import pytest

    shell = shutil.which('pwsh') or shutil.which('powershell')
    if not shell:
        pytest.skip('PowerShell unavailable')
    source = LAUNCHER.read_text(encoding='utf-8-sig')
    function = 'function Resume-Api' + source.split('function Resume-Api', 1)[1].split('\nfunction ', 1)[0]
    harness = r'''
$scenario = $env:RESUME_SCENARIO
$api = [pscustomobject]@{ owned=$true; root_pid=10; marker='apps.api.launcher'; root_identity=[pscustomobject]@{pid=10; creation_date='test'} }
$state = [pscustomobject]@{ launcher_id='owner'; launcher_mode='starting'; components=[pscustomobject]@{api=$api; worker='untouched'} }
function Assert-StartNotCanceled {}
function Get-Config { [pscustomobject]@{launcher_id='owner'; api_port=8000} }
function Load-State { $state }
function Get-RuntimeProperty($o, $n, $d) { if ($null -eq $o -or $null -eq $o.$n) { return $d }; return $o.$n }
function Get-CimInstance { param($ClassName,$Filter,$ErrorAction) if ($scenario -eq 'pid') { return 'occupied' } }
function Get-NetTCPConnection { param($State,$LocalPort,$ErrorAction) if ($scenario -eq 'port') { return 'occupied' } }
function Get-PythonPath { 'python' }
function Ensure-Api { $script:called++ }
function Save-State {}
function Write-ControlSurface {}
$script:called=0
switch ($scenario) { 'owner' {$state.launcher_id='other'} 'mode' {$state.launcher_mode='backup-db'} 'unowned' {$api.owned=$false} 'marker' {$api.marker='foreign'} }
try { Resume-Api } catch {}
@{called=$script:called; worker=$state.components.worker} | ConvertTo-Json -Compress
'''
    for scenario in ('ok', 'owner', 'mode', 'unowned', 'marker', 'pid', 'port'):
        result = subprocess.run([shell, '-NoProfile', '-NonInteractive', '-Command', '-'], input=function+'\n'+harness, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=15, env=dict(os.environ, RESUME_SCENARIO=scenario), creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip().splitlines()[-1]) == {'called': int(scenario == 'ok'), 'worker': 'untouched'}
