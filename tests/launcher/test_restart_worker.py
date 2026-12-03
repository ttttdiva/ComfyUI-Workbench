from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("blocked", ["none", "active", "identity", "owner"])
def test_restart_worker_checks_queue_and_ownership_and_leaves_other_services(
    tmp_path: Path, blocked: str,
) -> None:
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    start = source.index("function Restart-Worker")
    end = source.index("\nfunction ", start + 1)
    fixture = f"""
$ErrorActionPreference = 'Stop'
$script:calls = [System.Collections.Generic.List[string]]::new()
$script:state = [pscustomobject]@{{ launcher_id = 'owned'; components = [pscustomobject]@{{
    worker = [pscustomobject]@{{ owned = ${str(blocked != 'owner').lower()}; pid = 100;
        marker = 'apps.worker.main'; root_identity = [pscustomobject]@{{ pid = 100;
        creation_date = 'fixed'; executable = 'python.exe'; command_line = 'apps.worker.main' }} }};
    api = 'unchanged-api'; postgres = 'unchanged-pg'; comfy = 'unchanged-comfy'
}} }}
function Assert-StartNotCanceled {{}}
function Get-Config {{ return [pscustomobject]@{{ launcher_id = 'owned' }} }}
function Load-State {{ return $script:state }}
function Get-RuntimeProperty($value, $name, $fallback) {{
    if ($null -eq $value -or $null -eq $value.PSObject.Properties[$name]) {{ return $fallback }}
    return $value.$name
}}
function Get-ManagedProcess($worker) {{
    if ('{blocked}' -eq 'identity') {{ return $null }}
    return 'owned-process'
}}
function Get-PythonPath {{ return 'python.exe' }}
function Assert-WorkerQueueIdle($config, $python) {{
    $script:calls.Add('queue-probe')
    if ('{blocked}' -eq 'active') {{ throw 'active Run' }}
}}
function Stop-Component($name, $component) {{ $script:calls.Add("stop:$name") }}
function Set-RuntimeProperty($value, $name, $replacement) {{ $value.$name = $replacement }}
function Save-State($state) {{}}
function Ensure-Worker($config, $python, $state) {{
    $script:calls.Add('start:worker'); $state.components.worker = 'restarted'
}}
function Write-ControlSurface($config, $state) {{}}
{source[start:end]}
$success = $true
try {{ Restart-Worker }} catch {{ $success = $false }}
@{{ success = $success; calls = @($script:calls.ToArray());
    api = $script:state.components.api; postgres = $script:state.components.postgres;
    comfy = $script:state.components.comfy }} | ConvertTo-Json -Compress
"""
    script = tmp_path / "restart-worker.ps1"
    script.write_text(fixture, encoding="utf-8-sig")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script)],
        capture_output=True, timeout=30, check=True,
    )
    output = json.loads(result.stdout.decode("utf-8-sig"))
    assert output["success"] is (blocked == "none")
    assert output["calls"] == {
        "none": ["queue-probe", "stop:worker", "start:worker"],
        "active": ["queue-probe"], "identity": [], "owner": [],
    }[blocked]
    assert output["api"] == "unchanged-api"
    assert output["postgres"] == "unchanged-pg"
    assert output["comfy"] == "unchanged-comfy"


@pytest.mark.parametrize(
    ("authorized", "stop_fails", "config_failure"),
    [
        (True, False, "none"),
        (True, False, "protect"),
        (True, False, "write"),
        (True, True, "none"),
        (False, False, "none"),
    ],
)
def test_restart_worker_target_requires_existing_worker_membership_before_save(
    tmp_path: Path, authorized: bool, stop_fails: bool, config_failure: str,
) -> None:
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    start = source.index("function Restart-Worker")
    end = source.index("\nfunction ", start + 1)
    fixture = f"""
$ErrorActionPreference = 'Stop'
$script:calls = [System.Collections.Generic.List[string]]::new()
$script:savedProject = ''
$script:savedStateWorker = 'unset'
$script:state = [pscustomobject]@{{ launcher_id = 'owned'; components = [pscustomobject]@{{
    worker = [pscustomobject]@{{ owned = $true; pid = 100;
        marker = 'apps.worker.main'; root_identity = [pscustomobject]@{{ pid = 100;
        creation_date = 'fixed'; executable = 'python.exe'; command_line = 'apps.worker.main' }} }}
}} }}
$script:config = [pscustomobject]@{{ launcher_id = 'owned'; worker_project_id = 'prj_default_project'; worker_principal_id = 'prn_worker_service'; worker_workspace_id = 'wsp_worker_workspace' }}
function Assert-StartNotCanceled {{}}
function Get-Config {{ return $script:config }}
function Load-State {{ return $script:state }}
function Get-RuntimeProperty($value, $name, $fallback) {{
    if ($null -eq $value -or $null -eq $value.PSObject.Properties[$name]) {{ return $fallback }}
    return $value.$name
}}
function Get-ManagedProcess($worker) {{ return 'owned-process' }}
function Get-PythonPath {{ return 'python.exe' }}
function Assert-WorkerProjectMembership($config, $target, $python) {{
    $script:calls.Add("membership:$target")
    if ('{str(authorized).lower()}' -ne 'true') {{ throw 'worker target project is not an existing worker membership' }}
}}
function Assert-WorkerQueueIdle($config, $python) {{ $script:calls.Add('queue-probe') }}
function Protect-LocalFile($path) {{
    if ('{config_failure}' -eq 'protect') {{ throw 'protect failed' }}
}}
function Write-JsonAtomic($path, $value) {{
    if ('{config_failure}' -eq 'write') {{ throw 'write failed' }}
    $script:savedProject = [string]$value.worker_project_id
    $script:calls.Add('save')
}}
function Stop-Component($name, $component) {{
    $script:calls.Add("stop:$name")
    if ('{str(stop_fails).lower()}' -eq 'true') {{ throw 'stop failed' }}
}}
function Set-RuntimeProperty($value, $name, $replacement) {{ $value.$name = $replacement }}
function Save-State($state) {{
    $script:savedStateWorker = if ($null -eq $state.components.worker) {{ 'null' }} else {{ 'owned' }}
    $script:calls.Add("state-save:$($script:savedStateWorker)")
}}
function Ensure-Worker($config, $python, $state) {{
    $script:calls.Add("start:worker:$($config.worker_project_id)")
    $state.components.worker = 'restarted'
}}
function Write-ControlSurface($config, $state) {{}}
{source[start:end]}
$success = $true
try {{ Restart-Worker 'prj_target_project_0001' }} catch {{ $success = $false }}
@{{ success = $success; calls = @($script:calls.ToArray()); saved = $script:savedProject; current = [string]$script:config.worker_project_id; stateWorker = $script:savedStateWorker }} | ConvertTo-Json -Compress
"""
    script = tmp_path / "restart-worker-target.ps1"
    script.write_text(fixture, encoding="utf-8-sig")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script)],
        capture_output=True, timeout=30, check=True,
    )
    output = json.loads(result.stdout.decode("utf-8-sig"))
    if authorized and not stop_fails and config_failure == "none":
        assert output == {
            "success": True,
            "calls": [
                "membership:prj_target_project_0001",
                "queue-probe",
                "stop:worker",
                "state-save:null",
                "save",
                "start:worker:prj_target_project_0001",
                "state-save:owned",
            ],
            "saved": "prj_target_project_0001",
            "current": "prj_target_project_0001",
            "stateWorker": "owned",
        }
    elif authorized and not stop_fails and config_failure in {"protect", "write"}:
        expected_calls = [
            "membership:prj_target_project_0001",
            "queue-probe",
            "stop:worker",
            "state-save:null",
        ]
        assert output == {
            "success": False,
            "calls": expected_calls,
            "saved": "",
            "current": "prj_default_project",
            "stateWorker": "null",
        }
    elif authorized and stop_fails:
        assert output == {
            "success": False,
            "calls": [
                "membership:prj_target_project_0001",
                "queue-probe",
                "stop:worker",
            ],
            "saved": "",
            "current": "prj_default_project",
            "stateWorker": "unset",
        }
    elif authorized:
        assert output == {
            "success": False,
            "calls": [
                "membership:prj_target_project_0001",
                "queue-probe",
                "stop:worker",
                "state-save:null",
            ],
            "saved": "",
            "current": "prj_default_project",
            "stateWorker": "null",
        }
    else:
        assert output == {
            "success": False,
            "calls": ["membership:prj_target_project_0001"],
            "saved": "",
            "current": "prj_default_project",
            "stateWorker": "unset",
        }
