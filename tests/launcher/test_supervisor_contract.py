from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_start_spawns_independent_visible_control_without_waiting() -> None:
    launcher = read("scripts/generation-studio.ps1")
    assert "[switch]$NonInteractive" in launcher
    assert "[switch]$StartupFailed" in launcher
    assert "supervise" in launcher
    assert "Start-ControlProcess" in launcher
    assert "Start-Supervisor" in launcher
    control = launcher.split("function Start-ControlProcess", 1)[1].split("function Load-State", 1)[0]
    assert "Start-Process -FilePath $shell" in control
    assert "-WindowStyle Normal" in control
    assert "-PassThru" in control
    assert "-RedirectStandardOutput" not in control
    assert "-RedirectStandardError" not in control
    assert "-NoNewWindow" not in control
    # The parent invokes Start-ControlProcess, never the Read-Host loop.  The
    # only Start-Supervisor calls are the explicit supervise child action.
    start_main = launcher.split("$lock = $null", 1)[1]
    assert "Start-ControlProcess $startResult.config $startResult.state" in start_main
    assert "$null = Start-ControlProcess $startResult.config $startResult.state" in start_main
    assert "Start-Supervisor $startResult.config" not in start_main
    supervisor = launcher.split("function Start-Supervisor", 1)[1].split("function Acquire-Lock", 1)[0]
    assert "if ($NonInteractive)" in supervisor
    assert "if ([Console]::IsInputRedirected)" in supervisor
    assert "Read-Host" in supervisor


def test_control_action_never_starts_services_or_recurses() -> None:
    launcher = read("scripts/generation-studio.ps1")
    action = launcher.split("if ($Action -eq 'supervise')", 1)[1].split(
        "} elseif ($Action -eq 'setup')", 1
    )[0]
    assert "Start-All" not in action
    assert "Start-Supervisor $supervisorConfig $supervisorState" in action
    assert "Start-VisibleSupervisorConsole" not in launcher
    assert "SupervisorChild" not in launcher


def test_failed_interactive_start_spawns_control_and_noninteractive_is_snapshot_only() -> None:
    launcher = read("scripts/generation-studio.ps1")
    failure = launcher.split("if (-not $NonInteractive -and -not $controlLaunchAttempted", 1)[1].split(
        "} elseif ($Action -eq 'stop')", 1
    )[0]
    assert "if (-not $NonInteractive -and -not $controlLaunchAttempted" in launcher
    assert "Start-ControlProcess $failureConfig $failureState -StartupFailure" in failure
    bounded = launcher.split("if ($Action -eq 'start' -and $exitCode -ne 0 -and $NonInteractive)", 1)[1].split(
        "} elseif ($Action -eq 'stop' -and $exitCode -ne 0)", 1
    )[0]
    assert "Write-ControlSurface $failureConfig $failureState 'startup failed'" in bounded
    assert "Start-Supervisor" not in bounded
    success = launcher.split("$controlLaunchAttempted = $true", 1)[1].split("} catch {", 1)[0]
    assert "if ($NonInteractive)" in success
    assert "Write-ControlSurface $startResult.config (Load-State)" in success


def test_runtime_state_records_mode_and_secret_free_control_identity_tree() -> None:
    launcher = read("scripts/generation-studio.ps1")
    state = launcher.split("function New-State", 1)[1].split("function Get-ControlProcess", 1)[0]
    assert "launcher_mode = 'starting'" in state
    assert "control = $null" in state
    control = launcher.split("$control = [ordered]@{", 1)[1].split("Set-RuntimeProperty $State 'control'", 1)[0]
    for field in ("pid", "root_pid", "root_identity", "tree_identities", "owned", "mode", "marker", "executable"):
        assert field in control
    assert "token" not in control.lower()
    assert "secret" not in control.lower()


def test_double_run_reuses_live_control_and_stale_record_only_regenerates_control() -> None:
    launcher = read("scripts/generation-studio.ps1")
    start = launcher.split("function Start-ControlProcess", 1)[1].split("function Load-State", 1)[0]
    assert "Get-ControlProcess $existing" in start
    assert "return $existing" in start
    assert "Set-RuntimeProperty $State 'control' $null" in start
    assert "Only the control child is" in start


def test_stop_validates_control_tree_and_does_not_stop_itself() -> None:
    launcher = read("scripts/generation-studio.ps1")
    stop = launcher.split("function Stop-ControlProcess", 1)[1].split("function Start-ControlProcess", 1)[0]
    assert "Test-ProcessIdentityAfterReparent" in stop
    assert "Stop-OwnedProcessTree" in stop
    assert "Get-RuntimeProperty $identity 'executable'" in stop
    assert "owned control process executable identity changed before stop" in stop
    stop_all = launcher.split("function Stop-All", 1)[1].split("function Start-All", 1)[0]
    assert "$Action -eq 'supervise'" in stop_all
    assert "-not $isControlSelf" in stop_all
    assert "Stop-ControlProcess $control" in stop_all


def test_read_host_exception_is_not_silently_converted_to_quit() -> None:
    launcher = read("scripts/generation-studio.ps1")
    supervisor = launcher.split("function Start-Supervisor", 1)[1].split("function Acquire-Lock", 1)[0]
    assert "$command = Read-Host" in supervisor
    assert "$command = 'q'" not in supervisor.lower()
    read_host_line = supervisor.index("$command = Read-Host")
    assert "catch" not in supervisor[read_host_line : read_host_line + 180].lower()


def test_control_surface_is_sanitized_and_covers_owned_components() -> None:
    launcher = read("scripts/generation-studio.ps1")
    surface = launcher.split("function Write-ControlSurface", 1)[1].split("function Invoke-SupervisorStop", 1)[0]
    for field in ("Public URL", "Log directory", "postgres", "api", "worker", "caddy", "comfy", "8188 TCP listener", "stop.bat"):
        assert field in surface
    for status in ("owned", "external", "unavailable", "starting", "running", "failed"):
        assert status in launcher
    assert "runtime/generation-studio/logs (Workbench-relative)" in surface
    # The control output must use a stable relative log label, not the raw
    # runtime path (which may include a user name or other machine details).
    assert 'Write-Output "Log directory: $LogRoot' not in surface
    assert "ConvertTo-Json" not in surface


def test_comfy_failure_visibility_does_not_reintroduce_readiness_gate() -> None:
    launcher = read("scripts/generation-studio.ps1")
    comfy = launcher.split("function Ensure-Comfy", 1)[1].split("function Test-IibConfiguredEnabled", 1)[0]
    assert "status = 'external'" in comfy
    assert "status = 'unavailable'" in comfy
    assert "status = 'failed'" in comfy
    assert "status = 'starting'" in comfy
    assert "8188 TCP listener is not a Studio startup gate" in launcher
    assert "ComfyUI TCP listener is listening on 8188" in launcher
    assert "8188 TCP listener=$probeLabel" in launcher
    assert "Wait-Listening" not in comfy
    assert "Invoke-WebRequest" not in comfy
    assert "ownership could not be validated" in comfy
    assert "Stop-ProcessTreeForCancellation ([int]$started.Id) $identity" in comfy
    assert "ownership_observed = $false" in comfy


def test_run_wrapper_allowlists_switches_instead_of_splicing_arbitrary_args() -> None:
    run = read("run.bat")
    assert "-NonInteractive" in run
    assert "-NoBrowser" in run
    assert "%*" not in run
    assert "Unsupported run.bat option" in run


def test_normal_run_is_thin_and_noninteractive_stays_bounded() -> None:
    run = read("run.bat")
    assert "-Action start" in run
    assert "-NonInteractive" in run
    # The PowerShell parent now launches the independent visible control
    # process.  run.bat itself must not allocate or wait on a supervisor.
    assert 'start "Generation Studio Supervisor"' not in run
    assert "start /wait" not in run.lower()
    assert "start /b" not in run.lower()


def test_stop_wrapper_rejects_arguments_and_cannot_override_action() -> None:
    stop = read("stop.bat")
    assert "-Action stop" in stop
    assert "%*" not in stop
    assert "Unsupported stop.bat option" in stop


def test_launcher_never_uses_taskkill_or_port_name_kill() -> None:
    launcher = read("scripts/generation-studio.ps1").lower()
    assert "taskkill" not in launcher
    assert "get-nettcpconnection" in launcher
    assert "test-processidentity" in launcher
    assert "stop-ownedprocesstree" in launcher


def test_postgres_external_listener_is_not_mutated_without_owned_identity() -> None:
    launcher = read("scripts/generation-studio.ps1")
    ensure = launcher.split("function Ensure-Postgres", 1)[1].split("function Invoke-Migrations", 1)[0]
    assert "proving launcher ownership before any database mutation" in ensure
    assert ensure.index("proving launcher ownership") < ensure.index("Ensure-DatabaseObjects")
    assert "unowned PostgreSQL listener" in ensure
    assert "root_identity" in ensure and "port = $port" in ensure
    stop = launcher.split("function Stop-Component", 1)[1].split("function Stop-All", 1)[0]
    assert "Test-ProcessIdentity $postmaster $expected" in stop
    assert "Get-ProcessIdentity $process" not in stop
    managed = launcher.split("function Get-ManagedProcess", 1)[1].split("function Get-DescendantProcessIds", 1)[0]
    assert "Component.root_identity" in managed and "Test-ProcessIdentity $process" in managed
