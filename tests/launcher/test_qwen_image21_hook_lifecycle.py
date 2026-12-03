"""Qwen hook の固定値と分離した事前検証の合成 fixture。"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts" / "qwen-image21-comfy-hook.ps1"
LAUNCHER = ROOT / "scripts" / "generation-studio.ps1"


def test_production_pins_are_fixed() -> None:
    source = HELPER.read_text(encoding="utf-8")
    assert "DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0" in source
    assert "E3FD1D124FAFE6D853330C71040B2DC997CD891F874ECB00E13259A59FFCAD35" in source
    assert "73_official_alias_attestation/alias_support/h3_turbo_attestation.py" in source


def test_synthetic_preflight(tmp_path: Path) -> None:
    shell = shutil.which("pwsh") if os.name == "nt" else None
    if shell is None:
        pytest.skip("Windows と PowerShell 7 が必要です")
    fixture = Path(__file__).with_name("qwen_image21_hook") / "lifecycle.ps1"
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(fixture), str(HELPER), str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 6


def _run_fixture(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    shell = shutil.which("pwsh") if os.name == "nt" else None
    if shell is None:
        pytest.skip("Windows と PowerShell 7 が必要です")
    fixture = Path(__file__).with_name("qwen_image21_hook") / "lifecycle.ps1"
    return subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(fixture), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=30,
        check=False,
    )


def test_qwen_hook_extended_fixture(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "Extended")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 10


def test_qwen_marker_startup_block(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "MarkerBlock", str(LAUNCHER))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 5


def _function_body(source: str, name: str) -> str:
    start = source.index(f"function {name}")
    end = source.index("\n}", start)
    return source[start : end + 2]


def test_qwen_restart_wiring() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    body = _function_body(source, "Restart-Comfy")
    calls = [
        "Import-QwenHookHelper",
        "New-QwenHookProductionPlan",
        "Begin-QwenHookUpdate",
        "Save-QwenHookMaintenanceRecord",
        "Install-QwenHookAfterStop",
        "Ensure-Comfy $config $state $null $qwenPlan",
        "Wait-H3ComfyHealth",
        "Assert-QwenAttestationRoutes",
        "Complete-QwenHookUpdate",
    ]
    positions = [body.index(call) for call in calls]
    assert positions == sorted(positions)


def test_qwen_hook_noop_wiring() -> None:
    # 両 target 新 hash の更新再実行は throw ではなく、停止・コピー・再起動なしの
    # 正常 no-op で早期 return する。未知・混在・marker 残存は勝手に解消しない。
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "更新は不要です" not in source
    body = _function_body(source, "Restart-Comfy")
    noop = body.index("if ($qwenPlanState -eq 'NoOp')")
    begin = body.index("Begin-QwenHookUpdate")
    stop = body.index("Stop-Component")
    assert noop < begin < stop
    assert "return" in body[noop : begin]


def test_qwen_hook_real_import_wiring() -> None:
    # Import-QwenHookHelper は dot-source 後に script scope へ昇格させる。
    # fixture は空 stub を置かず、実 import 経路を通す。
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "Function:script:" in _function_body(source, "Import-QwenHookHelper")
    fixture = Path(__file__).with_name("qwen_image21_hook") / "lifecycle.ps1"
    fixture_source = fixture.read_text(encoding="utf-8")
    assert "function Import-QwenHookHelper { }" not in fixture_source
    assert "Import-QwenHookHelper" in fixture_source
    helper = HELPER.read_text(encoding="utf-8")
    assert "Assert-QwenHookNoReparseAncestor" in helper
    assert "Get-QwenHookRecoveryCompletionState" in helper


def test_qwen_hook_boundary_record_wiring() -> None:
    # state の comfy が null の場合、境界は停止前に保存した maintenance 記録を
    # fresh に読み直して所有を再検証する。live 経路の条件は変えない。
    source = LAUNCHER.read_text(encoding="utf-8")
    body = _function_body(source, "Assert-QwenHookOldRecoveryBoundary")
    assert "Get-QwenHookMaintenanceRecord $Plan" in body
    assert body.index("if ($null -ne $c)") < body.index("Get-QwenHookMaintenanceRecord $Plan")


def test_qwen_hook_maintenance_record_fixture(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "MaintenanceRecord", str(LAUNCHER))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 18


def test_qwen_hook_noop_fixture(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "NoOpStop", str(LAUNCHER))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 8


def test_qwen_hook_reparse_fixture(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "ReparseBlock")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 4


def test_qwen_hook_recovery_complete_fixture(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "RecoveryComplete")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 6


def test_qwen_hook_strict_default_import_fixture(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "StrictDefaultImport", str(LAUNCHER))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 1


def test_qwen_hook_recovery_main_path_fixture(tmp_path: Path) -> None:
    result = _run_fixture(tmp_path, str(HELPER), str(tmp_path), "RecoveryMainPath", str(LAUNCHER))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS ") == 10


def test_qwen_marker_guard_wiring() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "Assert-QwenHookStartAllowed" in _function_body(source, "Start-All")
    assert "Assert-QwenHookStartAllowed" in _function_body(source, "Ensure-Comfy")
    assert "UpdateQwenImage21Hook" in source
    assert "QwenImage21MaintenanceConfirmed" in source
    assert "recover-comfy-qwen-image21-old" in source


def test_qwen_recovery_wiring() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    body = _function_body(source, "Recover-ComfyQwenImage21Old")
    calls = [
        "New-QwenHookRecoveryPlan",
        "Assert-QwenHookOldRecoveryBoundary",
        "Install-QwenHookOldAfterStop",
        "Assert-QwenHookOldRecoveryComplete",
        "Ensure-Comfy $config $state $null $plan",
        "Wait-H3ComfyHealth",
        "Assert-QwenHookOldRecoveryComplete",
        "Clear-QwenHookMaintenance $plan",
    ]
    # 同じ呼び出しが2か所あるため、順に走査して位置が単調に進むことを確認する。
    pos = -1
    for call in calls:
        nxt = body.index(call, pos + 1)
        assert nxt > pos
        pos = nxt


def test_qwen_recovery_old_pid_from_record() -> None:
    # state.comfy が null の場合、旧 PID は maintenance 記録から取得する。
    # 保存されていない直接アクセスは StrictMode 下で停止する。
    source = LAUNCHER.read_text(encoding="utf-8")
    body = _function_body(source, "Recover-ComfyQwenImage21Old")
    assert "$state.components.comfy.root_pid" not in body
    assert "Get-QwenHookMaintenanceRecord $plan" in body


def test_qwen_hook_import_strict_wiring() -> None:
    # Import-QwenHookHelper は未定義の script 変数を直接読まない。
    # StrictMode -Version Latest 下の初回 import が停止しないこと。
    source = LAUNCHER.read_text(encoding="utf-8")
    body = _function_body(source, "Import-QwenHookHelper")
    assert "$script:QwenHookHelperPath" not in body
    assert "Get-Variable" in body


def test_qwen_hook_fixture_only_synthetic_layout() -> None:
    # 製品 helper の layout は固定pinのみ。合成hashの読取は helper にない。
    # 合成計画は fixture 側の builder seam だけが用意する。
    helper = HELPER.read_text(encoding="utf-8")
    assert "QwenHookSyntheticLayoutHashes" not in helper
    fixture = Path(__file__).with_name("qwen_image21_hook") / "lifecycle.ps1"
    fixture_source = fixture.read_text(encoding="utf-8")
    assert "QwenHookRealFixedLayout" in fixture_source
    assert "'Assert-H3AliasSafePath'" in fixture_source
