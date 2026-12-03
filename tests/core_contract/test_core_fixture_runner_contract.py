"""専用Core contract runnerのfail-closed境界を検証する。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "scripts" / "run-core-contract-pg.py"


def _runner_module():
    spec = importlib.util.spec_from_file_location("core_contract_pg_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_runner_child_environment_clears_database_and_pytest_overrides(monkeypatch) -> None:
    runner = _runner_module()
    monkeypatch.setenv("GENERATION_STUDIO_DATABASE_URL", "postgresql+asyncpg://prod.invalid/runtime")
    monkeypatch.setenv("GENERATION_STUDIO_TEST_DATABASE_URL", "postgresql+asyncpg://prod.invalid/test")
    monkeypatch.setenv("PGHOST", "prod.invalid")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--maxfail=1")
    monkeypatch.setenv("PYTEST_PLUGINS", "external_plugin")
    child = runner._clean_child_environment({"GENERATION_STUDIO_TEST_DATABASE_URL": "postgresql+asyncpg://postgres@127.0.0.1:63510/core_contract_fixture"})
    assert child["GENERATION_STUDIO_TEST_DATABASE_URL"].endswith("/core_contract_fixture")
    assert "GENERATION_STUDIO_DATABASE_URL" not in child
    assert "PGHOST" not in child
    assert "PYTEST_ADDOPTS" not in child
    assert "PYTEST_PLUGINS" not in child
    assert child["PYTHONPATH"] == str(REPO_ROOT / "packages")


def test_runner_sanitizer_preserves_bytes_literals_and_redacts_urls() -> None:
    runner = _runner_module()
    raw = r'b"\x00\xff" postgres://alice:secret@127.0.0.1:63510/db'
    safe = runner._sanitize(raw)
    assert r'b"\x00\xff"' in safe
    assert "<database-url>" in safe
    assert "secret" not in safe


def test_runner_junit_summary_exposes_only_case_metadata(tmp_path: Path) -> None:
    runner = _runner_module()
    junit = tmp_path / "results.xml"
    junit.write_text(
        '<testsuite tests="2" skipped="1"><testcase classname="core" name="pass" time="0.1" />'
        '<testcase classname="core" name="skip" time="0.2"><skipped /></testcase></testsuite>',
        encoding="utf-8",
    )
    assert runner._junit_summary(junit) == (2, 1)
    assert runner._junit_case_summary(junit) == [
        {"classname": "core", "name": "pass", "time": "0.1", "status": "passed"},
        {"classname": "core", "name": "skip", "time": "0.2", "status": "skipped"},
    ]


def test_generation_studio_check_uses_disposable_runner_without_runtime_fallback() -> None:
    script = (REPO_ROOT / "scripts" / "check-generation-studio.ps1").read_text(encoding="utf-8")
    assert "Get-ConfiguredStudioDatabaseUrl" not in script
    assert "$testDatabaseUrl" not in script
    assert "run-core-contract-pg.py" in script
    assert "$coreArtifactDir = Join-Path $artifactRoot" in script
    assert "migrationMatch" in script
