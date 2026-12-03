#!/usr/bin/env python3
"""専用使い捨てPostgreSQLでCore契約を実行するrunner。

このrunnerは ``GENERATION_STUDIO_DATABASE_URL`` や既存のPG環境設定を解決先
として使わない。repo配下の一時clusterを作り、migrationとfixture投入を行った
後にpytestを実行する。終了時は自分が作ったclusterだけを停止・削除し、生成
したsanitizedログとreceiptは呼び出し側が指定したartifactへ残す。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = REPO_ROOT / ".runtime" / "validation" / "core-contract"
DATABASE_NAME = "core_contract_fixture"
DATABASE_USER = "postgres"
PG_PORT_MIN = 63510
PG_PORT_MAX = 63590


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    output: str
    timed_out: bool = False


def _hidden_process_kwargs(*, capture_output: bool = True) -> dict[str, Any]:
    """Windowsの補助processに可視consoleを作らせない。"""

    kwargs: dict[str, Any] = {"text": True, "encoding": "utf-8", "errors": "replace"}
    if capture_output:
        kwargs["capture_output"] = True
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        startup_info = subprocess.STARTUPINFO()
        startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup_info.wShowWindow = subprocess.SW_HIDE
        kwargs["startupinfo"] = startup_info
    return kwargs


def _sanitize(value: str, *, scratch: Path | None = None) -> str:
    """receipt/logへ保存してよい形へパスとcredential風文字列を落とす。"""

    result = value.replace(str(REPO_ROOT), "<repo>")
    result = result.replace(str(REPO_ROOT).replace("\\", "/"), "<repo>")
    if scratch is not None:
        result = result.replace(str(scratch), "<fixture-scratch>")
        result = result.replace(str(scratch).replace("\\", "/"), "<fixture-scratch>")
    result = re.sub(
        r"(?i)postgres(?:ql)?(?:\+\w+)?://[^\s\"']+",
        "<database-url>",
        result,
    )
    result = re.sub(
        r"(?i)(password|passwd|token|secret|api[_-]?key)\s*[=:]\s*([^\s,;]+)",
        r"\1=<redacted>",
        result,
    )
    # Python bytes literalsやSQL/stack traceの内容を壊さないため、全体の
    # backslash置換は行わない。絶対pathは上記のnative/posix置換とregexで
    # redaction済みになる。
    return result


def _run_command(
    command: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    output_file: Path | None = None,
) -> CommandResult:
    """非対話processを実行し、stdout/stderrを結合して返す。"""

    try:
        if output_file is None:
            completed = subprocess.run(
                list(command),
                cwd=str(cwd),
                env=env,
                timeout=timeout,
                check=False,
                **_hidden_process_kwargs(),
            )
            output = f"{completed.stdout or ''}{completed.stderr or ''}"
        else:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            # pg_ctl/initdbが起動するpostgres childへPIPE handleを継承させると、
            # 親process終了後もsubprocess.runがEOF待ちになる。専用fileへredirect
            # し、runnerはpg_ctl自身のexitだけを待つ。
            with output_file.open("w", encoding="utf-8", newline="\n") as stream:
                completed = subprocess.run(
                    list(command),
                    cwd=str(cwd),
                    env=env,
                    timeout=timeout,
                    check=False,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    **_hidden_process_kwargs(capture_output=False),
                )
            output = output_file.read_text(encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        timeout_output = f"timeout after {timeout}s\n{stdout}{stderr}"
        if output_file is not None and output_file.exists():
            timeout_output = output_file.read_text(encoding="utf-8", errors="replace") + timeout_output
        return CommandResult(124, timeout_output, timed_out=True)
    return CommandResult(completed.returncode, output)


def _write_text(path: Path, value: str, *, scratch: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_sanitize(value, scratch=scratch), encoding="utf-8", newline="\n")


def _repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return "<outside-repo>"


def _resolve_artifact_dir(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    try:
        path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError("artifact-dirはrepo配下で指定してください") from exc
    path.mkdir(parents=True, exist_ok=True)
    return path


def _new_artifact_dir(raw: str) -> Path:
    """各invocationを別subdirへ保存し、過去の失敗証跡を上書きしない。"""

    root = _resolve_artifact_dir(raw)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"core-{stamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _clean_child_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    """既存DB/credential設定を子processへ渡さず、fixtureだけを注入する。"""

    environment = dict(os.environ)
    blocked_prefixes = ("GENERATION_STUDIO_", "PG")
    blocked_names = {
        "DATABASE_URL",
        "POSTGRES_DSN",
        # 呼び出し元のpytest plugin/optionを持ち込むと、core suiteの選択
        # とskip判定が環境依存になる。
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    }
    for name in list(environment):
        if name.startswith(blocked_prefixes) or name.startswith("PYTEST_") or name in blocked_names:
            environment.pop(name, None)
    package_path = str(REPO_ROOT / "packages")
    # source checkoutのpackagesだけを使い、別workspaceのPYTHONPATHを継承しない。
    environment["PYTHONPATH"] = package_path
    if extra:
        environment.update(extra)
    return environment


def _find_binary(name: str) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    candidates = [
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "PostgreSQL" / "16" / "bin" / f"{name}.exe",
        Path("C:/Program Files/PostgreSQL/16/bin") / f"{name}.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _find_port() -> int:
    """既知のservice portを避けてloopbackの空きportを確保する。"""

    for port in range(PG_PORT_MIN, PG_PORT_MAX + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _git_value(arguments: Sequence[str]) -> str:
    result = _run_command(
        ["git", *arguments],
        cwd=REPO_ROOT,
        env=_clean_child_environment(),
        timeout=30,
    )
    return result.output.strip() if result.exit_code == 0 else ""


def _status_snapshot() -> tuple[str, bool, int]:
    head = _git_value(["rev-parse", "HEAD"])
    status = _git_value(["status", "--porcelain", "--untracked-files=all"])
    lines = [line for line in status.splitlines() if line.strip()]
    return head, bool(lines), len(lines)


def _source_hashes() -> dict[str, str]:
    """実行条件を再現できるよう、core runnerの重要source hashを記録する。"""

    paths = (
        "scripts/run-core-contract-pg.py",
        "scripts/check-generation-studio.ps1",
        "tests/core_contract/pg_fixture.py",
        "tests/core_contract/test_core_image_binding_contract.py",
    )
    hashes: dict[str, str] = {}
    for relative in paths:
        path = REPO_ROOT / relative
        if not path.is_file():
            hashes[relative] = ""
            continue
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _port_is_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def _cluster_is_running(pg_ctl: Path | None, data_dir: Path) -> bool:
    """自分のdata directoryに紐づくpostmasterだけを検査する。"""

    if pg_ctl is None or not data_dir.is_dir():
        return False
    result = _run_command(
        [str(pg_ctl), "-D", str(data_dir), "status"],
        cwd=REPO_ROOT,
        env=_clean_child_environment(),
        timeout=30,
        output_file=data_dir.parent / "pgctl-status-process.log",
    )
    return result.exit_code == 0


def _cluster_is_stopped(data_dir: Path, port: int) -> bool:
    """stop後のPIDファイル消失とloopback port閉鎖を両方確認する。"""

    return not (data_dir / "postmaster.pid").exists() and not _port_is_open(port)


def _read_postgres_version(postgres: Path) -> tuple[str, CommandResult]:
    result = _run_command(
        [str(postgres), "--version"],
        cwd=REPO_ROOT,
        env=_clean_child_environment(),
        timeout=30,
    )
    return result.output.strip(), result


def _junit_summary(path: Path) -> tuple[int | None, int | None]:
    """pytest JUnit XMLから実行数とskip数だけを読む。"""

    if not path.is_file():
        return None, None
    try:
        root = ET.parse(path).getroot()
        tests = int(root.attrib.get("tests", "0"))
        skipped = int(root.attrib.get("skipped", "0"))
        if root.tag.endswith("testsuites"):
            tests = sum(int(node.attrib.get("tests", "0")) for node in root.iter() if node.tag.endswith("testsuite"))
            skipped = sum(int(node.attrib.get("skipped", "0")) for node in root.iter() if node.tag.endswith("testsuite"))
        return tests, skipped
    except (OSError, ET.ParseError, TypeError, ValueError):
        return None, None


def _junit_case_summary(path: Path) -> list[dict[str, str]]:
    """失敗本文を保存せず、case名/status/timeだけをreceipt artifactへ出す。"""

    if not path.is_file():
        return []
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return []
    cases: list[dict[str, str]] = []
    for node in root.iter():
        if not node.tag.endswith("testcase"):
            continue
        status = "passed"
        if any(child.tag.endswith("skipped") for child in node):
            status = "skipped"
        elif any(child.tag.endswith("failure") for child in node):
            status = "failed"
        elif any(child.tag.endswith("error") for child in node):
            status = "error"
        cases.append(
            {
                "classname": node.attrib.get("classname", ""),
                "name": node.attrib.get("name", ""),
                "time": node.attrib.get("time", ""),
                "status": status,
            }
        )
    return cases


def _stage(
    stages: list[dict[str, Any]],
    *,
    label: str,
    command: Sequence[str],
    result: CommandResult,
    log_path: Path,
    scratch: Path | None,
) -> bool:
    command_text = "$ " + " ".join(_sanitize(str(part), scratch=scratch) for part in command)
    _write_text(log_path, f"{command_text}\n{result.output}", scratch=scratch)
    status = "PASS" if result.exit_code == 0 else ("BLOCKED" if result.exit_code == 2 else "FAIL")
    stages.append(
        {
            "label": label,
            "status": status,
            "exit_code": result.exit_code,
            "log": _repo_relative(log_path),
            "timed_out": result.timed_out,
        }
    )
    return result.exit_code == 0


def _stage_message(
    stages: list[dict[str, Any]],
    *,
    label: str,
    status: str,
    detail: str,
    log_path: Path,
    scratch: Path | None,
) -> None:
    _write_text(log_path, detail, scratch=scratch)
    stages.append(
        {
            "label": label,
            "status": status,
            "exit_code": 0 if status == "PASS" else (2 if status == "BLOCKED" else 1),
            "log": _repo_relative(log_path),
            "timed_out": False,
        }
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        default=str(DEFAULT_ARTIFACT_DIR),
        help="sanitizedログ/receiptの保存先（repo配下のみ）",
    )
    parser.add_argument(
        "--pytest-target",
        action="append",
        default=None,
        help="pytest対象。複数指定可。既定値はtests/core_contract",
    )
    parser.add_argument(
        "--pytest-option",
        action="append",
        default=[],
        help="pytestへ渡す追加option。shell文字列として解釈しない",
    )
    return parser


def _validate_targets(targets: Sequence[str]) -> None:
    for target in targets:
        path = Path(target)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("pytest-targetはrepo相対パスで指定してください")


def run(arguments: argparse.Namespace) -> int:
    artifact_dir = _new_artifact_dir(arguments.artifact_dir)
    targets = arguments.pytest_target or ["tests/core_contract"]
    _validate_targets(targets)
    options = list(arguments.pytest_option)
    if "-q" not in options and "--quiet" not in options:
        options.insert(0, "-q")

    base_head, worktree_dirty, dirty_count = _status_snapshot()
    source_hashes_start = _source_hashes()
    stages: list[dict[str, Any]] = []
    start = datetime.now(UTC)
    scratch = REPO_ROOT / ".runtime" / f"core-contract-pg-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    data_dir = scratch / "data"
    server_log = scratch / "postgres-server.log"
    scratch.mkdir(parents=True, exist_ok=False)
    port = _find_port()
    pg_ctl = _find_binary("pg_ctl")
    initdb = _find_binary("initdb")
    createdb = _find_binary("createdb")
    postgres = _find_binary("postgres")
    started = False
    stop_confirmed = False
    cleanup_errors: list[str] = []
    fixture_ids: dict[str, str] = {}
    postgres_version = ""
    postgres_major: int | None = None
    database_url = f"postgresql+asyncpg://{DATABASE_USER}@127.0.0.1:{port}/{DATABASE_NAME}"

    try:
        missing = [
            name
            for name, binary in (
                ("pg_ctl", pg_ctl),
                ("initdb", initdb),
                ("createdb", createdb),
                ("postgres", postgres),
            )
            if binary is None
        ]
        if missing:
            _stage_message(
                stages,
                label="pg-binaries",
                status="BLOCKED",
                detail=f"PostgreSQL 16バイナリが見つかりません: {', '.join(missing)}",
                log_path=artifact_dir / "core-pg-binaries.log",
                scratch=scratch,
            )
        else:
            postgres_version, version_result = _read_postgres_version(postgres)
            version_ok = _stage(
                stages,
                label="pg-version",
                command=[str(postgres), "--version"],
                result=version_result,
                log_path=artifact_dir / "core-pg-version.log",
                scratch=scratch,
            )
            version_match = re.search(r"PostgreSQL\)\s+(\d+)(?:\.|\s|$)", postgres_version)
            postgres_major = int(version_match.group(1)) if version_match else None
            if postgres_major != 16:
                stages[-1]["status"] = "BLOCKED"
                stages[-1]["exit_code"] = 2
                _write_text(
                    artifact_dir / "core-pg-version.log",
                    (artifact_dir / "core-pg-version.log").read_text(encoding="utf-8", errors="replace")
                    + "\nrunner判定: PostgreSQL major 16が必要です。\n",
                    scratch=scratch,
                )
                version_ok = False
            base_env = _clean_child_environment()
            init_pass = False
            if version_ok:
                init_result = _run_command(
                    [
                        str(initdb),
                        "-D",
                        str(data_dir),
                        "-U",
                        DATABASE_USER,
                        "-A",
                        "trust",
                        "-E",
                        "UTF8",
                        "--no-locale",
                        "--no-sync",
                    ],
                    cwd=REPO_ROOT,
                    env=base_env,
                    timeout=120,
                    output_file=scratch / "initdb-process.log",
                )
                init_pass = _stage(
                    stages,
                    label="pg-initdb",
                    command=[str(initdb), "-D", str(data_dir), "-U", DATABASE_USER, "-A", "trust", "--no-sync"],
                    result=init_result,
                    log_path=artifact_dir / "core-pg-initdb.log",
                    scratch=scratch,
                )
            if init_pass:
                start_result = _run_command(
                    [
                        str(pg_ctl),
                        "-D",
                        str(data_dir),
                        "-l",
                        str(server_log),
                        "-o",
                        f"-p {port} -h 127.0.0.1",
                        "-w",
                        "start",
                    ],
                    cwd=REPO_ROOT,
                    env=base_env,
                    timeout=90,
                    output_file=scratch / "pgctl-start-process.log",
                )
                started = _stage(
                    stages,
                    label="pg-start",
                    command=[str(pg_ctl), "-D", str(data_dir), "-w", "start"],
                    result=start_result,
                    log_path=artifact_dir / "core-pg-start.log",
                    scratch=scratch,
                )
            if started:
                pg_env = _clean_child_environment(
                    {
                        "PGHOST": "127.0.0.1",
                        "PGPORT": str(port),
                        "PGUSER": DATABASE_USER,
                        "PGDATABASE": "postgres",
                        "PGCONNECT_TIMEOUT": "10",
                    }
                )
                create_result = _run_command(
                    [str(createdb), "-h", "127.0.0.1", "-p", str(port), "-U", DATABASE_USER, DATABASE_NAME],
                    cwd=REPO_ROOT,
                    env=pg_env,
                    timeout=60,
                    output_file=scratch / "createdb-process.log",
                )
                created = _stage(
                    stages,
                    label="pg-createdb",
                    command=[str(createdb), "-h", "127.0.0.1", "-p", str(port), DATABASE_NAME],
                    result=create_result,
                    log_path=artifact_dir / "core-pg-createdb.log",
                    scratch=scratch,
                )
                if created:
                    migration_env = _clean_child_environment({"GENERATION_STUDIO_DATABASE_URL": database_url})
                    migration_command = [
                        sys.executable,
                        "-m",
                        "alembic",
                        "-c",
                        "db/migrations/alembic.ini",
                        "upgrade",
                        "head",
                    ]
                    migration_result = _run_command(
                        migration_command,
                        cwd=REPO_ROOT,
                        env=migration_env,
                        timeout=300,
                    )
                    migrated = _stage(
                        stages,
                        label="alembic-upgrade-head",
                        command=migration_command,
                        result=migration_result,
                        log_path=artifact_dir / "core-alembic.log",
                        scratch=scratch,
                    )
                    if migrated:
                        try:
                            sys.path.insert(0, str(REPO_ROOT / "packages"))
                            sys.path.insert(0, str(REPO_ROOT / "tests" / "core_contract"))
                            from pg_fixture import seed_core_contract_fixture

                            fixture = asyncio.run(seed_core_contract_fixture(database_url))
                            fixture_ids = {
                                "workspace_id": fixture.workspace_id,
                                "project_id": fixture.project_id,
                                "workflow_definition_id": fixture.workflow_definition_id,
                                "workflow_version_id": fixture.workflow_version_id,
                                "render_profile_id": fixture.render_profile_id,
                            }
                            _stage_message(
                                stages,
                                label="seed-core-fixture",
                                status="PASS",
                                detail="同scopeのProject/membership、WorkflowDefinition/Version、verified RenderProfileを投入しました。\n",
                                log_path=artifact_dir / "core-seed.log",
                                scratch=scratch,
                            )
                        except Exception as exc:  # noqa: BLE001 - 任意のstage failureをreceiptへ記録する
                            _stage_message(
                                stages,
                                label="seed-core-fixture",
                                status="FAIL",
                                detail=f"fixture seed failed: {type(exc).__name__}: {exc}",
                                log_path=artifact_dir / "core-seed.log",
                                scratch=scratch,
                            )
                            migrated = False
                        if migrated:
                            pytest_env = _clean_child_environment(
                                {
                                    "GENERATION_STUDIO_TEST_DATABASE_URL": database_url,
                                }
                            )
                            junit_path = scratch / "pytest-junit.xml"
                            basetemp_path = scratch / "pytest-basetemp"
                            pytest_command = [
                                sys.executable,
                                "-m",
                                "pytest",
                                *targets,
                                *options,
                                "--basetemp",
                                str(basetemp_path),
                                "--junitxml",
                                str(junit_path),
                            ]
                            pytest_result = _run_command(
                                pytest_command,
                                cwd=REPO_ROOT,
                                env=pytest_env,
                                timeout=900,
                                output_file=scratch / "pytest-process.log",
                            )
                            _stage(
                                stages,
                                label="pytest-core-contract",
                                command=pytest_command,
                                result=pytest_result,
                                log_path=artifact_dir / "core-pytest.log",
                                scratch=scratch,
                            )
                            tests_run, skipped = _junit_summary(junit_path)
                            pytest_stage = stages[-1]
                            pytest_stage["tests_run"] = tests_run
                            pytest_stage["skipped"] = skipped
                            junit_cases = _junit_case_summary(junit_path)
                            junit_summary_path = artifact_dir / "core-pytest-junit-summary.json"
                            junit_summary_path.write_text(
                                json.dumps(
                                    {
                                        "tests_run": tests_run,
                                        "skipped": skipped,
                                        "cases": junit_cases,
                                    },
                                    ensure_ascii=False,
                                    indent=2,
                                )
                                + "\n",
                                encoding="utf-8",
                                newline="\n",
                            )
                            pytest_stage["junit_summary"] = _repo_relative(junit_summary_path)
                            if pytest_result.exit_code == 0 and (tests_run in (None, 0) or (skipped or 0) > 0):
                                pytest_stage["status"] = "BLOCKED"
                                pytest_stage["exit_code"] = 2
                                reason = "pytestの実行結果が0件" if tests_run in (None, 0) else f"pytestが{skipped}件skip"
                                _write_text(
                                    artifact_dir / "core-pytest.log",
                                    (
                                        (artifact_dir / "core-pytest.log").read_text(encoding="utf-8", errors="replace")
                                        + f"\nrunner判定: BLOCKED ({reason}); core契約は0skipが必要です。\n"
                                    ),
                                    scratch=scratch,
                                )
    except Exception as exc:  # noqa: BLE001 - runner safety net
        _stage_message(
            stages,
            label="runner",
            status="FAIL",
            detail=f"runner exception: {type(exc).__name__}: {exc}",
            log_path=artifact_dir / "core-runner-error.log",
            scratch=scratch,
        )
    finally:
        # pg_ctl startがtimeout/nonzeroでもpostgresが起動済みの場合がある。
        # startedフラグだけに依存せず、自分のdata directoryのstatusを再確認
        # してから停止する。
        try:
            cluster_running = _cluster_is_running(pg_ctl, data_dir) or (data_dir / "postmaster.pid").exists()
        except Exception as exc:  # noqa: BLE001 - process inspection failure must preserve data
            cluster_running = (data_dir / "postmaster.pid").exists()
            cleanup_errors.append(f"cluster status failed: {type(exc).__name__}: {exc}")
        if cluster_running:
            if pg_ctl is None:
                cleanup_errors.append("pg_ctl is unavailable while fixture cluster is active")
            else:
                try:
                    stop_result = _run_command(
                        [str(pg_ctl), "-D", str(data_dir), "-m", "fast", "-w", "stop"],
                        cwd=REPO_ROOT,
                        env=_clean_child_environment(),
                        timeout=90,
                        output_file=scratch / "pgctl-stop-process.log",
                    )
                    _stage(
                        stages,
                        label="pg-stop",
                        command=[str(pg_ctl), "-D", str(data_dir), "-m", "fast", "-w", "stop"],
                        result=stop_result,
                        log_path=artifact_dir / "core-pg-stop.log",
                        scratch=scratch,
                    )
                    stop_confirmed = stop_result.exit_code == 0
                except Exception as exc:  # noqa: BLE001 - process shutdown failure must preserve data
                    cleanup_errors.append(f"pg_ctl stop failed: {type(exc).__name__}: {exc}")
                    _stage_message(
                        stages,
                        label="pg-stop",
                        status="FAIL",
                        detail=f"pg_ctl stop exception: {type(exc).__name__}: {exc}",
                        log_path=artifact_dir / "core-pg-stop.log",
                        scratch=scratch,
                    )
        try:
            if server_log.exists():
                _write_text(
                    artifact_dir / "core-pg-server.log",
                    server_log.read_text(encoding="utf-8", errors="replace"),
                    scratch=scratch,
                )
        except Exception as exc:  # noqa: BLE001 - log preservation failure
            cleanup_errors.append(f"server log read failed: {type(exc).__name__}: {exc}")
        try:
            resolved_scratch = scratch.resolve()
            local_root = (REPO_ROOT / ".runtime").resolve()
            if resolved_scratch.parent != local_root:
                raise RuntimeError("fixture scratch path escaped repo .runtime")
            # active process、postmaster.pid、portのいずれかが残る場合は
            # dataを削除せず、所有clusterを追跡できる状態を保つ。
            stopped = _cluster_is_stopped(data_dir, port)
            if cluster_running and not stop_confirmed:
                raise RuntimeError("pg_ctl stop failed; fixture data was retained")
            if not stopped:
                raise RuntimeError("fixture PostgreSQL is still active; fixture data was retained")
            shutil.rmtree(resolved_scratch)
        except Exception as exc:  # noqa: BLE001 - filesystem failure path
            cleanup_errors.append(f"scratch cleanup failed: {type(exc).__name__}: {exc}")

    failed = [stage for stage in stages if stage["status"] == "FAIL"]
    blocked = [stage for stage in stages if stage["status"] == "BLOCKED"]
    source_hashes_end = _source_hashes()
    end_head = _git_value(["rev-parse", "HEAD"])
    source_hashes_changed = [
        relative
        for relative, digest in source_hashes_start.items()
        if source_hashes_end.get(relative) != digest
    ]
    if not base_head or not end_head:
        cleanup_errors.append("git HEAD SHA could not be resolved")
    elif end_head != base_head:
        cleanup_errors.append("git HEAD changed during runner execution")
    if source_hashes_changed:
        cleanup_errors.append("core source changed during runner execution: " + ", ".join(source_hashes_changed))
    result = "FAIL" if failed or cleanup_errors else ("BLOCKED" if blocked else "PASS")
    receipt = {
        "schema_version": "1.0",
        "check": "core-contract-disposable-postgres",
        "executed_at": start.isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "result": result,
        "base_head_sha": base_head,
        "head_sha": end_head,
        "head_sha_start": base_head,
        "head_sha_end": end_head,
        "source_hashes_start": source_hashes_start,
        "source_hashes_end": source_hashes_end,
        "source_hashes_changed": source_hashes_changed,
        "worktree_dirty_at_start": worktree_dirty,
        "worktree_dirty_entry_count": dirty_count,
        "execution": {
            "python": Path(sys.executable).name,
            "postgres_version": _sanitize(postgres_version, scratch=scratch),
            "postgres_major": postgres_major,
            "postgres_port": port,
            "database_name": DATABASE_NAME,
            "database_auth": "local trust",
            "process_output_capture": "file-redirect for initdb/pg_ctl/createdb/pytest; pipe capture for migration",
            "migration": "alembic upgrade head",
            "pytest_targets": list(targets),
            "pytest_options": options,
            "fixture_ids_seeded": bool(fixture_ids),
        },
        "stages": stages,
        "fixture_ids": fixture_ids,
    }
    if cleanup_errors:
        receipt["cleanup_error"] = _sanitize("; ".join(cleanup_errors), scratch=scratch)
    receipt_path = artifact_dir / "core-fixture-receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    migration_stage = next((stage for stage in stages if stage["label"] == "alembic-upgrade-head"), None)
    migration_status = migration_stage["status"] if migration_stage else "BLOCKED"
    print(
        f"core disposable PostgreSQL {result}; migration {migration_status}; "
        f"receipt {_repo_relative(receipt_path)}"
    )
    return 0 if result == "PASS" else (2 if result == "BLOCKED" else 1)


def main() -> int:
    parser = _build_parser()
    try:
        return run(parser.parse_args())
    except Exception as exc:  # noqa: BLE001 - top-level runner failures become BLOCKED receipts
        print(f"core disposable PostgreSQL BLOCKED; {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
