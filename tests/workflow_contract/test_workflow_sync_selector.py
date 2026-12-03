"""Selective workflow sync contract tests."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "sync-workflows.ps1"
SHELL = shutil.which("pwsh") or shutil.which("powershell")
SELECTED = (
    "flux3_klein/image_flux3_klein_distilled_t2i.json",
    "flux3_klein/image_flux3_klein_distilled_image_edit.json",
    "flux3_klein/image_flux3_klein_t2i.json",
    "flux3_klein/image_flux3_klein_image_edit.json",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_workflow(root: Path, relative: str, body: str) -> None:
    path = root / Path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="\n")


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _run_sync(
    repo_root: Path,
    runtime_root: Path,
    state_path: Path,
    backup_root: Path,
    *,
    mode: str,
    selected: tuple[str, ...] | None = None,
    apply: bool = False,
) -> subprocess.CompletedProcess[str]:
    command = [
        f"& {_ps_quote(SCRIPT)}",
        f"-Mode {_ps_quote(mode)}",
        f"-RepositoryWorkflowRoot {_ps_quote(repo_root)}",
        f"-RuntimeWorkflowRoot {_ps_quote(runtime_root)}",
        f"-StatePath {_ps_quote(state_path)}",
        f"-RuntimeBackupRoot {_ps_quote(backup_root)}",
    ]
    if selected is not None:
        command.append("-RelativePath @(" + ",".join(_ps_quote(path) for path in selected) + ")")
    if apply:
        command.append("-Apply")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(
        [SHELL, "-NoProfile", "-NonInteractive", "-Command", " ".join(command)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        creationflags=creationflags,
    )


def _assert_within(root: Path, path: Path) -> None:
    root_abs = os.path.normcase(os.path.abspath(root))
    path_abs = os.path.normcase(os.path.abspath(path))
    assert os.path.commonpath((root_abs, path_abs)) == root_abs


def _new_junction(root: Path, link: Path, target: Path) -> None:
    _assert_within(root, link)
    _assert_within(root, target)
    link.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    command = (
        f"New-Item -ItemType Junction -Path {_ps_quote(link)} "
        f"-Target {_ps_quote(target)} | Out-Null"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(
        [SHELL, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        creationflags=creationflags,
    )
    if result.returncode != 0:
        pytest.skip(
            "directory junction unavailable in this Windows test environment: "
            + (result.stderr.strip() or result.stdout.strip())
        )


def _remove_junction(root: Path, link: Path) -> None:
    _assert_within(root, link)
    command = f"Remove-Item -LiteralPath {_ps_quote(link)} -Force"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(
        [SHELL, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        creationflags=creationflags,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _new_file_symlink(root: Path, link: Path, target: Path) -> None:
    _assert_within(root, link)
    _assert_within(root, target)
    link.parent.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = (
        f"New-Item -ItemType SymbolicLink -Path {_ps_quote(link)} "
        f"-Target {_ps_quote(target)} | Out-Null"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(
        [SHELL, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        creationflags=creationflags,
    )
    if result.returncode != 0:
        pytest.skip(
            "file symlink unavailable in this Windows test environment "
            "(developer mode or privilege required): "
            + (result.stderr.strip() or result.stdout.strip())
        )


@pytest.fixture
def sync_fixture() -> Path:
    local_root = ROOT / ".runtime"
    local_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="workflow-sync-selector-", dir=local_root) as temporary:
        yield Path(temporary)


@pytest.mark.skipif(SHELL is None, reason="PowerShell is required for workflow sync tests")
def test_selective_repo_to_runtime_apply_updates_only_selected_paths_and_baseline(sync_fixture: Path) -> None:
    repo_root = sync_fixture / "repo"
    runtime_root = sync_fixture / "runtime"
    state_path = sync_fixture / "state.json"
    backup_root = sync_fixture / "backup"

    baseline = tuple(f"baseline_{index}.json" for index in range(9))
    unselected = tuple(f"unselected_{index}.json" for index in range(9))
    for relative in baseline:
        _write_workflow(repo_root, relative, json.dumps({"path": relative}) + "\n")
        _write_workflow(runtime_root, relative, json.dumps({"path": relative}) + "\n")
    for relative in unselected:
        _write_workflow(repo_root, relative, json.dumps({"path": relative}) + "\n")
    for index, relative in enumerate(SELECTED):
        _write_workflow(repo_root, relative, json.dumps({"selected": index}) + "\n")

    state = {
        "schema_version": 1,
        "repository_root": str(repo_root.resolve()),
        "runtime_root": str(runtime_root.resolve()),
        "files": {relative: _sha256(repo_root / relative) for relative in baseline},
    }
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")
    before_state = state_path.read_bytes()

    dry_run = _run_sync(
        repo_root,
        runtime_root,
        state_path,
        backup_root,
        mode="RepoToRuntime",
        selected=SELECTED,
    )
    assert dry_run.returncode == 0, dry_run.stdout + dry_run.stderr
    operations = [line for line in dry_run.stdout.splitlines() if line.startswith("copy ")]
    assert operations == [f"copy {relative}" for relative in SELECTED]
    assert all(relative not in dry_run.stdout for relative in unselected)
    assert state_path.read_bytes() == before_state
    assert not any((runtime_root / Path(relative)).exists() for relative in SELECTED)

    applied = _run_sync(
        repo_root,
        runtime_root,
        state_path,
        backup_root,
        mode="RepoToRuntime",
        selected=SELECTED,
        apply=True,
    )
    assert applied.returncode == 0, applied.stdout + applied.stderr
    for relative in SELECTED:
        assert (runtime_root / Path(relative)).read_bytes() == (repo_root / Path(relative)).read_bytes()
    assert all(not (runtime_root / Path(relative)).exists() for relative in unselected)

    after_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert set(after_state["files"]) == set(baseline) | set(SELECTED)
    assert all(after_state["files"][relative] == _sha256(repo_root / relative) for relative in SELECTED)
    assert all(after_state["files"][relative] == state["files"][relative] for relative in baseline)

    drifted = SELECTED[0]
    drift_path = runtime_root / Path(drifted)
    drift_path.write_text('{"runtime_edit":true}\n', encoding="utf-8", newline="\n")
    refused = _run_sync(
        repo_root,
        runtime_root,
        state_path,
        backup_root,
        mode="RepoToRuntime",
        selected=(drifted,),
        apply=True,
    )
    assert refused.returncode != 0
    assert "runtime changed" in (refused.stdout + refused.stderr)
    assert drift_path.read_text(encoding="utf-8") == '{"runtime_edit":true}\n'
    assert json.loads(state_path.read_text(encoding="utf-8"))["files"] == after_state["files"]


@pytest.mark.skipif(SHELL is None, reason="PowerShell is required for workflow sync tests")
@pytest.mark.parametrize(
    "selected",
    [
        ("../main.json",),
        ("group",),
        ("*.json",),
        ("unknown.json",),
        ("main.json", "main.json"),
    ],
    ids=("root-escape", "directory", "wildcard", "unknown", "duplicate"),
)
def test_relative_path_selector_fails_closed(sync_fixture: Path, selected: tuple[str, ...]) -> None:
    repo_root = sync_fixture / "repo"
    runtime_root = sync_fixture / "runtime"
    state_path = sync_fixture / "state.json"
    backup_root = sync_fixture / "backup"
    _write_workflow(repo_root, "main.json", "{}\n")
    (repo_root / "group").mkdir(parents=True)
    runtime_root.mkdir(parents=True)

    result = _run_sync(
        repo_root,
        runtime_root,
        state_path,
        backup_root,
        mode="Status",
        selected=selected,
    )
    assert result.returncode != 0
    assert not state_path.exists()
    assert not any(runtime_root.rglob("*"))


@pytest.mark.skipif(SHELL is None, reason="PowerShell is required for workflow sync tests")
def test_relative_path_selector_rejects_absolute_path(sync_fixture: Path) -> None:
    repo_root = sync_fixture / "repo"
    runtime_root = sync_fixture / "runtime"
    state_path = sync_fixture / "state.json"
    backup_root = sync_fixture / "backup"
    _write_workflow(repo_root, "main.json", "{}\n")
    runtime_root.mkdir(parents=True)

    result = _run_sync(
        repo_root,
        runtime_root,
        state_path,
        backup_root,
        mode="Status",
        selected=(str((repo_root / "main.json").resolve()),),
    )
    assert result.returncode != 0
    assert not state_path.exists()


@pytest.mark.skipif(SHELL is None, reason="PowerShell is required for workflow sync tests")
def test_selective_selector_rejects_repo_junction_ancestor(sync_fixture: Path) -> None:
    repo_root = sync_fixture / "repo"
    runtime_root = sync_fixture / "runtime"
    external_repo = sync_fixture / "external-repo"
    linked = repo_root / "linked"
    external_file = external_repo / "main.json"
    _write_workflow(external_repo, "main.json", '{"external":"repo"}\n')
    repo_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    _new_junction(sync_fixture, linked, external_repo)
    before = external_file.read_bytes()
    try:
        result = _run_sync(
            repo_root,
            runtime_root,
            sync_fixture / "state.json",
            sync_fixture / "backup",
            mode="Status",
            selected=("linked/main.json",),
        )
        assert result.returncode != 0
        assert "reparse point" in (result.stdout + result.stderr)
        assert external_file.read_bytes() == before
        assert not any(runtime_root.rglob("*"))
        assert not (sync_fixture / "state.json").exists()
    finally:
        _remove_junction(sync_fixture, linked)


@pytest.mark.skipif(SHELL is None, reason="PowerShell is required for workflow sync tests")
def test_selective_selector_rejects_repo_file_symlink(sync_fixture: Path) -> None:
    repo_root = sync_fixture / "repo"
    runtime_root = sync_fixture / "runtime"
    external_file = sync_fixture / "external-file.json"
    linked = repo_root / "linked.json"
    external_file.write_text('{"external":"file"}\n', encoding="utf-8", newline="\n")
    repo_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    _new_file_symlink(sync_fixture, linked, external_file)
    before = external_file.read_bytes()
    try:
        result = _run_sync(
            repo_root,
            runtime_root,
            sync_fixture / "state.json",
            sync_fixture / "backup",
            mode="Status",
            selected=("linked.json",),
        )
        assert result.returncode != 0
        assert "reparse point" in (result.stdout + result.stderr)
        assert external_file.read_bytes() == before
        assert not (sync_fixture / "state.json").exists()
    finally:
        _remove_junction(sync_fixture, linked)


@pytest.mark.skipif(SHELL is None, reason="PowerShell is required for workflow sync tests")
def test_selective_apply_rejects_runtime_junction_target_and_preserves_state(sync_fixture: Path) -> None:
    repo_root = sync_fixture / "repo"
    runtime_root = sync_fixture / "runtime"
    external_runtime = sync_fixture / "external-runtime"
    relative = "linked/main.json"
    _write_workflow(repo_root, relative, '{"canonical":true}\n')
    runtime_root.mkdir(parents=True, exist_ok=True)
    external_file = external_runtime / "main.json"
    _write_workflow(external_runtime, "main.json", '{"external":"runtime"}\n')
    linked = runtime_root / "linked"
    _new_junction(sync_fixture, linked, external_runtime)
    state_path = sync_fixture / "state.json"
    state = {
        "schema_version": 1,
        "repository_root": str(repo_root.resolve()),
        "runtime_root": str(runtime_root.resolve()),
        "files": {relative: _sha256(repo_root / relative)},
    }
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")
    before_state = state_path.read_bytes()
    before_runtime = external_file.read_bytes()
    try:
        result = _run_sync(
            repo_root,
            runtime_root,
            state_path,
            sync_fixture / "backup",
            mode="RepoToRuntime",
            selected=(relative,),
            apply=True,
        )
        assert result.returncode != 0
        assert "reparse point" in (result.stdout + result.stderr)
        assert state_path.read_bytes() == before_state
        assert external_file.read_bytes() == before_runtime
    finally:
        _remove_junction(sync_fixture, linked)
