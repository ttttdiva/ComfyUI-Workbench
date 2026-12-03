"""Generation Studio disaster-recovery backup contract.

The application owns the meaning of a consistent snapshot.  Backup transport,
encryption, retention and remote storage remain BackupOrchestrator concerns.

This module never prints database passwords, provider credentials, bootstrap
credentials or stable opaque IDs.  It exposes only the non-secret connection
projection plus hashes of stable identities and an authoritative DB->CAS
inventory while the normal API/worker writers are quiesced.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import asyncpg

SCHEMA_VERSION = 1
_STABLE_ID_FIELDS = (
    "principal_id",
    "workspace_id",
    "project_id",
    "worker_id",
    "worker_principal_id",
    "worker_session_id",
    "launcher_id",
)
_PENDING_RUN_STATUSES = ("queued", "claimed", "running", "output_pending")


class BackupContractError(RuntimeError):
    """Raised when a safe backup contract cannot be established."""


@dataclass(frozen=True)
class DatabaseSpec:
    host: str
    port: int
    database: str
    user: str
    password: str


@dataclass(frozen=True)
class RuntimePaths:
    repo_root: Path
    runtime_root: Path
    config_path: Path
    state_path: Path
    env_path: Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BackupContractError("runtime configuration is unavailable") from exc
    if not isinstance(raw, dict):
        raise BackupContractError("runtime configuration is invalid")
    return raw


def _paths(repo_root: Path | None = None) -> RuntimePaths:
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    runtime = root / "runtime" / "generation-studio"
    return RuntimePaths(
        repo_root=root,
        runtime_root=runtime,
        config_path=runtime / "config.json",
        state_path=runtime / "runtime.json",
        env_path=root / ".env",
    )


def _database_from_url(value: str) -> DatabaseSpec:
    parsed = urlparse(value.replace("postgresql+asyncpg://", "postgresql://", 1))
    if parsed.scheme != "postgresql" or not parsed.hostname or not parsed.path:
        raise BackupContractError("backup database override is invalid")
    return DatabaseSpec(
        host=parsed.hostname,
        port=int(parsed.port or 5432),
        database=unquote(parsed.path.lstrip("/")),
        user=unquote(parsed.username or ""),
        password=unquote(parsed.password or ""),
    )


def _load_runtime(paths: RuntimePaths) -> tuple[dict[str, Any], DatabaseSpec, Path]:
    config = _safe_json(paths.config_path)
    database = config.get("database")
    if not isinstance(database, dict):
        raise BackupContractError("runtime database configuration is invalid")

    override_url = os.environ.get("GENERATION_STUDIO_BACKUP_DATABASE_URL", "").strip()
    if override_url:
        spec = _database_from_url(override_url)
    else:
        try:
            spec = DatabaseSpec(
                host=str(database["host"]),
                port=int(database["port"]),
                database=str(database["name"]),
                user=str(database["user"]),
                password=str(database["password"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BackupContractError("runtime database configuration is incomplete") from exc

    cas_override = os.environ.get("GENERATION_STUDIO_BACKUP_CAS_ROOT", "").strip()
    cas_value = cas_override or str(config.get("cas_root", ""))
    if not cas_value:
        raise BackupContractError("runtime CAS configuration is missing")
    cas_root = Path(cas_value).expanduser().resolve()
    return config, spec, cas_root


def _windows_pid_is_live(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    if pid > 0xFFFFFFFF:
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    # A zero-time wait observes process termination without sending a signal.
    handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        error = ctypes.get_last_error()
        if error == 5:  # Access denied does not mean the process is absent.
            return True
        if error == 87:  # ERROR_INVALID_PARAMETER: PID does not exist.
            return False
        raise ctypes.WinError(error)
    try:
        result = kernel32.WaitForSingleObject(handle, 0)
        if result == 0x00000102:  # WAIT_TIMEOUT: process is still running.
            return True
        if result == 0:  # WAIT_OBJECT_0: process has terminated.
            return False
        raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(handle)


def _pid_is_live(pid: Any) -> bool:
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return False
    if value <= 0:
        return False
    if os.name == "nt":
        return _windows_pid_is_live(value)
    try:
        os.kill(value, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _port_is_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _runtime_activity(paths: RuntimePaths, config: dict[str, Any]) -> dict[str, Any]:
    state: dict[str, Any] = {}
    if paths.state_path.is_file():
        try:
            parsed = json.loads(paths.state_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                state = parsed
        except (OSError, UnicodeError, json.JSONDecodeError):
            state = {}
    components = state.get("components") if isinstance(state.get("components"), dict) else {}

    api = components.get("api") if isinstance(components, dict) else None
    worker = components.get("worker") if isinstance(components, dict) else None
    api_pid_live = _pid_is_live(api.get("pid") if isinstance(api, dict) else None)
    worker_pid_live = _pid_is_live(worker.get("pid") if isinstance(worker, dict) else None)
    try:
        api_port = int(config.get("api_port", 8000))
    except (TypeError, ValueError):
        api_port = 8000
    api_listener = _port_is_open(str(config.get("api_host", "127.0.0.1")), api_port)
    launcher_mode = str(state.get("launcher_mode", "")) if state else ""
    quiescent = not (api_pid_live or worker_pid_live or api_listener)
    return {
        "launcher_mode": launcher_mode or None,
        "api_pid_live": api_pid_live,
        "worker_pid_live": worker_pid_live,
        "api_listener": api_listener,
        "quiescent": quiescent,
    }


def _git_projection(repo_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            return ""
        return completed.stdout.strip()

    return {
        "sha": run("rev-parse", "HEAD") or None,
        "dirty": bool(run("status", "--porcelain")),
    }


def _identity_fingerprints(config: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in _STABLE_ID_FIELDS:
        value = config.get(name)
        if isinstance(value, str) and value:
            result[name] = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return result


def inspect_contract(repo_root: Path | None = None) -> dict[str, Any]:
    paths = _paths(repo_root)
    config, database, cas_root = _load_runtime(paths)
    activity = _runtime_activity(paths, config)
    cluster_root = str((config.get("database") or {}).get("cluster_root", ""))
    pg_version = None
    if cluster_root:
        version_file = Path(cluster_root) / "PG_VERSION"
        try:
            pg_version = version_file.read_text(encoding="ascii").strip()
        except OSError:
            pg_version = None
    return {
        "schema_version": SCHEMA_VERSION,
        "application": "generation-studio",
        "git": _git_projection(paths.repo_root),
        "runtime_root": str(paths.runtime_root),
        "database": {
            "host": database.host,
            "port": database.port,
            "name": database.database,
            "user": database.user,
            "cluster_root": cluster_root or None,
            "postgres_major": pg_version,
        },
        "cas_root": str(cas_root),
        "root_env": {
            "present": paths.env_path.is_file(),
            "bytes": paths.env_path.stat().st_size if paths.env_path.is_file() else 0,
        },
        "identity_fingerprints": _identity_fingerprints(config),
        "activity": activity,
    }


async def _fetch_table_names(connection: asyncpg.Connection) -> list[str]:
    rows = await connection.fetch(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        ORDER BY table_name
        """
    )
    return [str(row["table_name"]) for row in rows]


async def _row_counts(
    connection: asyncpg.Connection, table_names: Iterable[str]
) -> dict[str, int]:
    allowed = set(table_names)
    wanted = (
        "projects",
        "assets",
        "output_versions",
        "runs",
        "gallery_items",
        "canvases",
        "assistant_sessions",
        "workflow_definitions",
        "workflow_versions",
    )
    result: dict[str, int] = {}
    for name in wanted:
        if name not in allowed:
            continue
        value = await connection.fetchval(f'SELECT count(*) FROM "{name}"')
        result[name] = int(value or 0)
    return result


async def _database_inventory(spec: DatabaseSpec) -> dict[str, Any]:
    try:
        connection = await asyncpg.connect(
            host=spec.host,
            port=spec.port,
            database=spec.database,
            user=spec.user,
            password=spec.password,
            timeout=10,
        )
    except Exception as exc:
        raise BackupContractError("Generation Studio database is unavailable") from exc

    try:
        tables = await _fetch_table_names(connection)
        alembic = None
        if "alembic_version" in tables:
            alembic = await connection.fetchval("SELECT version_num FROM alembic_version LIMIT 1")
        checksums: list[str] = []
        if "assets" in tables:
            rows = await connection.fetch(
                "SELECT DISTINCT checksum FROM assets WHERE checksum IS NOT NULL ORDER BY checksum"
            )
            checksums = [str(row["checksum"]) for row in rows if row["checksum"]]
        pending: dict[str, int] = {}
        if "runs" in tables:
            rows = await connection.fetch(
                """
                SELECT status, count(*) AS count
                FROM runs
                WHERE status = ANY($1::text[])
                GROUP BY status
                ORDER BY status
                """,
                list(_PENDING_RUN_STATUSES),
            )
            pending = {str(row["status"]): int(row["count"]) for row in rows}
        return {
            "alembic_revision": str(alembic) if alembic else None,
            "table_count": len(tables),
            "row_counts": await _row_counts(connection, tables),
            "pending_runs": pending,
            "asset_checksums": checksums,
        }
    finally:
        await connection.close()


def _cas_inventory(cas_root: Path, checksums: Iterable[str]) -> list[dict[str, Any]]:
    objects_root = cas_root / "objects" / "sha256"
    quarantine = cas_root / "quarantine"
    if not objects_root.is_dir():
        raise BackupContractError("CAS object root is unavailable")

    publication_markers = list(quarantine.glob(".publish-*-*.marker")) if quarantine.is_dir() else []
    staging = list(quarantine.glob("upl_*")) if quarantine.is_dir() else []
    if publication_markers or staging:
        raise BackupContractError("CAS publication is still in flight")

    result: list[dict[str, Any]] = []
    for checksum in checksums:
        if len(checksum) != 64 or any(ch not in "0123456789abcdef" for ch in checksum):
            raise BackupContractError("database contains an invalid CAS checksum")
        key = f"objects/sha256/{checksum[:2]}/{checksum[2:4]}/{checksum}"
        path = cas_root / Path(*key.split("/"))
        if not path.is_file():
            raise BackupContractError("database references a missing CAS object")
        actual = _sha256_file(path)
        if actual != checksum:
            raise BackupContractError("CAS object checksum mismatch")
        result.append({"checksum": checksum, "storage_key": key, "size": path.stat().st_size})
    return result


async def build_inventory(
    repo_root: Path | None = None, *, require_quiescent: bool = True
) -> dict[str, Any]:
    paths = _paths(repo_root)
    config, database, cas_root = _load_runtime(paths)
    activity = _runtime_activity(paths, config)
    if require_quiescent and not activity["quiescent"]:
        raise BackupContractError("Generation Studio API/worker is not quiescent")
    db = await _database_inventory(database)
    cas = _cas_inventory(cas_root, db.pop("asset_checksums"))
    return {
        "schema_version": SCHEMA_VERSION,
        "application": "generation-studio",
        "git": _git_projection(paths.repo_root),
        "identity_fingerprints": _identity_fingerprints(config),
        "activity": activity,
        "database": db,
        "cas": {
            "root": str(cas_root),
            "object_count": len(cas),
            "bytes": sum(int(item["size"]) for item in cas),
            "objects": cas,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generation Studio backup consistency contract")
    parser.add_argument("--repo-root", default=None)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("inspect", help="sanitized runtime/identity projection")
    inventory = sub.add_parser("inventory", help="authoritative DB/CAS inventory")
    inventory.add_argument(
        "--allow-active",
        action="store_true",
        help="test-only/isolated restore mode; skip normal writer-quiescence guard",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve() if args.repo_root else None
    try:
        if args.action == "inspect":
            result = inspect_contract(repo_root)
        else:
            result = asyncio.run(
                build_inventory(repo_root, require_quiescent=not bool(args.allow_active))
            )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except BackupContractError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
