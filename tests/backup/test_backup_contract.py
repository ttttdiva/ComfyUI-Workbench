from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from packages.generation_studio import backup_contract


def _runtime(tmp_path: Path, payload: bytes = b"canonical") -> tuple[Path, str]:
    repo = tmp_path / "repo"
    runtime = repo / "runtime" / "generation-studio"
    cas = runtime / "cas"
    digest = hashlib.sha256(payload).hexdigest()
    object_path = cas / "objects" / "sha256" / digest[:2] / digest[2:4] / digest
    object_path.parent.mkdir(parents=True)
    object_path.write_bytes(payload)
    (cas / "quarantine").mkdir(parents=True)
    config = {
        "schema_version": "1",
        "launcher_id": "lch_secret_identity",
        "database": {
            "host": "127.0.0.1",
            "port": 56132,
            "name": "generation_studio",
            "user": "generation_studio",
            "password": "db-password-must-not-leak",
            "admin_password": "admin-password-must-not-leak",
            "cluster_root": str(runtime / "postgres"),
        },
        "token_pepper": "pepper-must-not-leak",
        "bootstrap_token": "bst_must_not_leak",
        "principal_id": "prn_owner_identity",
        "workspace_id": "wsp_identity",
        "project_id": "prj_identity",
        "worker_id": "wrk_identity",
        "worker_principal_id": "prn_worker_identity",
        "worker_session_id": "ses_worker_identity",
        "iib_secret_key": "iib-must-not-leak",
        "cas_root": str(cas),
        "api_host": "127.0.0.1",
        "api_port": 65530,
    }
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / "config.json").write_text(json.dumps(config), encoding="utf-8-sig")
    (repo / ".env").write_text("OPENAI_API_KEY=provider-must-not-leak\n", encoding="utf-8")
    return repo, digest


def test_inspect_redacts_credentials_and_raw_stable_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = _runtime(tmp_path)
    monkeypatch.setattr(
        backup_contract,
        "_runtime_activity",
        lambda paths, config: {
            "launcher_mode": None,
            "api_pid_live": False,
            "worker_pid_live": False,
            "api_listener": False,
            "quiescent": True,
        },
    )
    result = backup_contract.inspect_contract(repo)
    rendered = json.dumps(result, sort_keys=True)

    for forbidden in (
        "db-password-must-not-leak",
        "admin-password-must-not-leak",
        "pepper-must-not-leak",
        "bst_must_not_leak",
        "provider-must-not-leak",
        "prn_owner_identity",
        "wsp_identity",
        "prj_identity",
        "ses_worker_identity",
        "iib-must-not-leak",
    ):
        assert forbidden not in rendered
    assert result["database"]["port"] == 56132
    assert result["root_env"]["bytes"] > 0
    assert set(result["identity_fingerprints"]) >= {
        "principal_id",
        "workspace_id",
        "project_id",
        "worker_principal_id",
        "worker_session_id",
    }


def test_inventory_uses_authoritative_database_checksum_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, digest = _runtime(tmp_path)
    monkeypatch.setattr(
        backup_contract,
        "_runtime_activity",
        lambda paths, config: {
            "launcher_mode": "backup-db",
            "api_pid_live": False,
            "worker_pid_live": False,
            "api_listener": False,
            "quiescent": True,
        },
    )

    async def fake_database_inventory(spec):
        return {
            "alembic_revision": "0049_run_progress",
            "table_count": 139,
            "row_counts": {"assets": 1, "runs": 2},
            "pending_runs": {"queued": 1},
            "asset_checksums": [digest],
        }

    monkeypatch.setattr(backup_contract, "_database_inventory", fake_database_inventory)
    result = asyncio.run(backup_contract.build_inventory(repo))

    assert result["database"]["table_count"] == 139
    assert result["cas"]["object_count"] == 1
    assert result["cas"]["objects"][0]["checksum"] == digest
    assert result["cas"]["objects"][0]["storage_key"].endswith(digest)


def test_inventory_refuses_inflight_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, digest = _runtime(tmp_path)
    config = json.loads(
        (repo / "runtime" / "generation-studio" / "config.json").read_text(encoding="utf-8-sig")
    )
    cas = Path(config["cas_root"])
    (cas / "quarantine" / f".publish-{digest}-lease_abc.marker").write_text(
        "{}", encoding="ascii"
    )
    monkeypatch.setattr(
        backup_contract,
        "_runtime_activity",
        lambda paths, config: {
            "launcher_mode": "backup-db",
            "api_pid_live": False,
            "worker_pid_live": False,
            "api_listener": False,
            "quiescent": True,
        },
    )

    async def fake_database_inventory(spec):
        return {
            "alembic_revision": "0049_run_progress",
            "table_count": 139,
            "row_counts": {},
            "pending_runs": {},
            "asset_checksums": [digest],
        }

    monkeypatch.setattr(backup_contract, "_database_inventory", fake_database_inventory)
    with pytest.raises(backup_contract.BackupContractError, match="publication"):
        asyncio.run(backup_contract.build_inventory(repo))


def test_launcher_exposes_existing_cluster_only_backup_mode() -> None:
    launcher = (
        Path(__file__).resolve().parents[2] / "scripts" / "generation-studio.ps1"
    ).read_text(encoding="utf-8")
    assert "'backup-db-start'" in launcher
    assert "'backup-db-stop'" in launcher
    assert "Ensure-Postgres $config $state -ExistingOnly" in launcher
    assert "backup mode requires an existing PostgreSQL cluster" in launcher
    assert "Assert-BackupWritersStopped" in launcher


def test_launcher_backup_guard_covers_direct_api_process_and_listener() -> None:
    launcher = (
        Path(__file__).resolve().parents[2] / "scripts" / "generation-studio.ps1"
    ).read_text(encoding="utf-8")
    guard = launcher.split("function Assert-BackupWritersStopped", 1)[1].split(
        "function Start-BackupDatabase", 1
    )[0]
    assert "foreach ($name in @('api', 'direct_api', 'worker', 'comfy', 'iib', 'caddy'))" in guard
    assert "Test-Listening $DirectApiPort $DirectApiHost" in guard
    assert "live Generation Studio direct API listener" in guard


def test_launcher_exposes_existing_database_api_recovery_mode() -> None:
    launcher = (
        Path(__file__).resolve().parents[2] / "scripts" / "generation-studio.ps1"
    ).read_text(encoding="utf-8")
    assert "'api-start-existing'" in launcher
    recovery = launcher.split("function Start-ApiExisting", 1)[1].split("function Restart-Apps", 1)[0]
    assert "Ensure-Postgres $config $state -ExistingOnly" in recovery
    assert "Ensure-Api $config $python $state -ExistingApiOnly" in recovery
    assert "launcher_mode' 'api-recovery'" in recovery
    assert "Invoke-Migrations" not in recovery
    assert "auth_bootstrap" not in recovery
    assert "Ensure-Worker" not in recovery
    assert "Ensure-Comfy" not in recovery
    assert "Ensure-Iib" not in recovery
    assert "Ensure-Caddy" not in recovery
    assert "requires API 127.0.0.1:8000" in recovery
    assert "canonical dedicated database identity" in recovery
    assert "requires a dedicated loopback database port" in recovery
    assert "state does not match runtime config" in recovery
    assert recovery.count("Assert-RecoveryPostgresIdentity $config $state") >= 3
    assert "Assert-RecoveryApiIdentity $config $state" in recovery


def test_existing_only_postgres_rejects_missing_cluster_before_command_probe() -> None:
    launcher = (
        Path(__file__).resolve().parents[2] / "scripts" / "generation-studio.ps1"
    ).read_text(encoding="utf-8")
    ensure = launcher.split("function Ensure-Postgres", 1)[1].split("function Invoke-Migrations", 1)[0]
    assert "backup mode requires an existing PostgreSQL cluster (existing-only recovery)" in ensure
    assert ensure.index("$ExistingOnly -and") < ensure.index("Get-CommandPath @('pg_ctl.exe', 'pg_ctl')")
    assert "$initdb = if ($versionExists) { $null }" in ensure
