from __future__ import annotations

import inspect
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_auth_models_persist_hashes_and_refresh_reuse_history_only() -> None:
    from generation_studio import models

    session_fields = set(models.Session.__table__.columns.keys())
    assert {"access_token_hash", "refresh_token_hash", "access_expires_at", "refresh_expires_at"} <= session_fields
    assert not {"access_token", "refresh_token", "bootstrap_token"} & session_fields

    record_type = getattr(models, "RefreshTokenRecord", None)
    assert record_type is not None, "RefreshTokenRecord is required for restart-safe reuse detection"
    record_fields = set(record_type.__table__.columns.keys())
    assert {
        "token_hash", "session_id", "refresh_family_id", "generation",
        "expires_at", "used_at", "revoked_at",
    } <= record_fields
    assert not {"token", "refresh_token", "credential"} & record_fields

    # Revocation receipts are durable idempotency records, not a process-local
    # dictionary.  Keep target IDs and the request digest secret-free while
    # retaining enough scoped data to replay the exact same response after a
    # restart or on a second API worker.
    receipt_table = models.Base.metadata.tables.get("auth_revocation_receipts")
    assert receipt_table is not None, "auth_revocation_receipts is required for durable revocation idempotency"
    receipt_fields = set(receipt_table.columns.keys())
    assert {
        "receipt_id", "action", "session_id", "family_id", "principal_id",
        "workspace_id", "project_id", "idempotency_key", "request_digest",
        "revoked", "generation", "revoked_at",
    } <= receipt_fields
    assert not {"token", "access_token", "refresh_token", "secret", "credential"} & receipt_fields
    unique_sets = [
        {column.name for column in constraint.columns}
        for constraint in receipt_table.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    ]
    assert any(
        {"principal_id", "workspace_id", "project_id", "action", "idempotency_key"} <= columns
        for columns in unique_sets
    ), "revocation idempotency must be unique inside the principal/scope/action"


def test_auth_0009_migration_has_hash_only_rotation_and_offline_sql() -> None:
    migrations = sorted((ROOT / "db/migrations/versions").glob("0009*_auth*.py"))
    assert len(migrations) == 1, "one canonical 0009 Auth lifecycle migration is required"
    source = migrations[0].read_text(encoding="utf-8").lower()
    for token in (
        "refresh_token_records", "token_hash", "session_id", "refresh_family_id",
        "generation", "used_at", "access_expires_at", "refresh_expires_at",
        "auth_revocation_receipts", "receipt_id", "action", "request_digest",
        "revoked", "revoked_at", "foreign key", "unique", "index",
    ):
        assert token in source
    # Plaintext credential columns must never be introduced by the migration.
    assert 'sa.column("refresh_token"' not in source
    assert 'sa.column("access_token"' not in source
    assert 'sa.column("bootstrap_token"' not in source

    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", "upgrade", "head", "--sql"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    sql = result.stdout.lower()
    assert "refresh_token_records" in sql and "token_hash" in sql
    # The generated migration SQL must not create a plaintext credential
    # column, even if a future implementation changes from `op.execute` to
    # SQLAlchemy column helpers (the source-string checks above would then be
    # too easy to bypass).
    assert re.search(r"\b(?:access|refresh)_token\b\s+(?:varchar|text|bytea)", sql) is None


def test_auth_backend_uses_lifecycle_store_not_plaintext_process_cache() -> None:
    from apps.api import main

    source = inspect.getsource(main.create_app)
    assert "auth_lifecycle" in source and "bootstrap_authenticator" in source
    assert "/api/v1/auth/refresh" in source and "/api/v1/auth/revoke-family" in source
    assert "auth_revoke_receipts" not in source, "revocation idempotency must not use a process-local cache"
    # companion_sessionsという公開service名も許可するが、私的cacheの直接参照は拒否する。
    assert re.search(r"\.\s*_(?:sessions|families)\b", source) is None, "revocation scope must be checked by the lifecycle/repository, not private in-memory rows"
    # Request credentials may cross the endpoint boundary, but must never be
    # interpolated into logging/exception text or copied into app state.
    assert "logger.info(payload" not in source
    assert "logger.debug(payload" not in source
    assert "app.state.refresh_token" not in source
