from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from generation_studio.models import CaseBundle


ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0044_case_bundle_request_digest.py"


def _offline_alembic(*args: str) -> str:
    env = {**os.environ, "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"}
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", *args, "--sql"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.lower()


def test_case_bundle_model_exposes_nullable_replay_digest() -> None:
    column = CaseBundle.__table__.c.request_digest
    assert column.nullable is True
    assert any(item.name == "ck_case_bundle_request_digest" for item in CaseBundle.__table__.constraints)


def test_case_bundle_request_digest_migration_is_postgres_gated_and_reversible() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0044_case_bundle_request_digest"' in source
    assert 'down_revision: str | None = "0043_retrieval_materialization_digest"' in source
    assert "requires PostgreSQL 16" in source
    upgrade = _offline_alembic("upgrade", "0043_retrieval_materialization_digest:0044_case_bundle_request_digest")
    assert "alter table case_bundles add column request_digest varchar(64)" in upgrade
    assert "ck_case_bundle_request_digest" in upgrade
    downgrade = _offline_alembic("downgrade", "0044_case_bundle_request_digest:0043_retrieval_materialization_digest")
    assert "drop constraint ck_case_bundle_request_digest" in downgrade
    assert "alter table case_bundles drop column request_digest" in downgrade
