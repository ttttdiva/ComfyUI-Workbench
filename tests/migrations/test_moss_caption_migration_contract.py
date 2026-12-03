"""Offline migration contract for MOSS caption job/result persistence."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0065_moss_caption_jobs.py"


def test_moss_caption_migration_owns_only_additive_project_scoped_tables() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0065_moss_caption_jobs"' in source
    assert 'down_revision: str | None = "0064_character_catalog"' in source
    assert '"moss_caption_jobs"' in source
    assert '"moss_caption_job_items"' in source
    assert '"workspace_id", "project_id", "job_id"' in source
    assert '"request_digest"' in source
    assert '"result_json"' in source
    assert "uq_moss_caption_jobs_idempotency" in source
    assert "uq_moss_caption_items_source" in source
    assert 'op.drop_table("moss_caption_job_items")' in source
    assert 'op.drop_table("moss_caption_jobs")' in source
    assert "dataset_handoffs" not in source


def test_moss_caption_result_triplet_rejects_missing_keys_without_null_check() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert "RESULT_TRIPLET_CHECK_SQL" in source
    assert "jsonb_typeof(result_json->'long') = 'string'" not in source
    assert "IS DISTINCT FROM 'object'" in source
    assert "result_json ? 'long'" in source
    assert "COALESCE(length(result_json->>'long'), 0) = 0" in source
    assert "NOT VALID" not in source.upper()


def test_moss_caption_migration_renders_offline_postgresql_sql() -> None:
    env = {
        **os.environ,
        "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-c",
            "db/migrations/alembic.ini",
            "upgrade",
            "0064_character_catalog:0065_moss_caption_jobs",
            "--sql",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    sql = result.stdout.lower()
    assert "create table moss_caption_jobs" in sql
    assert "create table moss_caption_job_items" in sql
    assert "jsonb" in sql
    assert "jsonb_object_length" not in sql
    assert "is distinct from 'object'" in sql
    assert "result_json ? 'long'" in sql
    assert "coalesce(length(result_json->>'long'), 0) = 0" in sql
    assert "not valid" not in sql
    assert "for update" not in sql


def test_moss_caption_triplet_reinforcement_renders_validated_constraint() -> None:
    follow = ROOT / "db" / "migrations" / "versions" / "0066_moss_caption_result_triplet.py"
    source = follow.read_text(encoding="utf-8")
    original = MIGRATION.read_text(encoding="utf-8")
    start = original.index("RESULT_TRIPLET_CHECK_SQL = (")
    stop = original.index(")\n", start)
    assert source[source.index("RESULT_TRIPLET_CHECK_SQL = (") :].count(original[start:stop]) == 1
    assert 'revision: str = "0066_moss_caption_result_triplet"' in source
    assert 'down_revision: str | None = "0065_moss_caption_jobs"' in source
    assert "no rows were changed" in source
    assert "NOT VALID" not in source.upper()
    assert "DELETE FROM" not in source.upper()
    assert "UPDATE moss_caption_job_items" not in source.lower()

    env = {
        **os.environ,
        "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-c",
            "db/migrations/alembic.ini",
            "upgrade",
            "0065_moss_caption_jobs:0066_moss_caption_result_triplet",
            "--sql",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    sql = result.stdout.lower()
    assert "drop constraint ck_moss_caption_items_result_triplet" in sql
    assert "add constraint ck_moss_caption_items_result_triplet" in sql
    assert "is distinct from 'object'" in sql
    assert "result_json ? 'long'" in sql
    assert "no rows were changed" in sql
    assert "not valid" not in sql
    assert "jsonb_object_length" not in sql
    assert "delete from" not in sql
    assert "update moss_caption_job_items" not in sql
