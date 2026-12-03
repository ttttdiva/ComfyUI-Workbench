from __future__ import annotations

import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from generation_studio.models import ExecutionManifest


ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "db" / "migrations" / "versions"
MIGRATION = VERSIONS / "0052_image_transform_executor.py"


def test_model_allows_local_media_without_workflow_or_provider_refs() -> None:
    kind = next(
        item
        for item in ExecutionManifest.__table__.constraints
        if getattr(item, "name", None) == "ck_execution_manifest_executor_kind"
    )
    refs = next(
        item
        for item in ExecutionManifest.__table__.constraints
        if getattr(item, "name", None) == "ck_execution_manifest_executor_refs"
    )
    assert "local_media" in str(kind.sqltext)
    assert "local_image_tool" in str(kind.sqltext)
    refs_sql = str(refs.sqltext)
    assert "executor_kind = 'local_media'" in refs_sql
    assert "executor_kind = 'local_image_tool'" in refs_sql
    assert "provider_id IS NULL" in refs_sql
    assert "model_id IS NULL" in refs_sql


def test_migration_is_chained_and_downgrade_fails_closed() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0052_image_transform_executor"' in source
    assert 'down_revision: str | None = "0051_h3_refmod"' in source
    downgrade = source.split("def downgrade()", 1)[1]
    assert "execution_manifests WHERE executor_kind = 'local_media'" in downgrade
    assert "request_json->>'executor_kind' = 'local_media'" in downgrade


def _sql(module_name: str, *, enabled: bool) -> str:
    module = import_module(f"db.migrations.versions.{module_name}")
    return module._set_local_executor_sql(enabled=enabled)


def test_sibling_0052_migrations_preserve_the_other_local_executor() -> None:
    # Both 0052 revisions branch from 0051.  Each must read the current CHECK
    # from the catalog and keep the sibling's local executor, otherwise the
    # second one to run drops the first kind and fails on its existing rows.
    for module_name, own, other in (
        ("0052_image_transform_executor", "local_media", "local_image_tool"),
        ("0052_image_tools", "local_image_tool", "local_media"),
    ):
        for enabled in (True, False):
            sql = _sql(module_name, enabled=enabled)
            assert "pg_get_constraintdef" in sql
            assert "conname = 'ck_execution_manifest_executor_kind'" in sql
            assert f"ARRAY['local_media', 'local_image_tool']" in sql
            assert f"candidate = '{own}' AND {'TRUE' if enabled else 'FALSE'}" in sql
            assert f"candidate <> '{own}'" in sql
            assert "position(quote_literal(candidate)" in sql
            assert "DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_kind" in sql
            assert "DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_refs" in sql
            assert other not in sql.split("FOREACH", 1)[1].split("LOOP", 1)[1]


def test_merge_revision_joins_both_0052_heads() -> None:
    module = import_module("db.migrations.versions.0053_merge_image_transform_tools")
    assert module.revision == "0053_merge_image_transform_tools"
    assert set(module.down_revision) == {"0052_image_tools", "0052_image_transform_executor"}


def test_head_offline_sql_applies_both_local_executors_once() -> None:
    env = dict(os.environ)
    env["GENERATION_STUDIO_DATABASE_URL"] = "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"
    completed = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", "upgrade", "0051_h3_refmod:head", "--sql"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    sql = completed.stdout
    assert sql.count("candidate = 'local_media' AND TRUE") == 1
    assert sql.count("candidate = 'local_image_tool' AND TRUE") == 1
    assert "0053_merge_image_transform_tools" in sql
