from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from generation_studio.models import Asset

ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = ROOT / "db" / "migrations" / "versions"


def test_asset_has_scope_unique_key_for_composite_foreign_keys() -> None:
    constraint = next(
        (item for item in Asset.__table__.constraints if getattr(item, "name", None) == "uq_assets_scope_id"),
        None,
    )
    assert constraint is not None
    assert tuple(column.name for column in constraint.columns) == ("workspace_id", "project_id", "id")


def test_foundation_revision_uses_historical_allowlist() -> None:
    source = (MIGRATIONS / "0001_foundation.py").read_text(encoding="utf-8")
    assert "_FOUNDATION_TABLES" in source
    assert "tables=[Base.metadata.tables[name] for name in _FOUNDATION_TABLES]" in source
    assert "Base.metadata.create_all(bind=bind, checkfirst=True)" not in source
    assert 'DROP TABLE IF EXISTS "{table}" CASCADE' in source


def test_core_image_downgrade_uses_historical_allowlist() -> None:
    source = (MIGRATIONS / "0002_core_image.py").read_text(encoding="utf-8")
    assert "_CORE_TABLES" in source
    assert 'DROP TABLE IF EXISTS "{table}" CASCADE' in source
    assert "Base.metadata.drop_all" not in source


def test_minimax_h3_v2_downgrade_preserves_legacy_provider_ids() -> None:
    """0033 must reject only data that the 0032 schema cannot represent."""

    source = (MIGRATIONS / "0033_minimax_h3_v2_remote_video.py").read_text(encoding="utf-8")
    assert 'revision: str = "0033_minimax_h3_v2_remote_video"' in source
    assert 'down_revision: str | None = "0032_project_create_idempotency"' in source

    downgrade = source.split("def downgrade()", 1)[1]
    # Remote-video lineage is represented both on the Run request and on the
    # immutable execution manifest, so either form must fail closed.
    assert "request_json->>'executor_kind' = 'remote_video'" in downgrade
    assert "FROM execution_manifests WHERE executor_kind = 'remote_video'" in downgrade
    # PC-B lifecycle receipts are new columns; any persisted value cannot be
    # represented by 0032 and therefore blocks the narrowing downgrade.
    assert "provider_generation_state IS NOT NULL" in downgrade
    assert "provider_next_reconcile_at IS NOT NULL" in downgrade
    assert "length(provider_generation_id) > 160" in downgrade
    # A legacy non-remote run may retain a short provider id.  Guard against
    # regressing to the old (overly broad) provider_generation_id IS NOT NULL
    # rejection while retaining the explicit >160 bound above.
    assert "IF EXISTS (SELECT 1 FROM runs WHERE provider_generation_id IS NOT NULL\n        OR provider_generation_state" not in downgrade
    assert "_replace_manifest_constraints(include_remote_video=True)" in downgrade


def test_minimax_h3_v2_upgrade_and_downgrade_offline_sql_are_postgres_gated() -> None:
    """The revision remains SQL-renderable without requiring a live PG instance."""

    upgrade_sql = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-c",
            "db/migrations/alembic.ini",
            "upgrade",
            "0032_project_create_idempotency:0033_minimax_h3_v2_remote_video",
            "--sql",
        ],
        cwd=ROOT,
        env={**os.environ, "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert upgrade_sql.returncode == 0, upgrade_sql.stderr
    rendered = upgrade_sql.stdout.lower()
    assert "provider_generation_state" in rendered
    assert "provider_next_reconcile_at" in rendered
    assert "remote_video" in rendered

    downgrade_sql = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-c",
            "db/migrations/alembic.ini",
            "downgrade",
            "0033_minimax_h3_v2_remote_video:0032_project_create_idempotency",
            "--sql",
        ],
        cwd=ROOT,
        env={**os.environ, "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert downgrade_sql.returncode == 0, downgrade_sql.stderr
    rendered_down = downgrade_sql.stdout.lower()
    assert "request_json->>'executor_kind' = 'remote_video'" in rendered_down
    assert "length(provider_generation_id) > 160" in rendered_down
    # Keep the historical remote_video manifest contract when dropping only
    # the PC-B lifecycle columns.
    assert "'comfy','remote_image','remote_video'" in rendered_down


def test_version_table_bridge_precedes_long_0006_revision() -> None:
    bridge = (MIGRATIONS / "0005a_alembic_version_width.py").read_text(encoding="utf-8")
    snapshot = (MIGRATIONS / "0006_prompt_revision_snapshot_repair.py").read_text(encoding="utf-8")
    assert 'revision: str = "0005a_alembic_version_width"' in bridge
    assert 'down_revision: str | None = "0005_atomic_confirm_and_lineage"' in bridge
    assert "VARCHAR(128)" in bridge
    assert 'down_revision: str | None = "0005a_alembic_version_width"' in snapshot
    downgrade_source = bridge.split("def downgrade()", 1)[1]
    assert "no-op" in downgrade_source.lower()
    assert "ALTER TABLE alembic_version" not in downgrade_source


def test_h3_forward_lineage_constraints_are_catalog_guarded() -> None:
    source = (MIGRATIONS / "0007_h3_assistant.py").read_text(encoding="utf-8")
    assert "pg_constraint" in source
    assert "c.conrelid = format('%I.%I', current_schema(), '{table}')::regclass" in source
    assert "pg_get_constraintdef" in source
    assert "DROP CONSTRAINT {name}" in source
    for name in ("fk_h3_job_plan", "fk_h3_job_reuse_revision", "fk_h3_plan_current_revision"):
        assert f'"{name}"' in source
    assert "ALTER TABLE h3_plan_jobs ADD CONSTRAINT fk_h3_job_plan" not in source


def test_asset_scope_key_guard_checks_target_and_columns() -> None:
    source = (MIGRATIONS / "0015_asset_scope_key.py").read_text(encoding="utf-8")
    assert "c.conrelid = format('%I.%I', current_schema(), 'assets')::regclass" in source
    assert "pg_get_constraintdef" in source
    assert "unique (workspace_id, project_id, id)" in source.lower()
    assert "DROP CONSTRAINT uq_assets_scope_id" in source


def test_head_offline_sql_contains_scope_key_and_version_bridge() -> None:
    env = dict(os.environ)
    env["GENERATION_STUDIO_DATABASE_URL"] = "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", "upgrade", "head", "--sql"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    sql = result.stdout.lower()
    assert "uq_assets_scope_id" in sql
    assert "alembic_version" in sql and "varchar(128)" in sql
    assert "0005a_alembic_version_width" in sql
    assert "0015_asset_scope_key" in sql
    assert "0052_image_tools" in sql
    assert "local_image_tool" in sql


def test_head_to_base_offline_downgrade_is_cycle_safe() -> None:
    env = dict(os.environ)
    env["GENERATION_STUDIO_DATABASE_URL"] = "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-c",
            "db/migrations/alembic.ini",
            "downgrade",
            "head:base",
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
    assert 'drop table if exists "character_identity_versions" cascade' in sql
    assert 'drop table if exists "patterns" cascade' in sql


def test_canvas_prompt_asset_media_migration_is_data_only_and_has_safe_downgrade() -> None:
    source = (MIGRATIONS / "0030_canvas_prompt_asset_media.py").read_text(encoding="utf-8")
    assert 'revision: str = "0030_canvas_prompt_asset_media"' in source
    assert 'down_revision: str | None = "0029_h3_prompt_draft_revision_pin"' in source
    assert "SET media = $1" in source
    assert "CREATE TABLE" not in source.upper()
    assert "ADD COLUMN" not in source.upper()
    assert "CREATE INDEX" not in source.upper()
    assert "ambiguous" in source.lower()
    assert "occupied" in source.lower()
    assert "unreferenced" in source.lower()
    downgrade = source.split("def downgrade()", 1)[1]
    assert "documented downgrade is therefore a safe no-op" in downgrade
    assert "UPDATE" not in downgrade.upper()


def test_tag_dictionary_migration_is_additive_and_postgres_gated() -> None:
    source = (MIGRATIONS / "0054_tag_dictionary.py").read_text(encoding="utf-8")
    assert 'revision = "0054_tag_dictionary"' in source
    assert 'down_revision = "0053_merge_image_transform_tools"' in source
    upgrade = source.split("def upgrade()", 1)[1].split("def downgrade()", 1)[0]
    assert "CREATE TABLE tag_dictionary_entries" in upgrade
    assert "ALTER TABLE" not in upgrade
    assert "DROP TABLE IF EXISTS tag_dictionary_entries" in source.split("def downgrade()", 1)[1]
