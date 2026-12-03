from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from generation_studio.models import (
    Base,
    Canvas,
    CanvasAction,
    CanvasEvent,
    CanvasLayout,
    CanvasRevision,
    ExecutionManifest,
    PromptGenerationJobRecord,
    SkillDefinition,
    SkillVersion,
)

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0019_canvas_workspace.py"
PROMPT_ASSET_MEDIA_MIGRATION = ROOT / "db" / "migrations" / "versions" / "0030_canvas_prompt_asset_media.py"


def _offline_alembic(*args: str) -> str:
    env = dict(os.environ)
    env["GENERATION_STUDIO_DATABASE_URL"] = "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"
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


def test_canvas_skill_models_are_registered_with_scope_and_immutability() -> None:
    expected = {
        "canvases": Canvas,
        "canvas_revisions": CanvasRevision,
        "canvas_layouts": CanvasLayout,
        "canvas_actions": CanvasAction,
        "canvas_events": CanvasEvent,
        "skill_definitions": SkillDefinition,
        "skill_versions": SkillVersion,
    }
    assert all(Base.metadata.tables[name] is model.__table__ for name, model in expected.items())

    revision_constraints = {item.name for item in CanvasRevision.__table__.constraints}
    assert {"uq_canvas_revision_number", "uq_canvas_revision_checksum", "ck_canvas_revision_immutable"} <= revision_constraints
    action_constraints = {item.name for item in CanvasAction.__table__.constraints}
    assert "uq_canvas_action_scope_id" in action_constraints
    skill_constraints = {item.name for item in SkillVersion.__table__.constraints}
    assert {"uq_skill_version_number", "uq_skill_version_content", "ck_skill_version_immutable"} <= skill_constraints

    action_indexes = {item.name for item in CanvasAction.__table__.indexes}
    event_indexes = {item.name for item in CanvasEvent.__table__.indexes}
    assert "ix_canvas_actions_scope_created" in action_indexes
    assert "ix_canvas_events_canvas_sequence" in event_indexes


def test_canvas_migration_revision_chain_and_owned_tables() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0019_canvas_workspace"' in source
    assert 'down_revision: str | None = "0018_h3_director_draft"' in source
    for table in (
        "canvases",
        "canvas_revisions",
        "canvas_layouts",
        "canvas_actions",
        "canvas_events",
        "skill_definitions",
        "skill_versions",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in source
    assert "DROP TABLE IF EXISTS \"{table}\" CASCADE" in source
    assert "immutable BOOLEAN NOT NULL DEFAULT TRUE" in source
    assert "uq_canvas_action_scope_id" in source
    assert "uq_canvas_action_idempotency" in source
    assert "ix_canvas_events_canvas_sequence" in source


def test_prompt_store_accepts_canvas_media_purposes_at_head() -> None:
    constraints = {
        item.name: str(item.sqltext)
        for item in PromptGenerationJobRecord.__table__.constraints
        if item.name and hasattr(item, "sqltext")
    }
    assert "ck_llm_job_media" in constraints
    assert "ck_llm_job_media_purpose" in constraints
    for value in ("canvas_plan", "text", "image", "video", "audio"):
        assert value in constraints["ck_llm_job_purpose"]
    source = MIGRATION.read_text(encoding="utf-8")
    assert "_upgrade_prompt_canvas_contract" in source
    assert "ck_llm_job_media_purpose" in source
    assert "cannot downgrade Canvas Prompt jobs" in source


def test_remote_video_manifest_contract_is_repaired_at_0019() -> None:
    constraints = {
        item.name: str(item.sqltext)
        for item in ExecutionManifest.__table__.constraints
        if item.name and hasattr(item, "sqltext")
    }
    assert "remote_video" in constraints["ck_execution_manifest_executor_kind"]
    assert "remote_video" in constraints["ck_execution_manifest_executor_refs"]
    source = MIGRATION.read_text(encoding="utf-8")
    assert "_upgrade_remote_video_manifest_contract" in source
    assert "cannot downgrade remote_video manifests" in source


def test_canvas_upgrade_offline_sql_contains_forward_fk_unique_and_indexes() -> None:
    sql = _offline_alembic("upgrade", "0019_canvas_workspace")
    for table in (
        "canvases",
        "canvas_revisions",
        "canvas_layouts",
        "canvas_actions",
        "canvas_events",
        "skill_definitions",
        "skill_versions",
    ):
        assert f"create table if not exists {table}" in sql
    for token in (
        "fk_canvas_current_revision_scope",
        "fk_canvas_revision_parent_scope",
        "uq_canvas_revision_number",
        "uq_canvas_action_scope_id",
        "uq_canvas_action_idempotency",
        "ix_canvases_scope_principal_updated",
        "ix_canvas_events_canvas_sequence",
        "fk_skill_definition_latest_version",
    ):
        assert token in sql
    assert sql.index("uq_canvas_action_scope_id") < sql.index("create table if not exists canvas_events")


def test_canvas_downgrade_0019_to_0018_is_owned_and_reupgrade_safe() -> None:
    sql = _offline_alembic("downgrade", "0019_canvas_workspace:0018_h3_director_draft")
    for table in (
        "canvas_events",
        "canvas_actions",
        "canvas_layouts",
        "canvas_revisions",
        "canvases",
        "skill_versions",
        "skill_definitions",
    ):
        assert f'drop table if exists "{table}" cascade' in sql
    assert 'drop table if exists "h3_director_drafts"' not in sql

    # Every DDL statement is guarded so an interrupted 0019 upgrade can be
    # resumed without duplicate-table/constraint errors.
    source = MIGRATION.read_text(encoding="utf-8").lower()
    assert source.count("create table if not exists") == 7
    assert source.count("create index if not exists") == 7
    assert source.count("_ensure_constraint(") >= 4  # helper + current/action/latest pointer calls


def test_canvas_prompt_asset_media_migration_is_data_only_and_fail_closed() -> None:
    source = PROMPT_ASSET_MEDIA_MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0030_canvas_prompt_asset_media"' in source
    assert 'down_revision: str | None = "0029_h3_prompt_draft_revision_pin"' in source
    for table, job_column in (
        ("llm_system_instructions", "system_instruction_id"),
        ("llm_few_shot_sets", "few_shot_set_id"),
        ("llm_output_formats", "output_format_id"),
    ):
        assert table in source
        assert job_column in source
    assert "canvas_plan" in source and "text" in source and "image" in source
    assert "video" in source and "audio" in source
    # The repair updates only the discriminator.  No table/column/index DDL,
    # asset insert/delete, or FK repointing is permitted in this migration.
    assert "SET media = $1" in source
    assert "CREATE TABLE" not in source.upper()
    assert "ADD COLUMN" not in source.upper()
    assert "CREATE INDEX" not in source.upper()
    assert "DELETE FROM" not in source.upper()
    assert "INSERT INTO" not in source.upper()
    assert "ambiguous legacy Canvas Prompt asset" in source
    assert "unreferenced legacy Canvas Prompt asset" in source
    assert "another legacy asset occupies target" in source
    assert "target" in source and "occupied" in source
    assert "downgrade is therefore a safe no-op" in source
    downgrade = source.split("def downgrade()", 1)[1]
    assert "documented downgrade is therefore a safe no-op" in downgrade
    assert "UPDATE" not in downgrade.upper()


def test_canvas_prompt_asset_media_migration_offline_sql_is_data_only() -> None:
    sql = _offline_alembic(
        "upgrade",
        "0029_h3_prompt_draft_revision_pin:0030_canvas_prompt_asset_media",
    )
    assert "set media = $1" in sql
    assert "llm_system_instructions" in sql
    assert "llm_few_shot_sets" in sql
    assert "llm_output_formats" in sql
    assert "create table" not in sql
    assert "add column" not in sql
    assert "create index" not in sql
    # The nested prospective-collision SQL must contain the Python-expanded
    # purpose literals.  Bare ``image_sql``/``video_sql`` identifiers would be
    # unresolved PL/pgSQL variables at runtime.
    assert "j.purpose in (''canvas_plan'', ''text'', ''image'')" in sql
    assert "j.purpose in (''video'', ''audio'')" in sql
    assert "image_sql" not in sql
    assert "video_sql" not in sql


def test_canvas_prompt_asset_media_downgrade_is_documented_noop() -> None:
    sql = _offline_alembic(
        "downgrade",
        "0030_canvas_prompt_asset_media:0029_h3_prompt_draft_revision_pin",
    )
    assert "0030_canvas_prompt_asset_media" in sql
    assert "set media" not in sql
    assert "delete" not in sql
    assert "drop" not in sql
