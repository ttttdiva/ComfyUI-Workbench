from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0057_final_character_swap_contract_reset.py"


def _offline_alembic(*args: str) -> str:
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "packages"),
        "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio",
    }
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


def test_migration_is_chained_and_has_no_snapshot_or_additive_logic() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0057_final_character_swap_contract_reset"' in source
    assert (
        'down_revision: str | None = "0056_strict_prompt_snapshots_and_character_swap_reset"'
        in source
    )

    lowered = source.lower()
    assert "request_json" not in lowered
    assert "input_json" not in lowered
    assert "_validate_prompt_snapshots" not in lowered
    assert "alter table" not in lowered
    assert "delete from llm_prompt_generation_jobs" not in lowered
    assert "delete from llm_prompt_drafts" not in lowered
    assert "delete from runs" not in lowered
    assert "delete from assets" not in lowered


def test_character_swap_purge_is_exactly_scoped_and_fk_ordered() -> None:
    source = MIGRATION.read_text(encoding="utf-8").lower()
    assert "jsonb_typeof(workflow_controls_json) = 'object'" in source
    assert "workflow_controls_json->>'pipeline_preset_id' = 'ppl_h3_character_swap_v1'" in source
    assert '_plan_targets = "_0057_character_swap_plan_targets"' in source
    assert '_revision_targets = "_0057_character_swap_revision_targets"' in source
    assert '_preview_targets = "_0057_character_swap_preview_targets"' in source
    assert "set current_revision_id = null" in source

    assert source.index("delete from h3_applications") < source.index("delete from h3_plan_jobs")
    assert source.index("delete from h3_plan_jobs") < source.index("delete from h3_revisions")
    assert source.index("delete from h3_revisions") < source.index("delete from h3_previews")
    assert source.index("delete from h3_previews") < source.index("delete from h3_plans")


def test_non_target_fk_guards_cover_all_revision_paths_before_deletes() -> None:
    source = MIGRATION.read_text(encoding="utf-8").lower()
    for message in (
        "surviving plan points to target revision",
        "surviving h3 job reuses target revision",
        "surviving h3 job uses target base revision",
        "surviving revision references target revision",
        "surviving revision references target preview",
    ):
        assert message in source
        assert source.index(message) < source.index("delete from h3_plan_jobs")

    assert "j.reuse_source_revision_id" in source
    assert "j.base_revision_id" in source
    assert "r.parent_revision_id" in source
    assert "r.reuse_source_revision_id" in source
    assert "r.preview_id" in source


def test_upgrade_offline_sql_contains_scoped_purge_and_fk_guards() -> None:
    sql = _offline_alembic(
        "upgrade",
        "0056_strict_prompt_snapshots_and_character_swap_reset:0057_final_character_swap_contract_reset",
    )
    assert "_0057_character_swap_plan_targets" in sql
    assert "workflow_controls_json->>'pipeline_preset_id' = 'ppl_h3_character_swap_v1'" in sql
    assert "surviving h3 job reuses target revision" in sql
    assert "surviving h3 job uses target base revision" in sql
    assert "delete from h3_applications" in sql
    assert "delete from h3_plan_jobs" in sql
    assert "delete from h3_validations" in sql
    assert "delete from h3_revisions" in sql
    assert "delete from h3_previews" in sql
    assert "delete from h3_plans" in sql
    assert "delete from llm_prompt_generation_jobs" not in sql
    assert "delete from llm_prompt_drafts" not in sql
    assert "delete from runs" not in sql
    assert "delete from assets" not in sql


def test_downgrade_offline_sql_fails_closed_without_restore_or_delete() -> None:
    sql = _offline_alembic(
        "downgrade",
        "0057_final_character_swap_contract_reset:0056_strict_prompt_snapshots_and_character_swap_reset",
    )
    assert "0057 downgrade is unsupported" in sql
    assert "cannot be restored" in sql
    assert "delete from" not in sql
