from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0056_strict_prompt_snapshots_and_character_swap_reset.py"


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


def test_migration_is_chained_and_snapshot_contract_is_strict() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0056_strict_prompt_snapshots_and_character_swap_reset"' in source
    assert 'down_revision: str | None = "0055_prompt_asset_family"' in source
    assert "jsonb_typeof(request_json) <> 'object'" in source
    assert "jsonb_typeof(d.input_json) <> 'object'" in source
    assert "request_json->>'purpose' IS DISTINCT FROM purpose" in source
    assert "d.input_json->>'purpose' IS DISTINCT FROM j.purpose" in source
    assert "draft has no scoped prompt job" in source
    assert "request_json purpose is missing or null" in source
    assert "input_json purpose is missing or null" in source
    assert "_validate_prompt_snapshots" in source
    assert "update llm_prompt_generation_jobs" not in source.lower()
    assert "update llm_prompt_drafts" not in source.lower()


def test_character_swap_purge_is_scoped_and_fk_ordered() -> None:
    source = MIGRATION.read_text(encoding="utf-8").lower()
    assert "pipeline_preset_id' = 'ppl_h3_character_swap_v1" in source
    assert '_plan_targets = "_0056_character_swap_plan_targets"' in source
    assert "current_revision_id = null" in source

    # Applications/jobs must be removed before revisions, and revisions must
    # be removed before previews/plans.  Generic Prompt/Core lineage is not a
    # target of this clean-break migration.
    assert source.index("delete from h3_applications") < source.index("delete from h3_plan_jobs")
    assert source.index("delete from h3_plan_jobs") < source.index("delete from h3_revisions")
    assert source.index("delete from h3_revisions") < source.index("delete from h3_previews")
    assert source.index("delete from h3_previews") < source.index("delete from h3_plans")
    assert "delete from llm_prompt_generation_jobs" not in source
    assert "delete from llm_prompt_drafts" not in source
    assert "delete from runs" not in source
    assert "delete from assets" not in source
    assert "j.base_revision_id" in source
    assert "surviving h3 job uses target base revision" in source
    assert source.index("surviving h3 job uses target base revision") < source.index("delete from h3_plan_jobs")


def test_upgrade_offline_sql_contains_strict_guards_and_scoped_purge() -> None:
    sql = _offline_alembic(
        "upgrade",
        "0055_prompt_asset_family:0056_strict_prompt_snapshots_and_character_swap_reset",
    )
    assert "jsonb_typeof(request_json) <> 'object'" in sql
    assert "jsonb_typeof(d.input_json) <> 'object'" in sql
    assert "draft has no scoped prompt job" in sql
    assert "request_json purpose is missing or null" in sql
    assert "input_json purpose is missing or null" in sql
    assert "update llm_prompt_generation_jobs" not in sql
    assert "update llm_prompt_drafts" not in sql
    assert "_0056_character_swap_plan_targets" in sql
    assert "workflow_controls_json->>'pipeline_preset_id' = 'ppl_h3_character_swap_v1'" in sql
    assert "delete from h3_applications" in sql
    assert "delete from h3_plan_jobs" in sql
    assert "j.base_revision_id" in sql
    assert "surviving h3 job uses target base revision" in sql
    assert "delete from h3_revisions" in sql
    assert "delete from h3_validations" in sql
    assert "delete from h3_previews" in sql
    assert "delete from h3_plans" in sql


def test_downgrade_offline_sql_fails_closed_for_irreversible_data_purge() -> None:
    sql = _offline_alembic(
        "downgrade",
        "0056_strict_prompt_snapshots_and_character_swap_reset:0055_prompt_asset_family",
    )
    assert "0056 downgrade is unsupported" in sql
    assert "cannot be restored" in sql
    assert "delete from" not in sql
