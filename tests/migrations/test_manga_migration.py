from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from generation_studio.models import PromptGenerationJobRecord


ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0020_manga_plan_purpose.py"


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


def test_manga_plan_is_image_prompt_purpose_and_migration_is_pinned() -> None:
    constraints = {
        item.name: str(item.sqltext)
        for item in PromptGenerationJobRecord.__table__.constraints
        if item.name and hasattr(item, "sqltext")
    }
    assert "manga_plan" in constraints["ck_llm_job_purpose"]
    assert "manga_plan" in constraints["ck_llm_job_media_purpose"]
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0020_manga_plan_purpose"' in source
    assert 'down_revision: str | None = "0019_canvas_workspace"' in source
    assert "cannot downgrade Manga Prompt jobs" in source


def test_manga_migration_offline_upgrade_and_downgrade_are_fail_closed() -> None:
    upgrade = _offline_alembic("upgrade", "0020_manga_plan_purpose")
    assert "manga_plan" in upgrade
    downgrade = _offline_alembic("downgrade", "0020_manga_plan_purpose:0019_canvas_workspace")
    assert "cannot downgrade manga prompt jobs" in downgrade
