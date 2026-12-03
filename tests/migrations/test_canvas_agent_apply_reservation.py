from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from generation_studio.models import EditProposalRecord

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0031_canvas_agent_apply_reservation.py"
OPENAPI = ROOT / "packages" / "contracts" / "openapi.yaml"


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


def test_edit_proposal_model_persists_apply_reservation_status() -> None:
    constraint = next(
        item
        for item in EditProposalRecord.__table__.constraints
        if item.name == "ck_assistant_proposal_status"
    )
    assert str(constraint.sqltext) == "status IN ('proposed','applying','applied','discarded')"


def test_apply_reservation_migration_widens_check_and_fails_closed_on_downgrade() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0031_canvas_agent_apply_reservation"' in source
    assert 'down_revision: str | None = "0030_canvas_prompt_asset_media"' in source
    assert "_CONSTRAINT = \"ck_assistant_proposal_status\"" in source
    assert "op.drop_constraint(_CONSTRAINT, _TABLE, type_=\"check\")" in source
    assert "op.create_check_constraint(_CONSTRAINT, _TABLE, _APPLY_STATUS_SQL)" in source
    assert "status = 'applying'" in source
    assert "refusing to downgrade Canvas Agent apply reservation" in source
    # The downgrade must inspect in-flight rows before dropping the widened
    # check; it must never silently reinterpret a reservation as applied.
    downgrade = source.split("def downgrade()", 1)[1]
    assert downgrade.index("SELECT count(*)") < downgrade.index("op.drop_constraint")
    assert "_LEGACY_STATUS_SQL" in downgrade


def test_apply_reservation_migration_offline_sql_contains_forward_and_safe_reverse_checks() -> None:
    upgrade_sql = _offline_alembic(
        "upgrade",
        "0030_canvas_prompt_asset_media:0031_canvas_agent_apply_reservation",
    )
    assert "drop constraint ck_assistant_proposal_status" in upgrade_sql
    assert "status in ('proposed','applying','applied','discarded')" in upgrade_sql

    downgrade_sql = _offline_alembic(
        "downgrade",
        "0031_canvas_agent_apply_reservation:0030_canvas_prompt_asset_media",
    )
    assert "drop constraint ck_assistant_proposal_status" in downgrade_sql
    assert "status in ('proposed','applied','discarded')" in downgrade_sql


def test_canvas_agent_openapi_exposes_apply_reservation_status() -> None:
    yaml = pytest.importorskip("yaml")
    document = yaml.safe_load(OPENAPI.read_text(encoding="utf-8"))
    schemas = document["components"]["schemas"]

    assert "applying" in schemas["CanvasAgentProposal"]["properties"]["status"]["enum"]
    for schema_name in ("CanvasAgentPlan", "CanvasAgentJob"):
        status = schemas[schema_name]["properties"]["proposal_status"]["enum"]
        assert "applying" in status
