"""DB DDLの静的契約。実PostgreSQLのtransaction検証とは区別する。"""

from pathlib import Path

from generation_studio.models import PrevisVideoSessionRecord, PrevisVideoStageRecord
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable


def test_scoped_stage_foreign_keys_and_no_private_queue():
    table = PrevisVideoStageRecord.__table__
    sql = str(CreateTable(table).compile(dialect=postgresql.dialect()))
    for target in (
        "runs",
        "output_versions",
        "previs_video_sessions",
        "previs_video_stages",
    ):
        assert f"REFERENCES {target}" in sql
    assert "workspace_id, project_id, run_id" in sql
    for name in (
        "lease_owner",
        "lease_expires_at",
        "fencing_token",
        "provider_api_key",
        "status",
    ):
        assert name not in table.columns
    assert "snapshot_json" in table.columns


def test_session_scope_idempotency_and_migration_parent():
    table = PrevisVideoSessionRecord.__table__
    sql = str(CreateTable(table).compile(dialect=postgresql.dialect()))
    assert "UNIQUE (principal_id, workspace_id, project_id, idempotency_key)" in sql
    assert "CHECK (revision > 0)" in sql
    migration = (
        Path(__file__).parents[2] / "db/migrations/versions/0063_previs_video.py"
    )
    text = migration.read_text(encoding="utf-8")
    assert 'down_revision = "0062_companion_video"' in text
    assert "api_key" not in text
    assert 'op.drop_table("assets")' not in text
