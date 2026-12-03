"""0059相当の合成auth baselineから0060/0061のupgrade/downgradeを実行する。"""

import importlib.util
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import MetaData, Table, inspect, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine


@pytest.mark.asyncio
async def test_postgres_companion_migration_roundtrip():
    url = os.environ.get("COMPANION_SYNTHETIC_DATABASE_URL")
    if not url:
        pytest.skip("隔離PostgreSQL専用のmigration検証")
    parsed = make_url(url)
    assert parsed.host == "127.0.0.1" and parsed.port == 56739 and parsed.database == "companion_synthetic"
    url = parsed.set(database="companion_migration_synthetic")
    engine = create_async_engine(url)
    from generation_studio.models import Base

    baseline = MetaData()
    for name in ("principals", "workspaces", "projects", "refresh_token_families"):
        Base.metadata.tables[name].to_metadata(baseline)
    path = Path(__file__).parents[2] / "db/migrations/versions/0060_companion_session_binding.py"
    spec = importlib.util.spec_from_file_location("companion_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    cancel_path = path.with_name("0061_companion_external_cancel.py")
    cancel_spec = importlib.util.spec_from_file_location("companion_cancel_migration", cancel_path)
    cancel_migration = importlib.util.module_from_spec(cancel_spec)
    cancel_spec.loader.exec_module(cancel_migration)

    def verify(db):
        baseline.create_all(db)
        context = MigrationContext.configure(db)
        with Operations.context(context):
            if "companion_session_bindings" in inspect(db).get_table_names():
                migration.downgrade()
            migration.upgrade()
            names = inspect(db).get_table_names()
            assert "companion_connections" in names and "companion_session_bindings" in names
            assert len(inspect(db).get_foreign_keys("companion_session_bindings")) == 2
            assert inspect(db).get_unique_constraints("companion_connections")[0]["column_names"] == ["principal_id"]
            db.execute(baseline.tables["principals"].insert().values(id="prn_migration_synthetic", display_name="合成", principal_type="service"))
            db.execute(baseline.tables["workspaces"].insert().values(id="wsp_migration_synthetic", name="合成"))
            db.execute(baseline.tables["projects"].insert().values(id="prj_migration_synthetic", workspace_id="wsp_migration_synthetic", name="合成"))
            old_table = Table("companion_connections", MetaData(), autoload_with=db)
            db.execute(old_table.insert().values(id="cnx_migration_synthetic", client_id="cinegraph",
                       principal_id="prn_migration_synthetic", workspace_id="wsp_migration_synthetic", project_id="prj_migration_synthetic",
                       proof_hash="0" * 64, preset_pins={"pst_migration_synthetic": "psr_migration_synthetic"}, credential_version=1, rate_count=0,
                       expires_at=datetime.now(UTC) + timedelta(days=1)))
            old = dict(db.execute(select(old_table)).mappings().one())
            cancel_migration.upgrade()
            upgraded = Table("companion_connections", MetaData(), autoload_with=db)
            current = dict(db.execute(select(upgraded)).mappings().one())
            assert current.pop("contract_version") == "cinegraph-workbench-session/1"
            assert current == old
            cancel_migration.downgrade()
            assert "contract_version" not in {x["name"] for x in inspect(db).get_columns("companion_connections")}
            cancel_migration.upgrade()
            assert "contract_version" in {x["name"] for x in inspect(db).get_columns("companion_connections")}
            cancel_migration.downgrade()
            migration.downgrade()
            assert "companion_connections" not in inspect(db).get_table_names()
            migration.upgrade()
            assert "companion_connections" in inspect(db).get_table_names()
            migration.downgrade()
            # 繰り返し実行できるよう合成baselineのfixture行も片付ける。
            db.execute(baseline.tables["projects"].delete())
            db.execute(baseline.tables["workspaces"].delete())
            db.execute(baseline.tables["principals"].delete())

    try:
        async with engine.begin() as db:
            await db.run_sync(verify)
    finally:
        await engine.dispose()
