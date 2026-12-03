"""専用CI Postgresでmigration・revision lock・restart耐久性を検証する。"""
import asyncio
import os
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from generation_studio.h3_production import ProductionError
from generation_studio.h3_production_service import ProductionService
from generation_studio.h3_production_store import PostgresProductionStore
from generation_studio.models import Principal, Project, Workspace
from generation_studio.repository import PostgresRunStore
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from tests.h3_production.test_production import command
from tests.h3_production.test_production import (
    h as h,  # noqa: PLC0414 -- pytest fixtureを明示的に再公開する
)


async def test_postgres_migration_and_durable_scoped_documents(h):
    url = os.environ.get("H3_PRODUCTION_TEST_DATABASE_URL")
    if not url:
        pytest.skip("専用CI Postgres URL未設定。offline SQLとは別の検証。")
    pytest.importorskip("asyncpg")
    schema = "h3_ci_" + uuid4().hex
    admin = create_async_engine(url)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with engine.begin() as connection:
            def migrate(sync_connection):
                context = MigrationContext.configure(sync_connection)
                with Operations.context(context):
                    revisions = list(ScriptDirectory.from_config(Config("db/migrations/alembic.ini")).walk_revisions())
                    for revision in reversed(revisions):
                        revision.module.upgrade()
            await connection.run_sync(migrate)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        scope = h.scope
        async with factory() as session, session.begin():
            session.add(Principal(id=scope.principal_id, display_name="H3 CI"))
            session.add(Workspace(id=scope.workspace_id, name="H3 CI"))
            await session.flush()
            session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name="H3 CI"))
        doc = {"id":"h3prod_"+"a"*32,"kind":"production","revision":1,"title":"永続化",
            "_create_digest":"b"*64,"updated_at":"2026-09-13T00:00:00Z"}
        store = PostgresProductionStore(factory)
        assert (await store.create(scope,doc))["revision"] == 1
        assert (await store.create(scope,doc))["id"] == doc["id"]
        async with store.locked(scope,doc["id"]) as tx:
            tx.document.update(revision=2,title="改訂")
            tx.reserve("intent-test-0001", {"revision":1}, kind="save",response={"revision":2})
        reopened = PostgresProductionStore(factory)
        assert (await reopened.get(scope,doc["id"]))["title"] == "改訂"
        assert (await reopened.get(scope,doc["id"],1))["title"] == "永続化"
        async with reopened.locked(scope,doc["id"]) as tx:
            assert len(tx.operations)==1
            assert tx.operations[0]["response"] == {"revision":2}
        assert await reopened.list(scope.model_copy(update={"principal_id":"prn_otherowner"}),"production") == []
        for changed in ({"principal_id": "prn_otherowner"}, {"project_id": "prj_otherproject"}, {"workspace_id": "wsp_otherworkspace"}):
            with pytest.raises(ProductionError, match="見つかりません"):
                await reopened.get(scope.model_copy(update=changed), doc["id"])
        async def revise(title):
            async with reopened.locked(scope, doc["id"]) as tx:
                if tx.document["revision"] != 2:
                    raise ProductionError("revision_conflict", "revision conflict")
                await asyncio.sleep(0.02)
                tx.document.update(revision=3, title=title)
        results = await asyncio.gather(revise("first"), revise("second"), return_exceptions=True)
        assert sum(result is None for result in results) == 1
        assert sum(isinstance(result, ProductionError) for result in results) == 1
        await engine.dispose()
        assert (await PostgresProductionStore(factory).get(scope, doc["id"]))["revision"] == 3
        with pytest.raises(IntegrityError):
            await reopened.create(scope, {**doc, "id": "h3ref_" + "c"*32, "kind": "reference", "asset_id": "ast_missing0000"})
        with pytest.raises(IntegrityError):
            async with reopened.locked(scope, doc["id"]) as tx:
                tx.reserve("missing-run-key", {}, kind="command", run_id="run_missing0000")
        async with reopened.locked(scope, doc["id"]) as tx:
            assert all(op["key"] != "missing-run-key" for op in tx.operations)
        runs = PostgresRunStore(factory)
        service = ProductionService(reopened, runs, h.service.registry, h.adapter, profiles=h.profiles)
        production = await service.save(scope, None, h.request)
        submitted = await service.submit(scope, production["id"], command(h))
        replayed = await service.submit(scope, production["id"], command(h))
        assert submitted["runs"][0]["run_id"] == replayed["runs"][0]["run_id"]
        run = await runs.get_run(scope, submitted["runs"][0]["run_id"])
        assert run.request_json["seed"] == 2**64 - 1
        assert run.request_json["h3_production"]["scenes"][0]["seed"] == "18446744073709551615"
        await engine.dispose()
        restored = await ProductionService(PostgresProductionStore(factory), PostgresRunStore(factory), h.service.registry, h.adapter, profiles=h.profiles).get(scope, production["id"])
        assert restored["published"] and len(restored["runs"]) == 1
        # The lifecycle tables are intentionally not present in this feature.
        async with engine.connect() as connection:
            names = (await connection.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema=:schema AND table_name LIKE 'h3_production%'"),{"schema":schema})).scalars().all()
            assert set(names)=={"h3_production_documents","h3_production_revisions","h3_production_operations"}
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()
