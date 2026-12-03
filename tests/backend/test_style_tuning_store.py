"""永続SQLの回帰。SQLite doubleと実PostgreSQLの受入を区別する。"""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.style_tuning import StyleTuningError, digest
from generation_studio.style_tuning_service import StyleTuningService
from generation_studio.style_tuning_store import InMemoryStyleTuningStore, PostgresStyleTuningStore
from sqlalchemy import JSON, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.sql.elements import TextClause

from apps.api.style_tuning_routes import TuningCreate, TuningNext, TuningOperation, TuningRate


class SQLiteSession(AsyncSession):
    """構文/JSON decodeだけを変換する。PostgreSQL lock合格証拠にはしない。"""

    async def execute(self, statement, *args, **kwargs):
        if isinstance(statement, TextClause):
            sql = re.sub(r"CAST\((:\w+) AS jsonb\)", r"\1", statement.text)
            sql = sql.replace(" FOR UPDATE", "").replace(
                "updated_at=now()", "updated_at=CURRENT_TIMESTAMP"
            )
            statement = text(sql)
            if sql.lstrip().startswith("SELECT"):
                statement = statement.columns(state_json=JSON)
        return await super().execute(statement, *args, **kwargs)


class Bridge:
    """生成APIに接続しない合成Run double。"""

    def __init__(self):
        self.jobs = {}
        self.calls = 0
        self.drift = False

    async def selection(self, selection_id):
        return {"provider_id": "novelai", "model_label": "Synthetic NAI"}

    async def prepare(self, scope, semantic, seed, consent):
        return {**deepcopy(semantic), "seed": seed, "drift": self.drift}

    def fingerprint(self, prepared):
        return digest({key: value for key, value in prepared.items() if key != "seed"})

    def compose(self, prepared, tags):
        return {**deepcopy(prepared), "prompt": prepared["prompt"] + ", " + tags}

    async def lookup(self, scope, *, run_id, key):
        return (
            next((job for job in self.jobs.values() if job["run_id"] == run_id), None)
            if run_id
            else self.jobs.get(key)
        )

    async def enqueue(self, scope, prepared, key):
        self.calls += 1
        self.jobs.setdefault(
            key,
            {
                "run_id": f"run_{len(self.jobs):08d}",
                "status": "succeeded",
                "output_asset_urls": [f"/synthetic/{key}"],
            },
        )
        return self.jobs[key]

    def project(self, job):
        return job


def scope():
    return ScopeContext(
        principal_id="prn_tuningsql0001",
        session_id="ses_tuningsql0001",
        workspace_id="wsp_tuningsql0001",
        project_id="prj_tuningsql0001",
        role=MembershipRole.OWNER,
    )


def request():
    return TuningCreate(
        catalog={
            "candidates": [
                {"artist_id": "a", "tag": "alpha", "region": "flat"},
                {"artist_id": "b", "tag": "beta", "region": "ink"},
            ]
        },
        image_request={
            "prompt": "ceramic cup",
            "image_model_selection_id": "ims_synthetic0001",
            "seed": 7,
        },
        idempotency_key="sql-session-01",
    )


async def create_tables(connection, monkeypatch, *, sqlite):
    await connection.execute(text("CREATE TABLE principals (id varchar(176) PRIMARY KEY)"))
    await connection.execute(
        text(
            "CREATE TABLE projects (workspace_id varchar(176), id varchar(176), PRIMARY KEY(workspace_id,id))"
        )
    )
    migration = import_module("db.migrations.versions.0059_style_tuning")
    statements = []
    monkeypatch.setattr(migration, "op", SimpleNamespace(execute=statements.append))
    migration.upgrade()
    for statement in statements:
        if sqlite:
            statement = statement.replace("DEFAULT now()", "DEFAULT CURRENT_TIMESTAMP")
        await connection.execute(text(statement))
    current = scope()
    await connection.execute(
        text("INSERT INTO principals(id) VALUES (:p)"), {"p": current.principal_id}
    )
    await connection.execute(
        text("INSERT INTO projects(workspace_id,id) VALUES (:w,:p)"),
        {"w": current.workspace_id, "p": current.project_id},
    )


@pytest.fixture
async def sql_store(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tuning.sqlite'}")
    async with engine.begin() as connection:
        await create_tables(connection, monkeypatch, sqlite=True)
    factory = async_sessionmaker(engine, class_=SQLiteSession, expire_on_commit=False)
    try:
        yield PostgresStyleTuningStore(factory), factory, engine
    finally:
        await engine.dispose()


async def test_sql_store_reopen_rating_undo_audit_and_scope(sql_store):
    store, factory, engine = sql_store
    bridge = Bridge()
    current = scope()
    service = StyleTuningService(store, bridge)
    state = await service.create(current, request())
    sid = state["session_id"]
    first = TuningNext(
        expected_revision=state["revision"],
        idempotency_key="sql-next-01",
        accept_metered_generation=True,
    )
    state = await service.next(current, sid, first)
    assert bridge.calls == 2
    rate = TuningRate(
        expected_revision=state["revision"],
        idempotency_key="sql-rate-01",
        pair_id=state["current_pair"]["pair_id"],
        left=5,
        right=1,
    )
    state = await service.rate(current, sid, rate)
    await engine.dispose()
    reopened = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
    assert await reopened.get(current, sid) == state
    assert (await reopened.next(current, sid, first))["revision"] == state["revision"]
    assert bridge.calls == 2
    state = await reopened.undo(
        current,
        sid,
        TuningOperation(expected_revision=state["revision"], idempotency_key="sql-undo-01"),
    )
    assert state["rated_count"] == 0 and state["current_pair"]["status"] == "ready"
    private = await store.get(current, sid)
    assert [entry["action"] for entry in private["audit"]] == ["rate", "undo"]
    assert private["audit"][0]["ratings"] == {"left": 5, "right": 1}
    assert private["image_request"]["accept_metered_generation"] is False
    for key in ("workspace_id", "project_id", "principal_id"):
        foreign = current.model_copy(update={key: "foreign_scope"})
        assert await store.list(foreign) == []
        with pytest.raises(StyleTuningError, match="見つかりません"):
            await store.get(foreign, sid)
    before = await store.get(current, sid)
    with pytest.raises(RuntimeError):
        async with store.locked(current, sid) as value:
            value["title"] = "transaction must rollback"
            raise RuntimeError("rollback")
    assert await store.get(current, sid) == before


async def test_fixed_snapshot_drift_rejects_before_new_run():
    bridge = Bridge()
    service = StyleTuningService(InMemoryStyleTuningStore(), bridge)
    current = scope()
    state = await service.create(current, request())
    sid = state["session_id"]
    state = await service.next(
        current,
        sid,
        TuningNext(
            expected_revision=state["revision"],
            idempotency_key="drift-next-01",
            accept_metered_generation=True,
        ),
    )
    state = await service.rate(
        current,
        sid,
        TuningRate(
            expected_revision=state["revision"],
            idempotency_key="drift-rate-01",
            pair_id=state["current_pair"]["pair_id"],
            left=4,
            right=3,
        ),
    )
    bridge.drift = True
    with pytest.raises(StyleTuningError) as error:
        await service.next(
            current,
            sid,
            TuningNext(
                expected_revision=state["revision"],
                idempotency_key="drift-next-02",
                accept_metered_generation=True,
            ),
        )
    assert error.value.code == "tuning_fixed_changed"
    assert bridge.calls == 2
    assert (await service.get(current, sid))["revision"] == state["revision"]


async def test_live_postgres_lock_restart_and_scope(monkeypatch):
    """専用schemaのみを使う任意の実PG受入。既存project/tableには書き込まない。"""
    url = os.getenv("GENERATION_STUDIO_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("実PostgreSQL URL未設定。SQLite結果をPG lock受入に代用しない。")
    schema = "style_tuning_qa_" + uuid.uuid4().hex
    admin = create_async_engine(url)
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await create_tables(connection, monkeypatch, sqlite=False)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        bridge = Bridge()
        one = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
        two = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
        current = scope()
        state = await one.create(current, request())
        sid = state["session_id"]
        result = await asyncio.gather(
            *[
                service.next(
                    current,
                    sid,
                    TuningNext(
                        expected_revision=state["revision"],
                        idempotency_key=f"pg-concurrent-{index}",
                        accept_metered_generation=True,
                    ),
                )
                for index, service in enumerate((one, two))
            ],
            return_exceptions=True,
        )
        assert (
            sum(
                isinstance(value, StyleTuningError) and value.code == "tuning_stale"
                for value in result
            )
            == 1
        )
        assert bridge.calls == 2
        current_state = await one.get(current, sid)
        await engine.dispose()
        restarted = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
        assert await restarted.get(current, sid) == current_state
        with pytest.raises(StyleTuningError) as denied:
            await restarted.get(current.model_copy(update={"project_id": "prj_foreignpg0001"}), sid)
        assert denied.value.status == 404
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()


async def test_atlas_source_is_resolved_server_side_and_persisted():
    class Atlas:
        async def catalog(self, current, import_id):
            assert current == scope() and import_id == "atlas_" + "a" * 40
            return {
                "catalog": request().catalog.model_dump(mode="json", by_alias=True),
                "provenance": {
                    "source_url": "https://booruatlas.b-cdn.net/",
                    "dataset_sha256": "b" * 64,
                },
            }

    store = InMemoryStyleTuningStore()
    service = StyleTuningService(store, Bridge(), atlas_imports=Atlas())
    payload = request().model_copy(update={"atlas_import_id": "atlas_" + "a" * 40})
    state = await service.create(scope(), payload)
    assert state["catalog_provenance"]["dataset_sha256"] == "b" * 64
    private = await store.get(scope(), state["session_id"])
    assert private["catalog_provenance"] == state["catalog_provenance"]
    mismatched = payload.model_dump(mode="json")
    mismatched["catalog"]["candidates"][0]["tag"] = "changed_artist"
    mismatched["idempotency_key"] = "mismatched-atlas-01"
    with pytest.raises(StyleTuningError) as error:
        await service.create(scope(), TuningCreate.model_validate(mismatched))
    assert error.value.code == "tuning_catalog_changed"


async def test_workspace_catalog_reuses_artists_without_inventing_regions():
    from generation_studio.style_tuning_catalog import workspace_artist_catalog

    class Dictionary:
        async def list_entries(self, current, **kwargs):
            assert kwargs == {"query": "", "category": "artist", "limit": 500, "offset": 0}
            return [
                {"name": "alpha_name"},
                {"name": "beta"},
                {"name": "alpha name"},
                {"name": "https://evil.test"},
            ], 4

    result = await workspace_artist_catalog(Dictionary(), scope())
    assert result["total"] == 4 and result["excluded_count"] == 2
    assert len(result["catalog"]["candidates"]) == 2
    assert {row["region"] for row in result["catalog"]["candidates"]} == {"未分類"}
