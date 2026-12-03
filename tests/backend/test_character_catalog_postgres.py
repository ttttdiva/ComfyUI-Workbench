"""永続化アダプターの transaction 契約。SQLite 試験で実 PostgreSQL 検証を代用しない。"""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from generation_studio.character_catalog import CatalogError, catalog_digest
from generation_studio.character_catalog_import import parse_catalog_import
from generation_studio.character_catalog_postgres import (
    CATALOG_TABLES,
    PostgresCharacterCatalogStore,
    characters,
    memberships,
    metadata,
    previews,
    receipts,
    tag_dictionary,
    works,
)
from generation_studio.domain import MembershipRole, ScopeContext
from sqlalchemy import event, insert, select, update
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateTable


def scope(workspace="wsp_catalog01", principal="prn_catalog01", role=MembershipRole.OWNER):
    return ScopeContext(
        workspace_id=workspace, principal_id=principal, session_id="ses_catalog01", role=role
    )


@pytest.fixture
async def database():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
        await connection.execute(
            insert(metadata.tables["workspaces"]),
            [
                {"id": "wsp_catalog01"},
                {"id": "wsp_catalog02"},
            ],
        )
        await connection.execute(
            insert(metadata.tables["principals"]),
            [
                {"id": "prn_catalog01"},
                {"id": "prn_catalog02"},
            ],
        )
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.fixture
def store(database):
    return PostgresCharacterCatalogStore(database)


def candidate_payload(
    tag="hatsune_miku", name="初音ミク", work="vocaloid", work_name="ボーカロイド", count=800
):
    raw = {
        "source": "danbooru",
        "fetched_at": "2026-10-13T00:00:00Z",
        "work": {"danbooru_tag": work, "name": work_name, "post_count": 900},
        "characters": [
            {
                "danbooru_tag": tag,
                "name": name,
                "ja_aliases": ["ミク"],
                "post_count": count,
                "overlap": 0.9,
            }
        ],
    }
    payload = parse_catalog_import(json.dumps(raw, ensure_ascii=False), "candidate_json")
    assert payload["errors"] == []
    return payload


async def save(store, actor=None, payload=None, *, age=timedelta()):
    actor = actor or scope()
    payload = payload if payload is not None else candidate_payload()
    preview = {
        "preview_id": "ccp_" + uuid4().hex,
        "workspace_id": actor.workspace_id,
        "principal_id": actor.principal_id,
        "created_at": (datetime.now(UTC) - age).isoformat(),
        "checksum": catalog_digest(payload),
        "payload": payload,
    }
    await store.save_preview(actor, preview)
    return preview


async def commit(store, preview, actor=None, *, selected=None, key=None, checksum=None):
    return await store.commit_import(
        actor or scope(),
        preview["preview_id"],
        checksum or preview["checksum"],
        selected
        if selected is not None
        else [row["candidate_id"] for row in preview["payload"]["candidates"]],
        key or "commit-" + uuid4().hex,
    )


async def rows(database, table):
    async with database() as session:
        return list((await session.execute(select(table))).mappings())


async def test_import_query_japanese_scope_and_favorite(store):
    result = await commit(store, await save(store))
    assert result == {
        "imported_works": 1,
        "imported_characters": 1,
        "updated_characters": 0,
        "skipped": 0,
        "replayed": False,
    }
    catalog = await store.list_characters(scope(), query="ミク")
    character = catalog["items"][0]
    assert catalog["total"] == 1
    assert character["name"] == "初音ミク" and character["favorite"] is False
    assert character["character_id"].startswith("ccc_")
    work_id = character["works"][0]["work_id"]
    assert work_id.startswith("ccw_")
    assert (await store.list_works(scope()))["items"][0]["character_count"] == 1
    for query in ("hatsune miku", "hatsune_miku", "ボーカロイド", "vocaloid"):
        assert (await store.list_characters(scope(), query=query))["total"] == 1
    assert (await store.list_characters(scope(), query="%"))["total"] == 0
    assert (await store.list_characters(scope(), favorite=True))["total"] == 0
    changed = await store.set_favorite(scope(), character["character_id"], True)
    assert changed["favorite"] is True
    assert (await store.list_characters(scope(), favorite=True, work_id=work_id))["total"] == 1
    foreign = scope(workspace="wsp_catalog02")
    assert (await store.list_characters(foreign))["total"] == 0
    assert (await store.list_works(foreign))["items"] == []
    for operation in (
        store.get_character(foreign, character["character_id"]),
        store.set_favorite(foreign, character["character_id"], False),
        store.list_characters(foreign, work_id=work_id),
    ):
        with pytest.raises(CatalogError) as error:
            await operation
        assert error.value.status_code == 404
    assert (await store.get_character(scope(), character["character_id"]))["favorite"] is True


async def test_replay_survives_expiry_and_conflicts_do_not_write(store, database):
    preview = await save(store)
    first = await commit(store, preview, key="same-key")
    async with database() as session, session.begin():
        await session.execute(
            update(previews).values(created_at=datetime.now(UTC) - timedelta(days=2))
        )
    replay = await commit(store, preview, key="same-key")
    assert replay == first | {"replayed": True}
    for changes in ({"checksum": "0" * 64}, {"selected": ["candidate_foreign"]}):
        with pytest.raises(CatalogError) as error:
            await commit(store, preview, key="same-key", **changes)
        assert error.value.status_code == 409
    assert len(await rows(database, characters)) == 1
    assert len(await rows(database, receipts)) == 1


@pytest.mark.parametrize(
    "other", [scope(workspace="wsp_catalog02"), scope(principal="prn_catalog02")]
)
async def test_preview_creator_and_workspace_are_scoped(store, database, other):
    preview = await save(store)
    with pytest.raises(CatalogError) as error:
        await commit(store, preview, other)
    assert error.value.status_code == 404
    assert await rows(database, characters) == []
    assert await rows(database, receipts) == []
    with pytest.raises(CatalogError) as error:
        await store.save_preview(other, preview)
    assert error.value.status_code == 404


@pytest.mark.parametrize(
    "case",
    ["expired", "checksum", "empty", "duplicate", "unknown", "errors", "missing_work", "limit"],
)
async def test_invalid_confirmation_is_atomic(store, database, case):
    payload = candidate_payload()
    options = {}
    if case == "errors":
        payload["errors"] = ["不正な入力"]
    elif case == "missing_work":
        payload["works"] = []
    preview = await save(
        store, payload=payload, age=timedelta(days=2) if case == "expired" else timedelta()
    )
    selected = [row["candidate_id"] for row in payload["candidates"]]
    if case == "checksum":
        options["checksum"] = "0" * 64
    elif case == "empty":
        options["selected"] = []
    elif case == "duplicate":
        options["selected"] = selected * 2
    elif case == "unknown":
        options["selected"] = ["candidate_other"]
    elif case == "limit":
        options["selected"] = [f"candidate_{n}" for n in range(5001)]
    with pytest.raises(CatalogError):
        await commit(store, preview, **options)
    for table in (works, characters, memberships, receipts, tag_dictionary):
        assert await rows(database, table) == []


async def test_preview_cannot_be_replaced(store):
    preview = await save(store)
    with pytest.raises(CatalogError):
        await store.save_preview(scope(), preview | {"checksum": "0" * 64})
    assert (await commit(store, preview))["imported_characters"] == 1


async def test_reimport_preserves_curated_fields_and_identities(store, database):
    await commit(store, await save(store))
    original = (await store.list_characters(scope()))["items"][0]
    async with database() as session, session.begin():
        await session.execute(
            update(characters).values(name="手編集名", ja_aliases=["手編集別名"], favorite=True)
        )
        await session.execute(update(works).values(name="手編集作品", category="anime"))
        await session.execute(
            update(tag_dictionary).values(
                aliases=["curated_alias"],
                ja_aliases=["辞書別名"],
                description="手編集の説明",
                related=["related_tag"],
                favorite=True,
            )
        )
    newer = candidate_payload(name="取込の別名", work_name="取込の作品名", count=1200)
    result = await commit(store, await save(store, payload=newer))
    assert result["imported_works"] == result["imported_characters"] == 0
    assert result["updated_characters"] == 1
    current = await store.get_character(scope(), original["character_id"])
    assert current["name"] == "手編集名" and current["ja_aliases"] == ["手編集別名"]
    assert current["favorite"] is True and current["post_count"] == 1200
    assert current["works"][0]["name"] == "手編集作品"
    dictionary_rows = await rows(database, tag_dictionary)
    for row in dictionary_rows:
        assert row["aliases"] == ["curated_alias"] and row["ja_aliases"] == ["辞書別名"]
        assert row["description"] == "手編集の説明" and row["favorite"] is True
        assert row["related"] == ["related_tag"] and row["source"] == "imported"
    assert (
        next(row for row in dictionary_rows if row["name"] == "hatsune_miku")["post_count"] == 1200
    )


@pytest.mark.parametrize(
    "source,status,category",
    [
        ("custom", "active", "custom"),
        ("builtin", "active", "character"),
        ("imported", "deleted", "character"),
        ("imported", "active", "general"),
    ],
)
async def test_existing_unrelated_dictionary_entry_is_untouched(
    store, database, source, status, category
):
    await commit(store, await save(store))
    async with database() as session, session.begin():
        await session.execute(
            update(tag_dictionary)
            .where(tag_dictionary.c.name == "hatsune_miku")
            .values(
                source=source,
                status=status,
                category=category,
                post_count=999,
                favorite=True,
                aliases=["custom_alias"],
                ja_aliases=["特別名"],
                description="説明",
            )
        )
    original = next(
        row for row in await rows(database, tag_dictionary) if row["name"] == "hatsune_miku"
    )
    await commit(store, await save(store, payload=candidate_payload(count=5000)))
    current = next(
        row for row in await rows(database, tag_dictionary) if row["name"] == "hatsune_miku"
    )
    assert current == original


async def test_multiple_works_share_character_without_double_counting(store, database):
    raw = {
        "works": [
            {"id": "w1", "name": "作品一", "tag": "work_one"},
            {"id": "w2", "name": "作品二", "tag": "work_two"},
        ],
        "characters": [
            {
                "id": "c1",
                "workId": "w1",
                "name": "初音ミク",
                "tag": "hatsune_miku",
                "danbooruCount": 100,
            },
            {
                "id": "c2",
                "workId": "w2",
                "name": "初音ミク",
                "tag": "hatsune_miku",
                "danbooruCount": 300,
            },
        ],
    }
    payload = parse_catalog_import(json.dumps(raw, ensure_ascii=False), "legacy_export")
    assert not payload["errors"]
    preview = await save(store, payload=payload)
    result = await commit(store, preview, key="multiwork")
    assert (
        result["imported_works"] == 2
        and result["imported_characters"] == 1
        and result["updated_characters"] == 0
    )
    item = (await store.list_characters(scope()))["items"][0]
    assert len(item["works"]) == 2 and item["post_count"] == 300
    replay = await commit(
        store,
        preview,
        selected=list(reversed([row["candidate_id"] for row in payload["candidates"]])),
        key="multiwork",
    )
    assert replay["replayed"] is True
    result = await commit(store, await save(store, payload=payload))
    assert result["updated_characters"] == 1
    for row in await rows(database, memberships):
        assert len(row["evidence"]["work"]) == len(row["evidence"]["candidate"]) == 1


async def test_legacy_unknown_counts_stay_nullable_and_preserve_known(store, database):
    raw = {
        "works": [{"id": "work1", "name": "ボーカロイド", "tag": "vocaloid"}],
        "characters": [
            {
                "id": "c1",
                "workId": "work1",
                "name": "初音ミク",
                "tag": "hatsune_miku",
                "fav": 5,
                "age": 5,
            }
        ],
    }
    payload = parse_catalog_import(json.dumps(raw, ensure_ascii=False), "legacy_export")
    assert not payload["errors"] and payload["candidates"][0]["post_count"] is None
    await commit(store, await save(store, payload=payload))
    item = (await store.list_characters(scope()))["items"][0]
    assert item["post_count"] is None and item["favorite"] is False
    await commit(store, await save(store, payload=candidate_payload(count=800)))
    await commit(store, await save(store, payload=payload))
    assert (await store.get_character(scope(), item["character_id"]))["post_count"] == 800
    dictionary_rows = await rows(database, tag_dictionary)
    assert (
        next(row for row in dictionary_rows if row["name"] == "hatsune_miku")["post_count"] == 800
    )
    assert next(row for row in dictionary_rows if row["name"] == "vocaloid")["post_count"] == 900


async def test_mid_transaction_failure_rolls_back_catalog_dictionary_and_receipt(
    store, database, monkeypatch
):
    preview = await save(store)
    original = store._merge_dictionary

    async def fail_after_character(session, actor, **kwargs):
        await original(session, actor, **kwargs)
        if kwargs["category"] == "character":
            raise SQLAlchemyError("秘密の SQL /private/path")

    monkeypatch.setattr(store, "_merge_dictionary", fail_after_character)
    with pytest.raises(CatalogError) as error:
        await commit(store, preview)
    assert error.value.status_code == 503
    assert "SQL" not in str(error.value) and "/private" not in str(error.value)
    for table in (works, characters, memberships, receipts, tag_dictionary):
        assert await rows(database, table) == []
    assert len(await rows(database, previews)) == 1
    monkeypatch.setattr(store, "_merge_dictionary", original)
    assert (await commit(store, preview))["imported_characters"] == 1


@pytest.mark.parametrize("role", [MembershipRole.VIEWER, MembershipRole.WORKER])
async def test_read_only_roles_cannot_mutate(store, role):
    preview = await save(store)
    await commit(store, preview)
    actor = scope(role=role)
    character = (await store.list_characters(actor))["items"][0]
    for operation in (
        store.set_favorite(actor, character["character_id"], True),
        store.save_preview(actor, preview),
        commit(store, preview, actor),
    ):
        with pytest.raises(CatalogError) as error:
            await operation
        assert error.value.status_code == 403


async def test_composite_foreign_key_blocks_cross_workspace_membership(store, database):
    await commit(store, await save(store))
    foreign = scope(workspace="wsp_catalog02")
    await commit(store, await save(store, foreign), foreign)
    home_character = (await store.list_characters(scope()))["items"][0]
    foreign_work = (await store.list_works(foreign))["items"][0]
    with pytest.raises(IntegrityError):
        async with database() as session, session.begin():
            await session.execute(
                insert(memberships).values(
                    workspace_id=scope().workspace_id,
                    work_id=foreign_work["work_id"],
                    character_id=home_character["character_id"],
                    evidence={},
                )
            )
    assert len(await rows(database, memberships)) == 2


async def test_dictionary_updates_are_workspace_scoped(store, database):
    foreign = scope(workspace="wsp_catalog02")
    await commit(store, await save(store, foreign), foreign)
    before = list(await rows(database, tag_dictionary))
    await commit(store, await save(store, payload=candidate_payload(count=9999)))
    assert [
        row
        for row in await rows(database, tag_dictionary)
        if row["workspace_id"] == foreign.workspace_id
    ] == before


async def test_postgresql_advisory_locks_are_stable_and_scoped(store):
    session = SimpleNamespace(
        get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name="postgresql")),
        execute=AsyncMock(),
    )
    await store._lock(session, scope(), "one")
    first = [call.args[1]["lock_id"] for call in session.execute.call_args_list]
    assert len(first) == 2 and all(-(2**63) <= value < 2**63 for value in first)
    session.execute.reset_mock()
    await store._lock(session, scope(principal="prn_catalog02"), "two")
    second = [call.args[1]["lock_id"] for call in session.execute.call_args_list]
    assert first[0] == second[0] and first[1] != second[1]
    assert all(
        "pg_advisory_xact_lock" in str(call.args[0]) for call in session.execute.call_args_list
    )


def _catalog_migration():
    path = Path(__file__).resolve().parents[2] / "db/migrations/versions/0064_character_catalog.py"
    spec = importlib.util.spec_from_file_location("catalog_migration_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_postgresql_schema_compiles_and_migration_owns_only_catalog_tables(monkeypatch):
    from sqlalchemy import (
        CheckConstraint,
        Column,
        ForeignKeyConstraint,
        Index,
        MetaData,
        String,
        Table,
        UniqueConstraint,
    )

    # 固定migrationを記録してruntimeとの列・索引・制約整合を検証する。DBは作らない。
    module = _catalog_migration()
    frozen = MetaData()
    Table("workspaces", frozen, Column("id", String(64), primary_key=True))
    Table("principals", frozen, Column("id", String(64), primary_key=True))
    created = []
    dropped = []

    def create_table(name, *args):
        created.append(name)
        return Table(name, frozen, *args)

    def create_index(name, table_name, columns):
        return Index(name, *(frozen.tables[table_name].c[column] for column in columns))

    monkeypatch.setattr(
        module,
        "op",
        SimpleNamespace(
            get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name="postgresql")),
            create_table=create_table,
            create_index=create_index,
            drop_table=dropped.append,
        ),
    )
    module.upgrade()
    assert module.revision == "0064_character_catalog"
    assert module.down_revision == "0063_previs_video"
    assert created == [table.name for table in CATALOG_TABLES]
    assert "tag_dictionary_entries" not in created
    module.downgrade()
    assert dropped == list(reversed(created))
    assert not hasattr(module, "CATALOG_TABLES") and not hasattr(module, "metadata")

    def columns(table):
        return [
            (
                column.name,
                str(column.type.compile(dialect=postgresql.dialect())),
                column.nullable,
                column.primary_key,
                str(column.server_default.arg) if column.server_default is not None else None,
            )
            for column in table.columns
        ]

    def uniques(table):
        return {
            (constraint.name, tuple(column.name for column in constraint.columns))
            for constraint in table.constraints
            if isinstance(constraint, UniqueConstraint)
        }

    def foreign_keys(table):
        return {
            (
                constraint.name,
                tuple(
                    (element.parent.name, element.target_fullname)
                    for element in constraint.elements
                ),
                constraint.ondelete,
            )
            for constraint in table.constraints
            if isinstance(constraint, ForeignKeyConstraint)
        }

    def checks(table):
        return {
            (constraint.name, str(constraint.sqltext))
            for constraint in table.constraints
            if isinstance(constraint, CheckConstraint)
        }

    def indexes(table):
        return {
            (index.name, tuple(column.name for column in index.columns), index.unique)
            for index in table.indexes
        }

    extra_checks = {
        "character_catalog_characters": {
            ("ck_cc_character_aliases", "jsonb_typeof(ja_aliases) = 'array'")
        },
        "character_catalog_memberships": {
            ("ck_cc_membership_evidence", "jsonb_typeof(evidence) = 'object'")
        },
        "character_catalog_previews": {
            ("ck_cc_preview_payload", "jsonb_typeof(payload) = 'object'")
        },
        "character_catalog_receipts": {("ck_cc_receipt_result", "jsonb_typeof(result) = 'object'")},
    }
    for runtime in CATALOG_TABLES:
        historical = frozen.tables[runtime.name]
        assert columns(historical) == columns(runtime)
        assert uniques(historical) == uniques(runtime)
        assert foreign_keys(historical) == foreign_keys(runtime)
        assert indexes(historical) == indexes(runtime)
        assert checks(historical) == checks(runtime) | extra_checks.get(runtime.name, set())
        sql = str(CreateTable(historical).compile(dialect=postgresql.dialect()))
        assert "TIMESTAMP WITH TIME ZONE" in sql
    sql = str(
        CreateTable(frozen.tables["character_catalog_memberships"]).compile(
            dialect=postgresql.dialect()
        )
    )
    assert "JSONB" in sql and "FOREIGN KEY(workspace_id, character_id)" in sql


def test_migration_generates_postgresql_upgrade_and_downgrade_sql(monkeypatch):
    from io import StringIO

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    # Alembicのoffline SQL生成。実PostgreSQLへの適用検証ではない。
    module = _catalog_migration()
    output = StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": output}
    )
    monkeypatch.setattr(module, "op", Operations(context))
    module.upgrade()
    module.downgrade()
    sql = output.getvalue()
    assert sql.count("CREATE TABLE ") == sql.count("DROP TABLE ") == 5
    assert sql.count("CREATE INDEX ") == 4
    assert "jsonb_typeof(ja_aliases) = 'array'" in sql
    assert "FOREIGN KEY(workspace_id, principal_id, preview_id)" in sql
    assert "tag_dictionary_entries" not in sql


def test_migration_rejects_non_postgresql_without_operations(monkeypatch):
    module = _catalog_migration()
    monkeypatch.setattr(
        module,
        "op",
        SimpleNamespace(get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))),
    )
    for operation in (module.upgrade, module.downgrade):
        with pytest.raises(RuntimeError, match="PostgreSQL 16"):
            operation()
