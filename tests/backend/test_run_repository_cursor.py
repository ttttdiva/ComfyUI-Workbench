"""Run-list cursor parity between the fake queue and PostgreSQL repository."""

from __future__ import annotations

from unittest.mock import AsyncMock
from types import SimpleNamespace

import pytest

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunRepository
from sqlalchemy.dialects import postgresql


@pytest.fixture
def scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_cursor0001",
        session_id="ses_cursor0001",
        workspace_id="wsp_cursor0001",
        project_id="prj_cursor0001",
        role=MembershipRole.OWNER,
    )


class _ScalarRows:
    """Minimal SQLAlchemy ScalarResult double required by list_runs()."""

    def __init__(self, rows: list[object] | None = None) -> None:
        self._rows = rows or []

    def all(self) -> list[object]:
        return list(self._rows)


class _ExecuteRows:
    def __init__(self, row: object | None = None) -> None:
        self._row = row

    def first(self) -> object | None:
        return self._row


@pytest.fixture
def postgres_repository() -> tuple[PostgresRunRepository, AsyncMock]:
    # list_runs() only requires AsyncSession.scalars() for this contract.
    # Returning no rows avoids manufacturing ORM Run objects unrelated to the
    # cursor parser while still exercising the production SQL construction.
    session = AsyncMock()
    session.scalars.return_value = _ScalarRows()
    return PostgresRunRepository(session), session


@pytest.mark.parametrize(
    "cursor",
    ["garbage", "cur_", "cur_-1", "cur_1.0", "cur_abc", "CUR_1"],
)
async def test_postgres_list_runs_rejects_malformed_cursor_before_db_access(
    scope: ScopeContext,
    postgres_repository: tuple[PostgresRunRepository, AsyncMock],
    cursor: str,
) -> None:
    repository, session = postgres_repository
    with pytest.raises(ValueError, match=r"^invalid run cursor$"):
        await repository.list_runs(scope, cursor=cursor)
    session.scalars.assert_not_awaited()


@pytest.mark.parametrize("cursor", ["cur_0", "cur_1", "cur_12", "cur_00012"])
async def test_postgres_list_runs_accepts_valid_numeric_cursor(
    scope: ScopeContext,
    postgres_repository: tuple[PostgresRunRepository, AsyncMock],
    cursor: str,
) -> None:
    repository, session = postgres_repository
    rows, next_cursor = await repository.list_runs(scope, limit=5, cursor=cursor)
    assert rows == []
    assert next_cursor is None
    session.scalars.assert_awaited_once()


@pytest.mark.parametrize(
    "cursor",
    ["garbage", "cur_", "cur_-1", "cur_1.0", "cur_abc", "CUR_1"],
)
async def test_inmemory_list_runs_rejects_same_malformed_cursors(
    scope: ScopeContext,
    cursor: str,
) -> None:
    queue = InMemoryRunQueue()
    with pytest.raises(ValueError, match=r"^invalid run cursor$"):
        await queue.list_runs(scope, cursor=cursor)


async def test_inmemory_list_runs_valid_cursor_preserves_offset_semantics(
    scope: ScopeContext,
) -> None:
    queue = InMemoryRunQueue()
    first = await queue.create_run(scope, {"prompt": "first"}, idempotency_key="cursor-test-0001")
    second = await queue.create_run(scope, {"prompt": "second"}, idempotency_key="cursor-test-0002")
    first_page, next_cursor = await queue.list_runs(scope, limit=1, cursor="cur_0")
    assert [run.run_id for run in first_page] == [first.run.run_id]
    assert next_cursor == "cur_1"
    second_page, final_cursor = await queue.list_runs(scope, limit=1, cursor=next_cursor)
    assert [run.run_id for run in second_page] == [second.run.run_id]
    assert final_cursor is None


async def test_artifact_scoped_latest_run_is_not_lost_behind_project_page_limit(scope: ScopeContext) -> None:
    queue = InMemoryRunQueue()
    target = await queue.create_run(
        scope,
        {"prompt": "target", "creation_artifact_pin": {"artifact_id": "pdr_target_12345678", "revision_id": "prv_target_12345678", "revision_checksum": "a" * 64}},
        idempotency_key="artifact-target-0001",
    )
    for index in range(205):
        await queue.create_run(scope, {"prompt": f"unrelated-{index}"}, idempotency_key=f"artifact-unrelated-{index:04d}")
    latest = await queue.latest_run_for_creation_artifact(scope, "pdr_target_12345678")
    assert latest is not None
    assert latest.run_id == target.run.run_id


async def test_postgres_latest_output_query_filters_ready_scoped_media_and_run_lineage(scope: ScopeContext) -> None:
    session = AsyncMock()
    run = SimpleNamespace(id="run_ready", status="succeeded", created_at=None, updated_at=None)
    version = SimpleNamespace(id="outv_ready", run_id="run_ready", asset_id="ast_ready", checksum="a" * 64)
    asset = SimpleNamespace(id="ast_ready", state="ready", mime_type="IMAGE/PNG", checksum="a" * 64, width=512, height=512, duration_ms=None)
    session.execute.return_value = _ExecuteRows((run, version, asset))
    repository = PostgresRunRepository(session)
    output = await repository.latest_successful_output_for_creation_artifact(scope, "pdr_target_12345678")
    assert output is not None
    assert output["output_version_id"] == "outv_ready"
    assert output["asset_id"] == "ast_ready"
    assert output["media"] == "image"
    statement = session.execute.await_args.args[0]
    sql = str(statement.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})).lower()
    assert "output_versions.run_id = runs.id" in sql
    assert "assets.state = 'ready'" in sql
    assert "lower(assets.mime_type) like 'image/%%'" in sql

async def test_creation_artifact_summaries_compile_index_expressions_and_skip_empty(scope: ScopeContext) -> None:
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    from generation_studio.repository import PostgresRunStore

    session = AsyncMock()
    session.execute.return_value = _ScalarRows()
    repository = PostgresRunRepository(session)
    assert await repository.creation_artifact_run_summaries(scope, []) == {}
    session.execute.assert_not_awaited()
    store = PostgresRunStore.__new__(PostgresRunStore)
    store._invoke = AsyncMock()
    assert await store.creation_artifact_run_summaries(scope, []) == {}
    store._invoke.assert_not_awaited()

    summaries = await repository.creation_artifact_run_summaries(scope, ["pdr_a", "pdr_b"])
    assert summaries == {key: {"latest_run": None, "successful_count": 0, "latest_output": None} for key in ("pdr_a", "pdr_b")}
    assert session.execute.await_count == 2
    migration_path = Path(__file__).resolve().parents[2] / "db/migrations/versions/0074_runs_creation_artifact_indexes.py"
    spec = spec_from_file_location("artifact_indexes_migration", migration_path)
    migration = module_from_spec(spec)
    spec.loader.exec_module(migration)
    for call in session.execute.await_args_list:
        sql = str(call.args[0].compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
        for _, expression in migration._INDEXES:
            assert expression.replace("request_json", "runs.request_json") in sql
    from generation_studio.models import Run
    from sqlalchemy.schema import CreateIndex

    indexes = {index.name: index for index in Run.__table__.indexes}
    for name, expression in migration._INDEXES:
        ddl = str(CreateIndex(indexes[name]).compile(dialect=postgresql.dialect()))
        assert expression in ddl

async def test_creation_artifact_summaries_count_distinct_paths_and_keep_query_order(scope: ScopeContext) -> None:
    session = AsyncMock()
    newer = SimpleNamespace(id="new", status="succeeded", output_version_id="out_new")
    older = SimpleNamespace(id="old", status="succeeded", output_version_id="out_old", created_at=None, updated_at=None)
    version = SimpleNamespace(id="out_old", checksum="a" * 64)
    asset = SimpleNamespace(id="asset", mime_type="image/png", width=10, height=20, duration_ms=None)
    session.execute.side_effect = [
        _ScalarRows([(newer, "pdr_a", "pdr_a", "pdr_b"), (older, "pdr_a", None, None)]),
        _ScalarRows([(older, version, asset, "pdr_a", None, None)]),
    ]
    repository = PostgresRunRepository(session)
    repository._to_snapshot = lambda run: run.id
    summaries = await repository.creation_artifact_run_summaries(scope, ["pdr_a", "pdr_b", "pdr_empty"])
    assert summaries["pdr_a"]["latest_run"] == "new"
    assert summaries["pdr_a"]["successful_count"] == 2
    assert summaries["pdr_a"]["latest_output"]["run_id"] == "old"
    assert summaries["pdr_b"] == {"latest_run": "new", "successful_count": 1, "latest_output": None}
    assert summaries["pdr_empty"] == {"latest_run": None, "successful_count": 0, "latest_output": None}
