"""Sequence の Canvas 最新 revision 読み込みが N+1 にならないことの回帰テスト。"""

from __future__ import annotations

import pytest
from sqlalchemy.dialects import postgresql

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.sequence_postgres import PostgresSequenceService


def _scope(role: MembershipRole) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=role,
    )


class _Result:
    def __init__(self, rows: list[tuple[object, object]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[object, object]]:
        return self._rows


class _Session:
    def __init__(self, rows: list[tuple[object, object]]) -> None:
        self.rows = rows
        self.statements: list[str] = []

    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *_exc: object) -> bool:
        return False

    async def execute(self, statement: object) -> _Result:
        self.statements.append(str(statement.compile(dialect=postgresql.dialect())))
        return _Result(self.rows)

    async def scalar(self, _statement: object) -> object:
        raise AssertionError("per-Canvas revision lookup must not be issued")

    async def scalars(self, _statement: object) -> object:
        raise AssertionError("per-Canvas revision lookup must not be issued")


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [MembershipRole.OWNER, MembershipRole.VIEWER])
async def test_rows_reads_latest_revision_per_canvas_in_one_statement(role: MembershipRole) -> None:
    pairs = [("canvas-a", "revision-a3"), ("canvas-b", "revision-b1")]
    session = _Session(pairs)
    service = PostgresSequenceService(lambda: session)

    assert await service._rows(_scope(role)) == pairs
    assert len(session.statements) == 1
    sql = " ".join(session.statements[0].split())
    assert "max(canvas_revisions.revision)" in sql
    assert "GROUP BY canvas_revisions.canvas_id" in sql
    assert "ORDER BY canvases.updated_at, canvases.id" in sql
    # 非特権 role は自分の Canvas だけ。特権 role には principal 条件を付けない。
    assert ("canvases.principal_id =" in sql) is (role is MembershipRole.VIEWER)
