"""画風探索のscope付きPostgreSQL保存。画像とRunは既存基盤が所有する。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any

from sqlalchemy import text

from .style_tuning import StyleTuningError, canonical


def scope_key(scope: Any) -> tuple[str, str, str]:
    key = (scope.workspace_id, scope.project_id, scope.principal_id)
    if any(not isinstance(value, str) or not value for value in key):
        raise StyleTuningError("tuning_scope", "Project scopeが必要です。", 403)
    return key


class InMemoryStyleTuningStore:
    """明示的fakeだけで利用する。永続DB障害時のfallbackにはしない。"""

    is_fake = True

    def __init__(self) -> None:
        self.rows: dict[tuple[str, ...], dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    async def create(self, scope: Any, value: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            key = (*scope_key(scope), value["session_id"])
            prior = self.rows.get(key)
            if prior and prior["request_digest"] != value["request_digest"]:
                raise StyleTuningError(
                    "tuning_idempotency_conflict", "同じキーの入力が変わりました。", 409
                )
            self.rows.setdefault(key, deepcopy(value))
            return deepcopy(self.rows[key])

    async def get(self, scope: Any, session_id: str) -> dict[str, Any]:
        row = self.rows.get((*scope_key(scope), session_id))
        if row is None:
            raise StyleTuningError("tuning_not_found", "画風探索が見つかりません。", 404)
        return deepcopy(row)

    async def list(self, scope: Any) -> list[dict[str, Any]]:
        rows = [deepcopy(row) for key, row in self.rows.items() if key[:3] == scope_key(scope)]
        return sorted(rows, key=lambda row: row["created_at"], reverse=True)[:50]

    @asynccontextmanager
    async def locked(self, scope: Any, session_id: str):
        async with self._lock:
            row = await self.get(scope, session_id)
            yield row
            self.rows[(*scope_key(scope), session_id)] = deepcopy(row)


class PostgresStyleTuningStore:
    """行lockと同一transactionで操作を直列化。worker/別API process間でも共有。"""

    is_fake = False

    def __init__(self, session_factory: Any):
        self.session_factory = session_factory

    @staticmethod
    def params(scope: Any, **extra: Any) -> dict[str, Any]:
        w, p, u = scope_key(scope)
        return {"w": w, "p": p, "u": u, **extra}

    async def create(self, scope: Any, value: dict[str, Any]) -> dict[str, Any]:
        params = self.params(scope, id=value["session_id"], value=canonical(value))
        async with self.session_factory() as session, session.begin():
            await session.execute(
                text("""INSERT INTO style_tuning_sessions
                (id,workspace_id,project_id,principal_id,state_json)
                VALUES (:id,:w,:p,:u,CAST(:value AS jsonb)) ON CONFLICT (id) DO NOTHING"""),
                params,
            )
            row = (
                await session.execute(
                    text("""SELECT state_json FROM style_tuning_sessions
                WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u"""),
                    params,
                )
            ).first()
            if row is None or row[0]["request_digest"] != value["request_digest"]:
                raise StyleTuningError(
                    "tuning_idempotency_conflict", "同じキーの入力が変わりました。", 409
                )
            return deepcopy(row[0])

    async def get(self, scope: Any, session_id: str) -> dict[str, Any]:
        async with self.session_factory() as session:
            row = (
                await session.execute(
                    text("""SELECT state_json FROM style_tuning_sessions
                WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u"""),
                    self.params(scope, id=session_id),
                )
            ).first()
            if row is None:
                raise StyleTuningError("tuning_not_found", "画風探索が見つかりません。", 404)
            return deepcopy(row[0])

    async def list(self, scope: Any) -> list[dict[str, Any]]:
        async with self.session_factory() as session:
            rows = (
                await session.execute(
                    text("""SELECT state_json FROM style_tuning_sessions
                WHERE workspace_id=:w AND project_id=:p AND principal_id=:u
                ORDER BY created_at DESC,id DESC LIMIT 50"""),
                    self.params(scope),
                )
            ).all()
            return [deepcopy(row[0]) for row in rows]

    @asynccontextmanager
    async def locked(self, scope: Any, session_id: str):
        params = self.params(scope, id=session_id)
        async with self.session_factory() as session, session.begin():
            row = (
                await session.execute(
                    text("""SELECT state_json FROM style_tuning_sessions
                WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u FOR UPDATE"""),
                    params,
                )
            ).first()
            if row is None:
                raise StyleTuningError("tuning_not_found", "画風探索が見つかりません。", 404)
            value = deepcopy(row[0])
            yield value
            await session.execute(
                text("""UPDATE style_tuning_sessions SET state_json=CAST(:value AS jsonb),updated_at=now()
                WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u"""),
                params | {"value": canonical(value)},
            )
