"""Style比較の永続計画と生成試行。Run/Queue/画像本体は既存domainが所有する。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
from typing import Any
from sqlalchemy import text
from .variation_style import StyleError, StyleSubmit, canonical, digest, identity, next_seed, seed_value


def scope_key(scope: Any) -> tuple[str, str, str]:
    parts = (scope.workspace_id, scope.project_id, scope.principal_id)
    if any(not isinstance(x, str) or not x for x in parts):
        raise StyleError("style_scope", "Project scopeが必要です。", 403)
    return parts


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_attempt(comparison_id: str, cell: dict[str, Any], old: dict[str, Any] | None,
                request: StyleSubmit) -> dict[str, Any]:
    if request.action == "resume":
        if old is None:
            raise StyleError("style_no_attempt", "再開する生成試行がありません。", 409)
        return deepcopy(old)
    if request.action == "generate" and old:
        # A second click with a NEW HTTP key is still initial generation,
        # never an implicit reroll or a second paid request.
        return deepcopy(old)
    if request.action in {"same_seed", "new_seed"} and (
        old is None or old["attempt_id"] != request.expected_attempt_id
    ):
        raise StyleError("style_stale_attempt", "生成履歴が変わりました。再読込してください。", 409)
    ordinal = old["ordinal"] + 1 if old else 0
    attempt_id = identity("vsatt", comparison_id, cell["cell_id"], ordinal, request.idempotency_key)
    previous = seed_value(old["image_seed"] if old else cell["image_seed"])
    seed = next_seed(attempt_id, previous) if request.action == "new_seed" else previous
    return {
        "attempt_id": attempt_id, "comparison_id": comparison_id, "cell_id": cell["cell_id"],
        "ordinal": ordinal, "image_seed": str(seed), "run_id": None,
        "run_key": identity("style-run", attempt_id), "created_at": now(),
        "parent_attempt_id": old["attempt_id"] if old else None,
        "operation_key": request.idempotency_key,
    }


class InMemoryStyleComparisonStore:
    """Explicit fake only. Never selected as production recovery/fallback."""
    is_fake = True

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.plans: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.operations: dict[tuple[Any, ...], tuple[str, list[str]]] = {}
        self.attempts: dict[tuple[Any, ...], dict[str, Any]] = {}

    async def find(self, scope: Any, key: str, request_digest: str) -> dict[str, Any] | None:
        for (w, p, u, _), row in self.plans.items():
            if (w, p, u) == scope_key(scope) and row["idempotency_key"] == key:
                if row["request_digest"] != request_digest:
                    raise StyleError("style_idempotency_conflict", "同じキーで異なる入力が送信されました。", 409)
                return deepcopy(row["plan"])
        return None

    async def create(self, scope: Any, plan: dict[str, Any], key: str, request_digest: str) -> dict[str, Any]:
        async with self._lock:
            prior = await self.find(scope, key, request_digest)
            if prior:
                return prior
            self.plans[(*scope_key(scope), plan["comparison_id"])] = {
                "plan": deepcopy(plan), "idempotency_key": key, "request_digest": request_digest,
            }
            return deepcopy(plan)

    async def get(self, scope: Any, comparison_id: str) -> dict[str, Any]:
        row = self.plans.get((*scope_key(scope), comparison_id))
        if row is None:
            raise StyleError("style_not_found", "Style比較が見つかりません。", 404)
        return deepcopy(row["plan"])

    async def list(self, scope: Any, limit: int = 20) -> list[dict[str, Any]]:
        rows = [deepcopy(v["plan"]) for k, v in self.plans.items() if k[:3] == scope_key(scope)]
        return sorted(rows, key=lambda r: (r["created_at"], r["comparison_id"]), reverse=True)[:limit]

    async def history(self, scope: Any, comparison_id: str) -> list[dict[str, Any]]:
        await self.get(scope, comparison_id)
        return sorted([deepcopy(v) for k, v in self.attempts.items()
                       if k[:3] == scope_key(scope) and v["comparison_id"] == comparison_id],
                      key=lambda v: (v["cell_id"], v["ordinal"]))

    async def reserve(self, scope: Any, plan: dict[str, Any], request: StyleSubmit) -> list[dict[str, Any]]:
        async with self._lock:
            await self.get(scope, plan["comparison_id"])
            op = (*scope_key(scope), plan["comparison_id"], request.idempotency_key)
            fingerprint = digest(request)
            prior = self.operations.get(op)
            if prior:
                if prior[0] != fingerprint:
                    raise StyleError("style_idempotency_conflict", "生成操作の入力が変わりました。", 409)
                return [deepcopy(self.attempts[(*scope_key(scope), x)]) for x in prior[1]]
            cells = {c["cell_id"]: c for c in plan["cells"]}
            if any(x not in cells for x in request.cell_ids):
                raise StyleError("style_cell_not_found", "比較に含まれないセルです。", 404)
            history = await self.history(scope, plan["comparison_id"])
            result = []
            # Validate every expected head before writing any new row.
            for cell_id in request.cell_ids:
                rows = [a for a in history if a["cell_id"] == cell_id]
                old = max(rows, key=lambda x: x["ordinal"]) if rows else None
                result.append(new_attempt(plan["comparison_id"], cells[cell_id], old, request))
            for attempt in result:
                self.attempts.setdefault((*scope_key(scope), attempt["attempt_id"]), deepcopy(attempt))
            self.operations[op] = (fingerprint, [x["attempt_id"] for x in result])
            return deepcopy(result)

    async def bind(self, scope: Any, comparison_id: str, attempt_id: str, run_id: str) -> None:
        async with self._lock:
            await self.get(scope, comparison_id)
            row = self.attempts.get((*scope_key(scope), attempt_id))
            if row is None or row["comparison_id"] != comparison_id:
                raise StyleError("style_not_found", "生成試行が見つかりません。", 404)
            if row["run_id"] not in (None, run_id):
                raise StyleError("style_binding_conflict", "生成試行に別Runが関連付けられています。", 409)
            row["run_id"] = run_id


class PostgresStyleComparisonStore:
    """PostgreSQLのみ。ORMに依存しない、限定されたparameterized SQL projection。"""
    is_fake = False

    def __init__(self, session_factory: Any):
        if session_factory is None:
            raise StyleError("style_store_unavailable", "PostgreSQL接続がありません。", 503)
        self.session_factory = session_factory

    @staticmethod
    def params(scope: Any, **kwargs: Any) -> dict[str, Any]:
        w, p, u = scope_key(scope)
        return {"w": w, "p": p, "u": u, **kwargs}

    async def find(self, scope: Any, key: str, request_digest: str) -> dict[str, Any] | None:
        async with self.session_factory() as s:
            row = (await s.execute(text("""SELECT request_digest, plan_json FROM variation_style_comparisons
                WHERE workspace_id=:w AND project_id=:p AND principal_id=:u AND idempotency_key=:key"""),
                self.params(scope, key=key))).mappings().first()
            if row and row["request_digest"] != request_digest:
                raise StyleError("style_idempotency_conflict", "同じキーで異なる入力が送信されました。", 409)
            return deepcopy(row["plan_json"]) if row else None

    async def create(self, scope: Any, plan: dict[str, Any], key: str, request_digest: str) -> dict[str, Any]:
        params = self.params(scope, id=plan["comparison_id"], key=key, digest=request_digest,
                             source_preview=plan["source_preview_id"], source_combination=plan["source_combination_id"],
                             preview=plan["derived_preview_id"], plan=canonical(plan))
        async with self.session_factory() as s, s.begin():
            inserted = (await s.execute(text("""INSERT INTO variation_style_comparisons
                (id,workspace_id,project_id,principal_id,source_preview_id,source_combination_id,derived_preview_id,idempotency_key,request_digest,plan_json)
                VALUES (:id,:w,:p,:u,:source_preview,:source_combination,:preview,:key,:digest,CAST(:plan AS jsonb))
                ON CONFLICT (workspace_id,project_id,principal_id,idempotency_key) DO NOTHING RETURNING id"""), params)).first()
            if inserted:
                for c in plan["cells"]:
                    await s.execute(text("""INSERT INTO variation_style_cells
                        (id,workspace_id,project_id,comparison_id,combination_id,style_component_id,style_revision_id,ordinal)
                        VALUES (:id,:w,:p,:comparison,:combination,:component,:revision,:ordinal)"""),
                        self.params(scope,id=c["cell_id"],comparison=plan["comparison_id"],combination=c["combination_id"],
                                    component=c["style_component_id"],revision=c["style_revision_id"],ordinal=c["ordinal"]))
            else:
                row = (await s.execute(text("""SELECT request_digest,plan_json FROM variation_style_comparisons
                    WHERE workspace_id=:w AND project_id=:p AND principal_id=:u AND idempotency_key=:key"""),params)).mappings().one()
                if row["request_digest"] != request_digest:
                    raise StyleError("style_idempotency_conflict", "比較の入力が変わりました。",409)
                return deepcopy(row["plan_json"])
        return deepcopy(plan)

    async def get(self, scope: Any, comparison_id: str) -> dict[str, Any]:
        async with self.session_factory() as s:
            row = (await s.execute(text("""SELECT plan_json FROM variation_style_comparisons
                WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u"""),
                self.params(scope,id=comparison_id))).first()
            if not row:
                raise StyleError("style_not_found","Style比較が見つかりません。",404)
            return deepcopy(row[0])

    async def list(self, scope: Any, limit: int = 20) -> list[dict[str, Any]]:
        async with self.session_factory() as s:
            rows = (await s.execute(text("""SELECT plan_json FROM variation_style_comparisons
                WHERE workspace_id=:w AND project_id=:p AND principal_id=:u
                ORDER BY created_at DESC,id DESC LIMIT :limit"""),self.params(scope,limit=limit))).all()
            return [deepcopy(r[0]) for r in rows]

    async def history(self, scope: Any, comparison_id: str) -> list[dict[str, Any]]:
        await self.get(scope,comparison_id)
        async with self.session_factory() as s:
            rows = (await s.execute(text("""SELECT a.attempt_json,a.run_id FROM variation_style_attempts a
                JOIN variation_style_comparisons c ON c.id=a.comparison_id AND c.workspace_id=a.workspace_id AND c.project_id=a.project_id
                WHERE c.id=:id AND c.workspace_id=:w AND c.project_id=:p AND c.principal_id=:u
                ORDER BY a.cell_id,a.ordinal"""),self.params(scope,id=comparison_id))).all()
            return [deepcopy(r[0]) | {"run_id":r[1]} for r in rows]

    async def reserve(self, scope: Any, plan: dict[str, Any], request: StyleSubmit) -> list[dict[str, Any]]:
        params=self.params(scope,id=plan["comparison_id"],key=request.idempotency_key)
        async with self.session_factory() as s, s.begin():
            row=(await s.execute(text("""SELECT plan_json FROM variation_style_comparisons
                WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u FOR UPDATE"""),params)).first()
            if not row:
                raise StyleError("style_not_found","Style比較が見つかりません。",404)
            op=(await s.execute(text("""SELECT request_digest,attempt_ids_json FROM variation_style_operations
                WHERE comparison_id=:id AND workspace_id=:w AND project_id=:p AND idempotency_key=:key"""),params)).first()
            fingerprint=digest(request)
            if op:
                if op[0]!=fingerprint:
                    raise StyleError("style_idempotency_conflict","生成操作の入力が変わりました。",409)
                result=[]
                for attempt_id in op[1]:
                    a=(await s.execute(text("""SELECT attempt_json,run_id FROM variation_style_attempts
                        WHERE id=:attempt AND workspace_id=:w AND project_id=:p AND comparison_id=:id"""),params | {"attempt":attempt_id})).one()
                    result.append(deepcopy(a[0]) | {"run_id":a[1]})
                return result
            cells={c["cell_id"]:c for c in row[0]["cells"]}
            if any(c not in cells for c in request.cell_ids):
                raise StyleError("style_cell_not_found","比較に含まれないセルです。",404)
            result=[]
            for cell_id in request.cell_ids:
                latest=(await s.execute(text("""SELECT attempt_json,run_id FROM variation_style_attempts
                    WHERE comparison_id=:id AND workspace_id=:w AND project_id=:p AND cell_id=:cell
                    ORDER BY ordinal DESC LIMIT 1"""),params | {"cell":cell_id})).first()
                old=deepcopy(latest[0]) | {"run_id":latest[1]} if latest else None
                a=new_attempt(plan["comparison_id"],cells[cell_id],old,request)
                result.append(a)
                if old and a["attempt_id"]==old["attempt_id"]:
                    continue
                await s.execute(text("""INSERT INTO variation_style_attempts
                    (id,workspace_id,project_id,comparison_id,cell_id,ordinal,attempt_json)
                    VALUES (:aid,:w,:p,:id,:cell,:ordinal,CAST(:attempt AS jsonb))"""),
                    params | {"aid":a["attempt_id"],"cell":cell_id,"ordinal":a["ordinal"],"attempt":canonical(a)})
            await s.execute(text("""INSERT INTO variation_style_operations
                (workspace_id,project_id,comparison_id,idempotency_key,request_digest,attempt_ids_json)
                VALUES (:w,:p,:id,:key,:fingerprint,CAST(:attempts AS jsonb))"""),
                params | {"fingerprint":fingerprint,"attempts":canonical([x["attempt_id"] for x in result])})
            return result

    async def bind(self, scope: Any, comparison_id: str, attempt_id: str, run_id: str) -> None:
        async with self.session_factory() as s, s.begin():
            result=await s.execute(text("""UPDATE variation_style_attempts a SET run_id=:run
                FROM variation_style_comparisons c
                WHERE a.id=:attempt AND a.comparison_id=c.id AND a.workspace_id=c.workspace_id AND a.project_id=c.project_id
                AND c.id=:id AND c.workspace_id=:w AND c.project_id=:p AND c.principal_id=:u
                AND (a.run_id IS NULL OR a.run_id=:run)"""),self.params(scope,id=comparison_id,attempt=attempt_id,run=run_id))
            if result.rowcount!=1:
                raise StyleError("style_binding_conflict","生成試行を安全に関連付けられませんでした。",409)
