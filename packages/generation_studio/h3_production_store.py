"""制作metadataのrevision/CASと操作intent。既存RunがQueue状態の唯一の正本。"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any

from sqlalchemy import text

from .h3_production import ProductionError, canonical, digest, now, scope_key


class LockedProduction:
    def __init__(self, document: dict, operations: list[dict]):
        self.document, self.operations = document, operations

    def prior(self, key: str, fingerprint: str) -> dict | None:
        prior = next((x for x in self.operations if x["key"] == key), None)
        if prior and prior["digest"] != fingerprint:
            raise ProductionError("idempotency_conflict", "同じ操作キーの入力が変わりました。")
        return prior

    def reserve(self, key: str, payload: dict, **data: Any) -> dict:
        fingerprint = digest(payload)
        prior = self.prior(key, fingerprint)
        if prior:
            return prior
        op = {"key": key, "digest": fingerprint, "created_at": now(), **deepcopy(data)}
        self.operations.append(op)
        return op


class InMemoryProductionStore:
    """明示fake専用。本番障害時のfallbackにしない。"""
    is_fake = True

    def __init__(self):
        self.lock = asyncio.Lock()
        self.rows: dict[tuple, dict] = {}
        self.operations: dict[tuple, list[dict]] = {}
        self.revisions: dict[tuple, dict] = {}

    async def create(self, scope, document):
        key = (*scope_key(scope), document["id"])
        async with self.lock:
            old = self.rows.get(key)
            if old:
                if old["_create_digest"] != document["_create_digest"]:
                    raise ProductionError("idempotency_conflict", "同じ作成キーの入力が変わりました。")
                return deepcopy(old)
            self.rows[key] = deepcopy(document)
            self.revisions[(*key, document["revision"])] = deepcopy(document)
            self.operations[key] = []
            return deepcopy(document)

    async def get(self, scope, doc_id, revision=None):
        key = (*scope_key(scope), doc_id)
        row = self.rows.get(key) if revision is None else self.revisions.get((*key, revision))
        if row is None:
            raise ProductionError("not_found", "制作データが見つかりません。", 404)
        return deepcopy(row)

    async def list(self, scope, kind):
        rows = [deepcopy(v) for k, v in self.rows.items() if k[:3] == scope_key(scope) and v["kind"] == kind]
        return sorted(rows, key=lambda v: (v["updated_at"], v["id"]), reverse=True)[:200]

    async def shared_owner(self, scope, doc_id, connection_id, pin):
        w, p, _ = scope_key(scope)
        for key, document in self.rows.items():
            if key[0:2] != (w, p) or key[3] != doc_id or document.get("kind") != "refmod":
                continue
            if any(op.get("kind") == "refmod_companion_share" and op.get("connection_id") == connection_id
                   and op.get("pin") == pin for op in self.operations.get(key, [])):
                return key[2]
        raise ProductionError("saved_refmod_unavailable", "共有済みRefModを確認できません。", 404)

    @asynccontextmanager
    async def locked(self, scope, doc_id):
        async with self.lock:
            key = (*scope_key(scope), doc_id)
            doc = await self.get(scope, doc_id)
            tx = LockedProduction(doc, deepcopy(self.operations[key]))
            yield tx
            self.rows[key] = deepcopy(tx.document)
            self.revisions.setdefault((*key, tx.document["revision"]), deepcopy(tx.document))
            self.operations[key] = deepcopy(tx.operations)


class PostgresProductionStore:
    is_fake = False

    def __init__(self, session_factory):
        if session_factory is None:
            raise ProductionError("database_unavailable", "専用PostgreSQLが必要です。", 503)
        self.session_factory = session_factory

    @staticmethod
    def params(scope, **values):
        w, p, u = scope_key(scope)
        return dict(w=w, p=p, u=u, **values)

    async def create(self, scope, document):
        params = self.params(scope, id=document["id"], kind=document["kind"],
                             doc=canonical(document), asset=document.get("asset_id"))
        async with self.session_factory() as s, s.begin():
            row = (await s.execute(text("""INSERT INTO h3_production_documents
                (id,workspace_id,project_id,principal_id,kind,asset_id,document_json,revision)
                VALUES (:id,:w,:p,:u,:kind,:asset,CAST(:doc AS jsonb),1)
                ON CONFLICT(id) DO NOTHING RETURNING id"""), params)).first()
            if not row:
                old = (await s.execute(text("""SELECT document_json FROM h3_production_documents
                    WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u"""), params)).scalar_one_or_none()
                if not old or old["_create_digest"] != document["_create_digest"]:
                    raise ProductionError("idempotency_conflict", "作成要求が競合しました。")
                return deepcopy(old)
            await s.execute(text("""INSERT INTO h3_production_revisions (document_id,revision,document_json)
                VALUES (:id,1,CAST(:doc AS jsonb))"""), params)
        return deepcopy(document)

    async def get(self, scope, doc_id, revision=None):
        async with self.session_factory() as s:
            query = """SELECT d.document_json FROM h3_production_documents d
                WHERE d.id=:id AND d.workspace_id=:w AND d.project_id=:p AND d.principal_id=:u"""
            if revision is not None:
                query = """SELECT r.document_json FROM h3_production_revisions r
                    JOIN h3_production_documents d ON r.document_id=d.id
                    WHERE d.id=:id AND d.workspace_id=:w AND d.project_id=:p AND d.principal_id=:u AND r.revision=:rev"""
            row = (await s.execute(text(query), self.params(scope, id=doc_id, rev=revision))).scalar_one_or_none()
            if row is None:
                raise ProductionError("not_found", "制作データが見つかりません。", 404)
            return deepcopy(row)

    async def list(self, scope, kind):
        async with self.session_factory() as s:
            rows = (await s.execute(text("""SELECT document_json FROM h3_production_documents
                WHERE workspace_id=:w AND project_id=:p AND principal_id=:u AND kind=:kind
                ORDER BY updated_at DESC,id LIMIT 200"""), self.params(scope, kind=kind))).scalars().all()
            return [deepcopy(r) for r in rows]

    async def shared_owner(self, scope, doc_id, connection_id, pin):
        params = self.params(scope, id=doc_id)
        async with self.session_factory() as session:
            row = (await session.execute(text("""SELECT d.principal_id, o.operation_json
                FROM h3_production_documents d JOIN h3_production_operations o ON o.document_id=d.id
                WHERE d.id=:id AND d.workspace_id=:w AND d.project_id=:p AND d.kind='refmod'"""), params)).all()
        for principal, op in row:
            if op.get("kind") == "refmod_companion_share" and op.get("connection_id") == connection_id and op.get("pin") == pin:
                return principal
        raise ProductionError("saved_refmod_unavailable", "共有済みRefModを確認できません。", 404)

    @asynccontextmanager
    async def locked(self, scope, doc_id):
        params = self.params(scope, id=doc_id)
        async with self.session_factory() as s, s.begin():
            row = (await s.execute(text("""SELECT document_json FROM h3_production_documents
                WHERE id=:id AND workspace_id=:w AND project_id=:p AND principal_id=:u FOR UPDATE"""), params)).scalar_one_or_none()
            if row is None:
                raise ProductionError("not_found", "制作データが見つかりません。", 404)
            ops = list((await s.execute(text("""SELECT operation_json FROM h3_production_operations
                WHERE document_id=:id ORDER BY created_at,idempotency_key"""), params)).scalars())
            tx = LockedProduction(deepcopy(row), deepcopy(ops))
            yield tx
            if tx.document != row:
                await s.execute(text("""UPDATE h3_production_documents SET document_json=CAST(:doc AS jsonb),
                    revision=:rev,updated_at=now() WHERE id=:id"""), dict(params, doc=canonical(tx.document), rev=tx.document["revision"]))
                await s.execute(text("""INSERT INTO h3_production_revisions(document_id,revision,document_json)
                    VALUES (:id,:rev,CAST(:doc AS jsonb)) ON CONFLICT(document_id,revision) DO NOTHING"""),
                    dict(params, doc=canonical(tx.document), rev=tx.document["revision"]))
            old = {o["key"]: o for o in ops}
            for op in tx.operations:
                if old.get(op["key"]) == op:
                    continue
                await s.execute(text("""INSERT INTO h3_production_operations
                    (document_id,idempotency_key,operation_json,run_id,workspace_id,project_id)
                    VALUES (:id,:key,CAST(:op AS jsonb),:run,:w,:p)
                    ON CONFLICT(document_id,idempotency_key) DO UPDATE
                    SET operation_json=EXCLUDED.operation_json,run_id=EXCLUDED.run_id"""),
                    dict(params, key=op["key"], op=canonical(op), run=op.get("run_id")))
