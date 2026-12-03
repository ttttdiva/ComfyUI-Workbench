"""既存PostgreSQL内のプレビズ制作保存。Run作成まで同transactionに含める。"""

from __future__ import annotations

import copy
from contextlib import asynccontextmanager
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .models import PrevisVideoSessionRecord, PrevisVideoStageRecord
from .previs_video import _get, _require, _scope


class _PostgresPrevisTransaction:
    def __init__(self, db, scope, document, stages):
        self.db, self.scope, self.session, self.stages = db, scope, document, stages

    async def enqueue(self, request, key):
        from .repository import PostgresRunRepository

        return await PostgresRunRepository(self.db).create_run(self.scope, request, key)


class PostgresPrevisVideoStore:
    def __init__(self, session_factory):
        self.session_factory = session_factory

    def _scope_filter(self, model, scope):
        workspace, project = _scope(scope)
        return (model.workspace_id == workspace, model.project_id == project)

    async def create_session(self, scope, document, key, request_digest):
        workspace, project = _scope(scope, write=True)
        principal_id = _get(scope, "principal_id")
        async with self.session_factory() as db:
            query = select(PrevisVideoSessionRecord).where(
                *self._scope_filter(PrevisVideoSessionRecord, scope),
                PrevisVideoSessionRecord.principal_id == principal_id,
                PrevisVideoSessionRecord.idempotency_key == key,
            )
            existing = await db.scalar(query.with_for_update())
            if existing:
                _require(
                    existing.request_digest == request_digest,
                    "previs_idempotency_conflict",
                    409,
                )
                return copy.deepcopy(existing.document_json)
            row = PrevisVideoSessionRecord(
                id=document["session_id"],
                workspace_id=workspace,
                project_id=project,
                principal_id=principal_id,
                idempotency_key=key,
                request_digest=request_digest,
                revision=document["revision"],
                document_json=copy.deepcopy(document),
                updated_at=datetime.fromisoformat(document["updated_at"]),
            )
            db.add(row)
            try:
                await db.commit()
            except IntegrityError:
                await db.rollback()
                existing = await db.scalar(query)
                if existing is None:
                    raise
                _require(
                    existing.request_digest == request_digest,
                    "previs_idempotency_conflict",
                    409,
                )
                return copy.deepcopy(existing.document_json)
            return copy.deepcopy(document)

    async def list_sessions(self, scope):
        async with self.session_factory() as db:
            rows = await db.scalars(
                select(PrevisVideoSessionRecord)
                .where(*self._scope_filter(PrevisVideoSessionRecord, scope))
                .order_by(PrevisVideoSessionRecord.updated_at.desc())
                .limit(100)
            )
            return [copy.deepcopy(row.document_json) for row in rows]

    @asynccontextmanager
    async def transaction(self, scope, session_id):
        workspace, project = _scope(scope)
        async with self.session_factory() as db:
            try:
                row = await db.scalar(
                    select(PrevisVideoSessionRecord)
                    .where(
                        *self._scope_filter(PrevisVideoSessionRecord, scope),
                        PrevisVideoSessionRecord.id == session_id,
                    )
                    .with_for_update()
                )
                _require(row is not None, "previs_session_not_found", 404)
                rows = list(
                    await db.scalars(
                        select(PrevisVideoStageRecord)
                        .where(
                            *self._scope_filter(PrevisVideoStageRecord, scope),
                            PrevisVideoStageRecord.session_id == session_id,
                        )
                        .order_by(
                            PrevisVideoStageRecord.created_at, PrevisVideoStageRecord.id
                        )
                        .with_for_update()
                    )
                )
                existing = {item.id: item for item in rows}
                tx = _PostgresPrevisTransaction(
                    db,
                    scope,
                    copy.deepcopy(row.document_json),
                    [copy.deepcopy(item.snapshot_json) for item in rows],
                )
                yield tx
                row.document_json = copy.deepcopy(tx.session)
                row.revision = tx.session["revision"]
                row.updated_at = datetime.fromisoformat(tx.session["updated_at"])
                # 依存するfinalより先にDepth行をflushし、複合FKの作成順を保証する。
                for stage in tx.stages:
                    stored = existing.get(stage["stage_id"])
                    if stored is None:
                        stored = PrevisVideoStageRecord(
                            id=stage["stage_id"],
                            workspace_id=workspace,
                            project_id=project,
                            session_id=session_id,
                            stage=stage["stage"],
                            created_at=datetime.fromisoformat(stage["created_at"]),
                        )
                        db.add(stored)
                    elif stored.run_id is not None:
                        previous = stored.snapshot_json
                        _require(
                            previous["request_snapshot"] == stage["request_snapshot"]
                            and previous["approval"] == stage["approval"]
                            and stored.run_id == stage["run_id"],
                            "previs_enqueued_snapshot_is_immutable",
                            409,
                        )
                    stored.request_digest = stage["request_digest"]
                    stored.dependency_digest = stage["dependency_digest"]
                    stored.run_id = stage["run_id"]
                    stored.output_version_id = stage["output_version_id"]
                    stored.depth_stage_id = stage["depth_stage_id"]
                    stored.snapshot_json = copy.deepcopy(stage)
                    await db.flush()
                await db.commit()
            except BaseException:
                await db.rollback()
                raise
