"""PostgreSQL persistence for project-scoped MOSS caption jobs."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from .domain import ScopeContext
from .moss_caption import (
    MOSS_CAPTION_MAX_ATTEMPTS,
    MossCaptionError,
    MossCaptionJobSnapshot,
    MossCaptionTriplet,
    _job_status,
    _lease_token,
)


_JOB_SELECT = text(
    """SELECT id, workspace_id, project_id, principal_id, status, profile_id, model_id,
              model_revision, prompt_revision, request_digest, idempotency_digest,
              cancel_requested, created_at, updated_at
         FROM moss_caption_jobs
        WHERE workspace_id = :workspace_id AND project_id = :project_id AND id = :job_id"""
)
_ITEM_SELECT = text(
    """SELECT id, source_type, source_id, asset_id, output_version_id, checksum,
              mime_type, filename_stem, status, result_json, error_code, attempt,
              created_at, updated_at
         FROM moss_caption_job_items
        WHERE workspace_id = :workspace_id AND project_id = :project_id AND job_id = :job_id
        ORDER BY ordinal"""
)


def _scope(scope: ScopeContext, *, write: bool = False) -> tuple[str, str]:
    if scope.project_id is None:
        raise MossCaptionError("project_scope_required", 403)
    if write and not scope.can_write():
        raise MossCaptionError("project_write_scope_required", 403)
    return scope.workspace_id, scope.project_id


def _job_snapshot(job_row: Any, item_rows: list[Any]) -> MossCaptionJobSnapshot:
    items = []
    for row in item_rows:
        result = row["result_json"]
        if isinstance(result, str):
            result = json.loads(result)
        items.append(
            {
                "item_id": row["id"],
                "source_type": row["source_type"],
                "source_id": row["source_id"],
                "asset_id": row["asset_id"],
                "output_version_id": row["output_version_id"],
                "checksum": row["checksum"],
                "mime_type": row["mime_type"],
                "filename_stem": row["filename_stem"],
                "status": row["status"],
                "result": result,
                "error_code": row["error_code"],
                "attempt": row["attempt"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
        )
    return MossCaptionJobSnapshot.model_validate(
        {
            "job_id": job_row["id"],
            "workspace_id": job_row["workspace_id"],
            "project_id": job_row["project_id"],
            "principal_id": job_row["principal_id"],
            "status": job_row["status"],
            "profile_id": job_row["profile_id"],
            "model_id": job_row["model_id"],
            "model_revision": job_row["model_revision"],
            "prompt_revision": job_row["prompt_revision"],
            "request_digest": job_row["request_digest"],
            "idempotency_digest": job_row["idempotency_digest"],
            "cancel_requested": job_row["cancel_requested"],
            "items": items,
            "created_at": job_row["created_at"],
            "updated_at": job_row["updated_at"],
        }
    )


class PostgresMossCaptionStore:
    """Durable store with scoped queries, idempotency and expiring item leases."""

    def __init__(self, session_factory: Any, *, lease_seconds: int = 900) -> None:
        if isinstance(lease_seconds, bool) or lease_seconds < 30 or lease_seconds > 3600:
            raise ValueError("MOSS caption lease duration is outside supported bounds")
        self.session_factory = session_factory
        self.lease_seconds = lease_seconds

    async def _load(self, db: Any, workspace_id: str, project_id: str, job_id: str) -> MossCaptionJobSnapshot:
        job_result = await db.execute(
            _JOB_SELECT,
            {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id},
        )
        job_row = job_result.mappings().first()
        if job_row is None:
            raise MossCaptionError("job_not_found", 404)
        item_result = await db.execute(
            _ITEM_SELECT,
            {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id},
        )
        return _job_snapshot(job_row, list(item_result.mappings().all()))

    async def find_by_idempotency(self, scope: ScopeContext, key: str) -> MossCaptionJobSnapshot | None:
        workspace_id, project_id = _scope(scope)
        async with self.session_factory() as db:
            result = await db.execute(
                text(
                    """SELECT id FROM moss_caption_jobs
                        WHERE workspace_id=:workspace_id AND project_id=:project_id
                          AND principal_id=:principal_id AND idempotency_digest=:key"""
                ),
                {
                    "workspace_id": workspace_id,
                    "project_id": project_id,
                    "principal_id": scope.principal_id,
                    "key": key,
                },
            )
            row = result.mappings().first()
            if row is None:
                return None
            return await self._load(db, workspace_id, project_id, row["id"])

    async def create_job(self, scope: ScopeContext, job: MossCaptionJobSnapshot) -> MossCaptionJobSnapshot:
        workspace_id, project_id = _scope(scope, write=True)
        if (job.workspace_id, job.project_id, job.principal_id) != (
            workspace_id,
            project_id,
            scope.principal_id,
        ):
            raise MossCaptionError("job_scope_mismatch", 403)
        async with self.session_factory() as db:
            try:
                async with db.begin():
                    await db.execute(
                        text(
                            """INSERT INTO moss_caption_jobs
                               (id, workspace_id, project_id, principal_id, status, profile_id, model_id,
                                model_revision, prompt_revision, request_digest, idempotency_digest,
                                cancel_requested, created_at, updated_at)
                               VALUES (:id, :workspace_id, :project_id, :principal_id, :status,
                                       :profile_id, :model_id, :model_revision, :prompt_revision, :request_digest,
                                       :idempotency_digest, false, :created_at, :updated_at)"""
                        ),
                        {
                            "id": job.job_id,
                            "workspace_id": workspace_id,
                            "project_id": project_id,
                            "principal_id": scope.principal_id,
                            "status": job.status,
                            "profile_id": job.profile_id,
                            "model_id": job.model_id,
                            "model_revision": job.model_revision,
                            "prompt_revision": job.prompt_revision,
                            "request_digest": job.request_digest,
                            "idempotency_digest": job.idempotency_digest,
                            "created_at": job.created_at,
                            "updated_at": job.updated_at,
                        },
                    )
                    for ordinal, item in enumerate(job.items):
                        await db.execute(
                            text(
                                """INSERT INTO moss_caption_job_items
                                   (id, workspace_id, project_id, job_id, ordinal, source_type,
                                    source_id, asset_id, output_version_id, checksum, mime_type,
                                    filename_stem, status, attempt, created_at, updated_at)
                                   VALUES (:id, :workspace_id, :project_id, :job_id, :ordinal,
                                           :source_type, :source_id, :asset_id, :output_version_id,
                                           :checksum, :mime_type, :filename_stem, :status, 0,
                                           :created_at, :updated_at)"""
                            ),
                            {
                                "id": item.item_id,
                                "workspace_id": workspace_id,
                                "project_id": project_id,
                                "job_id": job.job_id,
                                "ordinal": ordinal,
                                "source_type": item.source_type,
                                "source_id": item.source_id,
                                "asset_id": item.asset_id,
                                "output_version_id": item.output_version_id,
                                "checksum": item.checksum,
                                "mime_type": item.mime_type,
                                "filename_stem": item.filename_stem,
                                "status": item.status,
                                "created_at": item.created_at,
                                "updated_at": item.updated_at,
                            },
                        )
            except IntegrityError as exc:
                existing = await self.find_by_idempotency(scope, job.idempotency_digest)
                if existing is None:
                    raise MossCaptionError("job_creation_conflict", 409) from exc
                if existing.request_digest != job.request_digest:
                    raise MossCaptionError("idempotency_conflict", 409) from exc
                return existing
        return job

    async def get_job(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        workspace_id, project_id = _scope(scope)
        async with self.session_factory() as db:
            return await self._load(db, workspace_id, project_id, job_id)

    async def list_jobs(self, scope: ScopeContext, limit: int) -> list[MossCaptionJobSnapshot]:
        workspace_id, project_id = _scope(scope)
        async with self.session_factory() as db:
            result = await db.execute(
                text(
                    """SELECT id FROM moss_caption_jobs
                        WHERE workspace_id=:workspace_id AND project_id=:project_id
                        ORDER BY updated_at DESC, id DESC LIMIT :limit"""
                ),
                {"workspace_id": workspace_id, "project_id": project_id, "limit": limit},
            )
            job_ids = [row["id"] for row in result.mappings().all()]
            return [await self._load(db, workspace_id, project_id, job_id) for job_id in job_ids]

    async def request_cancel(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        workspace_id, project_id = _scope(scope, write=True)
        now = datetime.now(UTC)
        async with self.session_factory() as db:
            async with db.begin():
                job_row = (
                    await db.execute(
                        text(
                            """SELECT id, status FROM moss_caption_jobs
                                WHERE workspace_id=:workspace_id AND project_id=:project_id AND id=:job_id
                                FOR UPDATE"""
                        ),
                        {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id},
                    )
                ).mappings().first()
                if job_row is None:
                    raise MossCaptionError("job_not_found", 404)
                if job_row["status"] in {"succeeded", "failed", "partial_failed", "cancelled"}:
                    return await self._load(db, workspace_id, project_id, job_id)
                await db.execute(
                    text(
                        """UPDATE moss_caption_job_items
                              SET status='cancelled', error_code=NULL, lease_token=NULL,
                                  lease_expires_at=NULL, updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id
                              AND job_id=:job_id AND status='queued'"""
                    ),
                    {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id, "now": now},
                )
                active = await db.scalar(
                    text(
                        """SELECT count(*) FROM moss_caption_job_items
                            WHERE workspace_id=:workspace_id AND project_id=:project_id
                              AND job_id=:job_id AND status='running'"""
                    ),
                    {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id},
                )
                status = "cancel_requested" if active else "cancelled"
                await db.execute(
                    text(
                        """UPDATE moss_caption_jobs SET cancel_requested=true, status=:status, updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id AND id=:job_id"""
                    ),
                    {
                        "workspace_id": workspace_id,
                        "project_id": project_id,
                        "job_id": job_id,
                        "status": status,
                        "now": now,
                    },
                )
            return await self._load(db, workspace_id, project_id, job_id)

    async def resume(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        workspace_id, project_id = _scope(scope, write=True)
        now = datetime.now(UTC)
        async with self.session_factory() as db:
            async with db.begin():
                job_row = (
                    await db.execute(
                        text(
                            """SELECT id, status FROM moss_caption_jobs
                                WHERE workspace_id=:workspace_id AND project_id=:project_id AND id=:job_id
                                FOR UPDATE"""
                        ),
                        {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id},
                    )
                ).mappings().first()
                if job_row is None:
                    raise MossCaptionError("job_not_found", 404)
                if job_row["status"] not in {"partial_failed", "failed", "cancelled"}:
                    raise MossCaptionError("job_not_resumable", 409)
                updated = await db.execute(
                    text(
                        """UPDATE moss_caption_job_items
                              SET status='queued', error_code=NULL, lease_token=NULL,
                                  lease_expires_at=NULL, attempt=0, updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id
                              AND job_id=:job_id AND status IN ('failed','cancelled')"""
                    ),
                    {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id, "now": now},
                )
                if updated.rowcount == 0:
                    raise MossCaptionError("job_has_no_retryable_items", 409)
                await db.execute(
                    text(
                        """UPDATE moss_caption_jobs SET status='queued', cancel_requested=false, updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id AND id=:job_id"""
                    ),
                    {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id, "now": now},
                )
            return await self._load(db, workspace_id, project_id, job_id)

    async def _update_job_status(self, db: Any, workspace_id: str, project_id: str, job_id: str, cancel_requested: bool, now: datetime) -> None:
        params = {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id}
        statuses = list(await db.scalars(text("""SELECT status FROM moss_caption_job_items
            WHERE workspace_id=:workspace_id AND project_id=:project_id AND job_id=:job_id"""), params))
        await db.execute(text("""UPDATE moss_caption_jobs SET status=:status, updated_at=:now
            WHERE workspace_id=:workspace_id AND project_id=:project_id AND id=:job_id"""),
            {**params, "status": _job_status(statuses, cancel_requested), "now": now})

    async def release_stale_leases(self, scope: ScopeContext, worker_id: str) -> int:
        workspace_id, project_id = _scope(scope)
        now = datetime.now(UTC)
        async with self.session_factory() as db:
            async with db.begin():
                await db.execute(text("SELECT pg_advisory_xact_lock(734233, 1)"))
                # Match the job-then-item lock order used by cancellation and completion.
                await db.execute(text("""SELECT j.id FROM moss_caption_jobs j
                    WHERE j.workspace_id=:workspace_id AND j.project_id=:project_id
                      AND EXISTS (SELECT 1 FROM moss_caption_job_items i
                          WHERE i.workspace_id=j.workspace_id AND i.project_id=j.project_id
                            AND i.job_id=j.id AND i.status='running'
                            AND starts_with(i.lease_token, CAST(:prefix AS text)))
                    ORDER BY j.id FOR UPDATE"""),
                    {"workspace_id": workspace_id, "project_id": project_id, "prefix": worker_id + "."})
                rows = (await db.execute(text("""UPDATE moss_caption_job_items i
                    SET status=CASE WHEN j.cancel_requested THEN 'cancelled' ELSE 'queued' END,
                        lease_token=NULL, lease_expires_at=NULL, error_code=NULL, updated_at=:now
                    FROM moss_caption_jobs j
                    WHERE i.workspace_id=:workspace_id AND i.project_id=:project_id
                      AND i.workspace_id=j.workspace_id AND i.project_id=j.project_id AND i.job_id=j.id
                      AND i.status='running' AND starts_with(i.lease_token, CAST(:prefix AS text))
                    RETURNING i.job_id, j.cancel_requested"""),
                    {"workspace_id": workspace_id, "project_id": project_id, "prefix": worker_id + ".", "now": now})).mappings().all()
                for job_id, cancelled in {(row["job_id"], row["cancel_requested"]) for row in rows}:
                    await self._update_job_status(db, workspace_id, project_id, job_id, cancelled, now)
                return len(rows)

    async def claim_next(self, scope: ScopeContext, worker_id: str) -> dict[str, Any] | None:
        workspace_id, project_id = _scope(scope)
        now = datetime.now(UTC)
        lease_token = _lease_token(worker_id)
        lease_expiry = now + timedelta(seconds=self.lease_seconds)
        async with self.session_factory() as db:
            async with db.begin():
                # MOSS caption inference is deliberately serialized. A
                # transaction advisory lock closes the claim race between
                # independent worker processes; the provider call itself is
                # outside the DB transaction.
                await db.execute(text("SELECT pg_advisory_xact_lock(734233, 1)"))
                active_count = await db.scalar(
                    text(
                        """SELECT count(*) FROM moss_caption_job_items
                            WHERE status='running' AND lease_expires_at > :now"""
                    ),
                    {"now": now},
                )
                if active_count:
                    return None
                # A worker may restart after a cancellation request while its
                # item lease is still marked running. Finalize expired work so
                # cancel_requested jobs cannot remain stuck indefinitely.
                await db.execute(
                    text(
                        """UPDATE moss_caption_job_items i
                              SET status='cancelled', lease_token=NULL, lease_expires_at=NULL,
                                  error_code=NULL, updated_at=:now
                             FROM moss_caption_jobs j
                            WHERE i.workspace_id=:workspace_id AND i.project_id=:project_id
                              AND i.workspace_id=j.workspace_id AND i.project_id=j.project_id AND i.job_id=j.id
                              AND j.cancel_requested=true AND i.status='running' AND i.lease_expires_at <= :now"""
                    ),
                    {"workspace_id": workspace_id, "project_id": project_id, "now": now},
                )
                await db.execute(
                    text(
                        """UPDATE moss_caption_jobs j SET status='cancelled', updated_at=:now
                            WHERE j.workspace_id=:workspace_id AND j.project_id=:project_id
                              AND j.cancel_requested=true AND j.status='cancel_requested'
                              AND NOT EXISTS (
                                  SELECT 1 FROM moss_caption_job_items i
                                   WHERE i.workspace_id=j.workspace_id AND i.project_id=j.project_id
                                     AND i.job_id=j.id AND i.status='running'
                              )"""
                    ),
                    {"workspace_id": workspace_id, "project_id": project_id, "now": now},
                )
                while True:
                    claim = (
                    await db.execute(
                        text(
                            """SELECT j.id AS job_id, i.id AS item_id, i.attempt
                                 FROM moss_caption_jobs j
                                 JOIN moss_caption_job_items i
                                   ON i.workspace_id=j.workspace_id AND i.project_id=j.project_id AND i.job_id=j.id
                                WHERE j.workspace_id=:workspace_id AND j.project_id=:project_id
                                  AND j.cancel_requested=false AND j.status IN ('queued','running')
                                  AND (i.status='queued' OR (i.status='running' AND i.lease_expires_at <= :now))
                                ORDER BY j.created_at, i.ordinal
                                LIMIT 1 FOR UPDATE OF j, i SKIP LOCKED"""
                        ),
                        {"workspace_id": workspace_id, "project_id": project_id, "now": now},
                    )
                    ).mappings().first()
                    if claim is None:
                        return None
                    if claim["attempt"] < MOSS_CAPTION_MAX_ATTEMPTS:
                        break
                    await db.execute(text("""UPDATE moss_caption_job_items
                        SET status='failed', result_json=NULL, error_code='caption_attempts_exhausted',
                            lease_token=NULL, lease_expires_at=NULL, updated_at=:now
                        WHERE workspace_id=:workspace_id AND project_id=:project_id
                          AND job_id=:job_id AND id=:item_id"""),
                        {"workspace_id": workspace_id, "project_id": project_id, "job_id": claim["job_id"], "item_id": claim["item_id"], "now": now})
                    await self._update_job_status(db, workspace_id, project_id, claim["job_id"], False, now)
                await db.execute(
                    text(
                        """UPDATE moss_caption_job_items
                              SET status='running', attempt=attempt+1, error_code=NULL,
                                  lease_token=:lease_token, lease_expires_at=:lease_expires_at,
                                  updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id
                              AND job_id=:job_id AND id=:item_id"""
                    ),
                    {
                        "workspace_id": workspace_id,
                        "project_id": project_id,
                        "job_id": claim["job_id"],
                        "item_id": claim["item_id"],
                        "lease_token": lease_token,
                        "lease_expires_at": lease_expiry,
                        "now": now,
                    },
                )
                await db.execute(
                    text(
                        """UPDATE moss_caption_jobs SET status='running', updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id AND id=:job_id"""
                    ),
                    {"workspace_id": workspace_id, "project_id": project_id, "job_id": claim["job_id"], "now": now},
                )
            job = await self._load(db, workspace_id, project_id, claim["job_id"])
            item = next(row for row in job.items if row.item_id == claim["item_id"])
            return {"job": job, "item": item, "lease_token": lease_token, "worker_id": worker_id}

    async def renew_lease(
        self, scope: ScopeContext, job_id: str, item_id: str, lease_token: str
    ) -> bool:
        workspace_id, project_id = _scope(scope)
        now = datetime.now(UTC)
        lease_expiry = now + timedelta(seconds=self.lease_seconds)
        async with self.session_factory() as db:
            async with db.begin():
                renewed = await db.scalar(
                    text(
                        """UPDATE moss_caption_job_items
                              SET lease_expires_at=:lease_expires_at, updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id
                              AND job_id=:job_id AND id=:item_id AND status='running'
                              AND lease_token=:lease_token AND lease_expires_at > :now
                            RETURNING id"""
                    ),
                    {
                        "workspace_id": workspace_id,
                        "project_id": project_id,
                        "job_id": job_id,
                        "item_id": item_id,
                        "lease_token": lease_token,
                        "lease_expires_at": lease_expiry,
                        "now": now,
                    },
                )
                return renewed is not None

    async def _finish_item(
        self,
        scope: ScopeContext,
        job_id: str,
        item_id: str,
        lease_token: str,
        *,
        result: MossCaptionTriplet | None,
        error_code: str | None,
    ) -> MossCaptionJobSnapshot:
        workspace_id, project_id = _scope(scope)
        now = datetime.now(UTC)
        if error_code is not None and not _SAFE_ERROR_CODE.fullmatch(error_code):
            error_code = "provider_failed"
        async with self.session_factory() as db:
            async with db.begin():
                job_row = (
                    await db.execute(
                        text(
                            """SELECT cancel_requested FROM moss_caption_jobs
                                WHERE workspace_id=:workspace_id AND project_id=:project_id AND id=:job_id
                                FOR UPDATE"""
                        ),
                        {"workspace_id": workspace_id, "project_id": project_id, "job_id": job_id},
                    )
                ).mappings().first()
                if job_row is None:
                    raise MossCaptionError("job_not_found", 404)
                item_row = (
                    await db.execute(
                        text(
                            """SELECT id, status, lease_token, lease_expires_at FROM moss_caption_job_items
                                WHERE workspace_id=:workspace_id AND project_id=:project_id
                                  AND job_id=:job_id AND id=:item_id FOR UPDATE"""
                        ),
                        {
                            "workspace_id": workspace_id,
                            "project_id": project_id,
                            "job_id": job_id,
                            "item_id": item_id,
                        },
                    )
                ).mappings().first()
                if item_row is None:
                    raise MossCaptionError("job_item_not_found", 404)
                if (
                    item_row["status"] != "running"
                    or item_row["lease_token"] != lease_token
                    or item_row["lease_expires_at"] is None
                    or item_row["lease_expires_at"] <= now
                ):
                    raise MossCaptionError("job_item_lease_lost", 409)
                terminal = "cancelled" if job_row["cancel_requested"] else ("succeeded" if result is not None else "failed")
                await db.execute(
                    text(
                        """UPDATE moss_caption_job_items
                              SET status=:status, result_json=CAST(:result_json AS jsonb),
                                  error_code=:error_code, lease_token=NULL, lease_expires_at=NULL,
                                  updated_at=:now
                            WHERE workspace_id=:workspace_id AND project_id=:project_id
                              AND job_id=:job_id AND id=:item_id AND lease_token=:lease_token"""
                    ),
                    {
                        "workspace_id": workspace_id,
                        "project_id": project_id,
                        "job_id": job_id,
                        "item_id": item_id,
                        "lease_token": lease_token,
                        "status": terminal,
                        "result_json": json.dumps(result.model_dump(mode="json")) if terminal == "succeeded" and result else None,
                        "error_code": error_code if terminal == "failed" else None,
                        "now": now,
                    },
                )
                await self._update_job_status(db, workspace_id, project_id, job_id, job_row["cancel_requested"], now)
            return await self._load(db, workspace_id, project_id, job_id)

    async def complete_item(
        self,
        scope: ScopeContext,
        job_id: str,
        item_id: str,
        lease_token: str,
        result: MossCaptionTriplet,
    ) -> MossCaptionJobSnapshot:
        # The SQL lease token is checked in the UPDATE predicate below to fence stale workers.
        return await self._finish_item(scope, job_id, item_id, lease_token, result=result, error_code=None)

    async def fail_item(
        self,
        scope: ScopeContext,
        job_id: str,
        item_id: str,
        lease_token: str,
        error_code: str,
    ) -> MossCaptionJobSnapshot:
        return await self._finish_item(scope, job_id, item_id, lease_token, result=None, error_code=error_code)


__all__ = ["PostgresMossCaptionStore"]
