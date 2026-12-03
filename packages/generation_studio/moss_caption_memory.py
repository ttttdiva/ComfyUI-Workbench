"""Test and explicit fake store for MOSS caption service contract tests.

Production composition must use :class:`PostgresMossCaptionStore`; this store
is intentionally process-local and provides no durability guarantee.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from .domain import ScopeContext
from .moss_caption import (MOSS_CAPTION_MAX_ATTEMPTS, MossCaptionError, MossCaptionJobSnapshot,
                           MossCaptionTriplet, _job_status, _lease_token)


def _now() -> datetime:
    return datetime.now(UTC)


class InMemoryMossCaptionStore:
    def __init__(self, *, lease_seconds: int = 900) -> None:
        self._jobs: dict[str, MossCaptionJobSnapshot] = {}
        self._keys: dict[tuple[str, str, str, str], str] = {}
        self._leases: dict[tuple[str, str], tuple[str, datetime]] = {}
        self._lock = asyncio.Lock()
        self.lease_seconds = lease_seconds

    @staticmethod
    def _check(scope: ScopeContext, job: MossCaptionJobSnapshot | None = None, *, write: bool = False) -> tuple[str, str]:
        if scope.project_id is None:
            raise MossCaptionError("project_scope_required", 403)
        if write and not scope.can_write():
            raise MossCaptionError("project_write_scope_required", 403)
        if job and (job.workspace_id != scope.workspace_id or job.project_id != scope.project_id):
            raise MossCaptionError("job_not_found", 404)
        return scope.workspace_id, scope.project_id

    def _owned_job(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        self._check(scope)
        job = self._jobs.get(job_id)
        if job is None or job.workspace_id != scope.workspace_id or job.project_id != scope.project_id:
            raise MossCaptionError("job_not_found", 404)
        return job

    async def find_by_idempotency(self, scope: ScopeContext, key: str) -> MossCaptionJobSnapshot | None:
        workspace, project = self._check(scope)
        async with self._lock:
            job_id = self._keys.get((workspace, project, scope.principal_id, key))
            return self._jobs[job_id].model_copy(deep=True) if job_id else None

    async def create_job(self, scope: ScopeContext, job: MossCaptionJobSnapshot) -> MossCaptionJobSnapshot:
        workspace, project = self._check(scope, job, write=True)
        if job.principal_id != scope.principal_id:
            raise MossCaptionError("job_scope_mismatch", 403)
        key = (workspace, project, scope.principal_id, job.idempotency_digest)
        async with self._lock:
            old_id = self._keys.get(key)
            if old_id:
                old = self._jobs[old_id]
                if old.request_digest != job.request_digest:
                    raise MossCaptionError("idempotency_conflict", 409)
                return old.model_copy(deep=True)
            self._jobs[job.job_id] = job.model_copy(deep=True)
            self._keys[key] = job.job_id
            return job.model_copy(deep=True)

    async def get_job(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        async with self._lock:
            return self._owned_job(scope, job_id).model_copy(deep=True)

    async def list_jobs(self, scope: ScopeContext, limit: int) -> list[MossCaptionJobSnapshot]:
        self._check(scope)
        async with self._lock:
            rows = [
                job for job in self._jobs.values()
                if job.workspace_id == scope.workspace_id and job.project_id == scope.project_id
            ]
            rows.sort(key=lambda row: (row.updated_at, row.job_id), reverse=True)
            return [row.model_copy(deep=True) for row in rows[:limit]]

    async def request_cancel(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        self._check(scope, write=True)
        async with self._lock:
            job = self._owned_job(scope, job_id)
            if job.status in {"succeeded", "failed", "partial_failed", "cancelled"}:
                return job.model_copy(deep=True)
            now = _now()
            items = []
            for item in job.items:
                if item.status == "queued":
                    items.append(item.model_copy(update={"status": "cancelled", "updated_at": now}))
                else:
                    items.append(item)
            running = any(item.status == "running" for item in items)
            status = "cancel_requested" if running else "cancelled"
            updated = job.model_copy(
                update={"status": status, "cancel_requested": True, "items": tuple(items), "updated_at": now}
            )
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    async def resume(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        self._check(scope, write=True)
        async with self._lock:
            job = self._owned_job(scope, job_id)
            if job.status not in {"partial_failed", "failed", "cancelled"}:
                raise MossCaptionError("job_not_resumable", 409)
            now = _now()
            items = tuple(
                item.model_copy(update={"status": "queued", "error_code": None, "attempt": 0, "updated_at": now})
                if item.status in {"failed", "cancelled"}
                else item
                for item in job.items
            )
            if not any(item.status == "queued" for item in items):
                raise MossCaptionError("job_has_no_retryable_items", 409)
            updated = job.model_copy(
                update={"status": "queued", "cancel_requested": False, "items": items, "updated_at": now}
            )
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    async def release_stale_leases(self, scope: ScopeContext, worker_id: str) -> int:
        self._check(scope)
        now = _now()
        count = 0
        async with self._lock:
            for job in list(self._jobs.values()):
                if job.workspace_id != scope.workspace_id or job.project_id != scope.project_id:
                    continue
                items = list(job.items)
                changed = False
                for index, item in enumerate(items):
                    key = (job.job_id, item.item_id)
                    lease = self._leases.get(key)
                    if item.status == "running" and lease and lease[0].startswith(worker_id + "."):
                        items[index] = item.model_copy(update={"status": "cancelled" if job.cancel_requested else "queued", "error_code": None, "updated_at": now})
                        self._leases.pop(key, None)
                        count += 1
                        changed = True
                if changed:
                    self._jobs[job.job_id] = job.model_copy(update={"items": tuple(items), "status": _job_status([i.status for i in items], job.cancel_requested), "updated_at": now})
        return count

    async def claim_next(self, scope: ScopeContext, worker_id: str) -> dict[str, Any] | None:
        self._check(scope)
        now = _now()
        async with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda row: (row.created_at, row.job_id))
            for job in ordered:
                if job.workspace_id == scope.workspace_id and job.project_id == scope.project_id and job.cancel_requested:
                    items = list(job.items)
                    changed = False
                    for index, item in enumerate(items):
                        lease = self._leases.get((job.job_id, item.item_id))
                        if item.status == "running" and lease is not None and lease[1] <= now:
                            items[index] = item.model_copy(
                                update={"status": "cancelled", "error_code": None, "updated_at": now}
                            )
                            self._leases.pop((job.job_id, item.item_id), None)
                            changed = True
                    if changed:
                        running = any(item.status == "running" for item in items)
                        status = "cancel_requested" if running else "cancelled"
                        updated = job.model_copy(
                            update={"status": status, "items": tuple(items), "updated_at": now}
                        )
                        self._jobs[job.job_id] = updated
                    continue
                if job.workspace_id != scope.workspace_id or job.project_id != scope.project_id or job.cancel_requested:
                    continue
                if job.status not in {"queued", "running"}:
                    continue
                for index, item in enumerate(job.items):
                    key = (job.job_id, item.item_id)
                    lease = self._leases.get(key)
                    reclaim = item.status == "running" and lease is not None and lease[1] <= now
                    if item.status != "queued" and not reclaim:
                        continue
                    items = list(job.items)
                    if item.attempt >= MOSS_CAPTION_MAX_ATTEMPTS:
                        items[index] = item.model_copy(update={"status": "failed", "result": None, "error_code": "caption_attempts_exhausted", "updated_at": now})
                        self._leases.pop(key, None)
                        job = job.model_copy(update={"items": tuple(items), "status": _job_status([i.status for i in items], job.cancel_requested), "updated_at": now})
                        self._jobs[job.job_id] = job
                        continue
                    token = _lease_token(worker_id)
                    items[index] = item.model_copy(
                        update={"status": "running", "attempt": item.attempt + 1, "error_code": None, "updated_at": now}
                    )
                    updated = job.model_copy(update={"status": "running", "items": tuple(items), "updated_at": now})
                    self._jobs[job.job_id] = updated
                    self._leases[key] = (token, now + timedelta(seconds=self.lease_seconds))
                    return {
                        "job": updated.model_copy(deep=True),
                        "item": items[index].model_copy(deep=True),
                        "lease_token": token,
                        "worker_id": worker_id,
                    }
        return None

    async def _finish(
        self,
        scope: ScopeContext,
        job_id: str,
        item_id: str,
        lease_token: str,
        *,
        result: MossCaptionTriplet | None,
        error_code: str | None,
    ) -> MossCaptionJobSnapshot:
        self._check(scope)
        now = _now()
        async with self._lock:
            job = self._owned_job(scope, job_id)
            index = next((i for i, item in enumerate(job.items) if item.item_id == item_id), None)
            if index is None:
                raise MossCaptionError("job_item_not_found", 404)
            item = job.items[index]
            lease = self._leases.get((job_id, item_id))
            if item.status != "running" or lease is None or lease[0] != lease_token:
                raise MossCaptionError("job_item_lease_lost", 409)
            terminal_status = "cancelled" if job.cancel_requested else ("succeeded" if result else "failed")
            next_item = item.model_copy(
                update={
                    "status": terminal_status,
                    "result": result if terminal_status == "succeeded" else None,
                    "error_code": error_code if terminal_status == "failed" else None,
                    "updated_at": now,
                }
            )
            items = list(job.items)
            items[index] = next_item
            self._leases.pop((job_id, item_id), None)
            job_status = _job_status([row.status for row in items], job.cancel_requested)
            updated = job.model_copy(update={"status": job_status, "items": tuple(items), "updated_at": now})
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    async def renew_lease(
        self, scope: ScopeContext, job_id: str, item_id: str, lease_token: str
    ) -> bool:
        self._check(scope)
        now = _now()
        async with self._lock:
            job = self._owned_job(scope, job_id)
            item = next((row for row in job.items if row.item_id == item_id), None)
            lease = self._leases.get((job_id, item_id))
            if (
                item is None
                or item.status != "running"
                or lease is None
                or lease[0] != lease_token
                or lease[1] <= now
            ):
                return False
            self._leases[(job_id, item_id)] = (
                lease_token,
                now + timedelta(seconds=self.lease_seconds),
            )
            return True

    async def complete_item(
        self, scope: ScopeContext, job_id: str, item_id: str, lease_token: str, result: MossCaptionTriplet
    ) -> MossCaptionJobSnapshot:
        return await self._finish(scope, job_id, item_id, lease_token, result=result, error_code=None)

    async def fail_item(
        self, scope: ScopeContext, job_id: str, item_id: str, lease_token: str, error_code: str
    ) -> MossCaptionJobSnapshot:
        return await self._finish(scope, job_id, item_id, lease_token, result=None, error_code=error_code)


__all__ = ["InMemoryMossCaptionStore"]
