"""HTTP API for project-scoped MOSS caption jobs and saved sidecars."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field

from generation_studio.domain import ScopeContext
from generation_studio.moss_caption import (
    MossCaptionCreateInput,
    MossCaptionError,
    MossCaptionJobSnapshot,
)


class MossCaptionExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["sd_scripts", "json"]
    item_ids: list[str] | None = Field(default=None, max_length=200)


def _service(state: Any) -> Any:
    service = getattr(state, "moss_caption_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="moss_caption_service_unavailable")
    return service


def _job_summary(job: MossCaptionJobSnapshot) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "status": job.status,
        "profile_id": job.profile_id,
        "model_revision": job.model_revision,
        "prompt_revision": job.prompt_revision,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "counts": job.counts,
    }


def _job_detail(job: MossCaptionJobSnapshot) -> dict[str, Any]:
    summary = _job_summary(job)
    summary["items"] = [
        {
            "item_id": item.item_id,
            "source_type": item.source_type,
            "source_id": item.source_id,
            "asset_id": item.asset_id,
            "output_version_id": item.output_version_id,
            "checksum": item.checksum,
            "status": item.status,
            "result": item.result.model_dump(mode="json") if item.result else None,
            "error_code": item.error_code,
            "created_at": item.created_at,
            "updated_at": item.updated_at,
        }
        for item in job.items
    ]
    return summary


def _raise_http(exc: MossCaptionError) -> None:
    raise HTTPException(status_code=exc.status_code, detail=exc.code) from exc


def create_moss_caption_router(state_dependency: Any, scope_dependency: Any) -> APIRouter:
    router = APIRouter(prefix="/api/v1/moss-captions", tags=["moss-captions"])

    @router.get("/capabilities")
    async def capabilities(
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project_scope_required")
        try:
            return _service(state).capabilities(current_scope).model_dump(mode="json")
        except MossCaptionError as exc:
            _raise_http(exc)

    @router.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def create_job(
        payload: MossCaptionCreateInput,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        try:
            job = await _service(state).create_job(current_scope, payload)
            return _job_detail(job)
        except MossCaptionError as exc:
            _raise_http(exc)

    @router.get("/jobs")
    async def list_jobs(
        limit: int = Query(default=50, ge=1, le=100),
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        try:
            jobs = await _service(state).list_jobs(current_scope, limit=limit)
            return {"jobs": [_job_summary(job) for job in jobs]}
        except MossCaptionError as exc:
            _raise_http(exc)

    @router.get("/jobs/{job_id}")
    async def get_job(
        job_id: str,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        try:
            return _job_detail(await _service(state).get_job(current_scope, job_id))
        except MossCaptionError as exc:
            _raise_http(exc)

    @router.post("/jobs/{job_id}/cancel")
    async def cancel_job(
        job_id: str,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        try:
            return _job_detail(await _service(state).cancel_job(current_scope, job_id))
        except MossCaptionError as exc:
            _raise_http(exc)

    @router.post("/jobs/{job_id}/resume")
    async def resume_job(
        job_id: str,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        try:
            return _job_detail(await _service(state).resume_job(current_scope, job_id))
        except MossCaptionError as exc:
            _raise_http(exc)

    @router.post("/jobs/{job_id}/export")
    async def export_job(
        job_id: str,
        payload: MossCaptionExportRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> Response:
        try:
            filename, content = await _service(state).export_job(
                current_scope,
                job_id,
                output_format=payload.format,
                item_ids=payload.item_ids,
            )
            return Response(
                content=content,
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename}"',
                    "Cache-Control": "no-store",
                },
            )
        except MossCaptionError as exc:
            _raise_http(exc)

    return router


__all__ = ["MossCaptionExportRequest", "create_moss_caption_router"]
