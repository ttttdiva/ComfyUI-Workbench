"""作画計画 (drawing_plan.v1) のLLM生成ルート（計画候補の生成のみ）。

既存 ``create_drawing_plan_router`` と同じ scoped service / require_write
に接続する。計画候補の生成だけを行い、Sequence への保存（正式計画への
採用）は行わない。採用は既存 ``PUT /sequences/{id}/drawing-plan`` の
明示操作に任せる。画像生成へは送らない。通常 Storyboard の経路は従来
どおり使える。初回入力の原稿 snapshot は PromptJob 作成前に
DrawingPlanService.save_source_snapshot で保存する（正式計画の保存ではない）。
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.drawing_plan_planner import (
    DrawingPlanPlannerError,
    DrawingPlanPlannerNotFound,
    DrawingPlanPlannerRequest,
    DrawingPlanPlannerScopeError,
    DrawingPlanPlannerUnavailable,
    DrawingPlanPlannerValidationError,
    DrawingPlanPlanningPending,
    PromptStoreDrawingPlanProvider,
    drawing_plan_job_sequence_id,
    load_pinned_source_document,
)
from generation_studio.sequence import SequenceConflict, SequenceError, SequenceNotFound
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class DrawingPlanPlanRequest(BaseModel):
    """計画生成の HTTP 入力。source_document 省略時は保存済み計画の pin を使う。
    recovery_job_id 付きの省略時は job に pin された snapshot を使う。"""

    model_config = ConfigDict(extra="forbid")

    sequence_revision: int | None = Field(default=None, ge=1)
    source_document: dict[str, Any] | None = None
    source_ranges: list[dict[str, Any]] = Field(min_length=1, max_length=64)
    characters: list[dict[str, Any]] = Field(default_factory=list, max_length=32)
    mode: str = Field(default="manga", pattern=r"^(manga|illustration)$")
    render_method: str = Field(default="page_direct", pattern=r"^(page_direct|individual_panels)$")
    dialogue_policy: str = Field(default="faithful", pattern=r"^(faithful|preserve_all)$")
    direction: str = Field(default="", max_length=2_000)
    provider_id: str | None = Field(default=None, max_length=64)
    model_id: str | None = Field(default=None, max_length=128)
    operation_idempotency_key: str | None = Field(default=None, max_length=200)
    external_egress_approved: bool = False
    max_cost_micros: int | None = Field(default=None, ge=1, le=1_000_000_000)
    reasoning_effort: str | None = Field(
        default=None, min_length=3, max_length=8,
        validation_alias=AliasChoices("reasoning_effort", "reasoningEffort"),
    )
    plan_id: str | None = Field(default=None, max_length=200)
    title: str | None = Field(default=None, max_length=200)
    recovery_job_id: str | None = Field(default=None, max_length=200)

    @field_validator("reasoning_effort")
    @classmethod
    def valid_reasoning_effort(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[a-z]+", value):
            raise ValueError("reasoning_effort must be a bounded server-owned value")
        return value


def create_drawing_plan_planning_router(
    service: Any | None = None,
    *,
    service_dependency: Callable[..., Any] | None = None,
    auth_dependency: Callable[..., Any] | None = None,
    write_guard: Callable[[Any], Any] | None = None,
    prompt_store: Any | None = None,
    prompt_store_dependency: Callable[..., Any] | None = None,
    prefix: str = "/api/v1",
) -> APIRouter:
    """作画計画の LLM 生成ルーターを構築する。

    ``service`` / ``service_dependency`` / ``auth_dependency`` /
    ``write_guard`` は ``create_drawing_plan_router`` と同じ意味で使う。
    ``prompt_store`` は既存の server-owned PromptStore。省略時は
    ``request.app.state.studio.llm_store`` を使う。
    """

    router = APIRouter(prefix=prefix, tags=["drawing-plan-planning"])

    async def _maybe(value: Any) -> Any:
        return await value if inspect.isawaitable(value) else value

    async def require_auth(request: Request) -> Any:
        if auth_dependency is None:
            return None
        try:
            value = auth_dependency(request)
        except TypeError:
            value = auth_dependency()
        return await _maybe(value)

    async def resolve_service(request: Request) -> Any:
        auth_value = await require_auth(request)
        candidate = service_dependency() if service_dependency is not None else service
        if candidate is None:
            raise HTTPException(status_code=503, detail="Sequence persistence is not configured")
        scope = getattr(auth_value, "scope", auth_value)
        binder = getattr(candidate, "for_scope", None) or getattr(candidate, "with_scope", None)
        if callable(binder) and scope is not None:
            candidate = binder(scope)
        return await _maybe(candidate)

    async def resolve_scope(request: Request) -> Any:
        auth_value = await require_auth(request)
        return getattr(auth_value, "scope", auth_value)

    def resolve_prompt_store(request: Request) -> Any:
        if prompt_store_dependency is not None:
            candidate = prompt_store_dependency()
        elif prompt_store is not None:
            candidate = prompt_store
        else:
            app_state = getattr(getattr(request, "app", None), "state", None)
            studio_state = getattr(app_state, "studio", None) if app_state is not None else None
            candidate = (
                getattr(studio_state, "llm_store", None) if studio_state is not None else None
            )
            if candidate is None and app_state is not None:
                candidate = getattr(app_state, "llm_store", None)
        if candidate is None or not all(
            callable(getattr(candidate, method, None)) for method in ("create_job", "get_draft")
        ):
            raise DrawingPlanPlannerUnavailable("Drawing plan Assistant provider is not configured")
        return candidate

    async def require_write(current_service: Any) -> Any:
        if write_guard is not None:
            result = write_guard(current_service)
            await _maybe(result)
        return current_service

    def _error_response(exc: DrawingPlanPlannerError, status_code: int) -> HTTPException:
        detail: dict[str, Any] = {
            "code": getattr(exc, "code", "drawing_plan_planner_error"),
            "message": str(exc),
        }
        issues = getattr(exc, "issues", None)
        if issues:
            detail["issues"] = list(issues)
        if isinstance(exc, DrawingPlanPlannerScopeError):
            detail["unprocessed_ranges"] = exc.unprocessed_ranges
            detail["suggested_chunks"] = exc.suggested_chunks
            detail["selection_chars"] = exc.selection_chars
            detail["budget_bytes"] = exc.budget_bytes
        return HTTPException(status_code=status_code, detail=detail)

    @router.post(
        "/sequences/{sequence_id}/drawing-plan/plan",
        response_model=None,
        status_code=status.HTTP_201_CREATED,
    )
    async def plan_drawing_plan(
        sequence_id: str,
        payload: DrawingPlanPlanRequest,
        request: Request,
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        await require_write(current_service)
        try:
            sequence = await _maybe(current_service.get(sequence_id))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if sequence is None:
            raise HTTPException(status_code=404, detail="Sequence not found")
        current_revision = (
            sequence.revision if hasattr(sequence, "revision") else sequence.get("revision")
        )
        if payload.sequence_revision is not None and payload.sequence_revision != current_revision:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "sequence_revision_conflict",
                    "message": "sequence changed; reload before planning",
                },
            )
        drawing_plans = DrawingPlanService(current_service)
        try:
            provider = PromptStoreDrawingPlanProvider(
                resolve_prompt_store(request),
                scope=scope,
                recovery_job_id=payload.recovery_job_id,
                drawing_plan_service=drawing_plans,
            )
        except DrawingPlanPlannerUnavailable as exc:
            raise _error_response(exc, 503) from exc
        try:
            source_document = payload.source_document
            if source_document is None:
                if payload.recovery_job_id is not None:
                    source_document = await provider.load_recovery_source_document(sequence_id)
                else:
                    source_document = await load_pinned_source_document(drawing_plans, sequence_id)
            planner_request = DrawingPlanPlannerRequest.model_validate(
                {
                    "sequence_id": sequence_id,
                    "sequence_revision": payload.sequence_revision or current_revision,
                    "source_document": source_document,
                    "source_ranges": payload.source_ranges,
                    "characters": payload.characters,
                    "mode": payload.mode,
                    "render_method": payload.render_method,
                    "dialogue_policy": payload.dialogue_policy,
                    "direction": payload.direction,
                    "provider_id": payload.provider_id,
                    "model_id": payload.model_id,
                    "operation_idempotency_key": payload.operation_idempotency_key,
                    "external_egress_approved": payload.external_egress_approved,
                    "max_cost_micros": payload.max_cost_micros,
                    "reasoning_effort": payload.reasoning_effort,
                    "plan_id": payload.plan_id,
                    "title": payload.title,
                }
            )
        except DrawingPlanPlannerNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (DrawingPlanPlannerValidationError, ValueError) as exc:
            issues = getattr(exc, "issues", None)
            detail: dict[str, Any] = {
                "code": getattr(exc, "code", "invalid_drawing_plan_proposal"),
                "message": str(exc),
            }
            if issues:
                detail["issues"] = list(issues)
            raise HTTPException(status_code=422, detail=detail) from exc
        try:
            return await provider.plan_drawing_plan(planner_request)
        except DrawingPlanPlanningPending as exc:
            detail: dict[str, Any] = {
                "code": "drawing_plan_planning_pending",
                "job_id": exc.job_id,
                "status": "pending",
            }
            if exc.sequence_revision is not None:
                detail["sequence_revision"] = exc.sequence_revision
            if exc.source_snapshot_sha256:
                detail["source_snapshot_sha256"] = exc.source_snapshot_sha256
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={"detail": detail},
            )
        except DrawingPlanPlannerScopeError as exc:
            raise _error_response(exc, 422) from exc
        except DrawingPlanPlannerValidationError as exc:
            raise _error_response(exc, 422) from exc
        except DrawingPlanPlannerNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DrawingPlanPlannerUnavailable as exc:
            raise _error_response(exc, 503) from exc
        except DrawingPlanPlannerError as exc:
            raise _error_response(exc, 422) from exc
        except SequenceConflict as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": getattr(exc, "code", None) or "sequence_revision_conflict",
                    "message": str(exc),
                },
            ) from exc
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/sequences/{sequence_id}/drawing-plan/jobs/{job_id}", response_model=None)
    async def get_drawing_plan_job(
        sequence_id: str,
        job_id: str,
        request: Request,
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        try:
            store = resolve_prompt_store(request)
        except DrawingPlanPlannerUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        try:
            sequence = await _maybe(current_service.get(sequence_id))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if sequence is None:
            raise HTTPException(status_code=404, detail="Sequence not found")
        getter = getattr(store, "get_job", None)
        if not callable(getter):
            raise HTTPException(status_code=503, detail="PromptStore job reader is not configured")
        try:
            job = getter(scope, job_id)
            job = await _maybe(job)
        except Exception as exc:
            raise HTTPException(status_code=404, detail="Drawing plan job is not found") from exc
        if job is None:
            raise HTTPException(status_code=404, detail="Drawing plan job is not found")
        if drawing_plan_job_sequence_id(job) != sequence_id:
            raise HTTPException(status_code=404, detail="Drawing plan job is not found")
        return {
            "job_id": getattr(job, "job_id", None)
            or (job.get("job_id") if isinstance(job, dict) else job_id),
            "status": getattr(job, "status", None)
            or (job.get("status") if isinstance(job, dict) else None),
            "draft_id": getattr(job, "draft_id", None)
            or (job.get("draft_id") if isinstance(job, dict) else None),
            "request_digest": getattr(job, "request_digest", None)
            or (job.get("request_digest") if isinstance(job, dict) else None),
        }

    return router
