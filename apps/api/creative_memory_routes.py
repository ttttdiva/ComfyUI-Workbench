"""Authenticated HTTP boundary for Creative Memory."""
# ruff: noqa: B008
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from generation_studio.creative_memory import (
    AttemptInput,
    CreativeMemoryConflict,
    CreativeMemoryError,
    CreativeMemoryNotFound,
    FeedbackInput,
    GoalInput,
    InterventionInput,
    LessonStatus,
    MemoryScope,
    PairwiseInput,
    RetrievalContext,
    Verdict,
)
from generation_studio.creative_memory_llm import CreativeMemoryAssistantOptions
from generation_studio.domain import ScopeContext
from generation_studio.security import reject_secret_or_path
from pydantic import BaseModel, ConfigDict, Field


class InterventionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    deprecated: bool | None = None
    do_not_use: bool | None = None


class AttributionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    direction: Verdict | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    status: str | None = Field(default=None, pattern=r"^(hypothesis|confirmed|rejected|deprecated)$")


class LessonCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1, max_length=16000)
    facet_canonicals: tuple[str, ...] = Field(default=(), max_length=64)
    supporting_evidence_ids: tuple[str, ...] = Field(default=(), max_length=256)
    contradictory_evidence_ids: tuple[str, ...] = Field(default=(), max_length=256)
    applicable_context: dict[str, Any] = Field(default_factory=dict, max_length=64)
    memory_scope: MemoryScope = Field(default_factory=MemoryScope)
    provenance: dict[str, Any] = Field(default_factory=dict, max_length=64)


class LessonPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str | None = Field(default=None, min_length=1, max_length=16000)
    status: LessonStatus | None = None
    pinned: bool | None = None
    do_not_use: bool | None = None
    applicable_context: dict[str, Any] | None = Field(default=None, max_length=64)
    memory_scope: MemoryScope | None = None


class LessonMergeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lesson_ids: tuple[str, ...] = Field(min_length=2, max_length=32)
    statement: str = Field(min_length=1, max_length=16000)
    memory_scope: MemoryScope | None = None
    deprecate_sources: bool = False


class LessonSplitPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1, max_length=16000)
    facet_canonicals: tuple[str, ...] = Field(default=(), max_length=64)
    supporting_evidence_ids: tuple[str, ...] = Field(default=(), max_length=256)
    contradictory_evidence_ids: tuple[str, ...] = Field(default=(), max_length=256)
    memory_scope: MemoryScope | None = None


class LessonSplitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parts: tuple[LessonSplitPart, ...] = Field(min_length=2, max_length=16)
    deprecate_source: bool = False


class FeedbackCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feedback: FeedbackInput


class GoalExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=16000)
    options: CreativeMemoryAssistantOptions = Field(default_factory=CreativeMemoryAssistantOptions)


class FeedbackParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    raw_text: str = Field(min_length=1, max_length=32000)
    goal_facets: tuple[Any, ...] = Field(default=(), max_length=64)
    intervention_ids: tuple[str, ...] = Field(default=(), max_length=64)
    options: CreativeMemoryAssistantOptions = Field(default_factory=CreativeMemoryAssistantOptions)


class CandidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    context: RetrievalContext
    options: CreativeMemoryAssistantOptions = Field(default_factory=CreativeMemoryAssistantOptions)


class CreativeMemoryHTTPError(Exception):
    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message); self.code = code; self.message = message; self.status_code = status_code


def _public(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(k): _public(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public(x) for x in value]
    return value


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, CreativeMemoryNotFound):
        return HTTPException(status_code=404, detail={"code": "creative_memory_not_found", "message": "Creative Memory resource was not found"})
    if isinstance(exc, CreativeMemoryConflict):
        return HTTPException(status_code=409, detail={"code": "creative_memory_conflict", "message": str(exc)})
    if isinstance(exc, CreativeMemoryError):
        message = str(exc)
        code = 403 if "access" in message else 422
        return HTTPException(status_code=code, detail={"code": "creative_memory_invalid", "message": message})
    return HTTPException(status_code=500, detail={"code": "creative_memory_error", "message": "Creative Memory operation failed"})


def create_creative_memory_router(store: Any, scope_dependency: Callable[..., Any], assistant_service: Any | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/v1/creative-memory", tags=["Creative Memory"])

    def service() -> Any:
        if store is None or store.__class__.__name__ == "StoreUnavailable":
            raise HTTPException(status_code=503, detail={"code": "creative_memory_not_configured", "message": "Creative Memory persistence is not configured"})
        return store

    async def call(method: str, scope: ScopeContext, *args: Any, **kwargs: Any) -> Any:
        try:
            result = getattr(service(), method)(scope, *args, **kwargs)
            if hasattr(result, "__await__"):
                result = await result
            return _public(result)
        except HTTPException:
            raise
        except Exception as exc:
            raise _error(exc) from exc

    @router.get("/goals")
    async def list_goals(scope: ScopeContext = Depends(scope_dependency)) -> Any:
        return await call("list_goals", scope)

    @router.post("/goals", status_code=status.HTTP_201_CREATED)
    async def create_goal(payload: GoalInput, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.goal")
        return await call("create_goal", scope, payload)

    @router.get("/goals/{goal_id}")
    async def get_goal(goal_id: str, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        return await call("get_goal", scope, goal_id)

    @router.put("/goals/{goal_id}")
    async def update_goal(goal_id: str, payload: GoalInput, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.goal")
        return await call("update_goal", scope, goal_id, payload)

    @router.post("/interventions", status_code=status.HTTP_201_CREATED)
    async def create_intervention(payload: InterventionInput, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.intervention")
        return await call("create_intervention", scope, payload)

    @router.patch("/interventions/{intervention_id}")
    async def patch_intervention(intervention_id: str, payload: InterventionPatch, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        return await call("update_intervention", scope, intervention_id, deprecated=payload.deprecated, do_not_use=payload.do_not_use)

    @router.get("/interventions/{intervention_id}/memory")
    async def intervention_memory(intervention_id: str, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        return await call("memory_detail", scope, intervention_id)

    @router.patch("/attributions/{attribution_id}")
    async def patch_attribution(attribution_id: str, payload: AttributionPatch, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        return await call("update_attribution", scope, attribution_id, direction=payload.direction, confidence=payload.confidence, status=payload.status)

    @router.post("/attempts", status_code=status.HTTP_201_CREATED)
    async def create_attempt(payload: AttemptInput, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.attempt")
        return await call("link_attempt", scope, payload)

    @router.get("/feedback")
    async def list_feedback(goal_id: str | None = Query(default=None), scope: ScopeContext = Depends(scope_dependency)) -> Any:
        return await call("list_feedback", scope, goal_id)

    @router.post("/feedback", status_code=status.HTTP_201_CREATED)
    async def create_feedback(payload: FeedbackInput, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.feedback")
        return await call("record_feedback", scope, payload)

    @router.post("/feedback/{feedback_id}/corrections", status_code=status.HTTP_201_CREATED)
    async def correct_feedback(feedback_id: str, payload: FeedbackCorrection, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.feedback_correction")
        return await call("correct_feedback", scope, feedback_id, payload.feedback)

    @router.post("/pairwise", status_code=status.HTTP_201_CREATED)
    async def create_pairwise(payload: PairwiseInput, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.pairwise")
        return await call("record_pairwise", scope, payload)

    @router.post("/retrieve")
    async def retrieve(payload: RetrievalContext, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.retrieval")
        return await call("retrieve", scope, payload)

    @router.post("/assistant/extract-goal")
    async def extract_goal(payload: GoalExtractRequest, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.goal_extract")
        if assistant_service is None:
            raise HTTPException(status_code=503, detail={"code": "creative_memory_assistant_unavailable", "message": "Creative Memory assistant is not configured"})
        return _public(await assistant_service.extract_goal(scope, payload.text, payload.options))

    @router.post("/assistant/parse-feedback")
    async def parse_feedback(payload: FeedbackParseRequest, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        from generation_studio.creative_memory import FacetInput
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.feedback_parse")
        if assistant_service is None:
            raise HTTPException(status_code=503, detail={"code": "creative_memory_assistant_unavailable", "message": "Creative Memory assistant is not configured"})
        facets = tuple(FacetInput.model_validate(item) for item in payload.goal_facets)
        return _public(await assistant_service.parse_feedback(scope, payload.raw_text, facets, payload.intervention_ids, payload.options))

    @router.post("/prompt-candidates")
    async def prompt_candidates(payload: CandidateRequest, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.prompt_candidates")
        if assistant_service is not None:
            return _public(await assistant_service.generate_prompt_candidates(scope, payload.context, payload.options))
        return {"candidates": await call("generate_candidates", scope, payload.context), "source": "fallback", "memory_context": {}}

    @router.post("/assistant/suggest-lesson")
    async def suggest_lesson(payload: CandidateRequest, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.lesson_suggestion")
        if assistant_service is None:
            raise HTTPException(status_code=503, detail={"code": "creative_memory_assistant_unavailable", "message": "Creative Memory assistant is not configured"})
        return _public(await assistant_service.suggest_lesson(scope, payload.context, payload.options))

    @router.get("/lessons")
    async def list_lessons(scope: ScopeContext = Depends(scope_dependency)) -> Any:
        return await call("list_lessons", scope)

    @router.post("/lessons", status_code=status.HTTP_201_CREATED)
    async def create_lesson(payload: LessonCreate, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json"), "creative_memory.lesson")
        return await call("create_lesson", scope, statement=payload.statement, facet_canonicals=payload.facet_canonicals,
            supporting_evidence_ids=payload.supporting_evidence_ids, contradictory_evidence_ids=payload.contradictory_evidence_ids,
            applicable_context=payload.applicable_context, memory_scope=payload.memory_scope, provenance=payload.provenance)

    @router.post("/lessons/merge", status_code=status.HTTP_201_CREATED)
    async def merge_lessons(payload: LessonMergeRequest, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json", exclude_none=True), "creative_memory.lesson_merge")
        rows = await call("list_lessons", scope)
        by_id = {str(row.get("lesson_id")): row for row in rows}
        selected = [by_id.get(value) for value in payload.lesson_ids]
        if any(row is None for row in selected):
            raise HTTPException(status_code=404, detail={"code": "creative_memory_not_found", "message": "one or more source Lessons were not found"})
        source_rows = [row for row in selected if row is not None]
        facets = tuple(dict.fromkeys(str(item) for row in source_rows for item in row.get("facet_canonicals", ())))
        supporting = tuple(dict.fromkeys(str(item) for row in source_rows for item in row.get("supporting_evidence_ids", ())))
        contradictory = tuple(dict.fromkeys(str(item) for row in source_rows for item in row.get("contradictory_evidence_ids", ())))
        scopes = [row.get("memory_scope") or {"kind": "general", "ref_id": None} for row in source_rows]
        memory_scope = payload.memory_scope
        if memory_scope is None and scopes and all(value == scopes[0] for value in scopes):
            memory_scope = MemoryScope.model_validate(scopes[0])
        memory_scope = memory_scope or MemoryScope()
        merged = await call("create_lesson", scope, statement=payload.statement, facet_canonicals=facets,
            supporting_evidence_ids=supporting, contradictory_evidence_ids=contradictory,
            applicable_context={}, memory_scope=memory_scope,
            provenance={"operation": "merge", "source_lesson_ids": list(payload.lesson_ids)})
        if payload.deprecate_sources:
            for lesson_id in payload.lesson_ids:
                await call("update_lesson", scope, lesson_id, status=LessonStatus.DEPRECATED, do_not_use=True)
        return {"lesson": merged, "source_lesson_ids": list(payload.lesson_ids), "sources_deprecated": payload.deprecate_sources}

    @router.post("/lessons/{lesson_id}/split", status_code=status.HTTP_201_CREATED)
    async def split_lesson(lesson_id: str, payload: LessonSplitRequest, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json", exclude_none=True), "creative_memory.lesson_split")
        rows = await call("list_lessons", scope)
        source = next((row for row in rows if row.get("lesson_id") == lesson_id), None)
        if source is None:
            raise HTTPException(status_code=404, detail={"code": "creative_memory_not_found", "message": "source Lesson was not found"})
        children = []
        for index, part in enumerate(payload.parts):
            facets = part.facet_canonicals or tuple(source.get("facet_canonicals", ()))
            supporting = part.supporting_evidence_ids or tuple(source.get("supporting_evidence_ids", ()))
            contradictory = part.contradictory_evidence_ids or tuple(source.get("contradictory_evidence_ids", ()))
            scope_value = part.memory_scope or MemoryScope.model_validate(source.get("memory_scope") or {"kind": "general"})
            child = await call("create_lesson", scope, statement=part.statement, facet_canonicals=facets,
                supporting_evidence_ids=supporting, contradictory_evidence_ids=contradictory,
                applicable_context=dict(source.get("applicable_context") or {}), memory_scope=scope_value,
                provenance={"operation": "split", "source_lesson_ids": [lesson_id], "split_index": index})
            children.append(child)
        if payload.deprecate_source:
            await call("update_lesson", scope, lesson_id, status=LessonStatus.DEPRECATED, do_not_use=True)
        return {"lessons": children, "source_lesson_id": lesson_id, "source_deprecated": payload.deprecate_source}

    @router.delete("/lessons/{lesson_id}")
    async def delete_lesson(lesson_id: str, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        # Derived knowledge is soft-deleted so Evidence/provenance is never destroyed.
        lesson = await call("update_lesson", scope, lesson_id, status=LessonStatus.DEPRECATED, do_not_use=True)
        return {"lesson": lesson, "deleted": True, "hard_deleted": False}

    @router.patch("/lessons/{lesson_id}")
    async def patch_lesson(lesson_id: str, payload: LessonPatch, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        reject_secret_or_path(payload.model_dump(mode="json", exclude_none=True), "creative_memory.lesson_patch")
        return await call("update_lesson", scope, lesson_id, statement=payload.statement, status=payload.status,
            pinned=payload.pinned, do_not_use=payload.do_not_use, applicable_context=payload.applicable_context,
            memory_scope=payload.memory_scope)

    return router


__all__ = ["InterventionPatch", "LessonCreate", "LessonMergeRequest", "LessonPatch", "LessonSplitRequest", "create_creative_memory_router"]
