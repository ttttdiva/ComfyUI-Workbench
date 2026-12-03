"""HTTP facade for Scenario sequences and reusable templates.

This router is deliberately independent from ``apps.api.main``.  The main
application can mount it with its existing auth/scope dependency and pass a
scoped ``SequenceService``; tests and local rehearsal can mount it directly
with an in-memory service.  No Run, CAS, or Gallery endpoint is duplicated:
generation delegates to the service's existing Scenario run hook.
"""

from __future__ import annotations

import hashlib
import copy
import inspect
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fastapi import APIRouter, Body, Depends, FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from generation_studio.sequence import (
    MAX_SEQUENCE_ITEMS,
    SequenceConflict,
    SequenceError,
    SequenceItemNotFound,
    SequenceNotFound,
    SequenceService,
    TemplateNotFound,
)
from generation_studio.storyboard_planner import (
    StoryboardCharacterCandidate,
    StoryboardCharacterProposal,
    StoryboardCharacterResolution,
    StoryboardPlanProposal,
    MAX_STORYBOARD_PLAN_SCENES,
    StoryboardPlanCancelled,
    StoryboardPlanConflict,
    StoryboardPlanNotFound,
    StoryboardPlanValidationError,
    StoryboardHistoryConflict,
    StoryboardPlannerError,
    StoryboardPlannerValidationError,
    StoryboardPlanner,
    StoryboardPlannerUnavailable,
    PromptStoreStoryboardProvider,
    apply_storyboard_proposal_to_service_async,
    planner_context_from_sequence,
    planner_context_from_character,
    project_variation_frames_to_sequence_payload,
    storyboard_proposal_checksum,
)
from generation_studio.image_semantics import IMAGE_MAX_TOTAL_INPUT_ASSETS


class SequenceCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    scenario_id: str | None = None
    character_id: str | None = None
    character: dict[str, Any] = Field(default_factory=dict)
    title: str = Field(default="Sequence", min_length=1, max_length=120)
    summary: str = Field(default="", max_length=600)
    image_model_selection_id: str = Field(default="", max_length=200)
    common_presets: dict[str, Any] = Field(default_factory=dict)
    common_overrides: dict[str, Any] = Field(default_factory=dict)
    variables: dict[str, Any] = Field(default_factory=dict)
    items: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_SEQUENCE_ITEMS)
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class SequenceUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    title: str | None = Field(default=None, min_length=1, max_length=120)
    summary: str | None = Field(default=None, max_length=600)
    image_model_selection_id: str | None = Field(default=None, max_length=200)
    character_id: str | None = Field(default=None, max_length=200)
    character: dict[str, Any] | None = None
    common_presets: dict[str, Any] | None = None
    common_overrides: dict[str, Any] | None = None
    variables: dict[str, Any] | None = None
    revision: int | None = Field(default=None, ge=1)
    items: list[dict[str, Any]] | None = Field(default=None, max_length=MAX_SEQUENCE_ITEMS)


class SequenceItemRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    item: dict[str, Any] = Field(default_factory=dict)
    index: int | None = Field(default=None, ge=0, le=MAX_SEQUENCE_ITEMS)
    revision: int | None = Field(default=None, ge=1)


class SequenceMutationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int | None = Field(default=None, ge=1)


class SequenceReorderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0, le=MAX_SEQUENCE_ITEMS)
    revision: int | None = Field(default=None, ge=1)


class SequenceDuplicateItemRequest(SequenceMutationRequest):
    index: int | None = Field(default=None, ge=0, le=MAX_SEQUENCE_ITEMS)


class SequenceDuplicateRequest(SequenceMutationRequest):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class SequenceAdoptOutputRequest(SequenceMutationRequest):
    output_version_id: str = Field(pattern=r"^outv_[A-Za-z0-9_-]{2,160}$")


class SequenceGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_model_selection_id: str | None = Field(default=None, max_length=200)
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    input_asset_ids: tuple[str, ...] = Field(
        default=(), max_length=IMAGE_MAX_TOTAL_INPUT_ASSETS
    )
    seed: int | None = Field(default=None, ge=0, le=9_223_372_036_854_775_807)
    # Keep billing acknowledgement explicit for native cloud selections while
    # retaining generation_settings as the compatibility transport.
    accept_metered_generation: bool | None = Field(default=None, strict=True)
    variables: dict[str, Any] = Field(default_factory=dict)
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
    revision: int | None = Field(default=None, ge=1)

    @field_validator("input_asset_ids")
    @classmethod
    def opaque_asset_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not re.fullmatch(r"ast_[A-Za-z0-9_-]{8,160}", item) for item in value):
            raise ValueError("input assets must be opaque ast_ identifiers")
        return value

    @field_validator("generation_settings")
    @classmethod
    def reject_server_owned_generation_settings(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = {
            "image_semantics",
            "imageSemantics",
            "structured_image_semantics",
            "structuredImageSemantics",
            "variation_frame_provenance",
            "variationFrameProvenance",
            "variation_provenance",
            "variationProvenance",
            "variation_lineage",
            "variationLineage",
            "compiled_frame",
            "compiledFrame",
            "frame_provenance",
            "frameProvenance",
            "compiled_plan",
            "compiledPlan",
            "storyboard_planner_scene",
            "storyboardPlannerScene",
            "assistant_artifact_id",
            "assistantArtifactId",
            "assistant_revision_id",
            "assistantRevisionId",
            "assistant_revision_checksum",
            "assistantRevisionChecksum",
            "compiled_plan_json",
            "compiledPlanJson",
            "compiled_plan_checksum",
            "compiledPlanChecksum",
            "program_checksum",
            "programChecksum",
            "plan_checksum",
            "planChecksum",
            "prompt_schema_checksum",
            "promptSchemaChecksum",
            "shared_revision_pins",
            "sharedRevisionPins",
            "shared_component_pins",
            "sharedComponentPins",
            "pinned_fragment_revisions",
            "pinnedFragmentRevisions",
            "fragment_revision_pins",
            "fragmentRevisionPins",
            "fragment_revisions",
            "fragmentRevisions",
            "prompt_fragment_provenance",
            "promptFragmentProvenance",
        }
        injected = sorted(str(key) for key in value if str(key) in reserved)
        if injected:
            raise ValueError(
                "generation_settings contains server-owned fields: " + ", ".join(injected)
            )
        return value


class SequenceTemplateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=120)
    summary: str | None = Field(default=None, max_length=600)
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class SequenceInstantiateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variables: dict[str, Any] = Field(default_factory=dict)
    character: dict[str, Any] | None = None
    image_model_selection_id: str | None = Field(default=None, max_length=200)
    title: str | None = Field(default=None, max_length=120)
    scenario_id: str | None = Field(default=None, max_length=200)
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class StoryboardPlanCreateRequest(BaseModel):
    """Review-only whole-Storyboard planning request."""

    model_config = ConfigDict(extra="allow")

    intent: str = Field(default="", max_length=2_000)
    description: str = Field(default="", max_length=1_200)
    scene_count: int | None = Field(default=None, ge=1, le=MAX_STORYBOARD_PLAN_SCENES)
    character_context: dict[str, Any] | None = None
    character_id: str | None = Field(default=None, max_length=200)
    character_query: str | None = Field(default=None, max_length=512)
    global_material: dict[str, Any] = Field(default_factory=dict)
    provider_id: str | None = Field(default=None, max_length=64)
    model_id: str | None = Field(default=None, max_length=128)
    revision: int | None = Field(default=None, ge=1)
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for alias, canonical in {
            "instruction": "intent",
            "direction": "intent",
            "brief": "intent",
            "sceneCount": "scene_count",
            "count": "scene_count",
            "expected_scene_count": "scene_count",
            "expectedSceneCount": "scene_count",
            "character": "character_context",
            "characterContext": "character_context",
            "characterId": "character_id",
            "characterQuery": "character_query",
            "idempotency_key": "operation_idempotency_key",
        }.items():
            if alias in data and canonical not in data:
                data[canonical] = data[alias]
        return data


class StoryboardPlanApplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal: StoryboardPlanProposal | None = None
    revision: int | None = Field(default=None, ge=1)
    expected_proposal_checksum: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
    preserve_unplanned_items: bool = True
    allow_destructive_removal: bool = False
    force: bool = False

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        if "idempotency_key" in data and "operation_idempotency_key" not in data:
            data["operation_idempotency_key"] = data["idempotency_key"]
        if "operationIdempotencyKey" in data and "operation_idempotency_key" not in data:
            data["operation_idempotency_key"] = data["operationIdempotencyKey"]
        if "plan" in data and "proposal" not in data:
            data["proposal"] = data["plan"]
        if isinstance(data.get("proposal"), Mapping):
            # Plan/GET responses carry the checksum beside the flat proposal.
            # Accepting that response as an Apply echo is compatibility-only;
            # the route still recomputes and verifies the canonical checksum.
            echoed = dict(data["proposal"])
            echoed.pop("proposal_checksum", None)
            echoed.pop("proposalChecksum", None)
            data["proposal"] = echoed
        for alias, canonical in {
            "preserveUnplannedItems": "preserve_unplanned_items",
            "allowDestructiveRemoval": "allow_destructive_removal",
            "expectedProposalChecksum": "expected_proposal_checksum",
            "operationIdempotencyKey": "operation_idempotency_key",
        }.items():
            if alias in data and canonical not in data:
                data[canonical] = data[alias]
            data.pop(alias, None)
        data.pop("idempotency_key", None)
        data.pop("plan", None)
        return data


class StoryboardCharacterUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str | None = Field(default=None, max_length=200)
    character: dict[str, Any]
    revision: int | None = Field(default=None, ge=1)


class VariationSequenceProjectionRequest(BaseModel):
    """Request for projecting a server-saved multi-frame Variation plan."""

    model_config = ConfigDict(extra="forbid")

    combination_id: str = Field(min_length=1, max_length=200)
    title: str | None = Field(default=None, max_length=120)
    operation_idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for alias, canonical in {
            "combinationId": "combination_id",
            "operationIdempotencyKey": "operation_idempotency_key",
        }.items():
            if alias in data and canonical not in data:
                data[canonical] = data[alias]
            data.pop(alias, None)
        return data


def _public(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (tuple, list)):
        return [_public(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _public(child) for key, child in value.items()}
    return value


def _sequence_generation_kwargs(payload: SequenceGenerateRequest) -> dict[str, Any]:
    """Normalize the optional billing acknowledgement into run settings."""

    values = payload.model_dump(mode="python", exclude_none=True)
    acknowledgement = values.pop("accept_metered_generation", None)
    if acknowledgement is not None:
        settings = dict(values.get("generation_settings") or {})
        settings["accept_metered_generation"] = acknowledgement
        values["generation_settings"] = settings
    return values


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


_STORYBOARD_PROPOSAL_CACHE_TTL_SECONDS = 15 * 60
_STORYBOARD_PROPOSAL_CACHE_MAX_ENTRIES = 256


def _scope_value(scope: Any, name: str) -> Any:
    if isinstance(scope, Mapping):
        return scope.get(name)
    return getattr(scope, name, None) if scope is not None else None


def _storyboard_proposal_cache_key(scope: Any, sequence_id: str, proposal_id: str) -> tuple[str, str, str, str, str]:
    """Build a process-local key that cannot cross the resolved tenant scope."""

    return (
        str(_scope_value(scope, "principal_id") or ""),
        str(_scope_value(scope, "workspace_id") or ""),
        str(_scope_value(scope, "project_id") or ""),
        str(sequence_id),
        str(proposal_id),
    )


def _sequence_error_response(exc: SequenceError) -> HTTPException:
    issue = getattr(exc, "issues", ())
    primary = issue[0] if issue else {}
    if isinstance(primary, BaseModel):
        primary = primary.model_dump(mode="json")
    if not isinstance(primary, Mapping):
        primary = {}
    code = str(getattr(exc, "code", "") or primary.get("code") or "sequence_error")
    retryable = bool(getattr(exc, "retryable", primary.get("retryable", False)))
    action = str(getattr(exc, "action", "") or primary.get("action") or "")
    if isinstance(exc, SequenceConflict):
        status_code = status.HTTP_409_CONFLICT
        code = str(getattr(exc, "code", "") or "idempotency_conflict")
    else:
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE if retryable or code in {"comfy_unavailable", "model_missing", "workflow_unavailable", "credential_missing", "model_unavailable"} else status.HTTP_422_UNPROCESSABLE_ENTITY
    return HTTPException(status_code=status_code, detail={"code": code, "message": str(exc), "action": action, "retryable": retryable})


def _reviewed_storyboard_proposal(
    canonical: Any,
    reviewed: Any,
) -> Any:
    """Allow only explicit scene-field edits against a cached plan.

    The checksum authenticates the server-produced proposal that the user
    reviewed. Scene text is intentionally editable after review, while
    identity, context, source lineage, ordering, and concurrency pins remain
    server-owned and immutable.
    """

    canonical_payload = canonical.model_dump(mode="json", exclude={"created_at"})
    reviewed_payload = reviewed.model_dump(mode="json", exclude={"created_at"})
    immutable_fields = (
        "proposal_id",
        "contract_version",
        "storyboard_id",
        "base_revision",
        "requested_scene_count",
        "direction",
        "context",
        "character_id",
        "character_resolution",
        "character_proposal",
        "source",
    )
    if any(canonical_payload.get(field) != reviewed_payload.get(field) for field in immutable_fields):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "storyboard_proposal_checksum_conflict",
                "message": "Storyboard review may change scene fields only",
            },
        )

    canonical_scenes = canonical_payload.get("scenes") or []
    reviewed_scenes = reviewed_payload.get("scenes") or []
    if len(canonical_scenes) != len(reviewed_scenes):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "storyboard_proposal_checksum_conflict",
                "message": "Storyboard review cannot change the scene count",
            },
        )
    for canonical_scene, reviewed_scene in zip(canonical_scenes, reviewed_scenes, strict=True):
        if any(
            canonical_scene.get(field) != reviewed_scene.get(field)
            for field in ("item_id", "ordinal")
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "storyboard_proposal_checksum_conflict",
                    "message": "Storyboard review cannot change scene identity or order",
                },
            )
    return reviewed


def create_sequence_router(
    service: SequenceService | None = None,
    *,
    service_dependency: Callable[..., Any] | None = None,
    auth_dependency: Callable[..., Any] | None = None,
    storyboard_planner: StoryboardPlanner | Any | None = None,
    character_catalog_store: Any | None = None,
    character_component_store: Any | None = None,
    variation_program_store: Any | None = None,
    prefix: str = "/api/v1",
    write_guard: Callable[[Any], Any] | None = None,
) -> APIRouter:
    """Build the sequence/template router.

    ``service_dependency`` may return a scope-bound async facade (for
    example, the existing PostgreSQL Canvas adapter).  ``write_guard`` is an
    optional hook for the host app's editor-role policy; it is intentionally
    not reimplemented here.
    """

    router = APIRouter(prefix=prefix, tags=["sequences"])
    # Proposal bodies are immutable review artifacts.  Durable Sequence state
    # is still untouched until Apply; the cache only bridges the plan and
    # Apply HTTP calls for the current API process.
    # This is intentionally only a short-lived bridge between plan and Apply;
    # durable proposal authority remains the server-side Assistant/Sequence
    # boundary.  The scope and sequence are part of every key so one tenant
    # cannot retrieve another tenant's in-process review artifact.
    planned_proposals: dict[tuple[str, str, str, str, str], tuple[float, Any, str]] = {}

    def cleanup_planned_proposals(now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        expired = [key for key, (expires_at, _value, _state) in planned_proposals.items() if expires_at <= current]
        for key in expired:
            planned_proposals.pop(key, None)
        if len(planned_proposals) <= _STORYBOARD_PROPOSAL_CACHE_MAX_ENTRIES:
            return
        overflow = len(planned_proposals) - _STORYBOARD_PROPOSAL_CACHE_MAX_ENTRIES
        oldest = sorted(planned_proposals.items(), key=lambda item: item[1][0])[:overflow]
        for key, _entry in oldest:
            planned_proposals.pop(key, None)

    def cache_planned_proposal(scope: Any, sequence_id: str, proposal: Any) -> None:
        proposal_id = str(getattr(proposal, "proposal_id", ""))
        if not proposal_id:
            raise StoryboardPlanValidationError("Storyboard plan proposal id is missing")
        cleanup_planned_proposals()
        planned_proposals[_storyboard_proposal_cache_key(scope, sequence_id, proposal_id)] = (
            time.monotonic() + _STORYBOARD_PROPOSAL_CACHE_TTL_SECONDS,
            proposal,
            "pending",
        )

    def get_cached_entry(scope: Any, sequence_id: str, proposal_id: str) -> tuple[float, Any, str] | None:
        key = _storyboard_proposal_cache_key(scope, sequence_id, proposal_id)
        entry = planned_proposals.get(key)
        if entry is None:
            cleanup_planned_proposals()
            return None
        expires_at, _proposal, _state = entry
        if expires_at <= time.monotonic():
            planned_proposals.pop(key, None)
            return None
        return entry

    def get_cached_proposal(scope: Any, sequence_id: str, proposal_id: str) -> Any | None:
        entry = get_cached_entry(scope, sequence_id, proposal_id)
        return entry[1] if entry is not None else None

    def mark_cached_proposal_applied(scope: Any, sequence_id: str, proposal_id: str, proposal: Any) -> None:
        # Reinsert an entry if a long-running Apply crossed the TTL boundary;
        # a successful operation must retain its canonical replay artifact.
        cleanup_planned_proposals()
        key = _storyboard_proposal_cache_key(scope, sequence_id, proposal_id)
        current = planned_proposals.get(key)
        if current is not None:
            current_checksum = storyboard_proposal_checksum(current[1])
            applied_checksum = storyboard_proposal_checksum(proposal)
            if current_checksum != applied_checksum:
                # A newer plan reused the same proposal id.  Never let an
                # older in-flight Apply overwrite that canonical entry.
                return
        planned_proposals[key] = (
            time.monotonic() + _STORYBOARD_PROPOSAL_CACHE_TTL_SECONDS,
            proposal,
            "applied",
        )

    def pop_cached_proposal(scope: Any, sequence_id: str, proposal_id: str) -> Any | None:
        entry = planned_proposals.pop(_storyboard_proposal_cache_key(scope, sequence_id, proposal_id), None)
        if entry is None or entry[0] <= time.monotonic():
            return None
        return entry[1]

    def public_storyboard_proposal(proposal: Any) -> dict[str, Any]:
        typed = proposal if isinstance(proposal, StoryboardPlanProposal) else StoryboardPlanProposal.model_validate(proposal)
        result = _public(typed)
        checksum = storyboard_proposal_checksum(typed)
        # Keep the existing flat proposal wire and add the server checksum so
        # clients can Apply without echoing the full body.
        result["proposal_checksum"] = checksum
        result["proposalChecksum"] = checksum
        return result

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

    def resolve_storyboard_planner(request: Request, current_service: Any, scope: Any = None) -> Any:
        """Resolve one planner over the host's existing Assistant store.

        ``apps.api.main`` mounts this router without a second dependency
        argument.  The host AppState therefore remains the authority for the
        configured PromptStore/provider catalog, while tests can inject a
        focused fake planner directly.
        """

        if storyboard_planner is not None:
            return storyboard_planner
        attached = getattr(current_service, "storyboard_planner", None)
        if attached is not None:
            return attached
        app_state = getattr(getattr(request, "app", None), "state", None)
        studio_state = getattr(app_state, "studio", None) if app_state is not None else None
        cache = getattr(app_state, "_storyboard_planners", None) if app_state is not None else None
        if not isinstance(cache, dict):
            cache = {}
            if app_state is not None:
                try:
                    app_state._storyboard_planners = cache
                except Exception:
                    pass
        assistant = getattr(studio_state, "llm_store", None) if studio_state is not None else None
        if assistant is None and app_state is not None:
            # Small host apps/tests may attach the store directly.  The real
            # application path above intentionally uses ``state.studio``.
            assistant = getattr(app_state, "llm_store", None)
        if assistant is None or assistant.__class__.__name__ == "StoreUnavailable":
            raise StoryboardPlannerUnavailable("Storyboard Assistant provider is not configured")
        scope_key = _storyboard_proposal_cache_key(scope, "", "")[:3]
        key = (id(assistant), *scope_key)
        planner = cache.get(key)
        if planner is None:
            # Production PromptStores must cross the explicit bridge so job,
            # draft, revision, and provider lineage stay server-owned.  A
            # direct provider without the PromptStore API is retained only as
            # a narrow compatibility seam for existing focused fakes.
            has_prompt_store_api = all(
                callable(getattr(assistant, method, None))
                for method in ("create_job", "get_draft")
            )
            if has_prompt_store_api:
                provider = PromptStoreStoryboardProvider(assistant, scope=scope)
            elif callable(getattr(assistant, "plan_scenes", None)) or (
                bool(getattr(assistant, "legacy_storyboard_provider", False))
                and callable(assistant)
            ):
                provider = assistant
            else:
                raise StoryboardPlannerUnavailable("Storyboard Assistant provider is not configured")
            planner = StoryboardPlanner(provider=provider)
            cache[key] = planner
        return planner

    async def require_write(current_service: Any) -> Any:
        if write_guard is not None:
            result = write_guard(current_service)
            await _maybe(result)
        return current_service

    async def call(current_service: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        method = getattr(current_service, name, None)
        if not callable(method):
            raise HTTPException(status_code=503, detail=f"Sequence operation is unavailable: {name}")
        return await _maybe(method(*args, **kwargs))

    @router.get("/sequences", response_model=None)
    async def list_sequences(include_archived: bool = Query(default=False), current_service: Any = Depends(resolve_service)) -> list[Any]:
        return [_public(item) for item in await call(current_service, "list_sequences", include_archived=include_archived)]

    @router.post("/sequences", response_model=None, status_code=status.HTTP_201_CREATED)
    async def create_sequence(payload: SequenceCreateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        source = payload.model_dump(mode="python", exclude_none=True)
        try:
            operation_key = source.pop("operation_idempotency_key", None)
            if operation_key is None:
                result = await call(current_service, "create", source)
            else:
                result = await call(current_service, "create", source, operation_idempotency_key=operation_key)
            return _public(result)
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/sequences/{sequence_id}", response_model=None)
    async def get_sequence(sequence_id: str, current_service: Any = Depends(resolve_service)) -> Any:
        result = await call(current_service, "get", sequence_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Sequence not found")
        return _public(result)

    @router.patch("/sequences/{sequence_id}", response_model=None)
    async def update_sequence(sequence_id: str, payload: SequenceUpdateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            result = await call(current_service, "update", sequence_id, payload.model_dump(mode="python", exclude_none=True))
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/duplicate", response_model=None, status_code=status.HTTP_201_CREATED)
    async def duplicate_sequence(sequence_id: str, payload: SequenceDuplicateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            return _public(await call(current_service, "duplicate_sequence", sequence_id, **payload.model_dump(mode="python")))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/archive", response_model=None)
    async def archive_sequence(sequence_id: str, payload: SequenceMutationRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            return _public(await call(current_service, "archive_sequence", sequence_id, revision=payload.revision))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc

    @router.post("/sequences/{sequence_id}/restore", response_model=None)
    async def restore_sequence(sequence_id: str, payload: SequenceMutationRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            return _public(await call(current_service, "restore_sequence", sequence_id, revision=payload.revision))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc

    @router.post("/sequences/{sequence_id}/items", response_model=None, status_code=status.HTTP_201_CREATED)
    async def add_item(sequence_id: str, payload: SequenceItemRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            result = await call(current_service, "add_item", sequence_id, payload.item, index=payload.index, revision=payload.revision)
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.delete("/sequences/{sequence_id}/items/{item_id}", response_model=None)
    async def delete_item(sequence_id: str, item_id: str, payload: SequenceMutationRequest | None = Body(default=None), current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            result = await call(current_service, "delete_item", sequence_id, item_id, revision=payload.revision if payload else None)
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceItemNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise _sequence_error_response(exc) from exc

    @router.post("/sequences/{sequence_id}/items/{item_id}/duplicate", response_model=None, status_code=status.HTTP_201_CREATED)
    async def duplicate_item(sequence_id: str, item_id: str, payload: SequenceDuplicateItemRequest | None = Body(default=None), current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            index = payload.index if payload is not None else None
            result = await call(current_service, "duplicate_item", sequence_id, item_id, index=index, revision=payload.revision if payload else None)
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceItemNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise _sequence_error_response(exc) from exc

    @router.post("/sequences/{sequence_id}/items/{item_id}/reorder", response_model=None)
    async def reorder_item(sequence_id: str, item_id: str, payload: SequenceReorderRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            result = await call(current_service, "reorder_item", sequence_id, item_id, payload.index, revision=payload.revision)
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceItemNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/items/{item_id}/generate", response_model=None, status_code=status.HTTP_202_ACCEPTED)
    async def generate_item(sequence_id: str, item_id: str, payload: SequenceGenerateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            result = await call(current_service, "generate_item", sequence_id, item_id, **_sequence_generation_kwargs(payload))
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceItemNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise _sequence_error_response(exc) from exc

    @router.post("/sequences/{sequence_id}/items/{item_id}/regenerate", response_model=None, status_code=status.HTTP_202_ACCEPTED)
    async def regenerate_item(sequence_id: str, item_id: str, payload: SequenceGenerateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            result = await call(current_service, "regenerate_item", sequence_id, item_id, **_sequence_generation_kwargs(payload))
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceItemNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise _sequence_error_response(exc) from exc

    @router.get("/sequences/{sequence_id}/items/{item_id}/history", response_model=None)
    async def item_history(sequence_id: str, item_id: str, current_service: Any = Depends(resolve_service)) -> Any:
        try:
            return _public(await call(current_service, "item_history", sequence_id, item_id))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceItemNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/items/{item_id}/adopt-output", response_model=None)
    async def adopt_output(sequence_id: str, item_id: str, payload: SequenceAdoptOutputRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            return _public(await call(current_service, "adopt_output", sequence_id, item_id, payload.output_version_id, revision=payload.revision))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceItemNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/generate", response_model=None, status_code=status.HTTP_202_ACCEPTED)
    async def generate_all(sequence_id: str, payload: SequenceGenerateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            result = await call(current_service, "generate_all", sequence_id, **_sequence_generation_kwargs(payload))
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise _sequence_error_response(exc) from exc

    @router.post("/sequences/{sequence_id}/template", response_model=None, status_code=status.HTTP_201_CREATED)
    async def save_template(sequence_id: str, payload: SequenceTemplateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            template_kwargs = {"summary": payload.summary}
            if payload.operation_idempotency_key is not None:
                template_kwargs["operation_idempotency_key"] = payload.operation_idempotency_key
            result = await call(
                current_service,
                "save_as_template",
                sequence_id,
                payload.name,
                **template_kwargs,
            )
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/sequence-templates", response_model=None)
    @router.get("/templates", response_model=None)
    async def list_templates(current_service: Any = Depends(resolve_service)) -> list[Any]:
        return [_public(item) for item in await call(current_service, "list_templates")]

    @router.get("/sequence-templates/{template_id}", response_model=None)
    @router.get("/templates/{template_id}", response_model=None)
    async def get_template(template_id: str, current_service: Any = Depends(resolve_service)) -> Any:
        result = await call(current_service, "get_template", template_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Sequence template not found")
        return _public(result)

    @router.post("/sequence-templates/{template_id}/instantiate", response_model=None, status_code=status.HTTP_201_CREATED)
    @router.post("/templates/{template_id}/instantiate", response_model=None, status_code=status.HTTP_201_CREATED)
    async def instantiate_template(template_id: str, payload: SequenceInstantiateRequest, current_service: Any = Depends(resolve_service)) -> Any:
        await require_write(current_service)
        try:
            instantiate_kwargs = payload.model_dump(mode="python")
            if instantiate_kwargs.get("operation_idempotency_key") is None:
                instantiate_kwargs.pop("operation_idempotency_key", None)
            result = await call(current_service, "instantiate_template", template_id, **instantiate_kwargs)
            return _public(result)
        except TemplateNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.patch("/sequences/{sequence_id}/character", response_model=None)
    @router.post("/sequences/{sequence_id}/character", response_model=None)
    async def update_character_context(
        sequence_id: str,
        payload: StoryboardCharacterUpdateRequest,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        """Persist reusable Character material through Sequence CAS."""

        await require_write(current_service)
        try:
            updater = getattr(current_service, "update_character", None)
            if callable(updater):
                result = await call(
                    current_service,
                    "update_character",
                    sequence_id,
                    payload.character,
                    character_id=payload.character_id,
                    revision=payload.revision,
                )
            else:
                update: dict[str, Any] = {"character": payload.character, "revision": payload.revision}
                if payload.character_id is not None:
                    update["character_id"] = payload.character_id
                result = await call(current_service, "update", sequence_id, update)
            return _public(result)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/sequences/{sequence_id}/character", response_model=None)
    async def get_character_context(sequence_id: str, current_service: Any = Depends(resolve_service)) -> Any:
        try:
            getter = getattr(current_service, "get_character_context", None)
            if callable(getter):
                return _public(await call(current_service, "get_character_context", sequence_id))
            sequence = await call(current_service, "get", sequence_id)
            if sequence is None:
                raise SequenceNotFound("sequence not found")
            return _public(getattr(sequence, "character", {}))
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def resolve_character_catalog(request: Request, current_service: Any) -> Any:
        """Resolve the already configured, scope-aware Character Catalog."""

        candidate = character_catalog_store
        if candidate is None:
            candidate = getattr(current_service, "character_catalog_store", None)
        if candidate is None:
            candidate = getattr(current_service, "character_catalog", None)
        app_state = getattr(getattr(request, "app", None), "state", None)
        studio_state = getattr(app_state, "studio", None) if app_state is not None else None
        if candidate is None and studio_state is not None:
            candidate = getattr(studio_state, "character_catalog_store", None)
        return candidate

    def resolve_character_components(request: Request, current_service: Any) -> Any:
        """Resolve the scoped Prompt Library store without creating anything."""

        candidate = (
            character_component_store
            if character_component_store is not None
            else variation_program_store
        )
        if candidate is None:
            candidate = getattr(current_service, "prompt_component_store", None)
        if candidate is None:
            candidate = getattr(current_service, "component_store", None)
        app_state = getattr(getattr(request, "app", None), "state", None)
        studio_state = getattr(app_state, "studio", None) if app_state is not None else None
        if candidate is None and studio_state is not None:
            candidate = getattr(studio_state, "variation_program_store", None)
        return candidate

    async def scoped_store_call(store: Any, name: str, scope: Any, *args: Any, **kwargs: Any) -> Any:
        method = getattr(store, name, None)
        if not callable(method):
            raise StoryboardPlannerUnavailable(f"Character operation is unavailable: {name}")
        try:
            result = method(scope, *args, **kwargs)
            return await _maybe(result)
        except Exception as exc:
            code = str(getattr(exc, "code", "") or "")
            if code in {"catalog_idempotency_conflict", "catalog_character_conflict"}:
                error = SequenceConflict(str(exc))
                error.code = code
                raise error from exc
            if code in {"catalog_character_not_found", "catalog_work_not_found"}:
                raise StoryboardPlannerValidationError("Selected Character is unavailable in this scope") from exc
            # Never retry without scope: doing so could turn a binding bug
            # into an accidental cross-tenant read or write.
            error = StoryboardPlannerUnavailable(f"Character operation failed: {name}")
            setattr(error, "retryable", True)
            raise error from exc

    @staticmethod
    def _character_record_mapping(value: Any) -> dict[str, Any]:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="python")
        if isinstance(value, Mapping):
            return dict(value)
        return {}

    def _valid_character_component(
        value: Mapping[str, Any],
        *,
        expected_namespace: str | None = None,
        expected_scope: Any | None = None,
    ) -> bool:
        status = str(value.get("status") or "").casefold()
        kind = str(value.get("component_kind") or value.get("componentKind") or "").casefold()
        role = str(value.get("role_id") or value.get("roleId") or "").casefold()
        namespace = str(value.get("namespace_path") or value.get("namespacePath") or "")
        workspace_id = str(value.get("workspace_id") or value.get("workspaceId") or "").strip()
        project_id = str(value.get("project_id") or value.get("projectId") or "").strip()
        return (
            status == "active"
            and kind == "selectable"
            and role == "character"
            and (expected_namespace is None or namespace == expected_namespace)
            and (
                expected_scope is None
                or (
                    bool(workspace_id)
                    and bool(project_id)
                    and workspace_id == str(_scope_value(expected_scope, "workspace_id") or "")
                    and project_id == str(_scope_value(expected_scope, "project_id") or "")
                )
            )
        )

    def _character_component_mapping(value: Any) -> dict[str, Any]:
        """Retain aggregate revisions when a store also exposes ``component``."""

        source = _character_record_mapping(value)
        nested = source.get("component")
        if not isinstance(nested, Mapping):
            return source
        merged = dict(source)
        merged.update(dict(nested))
        return merged

    def _component_revision_matches(component: Mapping[str, Any], ref: Any) -> bool:
        """Accept any immutable revision owned by this component, not latest only."""

        requested = _character_record_mapping(ref)
        requested_id = str(
            requested.get("component_revision_id")
            or requested.get("componentRevisionId")
            or requested.get("revision_id")
            or requested.get("revisionId")
            or ""
        ).strip()
        if not requested_id:
            return False
        component_id = str(
            component.get("component_id")
            or component.get("componentId")
            or component.get("id")
            or ""
        ).strip()
        raw_revisions = (
            component.get("revisions")
            or component.get("component_revisions")
            or component.get("componentRevisions")
            or ()
        )
        if isinstance(raw_revisions, Mapping):
            raw_revisions = (raw_revisions,)
        revisions = [
            _character_record_mapping(item)
            for item in (raw_revisions if isinstance(raw_revisions, (list, tuple)) else ())
        ]
        latest = component.get("latest_revision") or component.get("latestRevision")
        latest_map = _character_record_mapping(latest)
        if latest_map and latest_map not in revisions:
            revisions.append(latest_map)
        if not revisions:
            # A legacy DTO may expose only latest_revision_id.  That is enough
            # to validate the latest pin, while an older pin remains unproven.
            latest_id = str(
                component.get("latest_revision_id")
                or component.get("latestRevisionId")
                or ""
            ).strip()
            if latest_id:
                revisions.append(
                    {
                        "component_revision_id": latest_id,
                        "checksum": component.get("checksum"),
                    }
                )
        expected_checksum = str(
            requested.get("checksum")
            or requested.get("component_checksum")
            or ""
        ).strip()
        for revision in revisions:
            revision_id = str(
                revision.get("component_revision_id")
                or revision.get("componentRevisionId")
                or revision.get("revision_id")
                or revision.get("revisionId")
                or revision.get("id")
                or ""
            ).strip()
            if revision_id != requested_id:
                continue
            revision_component_id = str(
                revision.get("component_id")
                or revision.get("componentId")
                or ""
            ).strip()
            if revision_component_id and component_id and revision_component_id != component_id:
                continue
            revision_checksum = str(
                revision.get("checksum")
                or revision.get("component_checksum")
                or ""
            ).strip()
            if expected_checksum and revision_checksum and expected_checksum != revision_checksum:
                return False
            return True
        return False

    def _character_candidate(value: Any) -> StoryboardCharacterCandidate | None:
        source = _character_record_mapping(value)
        character_id = str(source.get("character_id") or source.get("characterId") or source.get("id") or "").strip()
        name = str(source.get("name") or "").strip()
        if not character_id or not name:
            return None
        aliases = source.get("ja_aliases") or source.get("jaAliases") or source.get("aliases") or ()
        if isinstance(aliases, str):
            aliases = (aliases,)
        works = source.get("works") or ()
        work_names: list[str] = []
        for work in works if isinstance(works, (list, tuple)) else ():
            raw = _character_record_mapping(work)
            for key in ("name", "canonical_tag", "canonicalTag"):
                if raw.get(key):
                    work_names.append(str(raw[key]))
        try:
            return StoryboardCharacterCandidate.model_validate(
                {
                    "character_id": character_id,
                    "name": name,
                    "canonical_tag": source.get("canonical_tag") or source.get("canonicalTag") or "",
                    "aliases": tuple(str(item) for item in aliases if str(item).strip()),
                    "works": tuple(dict.fromkeys(work_names)),
                    "identity_component_refs": source.get("identity_component_refs")
                    or source.get("identityComponentRefs")
                    or source.get("prompt_component_refs")
                    or source.get("promptComponentRefs")
                    or (),
                }
            )
        except (TypeError, ValueError):
            return None

    def _character_terms(candidate: StoryboardCharacterCandidate) -> tuple[str, ...]:
        terms: list[str] = []
        for value in (candidate.name, candidate.canonical_tag, *candidate.aliases, *candidate.works):
            if not isinstance(value, str) or not value.strip():
                continue
            folded = value.casefold().strip()
            # Keep both the canonical underscore spelling and the readable
            # spelling.  The catalog uses underscores in tags while users
            # often type the same value with spaces.
            for term in (folded, folded.replace("_", " ")):
                term = re.sub(r"\s+", " ", term).strip()
                if term and term not in terms:
                    terms.append(term)
        return tuple(terms)

    def _character_term_match(term: str, text: str) -> bool:
        """Match ASCII names at identifier boundaries, Unicode names by text."""

        if not term or not text:
            return False
        if all(character.isascii() for character in term):
            # Use ASCII identifier characters for the boundary.  ``\w`` is
            # Unicode-aware in Python and would make Japanese adjacency act
            # differently from the catalog's natural-language matching.
            return re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])",
                text,
            ) is not None
        return term in text

    def _character_query_forms(query: str) -> tuple[str, ...]:
        folded = str(query or "").casefold().strip()
        if not folded:
            return ()
        spaced = re.sub(r"\s+", " ", folded.replace("_", " ")).strip()
        return tuple(dict.fromkeys(value for value in (folded, spaced) if value))

    def _character_matches(candidate: StoryboardCharacterCandidate, query: str) -> bool:
        raw_query = str(query or "").casefold().strip()
        return any(
            _character_term_match(term, normalized)
            or (
                not all(character.isascii() for character in term)
                and not all(character.isascii() for character in normalized)
                and len(normalized) >= 2
                and normalized in term
            )
            for form_index, normalized in enumerate(_character_query_forms(query))
            for term in _character_terms(candidate)
            if not (
                form_index
                and "_" in raw_query
                and not any(separator in term for separator in ("_", " "))
            )
        )

    def _character_partial_matches(candidate: StoryboardCharacterCandidate, query: str) -> bool:
        raw_query = str(query or "").casefold().strip()
        query_tokens = tuple(
            dict.fromkeys(
                (token, form_index)
                for form_index, normalized in enumerate(_character_query_forms(query))
                for token in re.findall(r"[\w]+", normalized)
                if len(token) >= 2
            )
        )
        if not query_tokens:
            return False
        terms = _character_terms(candidate)
        return any(
            token != term
            and (_character_term_match(token, term) or _character_term_match(term, token))
            for token, form_index in query_tokens
            for term in terms
            if len(term) >= 2
            and not (
                form_index
                and "_" in raw_query
                and not any(separator in term for separator in ("_", " "))
            )
        )

    async def load_character_candidates(
        request: Request,
        current_service: Any,
        scope: Any,
        *,
        explicit_character_id: str | None,
        query: str,
    ) -> tuple[tuple[StoryboardCharacterCandidate, ...], bool]:
        catalog = resolve_character_catalog(request, current_service)
        if catalog is None:
            return (), True
        if explicit_character_id:
            record = await scoped_store_call(catalog, "get_character", scope, explicit_character_id)
            candidate = _character_candidate(record)
            if candidate is None:
                raise StoryboardPlannerValidationError("Selected Character is unavailable in this scope")
            return (candidate,), True
        # Read every page in the same scope.  A first-page-only directory can
        # incorrectly report a valid alias as missing when the catalog is
        # ranked by favorite/post count.
        collected: dict[str, StoryboardCharacterCandidate] = {}
        offset = 0
        expected_total: int | None = None
        catalog_complete = False
        while offset < 5_000:
            result = await scoped_store_call(catalog, "list_characters", scope, query="", limit=200, offset=offset)
            raw_items = tuple((result.get("items", ()) if isinstance(result, Mapping) else result) or ())
            page = tuple(
                candidate
                for candidate in (_character_candidate(item) for item in (raw_items or ()))
                if candidate is not None
            )
            before = len(collected)
            for candidate in page:
                collected.setdefault(candidate.character_id, candidate)
            if isinstance(result, Mapping) and result.get("total") is not None:
                try:
                    expected_total = int(result.get("total"))
                except (TypeError, ValueError):
                    expected_total = None
            offset += len(raw_items)
            if expected_total is not None and offset >= expected_total:
                catalog_complete = True
                break
            if not raw_items:
                # An empty first page is a complete empty catalog.  An empty
                # page after a full page without a total is incomplete.
                catalog_complete = offset == 0 or len(collected) < 200
                break
            if len(collected) == before:
                break
            if len(raw_items) < 200 and expected_total is None:
                catalog_complete = True
                break
        if expected_total is not None and expected_total > 5_000:
            raise StoryboardPlannerUnavailable("Character catalog is too large to resolve safely")
        candidates = tuple(collected.values())
        direct = tuple(item for item in candidates if _character_matches(item, query))
        # Keep the candidate context bounded.  Direct textual matches are
        # authoritative for ambiguity; otherwise the LLM receives a bounded
        # same-scope directory and must return a typed missing/proposed result.
        return (direct[:32] if direct else candidates[:32]), catalog_complete

    async def scoped_component_revision_matches(components: Any, scope: Any, stable: Mapping[str, Any], ref: Any) -> bool:
        # Match the Sequence resolver: an explicit immutable revision is read
        # in scope and must belong to the requested component.
        if callable(getattr(components, "get_component_revision", None)):
            requested = _character_record_mapping(ref)
            revision_id = str(requested.get("component_revision_id") or requested.get("componentRevisionId") or "").strip()
            if not revision_id:
                return False
            revision = await scoped_store_call(components, "get_component_revision", scope, revision_id)
            revision_map = _character_record_mapping(revision)
            owner = str(revision_map.get("component_id") or revision_map.get("componentId") or "").strip()
            requested_component = str(requested.get("component_id") or requested.get("componentId") or "").strip()
            if not owner or owner != requested_component:
                return False
            return _component_revision_matches({**stable, "revisions": [revision_map], "latest_revision": None}, ref)
        return _component_revision_matches(stable, ref)

    async def character_component_refs(
        request: Request,
        current_service: Any,
        scope: Any,
        candidate: StoryboardCharacterCandidate,
    ) -> tuple[dict[str, Any], ...]:
        components = resolve_character_components(request, current_service)
        catalog = resolve_character_catalog(request, current_service)
        if candidate.identity_component_refs:
            if components is None:
                return ()
            verified: list[dict[str, Any]] = []
            getter = getattr(components, "get_component", None)
            if not callable(getter):
                return ()
            for ref in candidate.identity_component_refs:
                component = await scoped_store_call(
                    components,
                    "get_component",
                    scope,
                    ref.component_id,
                    include_revisions=True,
                )
                stable = _character_component_mapping(component)
                if not _valid_character_component(stable, expected_scope=scope):
                    raise StoryboardPlannerValidationError("Character component is unavailable in this scope")
                if not await scoped_component_revision_matches(components, scope, stable, ref):
                    raise StoryboardPlannerValidationError("Character component revision is unavailable in this scope")
                verified.append(ref.model_dump(mode="python"))
            return tuple(verified[:16])
        if components is None or catalog is None:
            return ()
        record = await scoped_store_call(catalog, "get_character", scope, candidate.character_id)
        source = _character_record_mapping(record)
        refs: list[dict[str, Any]] = []
        work_values = source.get("works") or ({"work_id": "default"},)
        for work in work_values:
            work_map = _character_record_mapping(work)
            work_id = str(work_map.get("work_id") or work_map.get("workId") or "").strip()
            if not work_id:
                continue
            namespace = f"character-catalog/{candidate.character_id}/{work_id}"
            rows = await scoped_store_call(components, "list_components", scope, namespace_prefix=namespace, include_revisions=True)
            for row in rows or ():
                stable = _character_component_mapping(row)
                if not _valid_character_component(stable, expected_namespace=namespace, expected_scope=scope):
                    continue
                component_id = str(stable.get("component_id") or stable.get("id") or "").strip()
                latest = stable.get("latest_revision") or stable.get("latestRevision") or {}
                latest_map = _character_record_mapping(latest)
                revision_id = str(
                    stable.get("latest_revision_id")
                    or stable.get("latestRevisionId")
                    or latest_map.get("component_revision_id")
                    or latest_map.get("id")
                    or ""
                ).strip()
                if component_id and revision_id:
                    refs.append(
                        {
                            "component_id": component_id,
                            "component_revision_id": revision_id,
                            "checksum": latest_map.get("checksum") or stable.get("checksum"),
                            "label": latest_map.get("label") or stable.get("label") or candidate.name,
                            "role": "character",
                        }
                    )
                    break
        return tuple(refs[:16])

    def character_context_for_candidate(
        candidate: StoryboardCharacterCandidate,
        refs: tuple[dict[str, Any], ...] = (),
    ) -> dict[str, Any]:
        context: dict[str, Any] = {
            "character_name": candidate.name,
            "character_id": candidate.character_id,
        }
        if candidate.canonical_tag:
            context["base_positive"] = candidate.canonical_tag
        if refs:
            context["prompt_component_refs"] = [dict(ref) for ref in refs]
        return context

    def character_context_overrides(source: Mapping[str, Any]) -> dict[str, Any]:
        """Keep only reusable non-identity edits when selection changes."""

        aliases = {
            "global_style": ("global_style", "globalStyle"),
            "invariant_outfit": ("invariant_outfit", "invariantOutfit"),
            "quality_constraints": ("quality_constraints", "qualityConstraints"),
        }
        return {
            canonical: source[name]
            for canonical, names in aliases.items()
            for name in names
            if name in source
        }

    def character_context_refs(source: Mapping[str, Any]) -> tuple[Any, ...]:
        """Read identity refs without treating a display name as identity."""

        for key in (
            "prompt_component_refs",
            "promptComponentRefs",
            "identity_component_refs",
            "identityComponentRefs",
            "prompt_component_ref",
            "promptComponentRef",
        ):
            raw = source.get(key)
            if raw is None:
                continue
            if isinstance(raw, Mapping):
                return (raw,)
            if isinstance(raw, (list, tuple)):
                return tuple(raw)
        return ()

    def character_context_positive(source: Mapping[str, Any]) -> str | None:
        for key in (
            "positive_prompt",
            "positivePrompt",
            "base_positive",
            "basePositive",
        ):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def character_context_has_selected_identity(source: Mapping[str, Any]) -> bool:
        # Either a selected component pin or a real reusable positive prompt
        # is enough to make the saved context authoritative.  A display name
        # alone deliberately remains searchable/presentational metadata.
        return bool(character_context_refs(source)) or character_context_positive(source) is not None

    def planner_context_for_existing_character(
        source: Mapping[str, Any],
        *,
        character_id: str | None = None,
    ) -> Any:
        """Project saved identity pins while retaining legacy ref spellings."""

        normalized = dict(source)
        refs = character_context_refs(source)
        if refs and not normalized.get("prompt_component_refs") and not normalized.get("promptComponentRefs"):
            normalized["prompt_component_refs"] = [
                _character_record_mapping(ref) if isinstance(ref, BaseModel) else dict(ref)
                if isinstance(ref, Mapping)
                else ref
                for ref in refs
            ]
        if character_id and not normalized.get("character_id") and not normalized.get("characterId"):
            normalized["character_id"] = character_id
        return planner_context_from_character(normalized)

    async def verify_existing_character_refs(
        request: Request,
        current_service: Any,
        scope: Any,
        context: Any,
    ) -> None:
        """Verify persisted component pins in the active scope when possible."""

        refs = tuple(getattr(context, "identity_component_refs", ()) or ())
        components = resolve_character_components(request, current_service)
        # Older/manual Sequence records can legitimately predate Prompt
        # Library persistence only when they have no component pins.  A saved
        # pin is a selection assertion and must be verified in the active
        # scope before it crosses the planner boundary.
        if not refs:
            return
        if components is None:
            raise StoryboardPlannerUnavailable(
                "Character component persistence is unavailable for the saved selection"
            )
        if scope is None:
            raise StoryboardPlannerUnavailable(
                "Character component scope is unavailable for the saved selection"
            )
        for ref in refs:
            component = await scoped_store_call(
                components,
                "get_component",
                scope,
                ref.component_id,
                include_revisions=True,
            )
            stable = _character_component_mapping(component)
            if not await scoped_component_revision_matches(components, scope, stable, ref):
                raise StoryboardPlannerValidationError(
                    "Saved Character component revision is unavailable in this scope"
                )

    def merge_manual_character_context(
        current: Any,
        resolved: Mapping[str, Any],
        *,
        preserve_identity: bool = True,
    ) -> dict[str, Any]:
        """Preserve user-owned reusable context while replacing identity pins."""

        current_value = current.get("character", {}) if isinstance(current, Mapping) else getattr(current, "character", {})
        current_raw = _character_record_mapping(current_value)
        current_id_value = (
            current.get("character_id")
            if isinstance(current, Mapping)
            else getattr(current, "character_id", None)
        )
        current_id = str(
            current_id_value
            or current_raw.get("character_id")
            or current_raw.get("characterId")
            or ""
        ).strip()
        resolved_id = str(resolved.get("character_id") or resolved.get("characterId") or "").strip()
        current_refs = character_context_refs(current_raw)
        resolved_refs = character_context_refs(resolved)
        same_identity = (
            bool(current_id and resolved_id and current_id == resolved_id)
            or (not current_id and not resolved_id)
            or (bool(current_id) and not resolved_id and not resolved_refs)
            or (
                not current_id
                and bool(resolved_id)
                and bool(current_refs)
                and bool(resolved_refs)
                and {
                    (
                        str(_character_record_mapping(ref).get("component_id") or _character_record_mapping(ref).get("componentId") or ""),
                        str(_character_record_mapping(ref).get("component_revision_id") or _character_record_mapping(ref).get("componentRevisionId") or ""),
                    )
                    for ref in current_refs
                }
                == {
                    (
                        str(_character_record_mapping(ref).get("component_id") or _character_record_mapping(ref).get("componentId") or ""),
                        str(_character_record_mapping(ref).get("component_revision_id") or _character_record_mapping(ref).get("componentRevisionId") or ""),
                    )
                    for ref in resolved_refs
                }
            )
        )
        merged = {
            str(key): value
            for key, value in resolved.items()
            if value not in (None, "", (), [], {})
        }
        for key in (
            "base_negative",
            "negative_prompt",
            "global_style",
            "globalStyle",
            "invariant_outfit",
            "invariantOutfit",
            "outfit",
            "quality_constraints",
            "qualityConstraints",
        ):
            if key in current_raw and current_raw[key] not in (None, "", (), [], {}):
                merged[key] = current_raw[key]
        # A saved selection owns its actual prompt/ref spelling.  Keep those
        # fields when the resolved identity is the same; a different explicit
        # character_id intentionally drops them so the new Character wins.
        if preserve_identity and same_identity:
            for key in (
                "name",
                "canonical_tag",
                "canonicalTag",
                "character_name",
                "characterName",
                "positive_prompt",
                "positivePrompt",
                "prompt_component_refs",
                "promptComponentRefs",
                "identity_component_refs",
                "identityComponentRefs",
            ):
                if key in current_raw and current_raw[key] not in (None, "", (), [], {}):
                    merged[key] = current_raw[key]
        return merged

    def character_context_for_proposal(
        proposal: StoryboardCharacterProposal,
        *,
        refs: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        context: dict[str, Any] = {
            "character_name": proposal.name,
            "base_positive": proposal.positive_prompt,
        }
        if proposal.negative_prompt:
            context["base_negative"] = proposal.negative_prompt
        if proposal.global_style:
            context["global_style"] = proposal.global_style
        if proposal.invariant_outfit:
            context["invariant_outfit"] = proposal.invariant_outfit
        if proposal.quality_constraints:
            context["quality_constraints"] = proposal.quality_constraints
        if proposal.aliases:
            # Keep aliases in the Sequence-owned reusable context so a later
            # replan can surface the same human vocabulary even before a
            # catalog row exists.
            context["aliases"] = list(proposal.aliases)
        if refs:
            context["prompt_component_refs"] = [dict(ref) for ref in refs]
        return context

    def resolution_candidates_payload(candidates: Sequence[StoryboardCharacterCandidate]) -> list[dict[str, Any]]:
        return [candidate.model_dump(mode="json") for candidate in candidates]

    def attach_character_resolution(
        proposal: StoryboardPlanProposal,
        *,
        resolution: StoryboardCharacterResolution | None = None,
        context: Mapping[str, Any] | None = None,
        character_proposal: StoryboardCharacterProposal | None = None,
        character_id: str | None = None,
    ) -> StoryboardPlanProposal:
        updates: dict[str, Any] = {}
        if resolution is not None:
            updates["character_resolution"] = resolution
        if character_proposal is not None:
            updates["character_proposal"] = character_proposal
        if context is not None:
            updates["context"] = context
        if character_id is not None:
            updates["character_id"] = character_id
        if not updates:
            return proposal
        payload = proposal.model_dump(mode="python")
        payload.update(updates)
        return StoryboardPlanProposal.model_validate(payload)

    async def prepare_character_apply(
        request: Request,
        current_service: Any,
        scope: Any,
        sequence_id: str,
        proposal: StoryboardPlanProposal,
        *,
        operation_idempotency_key: str | None,
        session: Any = None,
        current_snapshot: Any = None,
    ) -> Mapping[str, Any] | None:
        """Create a proposed Character component only during Apply.

        Existing catalog/component references are read and reused.  New
        prompt material gets one stable component-create key derived from the
        reviewed proposal, so a lost Apply response can safely be retried.
        """

        resolution = proposal.character_resolution
        if resolution is None:
            return None
        status_value = str(resolution.status)
        if status_value in {"ambiguous", "unresolved"}:
            raise StoryboardPlannerValidationError("Character selection is not resolved")
        current = current_snapshot
        if current is None:
            current = await call(current_service, "get", sequence_id)
        if current is None:
            raise SequenceNotFound("sequence not found")
        current_provenance = (
            current.provenance
            if isinstance(getattr(current, "provenance", None), Mapping)
            else current.get("provenance", {})
            if isinstance(current, Mapping)
            else {}
        )
        planner_state = current_provenance.get("storyboard_planner") if isinstance(current_provenance, Mapping) else None
        operations = planner_state.get("applied_operations") if isinstance(planner_state, Mapping) else ()
        checksum = storyboard_proposal_checksum(proposal)
        if operation_idempotency_key and any(
            isinstance(entry, Mapping)
            and str(entry.get("operation_idempotency_key") or "") == operation_idempotency_key
            and str(entry.get("proposal_checksum") or "") == checksum
            for entry in (operations or ())
        ):
            return None
        if int(getattr(current, "revision", 0) or 0) != proposal.base_revision:
            error = SequenceConflict("sequence changed while the plan was under review; reload and plan again")
            error.code = "sequence_revision_conflict"
            raise error
        # Production Apply passes a caller-owned transaction for catalog,
        # component, and Sequence writes.  The route handles rollback for its
        # legacy/in-memory fallback separately.  Keep this revision preflight
        # and stable creation keys for safe response-loss retries.
        if status_value in {"missing", "proposed"}:
            character_proposal = proposal.character_proposal or resolution.proposed_character
            if character_proposal is None:
                raise StoryboardPlannerValidationError("Character proposal is missing")
            context = merge_manual_character_context(
                current,
                character_context_for_proposal(character_proposal),
                preserve_identity=False,
            )
            components = resolve_character_components(request, current_service)
            if components is None:
                raise StoryboardPlannerUnavailable("Character component persistence is unavailable")
            if scope is None:
                raise StoryboardPlannerUnavailable("Character component scope is unavailable")
            creator = getattr(components, "create_component", None)
            if not callable(creator):
                raise StoryboardPlannerUnavailable("Character component persistence is unavailable")
            if components is not None:
                catalog = resolve_character_catalog(request, current_service)
                catalog_creator = getattr(catalog, "create_character", None) if catalog is not None else None
                catalog_character_id: str | None = None
                identity_tag = character_proposal.canonical_tag or re.sub(
                    r"[^a-z0-9]+", "_", character_proposal.name.casefold()
                ).strip("_")[:160]
                if not identity_tag:
                    identity_tag = "character_" + hashlib.sha256(character_proposal.name.encode()).hexdigest()[:24]
                digest = hashlib.sha256(
                    json.dumps(
                        {
                            "workspace_id": _scope_value(scope, "workspace_id"),
                            "project_id": _scope_value(scope, "project_id"),
                            "canonical_tag": identity_tag,
                            "aliases": list(character_proposal.aliases),
                            "name": character_proposal.name,
                            "positive_prompt": character_proposal.positive_prompt,
                            "negative_prompt": character_proposal.negative_prompt,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                if callable(catalog_creator):
                    create_name = (
                        "create_character_in_session"
                        if session is not None
                        and callable(getattr(catalog, "create_character_in_session", None))
                        else "create_character"
                    )
                    if session is not None and create_name != "create_character_in_session":
                        raise StoryboardPlannerUnavailable(
                            "Character catalog transaction boundary is unavailable"
                        )
                    catalog_kwargs: dict[str, Any] = {
                        "idempotency_key": "storyboard-character-catalog-" + digest[:48]
                    }
                    if create_name == "create_character_in_session":
                        catalog_kwargs["session"] = session
                    catalog_result = await scoped_store_call(
                        catalog,
                        create_name,
                        scope,
                        {
                            "name": character_proposal.name,
                            "canonical_tag": identity_tag,
                            "ja_aliases": list(character_proposal.aliases),
                        },
                        **catalog_kwargs,
                    )
                    catalog_map = _character_record_mapping(catalog_result)
                    catalog_character_id = str(
                        catalog_map.get("character_id") or catalog_map.get("characterId") or ""
                    ).strip()
                    if not catalog_character_id:
                        raise StoryboardPlannerError("Character catalog persistence returned no identity")
                    context["character_id"] = catalog_character_id
                namespace = (
                    f"character-catalog/{catalog_character_id}/default"
                    if catalog_character_id
                    else f"storyboard-character/{digest[:48]}"
                )
                component_payload = {
                    "component_kind": "selectable",
                    "role_id": "character",
                    "namespace_path": namespace,
                    "label": character_proposal.name,
                    "template_source": "",
                    "default_category": "positive",
                    "positive_segments": [
                        {
                            "segment_key": "character_prompt",
                            "category": "positive",
                            "template_source": character_proposal.positive_prompt,
                        }
                    ],
                    "negative_template_source": character_proposal.negative_prompt,
                    "metadata": {"kind": "character"},
                }
                component_key = "storyboard-character-" + digest[:48]
                create_name = (
                    "create_component_in_session"
                    if session is not None
                    and callable(getattr(components, "create_component_in_session", None))
                    else "create_component"
                )
                if session is not None and create_name != "create_component_in_session":
                    raise StoryboardPlannerUnavailable(
                        "Character component transaction boundary is unavailable"
                    )
                component_kwargs: dict[str, Any] = {"idempotency_key": component_key}
                if create_name == "create_component_in_session":
                    component_kwargs["session"] = session
                created = await scoped_store_call(
                    components,
                    create_name,
                    scope,
                    component_payload,
                    **component_kwargs,
                )
                stable = _character_component_mapping(created)
                if not _valid_character_component(stable, expected_namespace=namespace, expected_scope=scope):
                    raise StoryboardPlannerError("Character component persistence returned an invalid identity")
                latest = stable.get("latest_revision") or stable.get("latestRevision") or {}
                latest_map = _character_record_mapping(latest)
                component_id = str(stable.get("component_id") or stable.get("id") or "").strip()
                revision_id = str(
                    stable.get("latest_revision_id")
                    or stable.get("latestRevisionId")
                    or latest_map.get("component_revision_id")
                    or latest_map.get("id")
                    or ""
                ).strip()
                if not component_id or not revision_id:
                    raise StoryboardPlannerError("Character component persistence returned no revision")
                context["prompt_component_refs"] = [
                    {
                        "component_id": component_id,
                        "component_revision_id": revision_id,
                        "checksum": latest_map.get("checksum") or stable.get("checksum"),
                        "label": latest_map.get("label") or character_proposal.name,
                        "role": "character",
                    }
                ]
            return {"character": context, "character_id": context.get("character_id")}
        if not resolution.character_id:
            raise StoryboardPlannerValidationError("Resolved Character has no identity")
        resolved_context = proposal.context.model_dump(mode="python")
        # The typed resolution is authoritative even when a legacy provider
        # omits character_id from its echoed context.  This lets the merge
        # preserve an existing same-ID prompt/ref pair while still dropping it
        # for an explicit different identity.
        if not resolved_context.get("character_id"):
            resolved_context["character_id"] = resolution.character_id
        context = merge_manual_character_context(current, resolved_context)
        refs = context.get("identity_component_refs") or context.get("prompt_component_refs") or ()
        if not refs:
            # A catalog Character may predate its Prompt Library component.
            # Materialize that existing canonical identity only during Apply,
            # through the catalog service's established idempotent path.
            components = resolve_character_components(request, current_service)
            catalog = resolve_character_catalog(request, current_service)
            if components is None or catalog is None or scope is None:
                raise StoryboardPlannerUnavailable("Character component persistence is unavailable")
            getter_name = (
                "get_character_in_session"
                if session is not None
                and callable(getattr(catalog, "get_character_in_session", None))
                else "get_character"
            )
            if session is not None and getter_name != "get_character_in_session":
                raise StoryboardPlannerUnavailable(
                    "Character catalog transaction boundary is unavailable"
                )
            record_kwargs = {"session": session} if getter_name == "get_character_in_session" else {}
            record = await scoped_store_call(
                catalog, getter_name, scope, resolution.character_id, **record_kwargs
            )
            works = _character_record_mapping(record).get("works") or ()
            first_work = _character_record_mapping(works[0]) if works else {}
            work_id = str(first_work.get("work_id") or first_work.get("workId") or "").strip()
            if not work_id:
                raise StoryboardPlannerValidationError("Resolved Character has no component work")
            from generation_studio.character_catalog import CharacterCatalogService

            stable_key = "storyboard-character-catalog:" + hashlib.sha256(
                json.dumps(
                    [
                        _scope_value(scope, "workspace_id"),
                        _scope_value(scope, "project_id"),
                        resolution.character_id,
                        work_id,
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            try:
                created = await CharacterCatalogService(catalog, components).componentize(
                    scope,
                    resolution.character_id,
                    work_id,
                    "storyboard-character-catalog-" + stable_key[:48],
                    str(_scope_value(scope, "project_id") or ""),
                    session=session,
                )
            except Exception as exc:
                raise StoryboardPlannerUnavailable("Character component persistence failed") from exc
            stable = _character_component_mapping(created)
            expected_namespace = f"character-catalog/{resolution.character_id}/{work_id}"
            if not _valid_character_component(stable, expected_namespace=expected_namespace, expected_scope=scope):
                raise StoryboardPlannerError("Character component persistence returned an invalid identity")
            latest = stable.get("latest_revision") or stable.get("latestRevision") or {}
            latest_map = _character_record_mapping(latest)
            component_id = str(stable.get("component_id") or stable.get("id") or "").strip()
            revision_id = str(
                stable.get("latest_revision_id")
                or stable.get("latestRevisionId")
                or latest_map.get("component_revision_id")
                or latest_map.get("id")
                or ""
            ).strip()
            if not component_id or not revision_id:
                raise StoryboardPlannerError("Character component persistence returned no revision")
            context["identity_component_refs"] = [
                {
                    "component_id": component_id,
                    "component_revision_id": revision_id,
                    "checksum": latest_map.get("checksum") or stable.get("checksum"),
                    "label": latest_map.get("label") or context.get("character_name") or resolution.character_id,
                    "role": "character",
                }
            ]
        return {"character": context, "character_id": resolution.character_id}

    def capture_fallback_apply_state(*stores: Any) -> tuple[tuple[Any, str, Any], ...]:
        """Snapshot only explicit fake-store mutable state for compensation.

        Production PostgreSQL Apply never enters this path; it rolls back the
        active SQL transaction.  Focused in-memory adapters do not expose a
        transaction, so retain their small mutable dictionaries to guarantee
        the same no-orphan behavior in local/test runtimes.
        """

        attributes = (
            "created",
            "characters",
            "character_creation_receipts",
            "works",
            "memberships",
            "receipts",
            "_components",
            "_component_revisions",
            "_component_revision_ids",
            "_idempotency",
        )
        captured: list[tuple[Any, str, Any]] = []
        for store in stores:
            if store is None:
                continue
            for name in attributes:
                value = getattr(store, name, None)
                if isinstance(value, (dict, list, set, tuple)):
                    captured.append((store, name, copy.deepcopy(value)))
        return tuple(captured)

    async def compensate_fallback_apply_state(
        scope: Any,
        captured: Sequence[tuple[Any, str, Any]],
    ) -> None:
        """Compensate fake-store writes after a failed non-Postgres Apply."""

        by_store: dict[int, list[tuple[Any, str, Any]]] = {}
        for store, name, before in captured:
            by_store.setdefault(id(store), []).append((store, name, before))
        for entries in by_store.values():
            store = entries[0][0]
            before_by_name = {name: before for _store, name, before in entries}
            for name, deleter_name in (("created", "delete_character"), ("characters", "delete_character"), ("_components", "delete_component")):
                before = before_by_name.get(name)
                current = getattr(store, name, None)
                if not isinstance(before, Mapping) or not isinstance(current, Mapping):
                    continue
                deleter = getattr(store, deleter_name, None)
                if not callable(deleter):
                    continue
                for identity in tuple(set(current) - set(before)):
                    try:
                        result = deleter(scope, str(identity))
                        await _maybe(result)
                    except Exception:
                        # Restore the captured fake state below even when a
                        # test double exposes a best-effort delete hook only.
                        pass
            for _store, name, before in entries:
                current = getattr(store, name, None)
                try:
                    if isinstance(current, dict):
                        current.clear()
                        current.update(copy.deepcopy(before))
                    elif isinstance(current, list):
                        current[:] = copy.deepcopy(before)
                    elif isinstance(current, set):
                        current.clear()
                        current.update(copy.deepcopy(before))
                    elif isinstance(current, tuple):
                        setattr(store, name, copy.deepcopy(before))
                except Exception:
                    continue

    # Whole-Storyboard Assistant planning is review-only.  The aliases keep
    # the route compatible with early Desktop/Mobile clients while sharing
    # one proposal/apply/cancel implementation.
    @router.post("/sequences/{sequence_id}/storyboard/plan", response_model=None, status_code=status.HTTP_201_CREATED)
    @router.post("/sequences/{sequence_id}/assistant/plan", response_model=None, status_code=status.HTTP_201_CREATED)
    async def plan_storyboard(
        sequence_id: str,
        payload: StoryboardPlanCreateRequest,
        request: Request,
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        await require_write(current_service)
        try:
            provider_selected = payload.provider_id is not None
            model_selected = payload.model_id is not None
            if (
                provider_selected != model_selected
                or (
                    provider_selected
                    and (
                        not str(payload.provider_id).strip()
                        or not str(payload.model_id).strip()
                    )
                )
            ):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={
                        "code": "provider_model_pair_required",
                        "message": "provider_id and model_id must be supplied together",
                    },
                )
            planner = resolve_storyboard_planner(request, current_service, scope)
            sequence = await call(current_service, "get", sequence_id)
            if sequence is None:
                raise SequenceNotFound("sequence not found")
            if payload.revision is not None and int(payload.revision) != int(sequence.revision):
                error = SequenceConflict("sequence changed; reload before planning")
                error.code = "sequence_revision_conflict"
                raise error
            scene_count = payload.scene_count or len(getattr(sequence, "items", ()) or ())
            direction = payload.intent or payload.description or getattr(sequence, "summary", "") or getattr(sequence, "title", "")
            persisted_context_map = _character_record_mapping(getattr(sequence, "character", {}) or {})
            payload_context_map = _character_record_mapping(payload.character_context)
            persisted_character_id = str(
                getattr(sequence, "character_id", None)
                or persisted_context_map.get("character_id")
                or persisted_context_map.get("characterId")
                or ""
            ).strip() or None
            requested_character_id = str(
                payload.character_id
                or payload_context_map.get("character_id")
                or payload_context_map.get("characterId")
                or ""
            ).strip() or None
            explicit_identity_change = bool(
                requested_character_id
                and requested_character_id != persisted_character_id
            )
            saved_identity_context = character_context_has_selected_identity(persisted_context_map)
            supplied_identity_context = character_context_has_selected_identity(payload_context_map)
            # A persisted selected component/prompt is the Sequence's
            # identity pin.  A display name, direction, or alias query is
            # presentation/search context and cannot replace that pin.
            existing_context_locked = not explicit_identity_change and (
                saved_identity_context or supplied_identity_context
            )
            if saved_identity_context:
                raw_context_map = dict(persisted_context_map)
                raw_context_map.update(character_context_overrides(payload_context_map))
            elif supplied_identity_context:
                raw_context_map = dict(payload_context_map)
            else:
                raw_context_map = (
                    payload_context_map
                    if payload.character_context is not None
                    else persisted_context_map
                )
            explicit_character_id = (
                requested_character_id
                if explicit_identity_change or not existing_context_locked
                else None
            )
            # Natural-language lookup is disabled for an existing selected
            # identity.  It becomes active only for a genuinely new explicit
            # character id or for a Sequence with no selected prompt context.
            character_query = payload.character_query or raw_context_map.get("character_query") or raw_context_map.get("characterQuery") or direction
            catalog = resolve_character_catalog(request, current_service)
            if existing_context_locked:
                candidate_rows, catalog_complete = (), True
            else:
                candidate_rows, catalog_complete = await load_character_candidates(
                    request,
                    current_service,
                    scope,
                    explicit_character_id=explicit_character_id,
                    query=str(character_query or ""),
                )
            direct_candidates = tuple(
                candidate for candidate in candidate_rows if _character_matches(candidate, str(character_query or ""))
            )
            if catalog is not None and not explicit_character_id and not existing_context_locked:
                if not catalog_complete:
                    raise StoryboardPlannerUnavailable(
                        "Character catalog is incomplete; retry before resolving a Character"
                    )
                partial_candidates = tuple(
                    candidate
                    for candidate in candidate_rows
                    if _character_partial_matches(candidate, str(character_query or ""))
                )
                if len(direct_candidates) > 1 or (not direct_candidates and partial_candidates):
                    choices = direct_candidates or partial_candidates
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail={
                            "code": "character_ambiguous",
                            "message": "Character候補を確認して明示的に選択してください。",
                            "query": str(character_query or ""),
                            "candidates": resolution_candidates_payload(choices),
                        },
                    )
            context: Mapping[str, Any]
            selected_candidate: StoryboardCharacterCandidate | None = None
            if existing_context_locked:
                base_context = planner_context_for_existing_character(
                    raw_context_map,
                    character_id=persisted_character_id,
                )
                await verify_existing_character_refs(request, current_service, scope, base_context)
            else:
                base_context = (
                    planner_context_from_character(raw_context_map)
                    if payload.character_context is not None
                    else planner_context_from_sequence(sequence)
                )
            if explicit_character_id:
                selected_candidate = candidate_rows[0] if candidate_rows else None
                if selected_candidate is not None:
                    refs = await character_component_refs(request, current_service, scope, selected_candidate)
                    # Reusable non-identity edits may survive a selection
                    # change, while identity/prompt refs always come from the
                    # scope-verified catalog candidate.
                    merged_context = {
                        **character_context_overrides(raw_context_map),
                        **character_context_for_candidate(selected_candidate, refs),
                        "character_id": selected_candidate.character_id,
                    }
                    context = planner_context_from_character(merged_context).model_dump(mode="python")
                else:
                    context = base_context.model_dump(mode="python")
            else:
                context = base_context.model_dump(mode="python")
            has_existing_character_context = any(
                bool(context.get(key))
                for key in (
                    "name",
                    "character_name",
                    "character_id",
                    "positive_prompt",
                    "base_positive",
                    "prompt_component_refs",
                    "promptComponentRefs",
                )
            )
            result = getattr(planner, "plan_async", None) or getattr(planner, "plan", None)
            if not callable(result):
                raise StoryboardPlannerUnavailable("Storyboard planner is not configured")
            kwargs = {
                "direction": direction,
                "scene_count": scene_count,
                "context": context,
                "image_model_selection_id": getattr(sequence, "image_model_selection_id", None),
                "provider_id": payload.provider_id,
                "model_id": payload.model_id,
            }
            if catalog is not None and not existing_context_locked:
                kwargs.update(
                    {
                        "character_query": str(character_query or ""),
                        "character_candidates": candidate_rows,
                        "explicit_character_id": explicit_character_id,
                    }
                )
            if payload.operation_idempotency_key is not None:
                kwargs["operation_idempotency_key"] = payload.operation_idempotency_key
            # Focused legacy planner fakes often expose the original keyword
            # set without **kwargs.  Pass the new optional fields only when
            # that callable explicitly accepts them; the production planner
            # accepts all of them.
            try:
                signature = inspect.signature(result)
                parameters = signature.parameters.values()
                if not any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
                    kwargs = {
                        key: value
                        for key, value in kwargs.items()
                        if key in signature.parameters
                    }
            except (TypeError, ValueError):
                pass
            # The canonical planner works from the immutable Sequence
            # snapshot.  Keep the provider/model fields as server-owned
            # selection context; browser values are never endpoints or keys.
            planned = result(sequence, **kwargs)
            planned = await _maybe(planned)
            planned = planned if isinstance(planned, StoryboardPlanProposal) else StoryboardPlanProposal.model_validate(planned)
            if existing_context_locked:
                # The planner only supplies scene deltas for a saved
                # selection.  Its optional Character fields are ignored so a
                # provider cannot re-resolve a manual identity or replace its
                # real positive prompt/component refs.
                locked_context = base_context.model_dump(mode="python")
                if persisted_character_id and getattr(base_context, "identity_component_refs", ()):
                    resolution = StoryboardCharacterResolution(
                        status="selected",
                        query=str(character_query or ""),
                        character_id=persisted_character_id,
                        candidates=(),
                        reason="persisted_selection",
                    )
                    planned = attach_character_resolution(
                        planned,
                        resolution=resolution,
                        context=locked_context,
                        character_id=persisted_character_id,
                    )
                else:
                    locked_payload = planned.model_dump(mode="python")
                    locked_payload.update(
                        {
                            "context": locked_context,
                            "character_id": None,
                            "character_resolution": None,
                            "character_proposal": None,
                        }
                    )
                    planned = StoryboardPlanProposal.model_validate(locked_payload)
            elif selected_candidate is not None:
                # An explicit UI selection is server authority.  The LLM is
                # still called for scene planning, but it cannot replace the
                # chosen Character with another candidate.
                refs = await character_component_refs(request, current_service, scope, selected_candidate)
                explicit_context = {
                    **character_context_overrides(raw_context_map),
                    **character_context_for_candidate(selected_candidate, refs),
                    "character_id": selected_candidate.character_id,
                }
                resolution = StoryboardCharacterResolution(
                    status="selected",
                    query=str(character_query or ""),
                    character_id=selected_candidate.character_id,
                    candidates=(selected_candidate,),
                    reason="explicit_selection",
                )
                planned = attach_character_resolution(
                    planned,
                    resolution=resolution,
                    context=planner_context_from_character(explicit_context).model_dump(mode="python"),
                    character_id=selected_candidate.character_id,
                )
            elif catalog is not None:
                if len(direct_candidates) > 1:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail={
                            "code": "character_ambiguous",
                            "message": "複数のCharacter候補があります。明示的に選択してください。",
                            "query": str(character_query or ""),
                            "candidates": resolution_candidates_payload(direct_candidates),
                        },
                    )
                if not catalog_complete:
                    raise StoryboardPlannerUnavailable(
                        "Character catalog is incomplete; retry before resolving a Character"
                    )
                if len(direct_candidates) == 1:
                    selected_candidate = direct_candidates[0]
                    refs = await character_component_refs(request, current_service, scope, selected_candidate)
                    resolution = StoryboardCharacterResolution(
                        status="matched",
                        query=str(character_query or ""),
                        character_id=selected_candidate.character_id,
                        candidates=(selected_candidate,),
                        reason="catalog_alias_match",
                    )
                    planned = attach_character_resolution(
                        planned,
                        resolution=resolution,
                        context=planner_context_from_character(
                            character_context_for_candidate(selected_candidate, refs)
                        ).model_dump(mode="python"),
                        character_id=selected_candidate.character_id,
                    )
                elif planned.character_resolution is not None:
                    resolution = planned.character_resolution
                    if resolution.status in {"ambiguous"}:
                        # Provider output cannot widen the scope-owned choice
                        # set.  Return only candidates read from this scope.
                        choices = candidate_rows
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail={
                                "code": "character_ambiguous",
                                "message": "複数のCharacter候補があります。明示的に選択してください。",
                                "query": str(character_query or resolution.query or ""),
                                "candidates": resolution_candidates_payload(choices),
                            },
                        )
                    if resolution.status in {"matched", "resolved", "selected"}:
                        candidate_ids = {candidate.character_id for candidate in candidate_rows}
                        if not resolution.character_id or resolution.character_id not in candidate_ids:
                            raise StoryboardPlannerValidationError("Planner selected a Character outside this scope")
                        selected_candidate = next(candidate for candidate in candidate_rows if candidate.character_id == resolution.character_id)
                        refs = await character_component_refs(request, current_service, scope, selected_candidate)
                        planned = attach_character_resolution(
                            planned,
                            resolution=resolution.model_copy(update={"status": "matched", "character_id": selected_candidate.character_id}),
                            context=planner_context_from_character(
                                character_context_for_candidate(selected_candidate, refs)
                            ).model_dump(mode="python"),
                            character_id=selected_candidate.character_id,
                        )
                    elif resolution.status in {"missing", "proposed"}:
                        if planned.character_id is not None:
                            raise StoryboardPlannerValidationError("Missing Character proposal cannot carry a catalog identity")
                        character_proposal = planned.character_proposal or resolution.proposed_character
                        if character_proposal is None or len(character_proposal.positive_prompt.strip()) < 8:
                            raise StoryboardPlannerValidationError("Planner did not provide a meaningful Character proposal")
                        planned = attach_character_resolution(
                            planned,
                            resolution=resolution,
                            character_proposal=character_proposal,
                            context=planner_context_from_character(
                                character_context_for_proposal(character_proposal)
                            ).model_dump(mode="python"),
                        )
                elif planned.character_id is not None:
                    raise StoryboardPlannerValidationError("Planner Character identity requires a typed resolution")
                elif payload.character_query is not None or not has_existing_character_context:
                    raise StoryboardPlannerValidationError("Planner did not resolve or propose a Character")
            cache_planned_proposal(scope, sequence_id, planned)
            return public_storyboard_proposal(planned)
        except StoryboardPlanConflict as exc:
            raise _sequence_error_response(exc) from exc
        except StoryboardPlanValidationError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_storyboard_plan", "message": str(exc)}) from exc
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_storyboard_plan", "message": str(exc)}) from exc
        except StoryboardPlannerUnavailable as exc:
            raise HTTPException(status_code=503, detail={"code": "assistant_provider_unavailable", "message": str(exc), "retryable": True}) from exc
        except StoryboardPlanCancelled as exc:
            raise HTTPException(status_code=409, detail={"code": "storyboard_plan_cancelled", "message": str(exc)}) from exc
        except StoryboardPlannerError as exc:
            raise HTTPException(status_code=422, detail={"code": getattr(exc, "code", "storyboard_planner_error"), "message": str(exc)}) from exc
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise _sequence_error_response(exc) from exc

    @router.get("/sequences/{sequence_id}/storyboard/plans/{proposal_id}", response_model=None)
    @router.get("/sequences/{sequence_id}/assistant/plans/{proposal_id}", response_model=None)
    async def get_storyboard_plan(
        sequence_id: str,
        proposal_id: str,
        request: Request,
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        try:
            planned = get_cached_proposal(scope, sequence_id, proposal_id)
            if planned is None or str(getattr(planned, "storyboard_id", "")) != sequence_id:
                raise StoryboardPlanNotFound("Storyboard plan proposal not found")
            return public_storyboard_proposal(planned)
        except StoryboardPlanNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/storyboard/plans/{proposal_id}/apply", response_model=None)
    @router.post("/sequences/{sequence_id}/assistant/plans/{proposal_id}/apply", response_model=None)
    @router.post("/sequences/{sequence_id}/assistant/apply/{proposal_id}", response_model=None)
    async def apply_storyboard_plan(
        sequence_id: str,
        proposal_id: str,
        payload: StoryboardPlanApplyRequest | None = Body(default=None),
        request: Request = None,  # type: ignore[assignment]
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        await require_write(current_service)
        body = payload or StoryboardPlanApplyRequest()
        try:
            # Apply is always anchored to the canonical plan retained by this
            # scope-aware bridge.  A body proposal can only echo that value;
            # it is never allowed to recreate a missing cache entry.
            planned = get_cached_proposal(scope, sequence_id, proposal_id)
            if planned is None:
                raise StoryboardPlanNotFound("Storyboard plan proposal not found")
            planned = planned if isinstance(planned, StoryboardPlanProposal) else StoryboardPlanProposal.model_validate(planned)
            if planned.proposal_id != proposal_id or planned.storyboard_id != sequence_id:
                raise StoryboardPlanNotFound("Storyboard plan proposal not found")
            canonical_checksum = storyboard_proposal_checksum(planned)
            if body.expected_proposal_checksum is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "code": "storyboard_proposal_checksum_required",
                        "message": "Storyboard Apply requires expected_proposal_checksum",
                    },
                )
            if body.expected_proposal_checksum != canonical_checksum:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "code": "storyboard_proposal_checksum_conflict",
                        "message": "Storyboard plan checksum does not match the canonical proposal",
                    },
                )
            reviewed = planned
            if body.proposal is not None:
                echoed = body.proposal if isinstance(body.proposal, StoryboardPlanProposal) else StoryboardPlanProposal.model_validate(body.proposal)
                reviewed = _reviewed_storyboard_proposal(planned, echoed)
            atomic_apply = getattr(current_service, "apply_storyboard_proposal_atomic", None)
            if callable(atomic_apply):
                async def prepare_in_transaction(
                    active_session: Any, current_snapshot: Any
                ) -> Mapping[str, Any] | None:
                    return await prepare_character_apply(
                        request,
                        current_service,
                        scope,
                        sequence_id,
                        reviewed,
                        operation_idempotency_key=body.operation_idempotency_key,
                        session=active_session,
                        current_snapshot=current_snapshot,
                    )

                applied = await _maybe(
                    atomic_apply(
                        sequence_id,
                        reviewed,
                        revision=body.revision,
                        operation_idempotency_key=body.operation_idempotency_key,
                        preserve_unplanned_items=body.preserve_unplanned_items,
                        allow_destructive_removal=body.allow_destructive_removal,
                        force=body.force,
                        canonical_proposal=planned,
                        character_update_factory=prepare_in_transaction,
                    )
                )
            else:
                # In-memory/focused fakes have no shared SQL transaction.  Keep
                # their existing domain path unchanged; production PostgreSQL
                # services always expose the atomic boundary above.
                catalog_store = resolve_character_catalog(request, current_service)
                component_store = resolve_character_components(request, current_service)
                captured_state = capture_fallback_apply_state(catalog_store, component_store)
                try:
                    character_update = await prepare_character_apply(
                        request,
                        current_service,
                        scope,
                        sequence_id,
                        reviewed,
                        operation_idempotency_key=body.operation_idempotency_key,
                    )
                    applied = await _maybe(
                        apply_storyboard_proposal_to_service_async(
                            current_service,
                            sequence_id,
                            reviewed,
                            revision=body.revision,
                            operation_idempotency_key=body.operation_idempotency_key,
                            preserve_unplanned_items=body.preserve_unplanned_items,
                            allow_destructive_removal=body.allow_destructive_removal,
                            force=body.force,
                            canonical_proposal=planned,
                            character_update=character_update,
                        )
                    )
                except BaseException:
                    await compensate_fallback_apply_state(scope, captured_state)
                    raise
            mark_cached_proposal_applied(scope, sequence_id, proposal_id, planned)
            return {
                "proposal": public_storyboard_proposal(reviewed),
                "proposal_checksum": canonical_checksum,
                "proposalChecksum": canonical_checksum,
                "applied_proposal_checksum": storyboard_proposal_checksum(reviewed),
                "appliedProposalChecksum": storyboard_proposal_checksum(reviewed),
                "sequence": _public(applied),
            }
        except StoryboardPlanNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except StoryboardPlanConflict as exc:
            raise _sequence_error_response(exc) from exc
        except StoryboardPlannerUnavailable as exc:
            raise HTTPException(status_code=503, detail={"code": "assistant_provider_unavailable", "message": str(exc), "retryable": True}) from exc
        except StoryboardHistoryConflict as exc:
            raise _sequence_error_response(exc) from exc
        except StoryboardPlannerError as exc:
            raise HTTPException(status_code=422, detail={"code": getattr(exc, "code", "storyboard_planner_error"), "message": str(exc)}) from exc
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/storyboard/plans/{proposal_id}/cancel", response_model=None)
    @router.post("/sequences/{sequence_id}/assistant/plans/{proposal_id}/cancel", response_model=None)
    @router.post("/sequences/{sequence_id}/assistant/cancel/{proposal_id}", response_model=None)
    async def cancel_storyboard_plan(
        sequence_id: str,
        proposal_id: str,
        request: Request,
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        await require_write(current_service)
        try:
            entry = get_cached_entry(scope, sequence_id, proposal_id)
            planned = entry[1] if entry is not None else None
            if planned is None or str(getattr(planned, "storyboard_id", "")) != sequence_id:
                raise StoryboardPlanNotFound("Storyboard plan proposal not found")
            if entry[2] == "applied":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "code": "storyboard_plan_already_applied",
                        "message": "Storyboard plan has already been applied",
                    },
                )
            pop_cached_proposal(scope, sequence_id, proposal_id)
            return {
                "status": "cancelled",
                "proposal_id": proposal_id,
                "sequence_id": sequence_id,
                "proposal": public_storyboard_proposal(planned),
            }
        except StoryboardPlanNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except StoryboardPlanConflict as exc:
            raise _sequence_error_response(exc) from exc
        except StoryboardPlanCancelled as exc:
            raise HTTPException(status_code=409, detail={"code": "storyboard_plan_cancelled", "message": str(exc)}) from exc

    @router.post("/variation-program-previews/{preview_id}/project-sequence", response_model=None, status_code=status.HTTP_201_CREATED)
    async def project_variation_sequence(
        preview_id: str,
        payload: VariationSequenceProjectionRequest,
        request: Request,
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        """Project server-saved multi-frame Variation provenance to Sequence."""

        await require_write(current_service)
        app_state = getattr(getattr(request, "app", None), "state", None)
        studio_state = getattr(app_state, "studio", None) if app_state is not None else None
        store = variation_program_store or getattr(studio_state, "variation_program_store", None)
        if store is None:
            raise HTTPException(status_code=503, detail={"code": "variation_projection_unavailable", "message": "Variation Prompt Program persistence is not configured", "retryable": True})

        async def store_call(name: str, *args: Any) -> Any:
            method = getattr(store, name, None)
            if not callable(method):
                raise HTTPException(status_code=503, detail={"code": "variation_projection_unavailable", "message": f"Variation operation is unavailable: {name}", "retryable": True})
            try:
                result = method(scope, *args)
            except TypeError:
                # Lightweight contract stores used by tests may already be
                # bound to scope and expose the shorter signature.
                result = method(*args)
            return await _maybe(result)

        def field(value: Any, *names: str, default: Any = None) -> Any:
            source = value.model_dump(mode="python") if isinstance(value, BaseModel) else value if isinstance(value, Mapping) else {}
            for name in names:
                if name in source:
                    return source[name]
                try:
                    found = getattr(value, name)
                except AttributeError:
                    continue
                if found is not None:
                    return found
            return default

        try:
            preview = await store_call("get_preview", preview_id)
            combination = None
            getter = getattr(store, "get_combination", None)
            if callable(getter):
                combination = await store_call("get_combination", preview_id, payload.combination_id)
            if combination is None:
                combinations = field(preview, "combinations", default=()) or ()
                combination = next((item for item in combinations if str(field(item, "combination_id", "combinationId", "id", default="")) == payload.combination_id), None)
            if combination is None:
                raise SequenceNotFound("Variation combination not found")
            combination_map = combination.model_dump(mode="python") if isinstance(combination, BaseModel) else dict(combination) if isinstance(combination, Mapping) else {}
            compiled = field(combination_map, "compiled_plan_json", "compiled_plan", "compiledPlan", default={})
            saved_plan = dict(compiled) if isinstance(compiled, Mapping) else {}
            for key in (
                "preview_id",
                "combination_id",
                "program_id",
                "program_revision_id",
                "program_checksum",
                "prompt_schema_revision_id",
                "prompt_schema_checksum",
                "renderer_target",
                "renderer_version",
                "character",
                "character_id",
                "shared_context",
                "shared_revisions",
            ):
                if key not in saved_plan and key in combination_map:
                    saved_plan[key] = combination_map[key]
            saved_plan.setdefault("preview_id", preview_id)
            saved_plan.setdefault("combination_id", payload.combination_id)
            frames = field(combination_map, "frames", "pose_frames", "poseFrames", "frame_provenance", "frameProvenance", default=None)
            if frames is not None:
                saved_plan["frames"] = frames
            if "frames" not in saved_plan:
                frames = field(saved_plan, "frames", "pose_frames", "poseFrames", default=None)
                if frames is not None:
                    saved_plan["frames"] = frames
            projected = project_variation_frames_to_sequence_payload(saved_plan, title=payload.title)
            operation_key = payload.operation_idempotency_key
            if operation_key is None:
                created = await call(current_service, "create", projected)
            else:
                created = await call(current_service, "create", projected, operation_idempotency_key=operation_key)
            return {
                "sequence_id": created.id,
                "frame_count": len(created.items),
                "replayed": False,
                "sequence": _public(created),
            }
        except SequenceConflict as exc:
            raise _sequence_error_response(exc) from exc
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise _sequence_error_response(exc) from exc

    # 単発Storyboard automationも既存Sequenceの認証/scope/write policyと
    # SequenceServiceへ接続する。専用queue/Artifact/常駐workerは作らない。
    from apps.api.storyboard_automation_routes import attach_storyboard_automation_routes

    attach_storyboard_automation_routes(
        router,
        resolve_service=resolve_service,
        resolve_scope=resolve_scope,
        require_write=require_write,
        planner_resolver=resolve_storyboard_planner,
    )

    return router


def mount_sequence_routes(
    app: FastAPI,
    service: SequenceService | None = None,
    **kwargs: Any,
) -> APIRouter:
    """Mount and return a sequence router for a small host app/test."""

    router = create_sequence_router(service, **kwargs)
    app.include_router(router)
    return router


__all__ = [
    "SequenceCreateRequest",
    "SequenceUpdateRequest",
    "SequenceItemRequest",
    "SequenceMutationRequest",
    "SequenceReorderRequest",
    "SequenceDuplicateItemRequest",
    "SequenceDuplicateRequest",
    "SequenceAdoptOutputRequest",
    "SequenceGenerateRequest",
    "SequenceTemplateRequest",
    "SequenceInstantiateRequest",
    "StoryboardPlanCreateRequest",
    "StoryboardPlanApplyRequest",
    "StoryboardCharacterUpdateRequest",
    "VariationSequenceProjectionRequest",
    "create_sequence_router",
    "mount_sequence_routes",
]
