"""HTTP routes for the durable assistant editing contract.

The existing Prompt Assistant routes remain intact for compatibility.  These
routes expose the project/artifact/session/proposal lifecycle without creating
Runs on Apply; Generate returns only an immutable prompt pin for the existing
generation boundary to consume.
"""

# FastAPI's dependency marker is intentionally used in route signatures.
# ruff's B008 rule cannot distinguish these declarative defaults.
# ruff: noqa: B008

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from generation_studio.assistant_editing import (
    AssistantEditingError,
    AssistantEditingService,
    AssistantNotFound,
    AssistantProviderUnavailable,
    RevisionConflict,
    StaleProposal,
    validate_creation_settings,
)
from generation_studio.creative_prompt import GenerationReferencePin
from generation_studio.domain import IdempotencyConflict, ScopeContext, ScopeViolation
from generation_studio.llm import LLMError, MaterialBinding, MaterialBindingConflict, PromptRequest, ProviderUnavailable
from generation_studio.llm_refusal import diagnostic_retryable as is_diagnostic_retryable
from generation_studio.prompt_profiles import PROMPT_PROFILES
from generation_studio.security import reject_prompt_source, reject_secret_or_path
from pydantic import BaseModel, ConfigDict, Field, field_validator


class AssistantSessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    session_id: str | None = Field(default=None, pattern=r"^ses_[A-Za-z0-9_-]{8,160}$")
    media: Literal["image", "video", "h3"] | None = None
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class AssistantProposalCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    instruction: str = Field(min_length=1, max_length=16_000)
    base_revision_id: str
    base_revision_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    idempotency_key: str = Field(min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
    project_constraints: tuple[str, ...] = Field(default=(), max_length=64)
    provider_id: str | None = Field(default=None, pattern=r"^llp_[A-Za-z0-9_-]{8,160}$")
    model_id: str | None = Field(default=None, pattern=r"^lmd_[A-Za-z0-9_-]{8,160}$")
    external_egress_approved: bool = False
    max_cost_micros: int | None = Field(default=None, ge=1, le=1_000_000_000)
    instruction_profile: Literal["general", "nsfw"] = "general"
    target_prompt_profile_id: str | None = None
    material_bindings: tuple[MaterialBinding, ...] = Field(default=(), max_length=8)
    active_reference_modes: tuple[str, ...] = Field(default=(), max_length=16)

    @field_validator("active_reference_modes")
    @classmethod
    def validate_reference_modes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return PromptRequest(media="image", purpose="image_prompt", request="validation", idempotency_key="validation", active_reference_modes=value).active_reference_modes

    @field_validator("target_prompt_profile_id")
    @classmethod
    def known_prompt_profile(cls, value: str | None) -> str | None:
        if value is not None and value not in PROMPT_PROFILES:
            raise ValueError("target_prompt_profile_id must be a known prompt profile")
        return value

    @field_validator("model_id")
    @classmethod
    def provider_model_pair(cls, value: str | None, info: Any) -> str | None:
        provider_id = info.data.get("provider_id")
        if bool(provider_id) != bool(value):
            raise ValueError("assistant provider and model must be selected together")
        return value


class AssistantProposalApplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_base_revision_id: str | None = None
    expected_base_revision_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class AssistantStartOverRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_prompt: dict[str, Any]
    expected_revision_id: str
    expected_revision_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    references: tuple[dict[str, Any], ...] | None = Field(default=None, max_length=64)
    settings: dict[str, Any] | None = None
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class CreationArtifactCreateRequest(BaseModel):
    """Create a project-scoped Image/Video PromptDraft document."""

    model_config = ConfigDict(extra="forbid")

    media: Literal["image", "video"]
    prompt: str = Field(min_length=1, max_length=16_000)
    label: str | None = Field(default=None, max_length=160)
    negative: str | None = Field(default=None, max_length=8_000)
    references: tuple[dict[str, Any], ...] = Field(default=(), max_length=64)
    settings: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str = Field(min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")

    @field_validator("label")
    @classmethod
    def label_safe(cls, value: str | None) -> str | None:
        if value is not None:
            reject_secret_or_path(value, "artifact.label")
        return value

    @field_validator("prompt", "negative")
    @classmethod
    def prompt_safe(cls, value: str | None) -> str | None:
        if value is not None:
            reject_prompt_source(value, "artifact.prompt")
        return value

    @field_validator("references")
    @classmethod
    def references_safe(cls, value: Any) -> Any:
        reject_secret_or_path(value, "artifact.payload")
        return value

    @field_validator("settings")
    @classmethod
    def settings_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        reject_secret_or_path(value, "artifact.payload")
        return validate_creation_settings(value)


class CreationArtifactRenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=160)

    @field_validator("label")
    @classmethod
    def label_safe(cls, value: str) -> str:
        reject_secret_or_path(value, "artifact.label")
        return value


class CreationArtifactSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=16_000)
    negative: str | None = Field(default=None, max_length=8_000)
    label: str | None = Field(default=None, max_length=160)
    references: tuple[dict[str, Any], ...] | None = Field(default=None, max_length=64)
    settings: dict[str, Any] | None = None
    expected_revision_id: str
    expected_revision_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    idempotency_key: str = Field(min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")

    @field_validator("label")
    @classmethod
    def label_safe(cls, value: str | None) -> str | None:
        if value is not None:
            reject_secret_or_path(value, "artifact.label")
        return value

    @field_validator("prompt", "negative")
    @classmethod
    def prompt_safe(cls, value: str | None) -> str | None:
        if value is not None:
            reject_prompt_source(value, "artifact.prompt")
        return value

    @field_validator("references")
    @classmethod
    def references_safe(cls, value: Any) -> Any:
        if value is not None:
            reject_secret_or_path(value, "artifact.payload")
        return value

    @field_validator("settings")
    @classmethod
    def settings_safe(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        reject_secret_or_path(value, "artifact.payload")
        return validate_creation_settings(value)


def _public(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _public(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_public(child) for child in value]
    return value


def _proposal_public(value: Any) -> dict[str, Any]:
    result = _public(value)
    result["reference_plan"] = result.get("patch", {}).get("reference_plan", [])
    return result


async def _call(value: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke sync/fake and async production repository methods uniformly."""

    result = value(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result



async def list_creation_artifacts_payload(service: AssistantEditingService, scope: ScopeContext, *, run_store: Any, h3_store: Any, storage: Any) -> dict:
    store = getattr(service, "prompt_store", None)
    lister = getattr(store, "list_drafts", None)
    if not callable(lister):
        raise HTTPException(status_code=503, detail="canonical artifact persistence is not configured")
    drafts = await _call(lister, scope, limit=200, include_canvas=False)
    drafts = [draft for draft in drafts if getattr(draft, "input", None) is not None and getattr(draft.input, "media", None) in {"image", "video"}]
    summaries = None
    batch = getattr(run_store, "creation_artifact_run_summaries", None)
    if callable(batch):
        try:
            summaries = await _call(batch, scope, [draft.draft_id for draft in drafts])
        except Exception:
            pass
    items = [await _creation_artifact_payload(
        service, scope, draft.draft_id, draft=draft, run_store=run_store,
        h3_store=h3_store, storage=storage,
        run_summary=summaries.get(draft.draft_id) if summaries is not None else None,
    ) for draft in drafts]
    return {"items": items, "scope": {"workspace_id": scope.workspace_id, "project_id": scope.project_id}}


async def _creation_artifact_payload(service: AssistantEditingService, scope: ScopeContext, artifact_id: str, *, draft: Any | None = None, run_store: Any | None = None, h3_store: Any | None = None, snapshot: Any | None = None, storage: Any | None = None, run_summary: Mapping | None = None) -> dict[str, Any]:
    """Project a canonical PromptDraft into the Create switcher DTO.

    The opaque IDs remain transport-only.  Primary UI receives a human label,
    media, status, and revision metadata while the existing Assistant
    ``get_artifact`` projection remains the semantic source of truth.
    """

    if artifact_id.startswith("cvs_"):
        raise KeyError("assistant artifact not found")
    if snapshot is None:
        projector = getattr(service, "project_prompt_draft", None)
        if draft is not None and artifact_id.startswith("pdr_") and callable(projector):
            snapshot = await _call(projector, scope, draft)
        else:
            snapshot = await service.get_artifact(scope, artifact_id)
    if draft is None:
        store = getattr(service, "prompt_store", None)
        getter = getattr(store, "get_draft", None)
        if callable(getter) and artifact_id.startswith("pdr_"):
            draft = await getter(scope, artifact_id)
    if draft is not None and getattr(getattr(draft, "input", None), "media", None) == "canvas":
        raise KeyError("assistant artifact not found")
    current = snapshot.current_revision
    canonical = current.canonical_prompt
    label = getattr(draft, "label", None) or getattr(canonical, "positive", None) or getattr(canonical, "scene", None) or "Untitled creation"
    status = getattr(draft, "status", None) or "draft"
    output_ids = list(snapshot.output_ids)
    updated_at = current.created_at
    # Image/Video generation keeps the existing Run repository as the
    # output/Activity authority.  Project the runs that were pinned to this
    # creative artifact so a refresh/restart can restore the latest output
    # without adding a parallel artifact-output table or browser cache.
    lister = getattr(run_store, "list_runs", None) if run_store is not None else None
    latest_run_query = getattr(run_store, "latest_run_for_creation_artifact", None) if run_store is not None else None
    latest_output_query = getattr(run_store, "latest_successful_output_for_creation_artifact", None) if run_store is not None else None
    count_query = getattr(run_store, "count_runs_for_creation_artifact", None) if run_store is not None else None
    output_count = 0
    latest_output: dict[str, Any] | None = None
    if run_summary is not None or callable(latest_run_query):
        # Production repositories expose artifact-scoped predicates so this
        # read remains bounded even when a project contains thousands of
        # unrelated Runs.  The target query is the source of status semantics:
        # latest linked Run may be failed/quarantined while latest_output keeps
        # the last successful canonical OutputVersion.
        try:
            latest_run = run_summary.get("latest_run") if run_summary is not None else await _call(latest_run_query, scope, artifact_id)
            if latest_run is not None:
                for value in getattr(latest_run, "output_asset_ids", ()) or ():
                    if isinstance(value, str) and value not in output_ids:
                        output_ids.append(value)
                output_version_id = getattr(latest_run, "output_version_id", None)
                if isinstance(output_version_id, str) and output_version_id not in output_ids:
                    output_ids.append(output_version_id)
                run_status = getattr(latest_run, "status", None)
                status = getattr(run_status, "value", run_status) or status
                run_updated_at = getattr(latest_run, "updated_at", None) or getattr(latest_run, "created_at", None)
                if run_updated_at is not None and run_updated_at > updated_at:
                    updated_at = run_updated_at
            if run_summary is not None:
                output_count = int(run_summary.get("successful_count") or 0)
            elif callable(count_query):
                output_count = int(await _call(count_query, scope, artifact_id, successful_only=True) or 0)
            if run_summary is not None or callable(latest_output_query):
                candidate = run_summary.get("latest_output") if run_summary is not None else await _call(latest_output_query, scope, artifact_id)
                if isinstance(candidate, BaseModel):
                    candidate = candidate.model_dump(mode="json")
                if isinstance(candidate, Mapping):
                    latest_output = {
                        "run_id": candidate.get("run_id"),
                        "output_version_id": candidate.get("output_version_id"),
                        "asset_id": candidate.get("asset_id"),
                        "media": candidate.get("media"),
                        "status": getattr(candidate.get("status"), "value", candidate.get("status")) or "succeeded",
                        "asset_route": candidate.get("asset_route") or candidate.get("content_url") or (f"/api/v1/assets/{candidate.get('asset_id')}/content" if isinstance(candidate.get("asset_id"), str) and candidate.get("asset_id", "").startswith("ast_") else None),
                        "poster_route": candidate.get("poster_route") or candidate.get("poster_url"),
                        "checksum": candidate.get("checksum"),
                        "mime_type": candidate.get("mime_type") or candidate.get("mimeType"),
                        "width": candidate.get("width"),
                        "height": candidate.get("height"),
                        "duration_ms": candidate.get("duration_ms") or candidate.get("durationMs"),
                        "created_at": candidate.get("created_at"),
                        "updated_at": candidate.get("updated_at"),
                    }
                    if latest_output["media"] == "image" and storage is not None:
                        from generation_studio.output_facts import resolve_generation_output_facts
                        try:
                            facts = await resolve_generation_output_facts(
                                scope, latest_output["output_version_id"],
                                expected_run_id=latest_output["run_id"],
                                expected_asset_id=latest_output["asset_id"],
                                expected_checksum=latest_output["checksum"],
                                run_store=run_store, storage=storage,
                            )
                            latest_output.update({key: value for key, value in facts.items()
                                                  if key in {"width", "height", "actual_seed", "seed_provenance", "seed_evidence"}})
                        except (ValueError, OSError, ScopeViolation):
                            # 古い履歴自体は読めるまま、不確かなseedを確定値にしない。
                            latest_output.update(actual_seed=None, seed_provenance="unreported")
                    for key in ("asset_id", "output_version_id"):
                        value = latest_output.get(key)
                        if isinstance(value, str) and value not in output_ids:
                            output_ids.append(value)
                    latest_output_updated = latest_output.get("updated_at") or latest_output.get("created_at")
                    if latest_output_updated is not None and latest_output_updated > updated_at:
                        # ``updated_at`` on the artifact describes the latest
                        # linked Run, not the older successful output; keep the
                        # maximum only for compatibility with prior payloads.
                        updated_at = max(updated_at, latest_output_updated)
        except Exception:
            # The artifact remains readable when the optional Run projection
            # is temporarily unavailable; the canonical draft is still the
            # authoritative lifecycle source.
            pass
    elif callable(lister):
        linked_h3_ids = {artifact_id}
        if h3_store is not None:
            try:
                loader = getattr(h3_store, "load_scope", None)
                if callable(loader):
                    await _call(loader, scope)
                plan_map = getattr(h3_store, "plans", {})
                for plan_id, plan in (plan_map.items() if isinstance(plan_map, Mapping) else ()):
                    if getattr(plan, "prompt_draft_id", None) == artifact_id:
                        linked_h3_ids.add(str(plan_id))
            except Exception:
                # H3 is an optional specialist projection; the canonical Video
                # document remains readable when its store is temporarily stale.
                pass
        # Compatibility fallback for lightweight/fake stores predating the
        # artifact-scoped query methods.  Production PostgresRunStore always
        # takes the bounded predicate branch above.
        try:
            rows = await _call(lister, scope, limit=200)
            runs = rows[0] if isinstance(rows, tuple) else rows
            for run in runs or ():
                request_json = getattr(run, "request_json", None)
                if not isinstance(request_json, Mapping):
                    continue
                pin = request_json.get("prompt_pin")
                pin_artifact_id = pin.get("artifact_id") if isinstance(pin, Mapping) else None
                request_h3_ids = {request_json.get("h3_plan_id"), request_json.get("h3_application_id"), request_json.get("h3_revision_id")}
                if pin_artifact_id not in linked_h3_ids and request_json.get("assistant_artifact_id") not in linked_h3_ids and not request_h3_ids.intersection(linked_h3_ids):
                    continue
                for value in getattr(run, "output_asset_ids", ()) or ():
                    if isinstance(value, str) and value not in output_ids:
                        output_ids.append(value)
                output_version_id = getattr(run, "output_version_id", None)
                if isinstance(output_version_id, str) and output_version_id not in output_ids:
                    output_ids.append(output_version_id)
                run_status = getattr(run, "status", None)
                status = getattr(run_status, "value", run_status) or status
                run_updated_at = getattr(run, "updated_at", None) or getattr(run, "created_at", None)
                if run_updated_at is not None and run_updated_at > updated_at:
                    updated_at = run_updated_at
                run_status_value = getattr(getattr(run, "status", None), "value", getattr(run, "status", None))
                if run_status_value == "succeeded" and output_version_id:
                    output_count += 1
        except Exception:
            pass
    return {
        "artifact_id": snapshot.artifact_id,
        "media": snapshot.media,
        "label": str(label)[:160],
        # The Project creation DTO must be sufficient to select a document
        # without waiting for a second Assistant projection.  This prevents a
        # just-mounted media workspace from briefly owning the shared prompt
        # and replacing the server-selected document text.
        "prompt": (
            getattr(canonical, "positive", None)
            if snapshot.media == "image"
            else getattr(canonical, "scene", None)
        )
        or "",
        "negative": getattr(canonical, "negative", None) or "",
        "status": status,
        "current_revision_id": snapshot.current_revision_id,
        "current_revision_checksum": snapshot.current_revision_checksum,
        "reference_plan": _public(current.reference_plan),
        "revision": current.revision,
        "references": _public(snapshot.references),
        "settings": _public(snapshot.settings),
        "output_ids": output_ids,
        "output_count": output_count,
        "latest_output": _public(latest_output),
        "created_at": snapshot.created_at,
        "updated_at": updated_at,
    }


def _reference_context_row(value: Mapping[str, Any], *, allow_unresolved: bool = False) -> dict[str, Any]:
    raw = dict(value)
    if allow_unresolved and not isinstance(raw.get("checksum"), str):
        source_id = raw.get("source_id") or raw.get("reference_id")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("reference source id is required")
        return {
            "source_type": str(raw.get("source_type") or "asset"),
            "source_id": source_id,
            "role": str(raw.get("role") or "reference"),
        }
    reference = GenerationReferencePin.model_validate(raw)
    # PromptDraft context refs use the canonical source_id spelling.  Keep the
    # checksum alongside the opaque binding so the Assistant projection can
    # rehydrate without another upload or a mutable browser cache.
    return {
        "source_type": reference.source_type,
        "source_id": reference.reference_id,
        "role": reference.role,
        "checksum": reference.checksum,
    }


async def _validate_output_reference_rows(
    run_store: Any,
    scope: ScopeContext,
    refs: tuple[Mapping[str, Any], ...],
) -> None:
    """Re-resolve output-version references at the server action boundary."""

    output_refs = [item for item in refs if str(item.get("source_type")) == "output_version"]
    if not output_refs:
        return
    resolver = getattr(run_store, "resolve_output_version_reference", None) if run_store is not None else None
    if not callable(resolver):
        resolver = getattr(run_store, "resolve_output_version_source", None) if run_store is not None else None
    if not callable(resolver):
        raise HTTPException(status_code=503, detail="output reference validation is unavailable")
    for item in output_refs:
        source_id = str(item.get("source_id") or "")
        expected_checksum = str(item.get("checksum") or "")
        try:
            try:
                resolved = resolver(scope, source_id, expected_checksum=expected_checksum)
                if inspect.isawaitable(resolved):
                    resolved = await resolved
            except TypeError:
                resolved = resolver(scope, source_id)
                if inspect.isawaitable(resolved):
                    resolved = await resolved
        except ScopeViolation:
            raise
        except Exception as exc:
            raise ValueError("output reference is not a ready scoped OutputVersion") from exc
        if not isinstance(resolved, Mapping):
            if isinstance(resolved, BaseModel):
                resolved = resolved.model_dump(mode="json")
            else:
                resolved = {key: getattr(resolved, key, None) for key in ("checksum", "asset_id", "output_version_id")}
        resolved_checksum = str(resolved.get("checksum") or "")
        if not resolved_checksum or resolved_checksum != expected_checksum:
            raise ValueError("output reference checksum is stale")


def create_assistant_editing_router(state_dependency: Callable[..., Any], scope_dependency: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/api/v1/assistant", tags=["assistant-editing"])

    def resolve_service(request: Any) -> AssistantEditingService:
        studio = request.app.state.studio
        service = getattr(studio, "assistant_editing_service", None)
        if service is None or not hasattr(service, "create_artifact"):
            raise HTTPException(status_code=503, detail="Assistant editing persistence is not configured")
        return service

    def require_write(scope: ScopeContext) -> None:
        if not scope.can_write():
            raise HTTPException(status_code=403, detail="artifact write access is required")

    def reject_canvas_draft(draft: Any) -> None:
        if getattr(getattr(draft, "input", None), "media", None) == "canvas":
            raise HTTPException(status_code=404, detail="artifact not found")

    async def call(value: Any, *args: Any, **kwargs: Any) -> Any:
        result = value(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result

    def public_assistant_selection(request: Request, provider_id: str, model_id: str) -> dict[str, str]:
        """Project durable internal provider provenance back to public catalog IDs."""

        prompt_store = getattr(request.app.state.studio, "llm_store", None)
        registry = getattr(prompt_store, "providers", None)
        capabilities = getattr(registry, "capabilities", None)
        if callable(capabilities):
            try:
                rows = capabilities()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                rows = ()
            for capability in rows:
                if getattr(capability, "provider_id", None) != provider_id or getattr(capability, "model_id", None) != model_id:
                    continue
                return {
                    "provider_id": getattr(capability, "public_provider_id", None) or provider_id,
                    "model_id": getattr(capability, "public_model_id", None) or model_id,
                }
        # Durable provenance is still useful to non-browser clients when the
        # catalog is temporarily unavailable. Browser callers will simply fall
        # back to the first currently runnable public capability.
        return {"provider_id": provider_id, "model_id": model_id}

    @router.get("/artifacts")
    async def list_creation_artifacts(request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            service = resolve_service(request)
            return await list_creation_artifacts_payload(
                service, scope,
                run_store=getattr(request.app.state.studio, "run_store", None),
                h3_store=getattr(request.app.state.studio, "h3_store", None),
                storage=getattr(request.app.state.studio, "storage", None),
            )
        except HTTPException:
            raise
        except (AssistantEditingError, ScopeViolation, KeyError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="canonical artifact persistence is unavailable") from exc

    @router.post("/artifacts", status_code=status.HTTP_201_CREATED)
    async def create_creation_artifact(payload: CreationArtifactCreateRequest, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            require_write(scope)
            service = resolve_service(request)
            store = getattr(service, "prompt_store", None)
            creator = getattr(store, "create_manual_draft", None)
            if not callable(creator):
                raise HTTPException(status_code=503, detail="canonical artifact persistence is not configured")
            refs = tuple(_reference_context_row(item) for item in payload.references)
            await _validate_output_reference_rows(getattr(request.app.state.studio, "run_store", None), scope, refs)
            draft = await call(creator, scope, payload.media, payload.prompt, label=payload.label, negative=payload.negative or "", references=refs, settings=payload.settings, idempotency_key=payload.idempotency_key)
            return await _creation_artifact_payload(service, scope, draft.draft_id, draft=draft, run_store=getattr(request.app.state.studio, "run_store", None), h3_store=getattr(request.app.state.studio, "h3_store", None), storage=getattr(request.app.state.studio, "storage", None))
        except HTTPException:
            raise
        except IdempotencyConflict as exc:
            raise HTTPException(status_code=409, detail="artifact request conflicts with an existing document") from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=403, detail="artifact scope is unavailable") from exc
        except (ProviderUnavailable, LLMError) as exc:
            raise HTTPException(status_code=503, detail="canonical artifact persistence is unavailable") from exc
        except (AssistantEditingError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="artifact could not be created") from exc

    @router.patch("/artifacts/{artifact_id}")
    async def rename_creation_artifact(artifact_id: str, payload: CreationArtifactRenameRequest, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            require_write(scope)
            service = resolve_service(request)
            store = getattr(service, "prompt_store", None)
            if not artifact_id.startswith("pdr_") or not callable(getattr(store, "rename_draft", None)):
                raise HTTPException(status_code=404, detail="artifact is not renameable")
            draft = await call(store.get_draft, scope, artifact_id)
            reject_canvas_draft(draft)
            draft = await call(store.rename_draft, scope, artifact_id, payload.label)
            return await _creation_artifact_payload(service, scope, artifact_id, draft=draft, run_store=getattr(request.app.state.studio, "run_store", None), h3_store=getattr(request.app.state.studio, "h3_store", None), storage=getattr(request.app.state.studio, "storage", None))
        except HTTPException:
            raise
        except ScopeViolation as exc:
            raise HTTPException(status_code=403, detail="artifact scope is unavailable") from exc
        except (AssistantEditingError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="artifact could not be renamed") from exc

    @router.post("/artifacts/{artifact_id}/save", status_code=status.HTTP_200_OK)
    async def save_creation_artifact(artifact_id: str, payload: CreationArtifactSaveRequest, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            require_write(scope)
            service = resolve_service(request)
            store = getattr(service, "prompt_store", None)
            if not artifact_id.startswith("pdr_") or not callable(getattr(store, "edit_draft_if_current", None)):
                raise HTTPException(status_code=404, detail="artifact is not manually editable")
            draft = await call(store.get_draft, scope, artifact_id)
            reject_canvas_draft(draft)
            current = next((item for item in draft.revisions if item.revision_id == draft.current_revision_id), None)
            if current is None:
                raise HTTPException(status_code=409, detail="artifact revision is unavailable")
            media = "video" if draft.input.media == "video" else "image"
            existing_canonical = dict(current.canonical_json or {})
            negative = payload.negative if payload.negative is not None else str(existing_canonical.get("negative") or "")
            references = payload.references
            if references is None:
                references = tuple(_reference_context_row(item, allow_unresolved=True) for item in (current.context_refs or ()))
            else:
                references = tuple(_reference_context_row(item) for item in references)
            await _validate_output_reference_rows(getattr(request.app.state.studio, "run_store", None), scope, references)
            settings = payload.settings if payload.settings is not None else (existing_canonical.get("settings") if isinstance(existing_canonical.get("settings"), Mapping) else {})
            canonical = store._manual_canonical(media, payload.prompt, negative, references=references, settings=settings)
            output = store._manual_output(media, payload.prompt, negative)
            await call(store.edit_draft_if_current, scope, artifact_id, output, expected_revision_id=payload.expected_revision_id, expected_checksum=payload.expected_revision_checksum, idempotency_key=payload.idempotency_key, canonical_json=canonical, context_refs=references)
            if payload.label is not None:
                await call(store.rename_draft, scope, artifact_id, payload.label)
            return await _creation_artifact_payload(service, scope, artifact_id, run_store=getattr(request.app.state.studio, "run_store", None), h3_store=getattr(request.app.state.studio, "h3_store", None), storage=getattr(request.app.state.studio, "storage", None))
        except HTTPException:
            raise
        except IdempotencyConflict as exc:
            raise HTTPException(status_code=409, detail="artifact revision is stale") from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=403, detail="artifact scope is unavailable") from exc
        except (AssistantEditingError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="artifact could not be saved") from exc

    @router.get("/artifacts/{artifact_id}")
    async def get_artifact(artifact_id: str, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            service = resolve_service(request)
            if artifact_id.startswith("cvs_"):
                raise HTTPException(status_code=404, detail="artifact not found")
            if artifact_id.startswith("pdr_"):
                snapshot = await service.get_artifact(scope, artifact_id)
                creation_payload = await _creation_artifact_payload(
                    service,
                    scope,
                    artifact_id,
                    run_store=getattr(request.app.state.studio, "run_store", None),
                    h3_store=getattr(request.app.state.studio, "h3_store", None), storage=getattr(request.app.state.studio, "storage", None),
                    snapshot=snapshot,
                )
                # A pdr detail is consumed by both the Creation and Assistant
                # clients.  Preserve the canonical Assistant envelope and
                # overlay only the Creation projection fields so the shared
                # response remains a superset of both contracts.
                return {**_public(snapshot), **creation_payload}
            # Keep the canonical Assistant DTO unchanged for non-creation
            # artifacts (for example VideoPlan/H3 projections).
            artifact = _public(await service.get_artifact(scope, artifact_id))
            artifact["reference_plan"] = artifact["current_revision"].get("reference_plan", [])
            return artifact
        except (AssistantEditingError, ScopeViolation, KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/sessions", status_code=status.HTTP_201_CREATED)
    async def create_session(payload: AssistantSessionCreateRequest, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        require_write(scope)
        try:
            row = await resolve_service(request).create_session(scope, payload.artifact_id, session_id=payload.session_id, media=payload.media, idempotency_key=payload.idempotency_key)
        except AssistantNotFound as exc:
            raise HTTPException(status_code=404, detail="assistant session not found") from exc
        except (AssistantEditingError, ScopeViolation, KeyError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _public(row)

    @router.get("/sessions/latest")
    async def latest_session(request: Request, artifact_id: str = Query(min_length=1, max_length=160), scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            row = await resolve_service(request).get_latest_session(scope, artifact_id)
            return await get_session(row.session_id, request, 100, scope) if row else None
        except (AssistantEditingError, ScopeViolation, KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="assistant session not found") from exc

    @router.get("/sessions/{session_id}")
    async def get_session(session_id: str, request: Request, limit: int = Query(default=100, ge=1, le=500), scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            service = resolve_service(request)
            row = await service.get_session(scope, session_id)
            if str(getattr(row, "artifact_id", "")).startswith("cvs_"):
                raise HTTPException(status_code=404, detail="assistant session not found")
            turns = await service.list_turns(scope, session_id, limit=limit)
            assistant_selection = None
            # Selection is reconstructed from the immutable proposal provenance,
            # not browser storage.  Consent/budget are deliberately not reused:
            # remote egress remains an explicit per-turn approval.
            for turn in reversed(turns):
                if getattr(turn, "role", None) != "assistant":
                    continue
                try:
                    content = json.loads(getattr(turn, "content", ""))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                proposal_id = content.get("proposal_id") if isinstance(content, Mapping) else None
                if not isinstance(proposal_id, str):
                    continue
                try:
                    proposal = await service.get_proposal(scope, proposal_id)
                except (AssistantEditingError, KeyError, ValueError):
                    continue
                patch = getattr(proposal, "patch", None)
                provider_id = getattr(patch, "provider_id", None)
                model_id = getattr(patch, "model_id", None)
                if isinstance(provider_id, str) and isinstance(model_id, str):
                    assistant_selection = public_assistant_selection(request, provider_id, model_id)
                    break
            return {**_public(row), "turns": _public(turns), "assistant_selection": assistant_selection}
        except (AssistantEditingError, ScopeViolation, KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/proposals", status_code=status.HTTP_201_CREATED)
    async def create_proposal(payload: AssistantProposalCreateRequest, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        require_write(scope)
        try:
            proposal_task = asyncio.create_task(resolve_service(request).propose_edit(
                scope,
                payload.session_id,
                payload.instruction,
                base_revision_id=payload.base_revision_id,
                base_revision_checksum=payload.base_revision_checksum,
                idempotency_key=payload.idempotency_key,
                project_constraints=payload.project_constraints,
                provider_id=payload.provider_id,
                model_id=payload.model_id,
                external_egress_approved=payload.external_egress_approved,
                max_cost_micros=payload.max_cost_micros,
                instruction_profile=payload.instruction_profile,
                material_bindings=payload.material_bindings if "material_bindings" in payload.model_fields_set else None,
                active_reference_modes=payload.active_reference_modes,
                **({"target_prompt_profile_id": payload.target_prompt_profile_id} if payload.target_prompt_profile_id else {}),
            ))
            try:
                while not proposal_task.done():
                    await asyncio.wait({proposal_task}, timeout=0.2)
                    if await request.is_disconnected():
                        raise HTTPException(status_code=499, detail="Assistant request disconnected")
                row = await proposal_task
            finally:
                if not proposal_task.done():
                    proposal_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await proposal_task
        except MaterialBindingConflict as exc:
            raise HTTPException(status_code=409, detail={"code": "material_binding_conflict", "message": str(exc)}) from exc
        except RevisionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=404, detail="assistant resource not found") from exc
        except AssistantNotFound as exc:
            raise HTTPException(status_code=404, detail="assistant resource not found") from exc
        except AssistantProviderUnavailable as exc:
            diagnostic = getattr(exc, "diagnostic", None)
            detail = {
                "code": "provider_unavailable",
                "message": "Assistant provider is unavailable.",
                "retryable": is_diagnostic_retryable(diagnostic) if isinstance(diagnostic, Mapping) else True,
            }
            if isinstance(diagnostic, Mapping):
                detail["diagnostic"] = dict(diagnostic)
            else:
                detail["action"] = "configure_assistant_provider"
            raise HTTPException(
                status_code=503,
                detail=detail,
            ) from exc
        except (AssistantEditingError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _proposal_public(row)

    @router.get("/proposals/{proposal_id}")
    async def get_proposal(proposal_id: str, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        try:
            return _proposal_public(await resolve_service(request).get_proposal(scope, proposal_id))
        except (AssistantEditingError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/proposals/{proposal_id}/apply")
    async def apply_proposal(proposal_id: str, request: Request, payload: AssistantProposalApplyRequest | None = None, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        require_write(scope)
        try:
            body = payload or AssistantProposalApplyRequest()
            row = await resolve_service(request).apply_proposal(scope, proposal_id, expected_base_revision_id=body.expected_base_revision_id, expected_base_revision_checksum=body.expected_base_revision_checksum, idempotency_key=body.idempotency_key)
        except StaleProposal as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=404, detail="assistant resource not found") from exc
        except AssistantNotFound as exc:
            raise HTTPException(status_code=404, detail="assistant resource not found") from exc
        except (AssistantEditingError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _proposal_public(row)

    @router.post("/proposals/{proposal_id}/discard")
    async def discard_proposal(proposal_id: str, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        require_write(scope)
        try:
            return _public(await resolve_service(request).discard_proposal(scope, proposal_id))
        except AssistantNotFound as exc:
            raise HTTPException(status_code=404, detail="assistant resource not found") from exc
        except (AssistantEditingError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/artifacts/{artifact_id}/start-over", status_code=status.HTTP_201_CREATED)
    async def start_over(artifact_id: str, payload: AssistantStartOverRequest, request: Request, scope: ScopeContext = Depends(scope_dependency)) -> Any:
        require_write(scope)
        try:
            refs = None if payload.references is None else tuple(GenerationReferencePin.model_validate(item) for item in payload.references)
            row = await resolve_service(request).start_over(scope, artifact_id, expected_revision_id=payload.expected_revision_id, expected_revision_checksum=payload.expected_revision_checksum, prompt=payload.canonical_prompt, references=refs, settings=payload.settings, idempotency_key=payload.idempotency_key)
            return _public(row)
        except RevisionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=404, detail="assistant resource not found") from exc
        except AssistantNotFound as exc:
            raise HTTPException(status_code=404, detail="assistant resource not found") from exc
        except (AssistantEditingError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return router


__all__ = [
    "CreationArtifactCreateRequest",
    "CreationArtifactRenameRequest",
    "CreationArtifactSaveRequest",
    "AssistantProposalApplyRequest",
    "AssistantProposalCreateRequest",
    "AssistantSessionCreateRequest",
    "AssistantStartOverRequest",
    "create_assistant_editing_router",
]
