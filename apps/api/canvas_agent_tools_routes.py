"""Project-scoped Canvas Agent image-context tool routing."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from generation_studio.canvas_agent_tools import (
    CanvasAgentImageContextRequest,
    CanvasAgentImageToolExecutor,
    select_image_context_families,
)
from generation_studio.domain import ScopeContext
from generation_studio.moss_caption import (
    MOSS_CAPTION_RUNTIME_PROFILE_ID,
    MossCaptionCreateInput,
    MossCaptionError,
)
from generation_studio.wd_tagger import WD_ID, WdCanaryService

_SAFE_REASON = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_CAPABILITY_UNAVAILABLE = frozenset(
    {
        "no_verified_image_caption_profile",
        "caption_worker_project_unconfigured",
        "caption_worker_project_unavailable",
    }
)


def _safe_reason(value: Any, default: str) -> str:
    return value if isinstance(value, str) and _SAFE_REASON.fullmatch(value) else default


def _scoped_tool_idempotency_key(
    scope: ScopeContext, public_key: str, engine: str = "auto"
) -> str:
    namespace = json.dumps(
        ([scope.workspace_id, scope.project_id, scope.principal_id, public_key]
         + ([] if engine == "auto" else [engine])),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"canvas-agent-image-context-{hashlib.sha256(namespace).hexdigest()}"


def _job_source_matches(job: Any, request: CanvasAgentImageContextRequest) -> bool:
    items = getattr(job, "items", None)
    if not isinstance(items, (tuple, list)) or len(items) != 1:
        return False
    item = items[0]
    return all(
        getattr(item, field, None) == expected
        for field, expected in (
            ("source_type", request.source_type),
            ("source_id", request.source_id),
            ("checksum", request.checksum),
        )
    )


def create_canvas_agent_tools_router(
    state_dependency: Any,
    scope_dependency: Any,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/canvas/agent/tools", tags=["canvas-agent-tools"])

    @router.post("/image-context")
    async def create_image_context(
        payload: CanvasAgentImageContextRequest,
        current_scope: ScopeContext = Depends(scope_dependency),  # noqa: B008
        state: Any = Depends(state_dependency),  # noqa: B008
    ) -> dict[str, Any]:
        # Authorization happens before instruction parsing, capability lookup,
        # adapter calls, or any queued work.
        if current_scope.project_id is None or not current_scope.can_write():
            raise HTTPException(status_code=403, detail="project write scope required")

        families = select_image_context_families(payload.user_instruction)
        if not families:
            return {
                "requested_families": [],
                "vision": {"status": "not_requested"},
                "tagger": {"status": "not_requested"},
            }

        scoped_idempotency_key = _scoped_tool_idempotency_key(
            current_scope, payload.idempotency_key, payload.image_context_engine
        )
        response: dict[str, Any] = {
            "requested_families": list(families),
            "vision": {"status": "not_requested"},
            "tagger": {"status": "not_requested"},
        }

        if payload.image_context_engine in ("auto", "tagger"):
            if getattr(state, "app_entrypoint", "public") == "public":
                response["tagger"] = {"status": "unauthorized", "reason": "personal_local_entry_required"}
            elif payload.tagger_model_id != WD_ID and not payload.tagger_license_acknowledged:
                response["tagger"] = {
                    "status": "unauthorized",
                    "reason": "model_license_acknowledgement_required",
                }
            else:
                run_store = getattr(getattr(state, "moss_caption_service", None), "run_store", None)
                if run_store is None:
                    run_store = getattr(state, "run_store", None)
                try:
                    tagger_service = getattr(state, "reference_tagger_service", None)
                    if payload.tagger_model_id == WD_ID:
                        tagger_service = getattr(state, "wd_tagger_service", None)
                        if tagger_service is None:
                            tagger_service = WdCanaryService(Path(__file__).resolve().parents[2])
                            state.wd_tagger_service = tagger_service
                    executor = CanvasAgentImageToolExecutor(
                        run_store=run_store,
                        storage=getattr(state, "storage", None),
                        moss_caption_service=getattr(state, "moss_caption_service", None),
                        reference_tagger_service=tagger_service,
                    )
                    tool_request = SimpleNamespace(
                        request=payload.user_instruction,
                        canvas_tools_enabled=True,
                        canvas_tool_sources=(payload.source_pin(),),
                        canvas_tagger_license_acknowledged=True,
                    )
                    response["tagger"] = await executor(
                        current_scope,
                        tool_request,
                        "tag_reference_image",
                        {"source_ordinal": 1, "families": list(families)},
                    )
                except Exception:
                    response["tagger"] = {"status": "unavailable", "reason": "reference_tagger_unavailable"}

        if payload.image_context_engine in ("auto", "vision"):
            service = getattr(state, "moss_caption_service", None)
            if service is None:
                response["vision"] = {"status": "unavailable", "reason": "moss_caption_service_unavailable"}
            else:
                try:
                    capability = service.capabilities(current_scope)
                except MossCaptionError as exc:
                    response["vision"] = {
                        "status": "unavailable",
                        "reason": _safe_reason(exc.code, "moss_caption_unavailable"),
                    }
                else:
                    enabled = bool(getattr(capability, "enabled", False))
                    profiles = getattr(capability, "profiles", ())
                    has_existing_profile = any(
                        isinstance(profile, dict)
                        and profile.get("profile_id") == MOSS_CAPTION_RUNTIME_PROFILE_ID
                        for profile in profiles
                    )
                    if not enabled or not has_existing_profile:
                        response["vision"] = {
                            "status": "unavailable",
                            "reason": _safe_reason(
                                getattr(capability, "reason", None),
                                "no_verified_image_caption_profile",
                            ),
                        }
                    else:
                        try:
                            job = await service.create_job(
                                current_scope,
                                MossCaptionCreateInput(
                                    profile_id=MOSS_CAPTION_RUNTIME_PROFILE_ID,
                                    idempotency_key=scoped_idempotency_key,
                                    sources=(payload.source_pin(),),
                                ),
                            )
                        except MossCaptionError as exc:
                            if exc.code in _CAPABILITY_UNAVAILABLE:
                                response["vision"] = {
                                    "status": "unavailable",
                                    "reason": _safe_reason(exc.code, "moss_caption_unavailable"),
                                }
                            else:
                                raise HTTPException(status_code=exc.status_code, detail=exc.code) from exc
                        else:
                            if not _job_source_matches(job, payload):
                                raise HTTPException(status_code=409, detail="moss_caption_source_pin_mismatch")
                            job_id = getattr(job, "job_id", None)
                            if not isinstance(job_id, str) or not job_id:
                                raise HTTPException(status_code=503, detail="moss_caption_job_unavailable")
                            response["vision"] = {"status": "queued", "job_id": job_id}

        return response

    return router


__all__ = ["create_canvas_agent_tools_router"]
