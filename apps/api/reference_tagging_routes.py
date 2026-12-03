"""Optional reference-image tag analysis routes."""

from __future__ import annotations

import hashlib
import hmac
import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from generation_studio.core import asset_tags_revision
from generation_studio.domain import ScopeContext, ScopeViolation
from generation_studio.reference_tagging import (
    DEFAULT_THRESHOLD,
    MAX_IMAGE_BYTES,
    MODEL_LICENSE_ID,
    ReferenceImageTaggerService,
    ReferenceTaggerError,
)
from generation_studio.wd_tagger import WD_DEFAULT_THRESHOLD, WD_ID, WdCanaryService
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

AssetId = Annotated[str, Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")]


class ReferenceTagAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)
    include_group_labels: bool = True
    license_acknowledged: bool = False
    model_id: Literal["cl-tagger-v2-v2_01a", "wd-eva02-tagger-2026-canary"] | None = None


class AssetTagsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    tags: list[str] = Field(max_length=2000)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, tags: list[str]) -> list[str]:
        if any(not tag.strip() or len(tag) > 200 or any(ord(c) < 32 for c in tag) for tag in tags):
            raise ValueError("invalid tag")
        if len(set(tags)) != len(tags):
            raise ValueError("duplicate tags")
        return tags


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        result = model_dump(mode="json")
        return dict(result) if isinstance(result, Mapping) else {}
    fields = (
        "asset_id",
        "workspace_id",
        "project_id",
        "checksum",
        "mime_type",
        "byte_size",
        "storage_key",
        "state",
        "kind",
    )
    return {name: getattr(value, name) for name in fields if hasattr(value, name)}


async def _await_if_needed(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def create_reference_tagging_router(
    state_dependency: Callable[..., Any],
    scope_dependency: Callable[..., Any],
) -> APIRouter:
    router = APIRouter(tags=["reference-image-tagging"])

    def _service(app_state: Any) -> ReferenceImageTaggerService:
        service = getattr(app_state, "reference_tagger_service", None)
        if service is None:
            raise HTTPException(status_code=503, detail={"code": "reference_tagger_unavailable"})
        return service

    def _selected_service(app_state: Any, model_id: str | None) -> Any:
        if model_id is None:
            return _service(app_state)
        if model_id == WD_ID:
            service = getattr(app_state, "wd_tagger_service", None)
            if service is None:
                service = WdCanaryService(Path(__file__).resolve().parents[2])
                app_state.wd_tagger_service = service
            return service
        from generation_studio.reference_tagging import TAGGER_ID

        if model_id == TAGGER_ID:
            return _service(app_state)
        raise HTTPException(status_code=422, detail={"code": "unknown_tagger_model"})

    @router.get("/api/v1/reference-image-tagging/capabilities")
    async def capabilities(
        model_id: str | None = None,
        current_scope: ScopeContext = Depends(scope_dependency),  # noqa: B008
        app_state: Any = Depends(state_dependency),  # noqa: B008
    ) -> dict[str, Any]:
        if current_scope.project_id is None:
            raise HTTPException(status_code=404, detail="project scope unavailable")
        capability = _selected_service(app_state, model_id).capabilities()
        if getattr(app_state, "app_entrypoint", "public") == "public":
            capability = {
                **capability,
                "available": False,
                "unavailableReason": "personal_local_entry_required",
            }
        return capability

    @router.get("/api/v1/assets/{asset_id}/tags")
    async def get_asset_tags(
        asset_id: AssetId,
        current_scope: ScopeContext = Depends(scope_dependency),  # noqa: B008
        app_state: Any = Depends(state_dependency),  # noqa: B008
    ) -> dict[str, Any]:
        if current_scope.project_id is None:
            raise HTTPException(status_code=404, detail="project scope unavailable")
        getter = getattr(getattr(app_state, "core_store", None), "get_asset", None)
        if not callable(getter):
            raise HTTPException(status_code=503, detail={"code": "asset_registry_unavailable"})
        asset = _as_mapping(await _await_if_needed(getter(current_scope, asset_id)))
        if (
            not asset
            or asset.get("asset_id") != asset_id
            or asset.get("workspace_id") != current_scope.workspace_id
            or asset.get("project_id") != current_scope.project_id
        ):
            raise HTTPException(status_code=404, detail="asset not found")
        metadata = asset.get("metadata") or {}
        tags = metadata.get("tags", [])
        return {
            "assetId": asset_id,
            "checksum": asset.get("checksum"),
            "tags": tags,
            "revision": asset_tags_revision(tags),
        }

    @router.put("/api/v1/assets/{asset_id}/tags")
    async def save_asset_tags(
        asset_id: AssetId,
        payload: AssetTagsRequest,
        current_scope: ScopeContext = Depends(scope_dependency),  # noqa: B008
        app_state: Any = Depends(state_dependency),  # noqa: B008
    ) -> dict[str, Any]:
        if not current_scope.can_write() or current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project write scope required")
        update = getattr(getattr(app_state, "core_store", None), "update_asset_tags", None)
        if not callable(update):
            raise HTTPException(status_code=503, detail={"code": "asset_registry_unavailable"})
        try:
            asset = await _await_if_needed(
                update(
                    current_scope,
                    asset_id,
                    payload.expected_checksum,
                    payload.tags,
                    payload.expected_revision,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail={"code": "asset_tags_conflict"}) from exc
        if asset is None:
            raise HTTPException(status_code=404, detail="asset not found")
        return {
            "assetId": asset_id,
            "checksum": payload.expected_checksum,
            "tags": payload.tags,
            "revision": asset_tags_revision(payload.tags),
        }

    @router.post("/api/v1/assets/{asset_id}/tag-analysis")
    async def analyze_asset_tags(
        asset_id: AssetId,
        payload: ReferenceTagAnalysisRequest,
        current_scope: ScopeContext = Depends(scope_dependency),  # noqa: B008
        app_state: Any = Depends(state_dependency),  # noqa: B008
    ) -> dict[str, Any]:
        if getattr(app_state, "app_entrypoint", "public") == "public":
            raise HTTPException(
                status_code=403,
                detail={"code": "personal_local_entry_required"},
            )
        if payload.model_id != WD_ID and not payload.license_acknowledged:
            raise HTTPException(
                status_code=428,
                detail={
                    "code": "model_license_acknowledgement_required",
                    "license_id": MODEL_LICENSE_ID,
                },
            )
        if current_scope.project_id is None:
            raise HTTPException(status_code=404, detail="project scope unavailable")
        service = _selected_service(app_state, payload.model_id)
        capability = service.capabilities()
        if not capability.get("available"):
            raise HTTPException(
                status_code=503,
                detail={
                    "code": capability.get("unavailableReason") or "reference_tagger_unavailable"
                },
            )

        core_store = getattr(app_state, "core_store", None)
        getter = getattr(core_store, "get_asset", None)
        if not callable(getter):
            raise HTTPException(status_code=503, detail={"code": "asset_registry_unavailable"})
        try:
            asset = _as_mapping(await _await_if_needed(getter(current_scope, asset_id)))
        except HTTPException as exc:
            if exc.status_code == 503:
                raise
            raise HTTPException(status_code=404, detail="asset not found") from exc
        except (KeyError, ScopeViolation) as exc:
            raise HTTPException(status_code=404, detail="asset not found") from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "asset_registry_unavailable"},
            ) from exc
        if (
            not asset
            or asset.get("asset_id", asset.get("id")) != asset_id
            or asset.get("workspace_id") != current_scope.workspace_id
            or asset.get("project_id") != current_scope.project_id
        ):
            raise HTTPException(status_code=404, detail="asset not found")
        state = asset.get("state", "ready")
        state_value = getattr(state, "value", state)
        if str(state_value).casefold() != "ready":
            raise HTTPException(status_code=409, detail={"code": "asset_not_ready"})
        mime_type = str(asset.get("mime_type") or "").casefold()
        if mime_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise HTTPException(status_code=415, detail={"code": "unsupported_asset_mime_type"})
        checksum = asset.get("checksum")
        storage_key = asset.get("storage_key")
        byte_size = asset.get("byte_size")
        if not isinstance(checksum, str) or not hmac.compare_digest(
            checksum.casefold(), payload.expected_checksum
        ):
            raise HTTPException(status_code=409, detail={"code": "asset_checksum_mismatch"})
        if (
            not isinstance(storage_key, str)
            or isinstance(byte_size, bool)
            or not isinstance(byte_size, int)
            or byte_size < 1
        ):
            raise HTTPException(status_code=404, detail={"code": "asset_content_unavailable"})
        if byte_size > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail={"code": "image_too_large"})

        storage = getattr(app_state, "storage", None)
        verify = getattr(storage, "verify", None)
        open_asset = getattr(storage, "open", None)
        if not callable(verify) or not callable(open_asset):
            raise HTTPException(status_code=503, detail={"code": "asset_content_unavailable"})
        try:
            if not verify(storage_key, checksum):
                raise HTTPException(status_code=409, detail={"code": "asset_checksum_mismatch"})
            handle = open_asset(storage_key)
            try:
                image_bytes = handle.read(MAX_IMAGE_BYTES + 1)
            finally:
                handle.close()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=404, detail={"code": "asset_content_unavailable"}
            ) from exc
        if len(image_bytes) != byte_size or len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=409, detail={"code": "asset_content_size_mismatch"})
        observed_checksum = hashlib.sha256(image_bytes).hexdigest()
        if not hmac.compare_digest(observed_checksum, checksum.casefold()):
            raise HTTPException(status_code=409, detail={"code": "asset_checksum_mismatch"})

        threshold = (
            WD_DEFAULT_THRESHOLD
            if payload.model_id == WD_ID and "threshold" not in payload.model_fields_set
            else payload.threshold
        )
        try:
            async_analyze = getattr(service, "analyze_image_bytes_async", None)
            if callable(async_analyze):
                analysis = await _await_if_needed(
                    async_analyze(
                        image_bytes,
                        threshold=threshold,
                        include_group_labels=payload.include_group_labels,
                    )
                )
            else:
                analysis = await run_in_threadpool(
                    service.analyze_image_bytes,
                    image_bytes,
                    threshold=threshold,
                    include_group_labels=payload.include_group_labels,
                )
        except ReferenceTaggerError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}
            ) from exc
        return {
            "schemaVersion": "1.0",
            "source": {"assetId": asset_id, "checksum": checksum.casefold()},
            **analysis,
        }

    return router


__all__ = ["ReferenceTagAnalysisRequest", "create_reference_tagging_router"]
