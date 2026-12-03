from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from generation_studio.domain import AssetMetadata, AssetState, IdempotencyConflict, ScopeContext, ScopeViolation
from generation_studio.image_transform import (
    ImageTransformCapability,
    ImageTransformPreview,
    ImageTransformSourceSnapshot,
    ImageTransformSpec,
    image_transform_preview_warnings,
    prepare_image_transform_request,
)


class ImageTransformPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_asset_id: str = Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")
    spec: ImageTransformSpec = Field(default_factory=ImageTransformSpec)


class ImageTransformSubmitRequest(ImageTransformPreviewRequest):
    idempotency_key: str = Field(
        min_length=8,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$",
    )


class ImageTransformSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(pattern=r"^run_[A-Za-z0-9_-]{8,160}$")
    status: str = Field(pattern=r"^(draft|queued|claimed|running|output_pending|succeeded|failed|cancelled|quarantined)$")
    request_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_asset_id: str = Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")
    spec_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


def _scope_from_context(context: Any) -> ScopeContext:
    value = getattr(context, "scope", context)
    if isinstance(value, ScopeContext):
        return value
    try:
        return ScopeContext.model_validate(value)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="authentication required") from exc


async def _resolve_source(run_store: Any, scope: ScopeContext, asset_id: str) -> AssetMetadata:
    if scope.project_id is None:
        raise HTTPException(status_code=409, detail="project scope is required")
    resolver = getattr(run_store, "resolve_asset_metadata", None)
    if not callable(resolver):
        raise HTTPException(status_code=503, detail="image transform asset resolver is unavailable")
    try:
        value = resolver(scope, asset_id)
        if inspect.isawaitable(value):
            value = await value
        metadata = value if isinstance(value, AssetMetadata) else AssetMetadata.model_validate(value)
    except ScopeViolation as exc:
        raise HTTPException(status_code=404, detail="image transform source not found") from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="image transform source metadata is invalid") from exc

    if metadata.state != AssetState.READY:
        raise HTTPException(status_code=409, detail="image transform source is not ready")
    if metadata.workspace_id != scope.workspace_id or metadata.project_id != scope.project_id:
        raise HTTPException(status_code=404, detail="image transform source not found")
    if metadata.asset_id != asset_id:
        raise HTTPException(status_code=409, detail="image transform source identity changed")
    return metadata


def create_image_transform_router(
    *,
    auth_context_dependency: Callable[..., Awaitable[Any]],
    run_store: Any,
) -> APIRouter:
    router = APIRouter(
        prefix="/api/v1/image-transforms",
        tags=["image-transform"],
    )
    capability = ImageTransformCapability()

    async def current_scope(
        auth_context: Any = Depends(auth_context_dependency),
    ) -> ScopeContext:
        return _scope_from_context(auth_context)

    @router.get("/capability", response_model=ImageTransformCapability)
    async def get_capability(
        _scope: ScopeContext = Depends(current_scope),
    ) -> ImageTransformCapability:
        return capability

    async def prepare(
        payload: ImageTransformPreviewRequest,
        scope: ScopeContext,
    ):
        metadata = await _resolve_source(
            run_store,
            scope,
            payload.source_asset_id,
        )
        public_metadata: Mapping[str, Any] = metadata.metadata
        label = metadata.label
        if label is None:
            candidate = public_metadata.get("label")
            label = candidate if isinstance(candidate, str) else None
        try:
            source = ImageTransformSourceSnapshot(
                asset_id=metadata.asset_id,
                checksum=metadata.checksum,
                mime_type=metadata.mime_type,
                width=metadata.width,
                height=metadata.height,
                label=label,
            )
            return prepare_image_transform_request(source, payload.spec)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/preview", response_model=ImageTransformPreview)
    async def preview(
        payload: ImageTransformPreviewRequest,
        scope: ScopeContext = Depends(current_scope),
    ) -> ImageTransformPreview:
        prepared = await prepare(payload, scope)
        return ImageTransformPreview(
            capability=capability,
            request=prepared,
            warnings=image_transform_preview_warnings(prepared),
        )

    @router.post(
        "",
        response_model=ImageTransformSubmission,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def submit(
        payload: ImageTransformSubmitRequest,
        scope: ScopeContext = Depends(current_scope),
    ) -> ImageTransformSubmission:
        prepared = await prepare(payload, scope)
        try:
            created = await run_store.create_run(
                scope,
                prepared.model_dump(mode="json"),
                idempotency_key=payload.idempotency_key,
            )
        except IdempotencyConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=403, detail="image transform submit is not permitted") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        run = getattr(created, "run", created)
        run_status = getattr(getattr(run, "status", None), "value", getattr(run, "status", None))
        return ImageTransformSubmission(
            run_id=run.run_id,
            status=str(run_status),
            request_digest=run.request_digest,
            source_asset_id=prepared.source.asset_id,
            spec_digest=prepared.spec_digest,
        )

    return router


__all__ = [
    "ImageTransformPreviewRequest",
    "ImageTransformSubmission",
    "ImageTransformSubmitRequest",
    "create_image_transform_router",
]
