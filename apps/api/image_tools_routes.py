"""Authenticated Image Tools HTTP boundary."""

from __future__ import annotations

from typing import Any, Literal
import asyncio
import hashlib

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from generation_studio.auto_censor import AutoCensorError, detect_mask, engine_status
from generation_studio.domain import RunStatus, ScopeContext, body_digest
from generation_studio.storage import CasStorage, StorageError
from generation_studio.image_tool_runtime import image_tool_capabilities, resolve_profile
from generation_studio.image_tools import (
    prepare_focus_inpaint,
    IMAGE_TOOL_MAX_MASK_BYTES,
    IMAGE_TOOL_MAX_SOURCE_BYTES,
    IMAGE_TOOL_OPERATIONS,
    ImageToolSnapshot,
    inspect_image_metadata,
    normalize_mask_bytes,
    render_image_tool_preview,
)


class ImageToolRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_type: Literal["asset", "output_version"]
    source_id: str = Field(min_length=10, max_length=176)
    operation: Literal[
        "mosaic", "blur", "blackout", "restore_parent", "crop", "rotate", "flip", "resize",
        "background_remove", "adjust", "auto_color", "denoise", "deblur", "jpeg_artifact",
        "upscale", "convert", "metadata_strip", "watermark_text", "watermark_image",
        "focus_composite",
        "semantic_mask", "sdpose_extract",
    ]
    parameters: dict[str, Any] = Field(default_factory=dict)
    source_checksum: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    mask_asset_id: str | None = Field(default=None, min_length=10, max_length=176)
    overlay_asset_id: str | None = Field(default=None, min_length=10, max_length=176)
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def idempotency_safe(cls, value: str) -> str:
        if not all(ch.isalnum() or ch in "._:-" for ch in value):
            raise ValueError("invalid idempotency key")
        return value



class ImageToolPreviewRequest(BaseModel):
    """Ephemeral preview: same semantics as a Run, but nothing is persisted."""

    model_config = ConfigDict(extra="forbid")
    source_type: Literal["asset", "output_version"]
    source_id: str = Field(min_length=10, max_length=176)
    operation: Literal[
        "mosaic", "blur", "blackout", "crop", "rotate", "flip", "resize",
        "background_remove", "adjust", "auto_color", "denoise", "deblur", "jpeg_artifact",
        "upscale", "convert", "metadata_strip", "watermark_text", "watermark_image",
    ]
    parameters: dict[str, Any] = Field(default_factory=dict)
    mask_asset_id: str | None = Field(default=None, min_length=10, max_length=176)
    overlay_asset_id: str | None = Field(default=None, min_length=10, max_length=176)
    max_edge: int = Field(default=1024, ge=128, le=2048)


class FocusInpaintPrepareRequest(BaseModel):
    """Crop + enlarge the masked region into new input Assets (source unchanged)."""

    model_config = ConfigDict(extra="forbid")
    source_type: Literal["asset", "output_version"]
    source_id: str = Field(min_length=10, max_length=176)
    mask_asset_id: str = Field(min_length=10, max_length=176)
    context_margin: float = Field(default=0.25, ge=0, le=2)
    target_megapixels: float = Field(default=1.0, ge=0.25, le=4.0)
    mask_expand: int = Field(default=8, ge=0, le=256)
    scale_factor: float | None = Field(default=None, strict=True, ge=0.25, le=8, allow_inf_nan=False, description="Multiplier for the expanded original-pixel crop; takes precedence over target_megapixels.")


class ImageToolBatchSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_type: Literal["asset", "output_version"]
    source_id: str = Field(min_length=10, max_length=176)


class ImageToolBatchCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[ImageToolBatchSource] = Field(min_length=1, max_length=500)
    operation: Literal[
        "crop", "rotate", "flip", "resize", "background_remove", "adjust", "auto_color",
        "denoise", "deblur", "jpeg_artifact", "upscale", "convert", "metadata_strip",
        "watermark_text", "watermark_image",
    ]
    parameters: dict[str, Any] = Field(default_factory=dict)
    overlay_asset_id: str | None = Field(default=None, min_length=10, max_length=176)
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def batch_idempotency_safe(cls, value: str) -> str:
        if not all(ch.isalnum() or ch in "._:-" for ch in value):
            raise ValueError("invalid idempotency key")
        return value

class ImageToolBatchPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[dict[str, str]] = Field(min_length=1, max_length=500)
    operation: str


class AutoCensorDetectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_type: Literal["asset", "output_version"]
    source_id: str = Field(min_length=10, max_length=176)
    preset_id: str = Field(default="default", min_length=1, max_length=64)


_PROFILE_OPERATIONS = frozenset({"background_remove", "upscale", "denoise", "deblur", "jpeg_artifact"})
_DEFAULT_PROFILES = {
    "background_remove": "solid_color",
    "upscale": "local_lanczos",
    "denoise": "local_median",
    "deblur": "local_unsharp",
    "jpeg_artifact": "local_jpeg_cleanup",
}
# Previews run synchronously inside the API process, so they are limited to
# deterministic builtin work on bounded images. AI/external profiles are never
# executed by a preview; compare their completed OutputVersion instead.
IMAGE_TOOL_PREVIEW_MAX_PIXELS = 16_000_000
_TERMINAL_STATUSES = {RunStatus.SUCCEEDED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value, RunStatus.QUARANTINED.value}


def _batch_id(scope: ScopeContext, idempotency_key: str) -> str:
    digest = hashlib.sha256(
        f"{scope.principal_id}:{scope.workspace_id}:{scope.project_id}:{idempotency_key}".encode("utf-8")
    ).hexdigest()[:32]
    return f"itb_{digest}"


def _validate_profile(operation: str, parameters: dict[str, Any]) -> None:
    if operation not in _PROFILE_OPERATIONS:
        return
    profile_id = parameters.get("profile_id", _DEFAULT_PROFILES[operation])
    if not isinstance(profile_id, str):
        raise HTTPException(status_code=422, detail="image tool profile is invalid")
    profile = resolve_profile(operation, profile_id)
    if profile is None:
        raise HTTPException(status_code=422, detail="image tool profile is unknown")
    if not profile.available:
        raise HTTPException(status_code=409, detail="image tool profile is not available on this runtime")


async def _prepare_snapshot(
    state: Any,
    scope: ScopeContext,
    *,
    source_type: str,
    source_id: str,
    operation: str,
    parameters: dict[str, Any],
    mask_asset_id: str | None = None,
    overlay_asset_id: str | None = None,
) -> ImageToolSnapshot:
    _validate_profile(operation, parameters)
    source = await _resolve_source(state, scope, source_type, source_id)
    source.pop("mime_type", None)
    values: dict[str, Any] = {**source, "operation": operation, "parameters": parameters}
    if mask_asset_id is not None:
        mask_metadata = await state.run_store.resolve_asset_metadata(scope, mask_asset_id)
        values.update({"mask_asset_id": mask_metadata.asset_id, "mask_checksum": mask_metadata.checksum})
    if overlay_asset_id is not None:
        overlay = await state.run_store.resolve_asset_metadata(scope, overlay_asset_id)
        values.update({"overlay_asset_id": overlay.asset_id, "overlay_checksum": overlay.checksum})
    if operation == "restore_parent":
        if source_type != "output_version":
            raise HTTPException(status_code=422, detail="restore_parent requires an output source")
        resolver = getattr(state.run_store, "resolve_output_version_parent", None)
        if not callable(resolver):
            raise HTTPException(status_code=503, detail="parent lineage resolver is unavailable")
        parent = await resolver(scope, source_id)
        if parent is None:
            raise HTTPException(status_code=409, detail="source output has no parent output")
        values.update({
            "parent_asset_id": parent["asset_id"],
            "parent_checksum": parent["checksum"],
            "parent_output_version_id": parent["output_version_id"],
            "parent_output_id": parent["output_id"],
        })
    return ImageToolSnapshot.model_validate(values)


def _snapshot_inputs(snapshot: ImageToolSnapshot) -> list[str]:
    return [
        value
        for value in (
            snapshot.source_asset_id,
            snapshot.mask_asset_id,
            snapshot.parent_asset_id,
            snapshot.overlay_asset_id,
        )
        if value is not None
    ]


async def _batch_runs(state: Any, scope: ScopeContext, batch_id: str) -> list[Any]:
    resolver = getattr(state.run_store, "list_runs_for_image_tool_batch", None)
    if not callable(resolver):
        raise HTTPException(status_code=503, detail="image tool batch lookup is unavailable")
    return await resolver(scope, batch_id)


def _batch_payload(batch_id: str, runs: list[Any]) -> dict[str, Any]:
    items = []
    counts = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0, "cancelled": 0, "quarantined": 0}
    for run in runs:
        status_value = getattr(getattr(run, "status", None), "value", getattr(run, "status", "queued"))
        if status_value in counts:
            counts[status_value] += 1
        elif status_value in {"claimed", "output_pending"}:
            counts["running"] += 1
        request_json = run.request_json if isinstance(run.request_json, dict) else {}
        snapshot = request_json.get("image_tool") if isinstance(request_json.get("image_tool"), dict) else {}
        items.append({
            "index": request_json.get("image_tool_batch_index"),
            "run_id": run.run_id,
            "status": status_value,
            "source_type": snapshot.get("source_type"),
            "source_id": snapshot.get("source_id"),
            "operation": snapshot.get("operation"),
            "output_version_id": getattr(run, "output_version_id", None),
            "output_asset_ids": list(getattr(run, "output_asset_ids", ()) or ()),
        })
    terminal = len(runs) > 0 and all(item["status"] in _TERMINAL_STATUSES for item in items)
    return {
        "batch_id": batch_id,
        "status": "completed" if terminal else "running" if any(item["status"] not in {"queued", "draft"} for item in items) else "queued",
        "total": len(runs),
        "counts": counts,
        "items": items,
    }

async def _bounded_request_body(request: Request, max_bytes: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(status_code=413, detail="request body exceeds the image tool limit")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid Content-Length") from exc
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="request body exceeds the image tool limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_cas_bounded(storage: CasStorage, metadata: Any, max_bytes: int) -> bytes:
    byte_size = getattr(metadata, "byte_size", None)
    if isinstance(byte_size, int) and byte_size > max_bytes:
        raise HTTPException(status_code=413, detail="image exceeds the image tool byte limit")
    with storage.open(metadata.storage_key) as handle:
        content = handle.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="image exceeds the image tool byte limit")
    return content

def _run_payload(value: Any) -> dict[str, Any]:
    run = value.run if hasattr(value, "run") else value
    status_value = getattr(getattr(run, "status", None), "value", getattr(run, "status", None))
    return {
        "run_id": run.run_id,
        "status": str(status_value or "queued"),
        "purpose": "image_tool",
        "output_kind": "image",
    }


async def _resolve_source(state: Any, scope: ScopeContext, source_type: str, source_id: str) -> dict[str, Any]:
    if source_type == "asset":
        metadata = await state.run_store.resolve_asset_metadata(scope, source_id)
        return {
            "source_type": "asset",
            "source_id": metadata.asset_id,
            "source_asset_id": metadata.asset_id,
            "source_checksum": metadata.checksum,
            "mime_type": metadata.mime_type,
        }
    resolved = await state.run_store.resolve_output_version_reference(
        scope, source_id, expected_media="image"
    )
    return {
        "source_type": "output_version",
        "source_id": resolved["output_version_id"],
        "source_asset_id": resolved["asset_id"],
        "source_checksum": resolved["checksum"],
        "source_output_version_id": resolved["output_version_id"],
        "source_output_id": resolved["output_id"],
        "mime_type": resolved["mime_type"],
    }


def create_image_tools_router(state_dependency: Any, scope_dependency: Any) -> APIRouter:
    router = APIRouter(prefix="/api/v1/image-tools", tags=["image-tools"])

    @router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
    async def create_image_tool_run(
        payload: ImageToolRunRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if current_scope.project_id is None or not current_scope.can_write():
            raise HTTPException(status_code=403, detail="project write scope required")
        if payload.operation == "sdpose_extract" and (
            payload.parameters or payload.mask_asset_id or payload.overlay_asset_id
        ):
            raise HTTPException(status_code=422, detail="SDPose骨格抽出には元画像だけを指定してください")
        snapshot = await _prepare_snapshot(
            state,
            current_scope,
            source_type=payload.source_type,
            source_id=payload.source_id,
            operation=payload.operation,
            parameters=payload.parameters,
            mask_asset_id=payload.mask_asset_id,
            overlay_asset_id=payload.overlay_asset_id,
        )
        if payload.operation == "semantic_mask":
            if payload.source_checksum != snapshot.source_checksum:
                raise HTTPException(status_code=409, detail="領域認識の元画像checksumが現在の選択と異なります")
            from generation_studio.body_repair import SAM31_CHECKPOINT, _enum_values
            capabilities = await state.adapter.capabilities()
            if not capabilities.available or "SAM3_Detect" not in capabilities.node_classes or SAM31_CHECKPOINT not in _enum_values(capabilities, "CheckpointLoaderSimple", "ckpt_name"):
                raise HTTPException(status_code=409, detail="配置済みSAM3.1領域認識を利用できません。手動マスクで補助してください。")
        if payload.operation == "sdpose_extract":
            from generation_studio.anima_role_ref_kv import inspect_sdpose

            if payload.source_checksum != snapshot.source_checksum:
                raise HTTPException(status_code=409, detail="ポーズ画像のchecksumが現在の選択と異なります")
            readiness = inspect_sdpose(await state.adapter.capabilities())
            if not readiness.ready:
                raise HTTPException(status_code=409, detail=readiness.message)
        inputs = _snapshot_inputs(snapshot)
        result = await state.run_store.create_run(
            current_scope,
            {
                "purpose": "image_tool",
                "executor_kind": "local_image_tool",
                "output_kind": "image",
                "input_asset_ids": inputs,
                "image_tool": snapshot.model_dump(mode="json", exclude_none=True),
            },
            idempotency_key=payload.idempotency_key,
            enqueue=True,
        )
        return _run_payload(result)


    @router.get("/capabilities")
    async def capabilities(
        current_scope: ScopeContext = Depends(scope_dependency),
    ) -> dict[str, Any]:
        if current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project scope required")
        return image_tool_capabilities()

    @router.post("/batches", status_code=status.HTTP_202_ACCEPTED)
    async def create_batch(
        payload: ImageToolBatchCreateRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if current_scope.project_id is None or not current_scope.can_write():
            raise HTTPException(status_code=403, detail="project write scope required")
        batch_id = _batch_id(current_scope, payload.idempotency_key)
        batch_digest = body_digest(payload.model_dump(mode="json", exclude={"idempotency_key"}, exclude_none=True))
        existing = await _batch_runs(state, current_scope, batch_id)
        if existing:
            for run in existing:
                request_json = run.request_json if isinstance(run.request_json, dict) else {}
                if (
                    request_json.get("image_tool_batch_digest") != batch_digest
                    or request_json.get("image_tool_batch_total") != len(payload.sources)
                ):
                    raise HTTPException(status_code=409, detail="image tool batch idempotency key was reused with a different request")
            if len(existing) > len(payload.sources):
                raise HTTPException(status_code=409, detail="image tool batch contains more items than the replay request")
        for index, source in enumerate(payload.sources):
            snapshot = await _prepare_snapshot(
                state,
                current_scope,
                source_type=source.source_type,
                source_id=source.source_id,
                operation=payload.operation,
                parameters=payload.parameters,
                overlay_asset_id=payload.overlay_asset_id,
            )
            await state.run_store.create_run(
                current_scope,
                {
                    "purpose": "image_tool",
                    "executor_kind": "local_image_tool",
                    "output_kind": "image",
                    "input_asset_ids": _snapshot_inputs(snapshot),
                    "image_tool": snapshot.model_dump(mode="json", exclude_none=True),
                    "image_tool_batch_id": batch_id,
                    "image_tool_batch_index": index,
                    "image_tool_batch_total": len(payload.sources),
                    "image_tool_batch_digest": batch_digest,
                },
                idempotency_key=f"{payload.idempotency_key}:{index}",
                enqueue=True,
            )
        return _batch_payload(batch_id, await _batch_runs(state, current_scope, batch_id))

    @router.get("/batches/{batch_id}")
    async def get_batch(
        batch_id: str,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if not batch_id.startswith("itb_"):
            raise HTTPException(status_code=404, detail="image tool batch not found")
        runs = await _batch_runs(state, current_scope, batch_id)
        if not runs:
            raise HTTPException(status_code=404, detail="image tool batch not found")
        return _batch_payload(batch_id, runs)

    @router.post("/batches/{batch_id}/cancel")
    async def cancel_batch(
        batch_id: str,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        runs = await _batch_runs(state, current_scope, batch_id)
        if not runs:
            raise HTTPException(status_code=404, detail="image tool batch not found")
        for run in runs:
            status_value = getattr(getattr(run, "status", None), "value", getattr(run, "status", None))
            if status_value not in _TERMINAL_STATUSES:
                await state.run_store.cancel(current_scope, run.run_id)
        return _batch_payload(batch_id, await _batch_runs(state, current_scope, batch_id))

    @router.post("/batches/{batch_id}/items/{run_id}/retry", status_code=status.HTTP_202_ACCEPTED)
    async def retry_batch_item(
        batch_id: str,
        run_id: str,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        runs = await _batch_runs(state, current_scope, batch_id)
        target = next((run for run in runs if run.run_id == run_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="image tool batch item not found")
        await state.run_store.retry(current_scope, run_id)
        return _batch_payload(batch_id, await _batch_runs(state, current_scope, batch_id))

    @router.post("/masks", status_code=status.HTTP_201_CREATED)
    async def create_mask(
        request: Request,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if current_scope.project_id is None or not current_scope.can_write():
            raise HTTPException(status_code=403, detail="project write scope required")
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if content_type not in {"image/png", "image/webp"}:
            raise HTTPException(status_code=415, detail="mask must be PNG or WebP")
        if not isinstance(state.storage, CasStorage):
            raise HTTPException(status_code=503, detail="CAS storage is not configured")
        raw = await _bounded_request_body(request, IMAGE_TOOL_MAX_MASK_BYTES)
        try:
            normalized, width, height = normalize_mask_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="mask image is invalid") from exc
        obj = state.storage.ingest(
            normalized,
            mime_type="image/png",
            width=width,
            height=height,
            metadata={"media_kind": "image", "role": "image_tool_mask"},
            provenance={"source": "image_tool_mask"},
        )
        try:
            stored_id = await state.run_store.create_asset(
                current_scope,
                {
                    "asset_id": obj.asset_id,
                    "workspace_id": current_scope.workspace_id,
                    "project_id": current_scope.project_id,
                    "checksum": obj.checksum,
                    "mime_type": obj.mime_type,
                    "byte_size": obj.byte_size,
                    "width": obj.width,
                    "height": obj.height,
                    "storage_key": obj.storage_key,
                    "state": obj.state.value,
                    "source": "image_tool_mask",
                    "metadata": obj.metadata or {},
                    "provenance": obj.provenance or {},
                },
            )
        except HTTPException:
            if obj.created_new:
                try:
                    state.storage.record_orphan(obj.storage_key, obj.checksum, reason="image_tool_mask_metadata_failed")
                except Exception:
                    pass
            raise
        except Exception as exc:
            if obj.created_new:
                try:
                    state.storage.record_orphan(obj.storage_key, obj.checksum, reason="image_tool_mask_metadata_failed")
                except Exception:
                    pass
            raise HTTPException(status_code=503, detail="mask metadata transaction failed") from exc
        return {
            "asset_id": stored_id,
            "checksum": obj.checksum,
            "mime_type": "image/png",
            "width": width,
            "height": height,
        }

    async def _store_input_asset(scope: ScopeContext, state: Any, content: bytes, width: int, height: int, role: str) -> dict[str, Any]:
        obj = state.storage.ingest(
            content,
            mime_type="image/png",
            width=width,
            height=height,
            metadata={"media_kind": "image", "role": role},
            provenance={"source": role},
        )
        try:
            stored_id = await state.run_store.create_asset(
                scope,
                {
                    "asset_id": obj.asset_id,
                    "workspace_id": scope.workspace_id,
                    "project_id": scope.project_id,
                    "checksum": obj.checksum,
                    "mime_type": obj.mime_type,
                    "byte_size": obj.byte_size,
                    "width": obj.width,
                    "height": obj.height,
                    "storage_key": obj.storage_key,
                    "state": obj.state.value,
                    "source": role,
                    "metadata": obj.metadata or {},
                    "provenance": obj.provenance or {},
                },
            )
        except Exception as exc:
            if obj.created_new:
                try:
                    state.storage.record_orphan(obj.storage_key, obj.checksum, reason=f"{role}_metadata_failed")
                except Exception:
                    pass
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(status_code=503, detail="focus inpaint asset transaction failed") from exc
        return {"asset_id": stored_id, "checksum": obj.checksum, "mime_type": "image/png", "width": width, "height": height}

    @router.post("/focus-inpaint/prepare", status_code=status.HTTP_201_CREATED)
    async def prepare_focus(
        payload: FocusInpaintPrepareRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        """Create the enlarged crop and crop mask used by a Focus Inpaint Run.

        Deterministic Pillow work bounded by the Image Tools limits.  The
        source Asset/OutputVersion is never modified; the composite back into
        the source is a separate ``focus_composite`` Image Tool Run.
        """

        if current_scope.project_id is None or not current_scope.can_write():
            raise HTTPException(status_code=403, detail="project write scope required")
        if not isinstance(state.storage, CasStorage):
            raise HTTPException(status_code=503, detail="CAS storage is not configured")
        source = await _resolve_source(state, current_scope, payload.source_type, payload.source_id)
        source_metadata = await state.run_store.resolve_asset_metadata(current_scope, source["source_asset_id"])
        if source_metadata.checksum != source["source_checksum"]:
            raise HTTPException(status_code=409, detail="image tool input changed")
        mask_metadata = await state.run_store.resolve_asset_metadata(current_scope, payload.mask_asset_id)
        source_bytes = _read_cas_bounded(state.storage, source_metadata, IMAGE_TOOL_MAX_SOURCE_BYTES)
        mask_bytes = _read_cas_bounded(state.storage, mask_metadata, IMAGE_TOOL_MAX_MASK_BYTES)
        try:
            region, crop_bytes, crop_mask_bytes = await asyncio.to_thread(
                prepare_focus_inpaint,
                source_bytes,
                mask_bytes,
                context_margin=payload.context_margin,
                target_pixels=int(payload.target_megapixels * 1_048_576),
                mask_expand=payload.mask_expand,
                scale_factor=payload.scale_factor,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc).splitlines()[0][:200]) from exc
        crop = await _store_input_asset(current_scope, state, crop_bytes, region.target_width, region.target_height, "focus_inpaint_crop")
        crop_mask = await _store_input_asset(current_scope, state, crop_mask_bytes, region.target_width, region.target_height, "focus_inpaint_mask")
        return {
            "source_type": source["source_type"],
            "source_id": source["source_id"],
            "source_asset_id": source["source_asset_id"],
            "source_checksum": source["source_checksum"],
            "mask_asset_id": mask_metadata.asset_id,
            "box": region.box(),
            "target_width": region.target_width,
            "target_height": region.target_height,
            "scale_factor": payload.scale_factor,
            "crop_asset": crop,
            "crop_mask_asset": crop_mask,
        }

    @router.get("/metadata/{source_type}/{source_id}")
    async def inspect_metadata(
        source_type: Literal["asset", "output_version"],
        source_id: str,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        source = await _resolve_source(state, current_scope, source_type, source_id)
        metadata = await state.run_store.resolve_asset_metadata(current_scope, source["source_asset_id"])
        if not isinstance(state.storage, CasStorage):
            raise HTTPException(status_code=503, detail="CAS storage is not configured")
        try:
            content = _read_cas_bounded(state.storage, metadata, IMAGE_TOOL_MAX_SOURCE_BYTES)
            inspected = inspect_image_metadata(content)
        except (OSError, StorageError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="image metadata could not be inspected") from exc
        parent: dict[str, Any] | None = None
        if source_type == "output_version":
            resolver = getattr(state.run_store, "resolve_output_version_parent", None)
            if callable(resolver):
                parent = await resolver(current_scope, source_id)
        payload: dict[str, Any] = {
            "source_type": source_type,
            "source_id": source_id,
            "asset_id": source["source_asset_id"],
            "checksum": source["source_checksum"],
            "parent_available": parent is not None,
            "metadata": inspected,
        }
        if parent is not None:
            # Exact lineage parent for Before/After; opaque ids and checksum only.
            payload["parent"] = {
                "output_version_id": parent["output_version_id"],
                "asset_id": parent["asset_id"],
                "checksum": parent["checksum"],
            }
        return payload

    @router.post("/preview")
    async def preview_image_tool(
        payload: ImageToolPreviewRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> Response:
        if current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project scope required")
        if payload.operation in _PROFILE_OPERATIONS:
            profile = resolve_profile(payload.operation, payload.parameters.get("profile_id", _DEFAULT_PROFILES[payload.operation]))
            if profile is None or not profile.builtin:
                raise HTTPException(status_code=409, detail="AI profiles are previewed by comparing the completed output")
        if not isinstance(state.storage, CasStorage):
            raise HTTPException(status_code=503, detail="CAS storage is not configured")
        snapshot = await _prepare_snapshot(
            state,
            current_scope,
            source_type=payload.source_type,
            source_id=payload.source_id,
            operation=payload.operation,
            parameters=payload.parameters,
            mask_asset_id=payload.mask_asset_id,
            overlay_asset_id=payload.overlay_asset_id,
        )

        async def load(asset_id: str | None, checksum: str | None, limit: int) -> bytes | None:
            if asset_id is None:
                return None
            metadata = await state.run_store.resolve_asset_metadata(current_scope, asset_id)
            if metadata.checksum != checksum:
                raise HTTPException(status_code=409, detail="image tool input changed")
            if isinstance(metadata.width, int) and isinstance(metadata.height, int) and metadata.width * metadata.height > IMAGE_TOOL_PREVIEW_MAX_PIXELS:
                raise HTTPException(status_code=413, detail="image is too large for a live preview")
            return _read_cas_bounded(state.storage, metadata, limit)

        source_bytes = await load(snapshot.source_asset_id, snapshot.source_checksum, IMAGE_TOOL_MAX_SOURCE_BYTES)
        mask_bytes = await load(snapshot.mask_asset_id, snapshot.mask_checksum, IMAGE_TOOL_MAX_MASK_BYTES)
        overlay_bytes = await load(snapshot.overlay_asset_id, snapshot.overlay_checksum, IMAGE_TOOL_MAX_SOURCE_BYTES)
        try:
            result = await asyncio.to_thread(
                render_image_tool_preview,
                source_bytes or b"",
                snapshot,
                mask_bytes=mask_bytes,
                overlay_bytes=overlay_bytes,
                max_edge=payload.max_edge,
                max_pixels=IMAGE_TOOL_PREVIEW_MAX_PIXELS,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="image tool preview could not be rendered") from exc
        return Response(
            content=result.content,
            media_type=result.mime_type,
            headers={
                "Cache-Control": "no-store",
                "X-Image-Tool-Output-Width": str(result.width),
                "X-Image-Tool-Output-Height": str(result.height),
            },
        )

    @router.post("/batch/preview")
    async def preview_batch(
        payload: ImageToolBatchPreviewRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if payload.operation not in IMAGE_TOOL_OPERATIONS:
            raise HTTPException(status_code=422, detail="unsupported image tool operation")
        resolved: list[dict[str, str]] = []
        for raw in payload.sources:
            source_type = raw.get("source_type")
            source_id = raw.get("source_id")
            if source_type not in {"asset", "output_version"} or not source_id:
                raise HTTPException(status_code=422, detail="batch source is invalid")
            item = await _resolve_source(state, current_scope, source_type, source_id)
            resolved.append(
                {
                    "source_type": source_type,
                    "source_id": source_id,
                    "asset_id": item["source_asset_id"],
                    "checksum": item["source_checksum"],
                }
            )
        return {
            "count": len(resolved),
            "operation": payload.operation,
            "sources": resolved,
            "execution_available": True,
            "message": "Selection validated. Durable batch execution is available through /api/v1/image-tools/batches.",
        }

    @router.get("/auto-censor")
    async def auto_censor_status(
        current_scope: ScopeContext = Depends(scope_dependency),
    ) -> dict[str, Any]:
        """Probe the external Manual Image Censor engine. Always 200 when scoped."""

        if current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project scope required")
        status_payload = await asyncio.to_thread(engine_status)
        return {
            "available": status_payload.available,
            "reason": status_payload.reason,
            "presets": [
                {
                    "id": preset.id,
                    "name": preset.name,
                    "schema_version": preset.schema_version,
                    "available": preset.available,
                    "reason": preset.reason,
                }
                for preset in status_payload.presets
            ],
        }

    @router.post("/auto-censor")
    async def auto_censor_detect(
        payload: AutoCensorDetectRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> Response:
        """Return a detection mask PNG. Does not create a Run or OutputVersion."""

        if current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project scope required")
        if not isinstance(state.storage, CasStorage):
            raise HTTPException(status_code=503, detail="CAS storage is not configured")
        source = await _resolve_source(state, current_scope, payload.source_type, payload.source_id)
        source_metadata = await state.run_store.resolve_asset_metadata(current_scope, source["source_asset_id"])
        if source_metadata.checksum != source["source_checksum"]:
            raise HTTPException(status_code=409, detail="image tool input changed")
        source_bytes = _read_cas_bounded(state.storage, source_metadata, IMAGE_TOOL_MAX_SOURCE_BYTES)
        try:
            mask_bytes = await asyncio.to_thread(detect_mask, source_bytes, payload.preset_id)
        except AutoCensorError as exc:
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={"error": {"code": exc.code, "message": exc.message}},
            )
        return Response(
            content=mask_bytes,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    return router
