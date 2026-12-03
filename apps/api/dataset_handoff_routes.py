"""Send selected Generation Studio images to a LoRA dataset (70) as a handoff bundle.

The bundle is a zip with ``manifest.json`` and ``images/<sha256>.<ext>``.
Generation Studio does not edit tags or captions; the LoRA workspace imports
the bundle through its own Preview -> Apply flow. The manifest carries only
opaque ids, checksums, safe labels and the Metadata Inspector allowlist
projection (prompt/negative/seed/...). It never contains credentials,
provider tokens, filesystem paths or raw ComfyUI graphs.

When an operator configures an outbox (``GENERATION_STUDIO_DATASET_HANDOFF_OUTBOX``
or ``runtime/generation-studio/dataset-handoff.json`` ``{"outbox": ...}``), the
bundle is also written there so the LoRA workspace inbox can pick it up; the
path is never returned to the browser.
"""

from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
import hashlib
import json
import os
import re
import zipfile

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from generation_studio.domain import ScopeContext
from generation_studio.image_tools import IMAGE_TOOL_MAX_SOURCE_BYTES, inspect_image_metadata
from generation_studio.storage import CasStorage, StorageError

HANDOFF_SCHEMA = "generation-studio.dataset-handoff"
HANDOFF_MAX_ITEMS = 200
HANDOFF_MAX_BYTES = 1024 * 1024 * 1024
_MIME_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
_GENERATION_KEYS = ("seed", "steps", "sampler", "cfg_scale", "model", "model_hash", "size", "clip_skip", "source_format")
_PATHLIKE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")


class DatasetHandoffSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_type: Literal["asset", "output_version"]
    source_id: str = Field(min_length=10, max_length=176)
    label: str | None = Field(default=None, max_length=200)


class DatasetHandoffRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[DatasetHandoffSource] = Field(min_length=1, max_length=HANDOFF_MAX_ITEMS)
    include_generation_metadata: bool = True
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def idempotency_safe(cls, value: str) -> str:
        if not all(ch.isalnum() or ch in "._:-" for ch in value):
            raise ValueError("invalid idempotency key")
        return value


def _handoff_id(scope: ScopeContext, idempotency_key: str) -> str:
    digest = hashlib.sha256(f"{scope.principal_id}:{scope.workspace_id}:{scope.project_id}:{idempotency_key}".encode()).hexdigest()[:32]
    return f"dsh_{digest}"


def _outbox() -> Path | None:
    configured = os.environ.get("GENERATION_STUDIO_DATASET_HANDOFF_OUTBOX")
    if not configured:
        path = Path(__file__).resolve().parents[2] / "runtime" / "generation-studio" / "dataset-handoff.json"
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                payload = {}
            configured = payload.get("outbox") if isinstance(payload, dict) else None
    return Path(configured) if isinstance(configured, str) and configured.strip() else None


def _safe_text(value: Any, limit: int = 20_000) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.replace("\x00", "").strip()
    if not text or _PATHLIKE.match(text):
        return None
    return text[:limit]


def _safe_label(value: str | None) -> str | None:
    text = _safe_text(value, 200)
    if text is None:
        return None
    return re.sub(r"[\\/:*?\"<>|]+", "_", text)


async def build_handoff_bundle(state: Any, scope: ScopeContext, payload: DatasetHandoffRequest) -> tuple[str, bytes, dict[str, Any]]:
    if not isinstance(state.storage, CasStorage):
        raise HTTPException(status_code=503, detail="CAS storage is not configured")
    handoff_id = _handoff_id(scope, payload.idempotency_key)
    items: list[dict[str, Any]] = []
    files: dict[str, bytes] = {}
    total = 0
    for source in payload.sources:
        provenance: dict[str, Any] = {"app": "generation-studio"}
        if source.source_type == "asset":
            metadata = await state.run_store.resolve_asset_metadata(scope, source.source_id)
            asset_id, output_version_id = metadata.asset_id, None
        else:
            resolved = await state.run_store.resolve_output_version_reference(scope, source.source_id, expected_media="image")
            metadata = await state.run_store.resolve_asset_metadata(scope, resolved["asset_id"])
            asset_id, output_version_id = resolved["asset_id"], resolved["output_version_id"]
            provenance["outputId"] = resolved.get("output_id")
        mime = str(getattr(metadata, "mime_type", "") or "")
        if mime not in _MIME_EXT:
            raise HTTPException(status_code=422, detail="only PNG, JPEG and WebP images can be sent to a LoRA dataset")
        byte_size = getattr(metadata, "byte_size", None)
        if isinstance(byte_size, int) and byte_size > IMAGE_TOOL_MAX_SOURCE_BYTES:
            raise HTTPException(status_code=413, detail="image exceeds the handoff byte limit")
        try:
            with state.storage.open(metadata.storage_key) as handle:
                content = handle.read(IMAGE_TOOL_MAX_SOURCE_BYTES + 1)
        except (OSError, StorageError) as exc:
            raise HTTPException(status_code=409, detail="image content is unavailable") from exc
        checksum = hashlib.sha256(content).hexdigest()
        if checksum != metadata.checksum:
            raise HTTPException(status_code=409, detail="image checksum does not match its Asset")
        total += len(content)
        if total > HANDOFF_MAX_BYTES:
            raise HTTPException(status_code=413, detail="handoff bundle exceeds the size limit")
        files[f"images/{checksum}{_MIME_EXT[mime]}"] = content
        item: dict[str, Any] = {
            "sourceAssetId": asset_id,
            "checksum": checksum,
            "mimeType": mime,
            "byteSize": len(content),
            "provenance": {key: value for key, value in provenance.items() if value},
        }
        if output_version_id:
            item["outputVersionId"] = output_version_id
        for key in ("width", "height"):
            value = getattr(metadata, key, None)
            if isinstance(value, int):
                item[key] = value
        label = _safe_label(source.label)
        if label:
            item["label"] = label
            item["filename"] = label
        if payload.include_generation_metadata:
            try:
                inspected = inspect_image_metadata(content)
            except ValueError:
                inspected = {}
            prompt = _safe_text(inspected.get("prompt"))
            negative = _safe_text(inspected.get("negative_prompt"))
            if prompt:
                item["prompt"] = prompt
            if negative:
                item["negativePrompt"] = negative
            generation = {
                key: inspected[key]
                for key in _GENERATION_KEYS
                if isinstance(inspected.get(key), (int, float, str)) and not isinstance(inspected.get(key), bool)
                and (not isinstance(inspected.get(key), str) or _safe_text(inspected.get(key), 256))
            }
            if generation:
                item["generation"] = generation
        items.append(item)
    manifest = {
        "schema": HANDOFF_SCHEMA,
        "schemaVersion": 1,
        "handoffId": handoff_id,
        "createdAt": datetime.now(UTC).isoformat(),
        "source": {"app": "generation-studio", "projectId": scope.project_id},
        "items": items,
    }
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for name, content in files.items():
            archive.writestr(name, content)
    return handoff_id, buffer.getvalue(), manifest


def create_dataset_handoff_router(state_dependency: Any, scope_dependency: Any) -> APIRouter:
    router = APIRouter(prefix="/api/v1/dataset-handoffs", tags=["dataset-handoffs"])

    def _require(scope: ScopeContext) -> None:
        if scope.project_id is None or not scope.can_write():
            raise HTTPException(status_code=403, detail="project write scope required")

    @router.get("/capabilities")
    async def capabilities(current_scope: ScopeContext = Depends(scope_dependency)) -> dict[str, Any]:
        if current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project scope required")
        outbox = _outbox()
        return {"outbox_configured": outbox is not None and outbox.is_dir(), "max_items": HANDOFF_MAX_ITEMS, "schema": HANDOFF_SCHEMA, "schema_version": 1}

    @router.post("", status_code=status.HTTP_201_CREATED)
    async def create_handoff(
        payload: DatasetHandoffRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        _require(current_scope)
        outbox = _outbox()
        if outbox is None or not outbox.is_dir():
            raise HTTPException(status_code=409, detail="dataset handoff outbox is not configured; download the bundle instead")
        handoff_id, bundle, manifest = await build_handoff_bundle(state, current_scope, payload)
        name = f"{handoff_id}.zip"
        target = outbox / name
        if not target.exists():
            temporary = outbox / f".{name}.part"
            temporary.write_bytes(bundle)
            temporary.replace(target)
        return {
            "handoff_id": handoff_id,
            "bundle_name": name,
            "stored": True,
            "item_count": len(manifest["items"]),
            "byte_size": len(bundle),
        }

    @router.post("/bundle")
    async def download_handoff(
        payload: DatasetHandoffRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> Response:
        _require(current_scope)
        handoff_id, bundle, _manifest = await build_handoff_bundle(state, current_scope, payload)
        return Response(
            content=bundle,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{handoff_id}.zip"', "Cache-Control": "no-store"},
        )

    return router
