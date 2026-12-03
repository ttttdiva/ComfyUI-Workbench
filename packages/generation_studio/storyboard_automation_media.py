"""Storyboard から既存画像生成・画像ツールへ接続する薄い境界。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from typing import Any

from PIL import Image

from .image_tool_runtime import resolve_profile
from .image_tools import IMAGE_TOOL_MAX_MASK_BYTES, IMAGE_TOOL_MAX_PIXELS, ImageToolSnapshot, normalize_mask_bytes


def describe_selection(selection: Mapping[str, Any]) -> dict[str, Any]:
    """catalog の判定と外部 API 受入状態を混同せず返す。"""
    novelai = selection.get("provider_family") == "novelai"
    return {
        "image_model_selection_id": selection["image_model_selection_id"],
        "family_id": selection.get("family_id"),
        "transport": selection.get("transport"),
        "available": selection.get("available") is True,
        "issues": deepcopy(list(selection.get("issues") or [])),
        "structured_capabilities": deepcopy(selection.get("structured_capabilities") or {}),
        "external_api_acceptance": "unverified" if novelai else "not_applicable",
    }


def build_generation_request(*, selection_id: str, prompt: str, idempotency_key: str,
                             negative_prompt: str = "", generation_settings: Mapping[str, Any] | None = None,
                             input_asset_ids: Sequence[str] = (), seed: int | None = None,
                             semantic_options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """既存 /image-generations の共通 DTO。能力・設定検証は既存 API が行う。"""
    settings = deepcopy(dict(generation_settings or {}))
    # 原画を公開してから後処理する。既存の生成前 auto mosaic と二重適用しない。
    settings["auto_mosaic_enabled"] = False
    request: dict[str, Any] = {
        "image_model_selection_id": selection_id, "prompt": prompt,
        "negative_prompt": negative_prompt, "generation_settings": settings,
        "input_asset_ids": list(input_asset_ids), "idempotency_key": idempotency_key,
    }
    if seed is not None:
        request["seed"] = seed
    options = dict(semantic_options or {})
    if set(options) - {"size_preset_id", "width", "height", "aspect_ratio", "attachment_roles",
                       "image_semantics", "image_save", "accept_metered_generation"}:
        raise ValueError("unknown image generation semantic option")
    request.update(deepcopy(options))
    return request


def _stage_key(automation_id: str, original_id: str, index: int) -> str:
    # ハッシュ化して API のキー文字制限に収め、原画・段階ごとに固定する。
    digest = sha256(f"{automation_id}\0{original_id}\0{index}".encode()).hexdigest()
    return f"storymedia_{digest}"


def _status(run: Any) -> str:
    value = run.status
    return str(getattr(value, "value", value))


async def advance_postprocess(*, store: Any, scope: Any, automation_id: str,
                              original_output_version_id: str, stages: Sequence[Mapping[str, Any]],
                              retry_failed: bool = False, storage: Any = None) -> dict[str, Any]:
    """既存 Run を一段ずつ接続する。イベント時に同じ引数で再呼出し可能。

    stages は operation (upscale/mosaic), parameters, 任意 mask_asset_id。
    永続化・イベント購読は呼出側の既存ストアが担う。失敗 retry は明示時のみ。
    """
    if not automation_id:
        raise ValueError("automation_id is required")
    if len(stages) > 2 or [s.get("operation") for s in stages] not in ([], ["upscale"], ["mosaic"], ["upscale", "mosaic"]):
        raise ValueError("unsupported postprocess stage order")
    original = await store.resolve_output_version_reference(scope, original_output_version_id, expected_media="image")
    current = original
    lineage: list[dict[str, Any]] = []
    for index, stage in enumerate(stages):
        if set(stage) - {"operation", "parameters", "mask_asset_id"}:
            raise ValueError("unknown postprocess stage field")
        operation = stage["operation"]
        parameters = deepcopy(dict(stage.get("parameters") or {}))
        if operation == "upscale":
            profile_id = parameters.get("profile_id", "local_lanczos")
            profile = resolve_profile(operation, profile_id) if isinstance(profile_id, str) else None
            if profile is None or not profile.available:
                raise ValueError("image tool profile is unknown or unavailable")
        values: dict[str, Any] = {
            "operation": operation, "parameters": parameters,
            "source_type": "output_version", "source_id": current["output_version_id"],
            "source_asset_id": current["asset_id"], "source_checksum": current["checksum"],
            "source_output_version_id": current["output_version_id"], "source_output_id": current["output_id"],
        }
        mask_id = stage.get("mask_asset_id")
        if mask_id is not None:
            mask = await store.resolve_asset_metadata(scope, mask_id)
            if operation == "mosaic" and current["output_version_id"] != original["output_version_id"]:
                mask = await _resize_mask(store, storage, scope, mask, original, current)
            values.update(mask_asset_id=mask.asset_id, mask_checksum=mask.checksum)
        snapshot = ImageToolSnapshot.model_validate(values)
        inputs = [snapshot.source_asset_id]
        if snapshot.mask_asset_id is not None:
            inputs.append(snapshot.mask_asset_id)
        result = await store.create_run(scope, {
            "purpose": "image_tool", "executor_kind": "local_image_tool", "output_kind": "image",
            "input_asset_ids": inputs, "image_tool": snapshot.model_dump(mode="json", exclude_none=True),
        }, idempotency_key=_stage_key(automation_id, original_output_version_id, index), enqueue=True)
        run = getattr(result, "run", result)
        status = _status(run)
        if status in {"failed", "cancelled", "quarantined"} and retry_failed:
            run = await store.retry(scope, run.run_id)
            status = _status(run)
        entry = {"operation": operation, "run_id": run.run_id, "status": status,
                 "parent_output_version_id": current["output_version_id"]}
        if mask_id is not None:
            entry.update(original_mask_asset_id=mask_id, mask_asset_id=mask.asset_id, mask_checksum=mask.checksum)
        lineage.append(entry)
        if status != "succeeded":
            return {"status": "failed" if status in {"failed", "cancelled", "quarantined"} else "pending",
                    "original": original, "final": None, "stages": lineage}
        if not run.output_version_id:
            raise ValueError("successful image tool run has no output version")
        current = await store.resolve_output_version_reference(scope, run.output_version_id, expected_media="image")
        entry["output_version_id"] = current["output_version_id"]
        entry["asset_id"] = current["asset_id"]
        entry["checksum"] = current["checksum"]
    return {"status": "succeeded", "original": original, "final": current, "stages": lineage}


async def _resize_mask(store: Any, storage: Any, scope: Any, mask: Any,
                       original: Mapping[str, Any], current: Mapping[str, Any]) -> Any:
    """原画 mask の画素を最近傍で変換し、元 Asset を変更しない。"""
    size = (original.get("width"), original.get("height"))
    target = (current.get("width"), current.get("height"))
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in (*size, *target)):
        raise ValueError("output dimensions are required for mask scaling")
    if target[0] * target[1] > IMAGE_TOOL_MAX_PIXELS:
        raise ValueError("mask exceeds image tool pixel limit")
    if size == target and (mask.width, mask.height) == size:
        return mask
    if storage is None:
        raise ValueError("mask scaling requires CAS storage")
    if mask.byte_size > IMAGE_TOOL_MAX_MASK_BYTES:
        raise ValueError("mask exceeds image tool byte limit")
    with storage.open(mask.storage_key) as stream:
        raw = stream.read(IMAGE_TOOL_MAX_MASK_BYTES + 1)
    if len(raw) > IMAGE_TOOL_MAX_MASK_BYTES:
        raise ValueError("mask exceeds image tool byte limit")
    normalized, width, height = normalize_mask_bytes(raw)
    if (width, height) != size:
        raise ValueError("mask dimensions must match the original image")
    if size == target:
        return mask
    with Image.open(BytesIO(normalized)) as image:
        resized = image.resize(target, Image.Resampling.NEAREST)
        output = BytesIO()
        resized.save(output, format="PNG")
    obj = storage.ingest(output.getvalue(), mime_type="image/png", width=target[0], height=target[1],
                         metadata={"media_kind": "image", "role": "image_tool_mask"},
                         provenance={"source": "image_tool_mask", "parent_checksum": mask.checksum})
    try:
        asset_id = await store.create_asset(scope, {
            "asset_id": obj.asset_id, "workspace_id": scope.workspace_id, "project_id": scope.project_id,
            "checksum": obj.checksum, "mime_type": obj.mime_type, "byte_size": obj.byte_size,
            "width": obj.width, "height": obj.height, "storage_key": obj.storage_key,
            "state": obj.state.value, "source": "image_tool_mask", "metadata": obj.metadata or {},
            "provenance": obj.provenance or {},
        })
    except Exception:
        if obj.created_new:
            try:
                storage.record_orphan(obj.storage_key, obj.checksum, reason="image_tool_mask_metadata_failed")
            except Exception:
                pass
        raise
    return await store.resolve_asset_metadata(scope, asset_id)


class StoryboardAutomationMediaAdapter:
    """Sequence の既存 hook から加工 Run を再評価する。"""

    def __init__(self, store: Any, storage: Any):
        self.store, self.storage = store, storage

    async def enqueue(self, scope: Any, sequence_id: str, item_id: str, output_version_id: str,
                      settings: Mapping[str, Any], idempotency_key: str) -> dict[str, Any]:
        if not sequence_id or not item_id or not idempotency_key:
            raise ValueError("sequence, item and idempotency key are required")
        identity = sha256(f"{sequence_id}\0{item_id}\0{idempotency_key}".encode()).hexdigest()
        return await advance_postprocess(store=self.store, storage=self.storage, scope=scope,
                                         automation_id=identity, original_output_version_id=output_version_id,
                                         stages=settings.get("stages", ()),
                                         retry_failed=settings.get("retry_failed") is True)

    async def reconcile(self, scope: Any, sequence_id: str, item_id: str, output_version_id: str,
                        settings: Mapping[str, Any], idempotency_key: str) -> dict[str, Any]:
        return await self.enqueue(scope, sequence_id, item_id, output_version_id, settings, idempotency_key)
