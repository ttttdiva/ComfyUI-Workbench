"""外部Frame/CASのpinを既存の画像生成semantic契約へ変換する。"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from fastapi import HTTPException
from generation_studio.canvas_media import resolve_canvas_image_source
from generation_studio.image_semantics import (
    ImageEditRegion,
    ImageGenerationSemantics,
    ImageInpaintSpec,
    ImageNormalizedBox,
    ImageRegionPlan,
)

from apps.api.external_image_contracts import (
    ExternalBoundingBox,
    ExternalImageOperation,
    ExternalMask,
)

# 既存workerはcanonical候補を1枚ingestする。batchを送るだけでは複数候補を
# 保証できないため、候補の全量ingestに対応するまで事前拒否する。
EXTERNAL_MAX_CANDIDATES = 1


class ExternalImageHTTPError(HTTPException):
    """固定の公開エラーだけを共通HTTP envelopeへ渡す。"""


async def resolve_external_operation(
    operation: ExternalImageOperation | None,
    *,
    scope: Any,
    run_store: Any,
    storage: Any,
    prompt: str,
) -> dict[str, Any]:
    if operation is None:
        return {}
    if operation.batch_size > EXTERNAL_MAX_CANDIDATES:
        raise ValueError("unsupported candidate count: this endpoint supports a maximum of 1")
    # Image APIは1枚のframeを処理する。time rangeを空間領域へ転用しない。
    if operation.temporal is not None:
        raise ValueError(
            "temporal range is unsupported by the still-image endpoint; submit individually pinned frames"
        )

    async def source(asset_id: str, checksum: str) -> dict[str, Any]:
        return await resolve_canvas_image_source(
            scope,
            SimpleNamespace(source_type="asset", source_id=asset_id, source_checksum=checksum),
            run_store=run_store,
            storage=storage,
            include_dimensions=True,
        )

    sources: dict[str, dict[str, Any]] = {}
    for ref in operation.reference_frames:
        sources[ref.input_asset_id] = await source(ref.input_asset_id, ref.provenance.checksum)
    semantics = ImageGenerationSemantics()
    spatial = operation.spatial
    if spatial is not None:
        original = sources[spatial.reference_input_asset_id]
        width, height = original["width"], original["height"]
        if isinstance(spatial, ExternalBoundingBox):
            if spatial.x + spatial.width > width or spatial.y + spatial.height > height:
                raise ValueError("bbox is outside the checksum-pinned source dimensions")
            box = ImageNormalizedBox(
                x=spatial.x / width,
                y=spatial.y / height,
                width=spatial.width / width,
                height=spatial.height / height,
            )
            from math import gcd

            target_w, target_h = operation.width or width, operation.height or height
            divisor = gcd(target_w, target_h)
            semantics = ImageGenerationSemantics(
                region_plan=ImageRegionPlan(
                    kind="edit",
                    target_aspect_ratio=f"{target_w // divisor}:{target_h // divisor}",
                    regions=(
                        ImageEditRegion(
                            region_id="selected_area",
                            operation="replace",
                            description=prompt.strip() or "Edit the selected area",
                            source_asset_id=spatial.reference_input_asset_id,
                            source_box=box,
                            target_box=box,
                        ),
                    ),
                )
            )
        elif isinstance(spatial, ExternalMask):
            mask = await source(spatial.mask_input_asset_id, spatial.mask_checksum)
            if (mask["width"], mask["height"]) != (width, height):
                raise ValueError("mask dimensions must match the immutable source frame")
            semantics = ImageGenerationSemantics(
                inpaint=ImageInpaintSpec(
                    asset_id=spatial.reference_input_asset_id,
                    mask_asset_id=spatial.mask_input_asset_id,
                )
            )
    result: dict[str, Any] = {
        "input_asset_ids": operation.input_asset_ids
        + ((spatial.mask_input_asset_id,) if isinstance(spatial, ExternalMask) else ()),
        "image_semantics": semantics,
        "accept_metered_generation": operation.accept_metered_generation,
    }
    if operation.width is not None:
        result.update(size_preset_id="custom", width=operation.width, height=operation.height)
    if "seed" in operation.model_fields_set:
        result["seed"] = operation.seed
    return result


async def validate_external_execution(
    operation: ExternalImageOperation | None,
    prepared: Mapping[str, Any],
    *,
    scope: Any,
    run_store: Any,
    storage: Any,
) -> None:
    """local inpaintの実binderと同じ寸法互換をenqueue前に確認する。"""
    if (
        operation is None
        or not isinstance(operation.spatial, ExternalMask)
        or prepared.get("executor_kind") != "comfy"
    ):
        return
    from generation_studio.image_workflows import validate_local_inpaint_dimensions

    spatial = operation.spatial
    source_pin = next(
        ref
        for ref in operation.reference_frames
        if ref.input_asset_id == spatial.reference_input_asset_id
    )
    dimensions = []
    for asset_id, checksum in (
        (source_pin.input_asset_id, source_pin.provenance.checksum),
        (spatial.mask_input_asset_id, spatial.mask_checksum),
    ):
        source = await resolve_canvas_image_source(
            scope,
            SimpleNamespace(source_type="asset", source_id=asset_id, source_checksum=checksum),
            run_store=run_store,
            storage=storage,
            include_dimensions=True,
        )
        dimensions.append((source["width"], source["height"]))
    settings = prepared["generation_settings"]
    validate_local_inpaint_dimensions(
        dimensions[0], dimensions[1], (settings["width"], settings["height"])
    )
