"""Provider-neutral region/layout prompt serialization.

The semantic model stores normalized ``x/y/width/height`` boxes and opaque
Asset IDs.  This helper converts those boxes to the compact 0..1000
``[top,left,bottom,right]`` representation used by the current native region
prompt contract, while keeping provider names out of the serializer.  The
BFL adapter and the local Klein graph can therefore share the same ordered
reference/index and operation wording without importing one another.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from .image_semantics import ImageNormalizedBox, normalized_box_coordinates


def _value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _asset_id(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    raw = _value(value, "asset_id")
    return raw if isinstance(raw, str) else None


def region_bbox_1000(box: Any) -> list[int]:
    """Return normalized ``xywh`` as half-up ``[top,left,bottom,right]``."""

    try:
        if isinstance(box, Mapping):
            box = ImageNormalizedBox.model_validate(box)
        return list(normalized_box_coordinates(box))
    except (AttributeError, ArithmeticError, TypeError, ValueError):
        raise ValueError("region box is invalid or collapses on the 1000-unit grid") from None


def build_region_prompt(
    request_or_prompt: Any,
    image_semantics: Any = None,
    input_images: Sequence[Any] | None = None,
) -> str:
    """Serialize a provider-neutral region plan into deterministic prompt text.

    The first form accepts any request-like object with ``prompt``,
    ``image_semantics`` and ``input_images`` attributes.  The explicit form
    accepts ``prompt`` plus the two semantic inputs and keeps this helper free
    of provider DTO dependencies.
    """

    if image_semantics is None and not isinstance(request_or_prompt, str):
        prompt = _value(request_or_prompt, "prompt", "")
        semantics = _value(request_or_prompt, "image_semantics")
        images = _value(request_or_prompt, "input_images", ())
    else:
        prompt = request_or_prompt
        semantics = image_semantics
        images = input_images or ()
    if not isinstance(prompt, str):
        raise TypeError("region prompt requires a string prompt")
    plan = _value(semantics, "region_plan")
    if plan is None:
        return prompt
    if isinstance(images, (str, bytes, bytearray)) or not isinstance(images, Sequence):
        raise TypeError("region prompt input images must be an ordered sequence")

    ordered_asset_ids: list[str] = []
    for image in images:
        asset_id = _asset_id(image)
        if asset_id is None:
            raise ValueError("region prompt input image is missing an asset ID")
        if asset_id in ordered_asset_ids:
            raise ValueError("region prompt input asset IDs must be unique")
        ordered_asset_ids.append(asset_id)
    index_by_asset = {asset_id: index for index, asset_id in enumerate(ordered_asset_ids)}

    rows: list[dict[str, Any]] = []
    instructions: list[str] = []
    regions = _value(plan, "regions", ())
    for region in regions:
        source = _value(region, "source_asset_id")
        if source is not None and source not in index_by_asset:
            raise ValueError("region source is not in the ordered input assets")
        target_raw = _value(region, "target_box")
        source_raw = _value(region, "source_box")
        target_box = region_bbox_1000(target_raw) if target_raw is not None else None
        source_box = region_bbox_1000(source_raw) if source_raw is not None else None
        description = _value(region, "description", "")
        if not isinstance(description, str):
            raise TypeError("region description must be a string")
        if any(
            unicodedata.category(char) == "Cc" and char not in "\r\n\t"
            for char in description
        ):
            raise ValueError("region description has unsafe control characters")
        region_id = _value(region, "region_id", "")
        operation = _value(region, "operation")
        element = f"<{region_id}>"
        if _value(plan, "kind") == "layout":
            rows.append({"id": region_id, "desc": description, "bbox": target_box})
            instructions.append(f"Place {element}: {description}.")
            continue

        new = operation in {"create", "replace"}
        reference = None if new else f"ref_image_{index_by_asset[source]}"
        rows.append(
            {
                "id": region_id,
                "desc": description,
                "from": reference,
                "src_bbox": None if new else source_box,
                "tgt_bbox": target_box,
            }
        )
        if operation == "create":
            instructions.append(f"Add {element}: {description} at its target box.")
        elif operation == "replace":
            source_ref = f"<ref_image_{index_by_asset[source]}>"
            instructions.append(
                f"Replace {element} in {source_ref} with {description} at its target box."
            )
        elif operation == "remove":
            instructions.append(
                f"Remove {element} ({description}) from <{reference}> and fill its old area naturally."
            )
        elif operation == "move":
            instructions.append(
                f"Move {element} ({description}) from <{reference}> to its target box."
            )
        else:
            instructions.append(
                f"Keep {element} ({description}) from <{reference}> at its source box."
            )
    return prompt + "\n\n" + "\n".join(instructions) + "\n" + json.dumps(
        rows,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def build_flux3_klein_region_prompt(plan: Any, input_asset_ids: Sequence[Any]) -> str:
    """Render a region plan for the native Klein graph's prompt suffix.

    The graph binder passes a plan and its already ordered opaque Asset IDs,
    rather than a full provider request.  Reuse the same neutral serializer so
    local and remote lanes agree on operation wording, source indexes, and
    half-up bbox quantization.
    """

    images = [
        {
            # Keep an absent slot as an opaque placeholder so later source
            # indexes remain aligned with ``images.imageN``.  A real region
            # source can never equal this reserved local marker.
            "asset_id": asset_id
            if isinstance(asset_id, str)
            else f"__ordered_placeholder_{index}",
        }
        for index, asset_id in enumerate(input_asset_ids)
    ]
    rendered = build_region_prompt(
        "",
        {"region_plan": plan},
        images,
    )
    return rendered.lstrip("\n")


build_image_region_prompt = build_flux3_klein_region_prompt


# Explicit aliases make the helper discoverable to local graph adapters while
# retaining one implementation and one deterministic serialization contract.
render_region_prompt = build_region_prompt
region_prompt_for_request = build_region_prompt


__all__ = [
    "build_flux3_klein_region_prompt",
    "build_image_region_prompt",
    "build_region_prompt",
    "region_bbox_1000",
    "region_prompt_for_request",
    "render_region_prompt",
]
