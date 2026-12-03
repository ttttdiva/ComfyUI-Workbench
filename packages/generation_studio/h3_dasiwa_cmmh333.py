"""固定されたC-MMH3-33 REF2VA graphの参照画像binding。"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from .comfy import comfy_unet_model_id
from .h3_execution import (
    H3ExecutionError,
    _stage_bytes,
    _unpack_reference_binding,
    normalize_h3_canvas,
    normalize_h3_length,
)

RECIPE = "dasiwa_cmmh333_ref2va_v1"
SOURCE_HASH = "b501294e54724a02e6c7e63dbb99cc7acfe86076f9f9d2d8eec8b494ffcd12d5"
I2VA_RECIPE = "dasiwa_cmmh333_official_i2va_v1"
I2VA_SOURCE_HASH = "5bd9411e2ec479bff3142d5d8f94af7d9d059298a64b04a1e10a1a6622a00e47"
I2VA_MODEL_NAME = "minimax_h3_fl2va_pruned_int8_convrot.official-comfyorg-e889202c.safetensors"
MODEL_NAME = (
    "dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_int8_row-wise_convrot_runtime_mixed.safetensors"
)


def author_graph_recipe(graph: Any) -> str | None:
    if not isinstance(graph, Mapping):
        return None
    try:
        payload = json.dumps(
            graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return {SOURCE_HASH: RECIPE, I2VA_SOURCE_HASH: I2VA_RECIPE}.get(hashlib.sha256(payload).hexdigest())


def is_author_graph(graph: Any) -> bool:
    return author_graph_recipe(graph) is not None


def author_retry_definition(definition: Any, graph: Any) -> bool:
    """認証済みRegistryの正確な作者graphだけ既知prompt復元対象とする。"""
    if not isinstance(definition, Mapping):
        return False
    bindings = definition.get("runtime_bindings")
    recipe = author_graph_recipe(graph)
    return recipe is not None and isinstance(bindings, Mapping) and dict(bindings) == {"dasiwa_cmmh333": recipe}


def _safe_image_name(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and not value.startswith(("/", "\\"))
        and "\\" not in value
        and all(part not in {"", ".", ".."} for part in value.split("/"))
        and bool(re.fullmatch(r"[A-Za-z0-9_./-]+", value))
    )


async def bind_author_graph(
    graph: Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    scope: Any,
    adapter: Any,
    resolve_asset_bytes: Any,
    run_id: str,
) -> dict[str, Any]:
    recipe = author_graph_recipe(graph)
    if recipe is None:
        raise H3ExecutionError("DaSiWa C-MMH3 source graph is not the fixed candidate")
    is_i2va = recipe == I2VA_RECIPE
    if (is_i2va and (request.get("purpose") != "h3_base" or request.get("h3_mode") != "I2VA")) or (not is_i2va and request.get("purpose") != "h3_reference"):
        raise H3ExecutionError("DaSiWa C-MMH3 mode does not match the fixed candidate")
    controls = request.get("workflow_controls") or {}
    if not isinstance(controls, Mapping) or controls.get("generation_model_id") not in (
        None,
        comfy_unet_model_id(I2VA_MODEL_NAME if is_i2va else MODEL_NAME),
    ):
        raise H3ExecutionError("DaSiWa C-MMH3 model selection is unsupported")
    if (
        controls.get("adapter_id")
        or controls.get("h3_loras")
        or (
            isinstance(controls.get("h3_upscale"), Mapping)
            and controls["h3_upscale"].get("enabled")
        )
    ):
        raise H3ExecutionError("DaSiWa C-MMH3 LoRA and upscale controls are unsupported")
    if any(
        controls.get(key) not in (None, [], ())
        for key in (
            "variation",
            "strength",
            "reference_strength",
            "pipeline_preset_id",
            "stage_settings",
        )
    ) or controls.get("denoise") not in (None, 1, 1.0):
        raise H3ExecutionError("DaSiWa C-MMH3 requested control is unsupported")
    refs = request.get("reference_bindings") or {}
    if not isinstance(refs, Mapping) or set(refs) != {"picture_1"}:
        raise H3ExecutionError("DaSiWa C-MMH3 requires exactly one picture reference")
    assets = request.get("asset_bindings") or ()
    if not isinstance(assets, (list, tuple)) or any(
        not isinstance(item, Mapping) for item in assets
    ):
        raise H3ExecutionError("DaSiWa C-MMH3 asset bindings are invalid")
    source_bindings = {str(x.get("source_id", "")): x for x in assets}
    binding = _unpack_reference_binding("picture_1", refs["picture_1"], source_bindings)
    if (
        binding is None
        or binding[0] not in {"asset", "output_version"}
        or not binding[1].startswith(("ast_", "outv_"))
        or not binding[2]
    ):
        raise H3ExecutionError("DaSiWa C-MMH3 reference is not checksum pinned")
    if assets and (
        len(assets) != 1
        or str(assets[0].get("source_id")) != binding[1]
        or assets[0].get("media_type") not in ("picture", "image")
        or assets[0].get("role") not in (("first_frame",) if is_i2va else ("reference", "reference_picture"))
    ):
        raise H3ExecutionError("DaSiWa C-MMH3 supports one picture reference only")
    data, mime = await resolve_asset_bytes(
        scope, source_type=binding[0], source_id=binding[1], expected_checksum=binding[2]
    )
    staged = await _stage_bytes(
        adapter, data=data, mime=mime, kind="image", suggested_name="dasiwa_cmmh333_reference.png"
    )
    if not _safe_image_name(staged):
        raise H3ExecutionError("DaSiWa C-MMH3 staged image name is invalid")
    named = request.get("named_inputs") or {}
    if not isinstance(named, Mapping):
        raise H3ExecutionError("DaSiWa C-MMH3 named inputs are invalid")
    prompt = str(named.get("prompt") or request.get("prompt") or "").strip()
    if not prompt or len(prompt) > 12000:
        raise H3ExecutionError("DaSiWa C-MMH3 prompt is required")
    raw_width, raw_height = named.get("width") or 1344, named.get("height") or 768
    if (
        type(raw_width) is not int
        or type(raw_height) is not int
        or not 1 <= raw_width <= 8192
        or not 1 <= raw_height <= 8192
    ):
        raise H3ExecutionError("DaSiWa C-MMH3 canvas is invalid")
    width, height = normalize_h3_canvas(raw_width, raw_height)
    duration = controls.get("duration_seconds")
    if duration is None:
        duration = named.get("duration_seconds")
    frames = normalize_h3_length(duration_seconds=duration)
    if frames > 30 * 24:
        raise H3ExecutionError("DaSiWa C-MMH3 duration exceeds 30 seconds after frame alignment")
    seed = controls.get("seed")
    if seed is None:
        seed = named.get("seed")
    if seed is None:
        seed = 0
    if (
        type(seed) is not int
        or not 0 <= seed <= 0xFFFFFFFFFFFFFFFF
        or not re.fullmatch(r"run_[A-Za-z0-9_-]{8,160}", run_id)
    ):
        raise H3ExecutionError("DaSiWa C-MMH3 seed or run identity is invalid")
    bound = copy.deepcopy(dict(graph))
    director = bound["2730"]["inputs"]
    director.update(
        {
            "prompt": prompt,
            "width": width,
            "height": height,
            "duration": frames / 24,
            "timeline_data": json.dumps(
                {
                    "version": 1,
                    "items": [{"type": "image", "slot": 0, "value": staged}],
                    "prompt_blocks": [],
                },
                separators=(",", ":"),
            ),
            "builder_state": json.dumps(
                {"prompt_mode": "simple", "simple_prompt": prompt}, separators=(",", ":")
            ),
        }
    )
    bound["2739"]["inputs"]["seed_value"] = seed
    bound["2568"]["inputs"]["filename_prefix"] = f"codex_validation/dasiwa_cmmh333_{run_id}"
    return bound


def validate_author_history(bound: Mapping[str, Any], source: Mapping[str, Any]) -> None:
    if not is_author_graph(source):
        raise ValueError("DaSiWa C-MMH3 source mismatch")
    actual = copy.deepcopy(dict(bound))
    inputs = actual["2730"]["inputs"]
    prompt = inputs.get("prompt")
    width, height, duration = (inputs.get(k) for k in ("width", "height", "duration"))
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or type(width) is not int
        or type(height) is not int
        or normalize_h3_canvas(width, height) != (width, height)
        or type(duration) not in (int, float)
        or not 0 < duration <= 30
    ):
        raise ValueError("DaSiWa C-MMH3 runtime inputs are invalid")
    timeline = json.loads(inputs["timeline_data"])
    builder = json.loads(inputs["builder_state"])
    items = timeline.get("items") if isinstance(timeline, dict) else None
    if (
        not isinstance(items, list)
        or len(items) != 1
        or not isinstance(items[0], dict)
        or set(items[0]) != {"type", "slot", "value"}
        or items[0]["type"] != "image"
        or items[0]["slot"] != 0
        or not _safe_image_name(items[0]["value"])
        or set(timeline) != {"version", "items", "prompt_blocks"}
        or timeline["version"] != 1
        or timeline["prompt_blocks"] != []
        or builder != {"prompt_mode": "simple", "simple_prompt": prompt}
    ):
        raise ValueError("DaSiWa C-MMH3 reference binding is invalid")
    seed = actual["2739"]["inputs"].get("seed_value")
    prefix = actual["2568"]["inputs"].get("filename_prefix")
    if (
        type(seed) is not int
        or not 0 <= seed <= 0xFFFFFFFFFFFFFFFF
        or not isinstance(prefix, str)
        or not re.fullmatch(r"codex_validation/dasiwa_cmmh333_[A-Za-z0-9_-]+", prefix)
    ):
        raise ValueError("DaSiWa C-MMH3 runtime seed or output is invalid")
    for key in ("prompt", "width", "height", "duration", "timeline_data", "builder_state"):
        inputs[key] = source["2730"]["inputs"][key]
    actual["2739"]["inputs"]["seed_value"] = source["2739"]["inputs"]["seed_value"]
    actual["2568"]["inputs"]["filename_prefix"] = source["2568"]["inputs"]["filename_prefix"]
    if actual != source:
        raise ValueError("DaSiWa C-MMH3 graph differs outside its bindings")
