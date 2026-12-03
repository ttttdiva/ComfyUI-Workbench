"""Sequenceから既存Image semantic境界へ渡す小さな共有bridge。

APIとworkerは同じSequence/Run契約を使うが、provider準備の所有者は
processごとに異なる。このmoduleはrequestのidentity-only設定抽出と
canonical結果のprojectionだけを共有し、実際のprepareは呼出し側から
注入する。API serverへのHTTP呼出しや第二のqueueは作らない。
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol

from generation_studio.image_catalog import BFL_IMAGE_MODEL_ID, BFL_IMAGE_PROVIDER_ID
from generation_studio.image_profile_rules import anima_profile_for_checkpoint
from pydantic import BaseModel

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest


class SequenceSemanticPrepare(Protocol):
    """既存semantic prepareを呼ぶ注入契約。"""

    def __call__(
        self,
        semantic: ImageGenerationSemanticRequest,
        request: Any,
        scope: Any,
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]: ...


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    return value if isinstance(value, Mapping) else {}


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _request_mapping(request: Any) -> dict[str, Any]:
    if hasattr(request, "to_request_dict"):
        return dict(request.to_request_dict())
    if isinstance(request, BaseModel):
        return request.model_dump(mode="python")
    if isinstance(request, Mapping):
        return dict(request)
    return {}


def _semantic_request(request: Any) -> tuple[ImageGenerationSemanticRequest, Mapping[str, Any], dict[str, Any]]:
    """Sequence requestをsemantic DTOへ変換し、provider設定を分離する。"""

    source = _request_mapping(request)
    selection = (
        request.selection.model_dump(mode="python")
        if hasattr(request, "selection")
        else _mapping(source.get("selection"))
    )
    raw_settings = dict(_mapping(source.get("generation_settings")))
    # Local checkpoint catalogs expose their server-owned opaque model ID as
    # a selection default. Sequence merges defaults into scene settings, but
    # image preflight correctly rejects client checkpoint overrides. The
    # selected model is already pinned by image_model_selection_id; omit only
    # the unchanged server-issued default when crossing that boundary.
    selection_settings = _mapping(selection.get("settings"))
    if (
        "checkpoint" in raw_settings
        and selection_settings.get("checkpoint") is not None
        and raw_settings["checkpoint"] == selection_settings["checkpoint"]
        and raw_settings["checkpoint"] == selection.get("model_id")
    ):
        raw_settings.pop("checkpoint")

    def take_setting(*names: str) -> Any:
        for name in names:
            if name in raw_settings:
                return raw_settings.pop(name)
        return None

    semantic_values: dict[str, Any] = {
        "prompt": str(getattr(request, "prompt", source.get("prompt", "")) or ""),
        "negative_prompt": str(
            getattr(request, "negative_prompt", source.get("negative_prompt", "")) or ""
        ),
        "seed": getattr(request, "seed", source.get("seed")),
        "input_asset_ids": tuple(
            getattr(request, "input_asset_ids", source.get("input_asset_ids") or ()) or ()
        ),
        "image_model_selection_id": getattr(
            request, "image_model_selection_id", source.get("image_model_selection_id")
        ),
        "generation_settings": raw_settings,
        "image_semantics": source.get("image_semantics") or {},
    }
    for target, aliases in (
        ("preset_ids", ("preset_ids", "presetIds")),
        (
            "recommendation_preset_refs",
            ("recommendation_preset_refs", "recommendationPresetRefs"),
        ),
        ("recommendation_switches", ("recommendation_switches", "recommendationSwitches")),
        (
            "recommendation_lora_switches",
            ("recommendation_lora_switches", "loraRecommendationSwitches"),
        ),
        ("model_settings_enabled", ("model_settings_enabled", "modelSettingsEnabled")),
        ("model_prompt_enabled", ("model_prompt_enabled", "modelPromptEnabled")),
    ):
        value = take_setting(*aliases)
        if value is not None:
            semantic_values[target] = value

    image_save = take_setting("image_save", "imageSave")
    if image_save is not None:
        semantic_values["image_save"] = image_save

    acknowledgement = take_setting("accept_metered_generation", "acceptMeteredGeneration")
    if acknowledgement is not None:
        semantic_values["accept_metered_generation"] = acknowledgement

    if str(getattr(request, "executor_kind", source.get("executor_kind", "")) or "") == "remote_image":
        size_preset = take_setting("size_preset_id", "sizePresetId")
        if size_preset is not None:
            semantic_values["size_preset_id"] = size_preset
            if size_preset == "custom":
                width = take_setting("width")
                height = take_setting("height")
                if width is not None:
                    semantic_values["width"] = width
                if height is not None:
                    semantic_values["height"] = height

    semantic_values["generation_settings"] = raw_settings
    return ImageGenerationSemanticRequest.model_validate(semantic_values), selection, source


def sequence_semantic_payload(
    semantic: ImageGenerationSemanticRequest,
    request: Any,
) -> dict[str, Any]:
    """Compose the shared semantic DTO with the immutable Scene identity.

    Worker-side prepare callbacks use this helper before calling the existing
    canonical preflight. Provider/model values still come from the original
    server-resolved ``SceneRunRequest`` selection; this function never accepts
    browser/provider overrides.
    """

    payload = _request_mapping(request)
    payload.update(semantic.model_dump(mode="python"))
    selection = (
        request.selection.model_dump(mode="python")
        if hasattr(request, "selection")
        else _mapping(payload.get("selection"))
    )
    payload["selection"] = dict(selection)
    payload["image_selection"] = dict(selection)
    for name in (
        "executor_kind",
        "provider_id",
        "provider_model_id",
        "external_model_id",
        "max_input_assets",
        "workflow_definition_id",
        "workflow_version_id",
    ):
        if hasattr(request, name):
            payload[name] = getattr(request, name)
    return payload


def build_sequence_run_enricher(
    prepare_semantic: SequenceSemanticPrepare,
) -> Callable[[Any, Any], Awaitable[Mapping[str, Any]]]:
    """Build the API/worker shared Sequence run enrichment callback.

    ``prepare_semantic`` must call the existing server-owned semantic preflight
    and workflow resolver for its process. The bridge itself only transports
    the typed DTO and projects the resulting canonical envelope; it never
    chooses a model/LoRA and never creates a Run.
    """

    if not callable(prepare_semantic):
        raise TypeError("prepare_semantic must be callable")

    async def enrich(request: Any, scope: Any) -> Mapping[str, Any]:
        semantic, selection, source = _semantic_request(request)
        prepared = await _maybe(prepare_semantic(semantic, request, scope))
        if not isinstance(prepared, Mapping):
            raise TypeError("Sequence semantic prepare returned an invalid envelope")
        enriched = {key: value for key, value in prepared.items() if value is not None}
        image_selection = prepared.get("image_selection")
        if isinstance(image_selection, Mapping):
            enriched["semantic_image_selection"] = dict(image_selection)
        if (prepared.get("provider_id"), prepared.get("model_id")) == (
            BFL_IMAGE_PROVIDER_ID,
            BFL_IMAGE_MODEL_ID,
        ):
            # BFLのtop-level settingsはSequence replay/同意の互換層として
            # 保持し、実行用canonical controlsはimage_selectionへpinする。
            enriched["generation_settings"] = dict(source.get("generation_settings") or {})
        elif (
            isinstance(image_selection, Mapping)
            and anima_profile_for_checkpoint(str(prepared.get("provider_model_id") or ""))
            is not None
        ):
            # rich SceneRunRequest selectionはidentityを維持し、Animaの
            # canonical settingsだけを反映する。その他familyのdigestは
            # 従来のSequence source layerを維持する。
            enriched["selection"] = {
                **dict(selection),
                "settings": dict(image_selection.get("settings") or {}),
            }
        return enriched

    return enrich


__all__ = [
    "SequenceSemanticPrepare",
    "build_sequence_run_enricher",
    "sequence_semantic_payload",
]
