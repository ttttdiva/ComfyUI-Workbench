"""MOSS Serenityのworkflow key・正規化・worker認識を検証する。"""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_workflows import ensure_builtin_image_workflows
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_DMD_PROFILE,
    MOSS_IMAGE_ENGINE_ID,
    MOSS_IMAGE_FAMILY_ID,
    MOSS_IMAGE_PROFILE,
    MOSS_IMAGE_WORKFLOW,
    MOSS_SERENITY_ENCODER_FILENAME,
    MOSS_SERENITY_FAMILY_ID,
    MOSS_SERENITY_FILENAME,
    MOSS_SERENITY_PROFILE,
    MOSS_SERENITY_REQUIRED_NODE_INPUTS,
    MOSS_SERENITY_TURBO_PROFILE,
    MOSS_SERENITY_WORKFLOW,
    moss_image_required_nodes,
)
from generation_studio.moss_image_workflows import (
    MossImageWorkflowError,
    bind_moss_image_graph,
    build_moss_image_graph,
    build_moss_serenity_turbo_graph,
)
from generation_studio.workflow import WorkflowRegistry

from apps.api import main
from apps.worker.runner import _is_moss_image_image_request


def _selection(profile: Any, *, workflow: str | None = None, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "engine_id": MOSS_IMAGE_ENGINE_ID,
        "family_id": (
            MOSS_SERENITY_FAMILY_ID
            if bool(getattr(profile, "is_serenity", False))
            else MOSS_IMAGE_FAMILY_ID
        ),
        "model_id": profile.model_id,
        "image_model_selection_id": profile.selection_id,
        "workflow_binding": {"workflow": workflow or profile.workflow},
        "settings": dict(settings or profile.defaults),
    }


def test_ensure_dispatches_serenity_family_to_both_native_definitions() -> None:
    registry = WorkflowRegistry()
    result = asyncio.run(
        ensure_builtin_image_workflows(
            registry,
            family_id=MOSS_SERENITY_WORKFLOW,
        )
    )

    assert result.definition_id == MOSS_SERENITY_PROFILE.workflow_definition_id
    assert len(registry._definitions) == 2
    names = {
        version.definition.name
        for versions in registry._definitions.values()
        for version in versions
    }
    assert "Generation Studio MOSS Serenity INT8 ConvRot" in names
    assert "Generation Studio MOSS Serenity INT8 ConvRot Turbo 8-step" in names


def test_api_keeps_serenity_defaults_and_rejects_sampling_overrides() -> None:
    selection = _selection(MOSS_SERENITY_PROFILE)
    settings = main._canonical_moss_image_settings(
        {"generation_settings": selection["settings"]},
        selection,
    )
    assert settings["width"] == 1920
    assert settings["height"] == 1088
    assert settings["steps"] == 50
    assert settings["cfg"] == 4.0
    assert settings["negative_prompt"] == "bad ugly blurry"

    invalid = copy.deepcopy(selection)
    invalid["settings"] = {**selection["settings"], "steps": 49}
    with pytest.raises(ValueError, match="MOSS Serenity Full requires exactly 50 steps and CFG 4"):
        main._canonical_moss_image_settings({}, invalid)


@pytest.mark.asyncio
async def test_prepare_canonical_image_run_keeps_catalog_dimensions_and_negative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_workflow_refs(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(main, "_ensure_image_workflow_refs", no_workflow_refs)
    selection = _selection(MOSS_SERENITY_PROFILE)
    prepared = await main.prepare_canonical_image_run(
        object(),
        None,  # type: ignore[arg-type]
        {
            "executor_kind": "comfy",
            "prompt": "a lantern",
            "image_selection": selection,
            "generation_settings": {},
            "input_asset_ids": [],
        },
    )

    assert prepared["workflow_key"] == MOSS_SERENITY_WORKFLOW
    assert prepared["generation_settings"]["width"] == 1920
    assert prepared["generation_settings"]["height"] == 1088
    assert prepared["generation_settings"]["negative_prompt"] == "bad ugly blurry"


def test_api_requires_the_allowlisted_base_dmd_lora_for_serenity_turbo() -> None:
    adapter_id = MOSS_SERENITY_TURBO_PROFILE.dmd_loras[0].adapter_id
    selection = _selection(
        MOSS_SERENITY_TURBO_PROFILE,
        settings={
            **MOSS_SERENITY_TURBO_PROFILE.defaults,
            "lora_1_id": adapter_id,
            "lora_1_strength": 1.0,
            "lora_1_enabled": True,
        },
    )
    settings = main._canonical_moss_image_settings({}, selection)
    assert settings["lora_1_id"] == adapter_id
    assert settings["lora_1_strength"] == 1.0
    assert settings["width"] == 1584
    assert settings["height"] == 1776

    missing = _selection(MOSS_SERENITY_TURBO_PROFILE)
    with pytest.raises(ValueError, match="Base DMD LoRA"):
        main._canonical_moss_image_settings({}, missing)

    disabled = copy.deepcopy(selection)
    disabled["settings"]["lora_1_enabled"] = False
    with pytest.raises(ValueError, match="requires Base DMD LoRA enabled"):
        main._canonical_moss_image_settings({}, disabled)


def test_sft_profiles_keep_the_existing_dmd_contract() -> None:
    selection = _selection(MOSS_IMAGE_PROFILE)
    result = main._canonical_moss_image_settings({}, selection)
    assert result["steps"] == 50
    assert result["cfg"] == 3.0

    dmd = _selection(
        MOSS_IMAGE_DMD_PROFILE,
        settings={
            **MOSS_IMAGE_DMD_PROFILE.defaults,
            "lora_1_id": MOSS_IMAGE_DMD_PROFILE.dmd_loras[0].adapter_id,
            "lora_1_strength": 1.0,
            "lora_1_enabled": True,
        },
    )
    assert main._canonical_moss_image_settings({}, dmd)["steps"] == 8


def test_worker_requires_the_profile_workflow_key_for_serenity() -> None:
    selection = _selection(MOSS_SERENITY_PROFILE)
    runtime_bindings = {"unet_name": {}, "clip_name": {}, "vae_name": {}}
    graph = build_moss_image_graph(MOSS_SERENITY_PROFILE)

    assert _is_moss_image_image_request(
        {"image_selection": selection, "workflow_key": MOSS_SERENITY_WORKFLOW},
        runtime_bindings,
        graph,
    )
    assert not _is_moss_image_image_request(
        {"image_selection": selection, "workflow_key": MOSS_IMAGE_WORKFLOW},
        runtime_bindings,
        graph,
    )
    assert _is_moss_image_image_request(
        {"image_selection": selection, "workflow_key": MOSS_SERENITY_WORKFLOW},
        runtime_bindings,
        None,
    )

    turbo_selection = _selection(MOSS_SERENITY_TURBO_PROFILE)
    turbo_graph = build_moss_serenity_turbo_graph()
    assert _is_moss_image_image_request(
        {"image_selection": turbo_selection, "workflow_key": MOSS_SERENITY_WORKFLOW},
        runtime_bindings,
        turbo_graph,
    )
    assert not _is_moss_image_image_request(
        {"image_selection": turbo_selection, "workflow_key": MOSS_IMAGE_WORKFLOW},
        runtime_bindings,
        turbo_graph,
    )


@pytest.mark.parametrize(
    "live_lora",
    ("alternate-root/lora.safetensors", "moss-dmd/lora.safetensors"),
)
def test_noncanonical_live_turbo_lora_path_is_rejected_by_catalog_and_binding(
    live_lora: str,
) -> None:
    profile = MOSS_SERENITY_TURBO_PROFILE
    capabilities = ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="a" * 64,
        node_classes=tuple(sorted(moss_image_required_nodes(profile))),
        available=True,
        node_input_enums={
            "UNETLoader": {"unet_name": (MOSS_SERENITY_FILENAME,), "weight_dtype": ("default",)},
            "CLIPLoader": {
                "clip_name": (MOSS_SERENITY_ENCODER_FILENAME,),
                "type": ("moss_image",),
            },
            "VAELoader": {"vae_name": ("flux2-vae.safetensors",)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
            "LoraLoaderModelOnly": {"lora_name": (live_lora,)},
        },
        node_inputs={
            **{
                node: tuple(fields)
                for node, fields in MOSS_SERENITY_REQUIRED_NODE_INPUTS.items()
            },
            "LoraLoaderModelOnly": ("model", "lora_name", "strength_model"),
        },
    )
    catalog = ImageCatalogRegistry(capabilities=capabilities).snapshot()
    catalog_turbo = next(item for item in catalog.selections if item.model_id == profile.model_id)
    assert not catalog_turbo.available
    assert catalog_turbo.issues[0].code == "lora_missing"
    selected_adapter_id = profile.dmd_loras[0].adapter_id

    selection = _selection(
        profile,
        settings={
            **profile.defaults,
            "lora_1_id": selected_adapter_id,
            "lora_1_strength": 1.0,
        },
    )
    canonical = main._canonical_moss_image_settings(
        {"generation_settings": selection["settings"]},
        selection,
    )
    with pytest.raises(MossImageWorkflowError, match="profile capability is unavailable") as exc:
        bind_moss_image_graph(
            build_moss_serenity_turbo_graph(),
            selection=selection,
            settings=canonical,
            capabilities=capabilities,
        )
    assert exc.value.code == "lora_missing"
