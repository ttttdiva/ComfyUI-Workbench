from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from generation_studio.comfy import ComfyCapabilities, FakeComfyAdapter
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_workflows import (
    MossImageWorkflowError,
    ensure_builtin_image_workflows,
)
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_CLIP_TYPE,
    MOSS_IMAGE_ENCODER_FILENAME,
    MOSS_IMAGE_ENGINE_ID,
    MOSS_IMAGE_FAMILY_ID,
    MOSS_IMAGE_FILENAME,
    MOSS_IMAGE_MODEL_ID,
    MOSS_IMAGE_PROFILE,
    MOSS_IMAGE_REQUIRED_NODES,
    MOSS_IMAGE_SELECTION_ID,
    MOSS_IMAGE_VAE_FILENAME,
    MOSS_IMAGE_WORKFLOW,
    MOSS_SERENITY_ENCODER_FILENAME,
    MOSS_SERENITY_ENGINE_ID,
    MOSS_SERENITY_FAMILY_ID,
    MOSS_SERENITY_FILENAME,
    MOSS_SERENITY_PROFILE,
    MOSS_SERENITY_PROFILES,
    MOSS_SERENITY_TURBO_MODEL_ID,
    MOSS_SERENITY_TURBO_SELECTION_ID,
    MOSS_SERENITY_VAE_ALIASES,
    MOSS_SERENITY_WORKFLOW,
    MOSS_SNAPREF_PROFILE,
    is_moss_image_selection,
)
from generation_studio.moss_image_workflows import (
    MOSS_IMAGE_RUNTIME_BINDINGS,
    build_moss_image_graph,
)
from generation_studio.workflow import WorkflowRegistry

import apps.worker.runner as worker_runner
from apps.worker.runner import StudioWorker, _is_moss_image_image_request


def _capabilities(
    *,
    unets: tuple[str, ...] = (MOSS_IMAGE_FILENAME,),
    clip_type: tuple[str, ...] = (MOSS_IMAGE_CLIP_TYPE,),
    encoder_values: tuple[str, ...] = (MOSS_IMAGE_ENCODER_FILENAME,),
    vae_values: tuple[str, ...] = (MOSS_IMAGE_VAE_FILENAME,),
    available: bool = True,
    node_classes: tuple[str, ...] | None = None,
) -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="m" * 64,
        node_classes=node_classes or tuple(sorted(MOSS_IMAGE_REQUIRED_NODES)),
        available=available,
        node_input_enums={
            "UNETLoader": {"unet_name": unets, "weight_dtype": ("default",)},
            "CLIPLoader": {
                "clip_name": encoder_values,
                "type": clip_type,
            },
            "VAELoader": {"vae_name": vae_values},
            "KSampler": {
                "sampler_name": ("euler",),
                "scheduler": ("sgm_uniform",),
            },
        },
    )


def _selection() -> dict[str, object]:
    return {
        "engine_id": MOSS_IMAGE_ENGINE_ID,
        "family_id": MOSS_IMAGE_FAMILY_ID,
        "model_id": MOSS_IMAGE_MODEL_ID,
        "image_model_selection_id": MOSS_IMAGE_SELECTION_ID,
        "workflow_binding": {"workflow": MOSS_IMAGE_WORKFLOW},
    }


def _serenity_capabilities(
    *,
    unets: tuple[str, ...] = (MOSS_SERENITY_FILENAME,),
    vaes: tuple[str, ...] = ("flux2-vae.safetensors",),
    loras: tuple[str, ...] = ("moss-serenity-dmd/lora.safetensors",),
) -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="s" * 64,
        node_classes=tuple(sorted(set(MOSS_IMAGE_REQUIRED_NODES) | {"LoraLoaderModelOnly"})),
        available=True,
        node_input_enums={
            "UNETLoader": {"unet_name": unets, "weight_dtype": ("default",)},
            "CLIPLoader": {
                "clip_name": (MOSS_SERENITY_ENCODER_FILENAME,),
                "type": (MOSS_IMAGE_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": vaes},
            "LoraLoaderModelOnly": {"lora_name": loras},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        },
        node_inputs={
            "UNETLoader": ("unet_name", "weight_dtype"),
            "CLIPLoader": ("clip_name", "type", "device"),
            "CLIPTextEncode": ("text", "clip"),
            "VAELoader": ("vae_name",),
            "EmptyFlux2LatentImage": ("width", "height", "batch_size"),
            "SkipLayerGuidanceDiTSimple": (
                "model", "double_layers", "single_layers", "start_percent", "end_percent",
            ),
            "KSampler": (
                "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise",
                "model", "positive", "negative", "latent_image",
            ),
            "VAEDecode": ("samples", "vae"),
            "SaveImage": ("filename_prefix", "images"),
            "LoraLoaderModelOnly": ("model", "lora_name", "strength_model"),
        },
    )


def test_moss_catalog_registers_base_and_dmd_t2i_selections() -> None:
    snapshot = ImageCatalogRegistry(capabilities=_capabilities()).snapshot()
    moss = [item for item in snapshot.selections if item.family_id == MOSS_IMAGE_FAMILY_ID]
    assert len(moss) == 4
    snapref = next(item for item in moss if item.model_id == MOSS_SNAPREF_PROFILE.model_id)
    assert not snapref.available
    assert snapref.max_reference_assets == 4
    assert snapref.supported_attachment_roles == ("reference",)
    selected = next(item for item in moss if item.model_id == MOSS_IMAGE_MODEL_ID)
    family = next(item for item in snapshot.families if item.family_id == MOSS_IMAGE_FAMILY_ID)
    assert family.label == "MOSS-Image"
    assert family.workflow_binding == {"workflow": MOSS_IMAGE_WORKFLOW}
    assert selected.model_id == MOSS_IMAGE_MODEL_ID
    assert selected.image_model_selection_id == MOSS_IMAGE_SELECTION_ID
    assert selected.available
    assert selected.max_input_assets == 0
    assert selected.max_reference_assets == 0
    assert selected.supported_attachment_roles == ()
    assert selected.max_loras == 0
    assert selected.lora_selection_required is False
    assert selected.lora_options == ()
    assert selected.defaults["width"] == 1024
    assert selected.defaults["height"] == 1024
    assert selected.defaults["steps"] == 50
    assert selected.defaults["cfg"] == 3.0
    assert {control.control_id for control in selected.controls} == {
        "width",
        "height",
        "seed",
        "steps",
        "cfg",
        "auto_mosaic_enabled",
    }
    assert selected.quality_availability == {}
    assert selected.structured_capabilities.inpaint_mode == "unsupported"
    assert selected.structured_capabilities.region_layout is False
    assert is_moss_image_selection(
        {
            "engine_id": selected.engine_id,
            "family_id": selected.family_id,
            "model_id": selected.model_id,
            "image_model_selection_id": selected.image_model_selection_id,
            "workflow_binding": {"workflow": MOSS_IMAGE_WORKFLOW},
        }
    )
    dmd = next(item for item in moss if item.model_id != MOSS_IMAGE_MODEL_ID)
    assert dmd.available
    assert dmd.defaults["steps"] == 8
    assert dmd.defaults["cfg"] == 1.0
    dmd_controls = {control.control_id: control for control in dmd.controls}
    assert dmd_controls["steps"].minimum == dmd_controls["steps"].maximum == 8
    assert dmd_controls["cfg"].minimum == dmd_controls["cfg"].maximum == 1.0
    assert dmd.max_loras == 1
    assert dmd.lora_selection_required is True
    assert dmd.lora_options == ()


def test_moss_serenity_catalog_exposes_full_and_turbo_with_live_vae_alias() -> None:
    snapshot = ImageCatalogRegistry(capabilities=_serenity_capabilities()).snapshot()
    serenity = [item for item in snapshot.selections if item.family_id == MOSS_SERENITY_FAMILY_ID]
    assert len(serenity) == len(MOSS_SERENITY_PROFILES) == 2
    full = next(item for item in serenity if item.model_id == MOSS_SERENITY_PROFILE.model_id)
    turbo = next(item for item in serenity if item.model_id == MOSS_SERENITY_TURBO_MODEL_ID)
    assert full.available
    assert full.defaults["steps"] == 50
    assert full.defaults["cfg"] == 4.0
    assert full.defaults["width"] == 1920
    assert full.defaults["height"] == 1088
    assert full.defaults["negative_prompt"] == "bad ugly blurry"
    full_controls = {item.control_id: item for item in full.controls}
    assert set(full_controls) >= {"width", "height", "seed", "steps", "cfg"}
    assert full_controls["width"].default == 1920
    assert full_controls["height"].default == 1088
    assert turbo.available
    assert turbo.defaults["width"] == 1584
    assert turbo.defaults["height"] == 1776
    turbo_controls = {item.control_id: item for item in turbo.controls}
    assert turbo_controls["width"].default == 1584
    assert turbo_controls["height"].default == 1776
    assert turbo.lora_selection_required is True
    assert turbo.max_loras == 1
    assert len(turbo.lora_options) == 1
    assert turbo.lora_options[0].default_strength == 1.0
    family = next(item for item in snapshot.families if item.family_id == MOSS_SERENITY_FAMILY_ID)
    assert family.workflow_binding == {"workflow": MOSS_SERENITY_WORKFLOW}
    assert is_moss_image_selection(
        {
            "engine_id": MOSS_SERENITY_ENGINE_ID,
            "family_id": MOSS_SERENITY_FAMILY_ID,
            "model_id": turbo.model_id,
            "image_model_selection_id": MOSS_SERENITY_TURBO_SELECTION_ID,
            "workflow_binding": {"workflow": MOSS_SERENITY_WORKFLOW},
        }
    )
    assert MOSS_SERENITY_VAE_ALIASES[1] == "flux2-vae.safetensors"


@pytest.mark.parametrize(
    "loras",
    ((), ("moss-dmd/lora.safetensors",)),
)
def test_moss_serenity_turbo_fails_closed_without_canonical_base_dmd_lora(
    loras: tuple[str, ...],
) -> None:
    capabilities = _serenity_capabilities(loras=loras)
    snapshot = ImageCatalogRegistry(capabilities=capabilities).snapshot()
    turbo = next(item for item in snapshot.selections if item.model_id == MOSS_SERENITY_TURBO_MODEL_ID)
    assert not turbo.available
    assert turbo.issues[0].code == "lora_missing"
    assert "MOSS-Image Base" in turbo.issues[0].message


def test_moss_serenity_catalog_fails_closed_when_native_input_schema_is_missing() -> None:
    capabilities = _serenity_capabilities()
    node_inputs = dict(capabilities.node_inputs)
    node_inputs["SkipLayerGuidanceDiTSimple"] = tuple(
        field
        for field in node_inputs["SkipLayerGuidanceDiTSimple"]
        if field != "single_layers"
    )
    snapshot = ImageCatalogRegistry(
        capabilities=replace(capabilities, node_inputs=node_inputs)
    ).snapshot()
    full = next(item for item in snapshot.selections if item.model_id == MOSS_SERENITY_PROFILE.model_id)
    assert not full.available
    assert full.issues[0].code == "workflow_unavailable"
    assert "single_layers" in full.issues[0].message


def test_moss_serenity_catalog_fails_closed_when_native_enum_is_missing() -> None:
    capabilities = _serenity_capabilities()
    enums = dict(capabilities.node_input_enums)
    enums["UNETLoader"] = {"unet_name": (MOSS_SERENITY_FILENAME,), "weight_dtype": ()}
    snapshot = ImageCatalogRegistry(
        capabilities=replace(capabilities, node_input_enums=enums)
    ).snapshot()
    full = next(item for item in snapshot.selections if item.model_id == MOSS_SERENITY_PROFILE.model_id)
    assert not full.available
    assert full.issues[0].code == "workflow_unavailable"
    assert "weight_dtype=default" in full.issues[0].message


def test_moss_resolve_pins_profile_defaults_and_rejects_unbound_controls() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    resolved = registry.resolve(MOSS_IMAGE_SELECTION_ID)
    assert resolved.settings["steps"] == 50
    assert resolved.settings["cfg"] == 3.0
    assert resolved.workflow_binding == {"workflow": MOSS_IMAGE_WORKFLOW}
    assert resolved.max_input_assets == 0
    with pytest.raises(ValueError, match="unsupported control"):
        registry.resolve(
            {
                "image_model_selection_id": MOSS_IMAGE_SELECTION_ID,
                "generation_settings": {"denoise": 0.5},
            }
        )


def test_moss_missing_live_file_is_model_missing_for_that_selection_only() -> None:
    snapshot = ImageCatalogRegistry(
        capabilities=_capabilities(unets=("unrelated.safetensors",))
    ).snapshot()
    moss = next(item for item in snapshot.selections if item.family_id == MOSS_IMAGE_FAMILY_ID)
    assert not moss.available
    assert moss.issues[0].code == "model_missing"
    assert "Anima" not in moss.issues[0].message


def test_moss_catalog_does_not_use_anima_checkpoint_kind() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    entry = next(item for item in registry._entries if item.selection_id == MOSS_IMAGE_SELECTION_ID)
    assert entry.kind == "comfy_moss_image"
    assert entry.kind not in {"comfy_anima", "comfy_checkpoint"}
    assert entry.model_key == MOSS_IMAGE_PROFILE.model_key


def test_ensure_builtin_image_workflows_routes_exact_moss_key_and_rejects_compact() -> None:
    record = asyncio.run(
        ensure_builtin_image_workflows(WorkflowRegistry(), family_id=MOSS_IMAGE_WORKFLOW)
    )
    assert record.definition.name.startswith("Generation Studio MOSS-Image")
    with pytest.raises(MossImageWorkflowError):
        asyncio.run(
            ensure_builtin_image_workflows(WorkflowRegistry(), family_id="builtin-moss-image")
        )
    with pytest.raises(MossImageWorkflowError):
        asyncio.run(
            ensure_builtin_image_workflows(WorkflowRegistry(), family_id="prefix_moss_suffix")
        )


@pytest.mark.asyncio
async def test_worker_moss_bind_does_not_take_anima_path(monkeypatch: pytest.MonkeyPatch) -> None:
    anima_called = False

    def _anima_must_not_run(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal anima_called
        anima_called = True
        raise AssertionError("Anima binder must not run for a MOSS-Image request")

    monkeypatch.setattr(worker_runner, "_bind_anima_image_graph", _anima_must_not_run)
    adapter = FakeComfyAdapter(
        unet_names=(MOSS_IMAGE_FILENAME,),
        sampler_names=("euler",),
        scheduler_names=("sgm_uniform",),
        extra_node_classes=tuple(MOSS_IMAGE_REQUIRED_NODES),
        extra_node_input_enums={
            "CLIPLoader": {
                "clip_name": (MOSS_IMAGE_ENCODER_FILENAME,),
                "type": (MOSS_IMAGE_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (MOSS_IMAGE_VAE_FILENAME,)},
        },
    )
    worker = object.__new__(StudioWorker)
    worker.adapter = adapter
    request = {
        "image_selection": _selection(),
        "workflow_key": MOSS_IMAGE_WORKFLOW,
        "generation_settings": {"positive_prompt": "a lantern", "steps": 50, "cfg": 3.0},
        "input_asset_ids": [],
    }
    graph = build_moss_image_graph()
    assert _is_moss_image_image_request(request, MOSS_IMAGE_RUNTIME_BINDINGS, graph)
    bound = await worker._bind_image_graph(
        graph,
        request,
        runtime_bindings=MOSS_IMAGE_RUNTIME_BINDINGS,
    )
    assert anima_called is False
    assert bound["2"]["inputs"]["type"] == "moss_image"
    assert bound["7"]["class_type"] == "SkipLayerGuidanceDiTSimple"
    assert bound["8"]["inputs"]["steps"] == 50
    assert bound["8"]["inputs"]["cfg"] == 3.0
    assert bound["1"]["inputs"]["unet_name"] == MOSS_IMAGE_FILENAME
