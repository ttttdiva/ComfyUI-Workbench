from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from generation_studio.comfy import (
    ComfyCapabilities,
    FakeComfyAdapter,
    comfy_checkpoint_model_id,
    comfy_checkpoint_name_for_model,
)
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_quality import default_controlnet_model_id
from generation_studio.image_semantics import (
    ImageCharacterPrompt,
    ImageGenerationSemantics,
)
from generation_studio.image_workflows import (
    ANIMA_REFERENCE_PATCH_ID,
    ANIMA_RUNTIME_BINDINGS,
    SDXL_RUNTIME_BINDINGS,
    ImageWorkflowBindingError,
    bind_anima_image_graph,
    bind_image_execution_graph,
    build_anima_image_graph,
    build_sdxl_image_graph,
)

from apps.worker.runner import StudioWorker


def _fixture() -> tuple[ImageCatalogRegistry, object, object]:
    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=True)
    selection = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    resolved = registry.resolve(selection.image_model_selection_id, capabilities=capabilities)
    return registry, capabilities, resolved


def _regional_fixture() -> tuple[object, object]:
    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        extra_node_classes=("ConditioningSetAreaPercentage", "ConditioningCombine"),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=True)
    selected = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    return capabilities, registry.resolve(selected.image_model_selection_id, capabilities=capabilities)


def test_binder_chains_multiple_loras_by_opaque_adapter_id() -> None:
    from generation_studio.comfy import comfy_lora_adapter_id

    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        lora_names=("characters/hero.safetensors", "styles/ink.safetensors"),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities)
    public = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    selection = registry.resolve(public.image_model_selection_id, capabilities=capabilities)
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=selection,
        capabilities=capabilities,
        settings={
            "lora_1_id": comfy_lora_adapter_id("characters/hero.safetensors"),
            "lora_1_strength": 0.8,
            "lora_2_id": comfy_lora_adapter_id("styles/ink.safetensors"),
            "lora_2_strength": 1.15,
        },
    )
    first = graph["__studio_image_lora_1"]
    second = graph["__studio_image_lora_2"]
    assert first == {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["1", 0], "lora_name": "characters/hero.safetensors", "strength_model": 0.8},
    }
    assert second["inputs"] == {
        "model": ["__studio_image_lora_1", 0],
        "lora_name": "styles/ink.safetensors",
        "strength_model": 1.15,
    }
    assert graph["5"]["inputs"]["model"] == ["__studio_image_lora_2", 0]


@pytest.mark.parametrize("enabled", (None, True, False))
def test_generic_sdxl_lora_enabled_flag_preserves_legacy_default_and_off_chain(
    enabled: bool | None,
) -> None:
    from generation_studio.comfy import comfy_lora_adapter_id

    adapter_name = "styles/ink.safetensors"
    adapter_id = comfy_lora_adapter_id(adapter_name)
    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        lora_names=(adapter_name,),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities)
    public = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    selection = registry.resolve(public.image_model_selection_id, capabilities=capabilities)
    settings: dict[str, object] = {"lora_1_id": adapter_id, "lora_1_strength": 0.8}
    if enabled is not None:
        settings["lora_1_enabled"] = enabled
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=selection,
        capabilities=capabilities,
        settings=settings,
    )
    if enabled is False:
        assert "__studio_image_lora_1" not in graph
        assert graph["5"]["inputs"]["model"] == ["1", 0]
    else:
        assert graph["__studio_image_lora_1"]["inputs"]["lora_name"] == adapter_name
        assert graph["5"]["inputs"]["model"] == ["__studio_image_lora_1", 0]


def test_generic_sdxl_lora_enabled_flag_is_strict_boolean() -> None:
    from generation_studio.comfy import comfy_lora_adapter_id

    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        lora_names=("styles/ink.safetensors",),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities)
    public = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    selection = registry.resolve(public.image_model_selection_id, capabilities=capabilities)
    with pytest.raises(ImageWorkflowBindingError, match="enabled flag"):
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=selection,
            capabilities=capabilities,
            settings={
                "lora_1_id": comfy_lora_adapter_id("styles/ink.safetensors"),
                "lora_1_enabled": 1,
            },
        )


def test_binder_preserves_windows_lora_enum_spelling_for_comfy() -> None:
    from generation_studio.comfy import comfy_lora_adapter_id

    raw_enum = r"characters\hero.safetensors"
    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        lora_names=(raw_enum,),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities)
    public = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    selection = registry.resolve(public.image_model_selection_id, capabilities=capabilities)
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=selection,
        capabilities=capabilities,
        settings={"lora_1_id": comfy_lora_adapter_id("characters/hero.safetensors")},
    )

    assert graph["__studio_image_lora_1"]["inputs"]["lora_name"] == raw_enum


def test_binder_rejects_stale_lora_id_without_fallback() -> None:
    _registry, capabilities, selection = _fixture()
    capabilities = replace(
        capabilities,
        node_classes=tuple(capabilities.node_classes) + ("LoraLoaderModelOnly",),
        node_input_enums={**capabilities.node_input_enums, "LoraLoaderModelOnly": {"lora_name": ("styles/live.safetensors",)}},
    )
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=selection,
            capabilities=capabilities,
            settings={"lora_1_id": "wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "lora_1_strength": 1.0},
        )
    assert error.value.code == "lora_missing"


def test_standard_builtin_graph_has_only_required_nodes_and_runtime_bindings() -> None:
    graph = build_sdxl_image_graph()
    assert {node["class_type"] for node in graph.values()} == {
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }
    assert set(SDXL_RUNTIME_BINDINGS) >= {"checkpoint", "positive_prompt", "negative_prompt", "width", "height", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"}
    assert all("Impact" not in node["class_type"] for node in graph.values())


def test_binder_applies_exact_selection_and_declared_settings_only() -> None:
    _registry, capabilities, selection = _fixture()
    original = build_sdxl_image_graph()
    graph = bind_image_execution_graph(
        original,
        selection=selection,
        capabilities=capabilities,
        runtime_bindings=SDXL_RUNTIME_BINDINGS,
        settings={
            "positive_prompt": "a quiet room",
            "negative_prompt": "blurry",
            "width": 768,
            "height": 768,
            "seed": 42,
            "steps": 20,
            "cfg": 6.5,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "size_preset_id": "custom",
            "accept_metered_generation": False,
        },
    )
    assert graph["1"]["inputs"]["ckpt_name"] == "foo/model.safetensors"
    assert graph["2"]["inputs"]["text"] == "a quiet room"
    assert graph["3"]["inputs"]["text"] == "blurry"
    assert graph["4"]["inputs"]["width"] == 768 and graph["4"]["inputs"]["height"] == 768
    assert graph["5"]["inputs"]["seed"] == 42 and graph["5"]["inputs"]["steps"] == 20
    assert original["1"]["inputs"]["ckpt_name"] != graph["1"]["inputs"]["ckpt_name"]
    assert graph["7"]["inputs"]["filename_prefix"].startswith("codex_validation/")


def test_binder_rejects_unknown_controls_and_checkpoint_disappearance_without_fallback() -> None:
    _registry, capabilities, selection = _fixture()
    with pytest.raises(ImageWorkflowBindingError):
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=selection,
            capabilities=capabilities,
            settings={"raw_graph": {"1": {}}},
        )
    disappeared = replace(capabilities, node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": ("other.safetensors",)}})
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(build_sdxl_image_graph(), selection=selection, capabilities=disappeared)
    assert error.value.code == "model_missing"


def test_checkpoint_binding_preserves_provider_enum_separator() -> None:
    """Opaque IDs normalize safely, while Windows Comfy receives its raw enum."""

    from generation_studio.comfy import ComfyCapabilities

    raw_checkpoint = r"anime\animagineXLV3_v30.safetensors"
    capabilities = ComfyCapabilities(
        server_version="runtime",
        object_info_hash="a" * 64,
        node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": (raw_checkpoint,)}},
    )
    model_id = comfy_checkpoint_model_id(raw_checkpoint)
    assert comfy_checkpoint_name_for_model(model_id, capabilities) == raw_checkpoint


def test_checkpoint_binding_fails_closed_for_unavailable_or_malformed_inventory() -> None:
    from generation_studio.comfy import ComfyCapabilities

    raw_checkpoint = r"anime\animagineXLV3_v30.safetensors"
    model_id = comfy_checkpoint_model_id(raw_checkpoint)
    unavailable = ComfyCapabilities(
        server_version="runtime",
        object_info_hash="a" * 64,
        available=False,
        node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": (raw_checkpoint,)}},
    )
    assert comfy_checkpoint_name_for_model(model_id, unavailable) is None
    malformed = ComfyCapabilities(
        server_version="runtime",
        object_info_hash="a" * 64,
        node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": 1}},
    )
    assert comfy_checkpoint_name_for_model(model_id, malformed) is None


def test_standard_generation_does_not_require_impact_pack() -> None:
    _registry, capabilities, selection = _fixture()
    graph = bind_image_execution_graph(build_sdxl_image_graph(), selection=selection, capabilities=capabilities)
    assert graph["7"]["class_type"] == "SaveImage"


@pytest.mark.parametrize("party_size", (1, 2, 3))
def test_local_regional_graph_preserves_order_and_default_regions(party_size: int) -> None:
    capabilities, selection = _regional_fixture()
    semantics = ImageGenerationSemantics(
        characters=tuple(
            ImageCharacterPrompt(prompt=f"character-{index}")
            for index in range(party_size)
        )
    )
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=selection,
        capabilities=capabilities,
        semantics=semantics,
        settings={"positive_prompt": "shared scene", "negative_prompt": "shared negative"},
    )

    regional_encoders = [
        node
        for node in graph.values()
        if node["class_type"] == "CLIPTextEncode"
        and node["inputs"]["text"].startswith("character-")
    ]
    assert [node["inputs"]["text"] for node in regional_encoders] == [
        f"character-{index}" for index in range(party_size)
    ]
    areas = [
        node
        for node in graph.values()
        if node["class_type"] == "ConditioningSetAreaPercentage"
    ]
    assert [node["inputs"]["x"] for node in areas] == pytest.approx(
        [index / party_size for index in range(party_size)], abs=1e-6
    )
    assert [node["inputs"]["width"] for node in areas] == pytest.approx(
        [1 / party_size for _ in range(party_size)], abs=1e-6
    )
    combines = [
        node
        for node in graph.values()
        if node["class_type"] == "ConditioningCombine"
    ]
    assert len(combines) == party_size
    assert graph["5"]["inputs"]["negative"] == ["3", 0]
    assert graph["5"]["inputs"]["positive"][0] == str(7 + party_size * 3)


def test_local_regional_graph_keeps_slot_negatives_in_matching_regions() -> None:
    capabilities, selection = _regional_fixture()
    semantics = ImageGenerationSemantics(
        characters=(
            ImageCharacterPrompt(prompt="left", negative_prompt="left-negative"),
            ImageCharacterPrompt(prompt="middle", negative_prompt=""),
            ImageCharacterPrompt(prompt="right", negative_prompt="right-negative"),
        )
    )
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=selection,
        capabilities=capabilities,
        semantics=semantics,
    )

    negative_areas = [
        node
        for node in graph.values()
        if node["class_type"] == "ConditioningSetAreaPercentage"
        and node["inputs"]["conditioning"][0] in {
            node_id
            for node_id, value in graph.items()
            if value["class_type"] == "CLIPTextEncode"
            and value["inputs"]["text"] in {"left-negative", "right-negative"}
        }
    ]
    assert [node["inputs"]["x"] for node in negative_areas] == pytest.approx([0.0, 2 / 3], abs=1e-6)
    assert [node["inputs"]["width"] for node in negative_areas] == pytest.approx([1 / 3, 1 / 3], abs=1e-6)
    negative_texts = [
        node["inputs"]["text"]
        for node in graph.values()
        if node["class_type"] == "CLIPTextEncode"
        and node["inputs"]["text"] in {"left-negative", "right-negative"}
    ]
    assert negative_texts == ["left-negative", "right-negative"]
    assert graph["5"]["inputs"]["negative"] != ["3", 0]


def test_local_regional_graph_prefers_full_canvas_mask_capability() -> None:
    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        extra_node_classes=("ConditioningSetMask", "SolidMask", "MaskComposite", "ConditioningCombine"),
    )
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities)
    public = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    selection = registry.resolve(public.image_model_selection_id, capabilities=capabilities)
    semantics = ImageGenerationSemantics(
        characters=(
            ImageCharacterPrompt(prompt="left", negative_prompt="left-negative"),
            ImageCharacterPrompt(prompt="right"),
        )
    )

    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=selection,
        capabilities=capabilities,
        semantics=semantics,
        settings={"width": 1536, "height": 1024, "seed": 777},
    )

    assert not any(node["class_type"] == "ConditioningSetAreaPercentage" for node in graph.values())
    mask_nodes = [node for node in graph.values() if node["class_type"] == "ConditioningSetMask"]
    assert len(mask_nodes) == 3
    assert all(node["inputs"]["set_cond_area"] == "default" for node in mask_nodes)
    assert all(node["inputs"]["strength"] == pytest.approx(1.25) for node in mask_nodes)
    blank_mask = next(node for node in graph.values() if node["class_type"] == "SolidMask" and node["inputs"]["value"] == 0.0)
    assert blank_mask["inputs"] == {"value": 0.0, "width": 1536, "height": 1024}
    assert graph["5"]["inputs"]["seed"] == 777
    assert graph["5"]["inputs"]["positive"] != ["2", 0]
    assert graph["5"]["inputs"]["negative"] != ["3", 0]


def test_local_regional_graph_rejects_regional_inpaint_combination_stably() -> None:
    capabilities, selection = _regional_fixture()
    semantics = {
        "characters": [{"prompt": "left"}],
        "inpaint": {
            "asset_id": "ast_source_0001",
            "mask_asset_id": "ast_mask_0001",
        },
    }
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=selection,
            capabilities=capabilities,
            semantics=semantics,
            source_image_name="source.png",
            mask_image_name="mask.png",
            source_dimensions=(64, 64),
            mask_dimensions=(64, 64),
        )
    assert error.value.code == "unsupported_feature_combination"
    assert str(error.value) == "regional character conditioning cannot be combined with local inpainting"


def test_local_regional_graph_requires_both_conditioning_nodes() -> None:
    _registry, capabilities, selection = _fixture()
    semantics = ImageGenerationSemantics(
        characters=(ImageCharacterPrompt(prompt="left"),)
    )
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=selection,
            capabilities=capabilities,
            semantics=semantics,
        )
    assert error.value.code == "required_node_missing"


@pytest.mark.asyncio
async def test_worker_passes_structured_characters_to_server_owned_binder() -> None:
    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        extra_node_classes=("ConditioningSetAreaPercentage", "ConditioningCombine"),
    )
    capabilities = await adapter.capabilities()
    registry = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=True)
    selected = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    worker = object.__new__(StudioWorker)
    worker.adapter = adapter
    graph = await worker._bind_image_graph(
        build_sdxl_image_graph(),
        {
            "image_selection": {
                "image_model_selection_id": selected.image_model_selection_id,
                "model_id": selected.model_id,
                "settings": {},
            },
            "image_semantics": {
                "characters": [
                    {"prompt": "left"},
                    {"prompt": "right"},
                ],
            },
            "input_asset_ids": [],
        },
        runtime_bindings=SDXL_RUNTIME_BINDINGS,
    )
    assert any(node["class_type"] == "ConditioningSetAreaPercentage" for node in graph.values())
    assert graph["5"]["inputs"]["positive"] != ["2", 0]


@pytest.mark.asyncio
async def test_worker_binder_allows_staged_pose_controlnet_reference() -> None:
    checkpoint = "foo/model.safetensors"
    node_classes = (
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
        "LoadImage",
        "ControlNetLoader",
        "ControlNetApplyAdvanced",
    )
    node_inputs = {
        "CheckpointLoaderSimple": ("ckpt_name",),
        "CLIPTextEncode": ("text", "clip"),
        "EmptyLatentImage": ("width", "height", "batch_size"),
        "KSampler": ("model", "positive", "negative", "latent_image", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"),
        "VAEDecode": ("samples", "vae"),
        "SaveImage": ("filename_prefix", "images"),
        "LoadImage": ("image",),
        "ControlNetLoader": ("control_net_name",),
        "ControlNetApplyAdvanced": ("positive", "negative", "control_net", "image", "strength", "start_percent", "end_percent", "vae"),
    }
    capabilities = ComfyCapabilities(
        server_version="fixture",
        object_info_hash="f" * 64,
        node_classes=node_classes,
        node_inputs=node_inputs,
        node_input_enums={
            "CheckpointLoaderSimple": {"ckpt_name": (checkpoint,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("normal",)},
            "ControlNetLoader": {"control_net_name": ("control/CN-anytest4_illustrious2_A.safetensors",)},
        },
    )

    async def capabilities_for_test():
        return capabilities

    worker = object.__new__(StudioWorker)
    worker.adapter = SimpleNamespace(capabilities=capabilities_for_test)
    model_id = comfy_checkpoint_model_id(checkpoint)
    controlnet_id = default_controlnet_model_id(capabilities)
    assert controlnet_id is not None
    graph = await worker._bind_image_graph(
        build_sdxl_image_graph(),
        {
            "image_selection": {
                "executor_kind": "comfy",
                "image_model_selection_id": "ims_pose_fixture",
                "engine_id": "ien_pose_fixture",
                "family_id": "ifm_pose_fixture",
                "model_id": model_id,
                "provider_model_id": checkpoint,
                "settings": {
                    "controlnet_enabled": True,
                    "controlnet_model_id": controlnet_id,
                    "controlnet_preprocessor": "none",
                },
            },
            "image_semantics": {"characters": [], "preserve_character_order": True, "vibes": []},
            "input_asset_ids": ["ast_pose_fixture"],
            "attachment_roles": {"ast_pose_fixture": "pose_structure"},
        },
        runtime_bindings=SDXL_RUNTIME_BINDINGS,
        reference_image_name="generation_studio_pose_structure_fixture.png",
    )
    assert any(
        node["class_type"] == "LoadImage"
        and node["inputs"]["image"] == "generation_studio_pose_structure_fixture.png"
        for node in graph.values()
    )
    assert any(node["class_type"] == "ControlNetApplyAdvanced" for node in graph.values())


def _anima_capabilities() -> object:
    from generation_studio.comfy import ComfyCapabilities

    nodes = ("UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage")
    inputs = {
        "UNETLoader": ("unet_name", "weight_dtype"),
        "CLIPLoader": ("clip_name", "type", "device"),
        "VAELoader": ("vae_name",),
        "CLIPTextEncode": ("clip", "text"),
        "EmptyLatentImage": ("width", "height", "batch_size"),
        "KSampler": ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "model", "positive", "negative", "latent_image"),
        "VAEDecode": ("samples", "vae"),
        "SaveImage": ("images", "filename_prefix"),
    }
    enums = {
        "UNETLoader": {"unet_name": ("animaCatTower_v01.safetensors",)},
        "CLIPLoader": {"clip_name": ("qwen_3_06b_base.safetensors",), "type": ("stable_diffusion",), "device": ("default", "cpu")},
        "VAELoader": {"vae_name": ("qwen_image_vae.safetensors",)},
        "KSampler": {"sampler_name": ("er_sde", "euler"), "scheduler": ("simple", "normal")},
    }
    return ComfyCapabilities("runtime", "a" * 64, nodes, ("animaCatTower_v01.safetensors", "qwen_3_06b_base.safetensors", "qwen_image_vae.safetensors"), True, inputs, enums)


def test_anima_cat_tower_graph_binds_all_local_model_parts() -> None:
    capabilities = _anima_capabilities()
    graph = bind_anima_image_graph(
        build_anima_image_graph(),
        selection={
            "executor_kind": "comfy",
            "image_model_selection_id": "ims_anima_test",
            "model_id": "imd_anima_test",
            "provider_model_id": "animaCatTower_v01.safetensors",
            "settings": {},
        },
        capabilities=capabilities,
        runtime_bindings=ANIMA_RUNTIME_BINDINGS,
        settings={"positive_prompt": "a clean cat tower studio", "negative_prompt": "blurry", "width": 768, "height": 640, "steps": 4, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple", "seed": 7, "denoise": 1.0, "size_preset_id": "custom"},
    )
    assert graph["1"]["inputs"]["unet_name"] == "animaCatTower_v01.safetensors"
    assert graph["2"]["inputs"] == {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}
    assert graph["3"]["inputs"]["vae_name"] == "qwen_image_vae.safetensors"
    assert graph["4"]["inputs"]["text"] == "a clean cat tower studio"
    assert graph["6"]["inputs"]["width"] == 768 and graph["6"]["inputs"]["height"] == 640
    assert graph["7"]["inputs"]["steps"] == 4 and graph["7"]["inputs"]["sampler_name"] == "euler"
    assert graph["9"]["inputs"]["filename_prefix"].startswith("codex_validation/generation_studio_anima")


@pytest.mark.parametrize("enabled", (True, False))
def test_generic_anima_lora_enabled_flag_controls_model_chain(enabled: bool) -> None:
    from generation_studio.comfy import comfy_lora_adapter_id

    adapter_name = "styles/anima.safetensors"
    capabilities = _anima_capabilities()
    capabilities = replace(
        capabilities,
        node_classes=tuple(capabilities.node_classes) + ("LoraLoaderModelOnly",),
        node_input_enums={
            **capabilities.node_input_enums,
            "LoraLoaderModelOnly": {"lora_name": (adapter_name,)},
        },
    )
    graph = bind_anima_image_graph(
        build_anima_image_graph(),
        selection={
            "executor_kind": "comfy",
            "image_model_selection_id": "ims_anima_test",
            "model_id": "imd_anima_test",
            "provider_model_id": "animaCatTower_v01.safetensors",
            "settings": {},
        },
        capabilities=capabilities,
        settings={
            "lora_1_id": comfy_lora_adapter_id(adapter_name),
            "lora_1_strength": 0.8,
            "lora_1_enabled": enabled,
        },
    )
    if enabled:
        assert graph["__studio_image_lora_1"]["inputs"]["lora_name"] == adapter_name
        assert graph["7"]["inputs"]["model"] == ["__studio_image_lora_1", 0]
    else:
        assert "__studio_image_lora_1" not in graph
        assert graph["7"]["inputs"]["model"] == ["1", 0]


def test_anima_lllite_reference_injects_patch_and_staged_image_only_when_requested() -> None:
    capabilities = _anima_capabilities()
    capabilities = replace(
        capabilities,
        node_classes=tuple(capabilities.node_classes) + ("LoadImage", "ModelPatchLoader", "AnimaLLLiteApply"),
        node_inputs={
            **capabilities.node_inputs,
            "LoadImage": ("image",),
            "ModelPatchLoader": ("name",),
            "AnimaLLLiteApply": ("model", "model_patch", "image", "strength", "start_percent", "end_percent", "mask"),
        },
        node_input_enums={
            **capabilities.node_input_enums,
            "ModelPatchLoader": {"name": ("anima-lllite-any-test-like-v2.safetensors",)},
        },
    )
    graph = bind_anima_image_graph(
        build_anima_image_graph(),
        selection={
            "executor_kind": "comfy",
            "image_model_selection_id": "ims_anima_test",
            "model_id": "imd_anima_test",
            "provider_model_id": "animaCatTower_v01.safetensors",
            "settings": {},
        },
        capabilities=capabilities,
        runtime_bindings=ANIMA_RUNTIME_BINDINGS,
        settings={"reference_mode": "anima_lllite", "reference_patch_id": ANIMA_REFERENCE_PATCH_ID},
        reference_image_name="generation_studio_anima_reference_test.png",
    )
    assert graph["10"] == {"class_type": "LoadImage", "inputs": {"image": "generation_studio_anima_reference_test.png"}}
    assert graph["11"] == {"class_type": "ModelPatchLoader", "inputs": {"name": "anima-lllite-any-test-like-v2.safetensors"}}
    assert graph["12"]["class_type"] == "AnimaLLLiteApply"
    assert graph["12"]["inputs"]["model_patch"] == ["11", 0]
    assert graph["7"]["inputs"]["model"] == ["12", 0]


def test_anima_lllite_reference_fails_closed_when_patch_capability_is_missing() -> None:
    base = _anima_capabilities()
    capabilities = replace(base, node_classes=tuple(base.node_classes) + ("LoadImage", "ModelPatchLoader", "AnimaLLLiteApply"))
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_anima_image_graph(
            build_anima_image_graph(),
            selection={
                "executor_kind": "comfy",
                "image_model_selection_id": "ims_anima_test",
                "model_id": "imd_anima_test",
                "provider_model_id": "animaCatTower_v01.safetensors",
                "settings": {},
            },
            capabilities=capabilities,
            settings={"reference_mode": "anima_lllite"},
            reference_image_name="generation_studio_anima_reference_test.png",
        )
    assert error.value.code == "unsupported_reference_mode"


@pytest.mark.asyncio
async def test_worker_refreshes_stale_lora_capabilities_before_binding() -> None:
    from generation_studio.comfy import comfy_lora_adapter_id

    options = {"checkpoint_names": ("foo/model.safetensors",), "sampler_names": ("euler",), "scheduler_names": ("normal",)}
    stale = await FakeComfyAdapter(**options).capabilities()
    fresh = await FakeComfyAdapter(**options, lora_names=("new.safetensors",)).capabilities()
    registry = ImageCatalogRegistry(capabilities=fresh)
    selected = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")

    class Adapter:
        invalidated = False

        def invalidate_capabilities(self):
            self.invalidated = True

        async def capabilities(self):
            return fresh if self.invalidated else stale

    worker = object.__new__(StudioWorker)
    worker.adapter = Adapter()
    graph = await worker._bind_image_graph(
        build_sdxl_image_graph(),
        {"image_selection": {"image_model_selection_id": selected.image_model_selection_id,
                             "model_id": selected.model_id,
                             "settings": {"lora_1_id": comfy_lora_adapter_id("new.safetensors")}},
         "input_asset_ids": []},
        runtime_bindings=SDXL_RUNTIME_BINDINGS,
    )
    assert worker.adapter.invalidated
    assert graph["__studio_image_lora_1"]["inputs"]["lora_name"] == "new.safetensors"
