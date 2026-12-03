from __future__ import annotations

import asyncio
import copy
from dataclasses import replace

import pytest
from generation_studio.comfy import ComfyCapabilities, comfy_lora_adapter_id
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_ENGINE_ID,
    FLUX3_KLEIN_FAMILY_ID,
)
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_CLIP_TYPE,
    MOSS_IMAGE_DMD_PROFILE,
    MOSS_IMAGE_ENCODER_FILENAME,
    MOSS_IMAGE_ENGINE_ID,
    MOSS_IMAGE_FAMILY_ID,
    MOSS_IMAGE_FILENAME,
    MOSS_IMAGE_MODEL_ID,
    MOSS_IMAGE_REQUIRED_NODES,
    MOSS_IMAGE_SELECTION_ID,
    MOSS_IMAGE_VAE_FILENAME,
    MOSS_IMAGE_WORKFLOW,
    MOSS_SERENITY_ENCODER_FILENAME,
    MOSS_SERENITY_ENGINE_ID,
    MOSS_SERENITY_FAMILY_ID,
    MOSS_SERENITY_FILENAME,
    MOSS_SERENITY_PROFILE,
    MOSS_SERENITY_REQUIRED_NODE_INPUTS,
    MOSS_SERENITY_TURBO_MODEL_ID,
    MOSS_SERENITY_TURBO_PROFILE,
    MOSS_SERENITY_TURBO_SELECTION_ID,
    MOSS_SERENITY_WORKFLOW,
    MOSS_SNAPREF_ADAPTER,
    MOSS_SNAPREF_NODE,
    MOSS_SNAPREF_PROFILE,
    moss_image_required_nodes,
)
from generation_studio.moss_image_readiness import (
    BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID,
    all_expectations,
    expectation_for_profile,
)
from generation_studio.moss_image_workflows import (
    MOSS_IMAGE_RUNTIME_BINDINGS,
    MossImageWorkflowError,
    bind_moss_image_graph,
    build_moss_image_graph,
    build_moss_serenity_graph,
    build_moss_serenity_turbo_graph,
    builtin_moss_image_workflow_definition,
    ensure_builtin_moss_image_workflow,
    validate_moss_image_graph,
    validate_moss_serenity_graph,
    validate_moss_serenity_turbo_graph,
)
from generation_studio.workflow import WorkflowRegistry


def _capabilities(*, clip_type: tuple[str, ...] = (MOSS_IMAGE_CLIP_TYPE,)) -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="m" * 64,
        node_classes=tuple(sorted(MOSS_IMAGE_REQUIRED_NODES)),
        node_input_enums={
            "UNETLoader": {"unet_name": (MOSS_IMAGE_FILENAME,)},
            "CLIPLoader": {
                "clip_name": (MOSS_IMAGE_ENCODER_FILENAME,),
                "type": clip_type,
            },
            "VAELoader": {"vae_name": (MOSS_IMAGE_VAE_FILENAME,)},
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


def test_snapref_moss_binds_ordered_pixels_masks_and_weights() -> None:
    profile = MOSS_SNAPREF_PROFILE
    capabilities = replace(
        _capabilities(),
        node_classes=tuple(moss_image_required_nodes(profile)),
        node_inputs={
            MOSS_SNAPREF_NODE: (
                "model", "vae", "adapter", "strength", "fidelity", "background",
                *(f"{field}_{index}" for field in ("image", "mask", "weight") for index in range(1, 5)),
            ),
        },
        node_input_enums={
            "UNETLoader": {"unet_name": (profile.unet_name,)},
            "CLIPLoader": {"clip_name": (profile.clip_name,), "type": (MOSS_IMAGE_CLIP_TYPE,)},
            "VAELoader": {"vae_name": (profile.vae_name,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
            MOSS_SNAPREF_NODE: {"adapter": (MOSS_SNAPREF_ADAPTER,), "background": ("auto",)},
        },
    )
    definition = builtin_moss_image_workflow_definition(profile)
    selection = {**_selection(), "model_id": profile.model_id, "image_model_selection_id": profile.selection_id}
    params = {
        "selection": selection,
        "runtime_bindings": definition.runtime_bindings,
        "settings": {"moss_ref_fidelity": 0.55, "moss_ref_weight_4": 0.75},
        "capabilities": capabilities,
        "reference_image_names": ("a.png", "b.png", "c.png", "d.png"),
        "reference_asset_ids": tuple(f"ast_snapref_ref_{index}" for index in range(1, 5)),
    }
    bound = bind_moss_image_graph(definition.graph_template, **params)
    assert bound["7"]["inputs"]["model"] == ["12", 0]
    assert bound["8"]["inputs"]["scheduler"] == "simple"
    assert bound["12"]["inputs"]["fidelity"] == 0.55
    assert bound["12"]["inputs"]["weight_4"] == 0.75
    for index, node_id in enumerate(("11", "13", "14", "15"), start=1):
        assert bound[node_id]["inputs"]["image"] == params["reference_image_names"][index - 1]
        assert bound["12"]["inputs"][f"image_{index}"] == [node_id, 0]
        assert bound["12"]["inputs"][f"mask_{index}"] == [node_id, 1]
    assert "13" not in definition.graph_template
    with pytest.raises(MossImageWorkflowError, match="one to four"):
        bind_moss_image_graph(definition.graph_template, **{**params, "reference_image_names": ()})
    with pytest.raises(MossImageWorkflowError, match="capability"):
        bind_moss_image_graph(
            definition.graph_template, **{**params, "capabilities": replace(capabilities, node_inputs={})},
        )


def _serenity_selection() -> dict[str, object]:
    return {
        "engine_id": MOSS_SERENITY_ENGINE_ID,
        "family_id": MOSS_SERENITY_FAMILY_ID,
        "model_id": MOSS_SERENITY_TURBO_MODEL_ID,
        "image_model_selection_id": MOSS_SERENITY_TURBO_SELECTION_ID,
        "workflow_binding": {"workflow": MOSS_SERENITY_WORKFLOW},
    }


def _serenity_full_selection() -> dict[str, object]:
    return {
        "engine_id": MOSS_SERENITY_ENGINE_ID,
        "family_id": MOSS_SERENITY_FAMILY_ID,
        "model_id": MOSS_SERENITY_PROFILE.model_id,
        "image_model_selection_id": MOSS_SERENITY_PROFILE.selection_id,
        "workflow_binding": {"workflow": MOSS_SERENITY_WORKFLOW},
    }


def _serenity_capabilities(*, lora_name: str | None = None) -> ComfyCapabilities:
    nodes = set(moss_image_required_nodes(MOSS_SERENITY_TURBO_PROFILE))
    enums: dict[str, dict[str, tuple[str, ...]]] = {
        "UNETLoader": {
            "unet_name": (MOSS_SERENITY_FILENAME,),
            "weight_dtype": ("default",),
        },
        "CLIPLoader": {
            "clip_name": (MOSS_SERENITY_ENCODER_FILENAME,),
            "type": (MOSS_IMAGE_CLIP_TYPE,),
        },
        "VAELoader": {"vae_name": ("flux2-vae.safetensors",)},
        "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
    }
    if lora_name is not None:
        nodes.add("LoraLoaderModelOnly")
        enums["LoraLoaderModelOnly"] = {"lora_name": (lora_name,)}
    node_inputs = {
        node: tuple(fields)
        for node, fields in MOSS_SERENITY_REQUIRED_NODE_INPUTS.items()
    }
    if lora_name is not None:
        node_inputs["LoraLoaderModelOnly"] = ("model", "lora_name", "strength_model")
    return ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="s" * 64,
        node_classes=tuple(sorted(nodes)),
        available=True,
        node_input_enums=enums,
        node_inputs=node_inputs,
    )


def test_moss_image_graph_uses_native_t2i_topology_and_defaults() -> None:
    graph = build_moss_image_graph()
    validate_moss_image_graph(graph)
    assert graph["1"]["class_type"] == "UNETLoader"
    assert graph["1"]["inputs"]["weight_dtype"] == "default"
    assert graph["2"]["class_type"] == "CLIPLoader"
    assert graph["2"]["inputs"]["type"] == "moss_image"
    assert graph["2"]["inputs"]["device"] == "default"
    assert graph["3"]["class_type"] == "VAELoader"
    assert graph["4"]["class_type"] == "CLIPTextEncode"
    assert graph["5"]["class_type"] == "CLIPTextEncode"
    assert graph["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert graph["6"]["inputs"]["width"] == 1024
    assert graph["6"]["inputs"]["height"] == 1024
    assert graph["6"]["inputs"]["batch_size"] == 1
    assert "ModelSamplingSD3" not in {node["class_type"] for node in graph.values()}
    assert graph["7"]["class_type"] == "SkipLayerGuidanceDiTSimple"
    assert graph["7"]["inputs"]["model"] == ["1", 0]
    assert graph["7"]["inputs"]["single_layers"] == "22"
    assert graph["7"]["inputs"]["double_layers"] == ""
    assert graph["8"]["class_type"] == "KSampler"
    assert graph["8"]["inputs"]["steps"] == 50
    assert graph["8"]["inputs"]["cfg"] == 3.0
    assert graph["8"]["inputs"]["sampler_name"] == "euler"
    assert graph["8"]["inputs"]["scheduler"] == "sgm_uniform"
    assert graph["8"]["inputs"]["denoise"] == 1.0
    assert graph["8"]["inputs"]["model"] == ["7", 0]
    assert graph["9"]["class_type"] == "VAEDecode"
    assert graph["10"]["class_type"] == "SaveImage"
    assert "LoraLoader" not in {node["class_type"] for node in graph.values()}
    assert "ReferenceMultiLatent" not in {node["class_type"] for node in graph.values()}


def test_moss_serenity_graphs_keep_slg_and_native_simple_sampler() -> None:
    full = build_moss_serenity_graph()
    turbo = build_moss_serenity_turbo_graph()
    validate_moss_image_graph(full)
    validate_moss_image_graph(turbo)
    validate_moss_serenity_graph(full)
    validate_moss_serenity_turbo_graph(turbo)
    for graph, steps, dimensions in (
        (full, 50, (1920, 1088)),
        (turbo, 8, (1584, 1776)),
    ):
        assert graph["2"]["inputs"]["type"] == "moss_image"
        assert graph["5"]["inputs"]["text"] == "bad ugly blurry"
        assert graph["6"]["inputs"]["width"] == dimensions[0]
        assert graph["6"]["inputs"]["height"] == dimensions[1]
        assert graph["7"]["inputs"]["single_layers"] == "22"
        assert graph["7"]["inputs"]["double_layers"] == ""
        assert graph["7"]["inputs"]["start_percent"] == 0
        assert graph["7"]["inputs"]["end_percent"] == 0.5
        assert graph["8"]["inputs"]["steps"] == steps
        assert graph["8"]["inputs"]["cfg"] == 4.0
        assert graph["8"]["inputs"]["scheduler"] == "simple"
        assert "ModelSamplingAuraFlow" not in {node["class_type"] for node in graph.values()}
        assert "ModelSamplingSD3" not in {node["class_type"] for node in graph.values()}


def test_moss_serenity_turbo_binds_base_dmd_before_slg() -> None:
    lora_name = r"MOSS-SERENITY-DMD\LORA.SAFETENSORS"
    bound = bind_moss_image_graph(
        build_moss_serenity_turbo_graph(),
        selection=_serenity_selection(),
        capabilities=_serenity_capabilities(lora_name=lora_name),
        settings={
            "positive_prompt": "a lantern",
            "lora_1_id": comfy_lora_adapter_id(lora_name),
            "lora_1_strength": 1.0,
        },
    )
    assert bound["__studio_moss_dmd_lora"]["inputs"]["lora_name"] == lora_name
    assert bound["7"]["inputs"]["model"] == ["__studio_moss_dmd_lora", 0]
    assert bound["8"]["inputs"]["model"] == ["7", 0]


@pytest.mark.parametrize(
    "lora_name",
    (None, "moss-dmd/lora.safetensors", "moss-dmd/lora_latest.safetensors"),
)
def test_moss_serenity_turbo_binder_rejects_missing_or_sft_only_base_dmd(
    lora_name: str | None,
) -> None:
    with pytest.raises(MossImageWorkflowError, match="profile capability is unavailable") as exc:
        bind_moss_image_graph(
            build_moss_serenity_turbo_graph(),
            selection=_serenity_selection(),
            capabilities=_serenity_capabilities(lora_name=lora_name),
            settings={
                "lora_1_id": MOSS_SERENITY_TURBO_PROFILE.dmd_loras[0].adapter_id,
                "lora_1_strength": 1.0,
            },
        )
    assert exc.value.code == "lora_missing"


def test_moss_serenity_turbo_pins_dmd_strength_to_one() -> None:
    lora_name = "moss-serenity-dmd/lora.safetensors"
    with pytest.raises(MossImageWorkflowError, match="strength.*1.0"):
        bind_moss_image_graph(
            build_moss_serenity_turbo_graph(),
            selection=_serenity_selection(),
            capabilities=_serenity_capabilities(lora_name=lora_name),
            settings={
                "lora_1_id": comfy_lora_adapter_id(lora_name),
                "lora_1_strength": 0.7,
            },
        )


@pytest.mark.parametrize("override", ({"steps": 49}, {"cfg": 3.9}))
def test_moss_serenity_full_pins_steps_and_cfg(
    override: dict[str, int | float],
) -> None:
    with pytest.raises(MossImageWorkflowError, match="Full requires fixed 50-step CFG 4.0"):
        bind_moss_image_graph(
            build_moss_serenity_graph(),
            selection=_serenity_full_selection(),
            capabilities=_serenity_capabilities(),
            settings=override,
        )


def test_moss_serenity_full_binds_profile_dimensions_when_omitted() -> None:
    bound = bind_moss_image_graph(
        build_moss_serenity_graph(),
        selection=_serenity_full_selection(),
        capabilities=_serenity_capabilities(),
        settings={"positive_prompt": "a lantern"},
    )
    assert bound["6"]["inputs"]["width"] == 1920
    assert bound["6"]["inputs"]["height"] == 1088


def test_moss_serenity_rejects_legacy_moss_image_workflow_binding() -> None:
    selection = _serenity_full_selection()
    selection["workflow_binding"] = {"workflow": MOSS_IMAGE_WORKFLOW}
    with pytest.raises(MossImageWorkflowError, match="exact MOSS-Image catalog selection"):
        bind_moss_image_graph(
            build_moss_serenity_graph(),
            selection=selection,
            capabilities=_serenity_capabilities(),
            settings={"positive_prompt": "a lantern"},
        )


def test_moss_serenity_binder_fails_closed_when_live_node_schema_is_stale() -> None:
    capabilities = _serenity_capabilities()
    node_inputs = dict(capabilities.node_inputs)
    node_inputs["SaveImage"] = ("images",)
    stale = replace(capabilities, node_inputs=node_inputs)
    with pytest.raises(MossImageWorkflowError, match="node_input:SaveImage.filename_prefix") as exc:
        bind_moss_image_graph(
            build_moss_serenity_graph(),
            selection=_serenity_full_selection(),
            capabilities=stale,
            settings={"positive_prompt": "a lantern"},
        )
    assert exc.value.code == "workflow_unavailable"


def test_bind_replaces_placeholders_and_refuses_non_moss_selection() -> None:
    graph = build_moss_image_graph()
    assert graph["1"]["inputs"]["unet_name"].startswith("__studio_")
    assert graph["2"]["inputs"]["clip_name"].startswith("__studio_")
    assert graph["3"]["inputs"]["vae_name"].startswith("__studio_")
    bound = bind_moss_image_graph(
        graph,
        selection=_selection(),
        capabilities=_capabilities(),
        settings={"positive_prompt": "a lantern", "seed": 17},
    )
    assert bound["1"]["inputs"]["unet_name"] == MOSS_IMAGE_FILENAME
    assert bound["2"]["inputs"]["clip_name"] == MOSS_IMAGE_ENCODER_FILENAME
    assert bound["3"]["inputs"]["vae_name"] == MOSS_IMAGE_VAE_FILENAME
    assert bound["4"]["inputs"]["text"] == "a lantern"
    assert bound["8"]["inputs"]["seed"] == 17
    klein = {
        "engine_id": FLUX3_KLEIN_ENGINE_ID,
        "family_id": FLUX3_KLEIN_FAMILY_ID,
        "model_id": FLUX3_KLEIN_BASE_MODEL_ID,
        "image_model_selection_id": FLUX3_KLEIN_BASE_SELECTION_ID,
        "workflow_binding": {"workflow": "builtin_flux3_klein"},
    }
    with pytest.raises(MossImageWorkflowError, match="exact MOSS-Image"):
        bind_moss_image_graph(graph, selection=klein, capabilities=_capabilities())
    with pytest.raises(MossImageWorkflowError, match="exact MOSS-Image"):
        bind_moss_image_graph(
            graph,
            selection={"provider_model_id": MOSS_IMAGE_FILENAME},
            capabilities=_capabilities(),
        )


def test_bind_rejects_swapped_or_wrong_runtime_binding_targets() -> None:
    graph = build_moss_image_graph()
    wrong_target = copy.deepcopy(MOSS_IMAGE_RUNTIME_BINDINGS)
    wrong_target["positive_prompt"] = {"node_id": "1", "input": "unet_name"}
    with pytest.raises(MossImageWorkflowError, match="not server-owned: positive_prompt"):
        bind_moss_image_graph(
            graph,
            selection=_selection(),
            capabilities=_capabilities(),
            runtime_bindings=wrong_target,
        )
    swapped = copy.deepcopy(MOSS_IMAGE_RUNTIME_BINDINGS)
    swapped["positive_prompt"] = dict(MOSS_IMAGE_RUNTIME_BINDINGS["negative_prompt"])
    swapped["negative_prompt"] = dict(MOSS_IMAGE_RUNTIME_BINDINGS["positive_prompt"])
    with pytest.raises(MossImageWorkflowError, match="not server-owned: positive_prompt"):
        bind_moss_image_graph(
            graph,
            selection=_selection(),
            capabilities=_capabilities(),
            runtime_bindings=swapped,
        )


def test_bind_rejects_missing_nodes_and_clip_type_without_moss_image() -> None:
    graph = build_moss_image_graph()
    incomplete = _capabilities()
    incomplete = ComfyCapabilities(
        server_version=incomplete.server_version,
        object_info_hash=incomplete.object_info_hash,
        node_classes=("UNETLoader", "CLIPLoader", "VAELoader", "KSampler"),
        node_input_enums=incomplete.node_input_enums,
    )
    with pytest.raises(MossImageWorkflowError, match="missing required MOSS-Image node"):
        bind_moss_image_graph(graph, selection=_selection(), capabilities=incomplete)
    flux_only = _capabilities(clip_type=("flux3",))
    with pytest.raises(MossImageWorkflowError, match="moss_image"):
        bind_moss_image_graph(graph, selection=_selection(), capabilities=flux_only)


def test_moss_image_definition_hash_is_stable_for_one_immutable_workflow() -> None:
    first = expectation_for_profile()
    second = expectation_for_profile()
    assert first.definition_id == BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID
    assert first.definition_id == "wfd_builtin_image_moss_image"
    assert first.definition_hash == second.definition_hash
    assert first.compiled_graph_hash == second.compiled_graph_hash
    assert first.definition_hash == "c67429488e9bd6ce8c35a94c9690c48ed275d6042997ff7671edfe71baa6663e"
    assert first.compiled_graph_hash == "e9be68d8f046eb58b434b3d58d09c26548003f8349e726afaf8834b253301767"
    dmd = expectation_for_profile(MOSS_IMAGE_DMD_PROFILE)
    assert dmd.definition_hash == "2c3a403992066a88bb64c3333099bf1475429134be93e6d775836be6e84f88a6"
    assert dmd.compiled_graph_hash == "7aedfab8faf4e5478b1a90a9f3727478ffd09ebf950f88e9ad9c81b10c85e1e4"
    record = WorkflowRegistry().register(
        builtin_moss_image_workflow_definition(),
        definition_id=BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID,
    )
    assert record.definition_id == BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID
    assert record.definition_hash == first.definition_hash


def test_moss_serenity_readiness_uses_separate_full_and_turbo_definitions() -> None:
    full = expectation_for_profile(MOSS_SERENITY_PROFILE)
    turbo = expectation_for_profile(MOSS_SERENITY_TURBO_PROFILE)
    assert full.registry_family_key == MOSS_SERENITY_WORKFLOW
    assert turbo.registry_family_key == MOSS_SERENITY_WORKFLOW
    assert full.definition_id != BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID
    assert full.definition_id != turbo.definition_id
    assert {MOSS_SERENITY_PROFILE.model_key, MOSS_SERENITY_TURBO_PROFILE.model_key} <= set(all_expectations())


def test_ensure_registers_serenity_full_and_turbo_definitions() -> None:
    registry = WorkflowRegistry()
    record = asyncio.run(
        ensure_builtin_moss_image_workflow(
            registry,
            family_id=MOSS_SERENITY_WORKFLOW,
        )
    )
    assert record.definition.name.startswith("Generation Studio MOSS Serenity")
    assert len(registry._definitions) == 2


@pytest.mark.parametrize(
    "family_id",
    (
        "builtin_moss",
        "moss-image",
        "builtin_moss_image_t2i",
        "prefix_builtin_moss_image",
        "builtin_anima",
        "builtin_flux3_klein",
    ),
)
def test_ensure_accepts_only_the_exact_moss_image_workflow_key(family_id: str) -> None:
    with pytest.raises(MossImageWorkflowError, match="unknown MOSS-Image workflow key"):
        import asyncio

        asyncio.run(
            ensure_builtin_moss_image_workflow(
                WorkflowRegistry(),
                family_id=family_id,
            )
        )
