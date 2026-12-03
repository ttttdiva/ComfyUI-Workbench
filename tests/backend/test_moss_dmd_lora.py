"""MOSS DMD LoRAのallowlist・graph・catalog CPU契約。"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from generation_studio.comfy import ComfyCapabilities
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_CLIP_TYPE,
    MOSS_IMAGE_DMD_PROFILE,
    MOSS_IMAGE_DMD_REQUIRED_NODES,
    MOSS_IMAGE_DMD_SELECTION_ID,
    MOSS_IMAGE_ENCODER_FILENAME,
    MOSS_IMAGE_ENGINE_ID,
    MOSS_IMAGE_FAMILY_ID,
    MOSS_IMAGE_FILENAME,
    MOSS_IMAGE_VAE_FILENAME,
    MOSS_IMAGE_WORKFLOW,
)
from generation_studio.moss_image_workflows import (
    BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID,
    MossImageWorkflowError,
    bind_moss_image_graph,
    build_moss_image_dmd_graph,
    validate_moss_image_dmd_graph,
    builtin_moss_image_workflow_definition,
    ensure_builtin_moss_image_workflow,
)
from generation_studio.moss_image_readiness import expectation_for_profile


def _capabilities(*, windows_separators: bool = False, include_lora: bool = True) -> ComfyCapabilities:
    lora_names = tuple(item.filename for item in MOSS_IMAGE_DMD_PROFILE.dmd_loras)
    if windows_separators:
        lora_names = tuple(item.replace("/", "\\") for item in lora_names)
    node_classes = set(MOSS_IMAGE_DMD_REQUIRED_NODES)
    enums = {
        "UNETLoader": {"unet_name": (MOSS_IMAGE_FILENAME,)},
        "CLIPLoader": {
            "clip_name": (MOSS_IMAGE_ENCODER_FILENAME,),
            "type": (MOSS_IMAGE_CLIP_TYPE,),
        },
        "VAELoader": {"vae_name": (MOSS_IMAGE_VAE_FILENAME,)},
        "KSampler": {
            "sampler_name": ("euler",),
            "scheduler": ("sgm_uniform",),
        },
    }
    if include_lora:
        node_classes.add("LoraLoaderModelOnly")
        enums["LoraLoaderModelOnly"] = {"lora_name": lora_names}
    return ComfyCapabilities(
        server_version="0.41.0",
        object_info_hash="d" * 64,
        node_classes=tuple(sorted(node_classes)),
        available=True,
        node_input_enums=enums,
    )


def _selection() -> dict[str, object]:
    return {
        "engine_id": MOSS_IMAGE_ENGINE_ID,
        "family_id": MOSS_IMAGE_FAMILY_ID,
        "model_id": MOSS_IMAGE_DMD_PROFILE.model_id,
        "image_model_selection_id": MOSS_IMAGE_DMD_SELECTION_ID,
        "workflow_binding": {"workflow": MOSS_IMAGE_WORKFLOW},
    }


def test_dmd_graph_is_eight_step_cfg_one_without_slg() -> None:
    graph = build_moss_image_dmd_graph()
    validate_moss_image_dmd_graph(graph)
    assert "7" not in graph
    assert graph["8"]["inputs"]["steps"] == 8
    assert graph["8"]["inputs"]["cfg"] == 1.0
    assert graph["8"]["inputs"]["model"] == ["1", 0]
    assert all(node["class_type"] != "ModelSamplingSD3" for node in graph.values())


def test_dmd_binder_inserts_one_allowlisted_model_only_lora() -> None:
    option = MOSS_IMAGE_DMD_PROFILE.dmd_loras[1]
    bound = bind_moss_image_graph(
        build_moss_image_dmd_graph(),
        selection=_selection(),
        capabilities=_capabilities(),
        settings={
            "positive_prompt": "a lantern",
            "lora_1_id": option.adapter_id,
            "lora_1_strength": option.default_strength,
            "lora_1_enabled": True,
        },
    )
    assert bound["8"]["inputs"]["model"] == ["__studio_moss_dmd_lora", 0]
    assert bound["__studio_moss_dmd_lora"] == {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {
            "model": ["1", 0],
            "lora_name": option.filename,
            "strength_model": 0.7,
        },
    }


def test_dmd_allowlist_accepts_live_windows_enum_spelling() -> None:
    option = MOSS_IMAGE_DMD_PROFILE.dmd_loras[0]
    bound = bind_moss_image_graph(
        build_moss_image_dmd_graph(),
        selection=_selection(),
        capabilities=_capabilities(windows_separators=True),
        settings={"lora_1_id": option.adapter_id},
    )
    assert bound["__studio_moss_dmd_lora"]["inputs"]["lora_name"] == option.filename.replace("/", "\\")


def test_dmd_binder_keeps_explicit_disabled_row_without_injecting_lora() -> None:
    option = MOSS_IMAGE_DMD_PROFILE.dmd_loras[0]
    bound = bind_moss_image_graph(
        build_moss_image_dmd_graph(),
        selection=_selection(),
        capabilities=_capabilities(),
        settings={
            "lora_1_id": option.adapter_id,
            "lora_1_strength": 1.0,
            "lora_1_enabled": False,
        },
    )
    assert "__studio_moss_dmd_lora" not in bound
    assert bound["8"]["inputs"]["model"] == ["1", 0]


def test_dmd_lora_off_runs_without_loader_or_live_adapter() -> None:
    option = MOSS_IMAGE_DMD_PROFILE.dmd_loras[0]
    bound = bind_moss_image_graph(
        build_moss_image_dmd_graph(),
        selection=_selection(),
        capabilities=_capabilities(include_lora=False),
        settings={
            "lora_1_id": option.adapter_id,
            "lora_1_strength": 1.0,
            "lora_1_enabled": False,
        },
    )
    assert "__studio_moss_dmd_lora" not in bound
    assert bound["8"]["inputs"]["model"] == ["1", 0]


def test_dmd_lora_enabled_requires_loader_and_live_adapter() -> None:
    option = MOSS_IMAGE_DMD_PROFILE.dmd_loras[0]
    with pytest.raises(MossImageWorkflowError, match="LoraLoaderModelOnly"):
        bind_moss_image_graph(
            build_moss_image_dmd_graph(),
            selection=_selection(),
            capabilities=_capabilities(include_lora=False),
            settings={"lora_1_id": option.adapter_id, "lora_1_enabled": True},
        )


def test_dmd_binder_rejects_unknown_adapter_and_non_dmd_sampling() -> None:
    with pytest.raises(MossImageWorkflowError, match="allowlisted"):
        bind_moss_image_graph(
            build_moss_image_dmd_graph(),
            selection=_selection(),
            capabilities=_capabilities(),
            settings={"lora_1_id": "wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        )
    with pytest.raises(MossImageWorkflowError, match="fixed 8-step"):
        bind_moss_image_graph(
            build_moss_image_dmd_graph(),
            selection=_selection(),
            capabilities=_capabilities(),
            settings={"steps": 9},
        )


def test_dmd_catalog_projects_only_live_allowlist_and_no_implicit_adapter() -> None:
    snapshot = ImageCatalogRegistry(capabilities=_capabilities()).snapshot()
    selection = next(item for item in snapshot.selections if item.image_model_selection_id == MOSS_IMAGE_DMD_SELECTION_ID)
    assert selection.available
    assert selection.max_loras == 1
    assert [item.label for item in selection.lora_options] == [
        "MOSS-Image DMD · lora.safetensors",
        "MOSS-Image DMD · lora_latest.safetensors",
    ]
    assert [item.default_strength for item in selection.lora_options] == [1.0, 0.7]
    assert "lora_1_id" not in selection.defaults
    assert "lora_1_enabled" not in selection.defaults


def test_dmd_catalog_stays_available_with_only_one_allowlisted_adapter() -> None:
    caps = _capabilities()
    latest = MOSS_IMAGE_DMD_PROFILE.dmd_loras[1].filename
    caps = replace(
        caps,
        node_input_enums={
            **caps.node_input_enums,
            "LoraLoaderModelOnly": {"lora_name": (latest,)},
        },
    )
    snapshot = ImageCatalogRegistry(capabilities=caps).snapshot()
    selection = next(item for item in snapshot.selections if item.image_model_selection_id == MOSS_IMAGE_DMD_SELECTION_ID)
    assert selection.available
    assert [item.default_strength for item in selection.lora_options] == [0.7]


def test_dmd_catalog_hides_options_without_model_only_loader_even_if_enum_exists() -> None:
    caps = _capabilities()
    caps = replace(
        caps,
        node_classes=tuple(node for node in caps.node_classes if node != "LoraLoaderModelOnly"),
    )
    snapshot = ImageCatalogRegistry(capabilities=caps).snapshot()
    selection = next(item for item in snapshot.selections if item.image_model_selection_id == MOSS_IMAGE_DMD_SELECTION_ID)
    assert selection.available
    assert selection.lora_options == ()
    assert selection.max_loras == 1


def test_dmd_registry_definition_has_separate_hash_and_definition_id() -> None:
    base = expectation_for_profile()
    dmd = expectation_for_profile(MOSS_IMAGE_DMD_PROFILE)
    assert base.definition_hash == "c67429488e9bd6ce8c35a94c9690c48ed275d6042997ff7671edfe71baa6663e"
    assert base.compiled_graph_hash == "e9be68d8f046eb58b434b3d58d09c26548003f8349e726afaf8834b253301767"
    assert dmd.definition_id == BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID
    assert dmd.definition_hash != base.definition_hash
    assert dmd.compiled_graph_hash != base.compiled_graph_hash
    assert builtin_moss_image_workflow_definition(MOSS_IMAGE_DMD_PROFILE).graph_template == build_moss_image_dmd_graph()


def test_moss_seed_registers_base_and_dmd_definitions_without_replacing_base() -> None:
    from generation_studio.workflow import WorkflowRegistry

    registry = WorkflowRegistry()
    asyncio.run(ensure_builtin_moss_image_workflow(registry, family_id=MOSS_IMAGE_WORKFLOW))
    assert set(registry._definitions) >= {
        "wfd_builtin_image_moss_image",
        BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID,
    }
    base = registry.latest("wfd_builtin_image_moss_image")
    dmd = registry.latest(BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID)
    assert base.compiled_graph_hash == expectation_for_profile().compiled_graph_hash
    assert dmd.compiled_graph_hash == expectation_for_profile(MOSS_IMAGE_DMD_PROFILE).compiled_graph_hash
