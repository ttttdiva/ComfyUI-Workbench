import asyncio
import copy

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_profile_rules import (
    ANIMA_MODEL_PROFILES,
    ANIMA_ONE_OBSESSION_V5_CANDIDATE,
    anima_profile_for_checkpoint,
)
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_ENGINE_ID,
    MOSS_IMAGE_PROFILE,
    MOSS_IMAGE_PROFILES,
    MOSS_RAEL_CANDIDATE,
    MOSS_RAEL_SHA256,
    MOSS_RAEL_SIZE,
    moss_image_missing_components,
    moss_image_required_nodes,
)
from generation_studio.moss_image_workflows import (
    MossImageWorkflowError,
    bind_moss_image_graph,
    build_moss_image_graph,
    ensure_builtin_moss_image_workflow,
    validate_moss_image_graph,
)
from generation_studio.workflow import WorkflowRegistry


def test_exact_identities_are_registered_after_raw_gpu_proofs():
    anima = ANIMA_ONE_OBSESSION_V5_CANDIDATE
    assert anima.filename == "oneObsessionAnima_v50.safetensors"
    assert anima.publisher_sha256 == "fa070a7893839cd7e110a9bff6d9e3b856c4f7ae01d8d2d77f8b91c61a957261"
    assert anima in ANIMA_MODEL_PROFILES
    assert anima_profile_for_checkpoint(anima.filename) is anima
    assert anima_profile_for_checkpoint("oneObsessionAnima_v40.safetensors") is None
    assert anima.defaults["steps"] == 10 and anima.defaults["cfg"] == 1.0
    assert MOSS_RAEL_CANDIDATE in MOSS_IMAGE_PROFILES
    assert MOSS_RAEL_SIZE == 5413724128
    assert MOSS_RAEL_SHA256 == "1b219a78efbe5414b1e7fc77026e55fc8da4a2684a13b82466e8de37f289a77c"


def test_moss_rael_graph_has_author_sampling_and_preserves_existing_graph():
    graph = build_moss_image_graph(MOSS_RAEL_CANDIDATE)
    assert graph["7"] == {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 8.0, "sampling": "flow"}}
    assert graph["8"]["inputs"]["model"] == ["7", 0]
    assert tuple(graph["8"]["inputs"][k] for k in ("steps", "cfg", "sampler_name", "scheduler")) == (25, 2.5, "er_sde", "simple")
    assert "ModelSamplingAuraFlow" in moss_image_required_nodes(MOSS_RAEL_CANDIDATE)
    validate_moss_image_graph(graph, MOSS_RAEL_CANDIDATE)
    original = build_moss_image_graph(MOSS_IMAGE_PROFILE)
    assert original["7"]["class_type"] == "SkipLayerGuidanceDiTSimple"
    assert original["8"]["inputs"]["sampler_name"] == "euler"
    validate_moss_image_graph(original, MOSS_IMAGE_PROFILE)


def test_moss_rael_catalog_binding_and_registry_are_model_specific():
    p = MOSS_RAEL_CANDIDATE
    caps = ComfyCapabilities(
        "fixture", "a" * 64, tuple(moss_image_required_nodes(p)), available=True,
        node_input_enums={
            "UNETLoader": {"unet_name": (p.filename,)},
            "CLIPLoader": {"clip_name": (p.clip_name,), "type": ("moss_image",)},
            "VAELoader": {"vae_name": (p.vae_name,)},
            "KSampler": {"sampler_name": ("er_sde",), "scheduler": ("simple",)},
        },
    )
    catalog = ImageCatalogRegistry(capabilities=caps)
    entry = next(x for x in catalog.snapshot().selections if x.model_id == p.model_id)
    assert entry.available and entry.image_model_selection_id == p.selection_id
    selected = catalog.resolve({"image_model_selection_id": p.selection_id})
    bound = bind_moss_image_graph(build_moss_image_graph(p), selection=selected, capabilities=caps)
    assert bound["1"]["inputs"]["unet_name"] == p.filename
    assert bound["7"]["inputs"]["shift"] == 8.0
    assert bound["8"]["inputs"]["sampler_name"] == "er_sde"
    registry = WorkflowRegistry()
    asyncio.run(ensure_builtin_moss_image_workflow(registry))
    assert registry._definitions[p.workflow_definition_id][0].definition.graph_template == build_moss_image_graph(p)
    assert selected.engine_id == MOSS_IMAGE_ENGINE_ID


def test_moss_rael_missing_sampler_or_model_fails_closed():
    p = MOSS_RAEL_CANDIDATE
    caps = ComfyCapabilities(
        "fixture", "a" * 64, tuple(moss_image_required_nodes(p)), available=True,
        node_input_enums={
            "UNETLoader": {"unet_name": ("unknown.safetensors",)},
            "CLIPLoader": {"clip_name": (p.clip_name,), "type": ("moss_image",)},
            "VAELoader": {"vae_name": (p.vae_name,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        },
    )
    missing = moss_image_missing_components(caps, p)
    assert any(x.startswith("UNETLoader.unet_name=") for x in missing)
    assert "KSampler.sampler_name=er_sde" in missing
    selected = next(x for x in ImageCatalogRegistry(capabilities=caps).snapshot().selections if x.model_id == p.model_id)
    assert not selected.available


@pytest.mark.parametrize("field,value", [("shift", 5.0), ("sampling", "img_to_img_velocity"), ("model", ["2", 0])])
def test_moss_rael_rejects_altered_sampling_node(field, value):
    graph = copy.deepcopy(build_moss_image_graph(MOSS_RAEL_CANDIDATE))
    graph["7"]["inputs"][field] = value
    with pytest.raises(MossImageWorkflowError):
        validate_moss_image_graph(graph, MOSS_RAEL_CANDIDATE)
