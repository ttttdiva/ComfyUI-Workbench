from dataclasses import replace

import pytest

from generation_studio.anima_reference import V2_FILENAME, V2_MODE, V2_REQUIRED_INPUTS, inspect_reference_v2
from generation_studio.image_catalog import ImageCatalogRegistry, deterministic_image_id
from generation_studio.image_profile_rules import ANIMA_MODEL_PROFILES
from generation_studio.image_workflows import ImageWorkflowBindingError, bind_anima_image_graph, build_anima_image_graph, build_lavender_core_image_graph
from tests.anima_reference.test_kawai_migration import caps, BASE, CAT, LAVENDER


def v2_caps():
    original = caps()
    return replace(original, node_classes=(*original.node_classes, "AnimaRefAdapter"),
        node_inputs={**original.node_inputs, "AnimaRefAdapter": tuple(V2_REQUIRED_INPUTS)},
        node_input_enums={**original.node_input_enums, "AnimaRefAdapter": {"lora_name": (V2_FILENAME,)},
            "LoraLoaderModelOnly": {"lora_name": (V2_FILENAME,)}})


def test_v2_readiness_uses_actual_lora_inventory():
    c = v2_caps()
    assert inspect_reference_v2(c).ready
    assert inspect_reference_v2(replace(c, node_classes=())).reason == "anima_reference_node_missing"
    assert inspect_reference_v2(replace(c, node_inputs={})).reason == "anima_reference_schema_mismatch"
    assert inspect_reference_v2(replace(c, node_input_enums={"AnimaRefAdapter": {"lora_name": (V2_FILENAME,)}})).reason == "anima_reference_model_missing"


@pytest.mark.parametrize("checkpoint", [BASE, CAT, LAVENDER])
def test_v2_binds_graph_and_preserves_original_model(checkpoint):
    original = build_lavender_core_image_graph() if checkpoint == LAVENDER else build_anima_image_graph()
    model = original["7"]["inputs"]["model"]
    graph = bind_anima_image_graph(original, selection={"executor_kind": "comfy", "model_id": checkpoint, "provider_model_id": checkpoint},
        settings={"reference_mode": V2_MODE, "reference_v2_strength": 1.5, "reference_v2_guidance": 5.0, "reference_v2_end": .8, "reference_v2_correction": "rescale"}, capabilities=v2_caps(), reference_image_name="source.png")
    node = graph[graph["7"]["inputs"]["model"][0]]
    assert node["class_type"] == "AnimaRefAdapter"
    assert node["inputs"] == {"model": model, "vae": ["3", 0], "image": node["inputs"]["image"], "lora_name": V2_FILENAME, "strength": 1.5, "ref_guidance": 5.0, "correction": "rescale", "ref_end": .8, "ref_megapixels": 1.0}
    assert graph[node["inputs"]["image"][0]]["inputs"]["image"] == "source.png"


@pytest.mark.parametrize("setting,value", [("reference_v2_strength", -1), ("reference_v2_strength", 2.1), ("reference_v2_guidance", 21), ("reference_v2_end", 1.1), ("reference_v2_correction", "bad")])
def test_v2_rejects_invalid_controls(setting, value):
    with pytest.raises(ImageWorkflowBindingError):
        bind_anima_image_graph(build_anima_image_graph(), selection={"executor_kind": "comfy", "model_id": BASE, "provider_model_id": BASE}, settings={"reference_mode": V2_MODE, setting: value}, capabilities=v2_caps(), reference_image_name="source.png")


def test_catalog_offers_v2_for_every_anima_profile():
    registry = ImageCatalogRegistry(capabilities=v2_caps())
    for profile in ANIMA_MODEL_PROFILES:
        selection_id = deterministic_image_id("ims", f"comfyui-local:{profile.family_key}:{profile.filename}")
        entry = next(x for x in registry.snapshot().selections if x.image_model_selection_id == selection_id)
        mode = next(x for x in entry.controls if x.control_id == "reference_mode")
        assert any(x.option_id == V2_MODE and "unverified" in x.label for x in mode.options)
        assert entry.max_reference_assets == 1
