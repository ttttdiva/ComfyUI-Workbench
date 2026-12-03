"""2026-10-04の作者ページで確認したPlus v0.1は旧Cat Towerと別選択。"""
from dataclasses import replace

import pytest
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_profile_rules import ANIMA_MODEL_PROFILES, anima_profile_for_checkpoint
from generation_studio.image_workflows import (
    ImageWorkflowBindingError,
    bind_anima_image_graph,
    build_anima_image_graph,
)
from tests.backend.test_anima_model_profiles import CAT, NYA, capabilities, resolve

PLUS = next(profile for profile in ANIMA_MODEL_PROFILES if profile.filename == "anima_cat_tower_plus_v0.1.safetensors")
PLUS_INT8 = next(profile for profile in ANIMA_MODEL_PROFILES if profile.filename == "anima_cat_tower_plus_v0.1_int8-convrot.safetensors")


@pytest.mark.parametrize("profile", (PLUS, PLUS_INT8))
def test_plus_exact_filename_hash_and_app_defaults_remain_distinct(profile):
    caps = capabilities(names=(CAT.filename, NYA.filename, "anime/" + profile.filename))
    _, public, selected = resolve(profile, caps)
    _, old, _ = resolve(CAT, caps)
    assert public.available and public.image_model_selection_id != old.image_model_selection_id
    assert selected.provider_model_id == "anime/" + profile.filename
    assert profile.publisher_sha256 and len(profile.publisher_sha256) == 64
    assert not profile.compatibility_verified and not profile.reference_supported
    graph = bind_anima_image_graph(build_anima_image_graph(), selection=selected, capabilities=caps)
    assert graph["1"]["inputs"]["unet_name"] == "anime/" + profile.filename
    assert graph["6"]["inputs"]["width"] == 1152 and graph["6"]["inputs"]["height"] == 1536
    assert graph["7"]["inputs"]["sampler_name"] == "euler"
    assert graph["7"]["inputs"]["scheduler"] == "sgm_uniform"
    assert graph["5"]["inputs"]["text"] == "worst quality, low quality, blurry, jpeg artifacts, lowres"
    assert anima_profile_for_checkpoint("../" + profile.filename) is None


def test_plus_missing_file_or_sampler_does_not_disable_original_cat_tower():
    entries = {x.label: x for x in ImageCatalogRegistry(capabilities=capabilities(names=(CAT.filename, NYA.filename))).snapshot().selections}
    assert not entries[PLUS.label].available and entries[CAT.label].available
    assert any(x.code == "model_missing" for x in entries[PLUS.label].issues)
    caps = capabilities()
    enums = dict(caps.node_input_enums)
    enums["KSampler"] = {"sampler_name": ("euler", "er_sde"), "scheduler": ("simple",)}
    entries = {x.label: x for x in ImageCatalogRegistry(capabilities=replace(caps, node_input_enums=enums)).snapshot().selections}
    assert not entries[PLUS.label].available and entries[CAT.label].available


def test_plus_does_not_advertise_or_inject_unremapped_anima_loras():
    caps = capabilities()
    enums = dict(caps.node_input_enums)
    enums["LoraLoaderModelOnly"] = {"lora_name": ("anima_28_layer.safetensors",)}
    caps = replace(caps, node_classes=caps.node_classes + ("LoraLoaderModelOnly",), node_input_enums=enums)
    _, public, selected = resolve(PLUS, caps)
    assert public.lora_options == () and public.max_loras == 0
    with pytest.raises(ImageWorkflowBindingError, match="remapping"):
        bind_anima_image_graph(build_anima_image_graph(), selection=selected, capabilities=caps, settings={"lora_1_id": "wad_unremapped_candidate"})
