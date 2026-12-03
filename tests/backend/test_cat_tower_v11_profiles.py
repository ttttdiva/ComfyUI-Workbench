"""元Cat v1.1はv0.1/Body Repair/Plusとは独立したimmutable選択。"""
import pytest
from generation_studio.image_catalog import ImageCatalogRegistry, deterministic_image_id
from generation_studio.image_profile_rules import ANIMA_MODEL_PROFILES
from generation_studio.image_workflows import (
    ImageWorkflowBindingError,
    bind_anima_image_graph,
    build_anima_image_graph,
)

from tests.backend.test_anima_model_profiles import CAT, capabilities, resolve

V11 = next(p for p in ANIMA_MODEL_PROFILES if p.filename == 'animaCatTower_v11.safetensors')


def test_v11_exact_inventory_binds_independently_without_replacing_saved_v01():
    caps = capabilities(names=(CAT.filename, 'anime/' + V11.filename))
    registry, public, selected = resolve(V11, caps)
    old = registry.resolve(deterministic_image_id("ims", "comfyui-local:anima-cat-tower:animaCatTower_v01.safetensors"))
    assert public.image_model_selection_id != old.image_model_selection_id
    assert old.provider_model_id == CAT.filename
    assert selected.provider_model_id == 'anime/' + V11.filename
    graph = bind_anima_image_graph(build_anima_image_graph(), selection=selected, capabilities=caps)
    assert graph['1']['inputs']['unet_name'] == 'anime/' + V11.filename
    assert graph['7']['inputs']['sampler_name'] == 'er_sde'
    assert graph['7']['inputs']['scheduler'] == 'simple'
    assert graph['5']['inputs']['text'] == V11.defaults['negative_prompt']
    assert V11.publisher_sha256 == '2d0343cd690a5c5c8539e23d70576e035dd5bf508b3791a641dd07675e72b124'


def test_v11_file_does_not_make_missing_v01_available_or_alias_plus():
    caps = capabilities(names=(V11.filename,))
    entries = {s.label: s for s in ImageCatalogRegistry(capabilities=caps).snapshot().selections}
    assert entries[V11.label].available
    assert not entries[CAT.label].available
    assert any(i.code == 'model_missing' for i in entries[CAT.label].issues)
    assert not entries['Anima Cat Tower Plus v0.1 BF16 · base-derived app defaults'].available


def test_v11_duplicate_paths_fail_closed_and_unverified_adapters_are_not_advertised():
    caps = capabilities(names=(CAT.filename, V11.filename, 'other/' + V11.filename))
    entries = {s.label: s for s in ImageCatalogRegistry(capabilities=caps).snapshot().selections}
    assert entries[CAT.label].available and not entries[V11.label].available
    caps = capabilities()
    _, public, selected = resolve(V11, caps)
    assert public.max_loras == public.max_reference_assets == 0
    with pytest.raises(ImageWorkflowBindingError, match='verified compatible'):
        bind_anima_image_graph(build_anima_image_graph(), selection=selected, capabilities=caps, settings={'lora_1_id': 'wad_unverified'})
