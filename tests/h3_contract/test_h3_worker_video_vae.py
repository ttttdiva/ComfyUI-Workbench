import copy

import pytest

from generation_studio.h3_execution import H3ExecutionError, _bind_certified_relay, certified_video_vae_id
from generation_studio.h3_relay import RECIPE_ID, build_relay_candidate, candidate_runtime_bindings
from generation_studio.h3_video_vae import VIDEO_VAE_FILES, bind_video_vae


def test_video_vae_requires_matching_typed_registry_choice():
    assert certified_video_vae_id({}, {}) == "official"
    assert certified_video_vae_id({"h3_video_vae": "official"}, {}) == "official"
    assert certified_video_vae_id({"h3_video_vae": "seamless_anime"}, {"video_vae_id": "seamless_anime"}) == "seamless_anime"
    for request, metadata in [
        ({}, {"video_vae_id": "seamless_anime"}),
        ({"h3_video_vae": "seamless_anime"}, {}),
        ({"h3_video_vae": VIDEO_VAE_FILES["seamless_anime"]}, {}),
        ({"h3_video_vae": None}, {}),
        ({}, {"video_vae_id": "unknown"}),
    ]:
        with pytest.raises(H3ExecutionError):
            certified_video_vae_id(request, metadata)


def test_relay_binds_only_certified_variant():
    graph = build_relay_candidate(recipe_id=RECIPE_ID, method="h3", seed=0).graph
    variant = bind_video_vae(graph, "relay", "seamless_anime")
    bindings = candidate_runtime_bindings(recipe_id=RECIPE_ID, method="h3", video_vae_id="seamless_anime")
    request = {"prompt": "test", "h3_video_vae": "seamless_anime"}
    prefixes = {"14": "studio/test/preview", "21": "studio/test/final"}
    bound = _bind_certified_relay(copy.deepcopy(variant), request, bindings, prefixes)
    assert bound["4"]["inputs"]["vae_name"] == VIDEO_VAE_FILES["seamless_anime"]
    assert bound["5"] == graph["5"]
    for invalid_graph, invalid_request in [(graph, request), (variant, {"prompt": "test"})]:
        with pytest.raises(H3ExecutionError):
            _bind_certified_relay(copy.deepcopy(invalid_graph), invalid_request, bindings, prefixes)
    tampered = copy.deepcopy(variant)
    tampered["5"]["inputs"]["vae_name"] = VIDEO_VAE_FILES["seamless_anime"]
    with pytest.raises(H3ExecutionError):
        _bind_certified_relay(tampered, request, bindings, prefixes)


@pytest.mark.parametrize("settings", [
    {"named_inputs": {"denoise": 0.5}},
    {"workflow_controls": {"h3_loras": [{"adapter_id": "other"}]}},
    {"workflow_controls": {"upscale": {"enabled": True}}},
    {"h3_mode": "I2VA"},
])
def test_relay_rejects_conflicting_saved_controls(settings):
    graph = build_relay_candidate(recipe_id=RECIPE_ID, method="h3", seed=0).graph
    bindings = candidate_runtime_bindings(recipe_id=RECIPE_ID, method="h3")
    with pytest.raises(H3ExecutionError):
        _bind_certified_relay(graph, {"prompt": "test", **settings}, bindings,
                              {"14": "studio/a/preview", "21": "studio/a/final"})
