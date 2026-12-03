import copy

import pytest
from generation_studio.h3_execution import H3ExecutionError, _bind_certified_relay
from generation_studio.h3_relay import (
    BASE_RECIPE_ID,
    LANCZOS_RECIPE_ID,
    RECIPE_ID,
    build_relay_candidate,
    candidate_runtime_bindings,
)


@pytest.mark.parametrize("recipe", [BASE_RECIPE_ID, RECIPE_ID, LANCZOS_RECIPE_ID])
@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
@pytest.mark.parametrize("audio", [True, False])
def test_candidate_bind(recipe, method, audio):
    graph = build_relay_candidate(recipe_id=recipe, method=method, seed=0).graph
    bindings = candidate_runtime_bindings(recipe_id=recipe, method=method)
    prefixes = {"14": "studio/test/preview"}
    if recipe in (RECIPE_ID, LANCZOS_RECIPE_ID):
        prefixes["21"] = "studio/test/final"
    result = _bind_certified_relay(graph, {"prompt": "test", "named_inputs": {"seed": 42}, "media_settings": {"width": 960, "height": 544, "fps": 24, "duration_ms": 5167, "codec": "h264", "audio": {"enabled": audio, "codec": "aac" if audio else "none"}}}, bindings, prefixes)
    assert result["7"]["inputs"]["noise_seed"] == 42
    if recipe in (RECIPE_ID, LANCZOS_RECIPE_ID):
        assert result["18"]["inputs"]["seed"] == 42
        assert (result["18"]["inputs"]["width"], result["18"]["inputs"]["height"]) == (1920, 1088)
    assert all(("audio" in result[node]["inputs"]) == audio for node in prefixes)
    for node, prefix in prefixes.items():
        assert result[node]["inputs"]["filename_prefix"] == prefix
        assert result[node]["inputs"]["frame_rate"] == 24
    assert (result["6"]["inputs"]["width"], result["6"]["inputs"]["height"], result["6"]["inputs"]["length"]) == (960, 544, 124)


@pytest.mark.parametrize("change", ["canvas", "duration", "seed", "lora", "unknown", "metadata"])
def test_candidate_rejects_changes(change):
    graph = build_relay_candidate(recipe_id=RECIPE_ID, method="h3", seed=0).graph
    bindings = candidate_runtime_bindings(recipe_id=RECIPE_ID, method="h3")
    request = {"prompt": "test", "media_settings": {"width": 960, "height": 544, "fps": 24, "duration_ms": 5167}}
    if change == "canvas": request["media_settings"]["height"] = 545
    if change == "duration": request["media_settings"]["duration_ms"] = 5166
    if change == "seed": request["named_inputs"] = {"seed": 2**53}
    if change == "lora": graph["2"]["inputs"]["strength_model"] = 0.1
    if change == "unknown": graph["unknown"] = copy.deepcopy(graph["2"])
    if change == "metadata": bindings["candidate_recipe_id"] = "unknown"
    with pytest.raises(H3ExecutionError):
        _bind_certified_relay(graph, request, bindings, {"14": "studio/a/preview", "21": "studio/a/final"})

@pytest.mark.asyncio
async def test_certified_profile_projection_and_lora_rejection():
    import json
    from pathlib import Path

    from generation_studio.video import VideoWorkflowUnavailable
    from jsonschema import Draft202012Validator

    from tests.backend.test_video_h3_lora import fixture, selected

    f = fixture()
    f.selector.evidence["h3_candidate"] = {"recipe_id": RECIPE_ID, "generation_method": "h3_fast_tail", "relay_hires": True, "variant_group": "h3_t2va_960x544_124f", "verified_canvas": {"width": 960, "height": 544, "frame_count": 124, "fps": 24, "final_width": 1920, "final_height": 1088}}
    row = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    assert row["generation_method"] == "h3_fast_tail"
    assert row["relay_hires"] is True
    assert row["h3_lora_options"] == []
    assert row["variant_group"] == "h3_t2va_960x544_124f"
    schema = json.loads(Path("packages/contracts/json-schema/video-profile.schema.json").read_text(encoding="utf-8"))
    for name in ("generation_method", "relay_hires", "variant_group", "sampling_notice", "verified_canvas"):
        assert not list(Draft202012Validator(schema["properties"][name]).iter_errors(row[name]))
    with pytest.raises(VideoWorkflowUnavailable):
        await f.store._validate_selection_controls(f.selector, selected(f)["workflow_selection"])


@pytest.mark.asyncio
async def test_normal_profile_omits_verified_canvas():
    from tests.backend.test_video_h3_lora import fixture

    f = fixture()
    row = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    assert "verified_canvas" not in row


def test_verified_canvas_schema_rejects_runtime_metadata_and_wrong_dimensions():
    import json
    from pathlib import Path

    from jsonschema import Draft202012Validator

    schema = json.loads(Path("packages/contracts/json-schema/video-profile.schema.json").read_text(encoding="utf-8"))["properties"]["verified_canvas"]
    validate = Draft202012Validator(schema)
    base = {"width": 960, "height": 544, "frame_count": 124, "fps": 24, "final_width": 960, "final_height": 544}
    assert not list(validate.iter_errors(base))
    assert list(validate.iter_errors({**base, "final_width": 1920}))
    assert list(validate.iter_errors({**base, "runtime_metadata": {}}))


@pytest.mark.asyncio
@pytest.mark.parametrize("recipe", [BASE_RECIPE_ID, RECIPE_ID])
async def test_registry_certifies_canvas_and_rejects_tampered_metadata(recipe):
    from generation_studio.comfy import comfy_unet_model_id
    from generation_studio.video import VideoWorkflowUnavailable

    from tests.video_contract.test_video_registry_matrix import _registry_fixture, _scope

    scope = _scope()
    graph = build_relay_candidate(recipe_id=recipe, method="h3", seed=0).graph
    model = comfy_unet_model_id(graph["1"]["inputs"]["unet_name"])
    registry, workflow, profile, _ = _registry_fixture(scope, model_id=model)
    profile.supported_binding_roles_json = []
    workflow.compiled_graph_json = graph
    bindings = candidate_runtime_bindings(recipe_id=recipe, method="h3")
    workflow.studio_definition_json = {"runtime_bindings": bindings}
    async def resolve():
        return await registry.resolve_video_selector(scope, "wsl_fake_aaaaaaaa", workflow_version_id=workflow.id, model_id=model, adapter_id="wad_fake_aaaaaaaa")
    selector = await resolve()
    scale = 2 if recipe == RECIPE_ID else 1
    assert selector.evidence["h3_candidate"]["verified_canvas"] == {"width": 960, "height": 544, "frame_count": 124, "fps": 24, "final_width": 960 * scale, "final_height": 544 * scale}
    assert selector.evidence["defaults"]["width"] == 960
    bindings["candidate_canvas"]["width"] = 961
    with pytest.raises(VideoWorkflowUnavailable):
        await resolve()
