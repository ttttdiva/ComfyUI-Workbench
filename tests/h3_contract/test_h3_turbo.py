"""Contract tests for the pure official H3 Turbo graph adapter."""
import copy

import pytest

from generation_studio.h3_turbo import (
    BASE_MODEL_FILENAME, MODEL_FILENAME, MODEL_SHA256, NODE_COMMIT,
    H3TurboContractError, build_h3_turbo_graph, validate_h3_turbo_graph,
)
from tests.h3_contract.turbo_alias_fixture import h3_native_t2va_graph


def args(**overrides):
    return {**dict(h3_mode="T2VA", generation_method="h3_turbo",
                   relay_hires=False, runtime_bindings={}), **overrides}


def i2va():
    graph = h3_native_t2va_graph()
    graph["15"] = {"class_type": "LoadImage", "inputs": {"image": "frame.png"}}
    graph["6"]["inputs"]["first_frame"] = ["15", 0]
    return graph


@pytest.mark.parametrize("steps", [4, 6, 8])
@pytest.mark.parametrize("mode", ["T2VA", "I2VA"])
def test_source_preserved_and_av_topology(mode, steps):
    source = i2va() if mode == "I2VA" else h3_native_t2va_graph()
    # A separate identity LoRA must remain in the same model path.
    source["15_identity"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["2", 0], "lora_name": "identity.safetensors", "strength_model": 0.7}}
    source["9"]["inputs"]["model"] = ["15_identity", 0]
    source["10"]["inputs"]["model"] = ["15_identity", 0]
    original = copy.deepcopy(source)
    result = build_h3_turbo_graph(source, **args(h3_mode=mode, steps=steps))
    assert source == original
    assert result["__studio_h3_turbo_lora"]["inputs"] == {
        "model": ["15_identity", 0], "lora_name": MODEL_FILENAME,
        "strength": 1.0, "low_vram": False}
    assert result["8"]["class_type"] == "MiniMaxH3TurboSampler"
    assert result["9"]["inputs"] == {"model": ["__studio_h3_turbo_lora", 0],
        "scheduler": "simple", "steps": steps, "denoise": 1.0}
    assert result["10"]["inputs"]["model"] == ["__studio_h3_turbo_lora", 0]
    for node in ("6", "11", "12", "13", "14", "15_identity"):
        assert result[node] == source[node]
    validate_h3_turbo_graph(result, source, **args(h3_mode=mode, steps=steps))


def test_defaults_and_pins():
    graph = build_h3_turbo_graph(h3_native_t2va_graph(), **args())
    assert graph["9"]["inputs"]["steps"] == 6
    assert BASE_MODEL_FILENAME == "minimax_h3_fl2va_pruned_int8_convrot.official-comfyorg-e889202c.safetensors"
    assert len(MODEL_SHA256) == 64 and len(NODE_COMMIT) == 40


@pytest.mark.parametrize("steps", [True, 4.0, 5, 9, "6", None])
def test_invalid_steps_fail(steps):
    with pytest.raises(H3TurboContractError):
        build_h3_turbo_graph(h3_native_t2va_graph(), **args(steps=steps))


@pytest.mark.parametrize("kwargs", [
    {"generation_method": "h3"}, {"generation_method": "h3_fast_tail"},
    {"generation_method": "pika_h3_flex"}, {"relay_hires": True},
    {"relay_hires": 0}, {"runtime_bindings": None},
    {"runtime_bindings": {"candidate_recipe_id": "x"}},
    {"runtime_bindings": {"pika_h3_mode": "FL2VA"}},
    {"h3_mode": "FL2VA"}, {"h3_mode": "RF2VA"},
    {"h3_mode": "I2VA"},
])
def test_incompatible_selections_fail(kwargs):
    with pytest.raises(H3TurboContractError):
        build_h3_turbo_graph(h3_native_t2va_graph(), **args(**kwargs))


@pytest.mark.parametrize("mutation", [
    lambda g: g["1"]["inputs"].update(unet_name="other.safetensors"),
    lambda g: g["9"]["inputs"].update(scheduler="beta"),
    lambda g: g["9"]["inputs"].update(denoise=True),
    lambda g: g["9"]["inputs"].update(model=["1", 0]),
    lambda g: g["8"].update(class_type="H3FastTailSampler"),
    lambda g: g.update({"90": {"class_type": "PikaH3Flex", "inputs": {}}}),
    lambda g: g.update({"90": {"class_type": "RelayUpscale", "inputs": {}}}),
    lambda g: g["13"]["inputs"].update(samples=["11", 1]),
    lambda g: g["6"]["inputs"].update(last_frame=["1", 0]),
    lambda g: g["2"]["inputs"].update(model=["2", 0]),
    lambda g: g.update({"__studio_h3_turbo_lora": {"class_type": "Other", "inputs": {}}}),
])
def test_bad_source_rejected_without_mutation(mutation):
    graph = h3_native_t2va_graph()
    mutation(graph)
    original = copy.deepcopy(graph)
    with pytest.raises(H3TurboContractError):
        build_h3_turbo_graph(graph, **args())
    assert graph == original


@pytest.mark.parametrize("node,key,value", [
    ("__studio_h3_turbo_lora", "strength", 0.8),
    ("__studio_h3_turbo_lora", "strength", True),
    ("__studio_h3_turbo_lora", "low_vram", True),
    ("9", "scheduler", "beta"), ("9", "steps", 4),
    ("13", "samples", ["11", 1]),
    ("14", "audio", ["12", 0]),
])
def test_validator_rejects_tampering(node, key, value):
    source = h3_native_t2va_graph()
    result = build_h3_turbo_graph(source, **args())
    result[node]["inputs"][key] = value
    with pytest.raises(H3TurboContractError):
        validate_h3_turbo_graph(result, source, **args())


def test_prompt_text_is_not_used_for_pipeline_detection():
    graph = h3_native_t2va_graph()
    graph["6"]["inputs"]["prompt"] = "synthetic example mentioning pika_h3 and h3_turbo"
    assert build_h3_turbo_graph(graph, **args())["6"] == graph["6"]


def test_turbo_alias_is_fixed_and_standard_graph_remains_plain():
    from generation_studio import h3_turbo_attestation as hook
    from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph as standard
    assert hook.BASE_NAME == BASE_MODEL_FILENAME
    assert standard()["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    assert h3_native_t2va_graph()["1"]["inputs"]["unet_name"] == BASE_MODEL_FILENAME
