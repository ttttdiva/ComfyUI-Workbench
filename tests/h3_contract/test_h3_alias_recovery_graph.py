import copy

import pytest
from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.h3_official_alias_recovery_graph import validate_alias_recovery_history
from generation_studio.h3_video_vae import native_graph_hash

PROMPT_ID = "91ecfff6-f5c7-471e-a1eb-6e9023aa6ff1"


def fixture():
    graph = {
        "1": {"class_type": "Other", "inputs": {"value": 7}},
        "14": {"class_type": "DaSiWa_EnhancedVideoCombine", "inputs": {"frame_rate": 24}},
    }
    history_graph = copy.deepcopy(graph)
    history_graph["14"]["inputs"]["frame_rate"] = 24.0
    history = {"prompt": [0, PROMPT_ID, history_graph], "status": {"status_str": "success", "completed": True}}
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    return graph, history


def test_only_integer_float_fps_is_reconstructed_without_mutation():
    graph, history = fixture()
    before = copy.deepcopy(history)
    recovered, evidence = validate_alias_recovery_history(history, prompt_id=PROMPT_ID, fenced_graph_hash=native_graph_hash(graph))
    assert recovered == graph
    assert type(recovered["14"]["inputs"]["frame_rate"]) is int
    assert history == before
    assert type(history["prompt"][2]["14"]["inputs"]["frame_rate"]) is float
    assert evidence["node_id"] == "14"
    assert evidence["provider_graph_hash"] == history["provider_graph_hash"]


@pytest.mark.parametrize("case", ["wrong_uuid", "bad_status", "bad_hash", "fps_changed", "other_field", "other_node", "extra_output", "integer", "bool", "nan", "infinite", "fraction", "zero", "too_high"])
def test_rejects_changed_or_invalid_history(case):
    graph, history = fixture()
    provider = history["prompt"][2]
    if case == "wrong_uuid":
        history["prompt"][1] = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    elif case == "bad_status":
        history["status"]["completed"] = False
    elif case == "bad_hash":
        history["provider_graph_hash"] = "0" * 64
    elif case == "other_field":
        provider["14"]["inputs"]["new"] = 1
    elif case == "other_node":
        provider["1"]["inputs"]["value"] = 8
    elif case == "extra_output":
        provider["15"] = copy.deepcopy(provider["14"])
    else:
        provider["14"]["inputs"]["frame_rate"] = {"fps_changed": 25.0, "integer": 24, "bool": True, "nan": float("nan"), "infinite": float("inf"), "fraction": 24.5, "zero": 0.0, "too_high": 241.0}[case]
    if case not in {"bad_hash", "wrong_uuid", "bad_status"}:
        history["provider_graph_hash"] = _history_provider_graph_hash(history)
    with pytest.raises(ValueError):
        validate_alias_recovery_history(history, prompt_id=PROMPT_ID, fenced_graph_hash=native_graph_hash(graph))


def test_rejects_non_uuid_and_untrusted_hash():
    graph, history = fixture()
    with pytest.raises(ValueError):
        validate_alias_recovery_history(history, prompt_id="wrong", fenced_graph_hash=native_graph_hash(graph))
    with pytest.raises(ValueError):
        validate_alias_recovery_history(history, prompt_id=PROMPT_ID, fenced_graph_hash="wrong")


def test_rejects_other_fps_even_if_inverse_hash_matches():
    graph, history = fixture()
    graph["14"]["inputs"]["frame_rate"] = 23
    history["prompt"][2]["14"]["inputs"]["frame_rate"] = 23.0
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    with pytest.raises(ValueError):
        validate_alias_recovery_history(history, prompt_id=PROMPT_ID, fenced_graph_hash=native_graph_hash(graph))
