import copy

import pytest

from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.h3_native_fl2va_proof import canonicalize_native_provider_fps
from generation_studio.h3_video_vae import native_graph_hash
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph


@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "FL2VA"])
def test_comfy_float_coercion_matches_fenced_submitted_graph(mode):
    graph = h3_native_t2va_graph()
    output = next(n for n in graph.values() if n.get("class_type") == "DaSiWa_EnhancedVideoCombine")
    output["inputs"]["frame_rate"] = 24
    original = copy.deepcopy(graph)
    canonicalize_native_provider_fps(graph)
    assert type(output["inputs"]["frame_rate"]) is float
    output["inputs"]["frame_rate"] = 24
    assert graph == original
    output["inputs"]["frame_rate"] = 24.0
    submitted = native_graph_hash(graph)
    history = copy.deepcopy(graph)
    next(n for n in history.values() if n.get("class_type") == "DaSiWa_EnhancedVideoCombine")["inputs"]["frame_rate"] = float(24)
    assert _history_provider_graph_hash({"prompt": [0, "prompt", history]}) == submitted
    other = next(n for n in history.values() if n.get("class_type") != "DaSiWa_EnhancedVideoCombine")
    other["inputs"]["unexpected"] = 1
    assert _history_provider_graph_hash({"prompt": [0, "prompt", history]}) != submitted


@pytest.mark.parametrize("fps", [True, False, "24", None, 0, -1, 241, float("nan"), float("inf")])
def test_invalid_fps_rejected_without_mutation(fps):
    graph = h3_native_t2va_graph()
    node = next(n for n in graph.values() if n.get("class_type") == "DaSiWa_EnhancedVideoCombine")
    node["inputs"]["frame_rate"] = fps
    before = copy.deepcopy(graph)
    with pytest.raises(ValueError):
        canonicalize_native_provider_fps(graph)
    assert graph.keys() == before.keys()
    assert node["inputs"]["frame_rate"] is fps


def test_ambiguous_output_rejected():
    graph = h3_native_t2va_graph()
    node = next(n for n in graph.values() if n.get("class_type") == "DaSiWa_EnhancedVideoCombine")
    graph["extra"] = copy.deepcopy(node)
    with pytest.raises(ValueError):
        canonicalize_native_provider_fps(graph)
