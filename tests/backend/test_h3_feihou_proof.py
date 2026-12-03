import copy
import hashlib
import json

import pytest

from packages.generation_studio.h3_feihou_proof import validate_feihou_history, feihou_normalized_graph_hash


def sample():
    graph = {"output": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "studio_feihou"}},
             "setup": {"class_type": "FeiHouEasyH3Setup", "inputs": {"seconds": 5, "fps": 24, "width": 960}}}
    digest = hashlib.sha256(json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    pin = dict(model_name="model", text_encoder_name="encoder", video_vae_name="vae", audio_vae_name="audio",
               latent_upscaler_name="upscaler", object_info_hash="schema")
    item = {"compiled_graph": graph, "compiled_graph_hash": digest,
            "studio_definition": {"graph_template": graph, "runtime_bindings": {"feihou": pin}}}
    history = {"prompt": [0, "prompt", copy.deepcopy(graph)], "provider_graph_hash": digest,
               "status": {"completed": True, "status_str": "success"}}
    return item, history, "schema"


def test_fixed_graph_smoke_is_accepted():
    validate_feihou_history(*sample())


def test_comfy_float_normalization_accepted():
    item, history, schema = sample()
    inputs = history["prompt"][2]["setup"]["inputs"]
    inputs["seconds"], inputs["fps"] = 5.0, 24.0
    history["provider_graph_hash"] = feihou_normalized_graph_hash(item["compiled_graph"])
    validate_feihou_history(item, history, schema)


@pytest.mark.parametrize("key,value", [("seconds", 6.0), ("fps", 25.0), ("width", 960.0)])
def test_other_graph_changes_rejected_even_with_recalculated_hash(key, value):
    item, history, schema = sample()
    graph = history["prompt"][2]
    graph["setup"]["inputs"].update(seconds=5.0, fps=24.0)
    graph["setup"]["inputs"][key] = value
    history["provider_graph_hash"] = hashlib.sha256(json.dumps(graph, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError):
        validate_feihou_history(item, history, schema)


@pytest.mark.parametrize("change", ["graph", "provider_hash", "schema", "status", "bindings", "output"])
def test_changed_runtime_evidence_fails_closed(change):
    item, history, capabilities = sample()
    if change == "graph":
        history["prompt"][2]["output"]["inputs"]["filename_prefix"] = "other"
    elif change == "provider_hash":
        history["provider_graph_hash"] = "0" * 64
    elif change == "schema":
        capabilities = "changed"
    elif change == "status":
        history["status"]["completed"] = False
    elif change == "bindings":
        item["studio_definition"]["runtime_bindings"]["extra"] = True
    else:
        item["compiled_graph"]["output"]["class_type"] = "Other"
    with pytest.raises(ValueError):
        validate_feihou_history(item, history, capabilities)
