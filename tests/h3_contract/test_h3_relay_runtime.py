from types import SimpleNamespace

import pytest
from generation_studio.h3_relay import (
    RECIPE_ID,
    build_relay_candidate,
    candidate_workflow_definition,
)
from generation_studio.h3_relay_runtime import (
    PROOFS,
    RelayProofError,
    validate_history,
    validate_media_facts,
    validate_version,
)
from generation_studio.workflow import WorkflowRegistry


def version(method="h3"):
    definition = candidate_workflow_definition(recipe_id=RECIPE_ID, method=method)
    record = WorkflowRegistry().register(definition)
    return {"immutable": True, "definition_hash": record.definition_hash, "compiled_graph_hash": record.compiled_graph_hash,
            "compiled_graph": record.compiled_graph, "studio_definition": definition.model_dump(mode="json")}


def history(method="h3"):
    graph = build_relay_candidate(recipe_id=RECIPE_ID, method=method, seed=101).graph
    graph["6"]["inputs"]["prompt"] = "A lively hand-drawn anime action scene: two friendly robot couriers race across a sunny rooftop, leap between buildings, and land together. Smooth camera tracking, expressive motion, crisp ink lines. Bright upbeat instrumental music with footsteps and wind sounds."
    stem = "fast_tail_" if method == "h3_fast_tail" else ""
    graph["14"]["inputs"]["filename_prefix"] = "codex_validation/h3_relay_A_20261103/" + stem + "preview"
    graph["21"]["inputs"]["filename_prefix"] = "codex_validation/h3_relay_A_20261103/" + stem + "final"
    def entry(label): return {"filename": stem + label + "_00001-audio.mp4", "subfolder": "codex_validation/h3_relay_A_20261103", "type": "output"}
    return {"prompt": [0, PROOFS[method]["prompt_id"], graph], "status": {"completed": True, "status_str": "success"},
            "outputs": {"14": {"gifs": [entry("preview")], "images": [entry("preview")]}, "21": {"gifs": [entry("final")]}}}


def facts(width=960, height=544):
    return {"width": width, "height": height, "fps": 24, "frames": 124, "codec": "h264", "audio_rate": 32000,
            "audio_channels": 2, "audio_codec": "aac", "pcm_sha256": "a" * 64, "samples": 248400, "nonzero": True}


def test_exact_history_and_version_and_media():
    assert validate_version(version(), method="h3", hires=True)["prompt_id"] == PROOFS["h3"]["prompt_id"]
    assert set(validate_history(history(), method="h3", prompt_id=PROOFS["h3"]["prompt_id"])) == {"14", "21"}
    validate_media_facts(facts(), facts(1920, 1088))


@pytest.mark.parametrize("mutation", ["bad_hash", "wrong_method", "base", "bool_hires", "mutable", "extra_lora"])
def test_version_rejects_uncertified_identity(mutation):
    v = version(); method, hires = "h3", True
    if mutation == "bad_hash": v["compiled_graph_hash"] = "0" * 64
    if mutation == "wrong_method": method = "h3_fast_tail"
    if mutation == "base": hires = False
    if mutation == "bool_hires": hires = 1
    if mutation == "mutable": v["immutable"] = False
    if mutation == "extra_lora": v["compiled_graph"]["1"]["inputs"]["lora"] = "other"
    with pytest.raises(ValueError): validate_version(v, method=method, hires=hires)


@pytest.mark.parametrize("mutation", ["wrong_id", "missing", "preview_only", "duplicate", "traversal", "bad_graph", "fake_success"])
def test_history_rejects_wrong_or_unsafe_proof(mutation):
    h = history(); prompt_id = PROOFS["h3"]["prompt_id"]
    if mutation == "wrong_id": prompt_id = PROOFS["h3_fast_tail"]["prompt_id"]
    if mutation == "missing": h["outputs"] = {}
    if mutation == "preview_only": del h["outputs"]["21"]
    if mutation == "duplicate": h["outputs"]["21"]["gifs"].append({"filename": "other.mp4", "subfolder": "codex_validation/h3_relay_A_20261103", "type": "output"})
    if mutation == "traversal": h["outputs"]["21"]["gifs"][0]["filename"] = "../escape.mp4"
    if mutation == "bad_graph": h["prompt"][2]["15"]["inputs"]["strength_model"] = 1.0
    if mutation == "fake_success": h["status"]["completed"] = False
    with pytest.raises(ValueError): validate_history(h, method="h3", prompt_id=prompt_id)


@pytest.mark.parametrize("field,value", [("width", True), ("width", 960), ("fps", float("nan")), ("frames", 123), ("audio_channels", 1), ("nonzero", False), ("pcm_sha256", "b" * 64)])
def test_media_rejects_incorrect_facts(field, value):
    a, b = facts(), facts(1920, 1088); b[field] = value
    with pytest.raises(RelayProofError): validate_media_facts(a, b)


@pytest.mark.asyncio
async def test_collector_requires_live_exact_bytes_and_loader_winners(monkeypatch, tmp_path):
    import hashlib
    from unittest.mock import AsyncMock

    from generation_studio import h3_relay_runtime as runtime

    v = version(); h = history(); graph = v["compiled_graph"]
    payloads = {"14": b"preview", "21": b"final"}
    proof = dict(runtime.PROOFS["h3"])
    for node, data in payloads.items(): proof[node] = hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(runtime.PROOFS, "h3", proof)
    required = candidate_workflow_definition(recipe_id=RECIPE_ID, method="h3")
    classes = {node["class_type"] for node in graph.values()}
    inputs, enums = {}, {}
    for node in graph.values():
        cls = node["class_type"]; inputs.setdefault(cls, set()).update(node["inputs"])
    for node_id, field in (("1", "unet_name"), ("3", "clip_name"), ("4", "vae_name"), ("5", "vae_name"), ("15", "lora_name"), ("17", "vae_name"), ("18", "upscaler")):
        node = graph[node_id]; enums.setdefault(node["class_type"], {}).setdefault(field, []).append(node["inputs"][field])
    caps = SimpleNamespace(available=True, node_classes=classes, models=required.required_models, node_inputs=inputs, node_input_enums=enums)
    adapter = SimpleNamespace(capabilities=AsyncMock(return_value=caps), history=AsyncMock(return_value=h),
                              fetch_output=AsyncMock(side_effect=lambda ref: payloads[ref.node_id]))
    monkeypatch.setattr(runtime, "decode_video", lambda payload: facts() if payload == b"preview" else facts(1920, 1088))
    keys = ("unet", "clip", "video_vae", "audio_vae", "taeh3", "dmad")
    paths = {}
    for key in keys:
        path = tmp_path / key; path.write_bytes(key.encode()); paths[key] = (path, hashlib.sha256(key.encode()).hexdigest())
    monkeypatch.setattr(runtime, "fixed_dependency_paths", lambda: paths)
    async def resolver(key): return paths[key][0]
    result = await runtime.collect_known_relay_proof(v, method="h3", hires=True, adapter=adapter, resolve_loader_winner=resolver)
    assert result["final_sha256"] == proof["21"] and result["preview_sha256"] == proof["14"]
    with pytest.raises(RelayProofError, match="resolver"):
        await runtime.collect_known_relay_proof(v, method="h3", hires=True, adapter=adapter)
    paths["dmad"][0].write_bytes(b"changed")
    with pytest.raises(RelayProofError, match="checksum"):
        await runtime.collect_known_relay_proof(v, method="h3", hires=True, adapter=adapter, resolve_loader_winner=resolver)


@pytest.mark.asyncio
async def test_collector_rejects_missing_history_before_reading_files():
    from unittest.mock import AsyncMock

    from generation_studio import h3_relay_runtime as runtime
    graph = version()["compiled_graph"]; required = candidate_workflow_definition(recipe_id=RECIPE_ID, method="h3")
    inputs, enums = {}, {}
    for node in graph.values(): inputs.setdefault(node["class_type"], set()).update(node["inputs"])
    for node_id, field in (("1", "unet_name"), ("3", "clip_name"), ("4", "vae_name"), ("5", "vae_name"), ("15", "lora_name"), ("17", "vae_name"), ("18", "upscaler")):
        node = graph[node_id]; enums.setdefault(node["class_type"], {}).setdefault(field, []).append(node["inputs"][field])
    caps = SimpleNamespace(available=True, node_classes={x["class_type"] for x in graph.values()}, models=required.required_models, node_inputs=inputs, node_input_enums=enums)
    adapter = SimpleNamespace(capabilities=AsyncMock(return_value=caps), history=AsyncMock(return_value={}), fetch_output=AsyncMock())
    with pytest.raises(RelayProofError, match="history"):
        await runtime.collect_known_relay_proof(version(), method="h3", hires=True, adapter=adapter)
    adapter.fetch_output.assert_not_awaited()
