from copy import deepcopy

import pytest
from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.h3_relay import (
    BASE_RECIPE_ID,
    RECIPE_ID,
    build_relay_candidate,
    candidate_workflow_definition,
)
from generation_studio.h3_relay_runtime import validate_fresh_history, validate_fresh_version
from generation_studio.workflow import WorkflowRegistry


@pytest.mark.parametrize("hires", [False, True])
@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
def test_fresh_reservation_and_version(hires, method):
    recipe = RECIPE_ID if hires else BASE_RECIPE_ID
    definition = candidate_workflow_definition(recipe_id=recipe, method=method)
    record = WorkflowRegistry().register(definition)
    version = {"workflow_version_id": "wfv_test", "immutable": True,
               "definition_hash": record.definition_hash, "compiled_graph_hash": record.compiled_graph_hash,
               "compiled_graph": record.compiled_graph, "studio_definition": definition.model_dump(mode="json")}
    assert validate_fresh_version(version, version_id="wfv_test", method=method, hires=hires) == recipe
    with pytest.raises(ValueError):
        validate_fresh_version(version, version_id="wfv_other", method=method, hires=hires)
    graph = build_relay_candidate(recipe_id=recipe, method=method, seed=101).graph
    nodes = ("14", "21") if hires else ("14",)
    outputs = {}
    for node in nodes:
        name = "test_" + node
        graph[node]["inputs"]["filename_prefix"] = "codex_validation/h3_relay_A_20261103/" + name
        outputs[node] = {"gifs": [{"filename": name + "_00001.mp4", "subfolder": "codex_validation/h3_relay_A_20261103", "type": "output"}]}
    history = {"prompt": [0, "fresh-id", graph], "status": {"completed": True, "status_str": "success"}, "outputs": outputs}
    reservation = {"workflow_version_id": "wfv_test", "state": "submitted", "prompt_id": "fresh-id", "graph_hash": _history_provider_graph_hash(history)}
    assert set(validate_fresh_history(history, reservation, version_id="wfv_test", method=method, hires=hires)) == set(nodes)
    bad = deepcopy(history); del bad["outputs"]["21" if hires else "14"]
    with pytest.raises(ValueError):
        validate_fresh_history(bad, reservation, version_id="wfv_test", method=method, hires=hires)
    bad = deepcopy(reservation); bad["graph_hash"] = "0" * 64
    with pytest.raises(ValueError):
        validate_fresh_history(history, bad, version_id="wfv_test", method=method, hires=hires)
    bad = deepcopy(reservation); bad["state"] = "uncertain"
    with pytest.raises(ValueError):
        validate_fresh_history(history, bad, version_id="wfv_test", method=method, hires=hires)
    bad = deepcopy(history); bad["outputs"]["unexpected"] = {}
    with pytest.raises(ValueError):
        validate_fresh_history(bad, reservation, version_id="wfv_test", method=method, hires=hires)
    bad = deepcopy(history); bad["outputs"]["14"]["gifs"][0]["filename"] = "../escape.mp4"
    with pytest.raises(ValueError):
        validate_fresh_history(bad, reservation, version_id="wfv_test", method=method, hires=hires)
    bad = deepcopy(version); bad["compiled_graph_hash"] = "0" * 64
    with pytest.raises(ValueError):
        validate_fresh_version(bad, version_id="wfv_test", method=method, hires=hires)


@pytest.mark.asyncio
@pytest.mark.parametrize("hires", [False, True])
async def test_technical_submit_replay_and_live_collection(tmp_path, monkeypatch, hires):
    import hashlib
    from types import SimpleNamespace

    from generation_studio import h3_relay_runtime as runtime

    method = "h3"; key = "proof-test-01"; source = "a" * 64; version_id = "wfv_test"
    graph = runtime.technical_graph(method=method, hires=hires, proof_key=key)
    nodes = ("14", "21") if hires else ("14",)
    outputs = {node: {"gifs": [{"filename": key + "_" + node + "_00001.mp4", "subfolder": "codex_validation/h3_relay_A_20261103", "type": "output"}]} for node in nodes}
    history = {"prompt": [0, "new-proof-id", graph], "status": {"completed": True, "status_str": "success"}, "outputs": outputs}
    class Adapter:
        calls = 0
        async def submit_utility(self, actual, *, client_id):
            self.calls += 1; assert actual == graph and client_id.startswith("prn_")
            return SimpleNamespace(prompt_id="new-proof-id")
        async def history(self, prompt_id):
            assert prompt_id == "new-proof-id"; return history
        async def fetch_output(self, ref):
            return ref.node_id.encode()
    def facts(data):
        return {"width": 1920 if data == b"21" else 960, "height": 1088 if data == b"21" else 544,
                "fps": 24.0, "frames": 124, "codec": "h264", "audio_rate": 32000, "audio_channels": 2,
                "audio_codec": "aac", "pcm_sha256": "a" * 64, "samples": 248400, "nonzero": True}
    monkeypatch.setattr(runtime, "decode_video", facts)
    adapter = Adapter(); path = tmp_path / "receipt.json"
    kwargs = {"adapter": adapter, "path": path, "version_id": version_id, "source_hash": source, "method": method, "hires": hires, "proof_key": key}
    intent = await runtime.submit_technical_proof(**kwargs)
    assert await runtime.submit_technical_proof(**kwargs) == intent
    assert adapter.calls == 1
    evidence = await runtime.collect_technical_proof(adapter=adapter, intent=intent, version_id=version_id,
        source_hash=source, method=method, hires=hires, proof_key=key)
    final = "21" if hires else "14"
    assert evidence["source_hash"] == evidence["compiled_graph_hash"] == source
    assert evidence["output_reference"]["node_id"] == final
    assert evidence["output_sha256"] == hashlib.sha256(final.encode()).hexdigest()
    history["outputs"].pop(final)
    with pytest.raises(ValueError):
        await runtime.collect_technical_proof(adapter=adapter, intent=intent, version_id=version_id,
            source_hash=source, method=method, hires=hires, proof_key=key)


@pytest.mark.asyncio
async def test_uncertain_submit_never_reposts(tmp_path):
    from generation_studio.h3_relay_runtime import submit_technical_proof
    class Adapter:
        calls = 0
        async def submit_utility(self, graph, *, client_id):
            self.calls += 1
            raise TimeoutError("unknown outcome")
    adapter = Adapter()
    kwargs = {"adapter": adapter, "path": tmp_path / "receipt.json", "version_id": "wfv_test", "source_hash": "a" * 64,
                  "method": "h3", "hires": False, "proof_key": "proof-test-01"}
    with pytest.raises(TimeoutError):
        await submit_technical_proof(**kwargs)
    with pytest.raises(ValueError, match="uncertain"):
        await submit_technical_proof(**kwargs)
    assert adapter.calls == 1


@pytest.mark.asyncio
async def test_dependency_checks_enforce_winner_and_sha(tmp_path, monkeypatch):
    import hashlib

    from generation_studio import h3_relay_runtime as runtime

    names = ("unet", "clip", "video_vae", "audio_vae")
    paths = {}
    for name in names:
        path = tmp_path / name
        path.write_bytes(name.encode())
        paths[name] = (path, hashlib.sha256(name.encode()).hexdigest())
    monkeypatch.setattr(runtime, "fixed_dependency_paths", lambda: paths)
    monkeypatch.setattr(runtime, "resolve_portable_winners", lambda _: {name: paths[name][0] for name in names})
    result = await runtime.check_technical_dependencies({}, hires=False, method="h3")
    assert set(result) == set(names)
    paths["unet"][0].write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        await runtime.check_technical_dependencies({}, hires=False, method="h3")
    wrong = tmp_path / "other"
    wrong.write_bytes(b"unet")
    monkeypatch.setattr(runtime, "resolve_portable_winners", lambda _: {**{name: paths[name][0] for name in names}, "unet": wrong})
    with pytest.raises(ValueError, match="winner mismatch"):
        await runtime.check_technical_dependencies({}, hires=False, method="h3")


@pytest.mark.asyncio
@pytest.mark.parametrize("video_vae_id", ["official", "seamless_anime"])
@pytest.mark.parametrize("hires", [False, True])
async def test_fresh_evidence_passes_existing_registry_gate(monkeypatch, hires, video_vae_id):
    from generation_studio import h3_relay_runtime as runtime
    from generation_studio.workflow import _verify_runtime_evidence

    method, proof_key, version_id = "h3", "proof-gate-01", "wfv_test"
    recipe = RECIPE_ID if hires else BASE_RECIPE_ID
    definition = candidate_workflow_definition(recipe_id=recipe, method=method, video_vae_id=video_vae_id)
    record = WorkflowRegistry().register(definition)
    source = record.compiled_graph_hash
    intent = runtime.technical_intent(version_id=version_id, source_hash=source, method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    intent.update(state="submitted", prompt_id="proof-id-01")
    graph = runtime.technical_graph(method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    nodes = ("14", "21") if hires else ("14",)
    outputs = {node: {"gifs": [{"filename": proof_key + "_" + node + "_00001.mp4", "subfolder": "codex_validation/h3_relay_A_20261103", "type": "output"}]} for node in nodes}
    history = {"prompt": [0, intent["prompt_id"], graph], "status": {"completed": True, "status_str": "success"}, "outputs": outputs}
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    class Adapter:
        async def history(self, prompt_id): return history
        async def fetch_output(self, ref): return bytes([0, 0, 0, 24]) + b"ftypisom" + ref.node_id.encode()
    def facts(payload):
        final = payload.endswith(b"21")
        return {"width": 1920 if final else 960, "height": 1088 if final else 544, "fps": 24.0,
                "frames": 124, "codec": "h264", "audio_rate": 32000, "audio_channels": 2,
                "audio_codec": "aac", "pcm_sha256": "a" * 64, "samples": 248400, "nonzero": True}
    monkeypatch.setattr(runtime, "decode_video", facts)
    adapter = Adapter()
    evidence = await runtime.collect_technical_proof(adapter=adapter, intent=intent, version_id=version_id,
        source_hash=source, method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    item = {"workflow_version_id": version_id, "compiled_graph_hash": source,
            "studio_definition": definition.model_dump(mode="json")}
    checked = await _verify_runtime_evidence(item, evidence, adapter)
    assert checked["status"] == "verified" and checked["provider_graph_hash"] == intent["graph_hash"]


def test_hash_cache_uses_only_unchanged_file_identity(tmp_path, monkeypatch):
    from pathlib import Path

    from generation_studio import h3_relay_runtime as runtime
    path = tmp_path / "weight"
    path.write_bytes(b"first")
    runtime._FILE_HASH_CACHE.clear()
    import hashlib
    expected = hashlib.sha256(b"first").hexdigest()
    first = runtime.sha256_file(path, expected=expected)
    original_open = Path.open
    reads = []
    def counted_open(self, *args, **kwargs):
        reads.append(self)
        return original_open(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", counted_open)
    assert runtime.sha256_file(path, expected=expected) == first and reads == []
    path.write_bytes(b"second-content")
    reads.clear()
    assert runtime.sha256_file(path, expected=expected) != first and len(reads) == 1


@pytest.mark.asyncio
async def test_seamless_dependency_winner_and_hash_must_match(tmp_path, monkeypatch):
    import hashlib

    from generation_studio import comfy, pika_h3_flex
    from generation_studio import h3_relay_runtime as runtime

    names = ("unet", "clip", "video_vae", "audio_vae")
    paths = {}
    for name in names:
        path = tmp_path / name
        path.write_bytes(name.encode())
        paths[name] = (path, hashlib.sha256(name.encode()).hexdigest())
    monkeypatch.setattr(runtime, "fixed_dependency_paths", lambda: paths.copy())
    monkeypatch.setattr(runtime, "resolve_portable_winners", lambda _, **kw: {name: paths[name][0] for name in names})
    monkeypatch.setattr(comfy, "reconstruct_vae_search_roots", list)
    monkeypatch.setattr(comfy, "resolve_comfy_vae_enum_file", lambda *_: paths["video_vae"][0])
    monkeypatch.setattr(pika_h3_flex, "SEAMLESS_VAE_SHA256", paths["video_vae"][1])
    result = await runtime.check_technical_dependencies({}, hires=False, method="h3", video_vae_id="seamless_anime")
    assert result["video_vae"] == paths["video_vae"][1]
    other = tmp_path / "wrong-winner"
    other.write_bytes(b"video_vae")
    monkeypatch.setattr(comfy, "resolve_comfy_vae_enum_file", lambda *_: other)
    with pytest.raises(ValueError, match="winners differ"):
        await runtime.check_technical_dependencies({}, hires=False, method="h3", video_vae_id="seamless_anime")
    monkeypatch.setattr(comfy, "resolve_comfy_vae_enum_file", lambda *_: paths["video_vae"][0])
    paths["video_vae"][0].write_bytes(b"wrong sha")
    with pytest.raises(ValueError, match="checksum mismatch"):
        await runtime.check_technical_dependencies({}, hires=False, method="h3", video_vae_id="seamless_anime")
