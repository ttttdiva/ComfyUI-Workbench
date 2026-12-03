"""過去の実行に結び付かない現ファイル/GPU を証拠にしない。"""

import pytest

from generation_studio.h3_native_fl2va_proof import produce_native_fl2va_receipt


def _timing_fixture():
    return {'streams': [{'nb_read_frames': '124', 'avg_frame_rate': '24/1', 'duration': '5.166667', 'start_time': '0'}],
            'frames': [{'best_effort_timestamp_time': f'{i / 24:.6f}'} for i in range(124)]}


def test_video_stream_timing_accepts_audio_container_padding():
    from generation_studio.h3_native_fl2va_proof import _validate_native_video_timing
    data = _timing_fixture()
    data['format'] = {'duration': '5.175000'}
    assert _validate_native_video_timing(data, 124) == 5167


@pytest.mark.parametrize('mutation', ['truncated', 'extra', 'fps', 'duration', 'timestamp', 'nan', 'count', 'start'])
def test_video_stream_timing_rejects_bad_frames_and_timestamps(mutation):
    from generation_studio.h3_native_fl2va_proof import _validate_native_video_timing
    data = _timing_fixture()
    if mutation == 'truncated': data['frames'].pop()
    elif mutation == 'extra': data['frames'].append(data['frames'][-1])
    elif mutation == 'fps': data['streams'][0]['avg_frame_rate'] = '25/1'
    elif mutation == 'duration': data['streams'][0]['duration'] = '5.175'
    elif mutation == 'timestamp': data['frames'][40]['best_effort_timestamp_time'] = '0'
    elif mutation == 'nan': data['frames'][40]['best_effort_timestamp_time'] = 'nan'
    elif mutation == 'start': data['streams'][0]['start_time'] = '-1'
    else: data['streams'][0]['nb_read_frames'] = '123'
    with pytest.raises(ValueError): _validate_native_video_timing(data, 124)


@pytest.mark.asyncio
async def test_receipt_fails_closed_without_submit_time_evidence():
    with pytest.raises(ValueError, match="matching verified Registry proof"):
        await produce_native_fl2va_receipt(session=None, scope=None, storage=None, source_graph={}, smoke={}, proof={}, selector="wsl_test",
            workflow_id="wfv_test", render_id="rpf_test", model_ids=[],
            expected_model_sha256="0" * 64, adapter=None, probe_output=None)


@pytest.mark.asyncio
async def test_materializer_checks_scoped_assets_cas_mime_dimensions_and_roles():
    import hashlib
    import io
    from types import SimpleNamespace
    from PIL import Image
    from generation_studio.h3_native_fl2va_proof import resolve_fl2va_asset_pair

    def png(colour, size=(16, 16)):
        b = io.BytesIO()
        Image.new("RGB", size, colour).save(b, format="PNG")
        return b.getvalue()
    data = {"ast_first": png("red"), "ast_last": png("blue")}
    rows = {}
    for asset_id, payload in data.items():
        sha = hashlib.sha256(payload).hexdigest()
        rows[asset_id] = SimpleNamespace(asset_id=asset_id, workspace_id="wsp_test", project_id="prj_test",
            state="ready", mime_type="image/png", byte_size=len(payload), checksum=sha,
            storage_key=f"objects/sha256/{sha[:2]}/{sha[2:4]}/{sha}", width=16, height=16)
    class Store:
        async def resolve_h3_media_metadata(self, scope, *, source_type, source_id):
            return rows[source_id]
    class Storage:
        def object_key(self, sha):
            return f"objects/sha256/{sha[:2]}/{sha[2:4]}/{sha}"
        def open(self, key):
            row = next(row for row in rows.values() if row.storage_key == key)
            return io.BytesIO(data[row.asset_id])
    scope = SimpleNamespace(workspace_id="wsp_test", project_id="prj_test")
    bindings = [{"role": "first_frame", "source_id": "ast_first"}, {"role": "last_frame", "source_id": "ast_last"}]
    async def resolve(items=bindings):
        return await resolve_fl2va_asset_pair(store=Store(), storage=Storage(), scope=scope, asset_bindings=items)
    result = await resolve()
    assert result["first_frame"]["checksum"] == rows["ast_first"].checksum
    assert result["last_frame"]["bytes"] == data["ast_last"]
    with pytest.raises(ValueError, match="roles"):
        await resolve([bindings[0], bindings[0]])
    rows["ast_last"].project_id = "prj_other"
    with pytest.raises(ValueError, match="metadata"):
        await resolve()
    rows["ast_last"].project_id = "prj_test"
    data["ast_last"] = png("green")
    with pytest.raises(ValueError, match="CAS bytes"):
        await resolve()


@pytest.mark.asyncio
async def test_materializer_rejects_distinct_dimensions_and_bad_mime():
    import hashlib
    import io
    from types import SimpleNamespace
    from PIL import Image
    from generation_studio.h3_native_fl2va_proof import resolve_fl2va_asset_pair
    def png(size):
        stream = io.BytesIO()
        Image.new("RGB", size).save(stream, format="PNG")
        return stream.getvalue()
    payloads = {"ast_first": png((16, 16)), "ast_last": png((32, 16))}
    rows = {}
    for name, payload in payloads.items():
        sha = hashlib.sha256(payload).hexdigest()
        rows[name] = SimpleNamespace(asset_id=name, workspace_id="wsp", project_id="prj", state="ready",
            mime_type="image/png", byte_size=len(payload), checksum=sha, storage_key=sha, width=None, height=None)
    class Store:
        async def resolve_h3_media_metadata(self, scope, *, source_type, source_id):
            return rows[source_id]
    class Storage:
        def object_key(self, checksum):
            return checksum
        def open(self, key):
            return io.BytesIO(payloads[next(name for name, row in rows.items() if row.storage_key == key)])
    bindings = [{"role": "first_frame", "source_id": "ast_first"}, {"role": "last_frame", "source_id": "ast_last"}]
    scope = SimpleNamespace(workspace_id="wsp", project_id="prj")
    with pytest.raises(ValueError, match="dimensions differ"):
        await resolve_fl2va_asset_pair(store=Store(), storage=Storage(), scope=scope, asset_bindings=bindings)
    rows["ast_first"].mime_type = "image/jpeg"
    with pytest.raises(ValueError, match="CAS bytes"):
        await resolve_fl2va_asset_pair(store=Store(), storage=Storage(), scope=scope, asset_bindings=bindings)


def test_fenced_events_bind_roles_prompt_and_attempt_to_bound_graph():
    from copy import deepcopy
    from types import SimpleNamespace
    from generation_studio.h3_native_fl2va_proof import validate_fl2va_fenced_events
    roles = ("first_frame", "last_frame")
    pins = {role: {"asset_id": "ast_" + role, "checksum": "a" * 64, "staged_name": role + ".png",
                   "mime_type": "image/png", "width": 16, "height": 16} for role in roles}
    graph = {"6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {role: ["__studio_h3_load_" + role, 0] for role in roles}}}
    graph.update({"__studio_h3_load_" + role: {"class_type": "LoadImage", "inputs": {"image": role + ".png"}} for role in roles})
    pre = {"workflow_version_id": "wfv_test", "render_profile_id": "rpf_test", "source_graph_hash": "b" * 64,
           "provider_graph_hash": "c" * 64, "attempt": 2, "fencing_token": 10, "inputs": pins}
    submitted = {"prompt_id": "p1", "provider_graph_hash": "c" * 64, "attempt": 2, "fencing_token": 10}
    args = dict(run=SimpleNamespace(prompt_id="p1", status="succeeded", attempt=2), pre=pre, submitted=submitted,
                workflow_id="wfv_test", render_id="rpf_test", source_hash="b" * 64,
                provider_hash="c" * 64, prompt_id="p1", bound_graph=graph)
    assert validate_fl2va_fenced_events(**args) == pins
    assert validate_fl2va_fenced_events(**{**args, "run": SimpleNamespace(prompt_id="p1", status="succeeded", attempt=3)}) == pins
    with pytest.raises(ValueError, match="transport"):
        validate_fl2va_fenced_events(**{**args, "run": SimpleNamespace(prompt_id="p1", status="succeeded", attempt=1)})
    bad = deepcopy(submitted)
    bad["fencing_token"] = 11
    with pytest.raises(ValueError, match="transport"):
        validate_fl2va_fenced_events(**{**args, "submitted": bad})
    bad_graph = deepcopy(graph)
    bad_graph["6"]["inputs"]["last_frame"] = ["__studio_h3_load_first_frame", 0]
    with pytest.raises(ValueError, match="loader"):
        validate_fl2va_fenced_events(**{**args, "bound_graph": bad_graph})


@pytest.mark.asyncio
async def test_observed_comfy_config_is_server_derived_and_requires_unique_cuda(monkeypatch):
    import generation_studio.comfy as comfy
    from generation_studio.h3_native_fl2va_proof import capture_observed_comfy_config
    response = {"system": {"comfyui_version": "1.0"}, "devices": [{"name": "cuda:0 GPU"}]}
    monkeypatch.setattr(comfy, "_decode_comfy_mapping", lambda raw, endpoint: response)
    class Adapter:
        base_url = "http://127.0.0.1:8188"
        async def _request(self, method, path):
            return object()
    obs = await capture_observed_comfy_config(Adapter())
    assert obs["gpu_device"] == "cuda:0"
    assert obs["gpu_profile"].startswith("observed-server-config-")
    response["devices"].append({"name": "cuda:0 Other"})
    with pytest.raises(ValueError, match="unique CUDA"):
        await capture_observed_comfy_config(Adapter())


@pytest.mark.asyncio
async def test_terminal_run_output_links_are_scoped_and_not_part_of_reserved_digest():
    from types import SimpleNamespace
    from generation_studio.h3_native_fl2va_proof import _reserved_request_without_outputs
    scope = SimpleNamespace(workspace_id="wsp", project_id="prj")
    run = SimpleNamespace(id="run_1", output_version_id="outv_1", manifest_id="man_1")
    sha = "a" * 64
    version = SimpleNamespace(id="outv_1", asset_id="ast_output", manifest_id="man_1", immutable=True,
                              checksum=sha, provenance_json={"related_assets": [{"asset_id": "ast_preview", "checksum": "b" * 64}]})
    assets = [SimpleNamespace(id="ast_output", checksum=sha), SimpleNamespace(id="ast_preview", checksum="b" * 64)]
    class Rows:
        def __init__(self, values): self.values = values
        def all(self): return self.values
    class Session:
        async def scalars(self, stmt):
            return Rows([version] if "output_versions" in str(stmt) else assets)
    request = {"prompt": "original", "output_asset_ids": ["ast_output"], "output_version_ids": ["outv_1"], "related_asset_ids": ["ast_preview"]}
    with pytest.raises(ValueError, match="output linkage missing"):
        await _reserved_request_without_outputs(Session(), scope, SimpleNamespace(id="run_1", output_version_id=None), {"prompt": "original"}, sha)
    original = await _reserved_request_without_outputs(Session(), scope, run, request, sha)
    assert original == {"prompt": "original"}
    from generation_studio.repository import body_digest
    changed = await _reserved_request_without_outputs(Session(), scope, run, {**request, "prompt": "altered"}, sha)
    assert body_digest(changed) != body_digest(original)
    with pytest.raises(ValueError, match="related assets"):
        await _reserved_request_without_outputs(Session(), scope, run, {**request, "related_asset_ids": ["ast_forged"]}, sha)
    with pytest.raises(ValueError, match="output linkage"):
        await _reserved_request_without_outputs(Session(), scope, run, {**request, "output_version_ids": ["outv_forged"]}, sha)
    with pytest.raises(ValueError, match="checksum"):
        await _reserved_request_without_outputs(Session(), scope, run, request, "c" * 64)

@pytest.mark.asyncio
async def test_native_technical_modes_require_exact_asset_roles():
    from generation_studio.h3_native_fl2va_proof import resolve_native_technical_assets
    assert await resolve_native_technical_assets(store=None, storage=None, scope=None, asset_bindings=[], mode="T2VA") == {}
    with pytest.raises(ValueError):
        await resolve_native_technical_assets(store=None, storage=None, scope=None, asset_bindings=[], mode="I2VA")
    with pytest.raises(ValueError):
        await resolve_native_technical_assets(store=None, storage=None, scope=None, asset_bindings=[], mode="RF2VA")


def test_native_technical_fence_requires_mode_and_prompt():
    from types import SimpleNamespace
    from generation_studio.h3_native_fl2va_proof import validate_fl2va_fenced_events
    run = SimpleNamespace(prompt_id="prompt", status="succeeded", attempt=1)
    pre = {"workflow_version_id":"w", "render_profile_id":"r", "source_graph_hash":"source", "provider_graph_hash":"bound", "attempt":1, "fencing_token":1, "inputs":{}}
    post = {"prompt_id":"prompt", "provider_graph_hash":"bound", "attempt":1, "fencing_token":1}
    graph = {"1": {"class_type":"MiniMaxH3ImageToVideo", "inputs":{}}}
    kw = dict(run=run, pre=pre, submitted=post, workflow_id="w", render_id="r", source_hash="source", provider_hash="bound", prompt_id="prompt", bound_graph=graph)
    assert validate_fl2va_fenced_events(**kw, mode="T2VA") == {}
    with pytest.raises(ValueError):
        validate_fl2va_fenced_events(**kw, mode="I2VA")
    post["prompt_id"] = "other"
    with pytest.raises(ValueError):
        validate_fl2va_fenced_events(**kw, mode="T2VA")


@pytest.mark.asyncio
async def test_native_technical_rejects_changed_observed_server_config(monkeypatch):
    from generation_studio import h3_native_fl2va_proof as proof
    async def observed(adapter):
        return {"device": "configured-device-b"}
    monkeypatch.setattr(proof, "capture_observed_comfy_config", observed)
    with pytest.raises(ValueError, match="configuration changed"):
        await proof.verify_native_observed_config({"gpu_observation": {"device": "configured-device-a"}}, object())
    await proof.verify_native_observed_config({"gpu_observation": {"device": "configured-device-b"}}, object())


def test_model_digest_reuses_only_unchanged_file_identity(tmp_path, monkeypatch):
    import hashlib
    import os

    from generation_studio import h3_native_fl2va_proof as proof
    from generation_studio.h3_production_runtime import _RuntimeArtifactHashes

    monkeypatch.setattr(proof, "_MODEL_HASHES", _RuntimeArtifactHashes(max_entries=4))
    original = hashlib.file_digest
    calls = []

    def measured(stream, algorithm):
        calls.append(1)
        return original(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", measured)
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"first-model")
    first = proof._digest(model)
    assert first == hashlib.sha256(b"first-model").hexdigest()
    assert proof._digest(model) == first
    assert len(calls) == 1

    before = model.stat()
    replacement = tmp_path / "replacement.safetensors"
    replacement.write_bytes(b"other-model")
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, model)
    assert proof._digest(model) == hashlib.sha256(b"other-model").hexdigest()
    assert len(calls) == 2


def test_model_digest_does_not_cache_file_changed_during_hash(tmp_path, monkeypatch):
    import hashlib

    from generation_studio import h3_native_fl2va_proof as proof
    from generation_studio.h3_production_runtime import _RuntimeArtifactHashes

    cache = _RuntimeArtifactHashes(max_entries=4)
    monkeypatch.setattr(proof, "_MODEL_HASHES", cache)
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"before")
    original = hashlib.file_digest

    def changed(stream, algorithm):
        result = original(stream, algorithm)
        model.write_bytes(b"after-modification")
        return result

    monkeypatch.setattr(hashlib, "file_digest", changed)
    with pytest.raises(ValueError, match="changed while hashing"):
        proof._digest(model)
    assert not cache.entries
    monkeypatch.setattr(hashlib, "file_digest", original)
    assert proof._digest(model) == hashlib.sha256(b"after-modification").hexdigest()
