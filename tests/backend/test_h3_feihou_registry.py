import hashlib
import json
from unittest.mock import patch

import pytest
from generation_studio.h3_feihou_registry import (
    MODELS,
    build_feihou_definition,
    validate_feihou_dependencies,
)


def test_selector_smoke_accepts_only_float_normalization():
    from generation_studio.h3_feihou_proof import feihou_normalized_graph_hash
    from generation_studio.video import _feihou_smoke_graph_matches

    graph = {"setup": {"class_type": "FeiHouEasyH3Setup", "inputs": {"fps": 24, "seconds": 5}},
             "output": {"class_type": "SaveVideo", "inputs": {}}}
    compiled = hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    normalized = feihou_normalized_graph_hash(graph)
    assert normalized != compiled
    smoke = {"source_hash": compiled, "compiled_graph_hash": compiled, "provider_graph_hash": normalized}
    assert _feihou_smoke_graph_matches(graph, compiled, smoke)
    assert not _feihou_smoke_graph_matches(graph, compiled, {**smoke, "provider_graph_hash": "a" * 64})
    assert not _feihou_smoke_graph_matches(graph, compiled, {**smoke, "source_hash": normalized})


def test_candidate_pins_requested_v06_and_schema():
    schema = {"node": {"input": {}}}
    with patch("generation_studio.h3_feihou_registry.feihou_schema_hash", return_value="a" * 64), patch("generation_studio.h3_feihou_registry.build_feihou_graph", return_value={"output": {"class_type": "SaveVideo", "inputs": {}}}) as graph:
        definition = build_feihou_definition(schema, model="v0.6-int8-convrot-v2",
            text_encoder_name="encoder.safetensors", video_vae_name="video.safetensors",
            audio_vae_name="audio.safetensors", latent_upscaler_name="up.safetensors")
    binding = definition.runtime_bindings["feihou"]
    assert binding["model_name"] == MODELS["v0.6-int8-convrot-v2"]
    assert len(binding["object_info_hash"]) == 64
    assert graph.call_args.kwargs["width"] == 256
    assert graph.call_args.kwargs["seconds"] == 5
    assert definition.required_models[0] == binding["model_name"]


def test_candidate_rejects_other_versions_and_paths():
    args = {"text_encoder_name": "encoder.safetensors", "video_vae_name": "video.safetensors",
                "audio_vae_name": "audio.safetensors", "latent_upscaler_name": "up.safetensors"}
    with pytest.raises(ValueError):
        build_feihou_definition({}, model="v0.8", **args)
    args["text_encoder_name"] = "../model"
    with pytest.raises(ValueError):
        build_feihou_definition({}, model="v0.6-bf16", **args)


def test_dependency_gate_rejects_unverified_or_changed_model():
    pins = {"model_sha256": "cff5558af4cbebb06447c2ab8f5ca2e97ccceb4fa3b9fdc0af0d6e546170bf53",
        "text_encoder_sha256": "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
        "video_vae_sha256": "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
        "audio_vae_sha256": "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
        "latent_upscaler_sha256": "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2",
        "node_revision": "f56dabe1e235144817936647c93c839769f683ae",
        "core_revision": "10570b911c2e5201a7f5217fd59fb5386d2eb19a",
        "core_diff_blob": "2d4c057e667fcae6d99f8c76f6587f011367474d",
        "file_identities": {key: {"size": 10, "mtime_ns": 3, "dev": 1, "ino": 2} for key in
            ("model_name", "text_encoder_name", "video_vae_name", "audio_vae_name", "latent_upscaler_name")}}
    validate_feihou_dependencies(pins, "v0.6-int8-convrot-v2")
    with pytest.raises(ValueError):
        validate_feihou_dependencies(pins, "v0.6-bf16")
    pins["file_identities"]["model_name"]["size"] = 0
    with pytest.raises(ValueError):
        validate_feihou_dependencies(pins, "v0.6-int8-convrot-v2")


def test_feihou_model_inputs_require_own_live_enum():
    from generation_studio.comfy import ComfyCapabilities
    from generation_studio.workflow import WorkflowDefinitionInput, _model_inventory_evidence
    loader = {"remix_model": "remix.safetensors", "text_encoder": "text.safetensors",
              "video_vae": "video.safetensors", "audio_vae": "audio.safetensors", "second_sampling_model": "none"}
    graph = {"loader": {"class_type": "FeiHouEasyH3RemixLoader", "inputs": loader},
             "up": {"class_type": "FeiHouEasyH3SampleEnhancer2nd", "inputs": {"latent_upscaler": "up.safetensors"}}}
    definition = WorkflowDefinitionInput(name="FeiHou", graph_template=graph)
    enums = {"FeiHouEasyH3RemixLoader": {key: (value,) for key, value in loader.items()},
             "FeiHouEasyH3SampleEnhancer2nd": {"latent_upscaler": ("up.safetensors",)}}
    caps = ComfyCapabilities(server_version="x", object_info_hash="x", node_classes=tuple(enums), node_input_enums=enums)
    models, _, exact, unknown, strict = _model_inventory_evidence(definition, caps)
    assert unknown == set() and "none" not in models
    assert exact == strict == {"remix.safetensors", "text.safetensors", "video.safetensors", "audio.safetensors", "up.safetensors"}
    enums["FeiHouEasyH3RemixLoader"]["remix_model"] = ("other.safetensors",)
    _, _, exact, _, strict = _model_inventory_evidence(definition, caps)
    assert "remix.safetensors" in strict - exact


@pytest.mark.parametrize("single_action", [False, True])
def test_operator_actions_keep_the_same_workflow_and_proof(monkeypatch, tmp_path, single_action):
    import asyncio
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from generation_studio.workflow import WorkflowDefinitionInput

    source = Path(__file__).resolve().parents[2] / "scripts" / "video-feihou-profile.py"
    spec = importlib.util.spec_from_file_location("feihou_operator_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    definition = WorkflowDefinitionInput(name="候補", runtime_bindings={"feihou": {"model_name": "test"}},
        graph_template={"output": {"class_type": "SaveVideo", "inputs": {"prefix": "日本語"}}})
    monkeypatch.setattr(module, "build_feihou_definition", lambda *a, **kw: definition)
    monkeypatch.setattr(module, "INTENT_DIR", tmp_path)
    monkeypatch.setattr(module, "_decode_comfy_mapping", lambda *a: {})
    helper = SimpleNamespace(_server_issued_scope=lambda *a, **kw: ({"comfy_host": "127.0.0.1"}, object()),
                             _database_url=lambda config: "postgresql://unused")
    fake_loader = SimpleNamespace(exec_module=lambda target: target.__dict__.update(helper.__dict__))
    monkeypatch.setattr(module, "importlib", SimpleNamespace(util=SimpleNamespace(
        spec_from_file_location=lambda *a: SimpleNamespace(loader=fake_loader),
        module_from_spec=lambda *a: SimpleNamespace())))
    class Engine:
        async def dispose(self): pass
    monkeypatch.setattr(module, "create_engine", lambda url: Engine())
    class Session:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        def begin(self): return self
    monkeypatch.setattr(module, "create_session_factory", lambda engine: Session)
    class Adapter:
        def __init__(self, *args): pass
        async def _request(self, *a): return object()
        async def queue(self): return {"queue_running": [], "queue_pending": []}
        async def submit_utility(self, graph, *, client_id):
            assert client_id.startswith("prn_") and len(client_id) == 28
            return SimpleNamespace(prompt_id="prompt123")
        async def history(self, prompt_id): return {"status": {"completed": True}}
    monkeypatch.setattr(module, "HttpComfyAdapter", Adapter)
    calls = []
    class Registry:
        def __init__(self, factory): pass
        async def create_definition(self, scope, payload, *, idempotency_key):
            import hashlib

            from generation_studio.workflow import WorkflowRegistry, canonical_json
            record = WorkflowRegistry().register(definition)
            calls.append(("register", idempotency_key))
            return {"workflow_version_id": "wfv_12345678", "definition_hash": record.definition_hash,
                    "compiled_graph_hash": hashlib.sha256(canonical_json(record.compiled_graph).encode()).hexdigest()}
        async def validate(self, scope, version_id, **kw): return {"preflight": "ready"}
        async def verify(self, scope, version_id, evidence, **kw):
            calls.append(("verify", version_id, evidence["prompt_id"]))
            return {"status": "verified"}
    monkeypatch.setattr(module, "PostgresWorkflowRegistry", Registry)
    async def dependencies(*a): return {"stable": True}
    async def require(*a): calls.append(("require", a[2]))
    async def stage(*a, **kw): calls.append(("stage", kw["workflow_id"])); return {"status": "STAGED"}
    async def promote(*a, **kw):
        assert await kw["check_dependencies"]({}) == {"stable": True}
        calls.append(("promote", kw["workflow_id"]))
        return {"status": "PROMOTED"}
    monkeypatch.setattr(module, "check_dependencies", dependencies)
    monkeypatch.setattr(module, "recheck_dependencies", lambda *a: None)
    monkeypatch.setattr(module, "validate_feihou_dependencies", lambda *a: None)
    monkeypatch.setattr(module, "_require_staged", require)
    monkeypatch.setattr(module, "stage_feihou_variant", stage)
    monkeypatch.setattr(module, "promote_feihou_variant", promote)
    monkeypatch.setattr(module, "_probe", lambda: object())
    args = SimpleNamespace(action="register", config=Path("unused"), model="v0.6-int8-convrot-v2",
        encoder="encoder", video_vae="video", audio_vae="audio", upscaler="up",
        workflow_version_id="wfv_12345678", proof_key="proof1234")
    actions = ("register", "stage", "run-proof", "verify-promote") if single_action else ("register", "stage", "run-proof", "verify", "promote")
    for action in actions:
        args.action = action
        result = asyncio.run(module.run(args))
        assert isinstance(result, dict)
    assert ("stage", args.workflow_version_id) in calls
    assert ("verify", args.workflow_version_id, "prompt123") in calls
    assert ("promote", args.workflow_version_id) in calls
    assert not (tmp_path / "proof1234.json").exists()


@pytest.mark.parametrize("normalized", [False, True])
def test_promote_passes_immutable_graph_to_history_verifier(monkeypatch, normalized):
    import asyncio
    import copy
    import hashlib
    from types import SimpleNamespace

    from generation_studio import (
        core,
        feihou_video_execution,
        h3_feihou_registry,
        video_media,
        workflow,
    )
    from generation_studio.h3_feihou_proof import validate_feihou_history

    graph = {"output": {"class_type": "SaveVideo", "inputs": {}},
             "setup": {"class_type": "FeiHouEasyH3Setup", "inputs": {"width": 256, "height": 256, "seconds": 5, "fps": 24}},
             "second": {"class_type": "Second", "inputs": {"upscale_by": 2}}}
    schema_hash = "c" * 64
    binding = {"model_name": MODELS["v0.6-int8-convrot-v2"], "text_encoder_name": "encoder",
               "video_vae_name": "video", "audio_vae_name": "audio", "latent_upscaler_name": "up",
               "object_info_hash": schema_hash}
    candidate = workflow.WorkflowDefinitionInput(name="candidate", graph_template=graph, runtime_bindings={"feihou": binding})
    graph_hash = hashlib.sha256(workflow.canonical_json(graph).encode()).hexdigest()
    actual_graph = copy.deepcopy(graph)
    if normalized:
        actual_graph["setup"]["inputs"].update(seconds=5.0, fps=24.0)
    provider_hash = hashlib.sha256(workflow.canonical_json(actual_graph).encode()).hexdigest()
    reference = {"node_id": "output", "filename": "clip.mp4", "subfolder": "", "type": "output"}
    evidence = {"status": "verified", "source_hash": graph_hash, "compiled_graph_hash": graph_hash,
                "provider_graph_hash": provider_hash, "output_reference": reference, "output_sha256": "d" * 64,
                "prompt_id": "prompt_test"}
    target = SimpleNamespace(immutable=True, definition_id="wfd_test", compiled_graph_hash=graph_hash,
        compiled_graph_json=graph, studio_definition_json=candidate.model_dump(mode="json"))
    render = SimpleNamespace(id="rpf_test", workflow_version_id="wfv_test", enabled=False, verification="unverified",
        required_models_json=[], required_custom_nodes_json=[], capability_ids_json=[],
        evidence_json={"selector_id": "wsl_test", "source": "feihou_candidate"})
    video = SimpleNamespace(workflow_version_id="wfv_test", render_profile_id="rpf_test", workflow_selector_id="wsl_test",
        enabled=False, verification="unverified", generation_model_ids_json=[h3_feihou_registry.comfy_unet_model_id(binding["model_name"])],
        adapter_ids_json=[h3_feihou_registry.ADAPTER_ID], supported_binding_roles_json=h3_feihou_registry.ROLES,
        pipeline_preset_ids_json=[], purpose="video_prompt", supported_codecs_json=["h264"], supports_audio=True, supports_poster=True)
    capability = SimpleNamespace(id="vcp_test", name="image_to_video", workflow_selector_ids_json=[],
        workflow_version_ids_json=[], render_profile_ids_json=[], generation_model_ids_json=[], adapter_ids_json=[],
        supported_binding_roles_json=[])
    rows = iter((target, render, video, SimpleNamespace(active_version_id="wfv_test"),
                 SimpleNamespace(available=True, evidence_json=evidence)))
    class Session:
        async def scalar(self, query): return next(rows)
        async def scalars(self, query): return SimpleNamespace(all=lambda: [capability])
        async def flush(self): pass
    class Adapter:
        async def fetch_output(self, reference): return b"payload"
    class Metadata:
        probe_source = "ffprobe"
        width = 512
        height = 512
        frame_rate = 24
        duration_ms = 5000
        video_codec = "h264"
        has_audio = True
        def validate(self, *args, **kwargs): pass
        def to_storage_metadata(self): return {}
    async def verify(item, given, adapter, **kwargs):
        history = {"status": {"completed": True, "status_str": "success"},
                   "prompt_graph": actual_graph, "provider_graph_hash": provider_hash}
        validate_feihou_history(item, history, schema_hash)
        return {"output_sha256": "d" * 64, "output_reference": reference, "prompt_id": "prompt_test",
                "provider_graph_hash": provider_hash}
    async def dependencies(pin): return {}
    async def probe(payload): return Metadata()
    monkeypatch.setattr(h3_feihou_registry, "build_feihou_definition", lambda *a, **kw: candidate)
    monkeypatch.setattr(h3_feihou_registry, "_assert_immutable_hashes", lambda row: None)
    monkeypatch.setattr(h3_feihou_registry, "validate_feihou_dependencies", lambda *a: None)
    monkeypatch.setattr(core, "_workflow_selector_id", lambda *a: "wsl_test")
    monkeypatch.setattr(workflow, "_verify_runtime_evidence", verify)
    monkeypatch.setattr(video_media, "VideoMetadata", Metadata)
    monkeypatch.setattr(feihou_video_execution, "feihou_expected_output", lambda *a: {"width": 512, "height": 512, "duration_ms": 5000})
    scope = SimpleNamespace(workspace_id="workspace", project_id="project", can_admin=lambda: True)
    result = asyncio.run(h3_feihou_registry.promote_feihou_variant(Session(), scope, object_info={},
        model="v0.6-int8-convrot-v2", text_encoder_name="encoder", video_vae_name="video", audio_vae_name="audio",
        latent_upscaler_name="up", workflow_id="wfv_test", render_id="rpf_test", video_id="vpf_test",
        adapter=Adapter(), check_dependencies=dependencies, probe_output=probe))
    assert result["status"] == "PROMOTED"
    assert render.enabled and video.enabled


def test_quick_recheck_rejects_code_drift(monkeypatch):
    from pathlib import Path

    from generation_studio import h3_feihou_runtime as runtime

    seen = []
    monkeypatch.setattr(runtime, "verify_feihou_file_identities", lambda *a, **kw: seen.append("identity"))
    root = Path("runtime-root")
    monkeypatch.setattr(runtime, "_runtime_paths", lambda config: (root, None, None))
    diff = b"sample-diff"
    node = root / "custom_nodes" / "ComfyUI-FeiHou-Easy-H3"
    responses = {(str(root), ("rev-parse", "HEAD")): b"core\n", (str(node), ("rev-parse", "HEAD")): b"node\n",
                 (str(root), ("diff", "--binary", "HEAD")): diff,
                 (str(node), ("status", "--porcelain=v1", "--untracked-files=all")): b"",
                 (str(root), ("status", "--porcelain=v1", "--untracked-files=normal")): b""}
    monkeypatch.setattr(runtime, "_git", lambda path, *args: responses[(str(path), args)])
    digest = hashlib.sha1(b"blob " + str(len(diff)).encode() + b"\0" + diff).hexdigest()
    fingerprints = {"file_identities": {}, "core_revision": "core", "node_revision": "node", "core_diff_blob": digest}
    runtime.recheck_dependencies({}, fingerprints, {})
    assert seen == ["identity", "identity"]
    responses[(str(node), ("status", "--porcelain=v1", "--untracked-files=all"))] = b" M node.py"
    with pytest.raises(ValueError, match="runtime code changed"):
        runtime.recheck_dependencies({}, fingerprints, {})
