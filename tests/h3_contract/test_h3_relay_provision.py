import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[2] / "scripts" / "video-provision-h3-relay.py"
spec = importlib.util.spec_from_file_location("video_provision_h3_relay", path)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
@pytest.mark.parametrize("hires", [False, True])
def test_registration_is_disabled_hash_pinned_and_has_correct_output_bindings(method, hires):
    plan = module.build_registration(method, hires)
    assert plan["status"] == "unverified" and plan["enabled"] is False
    assert plan["profile"]["generation_method"] == method
    assert plan["profile"]["relay_hires"] is hires
    assert len(plan["compiled_graph_hash"]) == 64
    bindings = plan["registration_payload"]["runtime_bindings"]["candidate_outputs"]
    assert bindings == ({"preview": "14", "final": "21"} if hires else {"preview": "14", "final": "14"})
    assert plan["registration_payload"]["api_graph"]["9"]["inputs"]["alpha"] == 0.5
    required = plan["registration_payload"]["required_models"]
    assert "minimax_h3_fl2va_pruned_int8_convrot.safetensors" in required
    assert ("taeh3.safetensors" in required) is hires
    assert ("minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors" in required) is hires


def test_pika_and_non_boolean_hires_are_rejected():
    with pytest.raises(ValueError): module.build_registration("pika_h3_flex", True)
    with pytest.raises(ValueError): module.build_registration("h3", 1)


@pytest.mark.asyncio
async def test_register_uses_existing_registry_and_does_not_promote():
    from unittest.mock import AsyncMock
    plan = module.build_registration("h3", True)
    registry = type("Registry", (), {})()
    registry.create_definition = AsyncMock(return_value={"definition_hash": plan["definition_hash"], "compiled_graph_hash": plan["compiled_graph_hash"], "workflow_version_id": "candidate"})
    result = await module.register_candidate(registry, object(), method="h3", hires=True)
    assert registry.create_definition.await_count == 1
    assert result["profile"]["enabled"] is False
    assert registry.create_definition.await_args.kwargs["idempotency_key"].startswith("h3-relay-h3-1-")


@pytest.mark.asyncio
async def test_registration_refuses_mismatched_registry_hash():
    from unittest.mock import AsyncMock
    registry = type("Registry", (), {})()
    registry.create_definition = AsyncMock(return_value={"compiled_graph_hash": "wrong"})
    with pytest.raises(ValueError):
        await module.register_candidate(registry, object(), method="h3", hires=True)

@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
@pytest.mark.parametrize("hires", [False, True])
def test_registry_payload_normalizes_to_the_same_pinned_hash(method, hires):
    from generation_studio.workflow import WorkflowRegistry, normalize_definition_payload
    plan = module.build_registration(method, hires)
    definition, _, _, _ = normalize_definition_payload(plan["registration_payload"])
    assert WorkflowRegistry().register(definition).compiled_graph_hash == plan["compiled_graph_hash"]

@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
def test_lanczos_is_distinct_unverified_immutable_candidate(method):
    anime = module.build_registration(method, True)
    lanczos = module.build_registration(method, True, upscaler="lanczos")
    assert lanczos["enabled"] is False and lanczos["status"] == "unverified"
    assert lanczos["compiled_graph_hash"] != anime["compiled_graph_hash"]
    assert lanczos["registration_payload"]["api_graph"]["18"]["inputs"]["upscaler"] == "lanczos"
    assert lanczos["registration_payload"]["runtime_bindings"]["candidate_recipe_id"] == "h3-relay-lanczos-candidate-v1"
    with pytest.raises(ValueError): module.build_registration(method, False, upscaler="lanczos")
    with pytest.raises(ValueError): module.build_registration(method, True, upscaler="other")

@pytest.mark.asyncio
async def test_inspect_reads_registry_and_never_promotes():
    from unittest.mock import AsyncMock
    plan = module.build_registration("h3", True)
    definition = {k: v for k, v in plan["registration_payload"].items() if k != "api_graph"}
    registry = type("Registry", (), {})()
    registry.get_version = AsyncMock(return_value={"workflow_version_id": "wfv_test", "immutable": True,
        "definition_hash": plan["definition_hash"], "compiled_graph_hash": plan["compiled_graph_hash"], "compiled_graph": plan["registration_payload"]["api_graph"], "studio_definition": definition})
    registry.verify = AsyncMock()
    result = await module.inspect_registered_candidate(registry, object(), version_id="wfv_test", method="h3", hires=True)
    assert result["status"] == "CANDIDATE_MATCHED" and result["promotion_supported"] is False
    registry.verify.assert_not_awaited()


@pytest.mark.asyncio
async def test_inspect_rejects_untrusted_registry_graph():
    from unittest.mock import AsyncMock
    plan = module.build_registration("h3", True)
    registry = type("Registry", (), {})()
    registry.get_version = AsyncMock(return_value={"workflow_version_id": "wfv_test", "immutable": True,
        "definition_hash": plan["definition_hash"], "compiled_graph_hash": plan["compiled_graph_hash"], "compiled_graph": {},
        "studio_definition": {k: v for k, v in plan["registration_payload"].items() if k != "api_graph"}})
    with pytest.raises(ValueError):
        await module.inspect_registered_candidate(registry, object(), version_id="wfv_test", method="h3", hires=True)


def test_cli_register_is_explicit_and_delegates_to_existing_scope(monkeypatch, capsys):
    import sys
    from unittest.mock import AsyncMock
    fake = AsyncMock(return_value={"version": {"verification": "unverified"}, "profile": {"enabled": False}})
    monkeypatch.setattr(module, "register_from_config", fake)
    monkeypatch.setattr(sys, "argv", ["operator", "--method", "h3", "--hires", "--register"])
    module.main()
    assert fake.await_count == 1
    assert '"enabled": false' in capsys.readouterr().out


def test_cli_defaults_to_no_registration(monkeypatch, capsys):
    import sys
    from unittest.mock import AsyncMock
    fake = AsyncMock()
    monkeypatch.setattr(module, "register_from_config", fake)
    monkeypatch.setattr(sys, "argv", ["operator", "--method", "h3"])
    module.main()
    fake.assert_not_awaited()
    assert '"unverified"' in capsys.readouterr().out


@pytest.mark.asyncio
async def test_register_from_config_uses_existing_scope_and_registry_with_disposal(monkeypatch):
    import importlib.machinery
    import importlib.util
    from types import ModuleType
    from unittest.mock import AsyncMock, Mock

    from generation_studio import database, workflow

    scope = object()
    helper = ModuleType("fake_scope_helper")
    helper._server_issued_scope = Mock(return_value=({"database": "opaque"}, scope))
    helper._database_url = Mock(return_value="opaque")
    class Loader:
        def create_module(self, spec): return helper
        def exec_module(self, module): pass
    spec = importlib.machinery.ModuleSpec("fake_scope_helper", Loader())
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *args: spec)
    engine = type("Engine", (), {})()
    engine.dispose = AsyncMock()
    monkeypatch.setattr(database, "create_engine", lambda _: engine)
    monkeypatch.setattr(database, "create_session_factory", lambda value: ("factory", value))
    plan = module.build_registration("h3", True)
    registry = type("Registry", (), {})()
    registry.create_definition = AsyncMock(return_value={"definition_hash": plan["definition_hash"], "compiled_graph_hash": plan["compiled_graph_hash"]})
    monkeypatch.setattr(workflow, "PostgresWorkflowRegistry", lambda factory: registry)
    result = await module.register_from_config(Path("unused"), method="h3", hires=True, upscaler="animesr")
    helper._server_issued_scope.assert_called_once_with(Path("unused"), require_write=True)
    assert registry.create_definition.await_count == 1 and result["profile"]["enabled"] is False
    engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_register_from_config_rejects_invalid_profile_before_reading_config(monkeypatch):
    import importlib.util
    from unittest.mock import Mock
    spec = Mock(side_effect=AssertionError("config helper must not be loaded"))
    monkeypatch.setattr(importlib.util, "spec_from_file_location", spec)
    with pytest.raises(ValueError):
        await module.register_from_config(Path("unused"), method="pika_h3_flex", hires=True, upscaler="animesr")
    spec.assert_not_called()

@pytest.mark.asyncio
async def test_stage_creates_only_two_disabled_profiles(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from generation_studio import workflow

    plan = module.build_registration("h3", True)
    version_id = module.REGISTERED_VERSIONS[("h3", True)]
    version = SimpleNamespace(immutable=True, definition_hash=plan["definition_hash"], compiled_graph_hash=plan["compiled_graph_hash"], compiled_graph_json=plan["registration_payload"]["api_graph"], studio_definition_json={k: v for k, v in plan["registration_payload"].items() if k != "api_graph"})
    monkeypatch.setattr(workflow, "_assert_immutable_hashes", lambda value: None)
    session = SimpleNamespace(scalar=AsyncMock(side_effect=[version, None, None]), add=Mock())
    scope = SimpleNamespace(workspace_id="wsp_test", project_id="prj_test", can_admin=lambda: True)
    result = await module.stage_candidate(session, scope, method="h3", hires=True, version_id=version_id)
    assert result["status"] == "STAGED_DISABLED_UNVERIFIED" and session.add.call_count == 2
    for call in session.add.call_args_list:
        assert call.args[0].enabled is False and call.args[0].verification == "unverified"
    existing = [call.args[0] for call in session.add.call_args_list]
    replay = SimpleNamespace(scalar=AsyncMock(side_effect=[version, *existing]), add=Mock())
    again = await module.stage_candidate(replay, scope, method="h3", hires=True, version_id=version_id)
    assert again["status"] == "ALREADY_STAGED_DISABLED"
    replay.add.assert_not_called()


@pytest.mark.asyncio
async def test_stage_rejects_wrong_version_and_existing_partial_without_writes(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from generation_studio import workflow

    scope = SimpleNamespace(workspace_id="wsp_test", project_id="prj_test", can_admin=lambda: True)
    session = SimpleNamespace(scalar=AsyncMock(), add=Mock())
    with pytest.raises(ValueError):
        await module.stage_candidate(session, scope, method="h3", hires=True, version_id="wfv_wrong")
    session.scalar.assert_not_awaited(); session.add.assert_not_called()
    plan = module.build_registration("h3", True); version_id = module.REGISTERED_VERSIONS[("h3", True)]
    version = SimpleNamespace(immutable=True, definition_hash=plan["definition_hash"], compiled_graph_hash=plan["compiled_graph_hash"], compiled_graph_json=plan["registration_payload"]["api_graph"], studio_definition_json={k: v for k, v in plan["registration_payload"].items() if k != "api_graph"})
    monkeypatch.setattr(workflow, "_assert_immutable_hashes", lambda value: None)
    session.scalar = AsyncMock(side_effect=[version, object(), None])
    with pytest.raises(ValueError):
        await module.stage_candidate(session, scope, method="h3", hires=True, version_id=version_id)
    session.add.assert_not_called()


def test_cli_stage_is_explicit_and_never_promotes(monkeypatch, capsys):
    import sys
    from unittest.mock import AsyncMock
    fake = AsyncMock(return_value={"status": "STAGED_DISABLED_UNVERIFIED"})
    monkeypatch.setattr(module, "stage_from_config", fake)
    monkeypatch.setattr(sys, "argv", ["operator", "--method", "h3", "--hires", "--stage", "--workflow-version-id", module.REGISTERED_VERSIONS[("h3", True)]])
    module.main()
    assert fake.await_count == 1 and "STAGED_DISABLED_UNVERIFIED" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_stage_config_rejects_bool_alias_before_access(monkeypatch):
    import importlib.util
    from unittest.mock import Mock
    loader = Mock(side_effect=AssertionError("must not read config"))
    monkeypatch.setattr(importlib.util, "spec_from_file_location", loader)
    with pytest.raises(ValueError):
        await module.stage_from_config(Path("unused"), method="h3", hires=1, version_id=module.REGISTERED_VERSIONS[("h3", True)])
    loader.assert_not_called()


def test_cli_check_proof_is_read_only_delegation(monkeypatch, capsys):
    import sys
    from unittest.mock import AsyncMock
    check = AsyncMock(return_value={"status": "checked"})
    stage = AsyncMock()
    monkeypatch.setattr(module, "check_proof_from_config", check)
    monkeypatch.setattr(module, "stage_from_config", stage)
    monkeypatch.setattr(sys, "argv", ["operator", "--method", "h3", "--hires", "--check-proof", "--workflow-version-id", module.REGISTERED_VERSIONS[("h3", True)]])
    module.main()
    check.assert_awaited_once(); stage.assert_not_awaited()
    assert '"checked"' in capsys.readouterr().out


def test_cli_technical_actions_dispatch(monkeypatch, capsys):
    import sys
    from unittest.mock import AsyncMock

    for action in ("--run-proof", "--promote"):
        fake = AsyncMock(return_value={"status": "mocked"})
        monkeypatch.setattr(module, "technical_operator", fake)
        arguments = ["operator", "--method", "h3", action, "--workflow-version-id", module.REGISTERED_VERSIONS[("h3", False)], "--proof-key", "test-proof-01"]
        if action == "--promote":
            arguments += ["--idempotency-key", "promotion-key-01"]
        monkeypatch.setattr(sys, "argv", arguments)
        module.main()
        assert fake.await_args.kwargs["promote"] is (action == "--promote")
        assert '"mocked"' in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize("hires", [False, True])
async def test_promotion_transaction_and_rejections(monkeypatch, hires):
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from generation_studio import h3_relay_runtime as runtime
    from generation_studio import models, workflow

    method = "h3"; version_id = module.REGISTERED_VERSIONS[(method, hires)]
    plan = module.build_registration(method, hires)
    selector = "wsl_test"; render_id = "rpf_test"; video_id = "vpf_test"
    smoke_data = {"prompt_id": "new-id", "source_hash": plan["compiled_graph_hash"],
                  "compiled_graph_hash": plan["compiled_graph_hash"], "output_reference": {"node_id": "21" if hires else "14"},
                  "output_sha256": "b" * 64}
    rows = {models.WorkflowVersion: NS(definition_id="wfd_test"),
            models.WorkflowDefinition: NS(active_version_id=version_id),
            models.RenderProfileRecord: NS(id=render_id, evidence_json={}),
            models.VideoProfileRecord: NS(id=video_id),
            models.WorkflowCapability: NS(available=True, evidence_json={"status": "verified", **smoke_data})}
    caps = [NS(id="vcp_" + name, name=name, enabled=True, verification="verified", workflow_selector_ids_json=["old"],
               workflow_version_ids_json=[], render_profile_ids_json=[], generation_model_ids_json=[], adapter_ids_json=[])
            for name in ("text_to_video", "poster_generation", "cancel", "retry")]
    class Session:
        def __init__(self): self.added = []
        async def scalar(self, statement): return rows[statement.column_descriptions[0]["entity"]]
        async def scalars(self, statement): return NS(all=lambda: caps)
        def add(self, value): self.added.append(value)
        async def flush(self): pass
    session = Session(); scope = NS(can_admin=lambda: True, workspace_id="w", project_id="p")
    monkeypatch.setattr(workflow.PostgresWorkflowRegistry, "_replay", AsyncMock(return_value=None))
    monkeypatch.setattr(workflow.PostgresWorkflowRegistry, "_load_version", AsyncMock())
    monkeypatch.setattr(workflow.PostgresWorkflowRegistry, "_idempotency_row", lambda *a: object())
    monkeypatch.setattr(module, "stage_candidate", AsyncMock(return_value={"render_profile_id": render_id, "video_profile_id": video_id}))
    monkeypatch.setattr(runtime, "collect_technical_proof", AsyncMock(return_value=smoke_data))
    monkeypatch.setattr(runtime, "check_technical_dependencies", AsyncMock(return_value={"unet": "c" * 64}))
    monkeypatch.setattr("generation_studio.core._workflow_selector_id", lambda *a: selector)
    kwargs = {"method": method, "hires": hires, "version_id": version_id, "adapter": object(), "intent": {},
              "proof_key": "proof-key-01", "config": {}, "idempotency_key": "promote-key-01"}
    rows[models.WorkflowCapability].evidence_json["output_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs"):
        await module.promote_candidate(session, scope, **kwargs)
    assert not hasattr(rows[models.VideoProfileRecord], "enabled")
    rows[models.WorkflowCapability].evidence_json["output_sha256"] = smoke_data["output_sha256"]
    result = await module.promote_candidate(session, scope, **kwargs)
    assert result["status"] == "PROMOTED"
    assert rows[models.VideoProfileRecord].enabled and rows[models.RenderProfileRecord].enabled
    assert all(row.workflow_selector_ids_json == ["old", selector] for row in caps)
    assert len(session.added) == 1
    workflow.PostgresWorkflowRegistry._replay.return_value = result
    prior_stage_calls = module.stage_candidate.await_count
    assert await module.promote_candidate(session, scope, **kwargs) == result
    assert module.stage_candidate.await_count == prior_stage_calls and len(session.added) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("promote", [False, True])
async def test_technical_operator_routes_to_adapter_registry_and_transaction(monkeypatch, tmp_path, promote, capsys):
    import importlib.machinery
    import importlib.util
    import json
    from types import ModuleType
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock, Mock

    from generation_studio import comfy, database, video, workflow
    from generation_studio import h3_relay_runtime as runtime

    method = "h3"; hires = False; version_id = module.REGISTERED_VERSIONS[(method, hires)]
    plan = module.build_registration(method, hires)
    source = plan["compiled_graph_hash"]
    version = {"workflow_version_id": version_id, "immutable": True, "definition_hash": plan["definition_hash"],
               "compiled_graph_hash": source, "compiled_graph": plan["registration_payload"]["api_graph"],
               "studio_definition": {k: v for k, v in plan["registration_payload"].items() if k != "api_graph"}}
    evidence = {"prompt_id": "prompt-1", "source_hash": source, "compiled_graph_hash": source,
                "output_reference": {"node_id": "14"}, "output_sha256": "a" * 64}
    intent = {"state": "completed" if promote else "submitted", "prompt_id": "prompt-1", "evidence": evidence, "media": {}, "dependency_sha256": {}}
    path = tmp_path / "receipt.json"; path.write_text(json.dumps(intent), encoding="utf8") if promote else None
    monkeypatch.setattr(module, "technical_receipt_path", lambda _: path)
    helper = ModuleType("scope_helper")
    helper._server_issued_scope = Mock(return_value=({"comfy_root": "test"}, NS(can_admin=lambda: True)))
    helper._database_url = Mock(return_value="opaque")
    class Loader:
        def create_module(self, spec): return helper
        def exec_module(self, mod): pass
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *a: importlib.machinery.ModuleSpec("scope_helper", Loader()))
    engine = NS(dispose=AsyncMock())
    class Session:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def begin(self): return self
    monkeypatch.setattr(database, "create_engine", lambda _: engine)
    monkeypatch.setattr(database, "create_session_factory", lambda _: lambda: Session())
    registry = NS(get_version=AsyncMock(return_value=version), validate=AsyncMock(return_value={"preflight": "ready"}), verify=AsyncMock(), _replay=AsyncMock(return_value=None))
    monkeypatch.setattr(workflow, "PostgresWorkflowRegistry", lambda _: registry)
    adapter = NS(capabilities=AsyncMock(return_value=object()), history=AsyncMock(return_value={"status": {"completed": True}}), queue=AsyncMock(return_value={"queue_running": [], "queue_pending": []}))
    monkeypatch.setattr(comfy, "HttpComfyAdapter", lambda _: adapter)
    monkeypatch.setattr(runtime, "check_technical_capabilities", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "check_technical_dependencies", AsyncMock(return_value={}))
    monkeypatch.setattr(runtime, "submit_technical_proof", AsyncMock(return_value=intent))
    monkeypatch.setattr(runtime, "collect_technical_proof", AsyncMock(return_value=evidence))
    monkeypatch.setattr(module, "stage_candidate", AsyncMock(return_value={}))
    promotion = AsyncMock(return_value={"status": "PROMOTED", "selector_id": "wsl_test", "video_profile_id": "vpf_test"})
    monkeypatch.setattr(module, "promote_candidate", promotion)
    canvas = {"width": 960, "height": 544, "frame_count": 124, "fps": 24, "final_width": 960, "final_height": 544}
    selected = NS(evidence={"profile_id": "vpf_test", "video_vae_id": "official", "defaults": {"denoise": 1.0},
        "h3_candidate": {"generation_method": method, "relay_hires": hires, "variant_group": "h3_t2va_960x544_124f", "verified_canvas": canvas}})
    selector_registry = NS(resolve_video_selector=AsyncMock(return_value=selected))
    monkeypatch.setattr(video, "PostgresVideoWorkflowRegistry", lambda *a, **k: selector_registry)
    args = NS(method=method, hires=hires, workflow_version_id=version_id, upscaler="animesr", proof_key="proof-key-01",
              config=Path("unused"), idempotency_key="idempotency-key-01", video_vae="official")
    result = await module.technical_operator(args, promote=promote)
    assert result["status"] == ("PROMOTED" if promote else "PROOF_RECHECKED")
    if promote:
        registry.verify.assert_awaited_once()
        promotion.assert_awaited_once()
        selector_registry.resolve_video_selector.assert_awaited_once()
    else:
        runtime.submit_technical_proof.assert_awaited_once()
        registry.verify.assert_not_awaited()
        assert '"status": "SUBMITTED"' in capsys.readouterr().out
    engine.dispose.assert_awaited_once()


@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
@pytest.mark.parametrize("hires", [False, True])
def test_seamless_candidate_is_distinct_and_strict(method, hires):
    from generation_studio.h3_relay_runtime import technical_graph, validate_fresh_version

    official = module.build_registration(method, hires)
    seamless = module.build_registration(method, hires, video_vae_id="seamless_anime")
    assert seamless["compiled_graph_hash"] != official["compiled_graph_hash"]
    assert seamless["registration_payload"]["runtime_bindings"]["video_vae_id"] == "seamless_anime"
    assert "video_vae_id" not in official["registration_payload"]["runtime_bindings"]
    assert seamless["registration_payload"]["api_graph"]["5"] == official["registration_payload"]["api_graph"]["5"]
    version = {"workflow_version_id": "wfv_seamless_test", "immutable": True,
        "compiled_graph_hash": seamless["compiled_graph_hash"], "definition_hash": seamless["definition_hash"],
        "compiled_graph": seamless["registration_payload"]["api_graph"],
        "studio_definition": {k: v for k, v in seamless["registration_payload"].items() if k != "api_graph"}}
    assert validate_fresh_version(version, version_id="wfv_seamless_test", method=method, hires=hires, video_vae_id="seamless_anime")
    with pytest.raises(ValueError):
        validate_fresh_version(version, version_id="wfv_seamless_test", method=method, hires=hires)
    graph = technical_graph(method=method, hires=hires, proof_key="test-proof-01", video_vae_id="seamless_anime")
    assert graph["4"]["inputs"]["vae_name"] == seamless["registration_payload"]["api_graph"]["4"]["inputs"]["vae_name"]
    for invalid in ("unknown", None, False):
        with pytest.raises(ValueError):
            module.build_registration(method, hires, video_vae_id=invalid)
    assert not module.is_supported_version(method, hires, module.REGISTERED_VERSIONS[(method, hires)], "seamless_anime")


@pytest.mark.asyncio
async def test_seamless_promotion_proof_is_bound_and_saved(monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    from generation_studio import h3_relay_runtime as runtime
    from generation_studio import h3_vae_runtime_proof, models, workflow

    method, hires, vae, version_id = "h3", True, "seamless_anime", "wfv_seamless_test"
    plan = module.build_registration(method, hires, video_vae_id=vae)
    checked = {"prompt_id": "proof-id", "source_hash": plan["compiled_graph_hash"],
        "compiled_graph_hash": plan["compiled_graph_hash"], "output_reference": {"node_id": "21"}, "output_sha256": "b" * 64}
    rows = {models.WorkflowVersion: NS(definition_id="wfd_test", compiled_graph_json=plan["registration_payload"]["api_graph"]),
        models.WorkflowDefinition: NS(active_version_id=version_id), models.RenderProfileRecord: NS(id="rpf_test", evidence_json={}),
        models.VideoProfileRecord: NS(id="vpf_test"), models.WorkflowCapability: NS(available=True, evidence_json={"status": "verified", **checked})}
    caps = [NS(id="vcp_" + n, name=n, enabled=True, verification="verified", workflow_selector_ids_json=[], workflow_version_ids_json=[],
        render_profile_ids_json=[], generation_model_ids_json=[], adapter_ids_json=[]) for n in ("text_to_video", "poster_generation", "cancel", "retry")]
    class Session:
        async def scalar(self, statement): return rows[statement.column_descriptions[0]["entity"]]
        async def scalars(self, statement): return NS(all=lambda: caps)
        def add(self, value): pass
        async def flush(self): pass
    monkeypatch.setattr(workflow.PostgresWorkflowRegistry, "_replay", AsyncMock(return_value=None))
    monkeypatch.setattr(workflow.PostgresWorkflowRegistry, "_load_version", AsyncMock())
    monkeypatch.setattr(workflow.PostgresWorkflowRegistry, "_idempotency_row", lambda *a: object())
    monkeypatch.setattr(module, "stage_candidate", AsyncMock(return_value={"render_profile_id": "rpf_test", "video_profile_id": "vpf_test"}))
    monkeypatch.setattr(runtime, "collect_technical_proof", AsyncMock(return_value=checked))
    monkeypatch.setattr(runtime, "check_technical_dependencies", AsyncMock(return_value={"video_vae": "c" * 64}))
    verify = AsyncMock(return_value={"bound": "proof"})
    monkeypatch.setattr(h3_vae_runtime_proof, "verify_relay_vae_runtime_proof", verify)
    scope = NS(can_admin=lambda: True, workspace_id="w", project_id="p")
    kwargs = {"method": method, "hires": hires, "version_id": version_id, "adapter": object(), "intent": {},
              "proof_key": "proof-key-01", "config": {}, "idempotency_key": "promote-key-01", "video_vae_id": vae, "probe_output": object()}
    verify.side_effect = ValueError("proof mismatch")
    with pytest.raises(ValueError, match="proof mismatch"):
        await module.promote_candidate(Session(), scope, **kwargs)
    assert all(row.workflow_selector_ids_json == [] for row in caps)
    assert not hasattr(rows[models.VideoProfileRecord], "enabled")
    verify.side_effect = None
    result = await module.promote_candidate(Session(), scope, **kwargs)
    assert result["status"] == "PROMOTED"
    assert rows[models.RenderProfileRecord].evidence_json["h3_vae_runtime_proof"] == {"bound": "proof"}
    assert verify.await_args.kwargs["workflow_version_id"] == version_id
    assert verify.await_args.kwargs["video_vae_id"] == vae
    assert verify.await_args.kwargs["runtime_bindings"] == plan["registration_payload"]["runtime_bindings"]


@pytest.mark.parametrize("method,hires,graph_hash,definition_hash", [
    ("h3", False, "abc0931cbcc2caa051441535c2a2127539e0d5ae88ae3d8a3d1d27aa43fecc26", "6cc7119589fce7994edc2c7cd128330c78db01acc9d6d1efdb5185781eeb1b23"),
    ("h3_fast_tail", False, "13aa8059966f7744dbbdbf6e3bc89992ec4da69724e877ba56222c42d92f1ec4", "44f42c7ffb53aa59a35058ee278e386f7041c7017e2ba61e7e916ff96e4c51c8"),
    ("h3", True, "ca47e74dd0c288604c3c590a4439a9cbd9c03e52cf8cfadefdc733e218978236", "5bdae2b1f676eb54c2b2166d2ab95e789c72dfdf551362c9305ec3b349784d65"),
    ("h3_fast_tail", True, "bf2559883b85d937d9f7ecdb60eb9c2477cac51718c7f57c98c1d69b8b0dcbc2", "3aea7d3b5ea1b1c97af673c56e484297da4ddd156b01cea269a5f617cc4069a4"),
])
def test_official_pinned_hashes_unchanged(method, hires, graph_hash, definition_hash):
    plan = module.build_registration(method, hires, video_vae_id="official")
    assert (plan["compiled_graph_hash"], plan["definition_hash"]) == (graph_hash, definition_hash)


@pytest.mark.asyncio
async def test_worker_probe_keeps_existing_logic_and_hides_subprocess(monkeypatch):
    import shutil
    import subprocess
    from unittest.mock import Mock

    calls = Mock(side_effect=OSError("fixture"))
    monkeypatch.setattr(subprocess, "run", calls)
    monkeypatch.setattr(shutil, "which", lambda _: "ffprobe")
    with pytest.raises(Exception, match="ffprobe execution failed"):
        await module.make_hidden_video_probe()(b"video")
    assert calls.call_args.kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert Path(calls.call_args.kwargs["cwd"]) == Path(__file__).resolve().parents[2]
