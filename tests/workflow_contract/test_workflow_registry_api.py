from __future__ import annotations

import hashlib
from types import MethodType

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.core import InMemoryCoreStore, PostgresCoreStore
from generation_studio.queue import InMemoryRunQueue
from generation_studio.workflow import (
    InMemoryWorkflowRegistry,
    WorkflowDefinitionInput,
    WorkflowRegistry,
    _capability_names,
    _capability_available,
    _missing_capabilities,
    _assert_persisted_version_safe,
    canonical_json,
)
from generation_studio.image_workflows import builtin_sdxl_workflow_definition


class RegistryComfy:
    provider_graph_hash = hashlib.sha256(
        b'{"1":{"class_type":"KSampler","inputs":{}}}'
    ).hexdigest()

    async def capabilities(self) -> ComfyCapabilities:
        return ComfyCapabilities(
            "registry-test",
            "a" * 64,
            ("KSampler",),
            (),
            True,
            {"KSampler": ("sampler_name",)},
            {"KSampler": {"sampler_name": ("euler", "euler_ancestral")}},
        )

    async def history(self, prompt_id: str):
        return {
            "status": {"completed": True, "status_str": "success"},
            "outputs": {"1": {"images": [{"filename": "smoke.png", "subfolder": "", "type": "output"}]}},
            "provider_graph_hash": self.provider_graph_hash,
        }

    async def fetch_output(self, reference):
        return b"\x89PNG\r\n\x1a\n" + b"registry-smoke"


def _scope(*, role: MembershipRole = MembershipRole.OWNER, workspace: str = "wsp_aaaaaaaaaaaa", project: str = "prj_aaaaaaaaaaaa") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id=workspace,
        project_id=project,
        role=role,
    )


def _client(scope: ScopeContext = _scope()) -> TestClient:
    return TestClient(create_app(scope=scope, adapter=RegistryComfy()))


def _body(scope: ScopeContext, *, name: str = "registry workflow") -> dict:
    return {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "name": name,
        "output_slots": ["image"],
        "api_graph": {"1": {"class_type": "KSampler", "inputs": {}}},
    }


def test_registry_registration_replay_and_changed_digest() -> None:
    scope = _scope()
    client = _client(scope)
    headers = {"Idempotency-Key": "registry-create-001"}
    first = client.post("/api/v1/workflow-definitions", json=_body(scope), headers=headers)
    replay = client.post("/api/v1/workflow-definitions", json=_body(scope), headers=headers)
    changed = client.post("/api/v1/workflow-definitions", json=_body(scope, name="changed"), headers=headers)
    assert first.status_code == replay.status_code == 201
    assert first.json()["workflow_version_id"] == replay.json()["workflow_version_id"]
    assert changed.status_code == 409


def test_registry_scope_and_role_guards() -> None:
    owner = _scope()
    foreign = _scope(workspace="wsp_bbbbbbbbbbbb", project="prj_bbbbbbbbbbbb")
    assert _client(_scope(role=MembershipRole.VIEWER)).post(
        "/api/v1/workflow-definitions", json=_body(owner), headers={"Idempotency-Key": "registry-role-001"}
    ).status_code == 403
    assert _client(owner).post(
        "/api/v1/workflow-definitions", json=_body(foreign), headers={"Idempotency-Key": "registry-scope-001"}
    ).status_code == 404


def test_registry_graph_guard_and_runtime_verify_gate() -> None:
    scope = _scope()
    client = _client(scope)
    bad = _body(scope)
    bad["api_graph"] = {"1": {"class_type": "KSampler", "inputs": {"path": "/tmp/secret"}}}
    assert client.post("/api/v1/workflow-definitions", json=bad, headers={"Idempotency-Key": "registry-bad-001"}).status_code == 422
    body = client.post("/api/v1/workflow-definitions", json=_body(scope), headers={"Idempotency-Key": "registry-good-001"}).json()
    version_id = body["workflow_version_id"]
    assert set(body["compiled_graph"]) == {"1"}
    assert "__studio_compiler" not in body["compiled_graph"]
    assert "__studio_slots" not in body["compiled_graph"]
    semantic = {
        "name": "registry workflow",
        "description": "",
        "input_slots": [],
        "output_slots": ["image"],
        "required_capabilities": [],
        "required_models": [],
        "required_custom_nodes": [],
        "graph_template": {"1": {"class_type": "KSampler", "inputs": {}}},
    }
    assert body["definition_hash"] == hashlib.sha256(canonical_json(semantic).encode()).hexdigest()
    assert client.post(
        f"/api/v1/workflow-versions/{version_id}/verify",
        json={"prompt_id": "smoke-1", "source_hash": "0" * 64, "compiled_graph_hash": body["compiled_graph_hash"]},
        headers={"Idempotency-Key": "registry-verify-001"},
    ).status_code == 409
    verify = client.post(
        f"/api/v1/workflow-versions/{version_id}/verify",
        json={"prompt_id": "smoke-1", "source_hash": body["compiled_graph_hash"], "compiled_graph_hash": body["compiled_graph_hash"]},
        headers={"Idempotency-Key": "registry-verify-002"},
    )
    assert verify.status_code == 200
    receipt = verify.json()["evidence"]
    assert receipt["status"] == "verified"
    assert receipt["output_sha256"] == hashlib.sha256(b"\x89PNG\r\n\x1a\nregistry-smoke").hexdigest()


def test_builtin_dynamic_checkpoint_is_bound_at_runtime_not_preflighted_as_a_model() -> None:
    definition = builtin_sdxl_workflow_definition()
    node_classes = tuple(sorted({"CheckpointLoaderSimple", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"}))
    node_inputs = {
        "CheckpointLoaderSimple": ("ckpt_name",),
        "CLIPTextEncode": ("clip", "text"),
        "EmptyLatentImage": ("width", "height", "batch_size"),
        "KSampler": ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "model", "positive", "negative", "latent_image"),
        "VAEDecode": ("samples", "vae"),
        "SaveImage": ("images", "filename_prefix"),
    }
    capabilities = ComfyCapabilities(
        "runtime",
        "a" * 64,
        node_classes=node_classes,
        models=("waiNSFWIllustrious_v150.safetensors",),
        available=True,
        node_inputs=node_inputs,
        node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": ("waiNSFWIllustrious_v150.safetensors",)}},
    )
    assert "__studio_checkpoint__" not in _capability_names(definition)
    assert _missing_capabilities(definition, capabilities) == []


class _RelativeModelComfy:
    def __init__(self, model: str, *, enum_values: tuple[str, ...] | None = None, classes: tuple[str, ...] = ("UNETLoader",)) -> None:
        self.model = model
        self.enum_values = enum_values if enum_values is not None else (model,)
        self.classes = classes
        self.graph_hash = ""

    async def capabilities(self) -> ComfyCapabilities:
        return ComfyCapabilities(
            "relative-model-test",
            "b" * 64,
            self.classes,
            (),
            True,
            {"UNETLoader": ("unet_name",)} if "UNETLoader" in self.classes else {},
            {"UNETLoader": {"unet_name": self.enum_values}} if "UNETLoader" in self.classes else {},
        )

    async def history(self, prompt_id: str):
        return {
            "status": {"completed": True, "status_str": "success"},
            "outputs": {"1": {"images": [{"filename": "relative-model.png", "subfolder": "", "type": "output"}]}},
            "provider_graph_hash": self.graph_hash,
        }

    async def fetch_output(self, reference):
        return b"\x89PNG\r\n\x1a\nrelative-model"


@pytest.mark.asyncio
async def test_relative_model_enum_inventory_satisfies_validate_verify_and_profile_gate() -> None:
    scope = _scope()
    model = "wan2.2.safetensors"
    definition = WorkflowDefinitionInput(
        name="relative model runtime",
        required_models=(model,),
        graph_template={"loader": {"class_type": "UNETLoader", "inputs": {"unet_name": model}}},
    )
    capabilities = await _RelativeModelComfy(model).capabilities()
    assert capabilities.models == ()
    assert _missing_capabilities(definition, capabilities) == []
    assert _capability_available(model, definition, capabilities) is True

    registry = InMemoryWorkflowRegistry()
    record_payload = await registry.create_definition(
        scope,
        {
            "definition_id": "wfd_relative_model_01",
            **definition.model_dump(mode="json"),
            "api_graph": definition.graph_template,
        },
        idempotency_key="relative-model-create-01",
    )
    version_id = record_payload["workflow_version_id"]
    record = registry._find_item(scope, version_id)
    adapter = _RelativeModelComfy(model)
    adapter.graph_hash = record["compiled_graph_hash"]
    validated = await registry.validate(scope, version_id, adapter=adapter)
    assert validated["preflight"] == "ready"
    assert next(item for item in validated["capabilities"] if item["capability"] == model)["available"] is True
    verified = await registry.verify(
        scope,
        version_id,
        {
            "prompt_id": "relative-model-smoke",
            "source_hash": record["compiled_graph_hash"],
            "compiled_graph_hash": record["compiled_graph_hash"],
            "output_reference": {"node_id": "1", "filename": "relative-model.png", "subfolder": "", "type": "output"},
        },
        adapter=adapter,
        idempotency_key="relative-model-verify-01",
    )
    assert verified["verification"] == "verified"
    allowed = await registry.assert_render_profile_allowed(
        scope,
        version_id,
        {"required_models": [model]},
        capabilities,
    )
    assert allowed["workflow_version_id"] == version_id


def test_relative_model_enum_inventory_rejects_mismatch_missing_class_and_unknown_field() -> None:
    model = "wan2.2.safetensors"
    definition = WorkflowDefinitionInput(
        name="relative model mismatch",
        required_models=(model,),
        graph_template={"loader": {"class_type": "UNETLoader", "inputs": {"unet_name": model}}},
    )
    mismatch = ComfyCapabilities(
        "relative-model-test", "c" * 64, ("UNETLoader",), (), True,
        {"UNETLoader": ("unet_name",)}, {"UNETLoader": {"unet_name": ("wan/models/other.safetensors",)}},
    )
    assert model in _missing_capabilities(definition, mismatch)
    subfolder_model = r"wan\models\wan2.2.safetensors"
    subfolder_definition = WorkflowDefinitionInput(
        name="relative model subfolder mismatch",
        graph_template={"loader": {"class_type": "UNETLoader", "inputs": {"unet_name": subfolder_model}}},
    )
    subfolder_mismatch = ComfyCapabilities(
        "relative-model-test", "c2" * 32, ("UNETLoader",), (subfolder_model,), True,
        {"UNETLoader": ("unet_name",)}, {"UNETLoader": {"unet_name": ("wan/models/other.safetensors",)}},
    )
    assert subfolder_model in _missing_capabilities(subfolder_definition, subfolder_mismatch)
    missing_class = ComfyCapabilities(
        "relative-model-test", "d" * 64, (), (), True, {}, {"UNETLoader": {"unet_name": (model,)}},
    )
    assert "UNETLoader" in _missing_capabilities(definition, missing_class)
    unknown = WorkflowDefinitionInput(
        name="unknown loader field",
        graph_template={"loader": {"class_type": "OtherNode", "inputs": {"model_name": "other_model.safetensors"}}},
    )
    broad_models = ComfyCapabilities("relative-model-test", "e" * 64, ("OtherNode",), ("other_model.safetensors",), True, {}, {})
    assert "other_model.safetensors" in _missing_capabilities(unknown, broad_models)


def test_registry_rejects_provider_hash_mismatch_for_arbitrary_history() -> None:
    scope = _scope()
    adapter = RegistryComfy()
    client = TestClient(create_app(scope=scope, adapter=adapter))
    body = client.post(
        "/api/v1/workflow-definitions",
        json=_body(scope),
        headers={"Idempotency-Key": "registry-provider-001"},
    ).json()
    adapter.provider_graph_hash = "0" * 64
    response = client.post(
        f"/api/v1/workflow-versions/{body['workflow_version_id']}/verify",
        json={
            "prompt_id": "old-prompt",
            "source_hash": body["compiled_graph_hash"],
            "compiled_graph_hash": body["compiled_graph_hash"],
        },
        headers={"Idempotency-Key": "registry-provider-002"},
    )
    assert response.status_code == 409


def test_persisted_version_cross_links_semantic_and_compiled_source() -> None:
    semantic = WorkflowDefinitionInput(
        name="cross-link",
        output_slots=("image",),
        graph_template={"1": {"class_type": "KSampler", "inputs": {}}},
    )
    compiled = WorkflowRegistry._compile(semantic, server_values={})
    version = {
        "studio_definition": semantic.model_dump(mode="json"),
        "compiled_graph": compiled,
        "definition_hash": hashlib.sha256(canonical_json(semantic.model_dump(mode="json")).encode()).hexdigest(),
        "compiled_graph_hash": hashlib.sha256(canonical_json(compiled).encode()).hexdigest(),
    }
    _assert_persisted_version_safe(version)
    tampered = dict(version)
    tampered["compiled_graph"] = {"1": {"class_type": "SaveImage", "inputs": {}}}
    tampered["compiled_graph_hash"] = hashlib.sha256(canonical_json(tampered["compiled_graph"]).encode()).hexdigest()
    with pytest.raises(Exception, match="compiled graph"):
        _assert_persisted_version_safe(tampered)


def test_persisted_server_owned_model_subfolder_enum_roundtrips_and_tamper_fails() -> None:
    graph = {
        "loader": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": r"wan\models\wan2.2.safetensors"},
        }
    }
    semantic = WorkflowDefinitionInput(name="local model enum", graph_template=graph)
    compiled = WorkflowRegistry._compile(semantic, server_values={})
    version = {
        "studio_definition": semantic.model_dump(mode="json"),
        "compiled_graph": compiled,
        "definition_hash": hashlib.sha256(canonical_json(semantic.model_dump(mode="json")).encode()).hexdigest(),
        "compiled_graph_hash": hashlib.sha256(canonical_json(compiled).encode()).hexdigest(),
    }
    checked = _assert_persisted_version_safe(version)
    assert checked.graph_template["loader"]["inputs"]["unet_name"] == r"wan\models\wan2.2.safetensors"

    tampered = dict(version)
    changed_semantic = semantic.model_copy(
        update={
            "graph_template": {
                "loader": {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": r"wan\models\other.safetensors"},
                }
            }
        }
    )
    tampered["studio_definition"] = changed_semantic.model_dump(mode="json")
    tampered["definition_hash"] = hashlib.sha256(canonical_json(changed_semantic.model_dump(mode="json")).encode()).hexdigest()
    with pytest.raises(Exception, match="compiled graph"):
        _assert_persisted_version_safe(tampered)


def test_legacy_semantic_compiler_cross_link_remains_exact() -> None:
    semantic = WorkflowDefinitionInput(name="legacy", graph_template={"stage_label": "stage-1"})
    compiled = WorkflowRegistry._compile(semantic, server_values={})
    version = {
        "studio_definition": semantic.model_dump(mode="json"),
        "compiled_graph": compiled,
        "definition_hash": hashlib.sha256(canonical_json(semantic.model_dump(mode="json")).encode()).hexdigest(),
        "compiled_graph_hash": hashlib.sha256(canonical_json(compiled).encode()).hexdigest(),
    }
    assert _assert_persisted_version_safe(version).name == "legacy"


@pytest.mark.asyncio
async def test_core_selector_id_is_deterministic_for_resolve_and_restart() -> None:
    scope = _scope()
    store = InMemoryCoreStore(InMemoryRunQueue())
    capabilities = await RegistryComfy().capabilities()
    profile = await store.create_render_profile(
        scope,
        {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "label": "selector",
            "workflow_version_id": "wfv_selector_0001",
            "capability_ids": [],
        },
        capabilities,
    )
    first = await store.resolve_selector(scope, profile.profile_id, capabilities)
    second = await store.resolve_selector(scope, profile.profile_id, capabilities)
    assert first.selector_id == second.selector_id
    assert first.selector_id == store._assistant_selector_id(profile.workflow_version_id, profile.profile_id)


def test_registry_graph_rejects_path_values_independent_of_input_name() -> None:
    scope = _scope()
    client = _client(scope)
    body = _body(scope)
    body["api_graph"]["1"]["inputs"] = {"safe_label": "models/checkpoint.safetensors"}
    response = client.post(
        "/api/v1/workflow-definitions",
        json=body,
        headers={"Idempotency-Key": "registry-path-001"},
    )
    assert response.status_code == 422


def test_registry_roundtrips_known_server_owned_model_subfolder_enum() -> None:
    scope = _scope()
    client = _client(scope)
    body = _body(scope, name="local model enum")
    body["api_graph"] = {
        "loader": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": r"wan\models\wan2.2.safetensors"},
        }
    }
    response = client.post(
        "/api/v1/workflow-definitions",
        json=body,
        headers={"Idempotency-Key": "registry-model-subfolder-001"},
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["compiled_graph"]["loader"]["inputs"]["unet_name"] == r"wan\models\wan2.2.safetensors"
    definition_id = payload["workflow_definition_id"]
    version_id = payload["workflow_version_id"]
    reloaded_definition = client.get(f"/api/v1/workflow-definitions/{definition_id}")
    reloaded_versions = client.get(f"/api/v1/workflow-definitions/{definition_id}/versions")
    reloaded_version = client.get(f"/api/v1/workflow-versions/{version_id}")
    assert reloaded_definition.status_code == reloaded_versions.status_code == reloaded_version.status_code == 200
    assert reloaded_definition.json()["versions"][0]["workflow_version_id"] == version_id
    assert reloaded_versions.json()[0]["compiled_graph"]["loader"]["inputs"]["unet_name"] == r"wan\models\wan2.2.safetensors"
    assert reloaded_version.json()["compiled_graph"]["loader"]["inputs"]["unet_name"] == r"wan\models\wan2.2.safetensors"


def test_registry_allows_server_owned_validation_filename_prefix() -> None:
    scope = _scope()
    client = _client(scope)
    body = _body(scope, name="validation prefix")
    body["api_graph"]["1"]["inputs"] = {"filename_prefix": "codex_validation/registry-smoke"}
    response = client.post(
        "/api/v1/workflow-definitions",
        json=body,
        headers={"Idempotency-Key": "registry-prefix-001"},
    )
    assert response.status_code == 201


@pytest.mark.parametrize(
    "prefix",
    (
        "codex_validation/../escape",
        "codex_validation\\escape",
        "codex_validation//empty",
        "other_output/file",
        "/codex_validation/file",
        "codex_validation/https://example.invalid",
    ),
)
def test_registry_rejects_validation_filename_prefix_escape(prefix: str) -> None:
    scope = _scope()
    client = _client(scope)
    body = _body(scope, name=f"invalid prefix {prefix}")
    body["api_graph"]["1"]["inputs"] = {"filename_prefix": prefix}
    response = client.post(
        "/api/v1/workflow-definitions",
        json=body,
        headers={"Idempotency-Key": "registry-prefix-bad-001"},
    )
    assert response.status_code == 422


def test_registry_verify_rejects_unknown_object_info_combo_value() -> None:
    scope = _scope()
    client = _client(scope)
    body_payload = _body(scope, name="enum guard")
    body_payload["api_graph"]["1"]["inputs"] = {"sampler_name": "evil"}
    body = client.post(
        "/api/v1/workflow-definitions",
        json=body_payload,
        headers={"Idempotency-Key": "registry-enum-001"},
    ).json()
    response = client.post(
        f"/api/v1/workflow-versions/{body['workflow_version_id']}/verify",
        json={
            "prompt_id": "enum-smoke",
            "source_hash": body["compiled_graph_hash"],
            "compiled_graph_hash": body["compiled_graph_hash"],
        },
        headers={"Idempotency-Key": "registry-enum-002"},
    )
    assert response.status_code == 409


def test_registry_render_profile_requires_verified_active_version() -> None:
    scope = _scope()
    client = _client(scope)
    body = client.post("/api/v1/workflow-definitions", json=_body(scope), headers={"Idempotency-Key": "registry-profile-001"}).json()
    payload = {"workspace_id": scope.workspace_id, "project_id": scope.project_id, "label": "profile", "workflow_version_id": body["workflow_version_id"], "capability_ids": []}
    assert client.post("/api/v1/render-profiles", json=payload).status_code == 409
    client.post(
        f"/api/v1/workflow-versions/{body['workflow_version_id']}/verify",
        json={"prompt_id": "smoke-1", "source_hash": body["compiled_graph_hash"], "compiled_graph_hash": body["compiled_graph_hash"]},
        headers={"Idempotency-Key": "registry-profile-002"},
    )
    assert client.post("/api/v1/render-profiles", json=payload).status_code == 201


@pytest.mark.asyncio
async def test_postgres_render_profile_uses_registry_authority_after_restart() -> None:
    scope = _scope()
    version_id = "wfv_aaaaaaaaaaaa"

    class RegistryAuthority:
        async def assert_render_profile_allowed(self, current_scope, current_version_id, payload, capabilities):
            assert current_scope == scope
            assert current_version_id == version_id
            return {
                "workflow_definition_id": "wfd_aaaaaaaaaaaa",
                "workflow_version_id": version_id,
                "definition_hash": "a" * 64,
                "compiled_graph_hash": "b" * 64,
                "verification": "verified",
                "evidence": {"status": "verified"},
            }

    async def no_hydrate(self, _scope):
        return None

    async def no_persist(self, _row):
        return None

    def make_store() -> PostgresCoreStore:
        store = PostgresCoreStore(lambda: None, InMemoryRunQueue())
        store.workflow_registry = RegistryAuthority()
        store._hydrate = MethodType(no_hydrate, store)
        store._persist = MethodType(no_persist, store)
        return store

    payload = {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "label": "restart profile",
        "workflow_version_id": version_id,
        "capability_ids": [],
    }
    capabilities = ComfyCapabilities("runtime", "c" * 64, available=True)
    first_store = make_store()
    first = await first_store.create_render_profile(scope, payload, capabilities)
    assert first.verification == "verified"
    assert version_id not in first_store.verified_workflow_ids
    second_store = make_store()
    second = await second_store.create_render_profile(scope, payload, capabilities)
    assert second.verification == "verified"
    assert version_id not in second_store.verified_workflow_ids
