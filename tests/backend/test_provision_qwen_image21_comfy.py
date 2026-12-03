"""Provision の読み取り・登録判断を fake API で検証する。"""

import importlib.util
from pathlib import Path

import httpx
import pytest
from generation_studio.qwen_image21_comfy_profiles import QWEN_IMAGE21_COMFY_PROFILES
from generation_studio.qwen_image21_comfy_workflows import qwen_image21_comfy_workflow_definition
from generation_studio.workflow import definition_semantic_payload

spec = importlib.util.spec_from_file_location(
    "provision_qwen", Path(__file__).parents[2] / "scripts/provision-qwen-image21-comfy.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def entries():
    return [
        {
            "name": d.name,
            "versions": [
                {
                    "workflow_version_id": "wfv_fake",
                    "definition_hash": module.digest(definition_semantic_payload(d)),
                    "verification": "verified",
                    "active": True,
                }
            ],
        }
        for p in QWEN_IMAGE21_COMFY_PROFILES.values()
        for op in ("t2i", "image_edit")
        for d in [qwen_image21_comfy_workflow_definition(p, op)]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("apply", [False, True])
async def test_existing_verified_entries_never_submit(apply):
    requests = []

    def handler(request):
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/v1/workflow-definitions":
            return httpx.Response(200, json=entries())
        if request.url.path == "/api/v1/auth/session":
            return httpx.Response(200, json={"workspace_id": "wsp_fake", "project_id": "prj_fake"})
        raise AssertionError("unexpected write or Comfy call")

    async with httpx.AsyncClient(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    ) as client:
        assert await module.provision(client, client, object(), apply=apply) == 0
    assert all(method == "GET" for method, _ in requests)


@pytest.mark.asyncio
async def test_missing_entries_check_is_read_only():
    def handler(request):
        assert request.method == "GET"
        return httpx.Response(
            200, json=[] if request.url.path.endswith("workflow-definitions") else {}
        )

    async with httpx.AsyncClient(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    ) as client:
        assert await module.provision(client, client, object()) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse_history", [False, True])
async def test_apply_submits_smoke_and_normalized_evidence(monkeypatch, reuse_history):
    profile = next(iter(QWEN_IMAGE21_COMFY_PROFILES.values()))
    monkeypatch.setattr(module, "QWEN_IMAGE21_COMFY_PROFILES", {profile.key: profile})
    monkeypatch.setattr(
        module,
        "bind_qwen_image21_comfy_graph",
        lambda *args, **kwargs: {"8": {"class_type": "SaveImage"}},
    )
    d = qwen_image21_comfy_workflow_definition(profile, "t2i")
    row = {
        "workflow_version_id": "wfv_fake",
        "definition_hash": module.digest(definition_semantic_payload(d)),
        "verification": "unverified",
        "active": False,
        "compiled_graph_hash": "a" * 64,
        "compiled_graph": {},
        "studio_definition": {"runtime_bindings": {}},
    }
    seen = []
    image = {"filename": "test.png", "subfolder": "codex_validation\\test", "type": "output"}

    def handler(request):
        seen.append((request.method, request.url.path))
        path = request.url.path
        if path == "/api/v1/workflow-definitions":
            edit = qwen_image21_comfy_workflow_definition(profile, "image_edit")
            active = {
                **row,
                "definition_hash": module.digest(definition_semantic_payload(edit)),
                "verification": "verified",
                "active": True,
            }
            return httpx.Response(
                200,
                json=[
                    {"name": d.name, "versions": [row]},
                    {"name": edit.name, "versions": [active]},
                ],
            )
        if path == "/api/v1/auth/session":
            return httpx.Response(200, json={"workspace_id": "wsp_fake", "project_id": "prj_fake"})
        if path.endswith("/validate"):
            return httpx.Response(200, json={"preflight": "ready"})
        if path == "/api/v1/workflow-versions/wfv_fake":
            return httpx.Response(200, json=row)
        if path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "proof"})
        if path == "/history/proof":
            return httpx.Response(
                200,
                json={
                    "proof": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {"8": {"images": [image]}},
                    }
                },
            )
        if path == "/view":
            return httpx.Response(200, content=b"fake-png")
        if path.endswith("/verify"):
            import json

            evidence = json.loads(request.content)
            assert evidence["output_reference"]["subfolder"] == "codex_validation/test"
            assert evidence["source_hash"] == "a" * 64
            return httpx.Response(200, json={"verification": "verified"})
        raise AssertionError(path)

    class Adapter:
        async def capabilities(self):
            return object()

    async with httpx.AsyncClient(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    ) as client:
        assert await module.provision(
            client, client, Adapter(), apply=True,
            history_ids={f"{profile.key}:t2i": "proof"} if reuse_history else None,
        ) == 0
    assert (("POST", "/prompt") in seen) is not reuse_history
    assert (
        "POST",
        "/api/v1/workflow-versions/wfv_fake/verify",
    ) in seen


@pytest.mark.asyncio
async def test_apply_registers_missing_and_stops_before_gpu_when_blocked(monkeypatch):
    import json

    profile = next(iter(QWEN_IMAGE21_COMFY_PROFILES.values()))
    monkeypatch.setattr(module, "QWEN_IMAGE21_COMFY_PROFILES", {profile.key: profile})
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/v1/workflow-definitions" and request.method == "GET":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v1/auth/session":
            return httpx.Response(200, json={"workspace_id": "wsp_fake", "project_id": "prj_fake"})
        if request.url.path == "/api/v1/workflow-definitions":
            from apps.api.main import WorkflowDefinitionCreateRequest

            payload = json.loads(request.content)
            payload.update(workspace_id="wsp_0000000000000001", project_id="prj_0000000000000001")
            WorkflowDefinitionCreateRequest.model_validate(payload)
            assert json.loads(request.content)["studio_definition"]["name"].startswith("Generation Studio qwen21-comfy-")
            return httpx.Response(
                201,
                json={
                    "workflow_version_id": "wfv_fake",
                    "verification": "unverified",
                    "active": False,
                },
            )
        if request.url.path.endswith("/validate"):
            return httpx.Response(
                200, json={"preflight": "blocked", "missing_capabilities": ["LoadImage.image"]}
            )
        raise AssertionError("unexpected GPU call")

    async with httpx.AsyncClient(
        base_url="http://fake", transport=httpx.MockTransport(handler)
    ) as client:
        assert await module.provision(client, client, object(), apply=True) == 2
    assert (
        sum(method == "POST" and path == "/api/v1/workflow-definitions" for method, path in calls)
        == 2
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["valid", "bad_old_hash", "bad_graph", "duplicate"])
async def test_old_lora_version_is_updated_only_after_exact_identity_checks(monkeypatch, case):
    import json

    profile = next(p for p in QWEN_IMAGE21_COMFY_PROFILES.values() if p.has_lora)
    monkeypatch.setattr(module, "QWEN_IMAGE21_COMFY_PROFILES", {profile.key: profile})
    calls = []
    definitions = {}
    for operation in ("t2i", "image_edit"):
        current = qwen_image21_comfy_workflow_definition(profile, operation)
        old = current.model_copy(update={"description": current.description.replace(module.QWEN_IMAGE21_COMFY_LORA_LICENSE_NOTE, module.OLD_LORA_LICENSE_NOTE)})
        old_hash = module.digest(definition_semantic_payload(old))
        definitions[operation] = (current, old_hash)

    def handler(request):
        calls.append((request.method, request.url.path))
        path = request.url.path
        if path == "/api/v1/auth/session":
            return httpx.Response(200, json={"workspace_id": "wsp_fake", "project_id": "prj_fake"})
        if path == "/api/v1/workflow-definitions":
            rows = []
            for operation, (current, old_hash) in definitions.items():
                version = {"workflow_version_id": "wfv_old_" + operation, "definition_hash": "0" * 64 if case == "bad_old_hash" else old_hash}
                rows.append({"workflow_definition_id": "wfd_" + operation, "name": current.name, "versions": [version]})
            if case == "duplicate":
                rows.append(rows[0])
            return httpx.Response(200, json=rows)
        if path.startswith("/api/v1/workflow-versions/wfv_old_"):
            op = path.rsplit("wfv_old_", 1)[1]
            return httpx.Response(200, json={"compiled_graph_hash": "0" * 64 if case == "bad_graph" else module.digest(definitions[op][0].graph_template)})
        if path.startswith("/api/v1/workflow-definitions/") and path.endswith("/versions"):
            op = path.split("wfd_", 1)[1].split("/", 1)[0]
            current = definitions[op][0]
            from apps.api.main import WorkflowDefinitionCreateRequest

            payload = json.loads(request.content)
            payload.update(workspace_id="wsp_0000000000000001", project_id="prj_0000000000000001")
            WorkflowDefinitionCreateRequest.model_validate(payload)
            assert json.loads(request.content)["studio_definition"]["description"] == current.description
            assert module.digest(definition_semantic_payload(current)) in request.headers["Idempotency-Key"]
            return httpx.Response(201, json={"workflow_version_id": "wfv_new_" + op, "definition_hash": module.digest(definition_semantic_payload(current)), "compiled_graph_hash": module.digest(current.graph_template), "verification": "unverified", "active": False})
        if path.endswith("/validate"):
            return httpx.Response(200, json={"preflight": "blocked"})
        raise AssertionError(path)

    async with httpx.AsyncClient(base_url="http://fake", transport=httpx.MockTransport(handler)) as client:
        assert await module.provision(client, client, object(), apply=True) == 2
    writes = [path for method, path in calls if method == "POST" and path.endswith("/versions")]
    assert len(writes) == (2 if case == "valid" else 0 if case in {"bad_old_hash", "bad_graph"} else 1)


@pytest.mark.asyncio
async def test_edit_smoke_uses_existing_reference_without_upload(monkeypatch):
    profile = next(iter(QWEN_IMAGE21_COMFY_PROFILES.values()))
    monkeypatch.setattr(module, "QWEN_IMAGE21_COMFY_PROFILES", {profile.key: profile})
    seen = []
    bound = []
    monkeypatch.setattr(module, "bind_qwen_image21_comfy_graph", lambda *args, **kwargs: bound.append(kwargs) or {"8": {"class_type": "SaveImage"}})
    def handler(request):
        seen.append((request.method, request.url.path))
        path = request.url.path
        if path == "/api/v1/auth/session":
            return httpx.Response(200, json={"workspace_id": "wsp_fake", "project_id": "prj_fake"})
        if path == "/api/v1/workflow-definitions":
            rows = []
            for op in ("t2i", "image_edit"):
                d = qwen_image21_comfy_workflow_definition(profile, op)
                rows.append({"name": d.name, "versions": [{"workflow_version_id": "wfv_" + op, "definition_hash": module.digest(definition_semantic_payload(d)), "verification": "verified" if op == "t2i" else "unverified", "active": op == "t2i"}]})
            return httpx.Response(200, json=rows)
        if path.endswith("/validate"):
            return httpx.Response(200, json={"preflight": "ready"})
        if path == "/api/v1/workflow-versions/wfv_image_edit":
            return httpx.Response(200, json={"compiled_graph_hash": "a" * 64, "compiled_graph": {}, "studio_definition": {"runtime_bindings": {}}})
        if path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "proof"})
        if path == "/history/proof":
            return httpx.Response(200, json={"proof": {"status": {"completed": True, "status_str": "success"}, "outputs": {"8": {"images": [{"filename": "test.png", "type": "output"}]}}}})
        if path == "/view":
            return httpx.Response(200, content=b"fake")
        if path.endswith("/verify"):
            return httpx.Response(200, json={"verification": "verified"})
        raise AssertionError(path)
    class Adapter:
        async def capabilities(self):
            return object()
    async with httpx.AsyncClient(base_url="http://fake", transport=httpx.MockTransport(handler)) as client:
        assert await module.provision(client, client, Adapter(), apply=True, reference_input_name="qwen21-provision-reference.png") == 0
    assert bound[0]["reference_image_names"] == ["qwen21-provision-reference.png"]
    assert ("POST", "/upload/image") not in seen


@pytest.mark.asyncio
async def test_rejects_unsafe_existing_reference_name():
    with pytest.raises(ValueError, match="invalid reference"):
        await module.provision(None, None, None, reference_input_name="../private.png")


@pytest.mark.parametrize("operation", ["t2i", "image_edit"])
def test_registration_payload_passes_real_api_schema_and_preserves_hash(operation):
    from generation_studio.workflow import normalize_definition_payload

    from apps.api.main import WorkflowDefinitionCreateRequest

    profile = next(p for p in QWEN_IMAGE21_COMFY_PROFILES.values() if p.has_lora)
    definition = qwen_image21_comfy_workflow_definition(profile, operation)
    payload = {"workspace_id": "wsp_0000000000000001", "project_id": "prj_0000000000000001", "studio_definition": definition.model_dump(mode="json")}
    request = WorkflowDefinitionCreateRequest.model_validate(payload)
    normalized, _, _, _ = normalize_definition_payload(request.model_dump(mode="json", exclude_none=True, exclude_defaults=True))
    assert module.digest(definition_semantic_payload(normalized)) == module.digest(definition_semantic_payload(definition))
    assert normalized.runtime_bindings == definition.runtime_bindings
