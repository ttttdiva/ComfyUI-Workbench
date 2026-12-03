"""Canvas 素材作成を合成 provider と合成 store で通す。"""
from contextlib import asynccontextmanager
import json

import pytest
from sqlalchemy import Boolean, Column, MetaData, String, Table, create_engine
from sqlalchemy.orm import Session

from apps.api.material_authoring_tools import dispatch_material_create
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
from generation_studio.llm import (
    FakeLLMProvider, InMemoryPromptStore, OpenAICompatibleProvider,
    PromptAssetLoader, PromptRequest, ProviderRegistry,
)
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore, PromptProgramConflict

ARGS = {"namespace_path": "fixture/scenery", "component_kind": "selectable", "role_id": "background",
        "label": "Synthetic scenery", "template_source": "synthetic sky", "default_category": "background"}


def _scope(role=MembershipRole.EDITOR):
    return ScopeContext(principal_id="prn_creator01", session_id="ses_12345678", workspace_id="wsp_12345678", project_id="prj_12345678", role=role)


@pytest.fixture
def membership():
    metadata = MetaData()
    def table(name, *columns):
        return Table(name, metadata, *(Column(c, Boolean if c in {"disabled", "archived"} else String) for c in columns))
    tables = {
        "jobs": table("llm_prompt_generation_jobs", "id", "workspace_id", "project_id", "principal_id"),
        "principals": table("principals", "id", "principal_type", "disabled"),
        "workspaces": table("workspace_memberships", "principal_id", "workspace_id", "role"),
        "projects": table("projects", "id", "workspace_id", "archived"),
        "memberships": table("project_memberships", "principal_id", "workspace_id", "project_id", "role"),
    }
    engine = create_engine("sqlite:///:memory:")
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(tables["principals"].insert(), {"id": "prn_creator01", "principal_type": "human", "disabled": False})
        conn.execute(tables["workspaces"].insert(), {"principal_id": "prn_creator01", "workspace_id": "wsp_12345678", "role": "editor"})
        conn.execute(tables["projects"].insert(), {"id": "prj_12345678", "workspace_id": "wsp_12345678", "archived": False})
        conn.execute(tables["memberships"].insert(), {"principal_id": "prn_creator01", "workspace_id": "wsp_12345678", "project_id": "prj_12345678", "role": "editor"})
    class Adapter:
        def __init__(self):
            self.session = Session(engine)
        async def execute(self, statement):
            return self.session.execute(statement)
    @asynccontextmanager
    async def factory():
        session = Adapter()
        try:
            yield session
        finally:
            session.session.close()
    yield engine, tables, factory
    engine.dispose()


class Transport:
    def __init__(self):
        self.payloads = []
    def post_json(self, _url, payload, **_kwargs):
        self.payloads.append(payload.copy())
        if len(self.payloads) % 2:
            return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "create_material", "arguments": json.dumps(ARGS)}}]}}]}
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({"summary": "素材を作成しました。", "updates": []})}}]}


def _request():
    return PromptRequest(media="canvas", purpose="canvas_plan", request="合成背景をプリセットに追加して",
        provider_id="fake", model_id="fake-v1", canvas_id="cvs_material_0001", canvas_revision_id="cvr_material_0001",
        canvas_revision_checksum="a" * 64, canvas_plan_mode="reviewed", canvas_selected_node_ids=(),
        canvas_context={"revision_id": "cvr_material_0001", "revision_checksum": "a" * 64,
                        "selected_node_ids": [], "references": [], "model": {"selected": [], "recent_turns": []}},
        canvas_material_tools_enabled=True, idempotency_key="material-fixture-request-0001")


@pytest.mark.asyncio
async def test_canvas_material_native_tool_dispatch_and_same_job_replay(membership):
    engine, tables, factory = membership
    transport = Transport()
    provider = OpenAICompatibleProvider(capability=FakeLLMProvider.capability, endpoint="http://127.0.0.1:8123/v1", transport=transport)
    providers = ProviderRegistry(include_fake=True)
    providers._providers[("fake", "fake-v1")] = provider
    prompt_store = InMemoryPromptStore(providers=providers)
    materials = InMemoryPromptProgramStore()
    async def executor(scope, job_id, ordinal, arguments):
        return await dispatch_material_create(materials, scope, factory, job_id, ordinal, arguments)
    prompt_store.material_tool_executor = executor
    request = _request()
    assert not request.canvas_tools_enabled and not request.canvas_tool_sources
    job = await prompt_store.create_job(_scope(), request)
    with engine.begin() as conn:
        conn.execute(tables["jobs"].insert(), {"id": job.job_id, "workspace_id": "wsp_12345678", "project_id": "prj_12345678", "principal_id": "prn_creator01"})
    completed = await prompt_store.process_job(_scope(MembershipRole.WORKER), job.job_id)
    assert completed.status == "succeeded", completed.error_code
    output = prompt_store.revisions[prompt_store.drafts[completed.draft_id].current_revision_id].output
    assert len(output.material_receipts) == 1
    receipt = output.material_receipts[0].model_dump()
    assert receipt["label"] == ARGS["label"] and receipt["component_id"] and receipt["revision_id"]
    tools = transport.payloads[0]["tools"]
    assert [t["function"]["name"] for t in tools] == ["create_material"]
    properties = tools[0]["function"]["parameters"]["properties"]
    assert not {"principal_id", "session_id", "permission", "idempotency_key"} & properties.keys()
    row = await materials.get_component(_scope(), receipt["component_id"], include_revisions=False)
    assert row.latest_revision_id == receipt["revision_id"]
    replayed_output, _, _ = await prompt_store._generate_with_refusal_fallback(job, PromptAssetLoader().load("canvas", purpose="canvas_plan"), provider, None, _scope(MembershipRole.WORKER))
    replay = replayed_output.material_receipts[0].model_dump()
    assert replay == receipt
    with pytest.raises(PromptProgramConflict):
        await executor(_scope(MembershipRole.WORKER), job.job_id, 0, {**ARGS, "label": "changed"})
    with engine.begin() as conn:
        conn.execute(tables["memberships"].update().values(role="viewer"))
    with pytest.raises(ScopeViolation):
        await executor(_scope(MembershipRole.WORKER), job.job_id, 1, ARGS)
    with engine.begin() as conn:
        conn.execute(tables["memberships"].update().values(role="editor"))
        conn.execute(tables["principals"].update().values(disabled=True))
    with pytest.raises(ScopeViolation):
        await executor(_scope(MembershipRole.WORKER), job.job_id, 1, ARGS)




def test_canvas_api_entry_finalizes_material_receipt(membership):
    import asyncio
    from fastapi.testclient import TestClient
    from apps.api.main import create_app
    from generation_studio.assistant_editing import InMemoryAssistantStore
    from generation_studio.canvas import InMemoryCanvasStore
    from tests.canvas_contract.test_canvas_agent_prompt_job import _StaticResolver

    engine, tables, factory = membership
    scope = _scope()
    canvas, prompt = InMemoryCanvasStore(), InMemoryPromptStore()
    original = prompt.providers.resolve("local_openai", "qwen3.8-27b")
    transport = Transport()
    provider = OpenAICompatibleProvider(capability=original.capability, endpoint="http://127.0.0.1:8123/v1", transport=transport)
    prompt.providers._providers[("local_openai", "qwen3.8-27b")] = provider
    materials = InMemoryPromptProgramStore()
    async def executor(worker_scope, job_id, ordinal, arguments):
        return await dispatch_material_create(materials, worker_scope, factory, job_id, ordinal, arguments)
    prompt.material_tool_executor = executor
    app = create_app(auth_resolver=_StaticResolver(scope), canvas_store=canvas, llm_store=prompt, assistant_store=InMemoryAssistantStore())
    headers = {"Authorization": "Bearer test-token"}
    with TestClient(app) as client:
        document = client.post("/api/v1/canvases", json={"title": "Synthetic canvas"}, headers=headers).json()
        cid = document["canvas_id"]
        forbidden = client.post(f"/api/v1/canvases/{cid}/agent/jobs", headers=headers, json={
            "instruction": "synthetic", "canvas_material_tools_enabled": True,
            "idempotency_key": "canvas-material-forbidden-01"})
        assert forbidden.status_code == 422
        created = client.post(f"/api/v1/canvases/{cid}/agent/jobs", headers=headers, json={
            "instruction": "合成背景をプリセットに追加して", "selected_node_ids": [],
            "idempotency_key": "canvas-material-api-fixture-01"})
        assert created.status_code == 202, created.text
        job_id = created.json()["job_id"]
        saved = asyncio.run(prompt.get_canvas_agent_job(scope, cid, job_id))
        assert saved.request.canvas_material_tools_enabled
        assert not saved.request.canvas_tools_enabled and not saved.request.canvas_tool_sources
        with engine.begin() as conn:
            conn.execute(tables["jobs"].insert(), {"id": job_id, "workspace_id": "wsp_12345678", "project_id": "prj_12345678", "principal_id": "prn_creator01"})
        completed = asyncio.run(prompt.process_job(_scope(MembershipRole.WORKER), job_id))
        assert completed.status == "succeeded", completed.error_code
        result = client.get(f"/api/v1/canvases/{cid}/agent/jobs/{job_id}", headers=headers)
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["status"] == "succeeded"
        receipt = prompt.revisions[prompt.drafts[completed.draft_id].current_revision_id].output.material_receipts[0]
        assert receipt.label in body["plan"]["summary"]
        assert receipt.component_id in body["plan"]["summary"]
        assert receipt.revision_id in body["plan"]["summary"]
        assert body["plan"]["actions"] == []
        conversation = client.get(f"/api/v1/canvases/{cid}/agent/conversation", headers=headers)
        assert conversation.status_code == 200, conversation.text
        assert receipt.component_id in conversation.text and receipt.revision_id in conversation.text


@pytest.mark.asyncio
async def test_responses_material_tool_keeps_receipt_identifiers_out_of_model(membership):
    import copy
    from generation_studio.openai_provider import OpenAIResponsesProvider

    engine, tables, factory = membership
    job_id = "job_responses_fixture_01"
    with engine.begin() as conn:
        conn.execute(tables["jobs"].insert(), {"id": job_id, "workspace_id": "wsp_12345678", "project_id": "prj_12345678", "principal_id": "prn_creator01"})
    class ResponsesTransport:
        def __init__(self):
            self.calls = []
        async def post_json(self, _url, payload, **_kwargs):
            self.calls.append(copy.deepcopy(payload))
            if len(self.calls) == 1:
                return 200, {"status": "completed", "output": [{"type": "function_call", "id": "fc_fixture", "call_id": "call_fixture", "name": "create_material", "arguments": json.dumps(ARGS)}]}
            return 200, {"status": "completed", "output_text": json.dumps({"summary": "素材を作成しました。", "updates": []})}
    transport = ResponsesTransport()
    provider = OpenAIResponsesProvider(api_key_resolver=lambda: "synthetic-key", transport=transport)
    request = _request().model_copy(update={"provider_id": "openai", "model_id": "gpt-5.6-sol", "external_egress_approved": True})
    materials = InMemoryPromptProgramStore()
    async def executor(name, arguments):
        assert name == "create_material"
        return await dispatch_material_create(materials, _scope(MembershipRole.WORKER), factory, job_id, 0, arguments)
    output = await provider.generate_with_canvas_tools(request, PromptAssetLoader().load("canvas", purpose="canvas_plan"), None, executor)
    assert len(output.material_receipts) == 1
    receipt = output.material_receipts[0]
    assert receipt.label == ARGS["label"] and receipt.component_id and receipt.revision_id
    tools = transport.calls[0]["tools"]
    assert len(tools) == 1 and tools[0]["name"] == "create_material" and tools[0]["strict"] is True
    assert tools[0]["parameters"]["additionalProperties"] is False
    assert not {"principal_id", "session_id", "permission", "idempotency_key"} & tools[0]["parameters"]["properties"].keys()
    continuation = transport.calls[1]["input"]
    outputs = [item for item in continuation if isinstance(item, dict) and item.get("type") == "function_call_output"]
    assert len(outputs) == 1 and outputs[0]["call_id"] == "call_fixture"
    assert json.loads(outputs[0]["output"]) == {"status": "ok", "label": ARGS["label"]}
    sent = json.dumps(transport.calls, ensure_ascii=False)
    assert receipt.component_id not in sent and receipt.revision_id not in sent
