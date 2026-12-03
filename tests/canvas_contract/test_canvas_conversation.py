"""合成作品だけで会話継続、revision保護、停止、再読込を実HTTP検証する。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from generation_studio.assistant_editing import InMemoryAssistantStore
from generation_studio.canvas import (
    CanvasGraph,
    CanvasNode,
    InMemoryCanvasStore,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import InMemoryPromptStore, LocalOpenAIProvider, PromptCompiler
from jsonschema import Draft202012Validator

from apps.api.main import create_app
from tests.canvas_contract.test_canvas_agent_prompt_job import _StaticResolver


def fixture():
    scope = ScopeContext(principal_id="prn_chat_fixture", session_id="ses_chat_fixture", workspace_id="wsp_chat_fixture", project_id="prj_chat_fixture", role=MembershipRole.OWNER)
    canvas, prompt, assistant = InMemoryCanvasStore(), InMemoryPromptStore(), InMemoryAssistantStore()
    return scope, canvas, prompt, assistant


def add(client, canvas_id, node_id, title):
    current = client.get(f"/api/v1/canvases/{canvas_id}").json()["revision"]
    result = client.post(f"/api/v1/canvases/{canvas_id}/actions", json={"action_type": "add_node", "expected_revision_id": current["revision_id"], "expected_revision_checksum": current["checksum"], "idempotency_key": f"add-{node_id}", "payload": {"node": {"node_id": node_id, "kind": "image", "title": title, "instruction": "A synthetic geometric character"}}})
    assert result.status_code == 201, result.text
    return result.json()["revision"]


@pytest.mark.parametrize(
    ("instruction", "expected_tools"),
    [
        ("この画像の衣装を維持して背景だけ変えて", True),
        ("このキャラを再現して", True),
        ("この髪型だけ参考にして", True),
        ("keep this outfit, change the background", True),
        ("この画像を分析しないで", False),
        ("don't analyze this image", False),
        ("Add a red scarf to the next image", False),
    ],
)
def test_agent_api_publishes_tools_for_selected_image_reuse_intent_only(
    instruction: str, expected_tools: bool
):
    from generation_studio.canvas_agent_tools import canvas_image_tool_schemas

    scope, canvas, prompt, assistant = fixture()
    checksum = "a" * 64
    selected_node = CanvasNode(
        node_id="cvn_canvas_tool_source",
        kind="image",
        title="Pinned synthetic source",
    )
    document = asyncio.run(
        canvas.create_canvas(
            scope,
            title="Pinned image context",
            graph=CanvasGraph(nodes=(selected_node,)),
        )
    )
    base = asyncio.run(canvas.get_current_revision(scope, document.canvas_id))
    asyncio.run(
        canvas.execute_action(
            scope,
            document.canvas_id,
            {
                "action_type": "adopt_output",
                "expected_revision_checksum": base.checksum,
                "idempotency_key": "reference-tool-bind-source",
                "payload": {
                    "node_id": selected_node.node_id,
                    "binding": {
                        "source_type": "asset",
                        "source_id": "ast_canvas_tool_source",
                        "source_checksum": checksum,
                    },
                },
            },
        )
    )
    app = create_app(scope=scope, canvas_store=canvas, llm_store=prompt, assistant_store=assistant)
    with TestClient(app) as client:
        revision = client.get(f"/api/v1/canvases/{document.canvas_id}").json()["revision"]
        response = client.post(
            f"/api/v1/canvases/{document.canvas_id}/agent/jobs",
            json={
                "instruction": instruction,
                "selected_node_ids": [selected_node.node_id],
                "expected_revision_id": revision["revision_id"],
                "expected_revision_checksum": revision["checksum"],
                "idempotency_key": "reference-tool-api-turn",
            },
        )
        assert response.status_code == 202, response.text
        durable = asyncio.run(
            prompt.get_canvas_agent_job(scope, document.canvas_id, response.json()["job_id"])
        )

    request = durable.request
    assert request.canvas_tools_enabled is expected_tools
    if expected_tools:
        assert len(request.canvas_tool_sources) == 1
        assert request.canvas_tool_sources[0].model_dump(mode="json") == {
            "source_type": "asset",
            "source_id": "ast_canvas_tool_source",
            "checksum": checksum,
        }
    else:
        assert request.canvas_tool_sources == ()
    schemas = canvas_image_tool_schemas(request)
    assert bool(schemas) is expected_tools
    assert request.canvas_tagger_license_acknowledged is False
    if expected_tools:
        assert [item["function"]["name"] for item in schemas] == ["caption_reference_image"]


def test_agent_api_does_not_publish_image_tools_without_a_selected_source_pin():
    from generation_studio.canvas_agent_tools import canvas_image_tool_schemas

    scope, canvas, prompt, assistant = fixture()
    document = asyncio.run(
        canvas.create_canvas(
            scope,
            title="No selected image source",
            graph=CanvasGraph(
                nodes=(CanvasNode(node_id="cvn_canvas_no_source", kind="image", title="No source"),)
            ),
        )
    )
    app = create_app(scope=scope, canvas_store=canvas, llm_store=prompt, assistant_store=assistant)
    with TestClient(app) as client:
        revision = client.get(f"/api/v1/canvases/{document.canvas_id}").json()["revision"]
        response = client.post(
            f"/api/v1/canvases/{document.canvas_id}/agent/jobs",
            json={
                "instruction": "この髪型だけ参考にして",
                "selected_node_ids": ["cvn_canvas_no_source"],
                "expected_revision_id": revision["revision_id"],
                "expected_revision_checksum": revision["checksum"],
                "idempotency_key": "reference-tool-no-pin",
            },
        )
        assert response.status_code == 202, response.text
        durable = asyncio.run(
            prompt.get_canvas_agent_job(scope, document.canvas_id, response.json()["job_id"])
        )

    assert durable.request.canvas_tools_enabled is False
    assert durable.request.canvas_tool_sources == ()
    assert canvas_image_tool_schemas(durable.request) == ()


def test_conversation_recovers_existing_turns_and_compiles_selected_work_and_followup():
    scope, canvas, prompt, assistant = fixture()
    app = create_app(scope=scope, canvas_store=canvas, llm_store=prompt, assistant_store=assistant)
    with TestClient(app) as client:
        first_node = "cvn_chat_first_node"
        second_node = "cvn_chat_second_node"
        document = asyncio.run(canvas.create_canvas(scope, title="合成作品", graph=CanvasGraph(nodes=(CanvasNode(node_id=first_node, kind="image", title="合成キャラクター 512", instruction="A synthetic geometric character"),))))
        cid = document.canvas_id
        base = add(client, cid, second_node, "別の合成作品")
        request = {"instruction": "表情を笑顔に変えて、照明は暖かく", "selected_node_ids": [first_node], "expected_revision_id": base["revision_id"], "expected_revision_checksum": base["checksum"], "idempotency_key": "conversation-first-turn"}
        response = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json=request)
        assert response.status_code == 202, response.text
        job = response.json()
        pin = asyncio.run(prompt.get_canvas_agent_job(scope, cid, job["job_id"])).request
        assert pin.canvas_context["selected_node_ids"] == [first_node]
        assert pin.canvas_context["revision_id"] == base["revision_id"]
        assert pin.canvas_context["model"]["selected"][0]["kind"] == "image"
        assets = prompt.assets.load(pin.media, purpose=pin.purpose)
        compiled = PromptCompiler.compile(pin, assets)
        provider_text = json.dumps(LocalOpenAIProvider._messages(compiled), ensure_ascii=False)
        assert "合成キャラクター" in provider_text and "512" in provider_text
        assert first_node not in provider_text and base["revision_id"] not in provider_text and "ast_synthetic_mask" not in provider_text
        assert client.post(f"/api/v1/canvases/{cid}/agent/plans/{job['plan_id']}/apply", json={"expected_revision_checksum": base["checksum"]}).status_code == 202
        current = client.get(f"/api/v1/canvases/{cid}").json()["revision"]
        followup = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json={"instruction": "前の照明を保ったまま目を閉じて", "selected_node_ids": [first_node], "expected_revision_checksum": current["checksum"], "idempotency_key": "conversation-followup-turn"})
        assert followup.status_code == 202, followup.text
        followup_pin = asyncio.run(prompt.get_canvas_agent_job(scope, cid, followup.json()["job_id"])).request
        assert any("暖かく" in item["content"] for item in followup_pin.canvas_context["model"]["recent_turns"])
        assert followup_pin.canvas_context["model"]["selected"][0]["instruction"] == request["instruction"]
        stale = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json={**request, "selected_node_ids": [second_node], "idempotency_key": "conversation-stale-selection"})
        assert stale.status_code == 409
        history = client.get(f"/api/v1/canvases/{cid}/agent/conversation")
        assert history.status_code == 200, history.text
        schema = json.loads((Path(__file__).resolve().parents[2] / "packages/agent-chat/contract.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(history.json())
        assert [item["role"] for item in history.json()["messages"]] == ["user", "assistant", "user", "assistant"]
        assert history.json()["messages"][1]["proposal"]["status"] == "applied"
        sid = history.json()["sessionId"]
    # frontendを再読込した別APIインスタンスから同じ正本を復元。
    with TestClient(create_app(scope=scope, canvas_store=canvas, llm_store=prompt, assistant_store=assistant)) as restarted:
        restored = restarted.get(f"/api/v1/canvases/{cid}/agent/conversation").json()
        assert restored["sessionId"] == sid
        assert len(restored["messages"]) == 4
        assert len(asyncio.run(assistant.list_turns(scope, sid))) == 4


def test_mask_and_image_identity_are_pinned_but_not_sent_as_model_text():
    from types import SimpleNamespace

    from generation_studio.canvas_conversation import compile_canvas_context
    revision = SimpleNamespace(revision_id="cvr_synthetic", checksum="a" * 64, graph=CanvasGraph(nodes=(CanvasNode(node_id="cvn_selected", kind="image", title="合成画像", payload={"generation_settings": {"width": 512}, "branch_mask_asset_id": "ast_synthetic_mask", "branch_mask_checksum": "b" * 64, "branch_source_binding": {"source_id": "ast_synthetic_source", "source_checksum": "c" * 64}}),)))
    context = compile_canvas_context(revision, ["cvn_selected"], [])
    assert context["references"][0]["source_id"] == "ast_synthetic_mask"
    assert context["references"][0]["checksum"] == "b" * 64
    assert context["references"][1] == {"node_id": "cvn_selected", "source_id": "ast_synthetic_source", "checksum": "c" * 64, "relation": "branch_source"}
    assert context["model"]["selected"][0]["mask_present"]
    assert "ast_synthetic_mask" not in json.dumps(context["model"])
    assert "ast_synthetic_source" not in json.dumps(context["model"])
    assert context["model"]["selected"][0]["settings"]["generation_settings"]["width"] == 512


def test_admin_history_finalizes_editor_job_in_the_requester_session():
    editor, canvas, prompt, assistant = fixture()
    editor = editor.model_copy(update={"role": MembershipRole.EDITOR})
    admin = editor.model_copy(update={"principal_id": "prn_chat_admin", "session_id": "ses_chat_admin", "role": MembershipRole.ADMIN})
    from generation_studio.llm import PromptOutput

    async def generate(_request, _assets, _cancel):
        return PromptOutput(positive="合成表情の提案", structured_content={"kind": "canvas_agent_provider_output", "summary": "合成表情の提案", "updates": [{"instruction": "合成キャラクターの笑顔"}]})

    prompt.providers.resolve("local_openai", "qwen3.8-27b").generate = generate
    with TestClient(create_app(auth_resolver=_StaticResolver(editor), canvas_store=canvas, llm_store=prompt, assistant_store=assistant), headers={"Authorization": "Bearer synthetic"}) as client:
        document = asyncio.run(canvas.create_canvas(editor, title="共同の合成作品", graph=CanvasGraph(nodes=(CanvasNode(node_id="cvn_editor_selected", kind="image", title="合成作品"),))))
        cid = document.canvas_id
        job = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json={"instruction": "表情を笑顔に", "selected_node_ids": ["cvn_editor_selected"], "idempotency_key": "editor-owned-conversation"}).json()
        assert job["status"] == "queued"
        session_before = next(iter(assistant.sessions.values()))
        completed = asyncio.run(prompt.process_job(editor, job["job_id"], worker_id="wrk_editor_test"))
        assert completed.status == "succeeded"
    with TestClient(create_app(scope=admin, canvas_store=canvas, llm_store=prompt, assistant_store=assistant)) as client:
        history = client.get(f"/api/v1/canvases/{cid}/agent/conversation")
        assert history.status_code == 200, history.text
        proposal = next(iter(assistant.canvas_proposals.values()))
        assert proposal.principal_id == editor.principal_id
        assert proposal.session_id == session_before.session_id
        assert len(asyncio.run(assistant.list_turns(editor, session_before.session_id))) == 2
        message = next(row for row in history.json()["messages"] if row.get("proposal"))
        assert message["run"]["status"] == "succeeded"
        assert message["proposal"]["status"] == "proposed"
        assert client.get(f"/api/v1/canvases/{cid}/agent/conversation").status_code == 200
        assert len(assistant.canvas_proposals) == 1


def test_stop_queued_job_and_reload_failure_without_allocating_another_job():
    scope, canvas, prompt, assistant = fixture()
    # productionと同じqueued経路。local modelは起動せず停止を確認する。
    app = create_app(auth_resolver=_StaticResolver(scope), canvas_store=canvas, llm_store=prompt, assistant_store=assistant)
    with TestClient(app, headers={"Authorization": "Bearer synthetic-fixture"}) as client:
        cid = client.post("/api/v1/canvases", json={"title": "停止する合成作品"}).json()["canvas_id"]
        add(client, cid, "cvn_chat_stop_node", "停止対象")
        body = {"instruction": "笑顔に変えて", "selected_node_ids": ["cvn_chat_stop_node"], "idempotency_key": "conversation-stop-turn"}
        job = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json=body).json()
        assert job["status"] == "queued"
        stopped = client.post(f"/api/v1/canvases/{cid}/agent/jobs/{job['job_id']}/cancel")
        assert stopped.status_code == 200 and stopped.json()["status"] == "cancelled"
        retry = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json=body)
        assert retry.json()["job_id"] == job["job_id"]
        assert len(prompt.jobs) == 1
        history = client.get(f"/api/v1/canvases/{cid}/agent/conversation").json()
        assert history["messages"][-1]["run"]["status"] == "cancelled"
        assert history["messages"][-1]["text"] == "Request stopped."
        other = client.post("/api/v1/canvases", json={"title": "別作品"}).json()["canvas_id"]
        assert client.post(f"/api/v1/canvases/{other}/agent/jobs/{job['job_id']}/cancel").status_code == 404


def test_generated_run_is_projected_from_existing_queue_without_an_assistant_turn():
    from generation_studio.canvas import CanvasExecutionDispatcher
    from generation_studio.queue import InMemoryRunQueue
    scope, canvas, prompt, assistant = fixture()
    queue = InMemoryRunQueue()
    async def dispatch(current_scope, node, **_kwargs):
        return await queue.create_run(current_scope, {"output_kind": "image", "prompt": node.instruction}, idempotency_key="conversation-generation")
    canvas.dispatcher = CanvasExecutionDispatcher(run_store=queue, image_dispatcher=dispatch)
    canvas.run_store = queue
    app = create_app(scope=scope, queue=queue, canvas_store=canvas, llm_store=prompt, assistant_store=assistant)
    with TestClient(app) as client:
        document = asyncio.run(canvas.create_canvas(scope, title="会話生成", graph=CanvasGraph(nodes=(CanvasNode(node_id="cvn_chat_execute_node", kind="image", title="笑顔の画像", instruction="Smile", execution={"kind": "image"}),))))
        cid = document.canvas_id
        job = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json={"instruction": "笑顔を柔らかく", "selected_node_ids": ["cvn_chat_execute_node"], "idempotency_key": "conversation-generation-edit"}).json()
        rev = client.get(f"/api/v1/canvases/{cid}").json()["revision"]
        assert client.post(f"/api/v1/canvases/{cid}/agent/plans/{job['plan_id']}/apply", json={"expected_revision_checksum": rev["checksum"]}).status_code == 202
        rev = client.get(f"/api/v1/canvases/{cid}").json()["revision"]
        executed = client.post(f"/api/v1/canvases/{cid}/actions", json={"action_type": "generate_node", "expected_revision_id": rev["revision_id"], "expected_revision_checksum": rev["checksum"], "idempotency_key": "conversation-generation-action", "payload": {"node_id": "cvn_chat_execute_node"}})
        assert executed.status_code == 201, executed.text
        history = client.get(f"/api/v1/canvases/{cid}/agent/conversation").json()
        result = next(message for message in history["messages"] if message["role"] == "tool")
        assert result["run"]["status"] == "queued"
        assert len(queue._runs) == 1
        assert len(asyncio.run(assistant.list_turns(scope, history["sessionId"]))) == 2
        async def complete_existing_run():
            from hashlib import sha256

            from generation_studio.domain import ExecutionManifest, ImageExecutionSelection
            worker = scope.model_copy(update={"role": MembershipRole.WORKER})
            lease = await queue.claim_next(worker, "wrk_conversation_test")
            await queue.start(worker, lease)
            metadata = {"asset_id": "ast_conversation_synthetic_result", "workspace_id": scope.workspace_id, "project_id": scope.project_id, "checksum": sha256(b"synthetic").hexdigest(), "mime_type": "image/png", "byte_size": 9, "storage_key": "synthetic/result.png"}
            await queue.create_asset(scope, metadata)
            await queue.mark_output_pending(worker, lease)
            manifest = ExecutionManifest(run_id=result["run"]["id"], scope=scope, executor_kind="remote_image", provider_id="synthetic", model_id="fixture", purpose="image_generation", prompt="Soft smile", image_selection=ImageExecutionSelection(engine_id="ime_synthetic_test", family_id="imf_synthetic_test", model_id="imd_synthetic_test"))
            await queue.ingest_output(worker, lease, manifest, metadata)
        asyncio.run(complete_existing_run())
        recovered = client.get(f"/api/v1/canvases/{cid}").json()["revision"]["graph"]["nodes"][0]
        assert recovered["status"] == "ready" and len(recovered["candidates"]) == 1
        completed_history = client.get(f"/api/v1/canvases/{cid}/agent/conversation").json()
        completed_run = next(message["run"] for message in completed_history["messages"] if message["role"] == "tool")
        assert completed_run["status"] == "succeeded" and completed_run["outputs"][0]["kind"] == "asset"
        assert len(asyncio.run(assistant.list_turns(scope, history["sessionId"]))) == 2


def test_canvas_api_model_requires_approval_and_compiles_selected_context_without_external_network():
    from generation_studio.llm import (
        DEEPINFRA_DEFAULT_MAX_COST_MICROS,
        DEEPINFRA_MODEL_ID,
        DeepInfraProvider,
        ProviderRegistry,
    )

    from tests.llm.test_providers import _Transport
    scope, canvas, _, assistant = fixture()
    transport = _Transport({"summary": "背景と照明を維持して表情を修正", "updates": [{"instruction": "Soft smile, same lighting"}]})
    provider = DeepInfraProvider(api_key_resolver=lambda: "synthetic-test-credential", transport=transport)
    prompt = InMemoryPromptStore(providers=ProviderRegistry(deepinfra=provider))
    app = create_app(scope=scope, canvas_store=canvas, llm_store=prompt, assistant_store=assistant)
    with TestClient(app) as client:
        cid = client.post("/api/v1/canvases", json={"title": "API合成作品"}).json()["canvas_id"]
        add(client, cid, "cvn_api_selected_node", "合成キャラクター")
        body = {"instruction": "表情を変えて", "selected_node_ids": ["cvn_api_selected_node"], "provider_id": "deepinfra", "model_id": DEEPINFRA_MODEL_ID, "idempotency_key": "api-conversation-no-approval"}
        rejected = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json=body)
        assert rejected.status_code == 503 and not prompt.jobs and not transport.payloads
        approved = {**body, "idempotency_key": "api-conversation-approved", "external_egress_approved": True, "max_cost_micros": DEEPINFRA_DEFAULT_MAX_COST_MICROS}
        response = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json=approved)
        assert response.status_code == 202, response.text
        assert response.json()["status"] == "succeeded"
        assert response.json()["plan"]["actions"][0]["payload"]["node_id"] == "cvn_api_selected_node"
        model_text = json.dumps(transport.payloads[0]["messages"], ensure_ascii=False)
        assert "合成キャラクター" in model_text and "cvn_api_selected_node" not in model_text
        changed_approval = client.post(f"/api/v1/canvases/{cid}/agent/jobs", json={**approved, "max_cost_micros": approved["max_cost_micros"] + 1})
        assert changed_approval.status_code == 409 and len(transport.payloads) == 1
