"""typed plan保存後の中断を、GET/履歴だけで所有者scopeへ復旧する。"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from generation_studio.assistant_editing import InMemoryAssistantStore
from generation_studio.canvas import CanvasGraph, CanvasNode, InMemoryCanvasStore
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import InMemoryPromptStore, PromptOutput

from apps.api.main import create_app
from tests.canvas_contract.test_canvas_agent_prompt_job import _StaticResolver


@pytest.mark.parametrize("boundary", ["before_proposal", "after_proposal", "before_assistant_turn"])
@pytest.mark.parametrize("foreign_admin", [False, True])
def test_get_recovers_typed_plan_review_without_provider_rerun(boundary, foreign_admin):
    class InterruptedStore(InMemoryAssistantStore):
        interrupted = False

        async def save_canvas_proposal(self, scope, proposal):
            if not self.interrupted and boundary == "before_proposal":
                self.interrupted = True
                raise RuntimeError("合成: typed revision保存後の中断")
            saved = await super().save_canvas_proposal(scope, proposal)
            if not self.interrupted and boundary == "after_proposal":
                self.interrupted = True
                raise RuntimeError("合成: proposal保存後の中断")
            return saved

        async def append_turn(self, scope, turn):
            if (
                not self.interrupted
                and boundary == "before_assistant_turn"
                and turn.role == "assistant"
            ):
                self.interrupted = True
                raise RuntimeError("合成: user turn保存後の中断")
            return await super().append_turn(scope, turn)

    editor = ScopeContext(
        principal_id="prn_recovery_editor",
        session_id="ses_recovery_editor",
        workspace_id="wsp_recovery_synthetic",
        project_id="prj_recovery_synthetic",
        role=MembershipRole.EDITOR,
    )
    reader = (
        editor.model_copy(
            update={
                "principal_id": "prn_recovery_admin",
                "session_id": "ses_recovery_admin",
                "role": MembershipRole.ADMIN,
            }
        )
        if foreign_admin
        else editor
    )
    canvas, prompt, assistant = InMemoryCanvasStore(), InMemoryPromptStore(), InterruptedStore()
    provider_calls = []

    async def generate(request, _assets, _cancel):
        provider_calls.append(request)
        return PromptOutput(
            positive="合成笑顔の提案",
            structured_content={
                "kind": "canvas_agent_provider_output",
                "summary": "合成笑顔の提案",
                "updates": [{"instruction": "照明を保った笑顔"}],
            },
        )

    prompt.providers.resolve("local_openai", "qwen3.8-27b").generate = generate
    document = asyncio.run(
        canvas.create_canvas(
            editor,
            title="復旧する合成作品",
            graph=CanvasGraph(
                nodes=(CanvasNode(node_id="cvn_recovery_selected", kind="image", title="合成作品"),)
            ),
        )
    )
    cid = document.canvas_id
    app = create_app(
        auth_resolver=_StaticResolver(editor),
        canvas_store=canvas,
        llm_store=prompt,
        assistant_store=assistant,
    )
    with TestClient(
        app, headers={"Authorization": "Bearer synthetic"}, raise_server_exceptions=False
    ) as client:
        queued = client.post(
            f"/api/v1/canvases/{cid}/agent/jobs",
            json={
                "instruction": "笑顔にして",
                "selected_node_ids": ["cvn_recovery_selected"],
                "idempotency_key": "recovery:synthetic:01",
            },
        )
        assert queued.status_code == 202, queued.text
        job_id = queued.json()["job_id"]
        owner_session = next(iter(assistant.sessions.values())).session_id
        assert (
            asyncio.run(
                prompt.process_job(editor, job_id, worker_id="wrk_recovery_synthetic")
            ).status
            == "succeeded"
        )
        failed = client.get(f"/api/v1/canvases/{cid}/agent/jobs/{job_id}")
        assert failed.status_code == 500
    assert assistant.interrupted
    assert len(provider_calls) == 1
    revision_count = len(prompt.revisions)

    # 新API compositionでプロセス再起動を模擬。Provider実行を禁止し、typed行からだけ復旧。
    async def forbidden_provider(*_args):
        pytest.fail("復旧でProviderを再実行してはいけない")

    prompt.providers.resolve("local_openai", "qwen3.8-27b").generate = forbidden_provider
    recovered_app = create_app(
        auth_resolver=_StaticResolver(reader),
        canvas_store=canvas,
        llm_store=prompt,
        assistant_store=assistant,
    )
    with TestClient(recovered_app, headers={"Authorization": "Bearer synthetic"}) as client:
        # historyの初回GETがJob GETを通り、不足proposalとturnを保存する。
        history = client.get(f"/api/v1/canvases/{cid}/agent/conversation")
        assert history.status_code == 200, history.text
        restored = client.get(f"/api/v1/canvases/{cid}/agent/jobs/{job_id}")
        assert restored.status_code == 200, restored.text
        body = restored.json()
        assert body["proposal_id"] is not None
        assert body["proposal_status"] == "proposed"
        assert body["plan"]["summary"] == "合成笑顔の提案"
        assert len(assistant.canvas_proposals) == 1
        proposal = assistant.canvas_proposals[body["proposal_id"]]
        assert proposal.principal_id == editor.principal_id
        assert proposal.session_id == owner_session
        assert len(asyncio.run(assistant.list_turns(editor, owner_session))) == 2
        message = next(row for row in history.json()["messages"] if row.get("proposal"))
        assert message["proposal"]["status"] == "proposed"
        assert client.get(f"/api/v1/canvases/{cid}/agent/conversation").status_code == 200
        assert len(asyncio.run(assistant.list_turns(editor, owner_session))) == 2
    with TestClient(
        create_app(
            auth_resolver=_StaticResolver(editor),
            canvas_store=canvas,
            llm_store=prompt,
            assistant_store=assistant,
        ),
        headers={"Authorization": "Bearer synthetic"},
    ) as client:
        applied = client.post(
            f"/api/v1/canvases/{cid}/agent/plans/{body['plan_id']}/apply",
            json={"expected_revision_checksum": body["plan"]["base_canvas_checksum"]},
        )
        assert applied.status_code == 202, applied.text
        assert assistant.canvas_proposals[body["proposal_id"]].status == "applied"
        current = client.get(f"/api/v1/canvases/{cid}").json()["revision"]
        assert current["graph"]["nodes"][0]["instruction"] == "照明を保った笑顔"
    assert len(prompt.jobs) == 1
    assert len(prompt.revisions) == revision_count
    assert len(provider_calls) == 1
