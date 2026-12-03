"""本人/管理者の予約principalを維持し、Applyと中断後receiptを実HTTPで確認する。"""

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


@pytest.mark.parametrize("actor_role", [MembershipRole.EDITOR, MembershipRole.ADMIN])
@pytest.mark.parametrize("boundary", [None, "before_canvas", "after_canvas"])
def test_apply_and_retry_keep_reserved_execution_principal(actor_role, boundary):
    class InterruptedCanvas(InMemoryCanvasStore):
        interrupted = False

        async def execute_action(self, scope, canvas_id, request, **kwargs):
            if request.action_type == "apply_agent_plan" and not self.interrupted:
                self.interrupted = True
                if boundary == "before_canvas":
                    raise RuntimeError("合成: 予約commit後Canvas commit前")
                result = await super().execute_action(scope, canvas_id, request, **kwargs)
                if boundary == "after_canvas":
                    raise RuntimeError("合成: Canvas commit後proposal reconcile前")
                return result
            return await super().execute_action(scope, canvas_id, request, **kwargs)

    owner = ScopeContext(
        principal_id="prn_apply_owner_editor",
        session_id="ses_apply_owner_editor",
        workspace_id="wsp_apply_synthetic",
        project_id="prj_apply_synthetic",
        role=MembershipRole.EDITOR,
    )
    actor = (
        owner
        if actor_role == MembershipRole.EDITOR
        else owner.model_copy(
            update={
                "principal_id": "prn_apply_other_admin",
                "session_id": "ses_apply_other_admin",
                "role": actor_role,
            }
        )
    )
    canvas, prompt, assistant = InterruptedCanvas(), InMemoryPromptStore(), InMemoryAssistantStore()
    document = asyncio.run(
        canvas.create_canvas(
            owner,
            title="合成Apply受入",
            graph=CanvasGraph(
                nodes=(
                    CanvasNode(
                        node_id="cvn_apply_synthetic",
                        kind="image",
                        title="合成作品",
                        instruction="before",
                    ),
                )
            ),
        )
    )
    cid = document.canvas_id
    provider_calls = []

    async def generate(request, _assets, _cancel):
        provider_calls.append(request)
        return PromptOutput(
            positive="笑顔へ修正",
            negative="",
            structured_content={
                "kind": "canvas_agent_provider_output",
                "summary": "笑顔へ修正",
                "updates": [{"instruction": "照明を保った笑顔"}],
            },
        )

    prompt.providers.resolve("local_openai", "qwen3.8-27b").generate = generate

    def client_for(scope):
        return TestClient(
            create_app(
                auth_resolver=_StaticResolver(scope),
                canvas_store=canvas,
                llm_store=prompt,
                assistant_store=assistant,
            ),
            headers={"Authorization": "Bearer synthetic"},
            raise_server_exceptions=False,
        )

    def applied_actions():
        return [
            action for action in canvas.actions.values() if action.action_type == "apply_agent_plan"
        ]

    with client_for(owner) as client:
        queued = client.post(
            f"/api/v1/canvases/{cid}/agent/jobs",
            json={
                "instruction": "表情を笑顔に",
                "selected_node_ids": ["cvn_apply_synthetic"],
                "idempotency_key": "synthetic-apply-recovery-01",
            },
        )
        assert queued.status_code == 202
        job_id = queued.json()["job_id"]
        completed = asyncio.run(prompt.process_job(owner, job_id, worker_id="wrk_apply_synthetic"))
        assert completed.status == "succeeded", (completed.error_code, len(provider_calls))
        review = client.get(f"/api/v1/canvases/{cid}/agent/jobs/{job_id}").json()
    route = f"/api/v1/canvases/{cid}/agent/plans/{review['plan_id']}/apply"
    body = {"expected_revision_checksum": review["plan"]["base_canvas_checksum"]}
    with client_for(actor) as client:
        first = client.post(route, json=body)
        assert first.status_code == (500 if boundary else 202), first.text
    proposal = assistant.canvas_proposals[review["proposal_id"]]
    assert proposal.principal_id == owner.principal_id
    assert proposal.apply_idempotency_key.endswith(":" + actor.principal_id)
    if boundary == "before_canvas":
        other = (
            owner
            if actor != owner
            else owner.model_copy(
                update={
                    "principal_id": "prn_apply_other_admin",
                    "session_id": "ses_apply_other_admin",
                    "role": MembershipRole.ADMIN,
                }
            )
        )
        with client_for(other) as client:
            assert client.post(route, json=body).status_code == 409
        assert not applied_actions()
    if boundary == "after_canvas":
        with client_for(owner) as client:
            restored = client.get(f"/api/v1/canvases/{cid}/agent/jobs/{job_id}")
            assert restored.status_code == 200, restored.text
            assert restored.json()["proposal_status"] == "applied"
    with client_for(actor) as client:
        retried = client.post(route, json=body)
        assert retried.status_code == 202, retried.text
        action_id = retried.json()["action"]["action_id"]
        repeated = client.post(route, json=body)
        assert repeated.status_code == 202
        assert repeated.json()["action"]["action_id"] == action_id
    with client_for(owner) as client:
        receipt = client.post(route, json=body)
        assert receipt.status_code == 202, receipt.text
        assert receipt.json()["action"]["action_id"] == action_id
        assert (
            client.get(f"/api/v1/canvases/{cid}/agent/plans/{review['plan_id']}").json()[
                "proposal_status"
            ]
            == "applied"
        )
        current = client.get(f"/api/v1/canvases/{cid}").json()["revision"]
        assert current["graph"]["nodes"][0]["instruction"] == "照明を保った笑顔"
    outsider = owner.model_copy(
        update={"principal_id": "prn_apply_other_editor", "session_id": "ses_apply_other_editor"}
    )
    with client_for(outsider) as client:
        assert client.post(route, json=body).status_code in {403, 404}
    assert len(applied_actions()) == 1
    assert applied_actions()[0].principal_id == actor.principal_id
    assert sum(len(rows) for rows in canvas.revisions.values()) == 2
    assert len(assistant.canvas_proposals) == 1
    proposal = assistant.canvas_proposals[review["proposal_id"]]
    assert proposal.status == "applied"
    assert proposal.principal_id == owner.principal_id
    assert proposal.apply_idempotency_key.endswith(":" + actor.principal_id)
    assert len(asyncio.run(assistant.list_turns(owner, proposal.session_id))) == 2
    assert len(prompt.jobs) == len(provider_calls) == 1
