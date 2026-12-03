"""Durable Canvas Agent PromptJob/provider/finalizer contract tests."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.assistant_editing import InMemoryAssistantStore
from generation_studio.canvas import InMemoryCanvasStore
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import InMemoryPromptStore, PromptOutput
from generation_studio.security import AuthContext


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class _StaticResolver:
    def __init__(self, scope: ScopeContext) -> None:
        self.scope = scope

    async def resolve(self, _authorization: str | None) -> AuthContext:
        return AuthContext(
            self.scope.principal_id,
            self.scope.session_id,
            datetime.now(timezone.utc) + timedelta(hours=1),
            self.scope,
        )


def test_canvas_agent_uses_durable_provider_output_then_server_binds_selection() -> None:
    """Production-like auth queues first; the worker output becomes the plan."""

    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(
        auth_resolver=_StaticResolver(scope),
        canvas_store=canvas_store,
        llm_store=prompt_store,
        assistant_store=assistant_store,
    )
    # The local runtime is intentionally not started in this unit test.  Its
    # typed provider envelope is supplied by a server-owned adapter seam.
    provider = prompt_store.providers.resolve("local_openai", "qwen3.8-27b")

    async def generate(_request, _assets, _cancel):
        return PromptOutput(
            positive="provider summary",
            negative="",
            structured_content={
                "kind": "canvas_agent_provider_output",
                "summary": "provider summary",
                "updates": [{"instruction": "provider instruction"}],
            },
        )

    provider.generate = generate  # type: ignore[method-assign]
    headers = {"Authorization": "Bearer test-token"}
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "PromptJob"}, headers=headers).json()
        node_id = "cvn_prompt_job_node"
        added = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": canvas["current_revision_id"],
                "expected_revision_checksum": canvas["current_revision_checksum"],
                "idempotency_key": "prompt-job-add-node-01",
                "payload": {"node": {"node_id": node_id, "kind": "text", "title": "PromptJob", "instruction": "before"}},
            },
            headers=headers,
        )
        assert added.status_code == 201
        created = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/agent/jobs",
            json={
                "instruction": "make this semantic",
                "selected_node_ids": [node_id],
                "idempotency_key": "prompt-job-canvas-agent-01",
            },
            headers=headers,
        )
        assert created.status_code == 202
        queued = created.json()
        assert queued["status"] == "queued"
        assert queued["plan"] is None
        job_id = queued["job_id"]

    completed = asyncio.run(prompt_store.process_next(scope, worker_id=opaque_id("wrk")))
    assert completed is not None
    assert completed.status == "succeeded"

    with TestClient(app) as client:
        finalized = client.get(
            f"/api/v1/canvases/{canvas['canvas_id']}/agent/jobs/{job_id}",
            headers=headers,
        )
        assert finalized.status_code == 200
        body = finalized.json()
        assert body["status"] == "succeeded"
        assert body["proposal_status"] == "proposed"
        assert body["plan"]["summary"] == "provider summary"
        assert body["plan"]["actions"] == [
            {
                "action_type": "update_node",
                "payload": {"node_id": node_id, "changes": {"instruction": "provider instruction"}},
            }
        ]
