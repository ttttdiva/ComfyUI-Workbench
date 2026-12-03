"""公開合成データで Canvas Agent の API から素材棚までを検証する。"""
import builtins
import asyncio
import io
import json
import os
import socket
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from sqlalchemy import update

from apps.api.main import create_app
from apps.api.material_authoring_tools import dispatch_material_create
from generation_studio.assistant_editing import InMemoryAssistantStore
from generation_studio.canvas import InMemoryCanvasStore
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
from generation_studio.llm import OpenAICompatibleProvider, PostgresPromptStore, ProviderRegistry
from generation_studio.models import ProjectMembership
from generation_studio.security import AuthContext
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from tests.auth_contract.test_consumer_api_worker_chain import (
    chain_db, _MockPromptAssets, PRINCIPAL_A, SESSION_A, WORKSPACE_ID, PROJECT_ID,
)


ARGS = {"namespace_path": "fixture/azure_geometry", "component_kind": "selectable",
        "role_id": "background", "label": "Synthetic azure geometry",
        "template_source": "synthetic azure geometry", "default_category": "background"}


class CanvasAssets(_MockPromptAssets):
    def load(self, media="image", *, purpose="image_prompt", **kwargs):
        return super().load("image", purpose=purpose, **kwargs)


@pytest.fixture
def _isolate_image_tool_operator_profiles():
    # suite 共通 fixture の一時ディレクトリを使わない。
    pass


@pytest.fixture
async def guarded_environment(monkeypatch):
    # アプリの環境参照は空の合成環境に限定し、設定ファイルと実 socket を遮断する。
    monkeypatch.setattr(os, "environ", {})
    for module, name in ((builtins, "open"), (io, "open"), (os, "open")):
        original = getattr(module, name)
        def guarded(path, *args, _original=original, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                normalized = os.fsdecode(path).replace("\\", "/").lower()
                if normalized.split("/")[-1] == ".env" or "/runtime/generation-studio/" in f"/{normalized}":
                    raise AssertionError("実設定ファイルへのアクセスは禁止")
            return _original(path, *args, **kwargs)
        monkeypatch.setattr(module, name, guarded)
    def no_socket(*args, **kwargs):
        raise AssertionError("実ネットワークは禁止")
    with monkeypatch.context() as guard:
        guard.setattr(socket.socket, "connect", no_socket)
        guard.setattr(socket.socket, "connect_ex", no_socket)
        yield


@pytest.mark.asyncio
async def test_canvas_material_api_durable_native_tool_and_replay(chain_db, guarded_environment):
    # SQLite の単一接続で並行 session が互いの transaction を閉じないよう直列化する。
    session_lock = asyncio.Lock()
    @asynccontextmanager
    async def sessions():
        async with session_lock:
            async with chain_db() as session:
                yield session

    scope = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID,
                         project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    worker = scope.model_copy(update={"role": MembershipRole.WORKER})
    class Resolver:
        async def resolve(self, authorization):
            assert authorization == "Bearer synthetic-test"
            return AuthContext(scope.principal_id, scope.session_id,
                               datetime.now(timezone.utc) + timedelta(hours=1), scope)
    class Unavailable:
        def is_available(self):
            return False

    calls = []
    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if len(calls) % 2:
            return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{"id": "call_synthetic", "type": "function",
                "function": {"name": "create_material", "arguments": json.dumps(ARGS)}}]}}]})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps({"summary": "合成素材を作成しました。", "updates": []})}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as remote:
        class HttpTransport:
            async def post_json(self, url, payload, **kwargs):
                return await remote.post(url, json=payload, headers=kwargs.get("headers"))
        providers = ProviderRegistry(include_fake=True)
        capability = providers.resolve("local_openai", "qwen3.8-27b").capability
        provider = OpenAICompatibleProvider(capability=capability, endpoint="http://127.0.0.1:8123/v1", transport=HttpTransport())
        providers._providers[("local_openai", "qwen3.8-27b")] = provider
        prompt = PostgresPromptStore(sessions, providers=providers, assets=CanvasAssets())
        materials = InMemoryPromptProgramStore()
        async def executor(worker_scope, job_id, ordinal, arguments):
            return await dispatch_material_create(materials, worker_scope, sessions, job_id, ordinal, arguments)
        prompt.material_tool_executor = executor
        app = create_app(auth_resolver=Resolver(), session_factory=sessions, llm_store=prompt,
                         canvas_store=InMemoryCanvasStore(), assistant_store=InMemoryAssistantStore(),
                         variation_program_store=materials, muse_remote=Unavailable(), grok_bot=Unavailable(),
                         provider_env_path=Path("synthetic-no-env"), browser_status={})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer synthetic-test"}) as client:
            created_canvas = await client.post("/api/v1/canvases", json={"title": "Synthetic canvas"})
            assert created_canvas.status_code == 201
            canvas_id = created_canvas.json()["canvas_id"]
            response = await client.post(f"/api/v1/canvases/{canvas_id}/agent/jobs", json={
                "instruction": "合成背景を素材に追加して", "selected_node_ids": [],
                "idempotency_key": "synthetic-material-api-operation-01"})
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            job = await prompt.get_canvas_agent_job(scope, canvas_id, job_id)
            assert job.status == "queued"
            assert job.request.canvas_material_tools_enabled and not job.request.canvas_tools_enabled
            completed = await prompt.process_job(worker, job_id, worker_id="wrk_synthetic_material")
            assert completed.status == "succeeded", completed.error_code
            assert [t["function"]["name"] for t in calls[0]["tools"]] == ["create_material"]
            catalog = await client.get("/api/v1/variation-components/catalog")
            assert catalog.status_code == 200
            rows = catalog.json()
            assert len(rows) == 1 and rows[0]["label"] == ARGS["label"]
            assert set(rows[0]) == {"component_id", "latest_revision_id", "namespace_path", "component_kind", "role_id", "status", "label"}
            assert len(materials._components) == len(materials._component_revisions) == 1

            # 同一 Job/ordinal の tool call を再実行し、保存結果が増えない。
            await prompt._generate_with_refusal_fallback(job, prompt.assets.load("canvas", purpose="canvas_plan"), provider, None, worker)
            assert len(calls) == 4
            assert len(materials._components) == len(materials._component_revisions) == 1
            again = await client.get("/api/v1/variation-components/catalog")
            assert again.json() == rows
            # 作成者の現在の membership が viewer に変われば worker 権限でも作れない。
            async with sessions() as session:
                await session.execute(update(ProjectMembership).where(ProjectMembership.principal_id == PRINCIPAL_A).values(role="viewer"))
                await session.commit()
            with pytest.raises(ScopeViolation):
                await executor(worker, job_id, 1, ARGS)
            assert len(materials._components) == len(materials._component_revisions) == 1
