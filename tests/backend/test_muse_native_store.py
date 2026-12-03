import asyncio
import json
import socket
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from generation_studio.llm import PromptAssetLoader, StaleJobLease, ProviderUnavailable
from generation_studio.models import PromptGenerationJobRecord
from generation_studio.muse_native_store import NativeJobStore
from generation_studio.muse_native_provider import MuseNativeProvider
from generation_studio.domain import MembershipRole, ScopeContext
from apps.api import material_authoring_tools
from tests.llm_contract.test_postgres_prompt_sql_order import (prompt_order_db, JOB_ID, WORKSPACE_ID, PROJECT_ID, PRINCIPAL_ID)
from tests.backend.test_muse_native_provider import Client, AUTH, request


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access is forbidden in synthetic tests")
    monkeypatch.setattr(asyncio, "open_connection", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def binding(factory, token=5):
    return NativeJobStore(factory, job_id=JOB_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID,
                          principal_id=PRINCIPAL_ID, lease_owner="wrk_synthetic_0001", fencing_token=token)


async def activate(factory):
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        row.status, row.lease_owner, row.fencing_token = "running", "wrk_synthetic_0001", 5
        row.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        await session.commit()


@pytest.mark.asyncio
async def test_persisted_session_and_turn_are_fenced(prompt_order_db):
    factory, _ = prompt_order_db
    await activate(factory)
    store = binding(factory)
    assert await store.claim_session()
    assert not await binding(factory).claim_session()
    await store.finish_session("synthetic-session")
    assert await binding(factory).get_session() == {"state": "ready", "session_id": "synthetic-session"}
    assert await store.claim_turn("op", "synthetic-session", 2, "a" * 64)
    assert not await binding(factory).claim_turn("op", "synthetic-session", 2, "a" * 64)
    assert (await binding(factory).get_turn("op"))["baseline"] == 2
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        row.fencing_token = 6
        await session.commit()
    with pytest.raises(StaleJobLease): await store.claim_tool("op", "call", "b" * 64)


@pytest.mark.asyncio
async def test_uncertain_session_creation_is_never_repeated(prompt_order_db):
    factory, _ = prompt_order_db
    await activate(factory)
    class Failed(Client):
        starts = 0
        async def start_session(self, auth, *, title):
            self.starts += 1
            raise TimeoutError("synthetic")
    client = Failed([])
    async def invoke():
        provider = MuseNativeProvider(client, lambda: AUTH, binding(factory), scope=JOB_ID, poll_seconds=0)
        await provider.generate_with_canvas_tools(request(), PromptAssetLoader().load("canvas", purpose="canvas_plan"), None, lambda *_: {})
    with pytest.raises(TimeoutError): await invoke()
    with pytest.raises(ProviderUnavailable, match="session creation uncertain"): await invoke()
    assert client.starts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_after_creation", [True, False])
async def test_material_replay_and_next_call_keep_original_ordinals(prompt_order_db, monkeypatch, interrupt_after_creation):
    factory, _ = prompt_order_db
    await activate(factory)
    class Native(Client):
        async def start_session(self, auth, *, title): return "synthetic-session"
    def material(cid, label):
        args = {"namespace_path": "synthetic/" + label, "component_kind": "fragment", "role_id": None,
                "label": label, "template_source": "synthetic content", "default_category": "style"}
        return {"tool_calls": [{"id": cid, "type": "function", "function": {"name": "create_material", "arguments": json.dumps(args)}}]}
    client = Native([material("a", "first"), material("b", "second"), {"summary": "done", "updates": []}])
    scoped = ScopeContext(principal_id=PRINCIPAL_ID, session_id="ses_synthetic_0001", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.OWNER)
    async def resolve(*args, **kwargs): return scoped
    monkeypatch.setattr(material_authoring_tools, "resolve_prompt_job_requester_scope", resolve)
    class MaterialStore:
        def __init__(self): self.rows, self.attempts = {}, []
        async def create_component(self, scope, payload, *, idempotency_key):
            assert scope == scoped
            self.attempts.append(idempotency_key)
            if idempotency_key not in self.rows:
                n = len(self.rows) + 1
                self.rows[idempotency_key] = {"component_id": f"vpc_synthetic{n:04d}", "latest_revision_id": f"vpcr_synthetic{n:04d}", "status": "active"}
            return self.rows[idempotency_key]
    materials = MaterialStore()
    ordinals = []
    async def dispatch(name, arguments, *, ordinal_override):
        assert name == "create_material"
        ordinals.append(ordinal_override)
        return await material_authoring_tools.dispatch_material_create(materials, scoped, factory, JOB_ID, ordinal_override, arguments)
    dispatch.supports_explicit_ordinal = True
    class InterruptAfterMaterial(NativeJobStore):
        interrupted = False
        async def finish_tool(self, op, cid, result):
            if interrupt_after_creation and not self.interrupted:
                self.interrupted = True
                raise RuntimeError("synthetic interruption after material creation")
            await super().finish_tool(op, cid, result)
        async def get_tool(self, op, cid):
            if not interrupt_after_creation and cid == "b" and not self.interrupted:
                self.interrupted = True
                raise RuntimeError("synthetic interruption before second material")
            return await super().get_tool(op, cid)
    base = dict(job_id=JOB_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, principal_id=PRINCIPAL_ID, lease_owner="wrk_synthetic_0001", fencing_token=5)
    req0 = request()
    context = dict(req0.canvas_context, selected_node_ids=[])
    req = type(req0).model_validate({**req0.model_dump(), "canvas_selected_node_ids": (), "canvas_context": context, "canvas_tools_enabled": False, "canvas_tool_sources": (), "canvas_tagger_license_acknowledged": False, "canvas_material_tools_enabled": True})
    assets = PromptAssetLoader().load("canvas", purpose="canvas_plan")
    p = MuseNativeProvider(client, lambda: AUTH, InterruptAfterMaterial(factory, **base), scope=JOB_ID, poll_seconds=0)
    with pytest.raises(RuntimeError, match="interruption"): await p.generate_with_canvas_tools(req, assets, None, dispatch)
    resumed = MuseNativeProvider(client, lambda: AUTH, binding(factory), scope=JOB_ID, poll_seconds=0)
    output = await resumed.generate_with_canvas_tools(req, assets, None, dispatch)
    assert ordinals == ([0, 0, 1] if interrupt_after_creation else [0, 1])
    assert len(materials.rows) == 2
    if interrupt_after_creation:
        assert materials.attempts[0] == materials.attempts[1] != materials.attempts[2]
    assert len(output.material_receipts) == 2 and len(client.sends) == 3


@pytest.mark.asyncio
async def test_postgres_job_dispatch_supplies_server_ordinals(prompt_order_db):
    from generation_studio.llm import (MUSE_REMOTE_MODEL_ID, MUSE_REMOTE_PROVIDER_ID,
                                       PostgresPromptStore, PromptGenerationJob)
    factory, _ = prompt_order_db
    await activate(factory)
    class Native(Client):
        async def start_session(self, auth, *, title): return "synthetic-session"
    def tool(cid):
        args = {"namespace_path": "synthetic/" + cid, "component_kind": "fragment", "role_id": None,
                "label": cid, "template_source": "synthetic content", "default_category": "style"}
        return {"tool_calls": [{"id": cid, "type": "function", "function": {"name": "create_material", "arguments": json.dumps(args)}}]}
    client = Native([tool("a"), tool("b"), {"summary": "done", "updates": []}])
    req0 = request()
    req = type(req0).model_validate({**req0.model_dump(), "canvas_selected_node_ids": (),
        "canvas_context": dict(req0.canvas_context, selected_node_ids=[]), "canvas_tools_enabled": False,
        "canvas_tool_sources": (), "canvas_tagger_license_acknowledged": False, "canvas_material_tools_enabled": True})
    job = PromptGenerationJob.model_validate(dict(job_id=JOB_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID, request=req, provider_id=MUSE_REMOTE_PROVIDER_ID, model_id=MUSE_REMOTE_MODEL_ID,
        system_instruction_id="siv_synthetic", few_shot_set_id="fsv_synthetic", output_format_id="ofv_synthetic",
        request_digest="a" * 64, purpose="canvas_plan", status="running", lease_owner="wrk_synthetic_0001", fencing_token=5))
    scope = ScopeContext(principal_id=PRINCIPAL_ID, session_id="ses_synthetic_0001", workspace_id=WORKSPACE_ID,
                         project_id=PROJECT_ID, role=MembershipRole.WORKER)
    ordinals = []
    async def material_executor(worker_scope, job_id, ordinal, args):
        assert worker_scope == scope and job_id == JOB_ID
        ordinals.append(ordinal)
        return {"component_id": f"vpc_synthetic{ordinal:04d}", "revision_id": f"vpcr_synthetic{ordinal:04d}",
                "state": "active", "label": args["label"]}
    store = PostgresPromptStore(factory)
    store.material_tool_executor = material_executor
    output, _, _ = await store._generate_with_refusal_fallback(job, PromptAssetLoader().load("canvas", purpose="canvas_plan"),
        MuseNativeProvider(client, lambda: AUTH, poll_seconds=0), None, scope)
    assert ordinals == [0, 1] and len(output.material_receipts) == 2




@pytest.mark.asyncio
async def test_preflight_proof_reuses_turn_and_fenced_identity(prompt_order_db):
    from generation_studio.muse_native_client import MuseNativeClient, NativeSendNotSent
    from tests.backend.test_muse_native_client import AUTH as CLIENT_AUTH
    factory, _ = prompt_order_db
    await activate(factory)
    store = binding(factory)
    await store.claim_session()
    await store.finish_session("session-1")
    events, sends = [], []
    class Gateway:
        def close(self): pass
        def call_json(self, method, *, body, timeout): return {"chat_events": events[-body["limit"]:]}
        def subscribe_json(self, method, *, body, overall_timeout):
            text = body["items"][0]["text"]
            sends.append(text)
            events.extend([{"seq": 1, "event_name": "message.user", "payload": {"display_text": text}},
                           {"seq": 2, "event_name": "message.assistant", "payload": {"display_text": "synthetic reply", "display_text_ready": True}}])
    calls = 0
    def gateway(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2: raise ValueError("synthetic preflight error")
        return Gateway()
    client = MuseNativeClient(gateway_factory=gateway)
    p = MuseNativeProvider(client, lambda: CLIENT_AUTH, store, scope=JOB_ID, session_id="session-1", poll_seconds=0)
    with pytest.raises(NativeSendNotSent): await p._turn("same-op", "synthetic input", CLIENT_AUTH, None)
    record = await store.get_turn("same-op")
    assert record["state"] == "not_sent" and record["baseline"] == 0
    assert await p._turn("same-op", "synthetic input", CLIENT_AUTH, None) == "synthetic reply"
    assert len(sends) == 1
    assert (await store.get_turn("same-op"))["digest"] == record["digest"]


@pytest.mark.asyncio
async def test_session_definite_preflight_retry_and_uncertain_outcomes(prompt_order_db):
    from generation_studio.muse_native_client import MuseNativeClient, NativeSessionNotCreated, NativeSessionUncertain
    from tests.backend.test_muse_native_client import AUTH as CLIENT_AUTH
    factory, _ = prompt_order_db
    await activate(factory)
    starts, factories = [], []
    class Gateway:
        def close(self): pass
        def call_json(self, method, *, body, timeout):
            starts.append(method)
            return {"session_id": "session-1"}
    def gateway(**kwargs):
        factories.append(1)
        if len(factories) == 1: raise ValueError("synthetic preflight")
        return Gateway()
    class Adapter:
        def __init__(self, client): self.client = client
        async def start_session(self, auth, *, title): return await self.client.create_session(auth, title=title)
    client = Adapter(MuseNativeClient(gateway_factory=gateway))
    def provider_for(): return MuseNativeProvider(client, lambda: CLIENT_AUTH, binding(factory), scope=JOB_ID)
    with pytest.raises(NativeSessionNotCreated): await provider_for()._ensure_session(CLIENT_AUTH)
    assert (await binding(factory).get_session())["state"] == "not_created"
    p = provider_for()
    await p._ensure_session(CLIENT_AUTH)
    assert p.session_id == "session-1" and starts == ["session.start"]


@pytest.mark.asyncio
@pytest.mark.parametrize("close_loss", [False, True])
async def test_session_after_start_never_recreates(prompt_order_db, close_loss):
    from generation_studio.muse_native_client import MuseNativeClient, NativeSessionUncertain
    from tests.backend.test_muse_native_client import AUTH as CLIENT_AUTH
    factory, _ = prompt_order_db
    await activate(factory)
    starts = []
    class Gateway:
        def __init__(self, **kwargs): pass
        def call_json(self, method, *, body, timeout):
            starts.append(method)
            if not close_loss: raise ValueError("synthetic post-write")
            return {"session_id": "session-1"}
        def close(self):
            if close_loss: raise ValueError("synthetic close")
    class Adapter:
        def __init__(self): self.client = MuseNativeClient(gateway_factory=Gateway)
        async def start_session(self, auth, *, title): return await self.client.create_session(auth, title=title)
    client = Adapter()
    def p(): return MuseNativeProvider(client, lambda: CLIENT_AUTH, binding(factory), scope=JOB_ID)
    with pytest.raises(NativeSessionUncertain): await p()._ensure_session(CLIENT_AUTH)
    with pytest.raises(ProviderUnavailable, match="uncertain"): await p()._ensure_session(CLIENT_AUTH)
    assert starts == ["session.start"]


@pytest.mark.asyncio
async def test_stale_fence_cannot_mark_preflight_proof(prompt_order_db):
    factory, _ = prompt_order_db
    await activate(factory)
    store = binding(factory)
    await store.claim_session()
    async with factory() as db:
        row = await db.get(PromptGenerationJobRecord, JOB_ID)
        row.fencing_token = 6
        await db.commit()
    with pytest.raises(StaleJobLease): await store.mark_session_not_created()
    assert (await binding(factory, 6).get_session())["state"] == "creating"
    fresh = binding(factory, 6)
    await fresh.finish_session("session-1")
    await fresh.claim_turn("same-op", "session-1", 0, "a" * 64)
    with pytest.raises(StaleJobLease): await store.mark_turn_not_sent("same-op", "session-1", 0, "a" * 64)
    assert (await fresh.get_turn("same-op"))["state"] == "in_flight"

@pytest.mark.asyncio
async def test_post_write_send_error_only_polls_on_retry(prompt_order_db):
    from generation_studio.muse_native_client import MuseNativeClient
    from tests.backend.test_muse_native_client import AUTH as CLIENT_AUTH
    factory, _ = prompt_order_db
    await activate(factory)
    store = binding(factory)
    await store.claim_session()
    await store.finish_session("session-1")
    writes = []
    class Gateway:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def call_json(self, method, *, body, timeout): return {"chat_events": []}
        def subscribe_json(self, method, *, body, overall_timeout):
            writes.append(method)
            raise ValueError("synthetic post-write")
    client = MuseNativeClient(gateway_factory=Gateway)
    def p(): return MuseNativeProvider(client, lambda: CLIENT_AUTH, binding(factory), scope=JOB_ID, session_id="session-1", max_polls=1, poll_seconds=0)
    for _ in range(2):
        with pytest.raises(ProviderUnavailable, match="pending"): await p()._turn("same-op", "synthetic input", CLIENT_AUTH, None)
    assert writes == ["chat.stream"]
    assert (await store.get_turn("same-op"))["state"] == "in_flight"


@pytest.mark.asyncio
async def test_not_sent_retry_rejects_changed_digest_and_preserves_baseline(prompt_order_db):
    factory, _ = prompt_order_db
    await activate(factory)
    store = binding(factory)
    await store.claim_session()
    await store.finish_session("session-1")
    await store.claim_turn("same-op", "session-1", 12, "a" * 64)
    await store.mark_turn_not_sent("same-op", "session-1", 12, "a" * 64)
    with pytest.raises(ProviderUnavailable, match="correlation"):
        await store.claim_turn("same-op", "session-1", 13, "b" * 64)
    assert (await store.get_turn("same-op"))["state"] == "not_sent"

@pytest.mark.asyncio
async def test_cancelled_native_send_remains_uncertain_while_thread_finishes(prompt_order_db):
    import threading
    from generation_studio.muse_native_client import MuseNativeClient
    from tests.backend.test_muse_native_client import AUTH as CLIENT_AUTH
    factory, _ = prompt_order_db
    await activate(factory)
    store = binding(factory)
    await store.claim_session()
    await store.finish_session("session-1")
    entered, release = threading.Event(), threading.Event()
    writes = []
    class Gateway:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def call_json(self, method, *, body, timeout): return {"chat_events": []}
        def subscribe_json(self, method, *, body, overall_timeout):
            writes.append(method)
            entered.set()
            release.wait(3)
    client = MuseNativeClient(gateway_factory=Gateway)
    def p(): return MuseNativeProvider(client, lambda: CLIENT_AUTH, binding(factory), scope=JOB_ID, session_id="session-1", max_polls=1, poll_seconds=0)
    task = asyncio.create_task(p()._turn("same-op", "synthetic input", CLIENT_AUTH, None))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        with pytest.raises(ProviderUnavailable, match="pending"):
            await p()._turn("same-op", "synthetic input", CLIENT_AUTH, None)
        assert writes == ["chat.stream"] and (await store.get_turn("same-op"))["state"] == "in_flight"
    finally:
        release.set()
