import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select

from apps.api.main import create_app
from generation_studio.assistant_editing import InMemoryAssistantStore
from generation_studio.canvas import InMemoryCanvasStore
from generation_studio.domain import MembershipRole
from generation_studio.llm import PostgresPromptStore, PromptAssetLoader, ProviderUnavailable
from generation_studio.models import LLMEventRecord, PromptGenerationJobRecord
from generation_studio.muse_native_provider import MuseNativeProvider
from generation_studio.security import AuthContext
from tests.backend.test_canvas_material_api_acceptance import guarded_environment, _isolate_image_tool_operator_profiles
from tests.backend.test_muse_history_recovery_core import prompt_order_db, seed, scope, CANVAS, JOB_ID
from tests.backend.test_muse_history_recovery_provider import RecoveryStore, add_reply
from tests.backend.test_muse_native_provider import AUTH, Client, FINAL, call
from tests.canvas_contract.test_canvas_durable_deadline import _worker


@pytest.mark.asyncio
async def test_recovery_route_claim_worker_history(prompt_order_db, guarded_environment, monkeypatch, tmp_path):
    factory, _ = prompt_order_db
    original, _ = await seed(factory)
    from generation_studio.llm import PromptRequest
    req = PromptRequest.model_validate(original)
    assets = PromptAssetLoader().load('canvas', purpose='canvas_plan')
    class CountingClient(Client):
        session_creations = 0
        async def start_session(self, *args, **kwargs):
            self.session_creations += 1
            raise AssertionError('session creation forbidden')
    client, setup_store = CountingClient([], uncertain=True), RecoveryStore()
    initial = MuseNativeProvider(client, lambda: AUTH, setup_store, session_id='synthetic-session',
                                 scope=JOB_ID, max_polls=2, poll_seconds=0)
    async def forbidden(*args, **kwargs):
        raise AssertionError('no initial tool execution')
    with pytest.raises(ProviderUnavailable):
        await initial.generate_with_canvas_tools(req, assets, None, forbidden)
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        row.muse_native_state = {'session': setup_store.session, 'turns': setup_store.turns, 'tools': {}}
        old_created = row.created_at
        assert old_created.replace(tzinfo=timezone.utc) + timedelta(seconds=30) < datetime.now(timezone.utc)
        await session.commit()
    store = PostgresPromptStore(factory)
    async def no_write(*args, **kwargs): pass
    monkeypatch.setattr(store, '_write', no_write)
    actor = scope()
    class Resolver:
        current = actor
        async def resolve(self, authorization):
            current = self.current
            return AuthContext(current.principal_id, current.session_id, datetime.now(timezone.utc) + timedelta(hours=1), current)
    resolver = Resolver()
    class Unavailable:
        def is_available(self): return False
    app = create_app(auth_resolver=resolver, session_factory=factory, llm_store=store,
                     canvas_store=InMemoryCanvasStore(), assistant_store=InMemoryAssistantStore(),
                     muse_remote=Unavailable(), grok_bot=Unavailable(),
                     provider_env_path=Path('synthetic-no-env'), browser_status={})
    path = f'/api/v1/canvases/{CANVAS}/agent/jobs/{JOB_ID}/history-recovery'
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test', headers={'Authorization': 'Bearer synthetic'}) as api:
        assert (await api.post(path, json={'expected_fence': 5, 'request_id': 'recovery1', 'prompt': 'forbidden'})).status_code == 422
        assert (await api.post(path, json={'expected_fence': 4, 'request_id': 'recovery1'})).status_code == 409
        resolver.current = scope(principal='prn_different_0001')
        assert (await api.post(path, json={'expected_fence': 5, 'request_id': 'recovery1'})).status_code in (403, 404)
        resolver.current = actor
        accepted = await api.post(path, json={'expected_fence': 5, 'request_id': 'recovery1'})
        assert accepted.status_code == 202, accepted.text
    add_reply(client, call(name='create_material', args={'name': 'synthetic'}))
    client.uncertain = False
    client.replies.append({'summary': FINAL['summary'], 'updates': []})
    executions = []
    class Executor:
        supports_explicit_ordinal = True
        async def __call__(self, name, arguments, *, ordinal_override):
            executions.append((name, ordinal_override))
            return {'label': 'synthetic material', 'component_id': 'vpc_synthetic1', 'revision_id': 'vpcr_synthetic1', 'state': 'draft'}
    executor = Executor()
    results = []
    errors = []
    async def process_inner(worker_scope, job_id, *, worker_id):
        claimed = await store.get_job(worker_scope, job_id)
        assert claimed.attempt == 1 and claimed.fencing_token == 7
        bound = MuseNativeProvider(client, lambda: AUTH, max_polls=2, poll_seconds=0).bind_for_job(factory, claimed)
        results.append(await bound.generate_with_canvas_tools(req, assets, None, executor))
        results.append(await bound.generate_with_canvas_tools(req, assets, None, executor))
        return claimed
    async def process(*args, **kwargs):
        try:
            return await process_inner(*args, **kwargs)
        except Exception as exc:
            errors.append(exc)
            raise
    monkeypatch.setattr(store, 'process_job', process)
    worker = _worker(store, actor, tmp_path, deadline=30)
    assert await worker.run_prompt_once() == JOB_ID
    assert not errors, repr(errors)
    assert results[0] == results[1] and results[0].structured_content['summary'] == FINAL['summary']
    assert executions == [('create_material', 0)]
    assert client.session_creations == 0
    assert len(client.sends) == 2 and set(json.loads(client.sends[1])) == {'tool_results', 'instruction'}
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        assert row.created_at == old_created and row.request_json == original
        assert row.muse_native_state['recovery']['state'] == 'running'
        events = (await session.scalars(select(LLMEventRecord).order_by(LLMEventRecord.sequence))).all()
        assert [e.event_type for e in events] == ['prompt_generation.failed', 'prompt_generation.history_recovery_requested']


