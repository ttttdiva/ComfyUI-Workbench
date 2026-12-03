"""73 native Muse factory の合成接続検証。"""
import json
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import PostgresPromptStore, ProviderRegistry
from generation_studio.models import PromptGenerationJobRecord
from generation_studio.muse_native_client import MuseNativeClient
from generation_studio.muse_native_factory import create_native_muse_provider
from generation_studio.security import AuthContext
from tests.auth_contract.test_consumer_api_worker_chain import (
    chain_db, _MockPromptAssets, PRINCIPAL_A, SESSION_A, WORKSPACE_ID, PROJECT_ID,
)
from tests.backend.test_canvas_material_api_acceptance import guarded_environment


class Gateway:
    sessions = []
    events = {}
    def __init__(self, **kwargs):
        pass
    def close(self):
        pass
    def call_json(self, method, *, body, timeout):
        if method == 'session.start':
            sid = f'synthetic-{len(self.sessions) + 1}'
            self.sessions.append(sid)
            self.events[sid] = []
            return {'session_id': sid}
        return {'chat_events': self.events[body['session_id']][-body['limit']:]}
    def subscribe_json(self, method, *, body, overall_timeout):
        events = self.events[body['session_id']]
        text = body['items'][0]['text']
        events.extend([
            {'seq': 1, 'event_name': 'message.user', 'payload': {'display_text': text}},
            {'seq': 2, 'event_name': 'message.assistant', 'payload': {'display_text_ready': True,
             'display_text': json.dumps({'positive': 'synthetic scene', 'negative': '', 'notes': [], 'suggestions': []})}},
        ])


def test_missing_config_is_native_and_unavailable(guarded_environment):
    provider = create_native_muse_provider(environ={}, repo_root=Path.cwd())
    assert provider.native_muse and not provider.is_available()
    assert provider.capability.provenance['connection'] == 'native'


@pytest.mark.asyncio
async def test_api_prompt_job_native_sdk_and_session_isolation(chain_db, guarded_environment, tmp_path):
    Gateway.sessions, Gateway.events = [], {}
    cookie = tmp_path / 'synthetic-cookie'
    cookie.write_text('synthetic=fixture', encoding='utf-8')
    env = {'GENERATION_STUDIO_MUSE_NATIVE_COOKIE_FILE': str(cookie),
           'GENERATION_STUDIO_MUSE_NATIVE_NODE_ID': '0123456789abcdef'}
    native = create_native_muse_provider(environ=env, repo_root=Path.cwd(), client=MuseNativeClient(gateway_factory=Gateway))
    assert native.is_available()
    lock = asyncio.Lock()
    @asynccontextmanager
    async def sessions():
        async with lock:
            async with chain_db() as session:
                yield session
    registry = ProviderRegistry(muse_remote=native, include_fake=True)
    prompt = PostgresPromptStore(sessions, providers=registry, assets=_MockPromptAssets())
    scope = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID,
                         project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    class Resolver:
        async def resolve(self, authorization):
            return AuthContext(scope.principal_id, scope.session_id, datetime.now(timezone.utc) + timedelta(hours=1), scope)
    class Unavailable:
        def is_available(self): return False
    app = create_app(auth_resolver=Resolver(), session_factory=sessions, llm_store=prompt,
                     muse_remote=native, grok_bot=Unavailable(), provider_env_path=Path('synthetic-no-env'), browser_status={})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test', headers={'Authorization': 'Bearer synthetic'}) as client:
        for index in range(2):
            response = await client.post('/api/v1/prompt-generation-jobs', json={
                'workspace_id': WORKSPACE_ID, 'project_id': PROJECT_ID, 'provider_id': 'muse_remote',
                'model_id': 'muse_remote_default', 'media': 'image', 'purpose': 'image_prompt',
                'intent': 'synthetic scenery', 'consent': {'approved': True, 'external_egress': True},
                'idempotency_key': f'synthetic-native-{index:04d}'})
            assert response.status_code == 202, response.text
            job_id = response.json()['prompt_generation_job_id']
            result = await prompt.process_job(scope.model_copy(update={'role': MembershipRole.WORKER}), job_id, worker_id='wrk_synthetic_native')
            assert result.status == 'succeeded', (result, Gateway.sessions, Gateway.events)
            async with chain_db() as db:
                row = (await db.execute(select(PromptGenerationJobRecord).where(PromptGenerationJobRecord.id == job_id))).scalar_one()
                assert row.session_id == SESSION_A
        assert Gateway.sessions == ['synthetic-1', 'synthetic-2']
        assert all('synthetic scenery' in events[0]['payload']['display_text'] for events in Gateway.events.values())



@pytest.mark.asyncio
async def test_default_api_capability_is_native_unavailable(guarded_environment):
    scope = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID,
                         project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    app = create_app(scope=scope, provider_env_path=Path('synthetic-no-env'), browser_status={})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.get('/api/v1/assistant/capabilities')
    assert response.status_code == 200
    muse = next(p for p in response.json()['providers'] if p['provider_id'] == 'llp_muse_remote')
    assert muse['status'] == 'unavailable' and not muse['configured'] and not muse['available']
    assert 'cookie' not in json.dumps(muse).lower()

@pytest.mark.asyncio
async def test_native_canvas_material_recovery_and_catalog(chain_db, guarded_environment, tmp_path, monkeypatch):
    """通常の Canvas job を中断後に再開し、素材の冪等性を検証する。"""
    import builtins
    import io
    import os
    import socket
    from apps.api.material_authoring_tools import dispatch_material_create
    from generation_studio.assistant_editing import InMemoryAssistantStore
    from generation_studio.canvas import InMemoryCanvasStore
    from generation_studio.muse_native_store import NativeJobStore
    from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
    from tests.backend.test_canvas_material_api_acceptance import CanvasAssets

    for module, name in ((builtins, 'open'), (io, 'open'), (os, 'open')):
        original = getattr(module, name)
        def checked(path, *args, _original=original, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                normalized = os.fsdecode(path).replace('\\', '/').lower()
                assert not any(part in normalized for part in ('/41_aoitalk/', '/80_', '/86_'))
            return _original(path, *args, **kwargs)
        monkeypatch.setattr(module, name, checked)
    def no_network(*args, **kwargs):
        raise AssertionError('synthetic test forbids network')
    monkeypatch.setattr(socket, 'create_connection', no_network)
    monkeypatch.setattr(asyncio, 'open_connection', no_network)

    cookie = tmp_path / 'synthetic-cookie'
    cookie.write_text('synthetic=fixture', encoding='utf-8')
    env = {'GENERATION_STUDIO_MUSE_NATIVE_COOKIE_FILE': str(cookie),
           'GENERATION_STUDIO_MUSE_NATIVE_NODE_ID': '0123456789abcdef'}
    arguments = [
        {'namespace_path': 'fixture/native_azure', 'component_kind': 'selectable',
         'role_id': 'background', 'label': 'Synthetic azure',
         'template_source': 'public synthetic azure triangles', 'default_category': 'background'},
        {'namespace_path': 'fixture/native_amber', 'component_kind': 'selectable',
         'role_id': 'background', 'label': 'Synthetic amber',
         'template_source': 'public synthetic amber circles', 'default_category': 'background'},
    ]
    def tool(index):
        return {'tool_calls': [{'id': f'synthetic_call_{index}', 'type': 'function',
            'function': {'name': 'create_material', 'arguments': json.dumps(arguments[index])}}]}
    class MaterialGateway:
        events = []
        sends = []
        def __init__(self, **kwargs): pass
        def close(self): pass
        def call_json(self, method, *, body, timeout):
            if method == 'session.start':
                return {'session_id': 'synthetic-material-session'}
            assert method == 'chat.history' and body['session_id'] == 'synthetic-material-session'
            return {'chat_events': self.events[-body['limit']:]}
        def subscribe_json(self, method, *, body, overall_timeout):
            assert method == 'chat.stream' and body['session_id'] == 'synthetic-material-session'
            text = body['items'][0]['text']
            index = len(self.sends)
            self.sends.append(text)
            reply = tool(index) if index < 2 else {'summary': 'Synthetic materials created', 'updates': []}
            seq = len(self.events)
            self.events.extend([
                {'seq': seq + 1, 'event_name': 'message.user', 'payload': {'display_text': text}},
                {'seq': seq + 2, 'event_name': 'message.assistant',
                 'payload': {'display_text_ready': True, 'display_text': json.dumps(reply)}},
            ])

    native = create_native_muse_provider(environ=env, repo_root=Path.cwd(),
                                          client=MuseNativeClient(gateway_factory=MaterialGateway))
    assert native.is_available()
    lock = asyncio.Lock()
    @asynccontextmanager
    async def sessions():
        async with lock:
            async with chain_db() as session:
                yield session
    scope = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID,
                         project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    worker = scope.model_copy(update={'role': MembershipRole.WORKER})
    class Resolver:
        async def resolve(self, authorization):
            assert authorization == 'Bearer synthetic-test'
            return AuthContext(scope.principal_id, scope.session_id, datetime.now(timezone.utc) + timedelta(hours=1), scope)
    class Unavailable:
        def is_available(self): return False
    materials = InMemoryPromptProgramStore()
    prompt = PostgresPromptStore(sessions, providers=ProviderRegistry(muse_remote=native, include_fake=True),
                                 assets=CanvasAssets())
    ordinals = []
    async def executor(worker_scope, job_id, ordinal, args):
        ordinals.append(ordinal)
        return await dispatch_material_create(materials, worker_scope, sessions, job_id, ordinal, args)
    prompt.material_tool_executor = executor
    app = create_app(auth_resolver=Resolver(), session_factory=sessions, llm_store=prompt,
                     canvas_store=InMemoryCanvasStore(), assistant_store=InMemoryAssistantStore(),
                     variation_program_store=materials, muse_remote=native, grok_bot=Unavailable(),
                     provider_env_path=Path('synthetic-no-env'), browser_status={})
    original_finish = NativeJobStore.finish_tool
    interrupted = False
    async def interrupt_once(self, operation_id, call_id, result):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise RuntimeError('synthetic interruption after material creation')
        return await original_finish(self, operation_id, call_id, result)
    monkeypatch.setattr(NativeJobStore, 'finish_tool', interrupt_once)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                 headers={'Authorization': 'Bearer synthetic-test'}) as client:
        created = await client.post('/api/v1/canvases', json={'title': 'Synthetic canvas'})
        assert created.status_code == 201, created.text
        canvas_id = created.json()['canvas_id']
        response = await client.post(f'/api/v1/canvases/{canvas_id}/agent/jobs', json={
            'instruction': 'Create two public synthetic background materials', 'selected_node_ids': [],
            'provider_id': 'muse_remote', 'model_id': 'muse_remote_default',
            'external_egress_approved': True, 'idempotency_key': 'synthetic-native-material-001'})
        assert response.status_code == 202, response.text
        job_id = response.json()['job_id']
        job = await prompt.claim_job(worker, worker_id='wrk_native_material', job_id=job_id)
        assert job and job.request.canvas_material_tools_enabled
        async with sessions() as session:
            row = await session.get(PromptGenerationJobRecord, job_id)
            assert row.session_id == SESSION_A and row.status == 'running'
        with pytest.raises(RuntimeError, match='synthetic interruption'):
            await prompt._generate_with_refusal_fallback(job, prompt.assets.load('canvas', purpose='canvas_plan'), native, None, worker)
        assert ordinals == [0] and len(materials._components) == len(materials._component_revisions) == 1
        result = await prompt.process_job(worker, job_id, worker_id='wrk_native_material')
        assert result.status == 'succeeded', (result.status, result.error_code, result.diagnostic)
        assert ordinals == [0, 0, 1]
        assert len(materials._components) == len(materials._component_revisions) == 2
        assert len(MaterialGateway.sends) == 3
        assert 'public synthetic background materials' in MaterialGateway.sends[0]
        receipts = prompt.drafts[result.draft_id].revisions[-1].output.material_receipts
        assert len(receipts) == 2
        catalog = await client.get('/api/v1/variation-components/catalog')
        assert catalog.status_code == 200, catalog.text
        rows = catalog.json()
        assert {row['label'] for row in rows} == {'Synthetic azure', 'Synthetic amber'}
        assert len(rows) == 2
        assert {(r.component_id, r.revision_id, r.label, r.state) for r in receipts} == {
            (r['component_id'], r['latest_revision_id'], r['label'], r['status']) for r in rows}
        assert all(set(row) == {'component_id', 'latest_revision_id', 'namespace_path', 'component_kind',
                                'role_id', 'status', 'label'} for row in rows)
