from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from generation_studio.llm import (CanvasAgentToolSource, LocalOpenAIProviderRouter, PromptAssetLoader,
    PromptRequest, ProviderRegistry, ProviderUnavailable, local_llm_capability_rows)
from generation_studio.shared_local_config import SharedLocalConfig, SharedLocalProfile
from generation_studio.shared_local_runtime import SharedRuntimeLease


class FakeClient:
    def __init__(self):
        self.events = []
        self.count = 0
        self.closed = False

    async def acquire(self, profile_id, *, timeout_seconds, request_id=None):
        self.count += 1
        ticket = str(self.count)
        self.events.append(('acquire', ticket))
        return SharedRuntimeLease(ticket, 'broker', profile_id, f'http://127.0.0.1:{8200+self.count}/v1', f'served-{ticket}', 'strata')

    async def release(self, lease):
        self.events.append(('release', lease.ticket_id))

    async def close(self):
        self.closed = True
        self.events.append(('close',))


def config():
    return SharedLocalConfig(True, 'http://127.0.0.1:47641', (SharedLocalProfile('example'),))


def request(**kwargs):
    return PromptRequest(provider_id='local_openai', model_id='shared:example', media='image', purpose='image_prompt', request='test', idempotency_key='shared-test-001', **kwargs)


def response():
    return {'choices': [{'message': {'content': json.dumps({'positive': 'ok', 'negative': '', 'notes': [], 'suggestions': []})}}]}


def router(client, transport):
    return LocalOpenAIProviderRouter(shared_config=config(), shared_client=client, transport=transport)


def test_catalog_matches_api_projection_and_default_unchanged():
    default = LocalOpenAIProviderRouter()
    worker = router(FakeClient(), None)
    api = LocalOpenAIProviderRouter(shared_config=config())
    rows = local_llm_capability_rows(None, config())
    assert [r.model_id for r in worker.capabilities()] == [r.model_id for r in api.capabilities()] == [r.model_id for r in rows]
    assert [r.model_id for r in default.capabilities()] == [r.model_id for r in worker.capabilities() if not r.model_id.startswith('shared:')]
    assert default._providers[default.capability.model_id].endpoint == 'http://127.0.0.1:8091/v1/chat/completions'
    reg = ProviderRegistry(local_openai=api)
    row = next(r for r in reg.capabilities() if r.model_id == 'shared:example')
    assert reg.resolve_public_model_id('local_openai', row.public_model_id) == row.model_id
    assert row.provenance['available'] == 'unknown'


@pytest.mark.asyncio
async def test_parallel_endpoint_model_and_release():
    client = FakeClient()
    arrived = asyncio.Event()
    calls = []
    async def transport(url, payload, **kwargs):
        calls.append((url, payload['model']))
        if len(calls) == 2: arrived.set()
        await arrived.wait()
        return 200, response()
    r = router(client, transport)
    assets = PromptAssetLoader().load('image', purpose='image_prompt')
    outputs = await asyncio.gather(r.generate(request(), assets), r.generate(request(), assets))
    assert all(o.positive == 'ok' for o in outputs)
    assert set(calls) == {('http://127.0.0.1:8201/v1/chat/completions', 'served-1'), ('http://127.0.0.1:8202/v1/chat/completions', 'served-2')}
    assert set(e for e in client.events if e[0] == 'release') == {('release', '1'), ('release', '2')}
    await r.close()
    assert client.closed


@pytest.mark.asyncio
async def test_tool_release_and_reacquire():
    client = FakeClient()
    calls = []
    async def transport(url, payload, **kwargs):
        calls.append((url, payload['model']))
        if len(calls) == 1:
            return 200, {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'tool_calls': [{'id': 'call1', 'type': 'function', 'function': {'name': 'caption_reference_image', 'arguments': '{"source_ordinal":1}'}}]}}]}
        return 200, {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({'summary': 'done', 'updates': [{'instruction': 'keep'}]})}}]}
    async def tool(name, args):
        assert client.events == [('acquire', '1'), ('release', '1')]
        client.events.append(('tool',))
        return {'status': 'ok', 'caption': 'synthetic'}
    r = router(client, transport)
    req = PromptRequest(provider_id='local_openai', model_id='shared:example', media='canvas', purpose='canvas_plan', request='Caption this image and preserve its hair.', idempotency_key='shared-tool-001', canvas_selected_node_ids=('cvn_local_tool_selected',), canvas_tools_enabled=True, canvas_tool_sources=(CanvasAgentToolSource(source_type='asset', source_id='ast_local_tool_source', checksum='a'*64),))
    await r.generate_with_canvas_tools(req, PromptAssetLoader().load('canvas', purpose='canvas_plan'), None, tool)
    assert client.events == [('acquire', '1'), ('release', '1'), ('tool',), ('acquire', '2'), ('release', '2')]
    assert [x[1] for x in calls] == ['served-1', 'served-2']


@pytest.mark.asyncio
async def test_cancel_and_unknown_do_not_retry():
    client = FakeClient()
    calls = []
    started, finish = asyncio.Event(), asyncio.Event()
    async def transport(url, payload, **kwargs):
        calls.append(url)
        started.set()
        await finish.wait()
        return 200, response()
    r = router(client, transport)
    task = asyncio.create_task(r.generate(request(), PromptAssetLoader().load('image', purpose='image_prompt')))
    await started.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert ('release', '1') not in client.events
    finish.set()
    with pytest.raises(asyncio.CancelledError): await task
    assert len(calls) == 1
    assert client.events == [('acquire', '1'), ('release', '1')]
    async def failed(url, payload, **kwargs):
        calls.append(url)
        raise TimeoutError()
    r._providers['shared:example'].transport = failed
    with pytest.raises(ProviderUnavailable): await r.generate(request(), PromptAssetLoader().load('image', purpose='image_prompt'))
    assert len(calls) == 2
    assert client.events[-1] == ('release', '2')


@pytest.mark.asyncio
async def test_sdk_has_single_attempt(monkeypatch):
    import packages.openai_compatible as sdk
    seen = []
    class Client:
        def __init__(self, config): seen.append(config)
        async def chat_completions(self, **kwargs): return SimpleNamespace(body=response(), content=None)
    monkeypatch.setattr(sdk, 'OpenAICompatibleClient', Client)
    r = router(FakeClient(), None)
    await r.generate(request(), PromptAssetLoader().load('image', purpose='image_prompt'))
    assert seen[0].max_attempts == 1
    assert seen[0].base_url == 'http://127.0.0.1:8201/v1/chat/completions'


@pytest.mark.asyncio
async def test_initial_acquisition_has_separate_bounded_inference_budget():
    class SlowStart(FakeClient):
        async def acquire(self, profile_id, *, timeout_seconds, request_id=None):
            assert timeout_seconds == 600.0
            await asyncio.sleep(0.15)
            return await super().acquire(profile_id, timeout_seconds=timeout_seconds, request_id=request_id)

    seen = []
    async def transport(url, payload, **kwargs):
        seen.append(kwargs['timeout'])
        return 200, response()

    client = SlowStart()
    result = await router(client, transport).generate(
        request(timeout_ms=100), PromptAssetLoader().load('image', purpose='image_prompt')
    )
    assert result.positive == 'ok'
    assert len(seen) == 1 and 0 < seen[0] <= 0.1
    assert client.events == [('acquire', '1'), ('release', '1')]


@pytest.mark.asyncio
async def test_cancel_during_initial_acquisition_does_not_send():
    entered = asyncio.Event()
    class Waiting(FakeClient):
        async def acquire(self, *args, **kwargs):
            entered.set()
            await asyncio.Future()

    calls = []
    async def transport(*args, **kwargs):
        calls.append(True)
        return 200, response()

    cancel = asyncio.Event()
    task = asyncio.create_task(router(Waiting(), transport).generate(
        request(), PromptAssetLoader().load('image', purpose='image_prompt'), cancel
    ))
    await entered.wait()
    cancel.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == []


@pytest.mark.asyncio
async def test_close_waits_for_active_request():
    client = FakeClient()
    started, finish = asyncio.Event(), asyncio.Event()
    async def transport(url, payload, **kwargs):
        started.set()
        await finish.wait()
        return 200, response()
    r = router(client, transport)
    task = asyncio.create_task(r.generate(request(), PromptAssetLoader().load('image', purpose='image_prompt')))
    await started.wait()
    close = asyncio.create_task(r.close())
    await asyncio.sleep(0)
    assert not client.closed and ('release', '1') not in client.events
    finish.set()
    await task
    await close
    assert client.events[-2:] == [('release', '1'), ('close',)]

def test_api_factory_exposes_registered_shared_model(monkeypatch):
    from fastapi.testclient import TestClient
    from apps.api.main import create_app, _assistant_internal_provider
    from generation_studio.domain import ScopeContext, MembershipRole
    monkeypatch.setenv('GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED', 'true')
    monkeypatch.setenv('GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID', 'example')
    scope = ScopeContext(principal_id='prn_sharedtest01', session_id='ses_sharedtest01', workspace_id='wsp_sharedtest01', project_id='prj_sharedtest01', role=MembershipRole.OWNER)
    app = create_app(scope=scope)
    registry = app.state.studio.llm_store.providers
    row = next(r for r in registry.capabilities() if r.model_id == 'shared:example')
    assert _assistant_internal_provider('llp_local_openai', row.public_model_id, registry) == ('local_openai', 'shared:example')
    with TestClient(app) as client:
        data = client.get('/api/v1/assistant/capabilities')
        assert data.status_code == 200
        models = next(p['models'] for p in data.json()['providers'] if p['provider_id'] == 'llp_local_openai')
        model = next(m for m in models if m['model_id'] == row.public_model_id)
        assert model['runtime'] == 'shared'
        assert model['reason'] == 'shared_runtime_not_checked'
        assert model['max_context_tokens'] is None


@pytest.mark.asyncio
async def test_worker_main_closes_router_on_error():
    from apps.worker.main import main
    events = []
    class Router:
        async def close(self): events.append('close')
    class Worker:
        _shared_local_router = Router()
        async def run_once(self): raise RuntimeError('synthetic')
    with pytest.raises(RuntimeError, match='synthetic'):
        await main(Worker(), once=True)
    assert events == ['close']

@pytest.mark.asyncio
async def test_real_sdk_http_error_is_not_retried(monkeypatch):
    import httpx
    import packages.openai_compatible as sdk
    real_client = sdk.OpenAICompatibleClient
    attempts = []
    def respond(request):
        attempts.append((str(request.url), json.loads(request.content)['model']))
        return httpx.Response(503, json={'error': {'message': 'synthetic unavailable'}})
    monkeypatch.setattr(sdk, 'OpenAICompatibleClient', lambda cfg: real_client(cfg, transport=httpx.MockTransport(respond)))
    client = FakeClient()
    with pytest.raises(ProviderUnavailable):
        await router(client, None).generate(request(), PromptAssetLoader().load('image', purpose='image_prompt'))
    assert attempts == [('http://127.0.0.1:8201/v1/chat/completions', 'served-1')]
    assert client.events == [('acquire', '1'), ('release', '1')]


@pytest.mark.asyncio
async def test_cancel_event_waits_for_transport_drain():
    client = FakeClient()
    entered, finish, cancel = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def transport(url, payload, **kwargs):
        entered.set()
        await finish.wait()
        return 200, response()
    r = router(client, transport)
    task = asyncio.create_task(r.generate(request(), PromptAssetLoader().load('image', purpose='image_prompt'), cancel))
    await entered.wait()
    cancel.set()
    await asyncio.sleep(0)
    assert ('release', '1') not in client.events
    finish.set()
    with pytest.raises(asyncio.CancelledError): await task
    assert client.events == [('acquire', '1'), ('release', '1')]


@pytest.mark.asyncio
async def test_missing_service_affects_only_shared_route():
    class Missing(FakeClient):
        async def acquire(self, *args, **kwargs): raise OSError('synthetic offline')
    r = router(Missing(), None)
    with pytest.raises(ProviderUnavailable, match='shared local runtime is unavailable'):
        await r.generate(request(), PromptAssetLoader().load('image', purpose='image_prompt'))
    assert r.capability.model_id != 'shared:example'

@pytest.mark.asyncio
async def test_shared_refusal_is_terminal(monkeypatch):
    from generation_studio.llm import InMemoryPromptStore, ProviderRefused
    calls = []
    class Provider:
        async def generate(self, *args):
            calls.append('shared')
            raise ProviderRefused('synthetic refusal', diagnostic_kind='content_filter')
    class Registry:
        def capabilities(self):
            calls.append('fallback')
            return []
    req = request()
    job = SimpleNamespace(request=req, provider_id='local_openai', model_id='shared:example', purpose='image_prompt')
    monkeypatch.setenv('GENERATION_STUDIO_LLM_REFUSAL_FALLBACK', '1')
    with pytest.raises(ProviderRefused):
        await InMemoryPromptStore._generate_with_refusal_fallback(SimpleNamespace(providers=Registry()), job, PromptAssetLoader().load('image', purpose='image_prompt'), Provider(), None, None)
    assert calls == ['shared']


def test_import_with_foreign_repositories_invisible():
    import os
    import subprocess
    import sys
    code = """import sys
class BlockForeign:
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'aoitalk', 'aoi_talk', 'strata', 'muse'}: raise ImportError('foreign import')
sys.meta_path.insert(0, BlockForeign())
from generation_studio.llm import LocalOpenAIProviderRouter
from generation_studio.shared_local_config import SharedLocalConfig
from generation_studio.shared_local_runtime import SharedLocalRuntimeClient
assert LocalOpenAIProviderRouter(shared_config=SharedLocalConfig()).capability
"""
    result = subprocess.run([sys.executable, '-c', code], env=dict(os.environ), capture_output=True, text=True, timeout=20, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    assert result.returncode == 0, result.stderr

@pytest.mark.asyncio
async def test_cancel_during_tool_does_not_reacquire_or_repeat():
    client = FakeClient()
    started = asyncio.Event()
    chats, tools = [], []
    async def transport(url, payload, **kwargs):
        chats.append(url)
        return 200, {'choices': [{'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'tool_calls': [{'id': 'call1', 'type': 'function', 'function': {'name': 'caption_reference_image', 'arguments': '{"source_ordinal":1}'}}]}}]}
    async def tool(name, args):
        tools.append(name)
        started.set()
        await asyncio.Future()
    req = PromptRequest(provider_id='local_openai', model_id='shared:example', media='canvas', purpose='canvas_plan', request='Caption this image and preserve its hair.', idempotency_key='shared-tool-cancel-001', canvas_selected_node_ids=('cvn_local_tool_selected',), canvas_tools_enabled=True, canvas_tool_sources=(CanvasAgentToolSource(source_type='asset', source_id='ast_local_tool_source', checksum='a'*64),))
    task = asyncio.create_task(router(client, transport).generate_with_canvas_tools(req, PromptAssetLoader().load('canvas', purpose='canvas_plan'), None, tool))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert len(chats) == len(tools) == 1
    assert client.events == [('acquire', '1'), ('release', '1')]
