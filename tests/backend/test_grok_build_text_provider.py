import asyncio
import json
from pathlib import Path

import pytest
from tests.auth_contract.test_consumer_api_worker_chain import chain_db

try:
    from packages.generation_studio.grok_build_text_provider import GrokBuildTextProvider
    from packages.generation_studio.domain import MembershipRole, ScopeContext
    from packages.generation_studio.llm import (
        GROK_BUILD_CLI_MODEL_ID,
        GROK_BUILD_CLI_PROVIDER_ID,
        GROK_BUILD_CLI_PUBLIC_MODEL_ID,
        GROK_BUILD_CLI_PUBLIC_PROVIDER_ID,
        InMemoryPromptStore,
        PromptRequest,
        ProviderRegistry,
        ProviderUnavailable,
    )
except ImportError:
    from generation_studio.grok_build_text_provider import GrokBuildTextProvider
    from generation_studio.domain import MembershipRole, ScopeContext
    from generation_studio.llm import (
        GROK_BUILD_CLI_MODEL_ID,
        GROK_BUILD_CLI_PROVIDER_ID,
        GROK_BUILD_CLI_PUBLIC_MODEL_ID,
        GROK_BUILD_CLI_PUBLIC_PROVIDER_ID,
        InMemoryPromptStore,
        PromptRequest,
        ProviderRegistry,
        ProviderUnavailable,
    )


def test_stream_requires_terminal_and_rejects_error_and_tools():
    encode = lambda events: "\n".join(json.dumps(event) for event in events).encode()
    assert GrokBuildTextProvider._response(encode([{"type": "text", "data": "旅"}, {"type": "text", "data": "人"}, {"type": "done"}])) == "旅人"
    assert GrokBuildTextProvider._response(encode([{"type": "text", "data": "途中"}, {"type": "result", "response": "完成"}])) == "完成"
    for events in ([{"type": "text", "data": "途中"}], [{"type": "error"}], [{"type": "tool_start"}]):
        with pytest.raises(ProviderUnavailable):
            GrokBuildTextProvider._response(encode(events))


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [0, 23, -2147483648, 4294967295])
async def test_generate_waits_for_exit_after_eof_and_projects_code(monkeypatch, code):
    from packages.generation_studio.llm import prompt_diagnostic_from_error, _prompt_job_output_json, PromptGenerationJob
    provider = GrokBuildTextProvider()
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda request, assets: "public fixture")
    class Process:
        returncode = None
        async def wait(self):
            await asyncio.sleep(0)
            self.returncode = code
            return code
    process = Process()
    async def spawn(*args, **kwargs): return process
    async def communicate(*args, **kwargs):
        return b'{"type":"result","response":"{\\"positive\\":\\"OK\\",\\"negative\\":\\"\\",\\"notes\\":[],\\"suggestions\\":[]}"}\n', b""
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)
    request = PromptRequest(purpose="image_prompt", request="fixture", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key="wait-test-001")
    if code == 0:
        assert (await provider.generate(request, None)).positive == "OK"
    else:
        with pytest.raises(ProviderUnavailable) as caught:
            await provider.generate(request, None)
        diagnostic = prompt_diagnostic_from_error(caught.value)
        assert diagnostic.kind == "grok_build_process_nonzero"
        assert diagnostic.process_exit_code == code
        job = PromptGenerationJob.model_construct(draft_id=None, diagnostic=diagnostic, execution=None)
        assert _prompt_job_output_json(job)["diagnostic"]["process_exit_code"] == code


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_exit_wait_timeout_or_cancellation_stops_only_owned_process(monkeypatch, cancel):
    provider = GrokBuildTextProvider(timeout_seconds=0.05)
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda request, assets: "public fixture")
    class Process:
        returncode = None
        async def wait(self): await asyncio.Event().wait()
    process = Process()
    stopped = []
    async def spawn(*args, **kwargs): return process
    async def communicate(*args, **kwargs): return b"", b""
    async def stop(proc): stopped.append(proc); proc.returncode = -1
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)
    monkeypatch.setattr(provider, "_stop", stop)
    request = PromptRequest(purpose="image_prompt", request="fixture", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key="wait-test-002")
    event = asyncio.Event()
    if cancel:
        asyncio.get_running_loop().call_later(0.01, event.set)
    with pytest.raises(asyncio.CancelledError if cancel else ProviderUnavailable):
        await provider.generate(request, None, event)
    assert stopped == [process]


def test_exit_code_projection_rejects_bool_out_of_range_and_other_kinds():
    from packages.generation_studio.llm import PromptDiagnostic, prompt_diagnostic_from_error
    for value in (True, 2**32, -(2**31)-1, "1"):
        error = ProviderUnavailable(diagnostic_kind="grok_build_process_nonzero", process_exit_code=value)
        assert prompt_diagnostic_from_error(error).process_exit_code is None
    with pytest.raises(ValueError):
        PromptDiagnostic(kind="grok_build_timeout", process_exit_code=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("direct_cancel", [False, True])
async def test_exit_wait_shares_deadline_and_direct_cancel_stops_owned_process(monkeypatch, direct_cancel):
    provider = GrokBuildTextProvider(timeout_seconds=0.12)
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda *_: "fixture")
    class Process:
        returncode = None
        async def wait(self): await asyncio.sleep(0.09); self.returncode = 0
    process = Process()
    stopped = []
    waiting = asyncio.Event()
    async def spawn(*args, **kwargs): return process
    async def communicate(*args, **kwargs):
        await asyncio.sleep(0.07)
        waiting.set()
        return b"", b""
    async def stop(proc): stopped.append(proc); proc.returncode = -1
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)
    monkeypatch.setattr(provider, "_stop", stop)
    request = PromptRequest(purpose="image_prompt", request="fixture", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key="wait-test-003")
    task = asyncio.create_task(provider.generate(request, None))
    if direct_cancel:
        await waiting.wait()
        await asyncio.sleep(0)
        task.cancel()
    with pytest.raises(asyncio.CancelledError if direct_cancel else ProviderUnavailable):
        await task
    assert stopped == [process]


def test_catalog_is_grok_build_only():
    provider = GrokBuildTextProvider()
    assert [(item.provider_id, item.model_id) for item in provider.capabilities] == [("grok_build_cli", "grok_build_cli_default")]
    assert provider.capability_for("grok_build_cli_default") == provider.capability


@pytest.mark.asyncio
async def test_default_model_is_omitted_and_prompt_is_in_temporary_file(monkeypatch):
    provider = GrokBuildTextProvider()
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda request, assets: "一般的な物語")
    captured = {}
    class Process:
        returncode = 0
    async def spawn(command, *, cwd):
        captured["command"] = command
        captured["prompt"] = Path(command[-1]).read_text(encoding="utf-8")
        captured["cwd"] = cwd
        return Process()
    async def communicate(process, cancel, *, timeout_seconds=None):
        return b'{"type":"result","response":"{\\"positive\\":\\"traveler\\",\\"negative\\":\\"\\",\\"notes\\":[],\\"suggestions\\":[]}"}\n', b""
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)
    request = PromptRequest(purpose="image_prompt", request="旅", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key="grok-test-001")
    assert (await provider.generate(request, None)).positive == "traveler"
    assert captured["prompt"] == "一般的な物語"
    assert "--model" not in captured["command"] and "--always-approve" not in captured["command"]
    assert not Path(captured["cwd"]).exists()


@pytest.mark.asyncio
async def test_timeout_is_reported_without_retry(monkeypatch):
    provider = GrokBuildTextProvider()
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda request, assets: "創作")
    class Process:
        returncode = 0
    async def spawn(*args, **kwargs): return Process()
    async def communicate(*args, **kwargs): raise asyncio.TimeoutError
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)
    request = PromptRequest(purpose="image_prompt", request="旅", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key="grok-test-002")
    with pytest.raises(ProviderUnavailable, match="timed out"):
        await provider.generate(request, None)


@pytest.mark.asyncio
async def test_cancel_stops_owned_process_before_scratch_cleanup(monkeypatch):
    provider = GrokBuildTextProvider()
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda request, assets: "創作")
    state = {}
    class Process:
        returncode = None
    async def spawn(command, *, cwd):
        state["cwd"] = cwd
        return Process()
    async def communicate(*args, **kwargs): raise asyncio.CancelledError
    async def stop(process):
        assert Path(state["cwd"]).exists()
        state["stopped"] = True
        process.returncode = -1
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)
    monkeypatch.setattr(provider, "_stop", stop)
    request = PromptRequest(purpose="image_prompt", request="旅", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key="grok-test-003")
    with pytest.raises(asyncio.CancelledError):
        await provider.generate(request, None)
    assert state["stopped"] and not Path(state["cwd"]).exists()


def test_provider_registry_default_catalog_and_resolve():
    """Test ProviderRegistry contains Grok Build CLI and resolves correctly."""
    registry = ProviderRegistry()
    cap = registry.capability_for(GROK_BUILD_CLI_PROVIDER_ID, GROK_BUILD_CLI_MODEL_ID)

    assert cap.provider_id == GROK_BUILD_CLI_PROVIDER_ID
    assert cap.model_id == GROK_BUILD_CLI_MODEL_ID
    assert cap.public_provider_id == GROK_BUILD_CLI_PUBLIC_PROVIDER_ID
    assert cap.public_model_id == GROK_BUILD_CLI_PUBLIC_MODEL_ID
    assert cap.local_only is False
    assert cap.requires_credential is False
    assert cap.requires_external_egress is True
    assert cap.supports_cancel is True
    assert cap.supports_structured_output is True
    assert cap.reasoning_effort == ("none",)
    assert cap.default_reasoning_effort == "none"

    policy = registry.policy_for(GROK_BUILD_CLI_PROVIDER_ID, GROK_BUILD_CLI_MODEL_ID)
    assert policy["requires_credential"] is False
    assert policy["requires_external_egress"] is True
    assert policy["provider_kind"] == "cli"

    resolved = registry.resolve(GROK_BUILD_CLI_PROVIDER_ID, GROK_BUILD_CLI_MODEL_ID)
    assert isinstance(resolved, GrokBuildTextProvider)


@pytest.mark.asyncio
async def test_inmemory_prompt_store_consumer_flow(monkeypatch):
    """Test standard PromptStore flow (create_job -> process_job) using Grok Build CLI."""
    provider = GrokBuildTextProvider()
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda request, assets: "プロンプト指示")

    class Process:
        returncode = 0
    async def spawn(command, *, cwd):
        return Process()
    async def communicate(process, cancel, *, timeout_seconds=None):
        output = {
            "positive": "1girl, ancient library, celestial robe, amazed expression",
            "negative": "low quality, blurry",
            "notes": ["古代図書館の描写"],
            "suggestions": ["魔導書の光を追加"],
        }
        res_line = json.dumps({"type": "result", "response": json.dumps(output)}) + "\n"
        return res_line.encode("utf-8"), b""

    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)

    registry = ProviderRegistry(grok_build_cli=provider)
    store = InMemoryPromptStore(providers=registry)

    scope = ScopeContext(
        principal_id="prn_test_grok_consumer",
        session_id="ses_test_grok_consumer",
        workspace_id="wsp_test_grok_consumer",
        project_id="prj_test_grok_consumer",
        role=MembershipRole.OWNER,
    )

    req = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="場所: 古代図書館, 人物: 見習い司書, 衣装: 星座ローブ, 感情: 驚き",
        provider_id=GROK_BUILD_CLI_PROVIDER_ID,
        model_id=GROK_BUILD_CLI_MODEL_ID,
        idempotency_key="idemp_grok_store_consumer_001",
        external_egress_approved=True,
    )

    job = await store.create_job(scope, req)
    assert job.status == "queued"

    processed = await store.process_job(scope, job.job_id)
    assert processed.status == "succeeded"
    assert processed.draft_id is not None

    draft = await store.get_draft(scope, processed.draft_id)
    output = draft.revisions[-1].output
    assert output.positive == "1girl, ancient library, celestial robe, amazed expression"
    assert output.negative == "low quality, blurry"
    assert output.notes == ["古代図書館の描写"]


def test_grok_build_public_identity_round_trip():
    from apps.api.main import _assistant_internal_provider, _assistant_model_id, _assistant_provider_id
    provider, model = _assistant_internal_provider('llp_grok_build_cli', 'lmd_grok_build_cli_default')
    assert (provider, model) == ('grok_build_cli', 'grok_build_cli_default')
    assert _assistant_provider_id(provider) == 'llp_grok_build_cli'
    assert _assistant_model_id(model, provider) == 'lmd_grok_build_cli_default'


@pytest.mark.asyncio
async def test_grok_build_respects_default_and_requested_timeout(monkeypatch):
    provider = GrokBuildTextProvider()
    monkeypatch.setattr(provider, 'executable', lambda: Path('grok.exe'))
    monkeypatch.setattr(provider, '_prompt', lambda request, assets: 'fixture')
    class Process:
        returncode = 0
    async def spawn(command, *, cwd):
        return Process()
    seen = []
    async def communicate(process, cancel, *, timeout_seconds=None):
        seen.append(timeout_seconds)
        return b'{"type":"result","response":"{\\"positive\\":\\"x\\",\\"negative\\":\\"\\",\\"notes\\":[],\\"suggestions\\":[]}"}\n', b''
    monkeypatch.setattr(provider, '_spawn', spawn)
    monkeypatch.setattr(provider, '_communicate', communicate)
    base = dict(purpose='image_prompt', request='fixture', provider_id='grok_build_cli',
                model_id='grok_build_cli_default', external_egress_approved=True, idempotency_key='timeout-bound-fixture')
    await provider.generate(PromptRequest(**base), None)
    await provider.generate(PromptRequest(**base, timeout_ms=300000), None)
    await provider.generate(PromptRequest(**base, timeout_ms=30000), None)
    assert seen == [120.0, 300.0, 30.0]
    with pytest.raises(ValueError):
        GrokBuildTextProvider(timeout_seconds=301)

@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['selection_invalid', 'egress_not_approved', 'reasoning_unsupported', 'executable_unavailable', 'spawn_or_local_os_failure', 'stream_invalid', 'process_nonzero', 'typed_response_invalid', 'timeout', 'unknown', 'other_provider'])
async def test_grok_failure_diagnostic_persisted_safely(chain_db, monkeypatch, phase):
    from packages.generation_studio.llm import PostgresPromptStore
    from packages.generation_studio.models import PromptGenerationJobRecord
    from tests.auth_contract.test_consumer_api_worker_chain import _MockPromptAssets, PRINCIPAL_A, SESSION_A, WORKSPACE_ID, PROJECT_ID

    sentinel = 'SYNTHETIC_PRIVATE_SENTINEL_7632'
    provider = GrokBuildTextProvider()
    original = provider.generate
    monkeypatch.setattr(provider, 'executable', lambda: None if phase == 'executable_unavailable' else Path('grok.exe'))
    monkeypatch.setattr(provider, '_prompt', lambda *_: sentinel)
    class Process:
        returncode = 1 if phase == 'process_nonzero' else 0
    async def spawn(*args, **kwargs):
        if phase == 'spawn_or_local_os_failure':
            raise OSError(sentinel)
        return Process()
    async def communicate(*args, **kwargs):
        if phase == 'timeout':
            raise asyncio.TimeoutError(sentinel)
        if phase == 'stream_invalid':
            return json.dumps({'type': 'error', 'body': sentinel}).encode(), sentinel.encode()
        return json.dumps({'type': 'result', 'response': sentinel}).encode(), sentinel.encode()
    monkeypatch.setattr(provider, '_spawn', spawn)
    monkeypatch.setattr(provider, '_communicate', communicate)
    async def generate(request, assets, cancel=None):
        if phase == 'other_provider':
            raise ProviderUnavailable('provider is unavailable', diagnostic_kind='transport_unavailable')
        if phase == 'unknown':
            error = ProviderUnavailable(sentinel, diagnostic_kind=sentinel)
            error.diagnostic_kind = sentinel
            raise error
        updates = {'selection_invalid': {'model_id': 'synthetic_other'},
                   'egress_not_approved': {'external_egress_approved': False},
                   'reasoning_unsupported': {'reasoning_effort': 'high'}}.get(phase, {})
        return await original(request.model_copy(update=updates), assets, cancel)
    monkeypatch.setattr(provider, 'generate', generate)
    from contextlib import asynccontextmanager
    lock = asyncio.Lock()
    @asynccontextmanager
    async def sessions():
        async with lock:
            async with chain_db() as session:
                yield session
    store = PostgresPromptStore(sessions, providers=ProviderRegistry(grok_build_cli=provider), assets=_MockPromptAssets())
    scope = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    request = PromptRequest(media='image', purpose='image_prompt', request='synthetic public fixture', provider_id=GROK_BUILD_CLI_PROVIDER_ID, model_id=GROK_BUILD_CLI_MODEL_ID, idempotency_key='synthetic-diagnostic-' + phase, external_egress_approved=True)
    job = await store.create_job(scope, request)
    result = await store.process_job(scope.model_copy(update={'role': MembershipRole.WORKER}), job.job_id)
    assert (result.status, result.error_code, result.attempt) == ('failed', 'provider_unavailable', 1)
    async with chain_db() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row.status == 'failed' and row.error_code == 'provider_unavailable'
        assert sentinel not in json.dumps(row.output_json)
        diagnostic = (row.output_json or {}).get('diagnostic')
        expected = None if phase == 'unknown' else ('transport_unavailable' if phase == 'other_provider' else 'grok_build_' + phase)
        assert diagnostic == (None if expected is None else {'kind': expected, 'http_status': None, **({'process_exit_code': 1} if phase == 'process_nonzero' else {})})


def test_other_provider_diagnostic_baseline():
    from packages.generation_studio.llm import prompt_diagnostic_from_error
    assert prompt_diagnostic_from_error(ProviderUnavailable('provider unavailable', diagnostic_kind='transport_unavailable')).kind == 'transport_unavailable'
