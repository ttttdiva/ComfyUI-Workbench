import asyncio
import logging
from pathlib import Path

import pytest
from packages.generation_studio.grok_build_text_provider import GrokBuildTextProvider
from packages.generation_studio.llm import PromptRequest, ProviderUnavailable


def request(key):
    return PromptRequest(purpose="image_prompt", request="secret-sentinel-prompt", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key=key)


@pytest.mark.asyncio
async def test_observation_and_flags_are_per_request(monkeypatch, caplog):
    provider = GrokBuildTextProvider(timeout_seconds=0.08)
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda *_: "secret-sentinel-prompt")
    commands, processes = [], []
    class Process:
        def __init__(self, data, terminal):
            self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
            self.stdout.feed_data(data)
            self.stderr.feed_data(b"secret-sentinel-stderr")
            self.returncode = 0 if terminal else None
            if terminal:
                self.stdout.feed_eof(); self.stderr.feed_eof()
        async def wait(self): return self.returncode
    payloads = [b'', b'{"type":"text","data":"secret-sentinel-content"}\n{"type":"res', b'{"type":"result","response":"{\\"positive\\":\\"ok\\",\\"negative\\":\\"\\",\\"notes\\":[],\\"suggestions\\":[]}"}\n']
    async def spawn(command, *, cwd):
        i = len(commands); commands.append(command)
        p = Process(payloads[i], i == 2); processes.append(p); return p
    async def stop(p): p.returncode = -1
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_stop", stop)
    with caplog.at_level(logging.INFO):
        results = await asyncio.gather(*(provider.generate(request(f"fixture-key-{i}"), None) for i in range(3)), return_exceptions=True)
    assert [getattr(x, 'diagnostic_kind', None) for x in results[:2]] == ['grok_build_timeout'] * 2
    assert results[2].positive == 'ok'
    assert all(all(flag in command for flag in ('--no-plan', '--no-subagents', '--disable-web-search', '--max-turns')) and command[command.index('--max-turns') + 1] == '1' for command in commands)
    messages = [r.getMessage() for r in caplog.records if 'observation phase=' in r.getMessage()]
    assert len(messages) == 3
    assert any('stdout_bytes=0' in x and 'terminal_seen=False' in x for x in messages)
    assert any('text_events=1' in x and 'terminal_seen=False' in x for x in messages)
    assert any('terminal_events=1' in x and 'terminal_seen=True' in x for x in messages)
    observations = [r for r in caplog.records if 'observation phase=' in r.getMessage()]
    assert sorted(r.levelno for r in observations) == [logging.INFO, logging.WARNING, logging.WARNING]
    assert 'secret-sentinel' not in caplog.text
    assert all(p.returncode is not None for p in processes)


@pytest.mark.asyncio
async def test_cancel_partial_stream_cleans_up(monkeypatch, caplog):
    provider = GrokBuildTextProvider(timeout_seconds=1)
    monkeypatch.setattr(provider, 'executable', lambda: Path('grok.exe'))
    monkeypatch.setattr(provider, '_prompt', lambda *_: 'secret-sentinel')
    class Process:
        returncode = None
        def __init__(self):
            self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
            self.stdout.feed_data(b'{"type":"tool_call","args":"secret-sentinel"}\n')
    process = Process(); stopped = []
    async def spawn(*args, **kwargs): return process
    async def stop(p): stopped.append(p); p.returncode = -1
    monkeypatch.setattr(provider, '_spawn', spawn); monkeypatch.setattr(provider, '_stop', stop)
    event = asyncio.Event()
    with caplog.at_level(logging.INFO):
        task = asyncio.create_task(provider.generate(request('cancel-fixture'), None, event))
        await asyncio.sleep(0.02); event.set()
        with pytest.raises(asyncio.CancelledError): await task
    assert stopped == [process]
    assert 'tool_events=1' in caplog.text and 'secret-sentinel' not in caplog.text
    assert [r.levelno for r in caplog.records if 'observation phase=' in r.getMessage()] == [logging.INFO]


def test_deep_json_observation_is_nonfatal():
    from packages.generation_studio.grok_build_text_provider import _StreamObservation
    observation = _StreamObservation(262144)
    observation.add(b'{"type":"text","data":' + b'[' * 12000 + b'0' + b']' * 12000 + b'}\n', stdout=True)
    assert observation.stdout_bytes > 0
    assert not any(observation.counts.values())
