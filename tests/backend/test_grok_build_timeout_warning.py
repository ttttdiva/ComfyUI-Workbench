import asyncio
import logging
from pathlib import Path
import pytest
from packages.generation_studio.grok_build_text_provider import GrokBuildTextProvider
from packages.generation_studio.llm import PromptRequest, ProviderUnavailable

def request(key):
    return PromptRequest(purpose="image_prompt", request="secret-sentinel-prompt", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key=key)

@pytest.mark.asyncio
async def test_timeout_observation_visible_at_warning_without_payload(monkeypatch, caplog):
    provider = GrokBuildTextProvider(timeout_seconds=0.03)
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda *_: "secret-sentinel-prompt")
    class Process:
        returncode = None
        def __init__(self):
            self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
            self.stdout.feed_data(b'{"type":"text","data":"secret-sentinel-content"}\n')
            self.stderr.feed_data(b'secret-sentinel-stderr')
        async def wait(self): return self.returncode
    process = Process()
    async def spawn(*args, **kwargs): return process
    async def stop(p): p.returncode = -1
    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_stop", stop)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ProviderUnavailable) as exc:
            await provider.generate(request("warning-fixture"), None)
    assert exc.value.diagnostic_kind == "grok_build_timeout"
    observations = [r for r in caplog.records if "observation phase=" in r.getMessage()]
    assert len(observations) == 1 and observations[0].levelno == logging.WARNING
    assert "text_events=1" in observations[0].getMessage()
    assert "terminal_events=0" in observations[0].getMessage()
    assert "secret-sentinel" not in caplog.text
    assert process.returncode == -1
