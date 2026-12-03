"""固定phaseだけを観測し、prompt・認証・生出力をログへ含めない。"""
import asyncio
import hashlib
import logging
from pathlib import Path

import pytest

from packages.generation_studio.grok_build_text_provider import GrokBuildTextProvider
from packages.generation_studio.llm import PromptRequest, ProviderUnavailable


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_phase", ["spawn", "stream", "exit_wait"])
async def test_timeout_phase_without_prompt_or_secret(monkeypatch, caplog, blocked_phase):
    provider = GrokBuildTextProvider(timeout_seconds=0.03)
    monkeypatch.setattr(provider, "executable", lambda: Path("grok.exe"))
    monkeypatch.setattr(provider, "_prompt", lambda *args: "synthetic-private-prompt-must-not-be-logged")
    stopped = []

    class Process:
        returncode = None

        async def wait(self):
            await asyncio.Event().wait()

    process = Process()

    async def spawn(*args, **kwargs):
        if blocked_phase == "spawn":
            raise asyncio.TimeoutError()
        return process

    async def communicate(*args, **kwargs):
        if blocked_phase == "stream":
            await asyncio.Event().wait()
        return b"synthetic-output-must-not-be-logged", b"synthetic-secret-must-not-be-logged"

    async def stop(owned):
        stopped.append(owned)
        owned.returncode = -1

    monkeypatch.setattr(provider, "_spawn", spawn)
    monkeypatch.setattr(provider, "_communicate", communicate)
    monkeypatch.setattr(provider, "_stop", stop)
    key = "public-synthetic-phase-test-" + blocked_phase
    request = PromptRequest(purpose="image_prompt", request="public fixture", provider_id="grok_build_cli", model_id="grok_build_cli_default", external_egress_approved=True, idempotency_key=key)
    with caplog.at_level(logging.INFO):
        with pytest.raises(ProviderUnavailable) as caught:
            await provider.generate(request, None)
    assert caught.value.diagnostic_kind == "grok_build_timeout"
    messages = [r.getMessage() for r in caplog.records if r.name.endswith("grok_build_text_provider")]
    warnings = [message for message in messages if "timed_out" in message]
    assert len(warnings) == 1 and "phase=" + blocked_phase in warnings[0]
    assert hashlib.sha256(key.encode()).hexdigest() in warnings[0]
    assert "process_started=" + str(blocked_phase != "spawn") in warnings[0]
    text = "\n".join(messages)
    assert key not in text
    assert "synthetic-private-prompt" not in text
    assert "synthetic-output" not in text
    assert "synthetic-secret" not in text
    assert stopped == ([] if blocked_phase == "spawn" else [process])
