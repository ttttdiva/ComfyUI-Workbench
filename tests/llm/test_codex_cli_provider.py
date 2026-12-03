from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import tempfile
from pathlib import Path

import pytest
from generation_studio.codex_cli_provider import CodexCLIProvider, discover_codex_executable
from generation_studio.llm import PromptAssetLoader, PromptRequest, ProviderUnavailable


def _request(**updates: object) -> PromptRequest:
    values: dict[str, object] = {
        "provider_id": "codex_cli",
        "model_id": "default",
        "request": "a safe studio portrait",
        "purpose": "image_prompt",
        "external_egress_approved": True,
        "idempotency_key": "codex-provider-test-01",
    }
    values.update(updates)
    return PromptRequest.model_validate(values)


class _Process:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", *, delay: float = 0.0, returncode: int | None = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.delay = delay
        self.returncode = returncode
        self.terminated = False

    async def communicate(self) -> tuple[bytes, bytes]:
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.stdout, self.stderr

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.terminated = True
        self.returncode = -9

    async def wait(self) -> int:
        return int(self.returncode or 0)


class _Stream:
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = list(chunks)

    async def read(self, _limit: int) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""


class _StreamingProcess:
    def __init__(self) -> None:
        self.stdout = _Stream(b"1234", b"56789")
        self.stderr = _Stream()
        self.returncode: int | None = None
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.terminated = True
        self.returncode = -9

    async def wait(self) -> int:
        return int(self.returncode or 0)


def _executable(tmp_path: Path) -> Path:
    path = tmp_path / "codex.exe"
    path.write_bytes(b"fake")
    return path


@pytest.mark.asyncio
async def test_codex_jsonl_returns_final_agent_message_and_ignores_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_root = tmp_path / "isolated-temp"
    temp_root.mkdir()
    monkeypatch.setattr(CodexCLIProvider, "_temp_root", staticmethod(lambda: temp_root))
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-worker-secret")
    output = b"\n".join(
        [
            json.dumps({"type": "thread.started"}).encode(),
            json.dumps({"type": "item.completed", "item": {"type": "reasoning", "text": "not the answer"}}).encode(),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"positive":"typed","negative":"","notes":[],"suggestions":[]}'}}).encode(),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 4}}).encode(),
        ]
    )
    seen: list[list[str]] = []
    seen_kwargs: list[dict[str, object]] = []
    process = _Process(stdout=output)

    async def factory(*args: str, **_: object) -> _Process:
        seen.append(list(args))
        seen_kwargs.append(dict(_))
        cwd = Path(str(_["cwd"]))
        assert cwd.parent == temp_root
        assert cwd.name.startswith("generation-studio-codex-")
        assert cwd.is_dir()
        assert not any(cwd.iterdir())
        return process

    provider = CodexCLIProvider(executable_path=_executable(tmp_path), process_factory=factory, timeout_seconds=2)
    result = await provider.generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"))
    assert result.positive == "typed"
    assert seen and seen[0][1:8] == ["exec", "--json", "--color", "never", "--sandbox", "read-only", "--ephemeral"]
    assert "--ignore-user-config" in seen[0]
    assert "--ignore-rules" in seen[0]
    assert "--skip-git-repo-check" in seen[0]
    assert "features.shell_tool=false" in seen[0]
    assert "features.apps=false" in seen[0]
    assert "features.hooks=false" in seen[0]
    assert "features.unified_exec=false" in seen[0]
    assert "web_search=disabled" in seen[0]
    assert 'model_reasoning_effort="medium"' in seen[0]
    assert seen_kwargs and not Path(str(seen_kwargs[0]["cwd"])).exists()
    assert "OPENAI_API_KEY" not in seen_kwargs[0].get("env", {})
    assert "--model" not in seen[0]


@pytest.mark.asyncio
async def test_codex_malformed_lines_nonzero_and_model_selection_are_bounded(tmp_path: Path) -> None:
    malformed = b"not-json\n{" + b"\"type\":\"agent_message\",\"text\":\"not-json-output\"}\n"
    provider = CodexCLIProvider(
        executable_path=_executable(tmp_path),
        process_factory=lambda *args, **kwargs: _Process(stdout=malformed),
        timeout_seconds=2,
    )
    with pytest.raises(ProviderUnavailable, match="invalid typed"):
        await provider.generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"))

    failed = _Process(stdout=b"", returncode=7)
    failed_provider = CodexCLIProvider(executable_path=_executable(tmp_path), process_factory=lambda *args, **kwargs: failed)
    with pytest.raises(ProviderUnavailable, match="failed"):
        await failed_provider.generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"))

    catalog_provider = CodexCLIProvider(executable_path=_executable(tmp_path), models=("default", "gpt-5.6-sol"))
    command = catalog_provider._command("gpt-5.6-sol")
    # Prompt本文はargvに入らず、stdinの "-" だけが最後に来る。
    assert command[-1] == "-"
    assert command[-3:-1] == ["--model", "gpt-5.6-sol"]


class _Stdin:
    def __init__(self) -> None:
        self.data = b""
        self.closed = False

    def write(self, data: bytes) -> None:
        self.data += data

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_codex_multiline_request_is_sent_through_stdin(tmp_path: Path) -> None:
    # codex.cmd 経由ではargvの改行以降が失われるため、Requestはstdinで渡す。
    final = json.dumps({"positive": "ok", "negative": "", "notes": [], "suggestions": []})
    stdout = (json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": final}}) + "\n").encode()
    process = _Process(stdout=stdout)
    process.stdin = _Stdin()
    seen: dict[str, object] = {}

    def factory(*args: object, **kwargs: object) -> _Process:
        seen["argv"] = args
        seen["stdin"] = kwargs.get("stdin")
        return process

    provider = CodexCLIProvider(executable_path=_executable(tmp_path), process_factory=factory, timeout_seconds=2)
    request = _request(request="青い髪の女の子\n絵師はwlop風")
    await provider.generate(request, PromptAssetLoader().load("image", purpose="image_prompt"))
    assert seen["stdin"] == asyncio.subprocess.PIPE
    assert seen["argv"][-1] == "-"
    assert not any("青い髪" in str(arg) for arg in seen["argv"])
    sent = process.stdin.data.decode("utf-8")
    assert "Request: 青い髪の女の子\n絵師はwlop風" in sent
    assert process.stdin.closed


@pytest.mark.asyncio
async def test_codex_timeout_and_cancellation_terminate_child(tmp_path: Path) -> None:
    slow = _Process(delay=10, returncode=None)
    provider = CodexCLIProvider(executable_path=_executable(tmp_path), process_factory=lambda *args, **kwargs: slow, timeout_seconds=0.05)
    with pytest.raises(ProviderUnavailable, match="timed out"):
        await provider.generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"))
    assert slow.terminated

    cancelled = _Process(delay=10, returncode=None)
    provider = CodexCLIProvider(executable_path=_executable(tmp_path), process_factory=lambda *args, **kwargs: cancelled, timeout_seconds=2)
    event = asyncio.Event()
    task = asyncio.create_task(provider.generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"), event))
    await asyncio.sleep(0.01)
    event.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.terminated


@pytest.mark.asyncio
async def test_codex_streamreader_overflow_stops_child_immediately(tmp_path: Path) -> None:
    process = _StreamingProcess()
    provider = CodexCLIProvider(
        executable_path=_executable(tmp_path),
        process_factory=lambda *args, **kwargs: process,
        timeout_seconds=2,
        max_output_bytes=8,
    )
    with pytest.raises(ProviderUnavailable, match="response exceeded"):
        await provider.generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"))
    assert process.terminated


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups are not available on Windows")
async def test_codex_posix_stop_kills_ignoring_descendant(tmp_path: Path) -> None:
    child_file = tmp_path / "child.pid"
    # SIGTERMを無視する準備ができた子自身が、PIDをatomicに公開する。
    # 親のPopen直後の通知では、通常SIGTERMで終了する子を誤って検証してしまう。
    child_script = (
        "import os, signal, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"ready=Path({str(child_file)!r}); pending=ready.with_suffix('.pending'); "
        "pending.write_text(str(os.getpid()), encoding='ascii'); pending.replace(ready); "
        "time.sleep(30)"
    )
    script = (
        "import subprocess, sys, time; "
        f"child=subprocess.Popen([sys.executable, '-c', {child_script!r}]); "
        "time.sleep(30)"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    child_pid: int | None = None
    try:
        deadline = asyncio.get_running_loop().time() + 5
        while asyncio.get_running_loop().time() < deadline:
            if child_file.exists():
                child_pid = int(child_file.read_text(encoding="ascii"))
                break
            await asyncio.sleep(0.01)
        assert child_pid is not None
        os.kill(child_pid, 0)
        await CodexCLIProvider(executable_path=_executable(tmp_path))._stop(process)
        # killの送達と孤児processのreapは非同期。生存する子は許さず、
        # OSがPIDを回収するまでの短い有界待機だけを認める。
        deadline = asyncio.get_running_loop().time() + 2
        while asyncio.get_running_loop().time() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.01)
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        # leader終了後のassert失敗でも、所有するgroupの子を残さない。
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await process.wait()


def test_codex_discovery_is_server_owned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert discover_codex_executable({"GENERATION_STUDIO_CODEX_EXECUTABLE": str(tmp_path / "attacker.exe")}) is None
    assert CodexCLIProvider(executable_path=_executable(tmp_path)).capability_for("default").public_model_id == "lmd_codex_cli_default"


@pytest.mark.asyncio
async def test_codex_h3_reference_requires_consent_and_returns_validated_plan(tmp_path: Path) -> None:
    from generation_studio.llm import ProviderRegistry
    from tests.h3_contract.test_h3_semantic_contract import _reference

    from generation_studio.h3 import H3_REFERENCE_SECTIONS

    content = {**_reference(), "section_order": list(H3_REFERENCE_SECTIONS)}
    event = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(content)}}).encode()
    provider = CodexCLIProvider(executable_path=_executable(tmp_path), process_factory=lambda *args, **kwargs: _Process(stdout=event), timeout_seconds=2)
    request = _request(media="video", purpose="h3_reference")
    assets = PromptAssetLoader().load("video", purpose="h3_reference")
    prompt = provider._prompt(request, assets)
    assert '"h3_reference"' in prompt and "subject_definitions" in prompt
    assert "video" in provider.capability.media
    assert "video" in ProviderRegistry(codex_cli=provider).capability_for("codex_cli", "default").media
    result = await provider.generate(request, assets)
    assert result.structured_content == content
    with pytest.raises(ProviderUnavailable, match="external egress"):
        await provider.generate(_request(media="video", purpose="h3_reference", external_egress_approved=False), assets)
    bad = dict(content, kind="h3_base")
    bad_event = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(bad)}}).encode()
    provider = CodexCLIProvider(executable_path=_executable(tmp_path), process_factory=lambda *args, **kwargs: _Process(stdout=bad_event), timeout_seconds=2)
    with pytest.raises(ProviderUnavailable, match="invalid typed"):
        await provider.generate(request, assets)
