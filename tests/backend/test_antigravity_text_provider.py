"""Focused unit tests for AntigravityTextProvider."""

import asyncio
import io
import json
import os
from pathlib import Path
from typing import Any
import pytest

from packages.generation_studio.antigravity_text_provider import (
    ANTIGRAVITY_CLI_MODEL_ID,
    ANTIGRAVITY_CLI_PROVIDER_ID,
    ANTIGRAVITY_EXECUTABLE_ENV,
    AntigravityTextProvider,
    discover_antigravity_executable,
)
from packages.generation_studio.domain import MembershipRole, ScopeContext
from packages.generation_studio.llm import (
    ANTIGRAVITY_CLI_PUBLIC_MODEL_ID,
    ANTIGRAVITY_CLI_PUBLIC_PROVIDER_ID,
    InMemoryPromptStore,
    PromptAssetBundle,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderRegistry,
    ProviderUnavailable,
)


class FakeStreamReader:
    """Mock StreamReader that yields pre-defined byte lines."""

    def __init__(self, lines: list[bytes], delay: float = 0.0) -> None:
        self.lines = list(lines)
        self.delay = delay
        self.index = 0

    async def readline(self) -> bytes:
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.index < len(self.lines):
            line = self.lines[self.index]
            self.index += 1
            return line
        return b""


class FakeStreamWriter:
    """Mock StreamWriter that captures written bytes."""

    def __init__(self) -> None:
        self.written = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.written.extend(data)

    async def drain(self) -> None:
        pass

    def write_eof(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True


class FakeProcess:
    """Mock asyncio Subprocess."""

    def __init__(
        self,
        stdout_lines: list[bytes],
        returncode: int = 0,
        read_delay: float = 0.0,
        wait_delay: float = 0.0,
    ) -> None:
        self.stdout = FakeStreamReader(stdout_lines, delay=read_delay)
        self.stdin = FakeStreamWriter()
        self.stderr = FakeStreamReader([])
        self.returncode = returncode
        self.pid = 99999
        self.terminated = False
        self.killed = False
        self.wait_delay = wait_delay

    async def wait(self) -> int:
        if self.wait_delay > 0:
            await asyncio.sleep(self.wait_delay)
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def test_discovery_and_environment(tmp_path: Path) -> None:
    """Test executable discovery from env and localappdata."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    # 1. Direct env variable
    found = discover_antigravity_executable({ANTIGRAVITY_EXECUTABLE_ENV: str(fake_exe)})
    assert found == fake_exe

    # 2. Invalid name rejected
    bad_exe = tmp_path / "malicious.exe"
    bad_exe.write_bytes(b"MZfake")
    assert discover_antigravity_executable({ANTIGRAVITY_EXECUTABLE_ENV: str(bad_exe)}) is None

    # 3. LOCALAPPDATA discovery on Windows
    local_app = tmp_path / "LocalAppData"
    bin_dir = local_app / "agy" / "bin"
    bin_dir.mkdir(parents=True)
    real_agy = bin_dir / "agy.exe"
    real_agy.write_bytes(b"MZfake")

    found_local = discover_antigravity_executable({"LOCALAPPDATA": str(local_app), "PATH": ""})
    assert found_local == real_agy


def test_provider_capability_and_models() -> None:
    """Test capability metadata and model resolution."""
    provider = AntigravityTextProvider(
        executable_path="C:/tools/agy.exe",
    )
    assert provider.capability.provider_id == ANTIGRAVITY_CLI_PROVIDER_ID
    assert provider.capability.model_id == ANTIGRAVITY_CLI_MODEL_ID
    assert provider.capability.local_only is False
    assert provider.capability.requires_external_egress is True
    assert provider.capability.requires_credential is False
    assert provider.capability.supports_structured_output is False

    cap = provider.capability_for(ANTIGRAVITY_CLI_MODEL_ID)
    assert cap.model_id == ANTIGRAVITY_CLI_MODEL_ID

    with pytest.raises(ProviderUnavailable, match="unavailable"):
        provider.capability_for("unknown-model-xyz")


@pytest.mark.asyncio
async def test_fake_exec_success_generate_text(tmp_path: Path) -> None:
    """Test standard text generation with stream-json sequence (init -> user -> result)."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    story_text = "旅人は緑深い森の奥で、光り輝く小さな花を見つけて笑顔を浮かべた。"

    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": [], "model": "cli-default"}}).encode("utf-8") + b"\n",
        json.dumps({"event": "step_update", "step_update": {"step_type": "user_input"}}).encode("utf-8") + b"\n",
        json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response"}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": story_text}}).encode("utf-8") + b"\n",
    ]

    process_instance: FakeProcess | None = None

    def fake_factory(*args: Any, **kwargs: Any) -> FakeProcess:
        nonlocal process_instance
        process_instance = FakeProcess(stdout_events, returncode=0)
        return process_instance

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=fake_factory,
        timeout_seconds=5.0,
    )

    result = await provider.generate_text(
        "旅人の森での発見について1文で書いてください。",
        system_instruction="日本語で簡潔に出力してください。",
    )

    assert result == story_text
    assert process_instance is not None
    # Stdin received the user turn
    written_data = json.loads(process_instance.stdin.written.decode("utf-8").strip())
    assert written_data["event"] == "user"
    assert "旅人の森での発見" in written_data["message"]["content"]
    assert "日本語で簡潔に出力" in written_data["message"]["content"]


@pytest.mark.asyncio
async def test_fake_exec_duplicate_init_sends_user_prompt_once(tmp_path: Path) -> None:
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")
    init_line = json.dumps({"event": "init", "init": {"tools": [], "model": "cli-default"}}).encode("utf-8") + b"\n"
    stdout_events = [
        init_line,
        init_line,
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "ok"}}).encode("utf-8") + b"\n",
    ]
    process_instance: FakeProcess | None = None

    def fake_factory(*args: Any, **kwargs: Any) -> FakeProcess:
        nonlocal process_instance
        process_instance = FakeProcess(stdout_events, returncode=0)
        return process_instance

    provider = AntigravityTextProvider(executable_path=fake_exe, process_factory=fake_factory, timeout_seconds=5.0)
    result = await provider.generate_text("prompt", system_instruction="日本語で簡潔に出力してください。")
    assert result == "ok"
    assert process_instance is not None
    lines = [line for line in process_instance.stdin.written.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "user"


@pytest.mark.parametrize("bad_step", ["SENTINEL_STEP_PAYLOAD", ["SENTINEL_STEP_PAYLOAD"], 12345])
@pytest.mark.asyncio
async def test_fake_exec_malformed_step_update_raises_provider_unavailable(tmp_path: Path, bad_step: Any) -> None:
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")
    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": [], "model": "cli-default"}}).encode("utf-8") + b"\n",
        json.dumps({"event": "step_update", "step_update": bad_step}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "ok"}}).encode("utf-8") + b"\n",
    ]

    def fake_factory(*args: Any, **kwargs: Any) -> FakeProcess:
        return FakeProcess(stdout_events, returncode=0)

    provider = AntigravityTextProvider(executable_path=fake_exe, process_factory=fake_factory, timeout_seconds=5.0)
    with pytest.raises(ProviderUnavailable) as excinfo:
        await provider.generate_text("prompt", system_instruction="日本語で簡潔に出力してください。")
    assert "SENTINEL_STEP_PAYLOAD" not in str(excinfo.value)


@pytest.mark.parametrize("bad_result", ["SENTINEL_RESULT_PAYLOAD", ["SENTINEL_RESULT_PAYLOAD"], 12345])
@pytest.mark.asyncio
async def test_fake_exec_malformed_result_raises_provider_unavailable(tmp_path: Path, bad_result: Any) -> None:
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")
    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": [], "model": "cli-default"}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": bad_result}).encode("utf-8") + b"\n",
    ]

    def fake_factory(*args: Any, **kwargs: Any) -> FakeProcess:
        return FakeProcess(stdout_events, returncode=0)

    provider = AntigravityTextProvider(executable_path=fake_exe, process_factory=fake_factory, timeout_seconds=5.0)
    with pytest.raises(ProviderUnavailable) as excinfo:
        await provider.generate_text("prompt", system_instruction="日本語で簡潔に出力してください。")
    assert "SENTINEL_RESULT_PAYLOAD" not in str(excinfo.value)


@pytest.mark.parametrize("bad_response", [None, 42, ["SENTINEL_RESPONSE_PAYLOAD"], {"payload": "SENTINEL_RESPONSE_PAYLOAD"}, True])
@pytest.mark.asyncio
async def test_fake_exec_invalid_success_response_raises_provider_unavailable(tmp_path: Path, bad_response: Any) -> None:
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")
    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": [], "model": "cli-default"}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": bad_response}}).encode("utf-8") + b"\n",
    ]

    def fake_factory(*args: Any, **kwargs: Any) -> FakeProcess:
        return FakeProcess(stdout_events, returncode=0)

    provider = AntigravityTextProvider(executable_path=fake_exe, process_factory=fake_factory, timeout_seconds=5.0)
    with pytest.raises(ProviderUnavailable) as excinfo:
        await provider.generate_text("prompt", system_instruction="日本語で簡潔に出力してください。")
    assert "SENTINEL_RESPONSE_PAYLOAD" not in str(excinfo.value)


@pytest.mark.parametrize("response_text", ["", "旅人は緑深い森の奥で、光り輝く小さな花を見つけて笑顔を浮かべた。"])
@pytest.mark.asyncio
async def test_fake_exec_success_response_str_variants(tmp_path: Path, response_text: str) -> None:
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")
    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": [], "model": "cli-default"}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": response_text}}).encode("utf-8") + b"\n",
    ]

    def fake_factory(*args: Any, **kwargs: Any) -> FakeProcess:
        return FakeProcess(stdout_events, returncode=0)

    provider = AntigravityTextProvider(executable_path=fake_exe, process_factory=fake_factory, timeout_seconds=5.0)
    result = await provider.generate_text("prompt", system_instruction="日本語で簡潔に出力してください。")
    assert result == response_text


@pytest.mark.asyncio
async def test_fake_exec_prompt_assistant_structured(tmp_path: Path) -> None:
    """Test PromptAssistant generate() returning validated PromptOutput."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    output_json = {
        "positive": "1boy, traveler, forest, green trees, smiling",
        "negative": "blurry, low quality, bad anatomy",
        "notes": ["森の自然光を活かした構図です"],
        "suggestions": ["マントを追加する", "時間帯を夕方に変える"],
    }

    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": []}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": json.dumps(output_json)}}).encode("utf-8") + b"\n",
    ]

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess(stdout_events, returncode=0),
        timeout_seconds=5.0,
    )

    req = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="森の旅人の画像を生成したい",
        idempotency_key="idemp_test_agy_12345678",
        model_id=ANTIGRAVITY_CLI_MODEL_ID,
        external_egress_approved=True,
    )
    assets = PromptAssetBundle(
        system_instruction_id="ast_siv_1",
        few_shot_set_id="ast_fsv_1",
        output_format_id="ast_ofv_1",
        system_instruction_version=1,
        few_shot_version=1,
        output_format_version=1,
        system_instruction="You are prompt assistant.",
        few_shot_examples=[],
        output_format={},
        checksums={"system": "a" * 64, "few_shot": "b" * 64, "output_format": "c" * 64},
        storage_media="image",
        purpose="image_prompt",
        asset_family="image",
    )

    prompt_output = await provider.generate(req, assets)
    assert isinstance(prompt_output, PromptOutput)
    assert prompt_output.positive == "1boy, traveler, forest, green trees, smiling"
    assert prompt_output.negative == "blurry, low quality, bad anatomy"
    assert len(prompt_output.notes) == 1
    assert len(prompt_output.suggestions) == 2


@pytest.mark.asyncio
async def test_fake_exec_timeout(tmp_path: Path) -> None:
    """Test timeout handling produces ProviderUnavailable."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess([], returncode=0, read_delay=2.0),
        timeout_seconds=0.1,
    )

    with pytest.raises(ProviderUnavailable, match="timed out"):
        await provider.generate_text("test")


@pytest.mark.asyncio
async def test_fake_exec_nonzero_exit(tmp_path: Path) -> None:
    """Test non-zero process exit triggers ProviderUnavailable."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": []}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "ok"}}).encode("utf-8") + b"\n",
    ]

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess(stdout_events, returncode=1),
        timeout_seconds=5.0,
    )

    with pytest.raises(ProviderUnavailable, match="non-zero code 1"):
        await provider.generate_text("test")


@pytest.mark.asyncio
async def test_fake_exec_native_tool_rejected(tmp_path: Path) -> None:
    """Test native tool invocation from CLI is halted immediately."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": []}}).encode("utf-8") + b"\n",
        json.dumps({"event": "step_update", "step_update": {"step_type": "tool_execution"}}).encode("utf-8") + b"\n",
    ]

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess(stdout_events, returncode=0),
        timeout_seconds=5.0,
    )

    with pytest.raises(ProviderUnavailable, match="disallowed native tool"):
        await provider.generate_text("test")


@pytest.mark.asyncio
async def test_fake_exec_cancellation(tmp_path: Path) -> None:
    """Test cancellation event triggers asyncio.CancelledError."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    cancel = asyncio.Event()
    cancel.set()  # Immediately cancelled

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess([], returncode=0, read_delay=1.0),
        timeout_seconds=5.0,
    )

    with pytest.raises(asyncio.CancelledError):
        await provider.generate_text("test", cancel=cancel)


@pytest.mark.asyncio
async def test_fake_exec_max_output_limit(tmp_path: Path) -> None:
    """Test output exceeding max_output_bytes is rejected."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    huge_line = b"x" * 1000 + b"\n"
    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": []}}).encode("utf-8") + b"\n",
        huge_line,
    ]

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess(stdout_events, returncode=0),
        timeout_seconds=5.0,
        max_output_bytes=500,
    )

    with pytest.raises(ProviderUnavailable, match="size limit"):
        await provider.generate_text("test")


def test_scratch_root_configuration(tmp_path: Path) -> None:
    """Test scratch root adheres to .runtime directory or custom path."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    # Default scratch root is under .runtime/scratch in the repository
    default_provider = AntigravityTextProvider(executable_path=fake_exe)
    assert default_provider._scratch_root.parts[-2:] == (".runtime", "scratch")
    assert default_provider._scratch_root.exists()

    # Custom scratch root is respected
    custom_dir = tmp_path / "my_scratch"
    custom_provider = AntigravityTextProvider(executable_path=fake_exe, scratch_root=custom_dir)
    assert custom_provider._scratch_root == custom_dir.resolve()
    assert custom_dir.exists()


def test_provider_registry_default_catalog_and_resolve() -> None:
    """Test ProviderRegistry contains Antigravity CLI in default catalog and resolves correctly."""
    registry = ProviderRegistry()
    cap = registry.capability_for(ANTIGRAVITY_CLI_PROVIDER_ID, ANTIGRAVITY_CLI_MODEL_ID)

    assert cap.provider_id == ANTIGRAVITY_CLI_PROVIDER_ID
    assert cap.model_id == ANTIGRAVITY_CLI_MODEL_ID
    assert cap.public_provider_id == ANTIGRAVITY_CLI_PUBLIC_PROVIDER_ID
    assert cap.public_model_id == ANTIGRAVITY_CLI_PUBLIC_MODEL_ID
    assert cap.local_only is False
    assert cap.requires_credential is False
    assert cap.requires_external_egress is True
    assert cap.supports_cancel is True
    assert cap.supports_structured_output is False

    policy = registry.policy_for(ANTIGRAVITY_CLI_PROVIDER_ID, ANTIGRAVITY_CLI_MODEL_ID)
    assert policy["requires_credential"] is False
    assert policy["requires_external_egress"] is True
    assert policy["provider_kind"] == "cli"

    resolved = registry.resolve(ANTIGRAVITY_CLI_PROVIDER_ID, ANTIGRAVITY_CLI_MODEL_ID)
    assert isinstance(resolved, AntigravityTextProvider)


@pytest.mark.asyncio
async def test_provider_registry_injected_provider_generation(tmp_path: Path) -> None:
    """Test ProviderRegistry delegating generation to injected AntigravityTextProvider."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    output_json = {
        "positive": "1girl, solo, cherry blossoms, spring breeze",
        "negative": "low quality, blurry",
        "notes": ["春の情景を描写"],
        "suggestions": ["背景を夜桜に変更"],
    }
    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": []}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": json.dumps(output_json)}}).encode("utf-8") + b"\n",
    ]

    custom_provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess(stdout_events, returncode=0),
        timeout_seconds=5.0,
        scratch_root=tmp_path / "scratch",
    )

    registry = ProviderRegistry(antigravity_cli=custom_provider)
    resolved = registry.resolve(ANTIGRAVITY_CLI_PROVIDER_ID, ANTIGRAVITY_CLI_MODEL_ID)
    assert resolved is custom_provider

    req = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="桜の下の少女",
        idempotency_key="idemp_registry_test_12345",
        model_id=ANTIGRAVITY_CLI_MODEL_ID,
        external_egress_approved=True,
    )
    assets = PromptAssetBundle(
        system_instruction_id="ast_siv_1",
        few_shot_set_id="ast_fsv_1",
        output_format_id="ast_ofv_1",
        system_instruction_version=1,
        few_shot_version=1,
        output_format_version=1,
        system_instruction="You are prompt assistant.",
        few_shot_examples=[],
        output_format={},
        checksums={"system": "a" * 64, "few_shot": "b" * 64, "output_format": "c" * 64},
        storage_media="image",
        purpose="image_prompt",
        asset_family="image",
    )

    output = await resolved.generate(req, assets)
    assert isinstance(output, PromptOutput)
    assert output.positive == "1girl, solo, cherry blossoms, spring breeze"
    assert output.negative == "low quality, blurry"


@pytest.mark.asyncio
async def test_fake_exec_unset_cancel_does_not_raise(tmp_path: Path) -> None:
    """Test that an unset cancel event does not cause CancelledError during cleanup."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": []}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "fine"}}).encode("utf-8") + b"\n",
    ]

    provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess(stdout_events, returncode=0),
        timeout_seconds=5.0,
    )

    cancel = asyncio.Event()  # Unset event
    res = await provider.generate_text("test prompt", cancel=cancel)
    assert res == "fine"


@pytest.mark.asyncio
async def test_inmemory_prompt_store_consumer_flow(tmp_path: Path) -> None:
    """Test standard PromptStore flow (create_job -> process_job) using Antigravity CLI."""
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"MZfake")

    output_json = {
        "positive": "astronomer in observatory, starry night sky, masterpiece",
        "negative": "blurry, low quality",
        "notes": ["Observatory setting"],
        "suggestions": ["Add lantern glow"],
    }
    stdout_events = [
        json.dumps({"event": "init", "init": {"tools": []}}).encode("utf-8") + b"\n",
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": json.dumps(output_json)}}).encode("utf-8") + b"\n",
    ]

    custom_provider = AntigravityTextProvider(
        executable_path=fake_exe,
        process_factory=lambda *a, **k: FakeProcess(stdout_events, returncode=0),
        timeout_seconds=5.0,
        scratch_root=tmp_path / "scratch",
    )

    registry = ProviderRegistry(antigravity_cli=custom_provider)
    store = InMemoryPromptStore(providers=registry)

    scope = ScopeContext(
        principal_id="prn_test_consumer",
        session_id="ses_test_consumer",
        workspace_id="wsp_test_consumer",
        project_id="prj_test_consumer",
        role=MembershipRole.OWNER,
    )

    req = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="場所: 天文台, 人物: 天文学者, 衣装: マント, 感情: 高揚感",
        provider_id=ANTIGRAVITY_CLI_PROVIDER_ID,
        model_id=ANTIGRAVITY_CLI_MODEL_ID,
        idempotency_key="idemp_store_consumer_test_001",
        external_egress_approved=True,
    )

    job = await store.create_job(scope, req)
    assert job.status == "queued"

    processed = await store.process_job(scope, job.job_id)
    assert processed.status == "succeeded"
    assert processed.draft_id is not None

    draft = await store.get_draft(scope, processed.draft_id)
    output = draft.revisions[-1].output
    assert output.positive == "astronomer in observatory, starry night sky, masterpiece"
    assert output.negative == "blurry, low quality"
    assert output.notes == ["Observatory setting"]


def test_assistant_accepts_antigravity_public_catalog_identity():
    from apps.api.main import _assistant_internal_provider, _assistant_model_id, _assistant_provider_id
    provider, model = _assistant_internal_provider('prv_antigravity_cli', 'lmd_antigravity_cli_default')
    assert (provider, model) == ('antigravity_cli', 'cli-default')
    assert _assistant_provider_id(provider) == 'prv_antigravity_cli'
    assert _assistant_model_id(model, provider) == 'lmd_antigravity_cli_default'
