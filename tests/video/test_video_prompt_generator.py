from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any

import pytest

import generation_studio.video as video_module
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import (
    InMemoryPromptStore,
    OllamaProvider,
    OpenAICompatibleProvider,
    PromptAssetBundle,
    PromptCompiler,
    PromptOutput,
    ProviderRegistry,
)
from generation_studio.video import (
    VideoPromptGenerator,
    VideoValidationError,
    VideoWorkflowUnavailable,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class _CaptureOllama(OllamaProvider):
    def __init__(self) -> None:
        super().__init__(base_url="http://127.0.0.1:11434")
        self.request: Any | None = None

    async def generate(self, request: Any, assets: PromptAssetBundle, cancel: Any = None) -> PromptOutput:
        self.request = request
        return PromptOutput(
            positive="typed temporal camera motion",
            negative="flicker",
            notes=["captured"],
            suggestions=["review"],
        )


def _refs(store: InMemoryPromptStore) -> dict[str, Any]:
    return VideoPromptGenerator._version_refs(store.assets.load("video", purpose="video_prompt"))


@pytest.mark.asyncio
async def test_video_prompt_provider_messages_use_semantic_context_only() -> None:
    provider = _CaptureOllama()
    store = InMemoryPromptStore(providers=ProviderRegistry(ollama=provider))
    generator = VideoPromptGenerator(
        store,
        default_provider_id="llp_ollama_local",
        default_model_id="lmd_qwen25_32b",
    )
    selector_ids = {
        "workflow_selector_id": "wsl_selector_aaaaaaaa",
        "workflow_version_id": "wfv_version_aaaaaaaa",
        "render_profile_id": "rpf_profile_aaaaaaaa",
        "generation_model_id": "gmd_model_aaaaaaaa",
        "adapter_id": "wad_adapter_aaaaaaaa",
        "pipeline_preset_id": "ppl_pipeline_aaaaaaaa",
    }
    body = {
        "natural_request": "a slow dolly through a cedar forest",
        "provider_id": "llp_ollama_local",
        "model_id": "lmd_qwen25_32b",
        "version_refs": _refs(store),
        "workflow_selection": {
            **selector_ids,
            "stage_settings": [
                {
                    "stage": "repair",
                    "enabled": True,
                    "strength": 0.4,
                    "generation_model_id": "gmd_stage_secret_aaaaaaaa",
                    "adapter_id": "wad_stage_secret_aaaaaaaa",
                    "named_parameters": [{"name": "internal_ref", "value": "ast_hidden_aaaaaaaa"}],
                }
            ],
            "named_parameters": [
                {"name": "variation", "value": 0.2},
                {"name": "opaque_ref", "value": "outv_hidden_aaaaaaaa"},
            ],
        },
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": "ast_reference_aaaaaaaa",
                "source_checksum": "a" * 64,
                "media_type": "image",
                "role": "reference_picture",
                "label": "<Picture 1>",
            }
        ],
        "media_settings": {
            "duration_ms": 1500,
            "fps": 24,
            "width": 640,
            "height": 360,
            "codec": "h264",
            "audio": {"enabled": False, "codec": "none"},
            "poster": {
                "enabled": True,
                "mode": "source_asset",
                "asset_id": "ast_poster_hidden_aaaaaaaa",
                "source_checksum": "b" * 64,
            },
        },
        "idempotency_key": "video-semantic-context-01",
    }

    await generator.generate_video_prompt(_scope(), body)

    assert provider.request is not None
    assets = store.assets.load("video", purpose="video_prompt")
    messages = OpenAICompatibleProvider._messages(PromptCompiler.compile(provider.request, assets), purpose="video_prompt")
    model_text = "\n".join(str(message["content"]) for message in messages)
    for value in (*selector_ids.values(), "gmd_stage_secret_aaaaaaaa", "wad_stage_secret_aaaaaaaa", "ast_hidden_aaaaaaaa", "outv_hidden_aaaaaaaa", "ast_reference_aaaaaaaa", "ast_poster_hidden_aaaaaaaa", "a" * 64, "b" * 64):
        assert value not in model_text
    assert "repair" in model_text
    assert "duration_ms" in model_text
    assert "<Picture 1>" in model_text
    assert '"variation":0.2' in model_text


@dataclass
class _DurableJob:
    status: str
    job_id: str = "pgj_video_timeout_aaaaaaaa"


class _DurableWaitStore:
    session_factory = object()

    def __init__(self, *, status: str = "queued", late_success: bool = False) -> None:
        self.job = _DurableJob(status)
        self.late_success = late_success
        self.cancelled: list[str] = []

    async def get_job(self, _scope: ScopeContext, _job_id: str) -> _DurableJob:
        if self.late_success:
            await asyncio.sleep(0.02)
            return _DurableJob("succeeded")
        return self.job

    async def cancel_job(self, _scope: ScopeContext, job_id: str) -> None:
        self.cancelled.append(job_id)


class _StuckCancelStore(_DurableWaitStore):
    def __init__(self, *, status: str = "queued") -> None:
        super().__init__(status=status)
        self.cancel_started = asyncio.Event()

    async def cancel_job(self, _scope: ScopeContext, job_id: str) -> None:
        self.cancelled.append(job_id)
        self.cancel_started.set()
        # Simulate a PostgreSQL/network call that never returns.  The
        # generator must fence it in a child task and preserve its own
        # timeout/cancellation result.
        await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["queued", "running"])
async def test_video_prompt_timeout_cancels_queued_or_running_job(status: str) -> None:
    store = _DurableWaitStore(status=status)
    generator = VideoPromptGenerator(store, durable_wait_seconds=0.01, durable_poll_seconds=0.005)

    with pytest.raises(VideoWorkflowUnavailable, match="timed out"):
        await generator._wait_for_durable_job(_scope(), store.job)

    assert store.cancelled == [store.job.job_id]


@pytest.mark.asyncio
async def test_video_prompt_late_provider_success_is_fenced_and_not_accepted() -> None:
    store = _DurableWaitStore(late_success=True)
    generator = VideoPromptGenerator(store, durable_wait_seconds=0.005, durable_poll_seconds=0.001)

    with pytest.raises(VideoWorkflowUnavailable, match="timed out"):
        await generator._wait_for_durable_job(_scope(), store.job)

    assert store.cancelled == [store.job.job_id]


@pytest.mark.asyncio
async def test_video_prompt_ordinary_success_does_not_cancel() -> None:
    store = _DurableWaitStore(status="succeeded")
    generator = VideoPromptGenerator(store, durable_wait_seconds=0.01, durable_poll_seconds=0.001)

    result = await generator._wait_for_durable_job(_scope(), store.job)

    assert result.status == "succeeded"
    assert store.cancelled == []


@pytest.mark.asyncio
async def test_video_prompt_timeout_is_not_suppressed_by_stuck_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep the test quick while retaining the production bound (the
    # implementation clamps this value to at most one second).
    monkeypatch.setattr(video_module, "_DURABLE_CANCEL_TIMEOUT_SECONDS", 0.02)
    store = _StuckCancelStore()
    generator = VideoPromptGenerator(store, durable_wait_seconds=0.005, durable_poll_seconds=0.001)

    started = asyncio.get_running_loop().time()
    with pytest.raises(VideoWorkflowUnavailable, match="timed out"):
        await generator._wait_for_durable_job(_scope(), store.job)
    elapsed = asyncio.get_running_loop().time() - started

    assert elapsed < 0.5
    assert store.cancelled == [store.job.job_id]


@pytest.mark.asyncio
async def test_video_prompt_cancellation_is_not_suppressed_by_stuck_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_module, "_DURABLE_CANCEL_TIMEOUT_SECONDS", 0.2)
    store = _StuckCancelStore()
    generator = VideoPromptGenerator(store, durable_wait_seconds=0.005, durable_poll_seconds=0.001)
    waiting = asyncio.create_task(generator._wait_for_durable_job(_scope(), store.job))

    await asyncio.wait_for(store.cancel_started.wait(), timeout=0.5)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(waiting, timeout=0.5)

    # Cancellation during the bounded compensation does not trigger a second
    # unbounded store call, and the child is cancelled by the generator.
    assert store.cancelled == [store.job.job_id]


def test_video_model_projection_rejects_opaque_tokens_and_checksums() -> None:
    with pytest.raises(VideoValidationError, match="opaque identifier"):
        video_module._reject_model_opaque({"semantic": "llp_provider_aaaaaaaa"})
    with pytest.raises(VideoValidationError, match="opaque identifier"):
        video_module._reject_model_opaque({"semantic": "a" * 64})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"durable_wait_seconds": math.nan},
        {"durable_wait_seconds": math.inf},
        {"durable_wait_seconds": -math.inf},
        {"durable_poll_seconds": math.nan},
        {"durable_poll_seconds": math.inf},
        {"durable_poll_seconds": -math.inf},
    ],
)
def test_video_prompt_duration_rejects_non_finite_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        VideoPromptGenerator(_DurableWaitStore(), **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"durable_wait_seconds": True}, "finite number"),
        ({"durable_poll_seconds": False}, "finite number"),
        ({"durable_wait_seconds": "1"}, "finite number"),
        ({"durable_poll_seconds": None}, "finite number"),
        ({"durable_wait_seconds": 0}, "safe range"),
        ({"durable_wait_seconds": 901}, "safe range"),
        ({"durable_poll_seconds": 0}, "safe range"),
        ({"durable_poll_seconds": 5.001}, "safe range"),
    ],
)
def test_video_prompt_duration_rejects_invalid_types_and_ranges(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        VideoPromptGenerator(_DurableWaitStore(), **kwargs)
