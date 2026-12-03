"""Synthetic MOSS caption/runtime integration tests.

These tests use only an in-process OpenAI-compatible transport.  They verify
profile selection and lease cleanup without starting llama.cpp or contacting a
remote endpoint.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from generation_studio.local_llm_profiles import DARK_SCARLETT_PROFILE
from generation_studio.moss_caption import (
    MOSS_CAPTION_ARTIFACT_SHA256,
    MOSS_CAPTION_LOOPBACK_BASE_URL,
    MOSS_CAPTION_PROFILE,
    MOSS_CAPTION_PROFILE_REGISTRY,
    MOSS_CAPTION_PROJECTOR_SHA256,
    MOSS_CAPTION_RUNTIME_PROFILE_ID,
    MossCaptionError,
    MossCaptionMetadataProvider,
    OpenAICompatibleMossCaptionProvider,
    build_moss_caption_metadata_provider,
)

try:
    from packages.openai_compatible import OpenAICompatibleClient, OpenAICompatibleConfig
except ImportError:  # installed package layout
    from openai_compatible import OpenAICompatibleClient, OpenAICompatibleConfig  # type: ignore[no-redef]


def _png() -> bytes:
    image = Image.new("RGB", (32, 24), (60, 80, 100))
    target = io.BytesIO()
    image.save(target, format="PNG")
    return target.getvalue()


def _client(handler) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url=MOSS_CAPTION_LOOPBACK_BASE_URL,
            allowed_hosts=("127.0.0.1",),
            allow_loopback_http=True,
            max_attempts=1,
        ),
        transport=httpx.MockTransport(handler),
    )


class FakeRuntime:
    def __init__(self, endpoint: str = MOSS_CAPTION_LOOPBACK_BASE_URL) -> None:
        self.selected: list[str] = []
        self.released = 0
        self.endpoint = endpoint

    async def ensure_ready(self, profile_id: str) -> str:
        self.selected.append(profile_id)
        return self.endpoint

    async def release(self) -> None:
        self.released += 1


@pytest.mark.asyncio
async def test_provider_runtime_timeout_cancels_startup_and_reports_typed_error() -> None:
    class SlowRuntime(FakeRuntime):
        cancelled = False

        async def ensure_ready(self, profile_id: str) -> str:
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled = True
            return self.endpoint

    runtime = SlowRuntime()
    provider = OpenAICompatibleMossCaptionProvider(
        _client(_response), MOSS_CAPTION_PROFILE, runtime_manager=runtime,
        runtime_startup_timeout_seconds=0.01,
    )
    with pytest.raises(MossCaptionError) as caught:
        await provider.caption(_png(), "image/png", prompt="fixture", model_revision=MOSS_CAPTION_PROFILE.model_revision)
    assert caught.value.code == "caption_runtime_timeout"
    assert caught.value.status_code == 504
    assert runtime.cancelled
    assert runtime.released == 0


def _response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": MOSS_CAPTION_RUNTIME_PROFILE_ID,
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {"long": "long", "medium": "medium", "short": "short"}
                        ),
                    }
                }
            ],
        },
        request=request,
    )


def test_builtin_profile_contains_exact_artifact_projector_and_evidence() -> None:
    profile = MOSS_CAPTION_PROFILE_REGISTRY.get(MOSS_CAPTION_RUNTIME_PROFILE_ID)
    assert profile == MOSS_CAPTION_PROFILE
    assert profile is not None
    assert profile.artifact_sha256 == MOSS_CAPTION_ARTIFACT_SHA256
    assert profile.projector_sha256 == MOSS_CAPTION_PROJECTOR_SHA256
    assert profile.artifact_sha256 == DARK_SCARLETT_PROFILE.model_sha256
    assert profile.projector_sha256 == DARK_SCARLETT_PROFILE.mmproj_sha256
    assert profile.license_evidence == "unknown"
    assert profile.smoke_test_evidence == "caption-vlm-acceptance-20261021"


@pytest.mark.asyncio
async def test_provider_selects_vlm_profile_and_sends_image_only_to_loopback() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return _response(request)

    runtime = FakeRuntime()
    provider = OpenAICompatibleMossCaptionProvider(
        _client(handler), MOSS_CAPTION_PROFILE, runtime_manager=runtime
    )
    raw = await provider.caption(
        _png(),
        "image/png",
        prompt="fixed caption prompt",
        model_revision=MOSS_CAPTION_PROFILE.model_revision,
    )

    body = seen["body"]
    assert runtime.selected == [MOSS_CAPTION_RUNTIME_PROFILE_ID]
    assert runtime.released == 1
    assert seen["url"] == f"{MOSS_CAPTION_LOOPBACK_BASE_URL}/chat/completions"
    assert isinstance(body, dict)
    assert body["model"] == MOSS_CAPTION_RUNTIME_PROFILE_ID
    image_url = body["messages"][1]["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/jpeg;base64,")
    base64.b64decode(image_url.split(";base64,", 1)[1])
    assert json.loads(raw) == {"long": "long", "medium": "medium", "short": "short"}


@pytest.mark.asyncio
async def test_provider_reports_runtime_readiness_failure_as_safe_caption_error() -> None:
    class FailedRuntime(FakeRuntime):
        async def ensure_ready(self, profile_id: str) -> str:
            self.selected.append(profile_id)
            raise RuntimeError("private startup detail")

    requests: list[httpx.Request] = []
    runtime = FailedRuntime()
    provider = OpenAICompatibleMossCaptionProvider(
        _client(lambda request: requests.append(request) or _response(request)),
        MOSS_CAPTION_PROFILE,
        runtime_manager=runtime,
    )

    with pytest.raises(MossCaptionError, match="caption_runtime_unavailable") as caught:
        await provider.caption(
            _png(),
            "image/png",
            prompt="fixed caption prompt",
            model_revision=MOSS_CAPTION_PROFILE.model_revision,
        )

    assert caught.value.code == "caption_runtime_unavailable"
    assert "private startup detail" not in str(caught.value)
    assert runtime.selected == [MOSS_CAPTION_RUNTIME_PROFILE_ID]
    assert runtime.released == 0
    assert requests == []


@pytest.mark.asyncio
async def test_provider_releases_lease_after_transport_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "fixture"}, request=request)

    runtime = FakeRuntime()
    provider = OpenAICompatibleMossCaptionProvider(
        _client(handler), MOSS_CAPTION_PROFILE, runtime_manager=runtime
    )
    with pytest.raises(Exception):
        await provider.caption(
            _png(),
            "image/png",
            prompt="fixed caption prompt",
            model_revision=MOSS_CAPTION_PROFILE.model_revision,
        )
    assert runtime.selected == [MOSS_CAPTION_RUNTIME_PROFILE_ID]
    assert runtime.released == 1


@pytest.mark.asyncio
async def test_provider_releases_lease_when_runtime_endpoint_is_rejected() -> None:
    runtime = FakeRuntime("http://192.168.0.10:8091/v1")
    provider = OpenAICompatibleMossCaptionProvider(
        _client(_response), MOSS_CAPTION_PROFILE, runtime_manager=runtime
    )
    with pytest.raises(MossCaptionError, match="caption_runtime_endpoint_invalid"):
        await provider.caption(
            _png(),
            "image/png",
            prompt="fixed caption prompt",
            model_revision=MOSS_CAPTION_PROFILE.model_revision,
        )
    assert runtime.selected == [MOSS_CAPTION_RUNTIME_PROFILE_ID]
    assert runtime.released == 1


@pytest.mark.asyncio
async def test_provider_releases_lease_when_cancelled() -> None:
    started = asyncio.Event()
    unblock = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        await unblock.wait()
        return _response(request)

    runtime = FakeRuntime()
    provider = OpenAICompatibleMossCaptionProvider(
        _client(handler), MOSS_CAPTION_PROFILE, runtime_manager=runtime
    )
    task = asyncio.create_task(
        provider.caption(
            _png(),
            "image/png",
            prompt="fixed caption prompt",
            model_revision=MOSS_CAPTION_PROFILE.model_revision,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(BaseException):
        await task
    assert runtime.selected == [MOSS_CAPTION_RUNTIME_PROFILE_ID]
    assert runtime.released == 1


def test_runtime_backed_provider_rejects_non_loopback_client() -> None:
    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url="https://example.com/v1",
            allowed_hosts=("example.com",),
        ),
        transport=httpx.MockTransport(lambda request: _response(request)),
    )
    with pytest.raises(ValueError, match="loopback"):
        OpenAICompatibleMossCaptionProvider(
            client,
            MOSS_CAPTION_PROFILE,
            runtime_manager=FakeRuntime(),
        )


def test_api_metadata_adapter_never_executes() -> None:
    adapter = MossCaptionMetadataProvider()
    with pytest.raises(MossCaptionError, match="caption_worker_only"):
        asyncio.run(
            adapter.caption(
                _png(),
                "image/png",
                prompt="fixed caption prompt",
                model_revision=MOSS_CAPTION_PROFILE.model_revision,
            )
        )


def test_api_metadata_builder_uses_static_acceptance_without_runtime_start(monkeypatch) -> None:
    config = SimpleNamespace(for_profile=lambda profile_id: SimpleNamespace(profile=profile_id))
    inspected: list[object] = []

    def inspect(profile_config):
        inspected.append(profile_config)
        return SimpleNamespace(configured=True)

    monkeypatch.setattr(
        "generation_studio.local_llm_runtime.LocalLLMAcceptanceStatus.inspect",
        inspect,
    )
    adapter = build_moss_caption_metadata_provider(config)
    assert isinstance(adapter, MossCaptionMetadataProvider)
    assert len(inspected) == 1


def test_text_only_profile_remains_text_only() -> None:
    from generation_studio.local_llm_profiles import get_local_llm_profile

    assert get_local_llm_profile("qwen3.8-27b").image is False
