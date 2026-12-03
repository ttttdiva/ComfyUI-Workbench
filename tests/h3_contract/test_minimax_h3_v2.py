"""MiniMax H3 V2 transport hardening contracts.

These tests exercise only the typed provider boundary.  Durable Run/lease
state and worker lifecycle tests live in the backend/video suites.
"""

from __future__ import annotations

import httpx
import pytest

from generation_studio.minimax_h3_v2 import (
    MiniMaxH3V2Client,
    MiniMaxH3V2OutputLocator,
    MiniMaxH3V2TransportError,
    MiniMaxH3V2Task,
    MiniMaxH3V2TaskStatus,
)
from generation_studio.remote_video import (
    FakeMiniMaxH3V2Provider,
    MiniMaxH3V2Provider,
    MiniMaxH3V2ProviderConfig,
    RemoteVideoDownloadError,
    RemoteVideoDownloadPolicy,
    RemoteVideoOutputReference,
    RemoteVideoProviderRegistry,
    download_remote_video,
    output_reference_from_query,
)
from generation_studio.video_media import FAKE_VIDEO_BYTES


def test_task_status_is_closed_and_terminal_output_is_explicit() -> None:
    task = MiniMaxH3V2Task(
        id="task_1",
        status="success",
        output={
            "locator": {
                "kind": "file_id",
                "value": "file_1",
                "mime_type": "video/mp4",
            }
        },
    )
    assert task.status == "success"
    assert task.normalized_status is MiniMaxH3V2TaskStatus.SUCCEEDED
    assert task.output_locator is not None
    assert task.output_locator.file_id == "file_1"

    with pytest.raises(ValueError):
        MiniMaxH3V2Task(id="task_2", status="provider-added-state")


def test_success_without_typed_locator_fails_closed() -> None:
    task = MiniMaxH3V2Task(id="task_3", status="succeeded")
    with pytest.raises(MiniMaxH3V2TransportError, match="output locator"):
        _ = task.output_locator


@pytest.mark.asyncio
async def test_query_accepts_official_h3_v2_generation_video_content_url() -> None:
    signed_url = "https://media.example.test/clip.mp4?sig=ephemeral-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task_official",
                    "status": "succeeded",
                    "model": "MiniMax-H3",
                    "task_type": "generation",
                    "modality": "video",
                    "content": {"url": signed_url},
                }
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        response = await transport.query("task_official")

    assert response.task.normalized_status is MiniMaxH3V2TaskStatus.SUCCEEDED
    assert response.task.output_locator is not None
    assert response.task.output_locator.url == signed_url
    assert response.task.content is None
    # The ephemeral URL is usable by the provider adapter but cannot leak via
    # the durable projection or the task repr.
    assert signed_url not in repr(response.task)
    assert signed_url not in repr(response.task.durable_projection())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        {"download_url": "https://media.example.test/download.mp4"},
        {"result": {"url": "https://media.example.test/nested.mp4"}},
        {"prompt": "https://media.example.test/prompt.mp4"},
        {"url": ""},
    ],
)
async def test_query_does_not_promote_generic_content_to_output(content: dict[str, object]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task_generic",
                    "status": "succeeded",
                    "model": "MiniMax-H3",
                    "task_type": "generation",
                    "modality": "video",
                    "content": content,
                }
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="output locator"):
            await transport.query("task_generic")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["success", "succeed", "complete", "completed"])
async def test_query_rejects_success_alias_for_raw_terminal_output(status: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task_success_alias",
                    "status": status,
                    "model": "MiniMax-H3",
                    "task_type": "generation",
                    "modality": "video",
                    "content": {"url": "https://media.example.test/clip.mp4"},
                }
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="official succeeded"):
            await transport.query("task_success_alias")


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["output", "terminal_output", "output_locator"])
async def test_query_rejects_internal_output_alias_from_raw_provider(field: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task_internal_output",
                    "status": "succeeded",
                    "model": "MiniMax-H3",
                    "task_type": "generation",
                    "modality": "video",
                    field: {"locator": {"url": "https://media.example.test/clip.mp4"}},
                }
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="output locator"):
            await transport.query("task_internal_output")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"url": "https://media.example.test/other.mp4"},
        {"download_url": "https://media.example.test/other.mp4"},
        {"file_id": "other-file"},
        {"result": {"url": "https://media.example.test/nested.mp4"}},
        {"data": {"download_url": "https://media.example.test/nested.mp4"}},
    ],
)
async def test_query_rejects_mixed_untyped_output_with_official_content(extra: dict[str, object]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        task = {
            "id": "task_mixed_output",
            "status": "succeeded",
            "model": "MiniMax-H3",
            "task_type": "generation",
            "modality": "video",
            "content": {"url": "https://media.example.test/clip.mp4"},
            **extra,
        }
        return httpx.Response(200, json={"task": task}, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="output locator"):
            await transport.query("task_mixed_output")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"url": "https://media.example.test/root.mp4"},
        {"file_id": "file_root"},
        {"result": {"url": "https://media.example.test/nested.mp4"}},
    ],
)
async def test_query_rejects_root_or_nested_locator_shapes(extra: dict[str, object]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task_root_locator",
                    "status": "succeeded",
                    "model": "MiniMax-H3",
                    "task_type": "generation",
                    "modality": "video",
                    **extra,
                }
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="output locator"):
            await transport.query("task_root_locator")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [
        {"model": "Other-Model", "task_type": "generation", "modality": "video"},
        {"model": "MiniMax-H3", "task_type": "reference", "modality": "video"},
        {"model": "MiniMax-H3", "task_type": "generation", "modality": "image"},
        {"model": "MiniMax-H3", "task_type": "generation"},
    ],
)
async def test_query_rejects_success_output_with_wrong_model_task_type_or_modality(
    metadata: dict[str, str],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task_metadata",
                    "status": "succeeded",
                    **metadata,
                    "content": {"url": "https://media.example.test/clip.mp4"},
                }
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="metadata"):
            await transport.query("task_metadata")


@pytest.mark.asyncio
async def test_query_running_normalizes_to_processing_without_output() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task_running",
                    "status": "running",
                    "model": "MiniMax-H3",
                    "task_type": "generation",
                    "modality": "video",
                }
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        response = await transport.query("task_running")

    assert response.task.normalized_status is MiniMaxH3V2TaskStatus.PROCESSING
    assert response.task.output is None
    assert response.task.output_locator is None


@pytest.mark.asyncio
async def test_query_rejects_generic_terminal_content_shape() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"task": {"id": "task_bad", "status": "succeeded", "content": {"url": "https://x"}}},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="output locator"):
            await transport.query("task_bad")


@pytest.mark.asyncio
async def test_transport_connection_errors_are_typed_for_bounded_backoff() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        with pytest.raises(MiniMaxH3V2TransportError, match="transport") as error:
            await transport.query("task_offline")
        assert error.value.retryable is True


def test_durable_projection_never_contains_raw_signed_url() -> None:
    locator = MiniMaxH3V2OutputLocator.from_url("https://media.example.test/clip.mp4?sig=secret")
    reference = RemoteVideoOutputReference("minimax_api_v2", "minimax_h3_v2", "task_4", locator)
    durable = reference.durable_projection()
    assert "media.example.test" not in repr(durable)
    assert "sig=secret" not in repr(durable)
    assert len(durable["output"]["url_sha256"]) == 64
    task = MiniMaxH3V2Task(
        id="task_4",
        status="success",
        output={"locator": {"kind": "url", "value": locator.value}},
    )
    assert "sig=secret" not in repr(task.durable_projection())


@pytest.mark.asyncio
async def test_bounded_https_download_allowlist_redirect_mime_and_magic() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "video/mp4", "content-length": str(len(FAKE_VIDEO_BYTES))},
            content=FAKE_VIDEO_BYTES,
            request=request,
        )

    transport = httpx.MockTransport(handler)
    policy = RemoteVideoDownloadPolicy(allowed_hosts=frozenset({"media.example.test"}), max_bytes=1024)
    locator = MiniMaxH3V2OutputLocator.from_url("https://media.example.test/clip.mp4")
    async with httpx.AsyncClient(transport=transport) as client:
        result = await download_remote_video(locator, policy=policy, client=client)
    assert result.data == FAKE_VIDEO_BYTES
    assert result.mime_type == "video/mp4"

    with pytest.raises(RemoteVideoDownloadError, match="allow-listed"):
        async with httpx.AsyncClient(transport=transport) as client:
            await download_remote_video(
                MiniMaxH3V2OutputLocator.from_url("https://other.example.test/clip.mp4"),
                policy=policy,
                client=client,
            )


@pytest.mark.asyncio
async def test_download_rejects_redirect_and_oversize_without_following() -> None:
    def redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://media.example.test/next.mp4"}, request=request)

    policy = RemoteVideoDownloadPolicy(allowed_hosts=frozenset({"media.example.test"}), max_bytes=1024)
    locator = MiniMaxH3V2OutputLocator.from_url("https://media.example.test/clip.mp4")
    async with httpx.AsyncClient(transport=httpx.MockTransport(redirect)) as client:
        with pytest.raises(RemoteVideoDownloadError, match="redirect"):
            await download_remote_video(locator, policy=policy, client=client)

    def too_large(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "video/mp4", "content-length": "2048"},
            content=FAKE_VIDEO_BYTES,
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(too_large)) as client:
        with pytest.raises(RemoteVideoDownloadError, match="byte limit"):
            await download_remote_video(locator, policy=policy, client=client)


@pytest.mark.asyncio
async def test_fake_provider_protocol_and_registry_are_exact() -> None:
    provider = FakeMiniMaxH3V2Provider(statuses=("processing", "success"))
    registry = RemoteVideoProviderRegistry(provider)
    assert registry.resolve("minimax_api_v2", "minimax_h3_v2") is provider
    request = {
        "duration": 4,
        "ratio": "16:9",
        "content": [{"type": "text", "text": "test"}],
    }
    from generation_studio.minimax_h3_v2 import MiniMaxH3V2Request

    typed = MiniMaxH3V2Request.model_validate(request)
    submitted = await provider.submit(typed)
    queried = await provider.query(submitted.task_id)
    assert queried.normalized_status is MiniMaxH3V2TaskStatus.PROCESSING
    queried = await provider.query(submitted.task_id)
    reference = output_reference_from_query(queried)
    assert reference.task_id == submitted.task_id


@pytest.mark.asyncio
async def test_provider_wrapper_reuses_injected_http_client_for_downloads() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.startswith("/v2/query"):
            return httpx.Response(
                200,
                json={
                    "task": {
                        "id": "task_wrap",
                        "status": "succeeded",
                        "model": "MiniMax-H3",
                        "task_type": "generation",
                        "modality": "video",
                        "content": {"url": "https://media.example.test/clip.mp4"},
                    }
                },
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "video/mp4", "content-length": str(len(FAKE_VIDEO_BYTES))},
            content=FAKE_VIDEO_BYTES,
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.example") as client:
        typed_client = MiniMaxH3V2Client("https://api.example", "secret", client=client)
        provider = MiniMaxH3V2Provider(
            MiniMaxH3V2ProviderConfig(
                base_url="https://api.example",
                api_key="secret",
                download_policy=RemoteVideoDownloadPolicy(
                    allowed_hosts=frozenset({"media.example.test"}),
                    max_bytes=1024,
                ),
            ),
            client=typed_client,
        )
        response = await provider.query("task_wrap")
        downloaded = await provider.download(response.output_locator)  # type: ignore[arg-type]
    assert downloaded.data == FAKE_VIDEO_BYTES
    assert requests[-1].url.host == "media.example.test"
