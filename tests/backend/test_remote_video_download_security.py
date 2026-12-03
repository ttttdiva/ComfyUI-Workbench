"""Security contracts for the MiniMax remote-video downloader."""

from __future__ import annotations

import httpcore
import httpx
import pytest

from generation_studio.remote_video import (
    MiniMaxH3V2OutputLocator,
    RemoteVideoDownloadError,
    RemoteVideoDownloadPolicy,
    _pinned_async_http_transport,
    _PinnedAsyncNetworkBackend,
    download_remote_video,
)
from generation_studio.video_media import FAKE_VIDEO_BYTES


@pytest.mark.asyncio
async def test_hostname_resolver_is_called_once_for_injected_client() -> None:
    calls: list[str] = []

    def resolve(host: str) -> tuple[str, ...]:
        calls.append(host)
        return ("93.184.216.34",)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "content-type": "video/mp4",
                "content-length": str(len(FAKE_VIDEO_BYTES)),
            },
            content=FAKE_VIDEO_BYTES,
            request=request,
        )

    policy = RemoteVideoDownloadPolicy(allowed_hosts=frozenset({"media.example.test"}), max_bytes=1024)
    locator = MiniMaxH3V2OutputLocator.from_url("https://media.example.test/clip.mp4")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        downloaded = await download_remote_video(locator, policy=policy, client=client, resolve_host=resolve)
    assert downloaded.data == FAKE_VIDEO_BYTES
    assert calls == ["media.example.test"]


@pytest.mark.asyncio
async def test_private_dns_answer_is_rejected_before_injected_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, request=request)

    def resolve(host: str) -> tuple[str, ...]:
        assert host == "media.example.test"
        return ("127.0.0.1",)

    policy = RemoteVideoDownloadPolicy(allowed_hosts=frozenset({"media.example.test"}), max_bytes=1024)
    locator = MiniMaxH3V2OutputLocator.from_url("https://media.example.test/clip.mp4")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RemoteVideoDownloadError, match="private or reserved"):
            await download_remote_video(locator, policy=policy, client=client, resolve_host=resolve)
    assert requests == []


@pytest.mark.asyncio
async def test_shared_cgnat_dns_answer_is_rejected_before_injected_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, request=request)

    def resolve(host: str) -> tuple[str, ...]:
        assert host == "media.example.test"
        return ("100.64.0.1",)

    policy = RemoteVideoDownloadPolicy(allowed_hosts=frozenset({"media.example.test"}), max_bytes=1024)
    locator = MiniMaxH3V2OutputLocator.from_url("https://media.example.test/clip.mp4")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RemoteVideoDownloadError, match="private or reserved"):
            await download_remote_video(locator, policy=policy, client=client, resolve_host=resolve)
    assert requests == []


class _RecordingStream(httpcore.AsyncNetworkStream):
    def __init__(self, payload: bytes) -> None:
        self._buffer = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: video/mp4\r\n"
            + f"Content-Length: {len(payload)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + payload
        )
        self.writes: list[bytes] = []
        self.sni: str | None = None

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        chunk, self._buffer = self._buffer[:max_bytes], self._buffer[max_bytes:]
        return chunk

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.writes.append(bytes(buffer))

    async def aclose(self) -> None:
        return None

    async def start_tls(
        self,
        ssl_context: object,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> _RecordingStream:
        self.sni = server_hostname
        return self

    def get_extra_info(self, info: str) -> object | None:
        return None


class _RecordingBackend:
    def __init__(self, stream: _RecordingStream) -> None:
        self.stream = stream
        self.calls: list[tuple[str, int]] = []

    async def connect_tcp(
        self,
        host: str,
        port: int,
        *,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: object | None = None,
    ) -> _RecordingStream:
        self.calls.append((host, port))
        return self.stream

    async def connect_unix_socket(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("remote video downloader must not use Unix sockets")

    async def sleep(self, seconds: float) -> None:
        return None


@pytest.mark.asyncio
async def test_pinned_transport_uses_approved_ip_but_original_sni_and_host() -> None:
    stream = _RecordingStream(FAKE_VIDEO_BYTES)
    transport = _pinned_async_http_transport("media.example.test", ("93.184.216.34",))
    pinned_backend = transport._pinned_network_backend  # type: ignore[attr-defined]
    assert isinstance(pinned_backend, _PinnedAsyncNetworkBackend)
    backend = _RecordingBackend(stream)
    pinned_backend._backend = backend

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        response = await client.get("https://media.example.test/clip.mp4")

    assert response.status_code == 200
    assert response.content == FAKE_VIDEO_BYTES
    assert backend.calls == [("93.184.216.34", 443)]
    assert stream.sni == "media.example.test"
    assert b"Host: media.example.test\r\n" in stream.writes[0]


@pytest.mark.asyncio
async def test_pinned_backend_rejects_another_origin() -> None:
    backend = _PinnedAsyncNetworkBackend("media.example.test", ("93.184.216.34",))
    with pytest.raises(httpcore.ConnectError, match="does not match"):
        await backend.connect_tcp("other.example.test", 443)
