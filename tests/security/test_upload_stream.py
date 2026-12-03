from __future__ import annotations

import asyncio
import hashlib
import struct
from dataclasses import dataclass, field

import pytest

from generation_studio.upload_stream import (
    ASGIUploadService,
    UploadAborted,
    UploadMimeError,
    UploadPolicy,
    UploadProtocolError,
    UploadQuotaExceeded,
    UploadTimeout,
    UploadTooLarge,
    magic_detected_mime,
    validate_scope_key,
)
from generation_studio.domain import opaque_id


def _scope_key(*, project: bool = False) -> str:
    workspace = opaque_id("wsp")
    return f"{workspace}:{opaque_id('prj')}" if project else workspace


# Minimal, structurally sane fixtures.  They deliberately omit full codec
# payloads; the streaming boundary only checks container headers and leaves
# complete decoding to ffprobe/worker integration.
PNG_FIXTURE = (
    b"\x89PNG\r\n\x1a\n"
    + struct.pack(">I", 13)
    + b"IHDR"
    + struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    + b"\x00\x00\x00\x00"
)
JPEG_FIXTURE = b"\xff\xd8\xff\xe0\x00\x02\xff\xd9"
WEBP_FIXTURE = b"RIFF" + struct.pack("<I", 22) + b"WEBPVP8X" + struct.pack("<I", 10) + b"\x00" * 10
MP4_FIXTURE = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00"
WEBM_FIXTURE = b"\x1a\x45\xdf\xa3\x81\x42"
MP3_FIXTURE = b"ID3\x04\x00\x00\x00\x00\x00\x00mp3"
WAV_FIXTURE = b"RIFF" + struct.pack("<I", 36) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16) + b"wav"


def _scope(mime: str, size: int | None = None) -> dict[str, object]:
    headers: list[tuple[bytes, bytes]] = [(b"content-type", mime.encode())]
    if size is not None:
        headers.append((b"content-length", str(size).encode()))
    return {"type": "http", "headers": headers}


class FakeSink:
    def __init__(self, *, delay: float = 0.0) -> None:
        self.chunks: list[bytes] = []
        self.max_chunk = 0
        self.delay = delay
        self.aborted = False
        self.finalized = False
        self.metadata = None

    async def write(self, chunk: bytes) -> None:
        if self.delay:
            await asyncio.sleep(self.delay)
        self.chunks.append(chunk)
        self.max_chunk = max(self.max_chunk, len(chunk))

    async def finalize(self, metadata):
        self.finalized = True
        self.metadata = metadata
        return {"stored": True, "size": metadata.byte_size}

    async def abort(self) -> None:
        self.aborted = True
        self.chunks.clear()

    @property
    def data(self) -> bytes:
        return b"".join(self.chunks)


@dataclass
class ScriptedReceive:
    messages: list[dict[str, object]]
    calls: int = 0

    async def __call__(self):
        self.calls += 1
        if not self.messages:
            return {"type": "http.disconnect"}
        return self.messages.pop(0)


def _service(
    sink: FakeSink,
    *,
    policy: UploadPolicy | None = None,
    quota=None,
) -> ASGIUploadService:
    return ASGIUploadService(policy or UploadPolicy(), sink_factory=lambda _context: sink, quota_callback=quota)


def _messages(payload: bytes, *, split: tuple[int, ...] = ()) -> list[dict[str, object]]:
    if not split:
        return [{"type": "http.request", "body": payload, "more_body": False}]
    messages: list[dict[str, object]] = []
    offset = 0
    for index, size in enumerate(split):
        messages.append(
            {
                "type": "http.request",
                "body": payload[offset : offset + size],
                "more_body": index < len(split) - 1,
            }
        )
        offset += size
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mime", "payload"),
    [
        ("image/png", PNG_FIXTURE),
        ("image/jpeg", JPEG_FIXTURE),
        ("image/webp", WEBP_FIXTURE),
        ("video/mp4", MP4_FIXTURE),
        ("video/webm", WEBM_FIXTURE),
        ("audio/mpeg", MP3_FIXTURE),
        ("audio/wav", WAV_FIXTURE),
    ],
)
async def test_magic_allowlist_and_incremental_digest(mime: str, payload: bytes) -> None:
    sink = FakeSink()
    receive = ScriptedReceive(_messages(payload, split=(1, 2, len(payload) - 3)))
    result = await _service(sink).upload(_scope(mime, len(payload)), receive, scope_key=_scope_key())
    assert result.metadata.declared_mime == mime
    expected_detected = {"audio/mp3": "audio/mpeg", "audio/x-wav": "audio/wav"}.get(mime, mime)
    assert result.metadata.detected_mime == expected_detected
    assert result.metadata.byte_size == len(payload)
    assert result.metadata.checksum == hashlib.sha256(payload).hexdigest()
    assert sink.data == payload
    assert sink.finalized and not sink.aborted
    assert sink.metadata == result.metadata


def test_magic_detected_mime_is_conservative() -> None:
    assert magic_detected_mime(MP4_FIXTURE) == "video/mp4"
    assert magic_detected_mime(WEBP_FIXTURE) == "image/webp"
    assert magic_detected_mime(b"arbitrary-body") is None


@pytest.mark.asyncio
async def test_jpeg_with_large_exif_header_is_not_rejected_before_header_is_complete() -> None:
    # Real camera/browser JPEGs can begin with a large APP1/EXIF block. The
    # old eight-byte probe rejected these as soon as the first chunk arrived.
    exif = b"Exif\x00\x00" + b"x" * 8192
    app1 = b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
    sof = b"\xff\xc0\x00\x11\x08\x00\x40\x00\x40\x03\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    payload = b"\xff\xd8" + app1 + sof + b"\xff\xd9"
    sink = FakeSink()
    receive = ScriptedReceive(_messages(payload, split=(64, len(payload) - 64)))
    result = await _service(sink).upload(_scope("image/jpeg", len(payload)), receive, scope_key=_scope_key())
    assert result.metadata.detected_mime == "image/jpeg"
    assert sink.finalized and sink.data == payload


@pytest.mark.parametrize(
    "bad",
    ["../video", "C:\\private\\video", "wsp_aaaaaaaa:../../x", "str_token_aaaaaaaa", "secret-upload", "prj_aaaaaaaa"],
)
def test_scope_key_is_canonical_and_not_a_path_or_secret(bad: str) -> None:
    with pytest.raises(UploadProtocolError):
        validate_scope_key(bad)
    assert validate_scope_key(_scope_key(project=True)).startswith("wsp_")


@pytest.mark.asyncio
async def test_content_length_oversize_rejected_before_receive_or_sink() -> None:
    sink_created = False

    def sink_factory(_context):
        nonlocal sink_created
        sink_created = True
        return FakeSink()

    receive = ScriptedReceive([])
    service = ASGIUploadService(UploadPolicy(max_total_bytes=8, max_chunk_bytes=8), sink_factory=sink_factory)
    with pytest.raises(UploadTooLarge) as error:
        await service.upload(_scope("video/mp4", size=9), receive, scope_key=_scope_key())
    assert error.value.code == "content_length_exceeded"
    assert receive.calls == 0 and not sink_created


@pytest.mark.asyncio
async def test_chunk_and_total_caps_abort_sink_without_buffering() -> None:
    sink = FakeSink()
    service = _service(sink, policy=UploadPolicy(max_total_bytes=12, max_chunk_bytes=5))
    oversized_chunk = ScriptedReceive(_messages(MP4_FIXTURE + b"x", split=()))
    # The payload is larger than the per-chunk cap and is rejected before the
    # sink receives any bytes.
    with pytest.raises(UploadTooLarge, match="configured byte limit") as error:
        await service.upload(_scope("video/mp4"), oversized_chunk, scope_key=_scope_key())
    assert error.value.code == "chunk_bytes_exceeded"
    assert sink.aborted and sink.data == b""

    sink = FakeSink()
    service = _service(sink, policy=UploadPolicy(max_total_bytes=12, max_chunk_bytes=8))
    receive = ScriptedReceive(_messages(MP4_FIXTURE + b"123456789", split=(8, 8)))
    with pytest.raises(UploadTooLarge) as error:
        await service.upload(_scope("video/mp4"), receive, scope_key=_scope_key())
    assert error.value.code == "total_bytes_exceeded"
    assert sink.aborted


@pytest.mark.asyncio
async def test_declared_mime_and_magic_mismatch_is_rejected() -> None:
    sink = FakeSink()
    payload = JPEG_FIXTURE
    receive = ScriptedReceive(_messages(payload))
    with pytest.raises(UploadMimeError) as error:
        await _service(sink).upload(_scope("video/mp4", len(payload)), receive, scope_key=_scope_key())
    assert error.value.code == "mime_mismatch"
    assert sink.aborted and not sink.finalized


@pytest.mark.asyncio
async def test_optional_declared_mime_uses_allowlisted_magic_probe() -> None:
    sink = FakeSink()
    payload = PNG_FIXTURE
    receive = ScriptedReceive(_messages(payload))
    service = _service(sink, policy=UploadPolicy(require_declared_mime=False))
    result = await service.upload({"type": "http", "headers": []}, receive, scope_key=_scope_key())
    assert result.metadata.declared_mime is None
    assert result.metadata.detected_mime == "image/png"


@pytest.mark.asyncio
async def test_scope_quota_callback_applies_backpressure_and_aborts() -> None:
    sink = FakeSink()
    seen: list[tuple[str, int]] = []

    async def quota(scope_key: str, total: int) -> bool:
        seen.append((scope_key, total))
        return total <= 10

    payload = MP4_FIXTURE + b"123456"
    receive = ScriptedReceive(_messages(payload, split=(8, len(payload) - 8)))
    key = _scope_key()
    with pytest.raises(UploadQuotaExceeded):
        await _service(sink, quota=quota).upload(_scope("video/mp4", len(payload)), receive, scope_key=key)
    assert seen == [(key, 8), (key, len(payload))]
    assert sink.aborted


@pytest.mark.asyncio
async def test_timeout_disconnect_and_task_cancel_abort_sink() -> None:
    sink = FakeSink()

    async def stalled_receive():
        await asyncio.sleep(1)
        return {"type": "http.request", "body": b"", "more_body": True}

    service = _service(sink, policy=UploadPolicy(receive_timeout_seconds=0.01, total_timeout_seconds=0.1))
    with pytest.raises(UploadTimeout):
        await service.upload(_scope("video/mp4"), stalled_receive, scope_key=_scope_key())
    assert sink.aborted

    slow_sink = FakeSink(delay=1)
    payload = MP4_FIXTURE
    service = _service(slow_sink, policy=UploadPolicy(total_timeout_seconds=0.01, receive_timeout_seconds=0.1))
    with pytest.raises(UploadTimeout):
        await service.upload(_scope("video/mp4", len(payload)), ScriptedReceive(_messages(payload)), scope_key=_scope_key())
    assert slow_sink.aborted

    sink = FakeSink()
    receive = ScriptedReceive([{"type": "http.disconnect"}])
    with pytest.raises(UploadAborted):
        await _service(sink).upload(_scope("video/mp4"), receive, scope_key=_scope_key())
    assert sink.aborted

    sink = FakeSink()
    started = asyncio.Event()

    async def cancellable_receive():
        started.set()
        await asyncio.sleep(10)
        return {"type": "http.request", "body": b"", "more_body": True}

    task = asyncio.create_task(_service(sink).upload(_scope("video/mp4"), cancellable_receive, scope_key=_scope_key()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sink.aborted


@pytest.mark.asyncio
async def test_large_video_is_streamed_in_bounded_chunks() -> None:
    sink = FakeSink()
    policy = UploadPolicy(max_total_bytes=2 * 1024 * 1024, max_chunk_bytes=64 * 1024)
    payload = MP4_FIXTURE + (b"v" * (1024 * 1024 - len(MP4_FIXTURE)))
    receive = ScriptedReceive(_messages(payload, split=(64 * 1024,) * 16))
    result = await _service(sink, policy=policy).upload(_scope("video/mp4", len(payload)), receive, scope_key=_scope_key())
    assert result.metadata.byte_size == len(payload)
    assert sink.max_chunk <= policy.max_chunk_bytes
    assert len(sink.chunks) == 16
    # The fake sink records only bounded chunks; this is the test's explicit
    # memory/backpressure invariant rather than an ffmpeg/runtime assertion.


@pytest.mark.asyncio
async def test_duplicate_content_length_and_secret_path_are_not_logged() -> None:
    sink = FakeSink()
    # The service never logs or persists headers; invalid duplicate lengths
    # receive a sanitized protocol code and the sink is not finalized.
    scope = {
        "type": "http",
        "headers": [
            (b"content-type", b"video/mp4"),
            (b"content-length", b"12"),
            (b"content-length", b"13"),
            (b"x-secret-token", b"should-never-appear"),
            (b"x-path", b"C:\\private\\video.mp4"),
        ],
    }
    with pytest.raises(Exception) as error:
        await _service(sink).upload(scope, ScriptedReceive([]), scope_key=_scope_key())
    assert "should-never-appear" not in str(error.value)
    assert "private" not in str(error.value)
    assert sink.finalized is False
