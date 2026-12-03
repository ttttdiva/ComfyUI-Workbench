"""Bounded ASGI request-body streaming for Studio Asset uploads.

The API must not buffer a video request in RAM or trust a client supplied MIME
header.  ``ASGIUploadService`` consumes the ASGI ``http.request`` receive
callable one chunk at a time, validates limits and magic bytes, hashes the
stream incrementally, and writes it to a caller-owned temporary sink.  The
sink and quota callbacks are deliberately dependency-injected so production
can use a private quarantine/CAS implementation while tests use deterministic
fakes.

This module does not create a path, log a body, or know about FastAPI,
PostgreSQL, ComfyUI, ffmpeg, or AoiTalk.  It only returns safe metadata and a
sink finalization value to the later API/worker integration.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable


# These are the only media signatures understood by this small boundary.  A
# caller may narrow the set in ``UploadPolicy`` but may not add an arbitrary
# ``video/*`` value and thereby turn the header into an authorization signal.
_SUPPORTED_UPLOAD_MIME_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "video/mp4",
        "video/webm",
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/x-wav",
    }
)
_OPAQUE_SUFFIX = r"[A-Za-z0-9_-]{8,160}"
# Quotas are keyed by a server-issued workspace, optionally narrowed to a
# server-issued project.  Delimiters are intentionally fixed; no path,
# arbitrary tenant label, token, or secret can reach a sink factory.
_SCOPE_KEY = re.compile(rf"^wsp_{_OPAQUE_SUFFIX}(?::prj_{_OPAQUE_SUFFIX})?$")
_SECRET_MARKER = re.compile(r"(?:token|secret|password|credential|authorization|cookie|api[_-]?key)", re.I)


def validate_scope_key(value: Any) -> str:
    """Validate the canonical scope key passed to quota/sink boundaries.

    ``scope_key`` is not user content.  It must be a server-issued opaque
    workspace ID (or ``workspace:project`` pair) and is rejected before a
    sink is created.  Keeping this check here prevents a future sink adapter
    from accidentally treating a path or credential as a storage namespace.
    """

    if not isinstance(value, str) or len(value) > 330 or not _SCOPE_KEY.fullmatch(value):
        raise UploadProtocolError
    if _SECRET_MARKER.search(value):
        raise UploadProtocolError
    return value


class UploadStreamError(Exception):
    """Expected, sanitized upload rejection or transport failure."""

    def __init__(self, code: str, message: str, *, status_code: int = 400):
        # Messages are static policy descriptions.  Never interpolate a
        # filename, token, body, filesystem path, or request header value.
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class UploadAborted(UploadStreamError):
    """The client disconnected before sending a complete body."""

    def __init__(self) -> None:
        super().__init__("aborted", "upload was disconnected", status_code=499)


class UploadTimeout(UploadStreamError):
    """The receive, sink, quota, or total upload deadline expired."""

    def __init__(self) -> None:
        super().__init__("timeout", "upload deadline exceeded", status_code=408)


class UploadQuotaExceeded(UploadStreamError):
    """The scope quota callback refused the next byte reservation."""

    def __init__(self) -> None:
        super().__init__("quota_exceeded", "scope upload quota exceeded", status_code=413)


class UploadTooLarge(UploadStreamError):
    """The declared, chunk, or cumulative byte limit was exceeded."""

    def __init__(self, code: str = "total_bytes_exceeded") -> None:
        super().__init__(code, "upload exceeds the configured byte limit", status_code=413)


class UploadMimeError(UploadStreamError):
    """Declared MIME is not allow-listed or disagrees with magic bytes."""

    def __init__(self, code: str = "mime_mismatch") -> None:
        super().__init__(code, "upload MIME type is not accepted", status_code=415)


class UploadProtocolError(UploadStreamError):
    """The ASGI receive stream or sink violated the upload contract."""

    def __init__(self) -> None:
        super().__init__("protocol_error", "invalid upload stream", status_code=400)


def _normalize_mime(value: Any) -> str:
    if not isinstance(value, str):
        raise UploadMimeError("declared_mime_required")
    mime = value.split(";", 1)[0].strip().lower()
    if not mime or "/" not in mime or any(ord(char) < 32 for char in mime):
        raise UploadMimeError("invalid_mime")
    return mime


@dataclass(frozen=True, slots=True)
class UploadPolicy:
    """Hard limits and allowlists for one bounded upload stream."""

    max_total_bytes: int = 2 * 1024 * 1024 * 1024
    max_chunk_bytes: int = 8 * 1024 * 1024
    receive_timeout_seconds: float = 30.0
    total_timeout_seconds: float = 30.0 * 60.0
    allowed_mime_types: frozenset[str] = field(
        default_factory=lambda: frozenset(
            _SUPPORTED_UPLOAD_MIME_TYPES
        )
    )
    require_declared_mime: bool = True
    probe_prefix_bytes: int = 65_540

    def __post_init__(self) -> None:
        if self.max_total_bytes <= 0 or self.max_chunk_bytes <= 0:
            raise ValueError("upload byte limits must be positive")
        if self.max_chunk_bytes > self.max_total_bytes:
            raise ValueError("max_chunk_bytes cannot exceed max_total_bytes")
        if self.receive_timeout_seconds <= 0 or self.total_timeout_seconds <= 0:
            raise ValueError("upload timeouts must be positive")
        if self.probe_prefix_bytes < 16:
            raise ValueError("probe_prefix_bytes must hold the longest magic signature")
        normalized = frozenset(_normalize_mime(item) for item in self.allowed_mime_types)
        if not normalized:
            raise ValueError("at least one upload MIME type is required")
        unsupported = normalized - _SUPPORTED_UPLOAD_MIME_TYPES
        if unsupported:
            # A MIME allowlist is a capability declaration, not a hint.  The
            # boundary must have a corresponding structural probe for every
            # admitted type; unknown video types fail closed at configuration
            # time rather than at the first upload.
            raise ValueError("upload MIME policy contains an unsupported type")
        object.__setattr__(self, "allowed_mime_types", normalized)


DEFAULT_UPLOAD_POLICY = UploadPolicy()


@dataclass(frozen=True, slots=True)
class UploadContext:
    """Non-sensitive context passed to the temporary sink factory."""

    scope_key: str
    declared_mime: str | None


@dataclass(frozen=True, slots=True)
class UploadMetadata:
    """Safe metadata emitted after the complete body passes validation."""

    declared_mime: str | None
    detected_mime: str
    byte_size: int
    checksum: str
    scope_key: str


@dataclass(frozen=True, slots=True)
class UploadResult:
    """Immutable receipt for a successfully finalized temporary sink."""

    metadata: UploadMetadata
    sink_result: Any = None


@runtime_checkable
class UploadSink(Protocol):
    """Caller-owned, streaming temporary sink.

    Implementations must apply their own backpressure in ``write`` and must
    make ``abort`` idempotent.  ``finalize`` is called only after all policy
    checks succeed; it may return a private handle used by the later CAS
    ingest adapter.
    """

    def write(self, chunk: bytes) -> Awaitable[Any] | Any:
        ...

    def finalize(self, metadata: UploadMetadata) -> Awaitable[Any] | Any:
        ...

    def abort(self) -> Awaitable[Any] | Any:
        ...


SinkFactory = Callable[[UploadContext], UploadSink | Awaitable[UploadSink]]
QuotaCallback = Callable[[str, int], bool | None | Awaitable[bool | None]]
ASGIReceive = Callable[[], Awaitable[Mapping[str, Any]]]


def _header_values(headers: Any, name: bytes) -> list[bytes]:
    if not isinstance(headers, Sequence) or isinstance(headers, (str, bytes, bytearray)):
        return []
    values: list[bytes] = []
    for pair in headers:
        if not isinstance(pair, Sequence) or len(pair) != 2:
            continue
        key, value = pair
        if isinstance(key, str):
            key = key.encode("latin-1", "replace")
        if isinstance(value, str):
            value = value.encode("latin-1", "replace")
        if isinstance(key, bytes) and isinstance(value, bytes) and key.lower() == name:
            values.append(value)
    return values


def _content_length(scope: Mapping[str, Any]) -> int | None:
    values = _header_values(scope.get("headers", ()), b"content-length")
    if not values:
        return None
    parsed: list[int] = []
    for raw in values:
        try:
            text = raw.decode("ascii").strip()
            if not re.fullmatch(r"[0-9]+", text):
                raise ValueError
            parsed.append(int(text))
        except (UnicodeDecodeError, ValueError, OverflowError):
            raise UploadProtocolError from None
    if not parsed or any(value != parsed[0] for value in parsed):
        raise UploadProtocolError
    return parsed[0]


def _declared_mime(scope: Mapping[str, Any], explicit: str | None, policy: UploadPolicy) -> str | None:
    values = _header_values(scope.get("headers", ()), b"content-type")
    header_value: str | None = None
    if values:
        try:
            decoded = [value.decode("ascii") for value in values]
        except UnicodeDecodeError:
            raise UploadMimeError("invalid_mime") from None
        if any(item != decoded[0] for item in decoded):
            raise UploadMimeError("conflicting_mime")
        header_value = decoded[0]
    if explicit is not None and header_value is not None:
        if _normalize_mime(explicit) != _normalize_mime(header_value):
            raise UploadMimeError("conflicting_mime")
    if explicit is None and header_value is None:
        if policy.require_declared_mime:
            raise UploadMimeError("declared_mime_required")
        return None
    mime = _normalize_mime(explicit if explicit is not None else header_value)
    if mime not in policy.allowed_mime_types:
        raise UploadMimeError("mime_not_allowed")
    return mime


def _canonical_mime(mime: str) -> str:
    # These aliases are equivalent container labels, not permission
    # expansions.  They keep a declared ``audio/mp3`` from failing a probe
    # that reports the standards-preferred ``audio/mpeg`` label.
    return {"audio/mp3": "audio/mpeg", "audio/x-wav": "audio/wav"}.get(mime, mime)


def _u32_be(value: bytes | bytearray | memoryview, offset: int) -> int:
    return int.from_bytes(value[offset : offset + 4], "big")


def _u32_le(value: bytes | bytearray | memoryview, offset: int) -> int:
    return int.from_bytes(value[offset : offset + 4], "little")


def _png_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    """Check the signature and the first IHDR fields, not just eight bytes."""

    if len(prefix) < 33 or bytes(prefix[:8]) != b"\x89PNG\r\n\x1a\n":
        return False
    if _u32_be(prefix, 8) != 13 or bytes(prefix[12:16]) != b"IHDR":
        return False
    width = _u32_be(prefix, 16)
    height = _u32_be(prefix, 20)
    bit_depth = int(prefix[24])
    colour_type = int(prefix[25])
    # The accepted combinations are the PNG combinations defined by the
    # format.  CRC is intentionally left to a real decoder/ffprobe adapter.
    valid_colour_depths = {
        0: {1, 2, 4, 8, 16},
        2: {8, 16},
        3: {1, 2, 4, 8},
        4: {8, 16},
        6: {8, 16},
    }
    return width > 0 and height > 0 and bit_depth in valid_colour_depths.get(colour_type, set())


def _jpeg_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    """Require SOI and at least one complete, bounded JPEG header segment."""

    if len(prefix) < 8 or bytes(prefix[:2]) != b"\xff\xd8":
        return False
    view = bytes(prefix)
    offset = 2
    while offset < len(view) and view[offset] == 0xFF:
        while offset < len(view) and view[offset] == 0xFF:
            offset += 1
        if offset >= len(view):
            return False
        marker = view[offset]
        offset += 1
        if marker == 0xD9:  # EOI after a valid SOI is enough for a tiny probe.
            return offset >= 4
        if marker == 0xDA:  # SOS has a length but is not a useful tiny probe.
            return False
        if marker in {0x01, *range(0xD0, 0xD8)}:
            return True
        if offset + 2 > len(view):
            return False
        segment_length = int.from_bytes(view[offset : offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(view):
            return False
        if 0xC0 <= marker <= 0xC3 or 0xC5 <= marker <= 0xC7 or 0xC9 <= marker <= 0xCB or 0xCD <= marker <= 0xCF:
            if segment_length < 8:
                return False
            height = int.from_bytes(view[offset + 3 : offset + 5], "big")
            width = int.from_bytes(view[offset + 5 : offset + 7], "big")
            return width > 0 and height > 0
        offset += segment_length
        if offset < len(view) and view[offset] == 0xFF:
            continue
        # A complete non-SOF header is sufficient for a bounded signature
        # check; entropy decoding belongs to the media probe worker.
        return True
    return False


def _webp_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    if len(prefix) < 20 or bytes(prefix[:4]) != b"RIFF" or bytes(prefix[8:12]) != b"WEBP":
        return False
    riff_size = _u32_le(prefix, 4)
    if riff_size < 12 or riff_size > 0xFFFFFFFF - 8:
        return False
    chunk_type = bytes(prefix[12:16])
    if chunk_type not in {b"VP8 ", b"VP8L", b"VP8X"}:
        return False
    chunk_size = _u32_le(prefix, 16)
    if chunk_size <= 0 or chunk_size > 16 * 1024 * 1024:
        return False
    # VP8X has a fixed ten-byte feature/dimension payload; VP8/VP8L need at
    # least one byte beyond their chunk header.  The full decoder remains a
    # worker concern, but a bare four-byte RIFF label is not accepted.
    minimum_payload = 10 if chunk_type == b"VP8X" else 1
    return chunk_size >= minimum_payload and len(prefix) >= 20 + minimum_payload


def _mp4_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    # ISO-BMFF keeps the ``ftyp`` box type at byte offset four.  A size of one
    # is the large-size form and is only valid when its 64-bit size is present.
    if len(prefix) < 16 or bytes(prefix[4:8]) != b"ftyp":
        return False
    box_size = _u32_be(prefix, 0)
    if box_size == 1:
        if len(prefix) < 24:
            return False
        large_size = int.from_bytes(prefix[8:16], "big")
        if large_size < 24 or large_size > 2 * 1024 * 1024 * 1024:
            return False
    elif box_size < 16 or box_size > 16 * 1024 * 1024:
        return False
    major_brand = bytes(prefix[8:12])
    return len(major_brand) == 4 and all(0x20 <= char <= 0x7E for char in major_brand)


def _ebml_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    # The EBML header is a four-byte ID followed by a VINT size and at least
    # one payload byte.  Keep the minimum probe bounded to the smallest valid
    # header (the tests and streaming clients may deliver only this prefix);
    # longer element payloads are still subject to the size/range checks below.
    if len(prefix) < 6 or bytes(prefix[:4]) != b"\x1a\x45\xdf\xa3":
        return False
    first = int(prefix[4])
    if first == 0:
        return False
    mask = 0x80
    width = 1
    while width <= 8 and not first & mask:
        mask >>= 1
        width += 1
    if width > 8 or len(prefix) < 4 + width:
        return False
    value = first & (mask - 1)
    for byte in prefix[5 : 4 + width]:
        value = (value << 8) | int(byte)
    # All-one VINT is an unknown size; it is unsafe for a bounded signature.
    # Require a small amount of the element payload as well, so four magic
    # bytes plus an arbitrary size cannot masquerade as WebM/Matroska.
    return value > 0 and value < (1 << (7 * width)) - 1 and len(prefix) >= 4 + width + min(value, 8)


def _mpeg_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    if len(prefix) < 4 or bytes(prefix[:3]) != b"\x00\x00\x01":
        return False
    return int(prefix[3]) in {0xB3, 0xB8, 0xBA, 0xBB, 0xBD, 0xC0, 0xE0}


def _mp3_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    view = bytes(prefix)
    if view.startswith(b"ID3"):
        if len(view) < 10 or view[3] not in {2, 3, 4} or view[4] == 0xFF or view[5] & 0x1F:
            return False
        return all(not byte & 0x80 for byte in view[6:10])
    if len(view) < 4 or view[0] != 0xFF or (view[1] & 0xE0) != 0xE0:
        return False
    # MPEG frame header: reserved version/layer, bitrate, and sample-rate
    # indices are all rejected.  Full frame decoding remains an ffprobe job.
    version = (view[1] >> 3) & 0x03
    layer = (view[1] >> 1) & 0x03
    bitrate = (view[2] >> 4) & 0x0F
    sample_rate = (view[2] >> 2) & 0x03
    return version != 1 and layer != 0 and bitrate not in {0, 15} and sample_rate != 3


def _wav_signature_is_sane(prefix: bytes | bytearray | memoryview) -> bool:
    if len(prefix) < 20 or bytes(prefix[:4]) != b"RIFF" or bytes(prefix[8:12]) != b"WAVE":
        return False
    riff_size = _u32_le(prefix, 4)
    if riff_size < 16:
        return False
    chunk = bytes(prefix[12:16])
    chunk_size = _u32_le(prefix, 16)
    if chunk == b"fmt ":
        return chunk_size >= 16
    return chunk in {b"JUNK", b"LIST", b"data"} and chunk_size > 0


def _magic_matches(mime: str, prefix: bytes | bytearray | memoryview) -> bool:
    """Return whether prefix has a conservative structural signature for MIME."""

    mime = _canonical_mime(mime)
    if mime == "image/png":
        return _png_signature_is_sane(prefix)
    if mime == "image/jpeg":
        return _jpeg_signature_is_sane(prefix)
    if mime == "image/webp":
        return _webp_signature_is_sane(prefix)
    if mime in {"video/mp4"}:
        return _mp4_signature_is_sane(prefix)
    if mime == "video/webm":
        return _ebml_signature_is_sane(prefix)
    if mime in {"audio/mpeg"}:
        return _mp3_signature_is_sane(prefix)
    if mime == "audio/wav":
        return _wav_signature_is_sane(prefix)
    return False


def _required_probe_bytes(mime: str) -> int:
    if mime == "image/png":
        return 33
    if mime == "image/jpeg":
        # A JPEG may begin with one APP1/EXIF segment whose 16-bit payload is
        # almost 64 KiB.  Do not reject it after seeing only the first eight
        # bytes: wait until one complete bounded header segment can be checked.
        return 65_540
    if mime == "image/webp":
        return 20
    if mime == "video/mp4":
        return 16
    if mime == "video/webm":
        return 8
    if mime in {"audio/mpeg", "audio/mp3"}:
        return 10
    if mime in {"audio/wav", "audio/x-wav"}:
        return 20
    return 16


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _abort_sink(sink: UploadSink | None) -> None:
    if sink is None:
        return
    try:
        # shield prevents task cancellation from interrupting cleanup halfway
        # through a sink's quarantine unlink/close operation.
        await asyncio.shield(_maybe_await(sink.abort()))
    except BaseException:
        # The primary upload error is more useful than a cleanup error, and no
        # sink exception is allowed to leak body/path/secret details.
        return


class ASGIUploadService:
    """Stream one ASGI request into a temporary sink with fail-closed policy."""

    def __init__(
        self,
        policy: UploadPolicy = DEFAULT_UPLOAD_POLICY,
        *,
        sink_factory: SinkFactory,
        quota_callback: QuotaCallback | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy
        self.sink_factory = sink_factory
        self.quota_callback = quota_callback
        self.clock = clock

    async def upload(
        self,
        asgi_scope: Mapping[str, Any],
        receive: ASGIReceive,
        *,
        scope_key: str,
        declared_mime: str | None = None,
    ) -> UploadResult:
        """Consume ``http.request`` messages and finalize the injected sink."""

        if not isinstance(asgi_scope, Mapping) or asgi_scope.get("type", "http") != "http":
            raise UploadProtocolError
        scope_key = validate_scope_key(scope_key)
        policy = self.policy
        content_length = _content_length(asgi_scope)
        if content_length is not None and content_length > policy.max_total_bytes:
            # Reject before creating a sink or calling receive: no oversized
            # body can consume disk/quota merely by advertising a header.
            raise UploadTooLarge("content_length_exceeded")
        mime = _declared_mime(asgi_scope, declared_mime, policy)
        context = UploadContext(scope_key=scope_key, declared_mime=mime)
        sink: UploadSink | None = None
        total = 0
        prefix = bytearray()
        digest = hashlib.sha256()
        started = self.clock()
        try:
            sink = await self._with_timeout(self.sink_factory(context), started)
            if not isinstance(sink, UploadSink):
                # Runtime protocol checks cannot validate every method's exact
                # signature, but they catch accidental raw paths/None sinks.
                raise UploadProtocolError
            while True:
                remaining = self._remaining(started)
                if remaining <= 0:
                    raise UploadTimeout
                try:
                    message = await asyncio.wait_for(receive(), timeout=min(policy.receive_timeout_seconds, remaining))
                except asyncio.TimeoutError:
                    raise UploadTimeout from None
                if not isinstance(message, Mapping):
                    raise UploadProtocolError
                message_type = message.get("type", "http.request")
                if message_type == "http.disconnect":
                    raise UploadAborted
                if message_type != "http.request":
                    raise UploadProtocolError
                raw_chunk = message.get("body", b"")
                if not isinstance(raw_chunk, (bytes, bytearray, memoryview)):
                    raise UploadProtocolError
                # ASGI servers normally provide ``bytes``.  Preserve that
                # object to avoid a second full-chunk copy; conversion is only
                # needed for mutable/foreign buffer implementations.
                chunk = raw_chunk if isinstance(raw_chunk, bytes) else bytes(raw_chunk)
                if len(chunk) > policy.max_chunk_bytes:
                    raise UploadTooLarge("chunk_bytes_exceeded")
                if total + len(chunk) > policy.max_total_bytes:
                    raise UploadTooLarge
                if content_length is not None and total + len(chunk) > content_length:
                    raise UploadProtocolError
                if chunk:
                    if len(prefix) < policy.probe_prefix_bytes:
                        prefix.extend(chunk[: policy.probe_prefix_bytes - len(prefix)])
                    total += len(chunk)
                    digest.update(chunk)
                    if self.quota_callback is not None:
                        allowed = await self._with_timeout(self.quota_callback(scope_key, total), started)
                        if allowed is False:
                            raise UploadQuotaExceeded
                    await self._with_timeout(sink.write(chunk), started)
                    if mime is not None and len(prefix) >= _required_probe_bytes(mime) and not _magic_matches(mime, prefix):
                        raise UploadMimeError
                if not bool(message.get("more_body", False)):
                    break
            if content_length is not None and total != content_length:
                raise UploadProtocolError
            detected_mime = magic_detected_mime(prefix, allowed=policy.allowed_mime_types)
            if total == 0 or detected_mime is None:
                raise UploadMimeError
            if mime is not None and _canonical_mime(mime) != _canonical_mime(detected_mime):
                raise UploadMimeError
            metadata = UploadMetadata(
                declared_mime=mime,
                detected_mime=detected_mime,
                byte_size=total,
                checksum=digest.hexdigest(),
                scope_key=scope_key,
            )
            sink_result = await self._with_timeout(sink.finalize(metadata), started)
            return UploadResult(metadata=metadata, sink_result=sink_result)
        except asyncio.CancelledError:
            await _abort_sink(sink)
            raise
        except UploadStreamError:
            await _abort_sink(sink)
            raise
        except asyncio.TimeoutError:
            await _abort_sink(sink)
            raise UploadTimeout from None
        except Exception:
            await _abort_sink(sink)
            raise UploadProtocolError from None

    def _remaining(self, started: float) -> float:
        return self.policy.total_timeout_seconds - (self.clock() - started)

    async def _with_timeout(self, operation: Awaitable[Any] | Any, started: float) -> Any:
        remaining = self._remaining(started)
        if remaining <= 0:
            raise UploadTimeout
        try:
            return await asyncio.wait_for(_maybe_await(operation), timeout=remaining)
        except asyncio.TimeoutError:
            raise UploadTimeout from None


def magic_detected_mime(prefix: bytes, *, allowed: Sequence[str] | None = None) -> str | None:
    """Return the first allow-listed MIME whose signature matches ``prefix``."""

    candidates = tuple(allowed or DEFAULT_UPLOAD_POLICY.allowed_mime_types)
    order = {
        "image/png": 0,
        "image/jpeg": 1,
        "image/webp": 2,
        "video/mp4": 3,
        "video/webm": 4,
        "audio/mpeg": 5,
        "audio/mp3": 6,
        "audio/wav": 7,
        "audio/x-wav": 8,
    }
    candidates = tuple(sorted(candidates, key=lambda item: order.get(_normalize_mime(item), 99)))
    for value in candidates:
        mime = _normalize_mime(value)
        if _magic_matches(mime, bytes(prefix)):
            return _canonical_mime(mime)
    return None


__all__ = [
    "ASGIReceive",
    "ASGIUploadService",
    "DEFAULT_UPLOAD_POLICY",
    "QuotaCallback",
    "SinkFactory",
    "UploadAborted",
    "UploadContext",
    "UploadMetadata",
    "UploadMimeError",
    "UploadPolicy",
    "UploadProtocolError",
    "UploadQuotaExceeded",
    "UploadResult",
    "UploadSink",
    "UploadStreamError",
    "UploadTimeout",
    "UploadTooLarge",
    "magic_detected_mime",
    "validate_scope_key",
]
