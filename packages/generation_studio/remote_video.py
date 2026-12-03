"""Worker-owned MiniMax H3 V2 remote-video transport boundary.

This module intentionally stops at the provider transport boundary.  It does
not know about Runs, leases, SQLAlchemy, Canvas, or filesystem paths.  A
worker may use :class:`MiniMaxH3V2ProviderProtocol` to submit/query a typed
MiniMax request and fetch one verified video.  Durable Run state should use
the ``durable_projection`` methods below; signed/raw output URLs are
ephemeral credentials and must never be persisted in a request, manifest,
event, or log.

The default HTTP downloader is conservative by design:

* HTTPS and an explicit, server-owned hostname allowlist are required;
* userinfo, redirects, private/link-local IP literals, and obvious local
  hostnames are rejected;
* Content-Length and streamed byte limits are enforced;
* response MIME is an allow-listed video type and must match the typed
  locator; and
* a bounded MP4/WebM/Matroska/Ogg/MPEG magic check runs before bytes leave the
  adapter.

Tests can inject an ``httpx.AsyncClient``/MockTransport into
``download_remote_video`` or a fake provider implementing the protocol.  No
MiniMax credential is accepted by API/UI callers; ``MiniMaxH3V2Provider`` is
constructed by worker configuration only.
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import re
import socket
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx

from .minimax_h3_v2 import (
    MINIMAX_H3_V2_MODEL_ID,
    MINIMAX_H3_V2_PROVIDER_ID,
    MiniMaxH3V2Client,
    MiniMaxH3V2OutputLocator,
    MiniMaxH3V2QueryResponse,
    MiniMaxH3V2Request,
    MiniMaxH3V2SubmitResponse,
    MiniMaxH3V2Task,
    MiniMaxH3V2TaskOutput,
    MiniMaxH3V2TaskStatus,
    normalize_minimax_h3_v2_status,
)


REMOTE_VIDEO_DEFAULT_MAX_BYTES = 2 * 1024 * 1024 * 1024
REMOTE_VIDEO_DEFAULT_TIMEOUT_SECONDS = 120.0
REMOTE_VIDEO_DEFAULT_CHUNK_BYTES = 64 * 1024
REMOTE_VIDEO_DOWNLOAD_MAX_REDIRECTS = 0
REMOTE_VIDEO_OUTPUT_MIME_TYPES = frozenset(
    {
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "video/x-matroska",
        "video/ogg",
        "video/mpeg",
    }
)

_SAFE_PROVIDER_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}$")
_SAFE_TASK_TOKEN = re.compile(r"^[A-Za-z0-9_-]{1,256}$")
_SECRET_MARKER = re.compile(
    r"(?:token|secret|password|credential|authorization|cookie|api[_-]?key)",
    re.IGNORECASE,
)
_LOCAL_HOST_NAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "local",
        "internal",
        "lan",
    }
)
_LOCAL_HOST_SUFFIXES = (".localhost", ".runtime", ".internal", ".lan", ".home.arpa")


class RemoteVideoError(ValueError):
    """Expected provider-reference, policy, or download validation error."""


class RemoteVideoProtocolError(RemoteVideoError):
    """Provider returned an unknown or malformed protocol response."""


class RemoteVideoDownloadError(RemoteVideoError):
    """A remote output could not be downloaded under the safety policy."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _normalise_mime(value: Any) -> str:
    if not isinstance(value, str):
        raise RemoteVideoDownloadError("remote video MIME is missing")
    mime = value.split(";", 1)[0].strip().lower()
    if mime not in REMOTE_VIDEO_OUTPUT_MIME_TYPES:
        raise RemoteVideoDownloadError("remote video MIME is not allow-listed")
    return mime


def _safe_provider_part(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SAFE_PROVIDER_TOKEN.fullmatch(value):
        raise RemoteVideoProtocolError(f"remote video {name} is invalid")
    if ".." in value or "//" in value or value.endswith("/") or _SECRET_MARKER.search(value):
        raise RemoteVideoProtocolError(f"remote video {name} is invalid")
    return value


def _safe_task_id(value: Any) -> str:
    if not isinstance(value, str) or not _SAFE_TASK_TOKEN.fullmatch(value):
        raise RemoteVideoProtocolError("remote video task ID is invalid")
    return value


@dataclass(frozen=True, slots=True)
class RemoteVideoOutputReference:
    """Provider-neutral, ephemeral output identity.

    ``locator`` may contain a signed URL while a task is being reconciled, but
    :meth:`durable_projection` strips that value.  Persist only the returned
    projection (or the task ID itself); pass the in-memory reference directly
    to a worker-owned provider adapter for download.
    """

    provider_id: str
    model_id: str
    task_id: str
    locator: MiniMaxH3V2OutputLocator = field(repr=False)

    def __post_init__(self) -> None:
        _safe_provider_part(self.provider_id, "provider_id")
        _safe_provider_part(self.model_id, "model_id")
        _safe_task_id(self.task_id)
        if not isinstance(self.locator, MiniMaxH3V2OutputLocator):
            raise RemoteVideoProtocolError("remote video output locator is not typed")

    @property
    def output_locator(self) -> MiniMaxH3V2OutputLocator:
        return self.locator

    @property
    def mime_type(self) -> str:
        return self.locator.mime_type

    def durable_projection(self) -> dict[str, Any]:
        """Return an immutable, raw-URL-free observation for durable state."""

        return {
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "provider_task_id": self.task_id,
            "output": self.locator.durable_projection(),
        }

    to_durable_projection = durable_projection

    def __repr__(self) -> str:
        return (
            "RemoteVideoOutputReference("
            f"provider_id={self.provider_id!r}, model_id={self.model_id!r}, "
            f"task_id={self.task_id!r}, locator=<redacted>)"
        )


def output_reference_from_query(
    response: MiniMaxH3V2QueryResponse,
    *,
    provider_id: str = MINIMAX_H3_V2_PROVIDER_ID,
    model_id: str = MINIMAX_H3_V2_MODEL_ID,
) -> RemoteVideoOutputReference:
    """Create a neutral reference from a typed terminal query response.

    Processing/queued responses and successful responses without the explicit
    ``output.locator`` envelope are rejected.  No fallback inspection of the
    provider's generic ``content`` map is performed.
    """

    if not isinstance(response, MiniMaxH3V2QueryResponse):
        raise RemoteVideoProtocolError("remote video query response is not typed")
    if response.normalized_status != MiniMaxH3V2TaskStatus.SUCCEEDED:
        raise RemoteVideoProtocolError("remote video output is available only for success")
    locator = response.output_locator
    if locator is None:
        raise RemoteVideoProtocolError("remote video terminal response has no output locator")
    return RemoteVideoOutputReference(
        provider_id=_safe_provider_part(provider_id, "provider_id"),
        model_id=_safe_provider_part(model_id, "model_id"),
        task_id=_safe_task_id(response.task_id),
        locator=locator,
    )


@dataclass(frozen=True, slots=True)
class RemoteVideoDownloadPolicy:
    """Server-owned policy applied before fetching provider output bytes."""

    allowed_hosts: frozenset[str] = frozenset()
    max_bytes: int = REMOTE_VIDEO_DEFAULT_MAX_BYTES
    timeout_seconds: float = REMOTE_VIDEO_DEFAULT_TIMEOUT_SECONDS
    chunk_bytes: int = REMOTE_VIDEO_DEFAULT_CHUNK_BYTES
    require_https: bool = True
    reject_private_addresses: bool = True
    allowed_mime_types: frozenset[str] = REMOTE_VIDEO_OUTPUT_MIME_TYPES

    def __post_init__(self) -> None:
        hosts: set[str] = set()
        for raw in self.allowed_hosts:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("remote video download allowlist contains an invalid host")
            host = raw.strip().lower().rstrip(".")
            if (
                "/" in host
                or "@" in host
                or ".." in host
                or any(char.isspace() for char in host)
            ):
                raise ValueError("remote video download allowlist contains an invalid host")
            try:
                # Keep literal IPs canonical; hostnames are left lower-case.
                host = str(ipaddress.ip_address(host))
            except ValueError:
                if not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]{0,252}[a-z0-9])?", host):
                    raise ValueError("remote video download allowlist contains an invalid host") from None
            hosts.add(host)
        object.__setattr__(self, "allowed_hosts", frozenset(hosts))
        if type(self.max_bytes) is not int or self.max_bytes <= 0:
            raise ValueError("remote video download max_bytes must be positive")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)):
            raise ValueError("remote video download timeout is invalid")
        if not math.isfinite(float(self.timeout_seconds)) or self.timeout_seconds <= 0:
            raise ValueError("remote video download timeout must be positive")
        if type(self.chunk_bytes) is not int or self.chunk_bytes <= 0 or self.chunk_bytes > 4 * 1024 * 1024:
            raise ValueError("remote video download chunk_bytes is invalid")
        if not isinstance(self.require_https, bool) or not isinstance(self.reject_private_addresses, bool):
            raise ValueError("remote video download flags must be booleans")
        mime = frozenset(_normalise_mime(value) for value in self.allowed_mime_types)
        if not mime:
            raise ValueError("remote video download MIME allowlist must not be empty")
        object.__setattr__(self, "allowed_mime_types", mime)


@dataclass(frozen=True, slots=True)
class RemoteVideoDownloadedVideo:
    """Bounded, magic-checked bytes returned by a provider adapter."""

    data: bytes
    mime_type: str
    checksum: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes) or not self.data:
            raise RemoteVideoDownloadError("remote video bytes are empty")
        mime = _normalise_mime(self.mime_type)
        if not _video_magic_is_sane(mime, self.data):
            raise RemoteVideoDownloadError("remote video output magic does not match its MIME")
        object.__setattr__(self, "mime_type", mime)
        object.__setattr__(self, "checksum", hashlib.sha256(self.data).hexdigest())

    @property
    def byte_size(self) -> int:
        return len(self.data)

    # ``bytes`` makes the adapter ergonomic for worker code while retaining a
    # typed receipt for callers that need MIME/checksum metadata.
    def __bytes__(self) -> bytes:
        return self.data


def coerce_remote_video_download(
    value: RemoteVideoDownloadedVideo | bytes | bytearray | memoryview,
    *,
    locator: MiniMaxH3V2OutputLocator,
) -> RemoteVideoDownloadedVideo:
    """Normalize injected provider bytes through the same MIME/magic seam.

    Production adapters should return :class:`RemoteVideoDownloadedVideo`,
    while tiny lifecycle fakes often return raw bytes.  Accepting that one
    explicit shape keeps tests ergonomic without allowing mappings, paths, or
    arbitrary provider payloads across the worker boundary.
    """

    if isinstance(value, RemoteVideoDownloadedVideo):
        if value.mime_type != locator.mime_type:
            raise RemoteVideoDownloadError("remote video provider MIME does not match locator")
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        payload = value if isinstance(value, bytes) else bytes(value)
        return RemoteVideoDownloadedVideo(payload, locator.mime_type)
    raise RemoteVideoDownloadError("remote video provider returned an invalid download value")


def _video_magic_is_sane(mime_type: str, payload: bytes) -> bool:
    """Perform a bounded container signature check without decoding media."""

    mime = _normalise_mime(mime_type)
    if mime in {"video/mp4", "video/quicktime"}:
        if len(payload) < 16 or payload[4:8] != b"ftyp":
            return False
        box_size = int.from_bytes(payload[:4], "big")
        if box_size == 1:
            if len(payload) < 24:
                return False
            large_size = int.from_bytes(payload[8:16], "big")
            if large_size < 24 or large_size > len(payload):
                return False
        elif box_size < 16 or box_size > len(payload):
            return False
        return all(0x20 <= byte <= 0x7E for byte in payload[8:12])
    if mime in {"video/webm", "video/x-matroska"}:
        if len(payload) < 6 or payload[:4] != b"\x1a\x45\xdf\xa3":
            return False
        first = payload[4]
        if first == 0:
            return False
        mask = 0x80
        width = 1
        while width <= 8 and not first & mask:
            mask >>= 1
            width += 1
        if width > 8 or len(payload) < 4 + width:
            return False
        value = first & (mask - 1)
        for byte in payload[5 : 4 + width]:
            value = (value << 8) | byte
        return value > 0 and value < (1 << (7 * width)) - 1 and len(payload) >= 4 + width + min(value, 8)
    if mime == "video/ogg":
        return len(payload) >= 27 and payload[:4] == b"OggS" and payload[4] == 0 and len(payload) >= 27 + payload[26]
    if mime == "video/mpeg":
        return len(payload) >= 8 and payload[:3] == b"\x00\x00\x01" and payload[3] in {
            0xB3,
            0xB8,
            0xBA,
            0xBB,
            0xBD,
            0xC0,
            0xE0,
        }
    return False


def _is_non_public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether an address must not be used for provider output bytes.

    ``is_private`` alone is not sufficient here: loopback, link-local,
    reserved, multicast, and unspecified ranges must all be rejected before a
    worker opens a socket.  Keeping this predicate in one place also ensures
    that DNS answers and literal hosts follow the same policy.
    """

    return (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
        # RFC 6598 shared/CGNAT space (100.64.0.0/10) is neither
        # ``is_private`` nor ``is_reserved`` in Python's ipaddress module,
        # but it is not a globally routable provider endpoint.  Requiring
        # ``is_global`` also rejects other non-public special-purpose ranges
        # before the pinned transport opens a socket.
        or not address.is_global
    )


def _resolve_public_addresses(
    host: str,
    *,
    resolve_host: Callable[[str], Iterable[str]] | None = None,
) -> tuple[str, ...]:
    """Resolve an output hostname exactly once and return canonical IPs.

    The returned addresses are an immutable, already-validated snapshot.  The
    production transport consumes that snapshot directly instead of handing
    the hostname back to an HTTP client's resolver (the DNS TOCTOU boundary we
    explicitly avoid).  A resolver can be injected for deterministic tests;
    otherwise ``getaddrinfo`` is called once with no service lookup.
    """

    try:
        raw_addresses = (
            tuple(resolve_host(host))
            if resolve_host is not None
            else tuple(str(info[4][0]) for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM))
        )
    except Exception as exc:
        raise RemoteVideoDownloadError("remote video output host could not be resolved safely") from exc
    if not raw_addresses:
        raise RemoteVideoDownloadError("remote video output host has no public address")
    addresses: list[str] = []
    for raw_address in raw_addresses:
        try:
            resolved_address = ipaddress.ip_address(str(raw_address))
        except ValueError as exc:
            raise RemoteVideoDownloadError("remote video output resolver returned an invalid address") from exc
        if _is_non_public_address(resolved_address):
            raise RemoteVideoDownloadError("remote video output resolves to a private or reserved address")
        canonical = str(resolved_address)
        if canonical not in addresses:
            addresses.append(canonical)
    if not addresses:
        raise RemoteVideoDownloadError("remote video output host has no public address")
    return tuple(addresses)


def _resolved_download_addresses(
    url: str,
    policy: RemoteVideoDownloadPolicy,
    *,
    resolve_host: Callable[[str], Iterable[str]] | None = None,
    resolve_dns: bool = False,
) -> tuple[str, ...]:
    """Return the approved connect targets for a previously validated URL."""

    try:
        hostname = urlsplit(url).hostname
    except ValueError as exc:  # pragma: no cover - URL was validated already
        raise RemoteVideoDownloadError("remote video output URL is invalid") from exc
    if not hostname:
        raise RemoteVideoDownloadError("remote video output URL host is invalid")
    host = hostname.lower().rstrip(".")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None:
        if policy.reject_private_addresses and _is_non_public_address(address):
            raise RemoteVideoDownloadError("remote video output address is private or reserved")
        return (str(address),)
    if not policy.reject_private_addresses or (resolve_host is None and not resolve_dns):
        return ()
    return _resolve_public_addresses(host, resolve_host=resolve_host)


class _PinnedAsyncNetworkBackend:
    """httpcore backend that connects only to a validated address snapshot.

    ``httpcore.AsyncHTTPConnection`` keeps the original URL origin when it
    calls this backend and later performs TLS, so replacing only the TCP
    destination preserves both the original SNI and HTTP ``Host`` header.
    The backend never receives a hostname from a resolver after construction;
    every destination is one of the public addresses returned by the single
    preflight lookup in :func:`download_remote_video`.
    """

    def __init__(self, hostname: str, addresses: tuple[str, ...]) -> None:
        from httpcore._backends.auto import AutoBackend

        if not addresses:
            raise ValueError("pinned remote video backend requires an address")
        self._hostname = hostname.lower().rstrip(".")
        self._addresses = addresses
        self._backend = AutoBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        *,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> Any:
        import httpcore

        # The URL origin must remain the allow-listed hostname.  If a caller
        # somehow routes a different origin through this transport, fail
        # closed rather than connecting to the approved IP for that origin.
        if host.lower().rstrip(".") != self._hostname:
            raise httpcore.ConnectError("pinned remote video host does not match URL origin")
        last_error: Exception | None = None
        for address in self._addresses:
            try:
                # ``address`` is always an IP literal, so AnyIO/httpcore does
                # not perform another DNS lookup.  TLS SNI is applied later by
                # httpcore using the original hostname.
                return await self._backend.connect_tcp(
                    address,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.NetworkError, OSError, TimeoutError) as exc:
                last_error = exc
        if last_error is not None:
            if isinstance(last_error, httpcore.ConnectTimeout):
                raise last_error
            raise httpcore.ConnectError("pinned remote video connection failed") from last_error
        raise httpcore.ConnectError("pinned remote video connection failed")

    async def connect_unix_socket(
        self,
        path: str,
        *,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> Any:  # pragma: no cover - URL policy never permits UDS
        return await self._backend.connect_unix_socket(
            path,
            timeout=timeout,
            socket_options=socket_options,
        )

    async def sleep(self, seconds: float) -> None:
        await self._backend.sleep(seconds)


def _pinned_async_http_transport(hostname: str, addresses: tuple[str, ...]) -> httpx.AsyncHTTPTransport:
    """Build an httpx transport whose TCP target is the approved IP set.

    ``httpx`` intentionally does not expose a resolver hook.  Its supported
    transport is backed by httpcore, however, so we replace the no-proxy
    connection pool with the same pool configured with the small backend
    above.  This keeps httpx streaming/error semantics while preserving the
    original hostname for TLS SNI and the HTTP ``Host`` header.
    """

    import httpcore

    limits = httpx.Limits(max_connections=1, max_keepalive_connections=0, keepalive_expiry=0.0)
    transport = httpx.AsyncHTTPTransport(
        verify=True,
        trust_env=False,
        http1=True,
        http2=False,
        limits=limits,
        proxy=None,
        retries=0,
    )
    # The constructor has already created a correctly configured SSL context
    # (including platform CA handling).  Reuse it on the replacement pool.
    old_pool = transport._pool  # type: ignore[attr-defined]
    ssl_context = getattr(old_pool, "_ssl_context", None)
    backend = _PinnedAsyncNetworkBackend(hostname, addresses)
    transport._pool = httpcore.AsyncConnectionPool(  # type: ignore[attr-defined]
        ssl_context=ssl_context,
        max_connections=limits.max_connections,
        max_keepalive_connections=limits.max_keepalive_connections,
        keepalive_expiry=limits.keepalive_expiry,
        http1=True,
        http2=False,
        retries=0,
        network_backend=backend,
    )
    # Keep a named seam for focused tests and diagnostics without exposing
    # the raw address list through logs or durable state.
    transport._pinned_network_backend = backend  # type: ignore[attr-defined]
    return transport


def _validate_download_url(
    url: str,
    policy: RemoteVideoDownloadPolicy,
    *,
    resolve_host: Callable[[str], Iterable[str]] | None = None,
    resolve_dns: bool = False,
) -> str:
    if not isinstance(url, str) or not url or len(url) > 16 * 1024:
        raise RemoteVideoDownloadError("remote video output URL is invalid")
    if any(char in url for char in "\r\n\x00"):
        raise RemoteVideoDownloadError("remote video output URL contains an invalid character")
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise RemoteVideoDownloadError("remote video output URL is invalid") from exc
    if parsed.scheme.lower() != "https" and policy.require_https:
        raise RemoteVideoDownloadError("remote video output URL must use HTTPS")
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise RemoteVideoDownloadError("remote video output URL userinfo/host is invalid")
    host = hostname.lower().rstrip(".")
    if port not in {None, 443}:
        raise RemoteVideoDownloadError("remote video output URL port is not permitted")
    if policy.allowed_hosts and host not in policy.allowed_hosts:
        raise RemoteVideoDownloadError("remote video output host is not allow-listed")
    if not policy.allowed_hosts:
        raise RemoteVideoDownloadError("remote video output host allowlist is required")
    if host in _LOCAL_HOST_NAMES or host.endswith(_LOCAL_HOST_SUFFIXES):
        raise RemoteVideoDownloadError("remote video output host is local/private")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and policy.reject_private_addresses:
        if _is_non_public_address(address):
            raise RemoteVideoDownloadError("remote video output address is private or reserved")
    elif address is None and policy.reject_private_addresses and (resolve_host is not None or resolve_dns):
        # A server-owned resolver can return one or more A/AAAA strings.  Do
        # not silently continue when DNS fails or returns no addresses: an
        # unresolved allow-listed name is not proof of a public endpoint.
        _resolve_public_addresses(host, resolve_host=resolve_host)
    # Fragments are never sent to HTTP servers and can hide an accidental
    # client-side secret.  Query strings are allowed because provider CDNs use
    # signed query parameters; those URLs stay in-memory only.
    if parsed.fragment:
        raise RemoteVideoDownloadError("remote video output URL fragment is not permitted")
    return url


async def download_remote_video(
    locator: MiniMaxH3V2OutputLocator | str,
    *,
    policy: RemoteVideoDownloadPolicy,
    client: httpx.AsyncClient | None = None,
    resolve_host: Callable[[str], Iterable[str]] | None = None,
) -> RemoteVideoDownloadedVideo:
    """Download one typed HTTPS output under a bounded no-redirect policy.

    ``client`` is an injection seam for ``httpx.MockTransport`` and tests.  A
    supplied client is never closed by this helper; a client created here is
    closed before returning.  File-ID locators are intentionally rejected:
    only the provider adapter that knows the authenticated file endpoint may
    resolve them.
    """

    if isinstance(locator, str):
        try:
            typed_locator = MiniMaxH3V2OutputLocator.from_url(locator)
        except Exception as exc:
            raise RemoteVideoDownloadError("remote video URL locator is malformed") from exc
    elif isinstance(locator, MiniMaxH3V2OutputLocator):
        typed_locator = locator
    else:
        raise RemoteVideoDownloadError("remote video output locator is not typed")
    if typed_locator.kind != "url" or typed_locator.url is None:
        raise RemoteVideoDownloadError("file-ID output requires a provider-owned download adapter")
    # Validate URL syntax/allowlist first.  DNS is deliberately disabled in
    # this pass; the production path resolves once below and hands the frozen
    # public-address set to its pinned transport.  Injected MockTransport
    # clients may supply ``resolve_host`` when they want private-address
    # rejection without opening a real socket.
    own_client = client is None
    url = _validate_download_url(
        typed_locator.url,
        policy,
        resolve_host=None,
        resolve_dns=False,
    )
    approved_addresses: tuple[str, ...] = ()
    if own_client or resolve_host is not None:
        # ``_resolved_download_addresses`` performs exactly one resolver call
        # for an allow-listed hostname (or returns the validated literal for
        # an IP URL).  The same snapshot is used for the transport below;
        # there is no second hostname lookup between validation and connect.
        approved_addresses = _resolved_download_addresses(
            url,
            policy,
            resolve_host=resolve_host,
            resolve_dns=own_client,
        )
    if own_client:
        if not approved_addresses:
            # A production client must not fall back to httpx's hostname
            # resolver.  ``reject_private_addresses=False`` is supported for
            # controlled deployments, but still requires a literal destination
            # or an explicit resolver snapshot before network access.
            raise RemoteVideoDownloadError("remote video output host cannot be pinned safely")
        try:
            hostname = urlsplit(url).hostname
        except ValueError as exc:  # pragma: no cover - URL validated above
            raise RemoteVideoDownloadError("remote video output URL is invalid") from exc
        if not hostname:
            raise RemoteVideoDownloadError("remote video output URL host is invalid")
        transport = _pinned_async_http_transport(hostname.lower().rstrip("."), approved_addresses)
        http = httpx.AsyncClient(
            timeout=policy.timeout_seconds,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )
    else:
        http = client
        if resolve_host is not None and policy.reject_private_addresses and not approved_addresses:
            # ``resolve_host`` was supplied for a hostname but produced no
            # approved address.  Do not allow a test/injected client to mask a
            # failed resolver preflight.
            raise RemoteVideoDownloadError("remote video output host cannot be pinned safely")
    assert http is not None
    try:
        try:
            async with http.stream("GET", url, follow_redirects=False, timeout=policy.timeout_seconds) as response:
                if response.is_redirect or response.history or 300 <= response.status_code < 400:
                    raise RemoteVideoDownloadError(
                        "remote video output redirect is not permitted", status_code=response.status_code
                    )
                if response.status_code >= 400:
                    raise RemoteVideoDownloadError(
                        "remote video output download failed", status_code=response.status_code
                    )
                declared_mime = _normalise_mime(response.headers.get("content-type"))
                if declared_mime not in policy.allowed_mime_types:
                    raise RemoteVideoDownloadError("remote video response MIME is not allow-listed")
                if declared_mime != typed_locator.mime_type:
                    raise RemoteVideoDownloadError("remote video response MIME does not match locator")
                raw_length = response.headers.get("content-length")
                if raw_length is not None:
                    try:
                        content_length = int(raw_length)
                    except (TypeError, ValueError) as exc:
                        raise RemoteVideoDownloadError("remote video Content-Length is invalid") from exc
                    if content_length < 0 or content_length > policy.max_bytes:
                        raise RemoteVideoDownloadError("remote video output exceeds the byte limit")
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes(chunk_size=policy.chunk_bytes):
                    if not isinstance(chunk, bytes):
                        chunk = bytes(chunk)
                    total += len(chunk)
                    if total > policy.max_bytes:
                        raise RemoteVideoDownloadError("remote video output exceeds the byte limit")
                    chunks.append(chunk)
                if raw_length is not None and content_length != total:
                    raise RemoteVideoDownloadError("remote video Content-Length does not match the body")
                payload = b"".join(chunks)
        except RemoteVideoDownloadError:
            raise
        except (httpx.HTTPError, OSError, TimeoutError) as exc:
            raise RemoteVideoDownloadError("remote video output transport failed") from exc
        except Exception as exc:
            # A custom/fake HTTP client may use a provider-specific exception;
            # do not let an untyped transport error escape into worker state.
            raise RemoteVideoDownloadError("remote video output transport failed") from exc
    finally:
        if own_client:
            await http.aclose()
    if not payload or not _video_magic_is_sane(declared_mime, payload):
        raise RemoteVideoDownloadError("remote video output magic does not match its MIME")
    return RemoteVideoDownloadedVideo(payload, declared_mime)


@runtime_checkable
class MiniMaxH3V2ProviderProtocol(Protocol):
    """Worker-injected provider contract; no DB or credential fields cross it."""

    provider_id: str
    model_id: str

    async def submit(self, request: MiniMaxH3V2Request) -> MiniMaxH3V2SubmitResponse:
        ...

    async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:
        ...

    async def download(self, locator: MiniMaxH3V2OutputLocator) -> RemoteVideoDownloadedVideo:
        ...


@dataclass(frozen=True, slots=True)
class MiniMaxH3V2ProviderConfig:
    """Worker-only configuration; ``api_key`` is intentionally non-repr."""

    base_url: str
    api_key: str = field(repr=False)
    provider_id: str = MINIMAX_H3_V2_PROVIDER_ID
    model_id: str = MINIMAX_H3_V2_MODEL_ID
    download_policy: RemoteVideoDownloadPolicy = field(default_factory=RemoteVideoDownloadPolicy)
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url or any(char in self.base_url for char in "\r\n\x00"):
            raise ValueError("MiniMax H3 V2 base URL is invalid")
        try:
            parsed = urlsplit(self.base_url)
        except ValueError as exc:
            raise ValueError("MiniMax H3 V2 base URL is invalid") from exc
        if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username is not None or parsed.password is not None:
            raise ValueError("MiniMax H3 V2 base URL must be an HTTPS origin")
        if not isinstance(self.api_key, str) or not self.api_key or any(char in self.api_key for char in "\r\n\x00"):
            raise ValueError("MiniMax H3 V2 API key is required")
        _safe_provider_part(self.provider_id, "provider_id")
        _safe_provider_part(self.model_id, "model_id")
        if not isinstance(self.download_policy, RemoteVideoDownloadPolicy):
            raise ValueError("MiniMax H3 V2 download policy is invalid")
        if isinstance(self.timeout_seconds, bool) or not math.isfinite(float(self.timeout_seconds)) or self.timeout_seconds <= 0:
            raise ValueError("MiniMax H3 V2 timeout is invalid")


class MiniMaxH3V2Provider:
    """Typed provider adapter combining the existing client and downloader."""

    def __init__(
        self,
        config: MiniMaxH3V2ProviderConfig,
        *,
        client: MiniMaxH3V2Client | None = None,
        download_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.provider_id = config.provider_id
        self.model_id = config.model_id
        self._client = client or MiniMaxH3V2Client(
            config.base_url,
            config.api_key,
            timeout=config.timeout_seconds,
        )
        # Reuse an explicitly injected httpx client for fake/contract tests
        # when a separate downloader client was not supplied.  Production
        # wiring normally leaves both unset, yielding an isolated no-env
        # client for the signed output URL.
        self._download_client = download_client or (
            getattr(client, "_client", None) if client is not None else None
        )

    async def submit(self, request: MiniMaxH3V2Request) -> MiniMaxH3V2SubmitResponse:
        if not isinstance(request, MiniMaxH3V2Request):
            raise RemoteVideoProtocolError("MiniMax H3 V2 provider requires a typed request")
        return await self._client.submit(request)

    async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:
        return await self._client.query(_safe_task_id(task_id))

    async def download(self, locator: MiniMaxH3V2OutputLocator) -> RemoteVideoDownloadedVideo:
        return await download_remote_video(
            locator,
            policy=self.config.download_policy,
            client=self._download_client,
        )

    async def fetch_output(self, locator: MiniMaxH3V2OutputLocator) -> RemoteVideoDownloadedVideo:
        """Compatibility spelling for worker adapters."""

        return await self.download(locator)

    async def download_output(self, locator: MiniMaxH3V2OutputLocator) -> RemoteVideoDownloadedVideo:
        """Compatibility spelling used by older worker adapters."""

        return await self.download(locator)

    async def aclose(self) -> None:
        await self._client.aclose()
        # The injected download client remains caller-owned, just like the
        # ``client`` parameter of ``download_remote_video``.


class RemoteVideoProviderRegistry:
    """Exact provider/model routing with no fallback."""

    def __init__(
        self,
        providers: Mapping[tuple[str, str], MiniMaxH3V2ProviderProtocol]
        | Iterable[MiniMaxH3V2ProviderProtocol]
        | MiniMaxH3V2ProviderProtocol
        | None = None,
    ) -> None:
        self._providers: dict[tuple[str, str], MiniMaxH3V2ProviderProtocol] = {}
        if providers is None:
            return
        if isinstance(providers, Mapping):
            for key, provider in providers.items():
                if not isinstance(key, tuple) or len(key) != 2:
                    raise ValueError("remote video provider keys must be (provider_id, model_id)")
                self._register(provider, expected_key=(key[0], key[1]))
            return
        if hasattr(providers, "submit") and hasattr(providers, "query") and hasattr(providers, "download"):
            self.register(providers)  # type: ignore[arg-type]
            return
        for provider in providers:
            self.register(provider)

    def _register(
        self,
        provider: MiniMaxH3V2ProviderProtocol,
        *,
        expected_key: tuple[Any, Any] | None = None,
    ) -> None:
        key = (
            _safe_provider_part(getattr(provider, "provider_id", None), "provider_id"),
            _safe_provider_part(getattr(provider, "model_id", None), "model_id"),
        )
        if expected_key is not None:
            expected = (
                _safe_provider_part(expected_key[0], "provider_id"),
                _safe_provider_part(expected_key[1], "model_id"),
            )
            if key != expected:
                raise ValueError("remote video provider key does not match provider identity")
        if key in self._providers:
            raise ValueError("remote video provider is already registered")
        self._providers[key] = provider

    def register(self, provider: MiniMaxH3V2ProviderProtocol) -> None:
        self._register(provider)

    def resolve(self, provider_id: str, model_id: str) -> MiniMaxH3V2ProviderProtocol:
        key = (_safe_provider_part(provider_id, "provider_id"), _safe_provider_part(model_id, "model_id"))
        try:
            return self._providers[key]
        except KeyError:
            raise KeyError(f"unknown remote video provider/model: {provider_id}/{model_id}") from None

    get = resolve

    def __len__(self) -> int:
        return len(self._providers)


class FakeMiniMaxH3V2Provider:
    """Deterministic provider for lifecycle/restart tests.

    ``statuses`` may contain queued/processing/succeeded/failed aliases.  The
    fake never stores a raw URL in a durable object; its output locator exists
    only in the typed query response and is consumed by ``download``.
    """

    provider_id = MINIMAX_H3_V2_PROVIDER_ID
    model_id = MINIMAX_H3_V2_MODEL_ID

    def __init__(
        self,
        *,
        provider_id: str | None = None,
        model_id: str | None = None,
        task_id: str = "fake-minimax-task-0001",
        statuses: Iterable[str] = ("processing", "succeeded"),
        output: MiniMaxH3V2OutputLocator | None = None,
        video: RemoteVideoDownloadedVideo | None = None,
    ) -> None:
        if provider_id is not None:
            self.provider_id = _safe_provider_part(provider_id, "provider_id")
        if model_id is not None:
            self.model_id = _safe_provider_part(model_id, "model_id")
        self.task_id = _safe_task_id(task_id)
        self.statuses = tuple(statuses)
        if not self.statuses:
            raise ValueError("fake MiniMax status sequence must not be empty")
        self.output = output or MiniMaxH3V2OutputLocator.from_file_id(f"file_{self.task_id}")
        self.video = video
        self.submit_count = 0
        self.query_count = 0
        self.download_count = 0
        self.requests: list[MiniMaxH3V2Request] = []

    async def submit(self, request: MiniMaxH3V2Request) -> MiniMaxH3V2SubmitResponse:
        if not isinstance(request, MiniMaxH3V2Request):
            raise RemoteVideoProtocolError("fake MiniMax provider requires a typed request")
        self.submit_count += 1
        self.requests.append(request)
        return MiniMaxH3V2SubmitResponse(task_id=self.task_id)

    async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:
        if _safe_task_id(task_id) != self.task_id:
            raise RemoteVideoProtocolError("fake MiniMax task ID does not match")
        self.query_count += 1
        index = min(self.query_count - 1, len(self.statuses) - 1)
        status = self.statuses[index]
        normalized = normalize_minimax_h3_v2_status(status)
        # Let the canonical MiniMax model validate/normalise status aliases.
        task = MiniMaxH3V2Task(
            id=self.task_id,
            status=status,
            # The real H3 V2 query envelope carries these fields.  Keeping
            # them on every fake response lets the worker exercise the same
            # terminal metadata fence for queued/processing/succeeded paths.
            model="MiniMax-H3",
            task_type="generation",
            modality="video",
            output=MiniMaxH3V2TaskOutput(locator=self.output)
            if normalized is MiniMaxH3V2TaskStatus.SUCCEEDED
            else None,
        )
        return MiniMaxH3V2QueryResponse(task=task)

    async def download(self, locator: MiniMaxH3V2OutputLocator) -> RemoteVideoDownloadedVideo:
        if locator != self.output:
            raise RemoteVideoProtocolError("fake MiniMax output locator does not match")
        self.download_count += 1
        if self.video is None:
            raise RemoteVideoDownloadError("fake MiniMax provider has no configured video")
        return self.video

    async def download_output(self, locator: MiniMaxH3V2OutputLocator) -> RemoteVideoDownloadedVideo:
        return await self.download(locator)


def minimax_h3_v2_provider_factory(
    config: MiniMaxH3V2ProviderConfig,
    *,
    client: MiniMaxH3V2Client | None = None,
    download_client: httpx.AsyncClient | None = None,
) -> MiniMaxH3V2Provider:
    """Injectable worker factory; production code supplies worker config."""

    return MiniMaxH3V2Provider(config, client=client, download_client=download_client)


# Concise compatibility names for callers that use the generic remote-video
# vocabulary instead of the provider's H3-specific one.
RemoteVideoProvider = MiniMaxH3V2ProviderProtocol
RemoteVideoProviderFactory = minimax_h3_v2_provider_factory
RemoteVideoDownload = RemoteVideoDownloadedVideo
MiniMaxH3V2ProviderRegistry = RemoteVideoProviderRegistry
RemoteVideoRegistry = RemoteVideoProviderRegistry
MiniMaxH3V2OutputReference = RemoteVideoOutputReference
RemoteVideoOutputLocator = MiniMaxH3V2OutputLocator
RemoteVideoTaskStatus = MiniMaxH3V2TaskStatus
download_video_output = download_remote_video


__all__ = [
    "FakeMiniMaxH3V2Provider",
    "MINIMAX_H3_V2_MODEL_ID",
    "MINIMAX_H3_V2_PROVIDER_ID",
    "MiniMaxH3V2Provider",
    "MiniMaxH3V2ProviderConfig",
    "MiniMaxH3V2ProviderProtocol",
    "MiniMaxH3V2ProviderRegistry",
    "MiniMaxH3V2OutputReference",
    "RemoteVideoDownload",
    "RemoteVideoDownloadedVideo",
    "RemoteVideoDownloadError",
    "RemoteVideoDownloadPolicy",
    "RemoteVideoError",
    "RemoteVideoOutputReference",
    "RemoteVideoOutputLocator",
    "RemoteVideoTaskStatus",
    "RemoteVideoProvider",
    "RemoteVideoProviderFactory",
    "RemoteVideoProviderRegistry",
    "RemoteVideoRegistry",
    "RemoteVideoProtocolError",
    "download_remote_video",
    "download_video_output",
    "coerce_remote_video_download",
    "minimax_h3_v2_provider_factory",
    "output_reference_from_query",
]
