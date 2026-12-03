"""AoiTalk browser handoff receiver for Generation Studio.

This module deliberately owns only the server side of the browser handoff.
It does not add a cookie authentication fallback to the Studio API.  A
successful handoff is held in a short lived, process-local pending store and
is exchanged for the existing Studio auth lifecycle only after the browser
explicitly completes the flow.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import ipaddress
import json
import math
import os
import re
import secrets
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlsplit

import httpx

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_PRINCIPAL_RE = re.compile(r"^prn_[A-Za-z0-9_-]{8,160}$")
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_AUDIENCE_RE = re.compile(r"^(?:urn:[^\s<>\"']{1,254}|https://[^\s<>\"']{1,254})$")
_MAX_BODY_BYTES = 8 * 1024
_MAX_TTL_SECONDS = 60.0


def _read_owner_auth_file(
    environ: Mapping[str, str], file_reference: str, expected_name: str
) -> str:
    local_app_data = environ.get("LOCALAPPDATA", "")
    if not local_app_data or not file_reference:
        raise ValueError("protected AoiTalk auth file is unavailable")
    try:
        store = Path(local_app_data) / "AZVNetSpace" / "85_CaddyGateway" / "auth-handoff"
        expected = store / expected_name
        if store.is_symlink() or not store.is_dir() or expected.is_symlink() or not expected.is_file():
            raise ValueError("unsafe protected auth file path")
        resolved_store = store.resolve(strict=True)
        resolved_file = Path(file_reference).resolve(strict=True)
        if resolved_file != expected.resolve(strict=True) or resolved_file.parent != resolved_store:
            raise ValueError("protected auth file path mismatch")
        value = resolved_file.read_text(encoding="utf-8").rstrip("\r\n")
        if not value or "\x00" in value or "\r" in value or "\n" in value:
            raise ValueError("invalid protected auth file")
        return value
    except Exception:
        raise ValueError("protected AoiTalk auth file is unavailable") from None


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _now() -> datetime:
    return datetime.now(UTC)


def _json_no_duplicates(raw: bytes | str) -> Any:
    """Decode bounded JSON while rejecting duplicate object members."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON member")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=pairs)


def _single_line(value: Any, field_name: str, *, max_length: int = 512) -> str:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise ValueError(f"{field_name} is invalid")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise ValueError(f"{field_name} is invalid")
    return value


def _validate_https_netloc(parsed: Any, field_name: str) -> None:
    netloc = parsed.netloc
    if not netloc or netloc != netloc.lower() or netloc.endswith(":") or any(
        char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F or char in {"\\", "*", "@", "%"}
        for char in netloc
    ):
        raise ValueError(f"{field_name} is not a canonical HTTPS host")
    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a canonical HTTPS host") from exc
    if hostname is None or not hostname or port == 443:
        # Explicit :443 is not the canonical spelling of an HTTPS origin.
        raise ValueError(f"{field_name} is not a canonical HTTPS host")
    if port is not None and not 1 <= port <= 65_535:
        raise ValueError(f"{field_name} has an invalid port")
    if port is not None:
        if netloc.startswith("["):
            suffix = netloc.split("]", 1)[1]
            if suffix != f":{port}":
                raise ValueError(f"{field_name} has a non-canonical port")
        elif ":" in netloc and netloc.rsplit(":", 1)[1] != str(port):
            raise ValueError(f"{field_name} has a non-canonical port")
    if ":" in hostname:
        if not netloc.startswith("[") or "]" not in netloc:
            raise ValueError(f"{field_name} has an invalid IPv6 host")
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError as exc:
            raise ValueError(f"{field_name} has an invalid IPv6 host") from exc
        if address.version != 6:
            raise ValueError(f"{field_name} has an invalid IPv6 host")
        return
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*", hostname):
            raise ValueError(f"{field_name} has an invalid host")
    else:
        if address.version != 4:
            raise ValueError(f"{field_name} has an invalid host")


def _canonical_origin(value: Any, field_name: str) -> str:
    value = _single_line(value, field_name, max_length=512)
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must be an HTTPS origin")
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError(f"{field_name} must be an HTTPS origin")
    _validate_https_netloc(parsed, field_name)
    return value


def _validate_callback_uri(value: Any) -> str:
    value = _single_line(value, "callback_uri", max_length=1024)
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError("callback_uri must be an HTTPS URI")
    if parsed.query or parsed.fragment:
        raise ValueError("callback_uri is invalid")
    _validate_https_netloc(parsed, "callback_uri")
    path = parsed.path
    if not path.startswith("/") or "%" in path or "\\" in path:
        raise ValueError("callback_uri path is invalid")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in path):
        raise ValueError("callback_uri path is invalid")
    if any(part in {"", ".", ".."} for part in path.split("/")[1:]):
        raise ValueError("callback_uri path is not normalized")
    callback_suffix = "/api/v1/auth/aoitalk/callback"
    prefix = path[: -len(callback_suffix)] if path.endswith(callback_suffix) else None
    if prefix is None or (prefix and not prefix.startswith("/")):
        raise ValueError("callback_uri path is not the canonical handoff callback")
    return value


def _validate_entry_path(value: Any) -> str:
    value = _single_line(value, "entry_path", max_length=1024)
    if not value.startswith("/") or "?" in value or "#" in value or "\\" in value or "%" in value:
        raise ValueError("entry_path is invalid")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise ValueError("entry_path is invalid")
    if any(part in {"", ".", ".."} for part in value.split("/")[1:]) and value != "/":
        raise ValueError("entry_path is not normalized")
    return value


def _validate_audience(value: Any) -> str:
    value = _single_line(value, "audience", max_length=255)
    if not _AUDIENCE_RE.fullmatch(value):
        raise ValueError("audience is invalid")
    if value.startswith("https://"):
        parsed = urlsplit(value)
        if parsed.username is not None or parsed.password is not None or parsed.fragment or parsed.query:
            raise ValueError("audience is invalid")
        _validate_https_netloc(parsed, "audience")
        if "%" in parsed.path or "\\" in parsed.path or any(ord(char) < 0x20 or ord(char) == 0x7F for char in parsed.path):
            raise ValueError("audience is invalid")
        if any(part in {"", ".", ".."} for part in parsed.path.split("/")[1:]) and parsed.path != "/":
            raise ValueError("audience path is not normalized")
    return value


def _validate_identity_map(value: Any) -> dict[tuple[str, str], str]:
    """Normalize the operator-owned issuer/subject to principal map.

    The public constructor accepts tuple keys for convenient test/DI setup.
    Environment JSON additionally accepts either an array of exact records or
    ``{issuer: {subject: principal}}``.  No role, workspace, or membership
    field is accepted at this boundary.
    """

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("identities must be an object")  # noqa: TRY004 - preserve one safe config error type
    normalized: dict[tuple[str, str], str] = {}
    for key, principal in value.items():
        if isinstance(key, tuple) and len(key) == 2:
            issuer, subject = key
            if not isinstance(issuer, str) or not isinstance(subject, str):
                raise ValueError("identity key is invalid")
            pair = (issuer, subject)
            mapped = principal
        elif isinstance(key, str) and isinstance(principal, str) and "|" in key:
            issuer, subject = key.split("|", 1)
            pair = (issuer, subject)
            mapped = principal
        elif isinstance(key, str) and isinstance(principal, Mapping):
            issuer = key
            for subject, mapped in principal.items():
                if not isinstance(subject, str) or not isinstance(mapped, str):
                    raise ValueError("identity mapping is invalid")  # noqa: TRY004 - preserve one safe config error type
                _add_identity(normalized, issuer, subject, mapped)
            continue
        else:
            raise ValueError("identity mapping is invalid")
        _add_identity(normalized, pair[0], pair[1], mapped)
    return normalized


def _add_identity(result: MutableMapping[tuple[str, str], str], issuer: str, subject: str, principal: str) -> None:
    issuer = _canonical_origin(issuer, "identity issuer")
    subject = _single_line(subject, "identity subject", max_length=512)
    if not isinstance(principal, str) or not _PRINCIPAL_RE.fullmatch(principal):
        raise ValueError("identity principal is invalid")
    pair = (issuer, subject)
    if pair in result and result[pair] != principal:
        raise ValueError("duplicate identity mapping")
    result[pair] = principal


def _parse_enabled(value: Any) -> bool:
    if value is None or not str(value).strip():
        return False
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("enabled must be a boolean")


@dataclass(frozen=True)
class AoiTalkAuthConfig:
    """Explicit operator configuration for one AoiTalk recipient client."""

    enabled: bool = False
    issuer: str = "https://aoitalk.example.invalid"
    client_id: str = ""
    client_secret: str = field(default="", repr=False)
    callback_uri: str = ""
    audience: str = ""
    identities: Mapping[Any, str] = field(default_factory=dict, repr=False)
    entry_path: str = "/"
    pending_ttl_seconds: float = 60.0
    clock_skew_seconds: float = 5.0
    provider_timeout_seconds: float = 10.0
    max_pending: int = 1024
    consumer_exchange_enabled: bool = False
    consumer_gateway_origin: str = ""

    def __post_init__(self) -> None:
        if self.consumer_gateway_origin not in ("", "http://127.0.0.1:6002"):
            raise ValueError("consumer_gateway_origin is invalid")
        if type(self.consumer_exchange_enabled) is not bool:
            raise ValueError("consumer_exchange_enabled must be a boolean")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if not self.enabled:
            object.__setattr__(self, "identities", MappingProxyType({}))
            return
        issuer = _canonical_origin(self.issuer, "issuer")
        client_id = _single_line(self.client_id, "client_id", max_length=128)
        if not _CLIENT_ID_RE.fullmatch(client_id):
            raise ValueError("client_id is invalid")
        client_secret = _single_line(self.client_secret, "client_secret", max_length=4096)
        callback_uri = _validate_callback_uri(self.callback_uri)
        audience = _validate_audience(self.audience)
        entry_path = _validate_entry_path(self.entry_path)
        identities = _validate_identity_map(self.identities)
        # A map for a different issuer is never useful and would make an
        # operator typo indistinguishable from an unknown-user denial.
        if any(identity_issuer != issuer for identity_issuer, _ in identities):
            raise ValueError("identity issuer does not match issuer")
        if not isinstance(self.pending_ttl_seconds, (int, float)) or isinstance(self.pending_ttl_seconds, bool):
            raise ValueError("pending_ttl_seconds is invalid")  # noqa: TRY004 - preserve config validation API
        ttl = float(self.pending_ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0 or ttl > _MAX_TTL_SECONDS:
            raise ValueError("pending_ttl_seconds must be in (0, 60]")
        if not isinstance(self.clock_skew_seconds, (int, float)) or isinstance(self.clock_skew_seconds, bool):
            raise ValueError("clock_skew_seconds is invalid")  # noqa: TRY004 - preserve config validation API
        skew = float(self.clock_skew_seconds)
        if not math.isfinite(skew) or skew < 0 or skew > 30:
            raise ValueError("clock_skew_seconds is invalid")
        if not isinstance(self.provider_timeout_seconds, (int, float)) or isinstance(self.provider_timeout_seconds, bool):
            raise ValueError("provider_timeout_seconds is invalid")  # noqa: TRY004 - preserve config validation API
        timeout = float(self.provider_timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0 or timeout > 60:
            raise ValueError("provider_timeout_seconds is invalid")
        if type(self.max_pending) is not int or self.max_pending < 1 or self.max_pending > 10_000:
            raise ValueError("max_pending is invalid")
        object.__setattr__(self, "issuer", issuer)
        object.__setattr__(self, "client_id", client_id)
        object.__setattr__(self, "client_secret", client_secret)
        object.__setattr__(self, "callback_uri", callback_uri)
        object.__setattr__(self, "audience", audience)
        object.__setattr__(self, "identities", MappingProxyType(dict(identities)))
        object.__setattr__(self, "entry_path", entry_path)
        object.__setattr__(self, "pending_ttl_seconds", ttl)
        object.__setattr__(self, "clock_skew_seconds", skew)
        object.__setattr__(self, "provider_timeout_seconds", timeout)

    @classmethod
    def disabled(cls) -> AoiTalkAuthConfig:
        return cls(enabled=False)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> AoiTalkAuthConfig:
        env = os.environ if environ is None else environ
        enabled = _parse_enabled(env.get("GENERATION_STUDIO_AOITALK_AUTH_ENABLED"))
        if not enabled:
            return cls.disabled()
        raw_identities = env.get("GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON", "")
        identities_file = env.get("GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE", "")
        if identities_file:
            if raw_identities:
                raise ValueError("identity map has multiple protected configuration sources")
            raw_identities = _read_owner_auth_file(env, identities_file, "identity-map-site73.json")
        elif not raw_identities:
            raw_identities = "{}"
        try:
            parsed = _json_no_duplicates(raw_identities.encode("utf-8"))
        except (UnicodeEncodeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON is invalid") from exc
        if isinstance(parsed, list):
            rows: dict[tuple[str, str], str] = {}
            for row in parsed:
                if not isinstance(row, Mapping) or set(row) != {"iss", "sub", "principal_id"}:
                    raise ValueError("identity map records are invalid")
                _add_identity(rows, row["iss"], row["sub"], row["principal_id"])
            parsed = rows
        if not isinstance(parsed, Mapping):
            raise ValueError("identity map is invalid")  # noqa: TRY004 - preserve config validation API
        client_secret_file = env.get("GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE", "")
        client_secret_value = env.get("GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET", "")
        if client_secret_file:
            if client_secret_value:
                raise ValueError("client secret has multiple protected configuration sources")
            client_secret_value = _read_owner_auth_file(
                env, client_secret_file, "client-secret-site73.txt"
            )
        return cls(
            enabled=True,
            consumer_exchange_enabled=_parse_enabled(env.get("GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED")),
            consumer_gateway_origin=env.get("GENERATION_STUDIO_AOITALK_CONSUMER_GATEWAY_ORIGIN", ""),
            issuer=env.get("GENERATION_STUDIO_AOITALK_AUTH_ISSUER", "https://aoitalk.example.invalid"),
            client_id=env.get("GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID", ""),
            client_secret=client_secret_value,
            callback_uri=env.get("GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI", ""),
            audience=env.get("GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE", ""),
            identities=parsed,
            entry_path=env.get("GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH", "/"),
        )

    @property
    def callback_origin(self) -> str:
        parsed = urlsplit(self.callback_uri)
        return f"https://{parsed.netloc}"

    @property
    def cookie_name(self) -> str:
        return "__Host-studio_aoitalk_handoff"

    @property
    def snapshot_hash(self) -> str:
        identities = [
            [issuer, subject, principal]
            for (issuer, subject), principal in sorted(self.identities.items())
        ]
        payload = {
            "enabled": self.enabled,
            "consumer_exchange_enabled": self.consumer_exchange_enabled,
            "issuer": self.issuer,
            "client_id": self.client_id,
            "client_secret_sha256": hashlib.sha256(self.client_secret.encode("utf-8")).hexdigest(),
            "callback_uri": self.callback_uri,
            "audience": self.audience,
            "identities": identities,
            "entry_path": self.entry_path,
            "pending_ttl_seconds": self.pending_ttl_seconds,
            "clock_skew_seconds": self.clock_skew_seconds,
            "provider_timeout_seconds": self.provider_timeout_seconds,
            "max_pending": self.max_pending,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def principal_for(self, issuer: str, subject: str) -> str | None:
        return self.identities.get((issuer, subject))

    @property
    def identity_map(self) -> Mapping[tuple[str, str], str]:
        """Compatibility spelling for DI/tests; the mapping stays read-only."""

        return self.identities


@dataclass(frozen=True, repr=False)
class IdentityAssertion:
    iss: str
    sub: str
    aud: str
    iat: int
    exp: int

    def __repr__(self) -> str:
        return "IdentityAssertion(<redacted>)"

    def as_dict(self) -> dict[str, Any]:
        return {"iss": self.iss, "sub": self.sub, "aud": self.aud, "iat": self.iat, "exp": self.exp}


@dataclass(frozen=True)
class ProviderAuthorization:
    authorization_url: str = field(repr=False)
    expires_in: float


@dataclass(frozen=True)
class StartResult:
    authorization_url: str = field(repr=False)
    binding_cookie: str = field(repr=False)
    max_age: int


class AoiTalkAuthReceiverError(Exception):
    """A safe, non-secret failure that the HTTP adapter can map to empty HTTP."""

    def __init__(self, message: str = "handoff request rejected", *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class AoiTalkAuthConfigurationError(AoiTalkAuthReceiverError):
    def __init__(self, message: str = "handoff is unavailable") -> None:
        super().__init__(message, status_code=503)


class AoiTalkAuthProviderError(AoiTalkAuthReceiverError):
    def __init__(self, message: str = "handoff provider unavailable") -> None:
        super().__init__(message, status_code=502)


class AoiTalkAuthPendingError(AoiTalkAuthReceiverError):
    def __init__(self, message: str = "handoff state is invalid", *, status_code: int = 400) -> None:
        super().__init__(message, status_code=status_code)


class AoiTalkAuthIdentityError(AoiTalkAuthReceiverError):
    def __init__(self, message: str = "handoff identity is invalid") -> None:
        super().__init__(message, status_code=403)


class AoiTalkProvider(Protocol):
    async def create_authorization_request(
        self, config: AoiTalkAuthConfig, *, state: str, code_challenge: str
    ) -> ProviderAuthorization | Mapping[str, Any]: ...

    async def exchange_code(
        self, config: AoiTalkAuthConfig, *, code: str, state: str, code_verifier: str
    ) -> Mapping[str, Any]: ...


def _basic_auth(client_id: str, client_secret: str) -> str:
    value = f"{client_id}:{client_secret}".encode()
    return "Basic " + base64.b64encode(value).decode("ascii")


class HttpAoiTalkProviderClient:
    """Small TLS-only client for the AoiTalk provider endpoints."""

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.transport = transport

    async def _post(self, config: AoiTalkAuthConfig, path: str, payload: Mapping[str, Any]) -> Any:
        endpoint = config.issuer + path
        headers = {
            "Authorization": _basic_auth(config.client_id, config.client_secret),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            async with (
                httpx.AsyncClient(
                    transport=self.transport,
                    follow_redirects=False,
                    trust_env=False,
                    verify=True,
                    timeout=config.provider_timeout_seconds,
                ) as client,
                client.stream("POST", endpoint, headers=headers, json=dict(payload)) as response,
            ):
                if response.status_code < 200 or response.status_code >= 300:
                    raise AoiTalkAuthProviderError()
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > _MAX_BODY_BYTES:
                        raise AoiTalkAuthProviderError()
                    chunks.append(chunk)
                content = b"".join(chunks)
        except Exception as exc:
            if isinstance(exc, AoiTalkAuthProviderError):
                raise
            raise AoiTalkAuthProviderError() from exc
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise AoiTalkAuthProviderError()
        try:
            return _json_no_duplicates(content)
        except (ValueError, json.JSONDecodeError) as exc:
            raise AoiTalkAuthProviderError() from exc

    async def create_authorization_request(
        self, config: AoiTalkAuthConfig, *, state: str, code_challenge: str
    ) -> ProviderAuthorization:
        payload = {
            "redirect_uri": config.callback_uri,
            "audience": config.audience,
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        data = await self._post(config, "/at/api/auth/handoff/requests", payload)
        if not isinstance(data, Mapping) or set(data) != {"authorization_url", "expires_in"}:
            raise AoiTalkAuthProviderError()
        authorization_url = _validate_authorization_url(data.get("authorization_url"), config.issuer, state)
        expires_in = data.get("expires_in")
        if not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool):
            raise AoiTalkAuthProviderError()
        expires = float(expires_in)
        if not math.isfinite(expires) or expires <= 0 or expires > _MAX_TTL_SECONDS:
            raise AoiTalkAuthProviderError()
        return ProviderAuthorization(authorization_url, expires)

    async def exchange_code(
        self, config: AoiTalkAuthConfig, *, code: str, state: str, code_verifier: str
    ) -> Mapping[str, Any]:
        payload = {
            "code": code,
            "state": state,
            "redirect_uri": config.callback_uri,
            "audience": config.audience,
            "code_verifier": code_verifier,
        }
        if config.consumer_exchange_enabled:
            payload["consumer_app"] = "73"
            return await self._post(config, "/at/api/auth/handoff/consumer-exchange", payload)
        data = await self._post(config, "/at/api/auth/handoff/exchange", payload)
        if not isinstance(data, Mapping) or set(data) != {"iss", "sub", "aud", "iat", "exp"}:
            raise AoiTalkAuthProviderError()
        return dict(data)

    async def renew_consumer_grant(
        self, config: AoiTalkAuthConfig, grant: PrivateConsumerGrant, *, clock: Callable[[], datetime] | None = None
    ) -> PrivateConsumerGrant:
        """Renew only within the original source session's lifetime."""
        now = _utc((clock or (lambda: datetime.now(UTC)))()).timestamp()
        if (not isinstance(grant, PrivateConsumerGrant) or grant.client_id != config.client_id
            or grant.consumer_app != "73" or type(grant.source_expires_at) is not int
            or grant.source_expires_at <= now or not isinstance(grant.renewal_proof, str)
            or not grant.renewal_proof or len(grant.renewal_proof) > 4096
            or any(ord(c) < 33 or ord(c) == 127 for c in grant.renewal_proof)):
            raise AoiTalkAuthProviderError()
        data = await self._post(config, "/at/api/auth/handoff/consumer-renew", {
            "consumer_app": "73", "renewal_proof": grant.renewal_proof,
        })
        now = _utc((clock or (lambda: datetime.now(UTC)))()).timestamp()
        if not isinstance(data, Mapping) or set(data) != {"ticket", "expires_at"}:
            raise AoiTalkAuthProviderError()
        ticket, expires = data["ticket"], data["expires_at"]
        if (not isinstance(ticket, str) or not ticket or len(ticket) > 4096
            or any(ord(c) < 33 or ord(c) == 127 for c in ticket)
            or type(expires) is not int or not now < expires <= now + 60
            or expires > grant.source_expires_at):
            raise AoiTalkAuthProviderError()
        return PrivateConsumerGrant(ticket, expires, grant.renewal_proof, grant.source_expires_at,
                                    grant.client_id, grant.consumer_app, grant.subject)


def _validate_authorization_url(value: Any, issuer: str, state: str) -> str:
    value = _single_line(value, "authorization_url", max_length=2048)
    parsed = urlsplit(value)
    if parsed.scheme != "https" or parsed.netloc != urlsplit(issuer).netloc:
        raise AoiTalkAuthProviderError()
    if parsed.username is not None or parsed.password is not None or parsed.path != "/at/api/auth/handoff/client-authorize" or parsed.fragment or "%" in parsed.query:
        raise AoiTalkAuthProviderError()
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    if len(pairs) != 2 or sorted(key for key, _ in pairs) != ["request", "state"]:
        raise AoiTalkAuthProviderError()
    values = dict(pairs)
    request_handle = values.get("request", "")
    if not _TOKEN_RE.fullmatch(request_handle) or values.get("state") != state:
        raise AoiTalkAuthProviderError()
    return value


@dataclass(frozen=True, repr=False)
class PrivateConsumerGrant:
    ticket: str = field(repr=False)
    expires_at: int
    renewal_proof: str = field(repr=False)
    source_expires_at: int
    client_id: str
    consumer_app: str
    subject: str = field(repr=False)


@dataclass
class _PendingEntry:
    state_digest: str
    cookie_digest: str
    code_verifier: str = field(repr=False)
    config_hash: str
    created_at: datetime
    expires_at: datetime
    status: str = "started"
    assertion: IdentityAssertion | None = None
    grant: PrivateConsumerGrant | None = field(default=None, repr=False)


@dataclass(frozen=True)
class PendingHandle:
    key: str
    config_hash: str
    expires_at: datetime
    code_verifier: str | None = field(default=None, repr=False)
    assertion: IdentityAssertion | None = field(default=None, repr=False)
    grant: PrivateConsumerGrant | None = field(default=None, repr=False)


class AoiTalkAuthPendingStore:
    """Bounded process-local store with atomic async state transitions."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        ttl_seconds: float = 60.0,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        if type(max_entries) is not int or not 1 <= max_entries <= 10_000:
            raise ValueError("max_entries is invalid")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)):
            raise ValueError("ttl_seconds is invalid")  # noqa: TRY004 - preserve store validation API
        ttl = float(ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0 or ttl > _MAX_TTL_SECONDS:
            raise ValueError("ttl_seconds must be in (0, 60]")
        self.max_entries = max_entries
        self.ttl_seconds = ttl
        self.clock = clock
        self._lock = asyncio.Lock()
        self._entries: dict[str, _PendingEntry] = {}

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode("ascii")).hexdigest()

    def _purge_expired_locked(self, now: datetime) -> None:
        for key, entry in tuple(self._entries.items()):
            if entry.expires_at <= now:
                self._entries.pop(key, None)

    async def create(self, *, state: str, cookie: str, code_verifier: str, config_hash: str, ttl_seconds: float | None = None) -> str:
        if not _TOKEN_RE.fullmatch(state) or not _TOKEN_RE.fullmatch(cookie) or not _TOKEN_RE.fullmatch(code_verifier):
            raise ValueError("pending token is invalid")
        now = _utc(self.clock())
        if ttl_seconds is not None and (isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float))):
            raise ValueError("pending ttl is invalid")
        ttl = self.ttl_seconds if ttl_seconds is None else min(self.ttl_seconds, float(ttl_seconds))
        if ttl <= 0 or not math.isfinite(ttl):
            raise ValueError("pending ttl is invalid")
        key = self._digest(state)
        async with self._lock:
            self._purge_expired_locked(now)
            if len(self._entries) >= self.max_entries:
                raise AoiTalkAuthPendingError("handoff capacity is unavailable", status_code=503)
            if key in self._entries:
                raise AoiTalkAuthPendingError("handoff state is already pending", status_code=409)
            self._entries[key] = _PendingEntry(
                state_digest=key,
                cookie_digest=self._digest(cookie),
                code_verifier=code_verifier,
                config_hash=config_hash,
                created_at=now,
                expires_at=now + timedelta(seconds=ttl),
            )
        return key

    async def begin_callback(self, *, state: str, cookie: str) -> PendingHandle:
        key = self._digest(state)
        cookie_digest = self._digest(cookie)
        now = _utc(self.clock())
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise AoiTalkAuthPendingError()
            if entry.expires_at <= now:
                self._entries.pop(key, None)
                raise AoiTalkAuthPendingError("handoff state expired", status_code=400)
            if not secrets.compare_digest(entry.cookie_digest, cookie_digest):
                raise AoiTalkAuthPendingError("handoff cookie mismatch", status_code=403)
            if entry.status != "started":
                raise AoiTalkAuthPendingError("handoff callback is already in progress", status_code=409)
            entry.status = "exchanging"
            return PendingHandle(key, entry.config_hash, entry.expires_at, code_verifier=entry.code_verifier)

    async def callback_failed(self, handle: PendingHandle, *, invalidate: bool = False) -> None:
        now = _utc(self.clock())
        async with self._lock:
            entry = self._entries.get(handle.key)
            if entry is None:
                return
            if invalidate or entry.expires_at <= now:
                self._entries.pop(handle.key, None)
            elif entry.status == "exchanging":
                entry.status = "started"

    async def complete_callback(self, handle: PendingHandle, assertion: IdentityAssertion, grant: PrivateConsumerGrant | None = None) -> None:
        now = _utc(self.clock())
        async with self._lock:
            entry = self._entries.get(handle.key)
            if entry is None or entry.status != "exchanging":
                raise AoiTalkAuthPendingError("handoff callback is no longer available", status_code=409)
            if entry.expires_at <= now:
                self._entries.pop(handle.key, None)
                raise AoiTalkAuthPendingError("handoff state expired")
            assertion_expiry = datetime.fromtimestamp(assertion.exp, tz=UTC)
            if assertion_expiry <= now:
                self._entries.pop(handle.key, None)
                raise AoiTalkAuthPendingError("handoff assertion expired")
            entry.expires_at = min(entry.expires_at, assertion_expiry)
            entry.assertion = assertion
            entry.grant = grant
            # The verifier is useful only until the provider exchange has
            # succeeded.  Do not retain it alongside the pending assertion.
            entry.code_verifier = ""
            entry.status = "assertion"

    async def begin_complete(self, *, cookie: str) -> PendingHandle:
        cookie_digest = self._digest(cookie)
        now = _utc(self.clock())
        async with self._lock:
            self._purge_expired_locked(now)
            matches = [entry for entry in self._entries.values() if secrets.compare_digest(entry.cookie_digest, cookie_digest)]
            if not matches:
                raise AoiTalkAuthPendingError()
            if len(matches) != 1:
                raise AoiTalkAuthPendingError("handoff state is ambiguous", status_code=409)
            entry = matches[0]
            if entry.status != "assertion" or entry.assertion is None:
                raise AoiTalkAuthPendingError("handoff completion is not ready", status_code=409)
            entry.status = "issuing"
            return PendingHandle(entry.state_digest, entry.config_hash, entry.expires_at, assertion=entry.assertion, grant=entry.grant)

    async def complete_success(self, handle: PendingHandle) -> None:
        async with self._lock:
            self._entries.pop(handle.key, None)

    async def complete_failed(self, handle: PendingHandle, *, invalidate: bool = False) -> None:
        # Completion is a one-shot claim.  A failed issue/payload must not
        # permit a second local session to be minted from the same assertion.
        del invalidate
        await self.invalidate(handle)

    async def invalidate(self, handle: PendingHandle) -> None:
        async with self._lock:
            self._entries.pop(handle.key, None)

    async def size(self) -> int:
        async with self._lock:
            self._purge_expired_locked(_utc(self.clock()))
            return len(self._entries)


def _random_token() -> str:
    return secrets.token_urlsafe(32)


def _code_challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")


def _validate_assertion(raw: Mapping[str, Any], config: AoiTalkAuthConfig, now: datetime) -> IdentityAssertion:
    if not isinstance(raw, Mapping) or set(raw) != {"iss", "sub", "aud", "iat", "exp"}:
        raise AoiTalkAuthIdentityError()
    iss = raw.get("iss")
    sub = raw.get("sub")
    aud = raw.get("aud")
    iat = raw.get("iat")
    exp = raw.get("exp")
    if not all(isinstance(value, str) for value in (iss, sub, aud)):
        raise AoiTalkAuthIdentityError()
    if not sub or len(sub) > 512 or any(ord(char) < 0x20 or ord(char) == 0x7F for char in sub):
        raise AoiTalkAuthIdentityError()
    if not all(type(value) is int for value in (iat, exp)):
        raise AoiTalkAuthIdentityError()
    try:
        iat_value = float(iat)
        exp_value = float(exp)
    except (OverflowError, ValueError) as exc:
        raise AoiTalkAuthIdentityError() from exc
    if not math.isfinite(iat_value) or not math.isfinite(exp_value):
        raise AoiTalkAuthIdentityError()
    if iss != config.issuer or aud != config.audience:
        raise AoiTalkAuthIdentityError()
    now_value = _utc(now).timestamp()
    if exp_value <= now_value or iat_value > now_value + config.clock_skew_seconds:
        raise AoiTalkAuthIdentityError()
    if exp_value - iat_value > _MAX_TTL_SECONDS or exp_value <= iat_value:
        raise AoiTalkAuthIdentityError()
    return IdentityAssertion(iss, sub, aud, iat, exp)


class AoiTalkAuthReceiver:
    """Pure orchestration service used by the small FastAPI adapter."""

    def __init__(
        self,
        config: AoiTalkAuthConfig,
        *,
        provider: AoiTalkProvider | None = None,
        pending_store: AoiTalkAuthPendingStore | None = None,
        config_resolver: Callable[[], AoiTalkAuthConfig] | None = None,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self.config = config
        self.provider = provider or HttpAoiTalkProviderClient()
        self.clock = clock
        self.config_resolver = config_resolver
        self.pending = pending_store or AoiTalkAuthPendingStore(
            max_entries=config.max_pending,
            ttl_seconds=min(config.pending_ttl_seconds, _MAX_TTL_SECONDS),
            clock=clock,
        )

    def current_config(self) -> AoiTalkAuthConfig:
        config = self.config_resolver() if self.config_resolver is not None else self.config
        if not isinstance(config, AoiTalkAuthConfig) or not config.enabled:
            raise AoiTalkAuthConfigurationError()
        return config

    async def start(self) -> StartResult:
        config = self.current_config()
        state = _random_token()
        cookie = _random_token()
        verifier = _random_token()
        if not all(_TOKEN_RE.fullmatch(value) for value in (state, cookie, verifier)):
            raise AoiTalkAuthConfigurationError()
        key = await self.pending.create(
            state=state,
            cookie=cookie,
            code_verifier=verifier,
            config_hash=config.snapshot_hash,
            ttl_seconds=config.pending_ttl_seconds,
        )
        try:
            result = self.provider.create_authorization_request(
                config,
                state=state,
                code_challenge=_code_challenge(verifier),
            )
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, ProviderAuthorization):
                authorization = result
            elif isinstance(result, Mapping) and set(result) == {"authorization_url", "expires_in"}:
                if not isinstance(result["authorization_url"], str) or not isinstance(result["expires_in"], (int, float)) or isinstance(result["expires_in"], bool):
                    raise AoiTalkAuthProviderError()
                authorization = ProviderAuthorization(result["authorization_url"], result["expires_in"])
            else:
                raise AoiTalkAuthProviderError()
            # The HTTP client performs this validation; run it again for DI
            # fakes so an injected provider cannot create an open redirect.
            url = _validate_authorization_url(authorization.authorization_url, config.issuer, state)
            expiry = authorization.expires_in
            if not isinstance(expiry, (int, float)) or isinstance(expiry, bool) or not math.isfinite(float(expiry)) or not 0 < float(expiry) <= _MAX_TTL_SECONDS:
                raise AoiTalkAuthProviderError()
            if self.current_config().snapshot_hash != config.snapshot_hash:
                raise AoiTalkAuthPendingError("handoff configuration changed", status_code=409)
            # A provider may expire its request before the local upper bound;
            # use the smaller remote lifetime while keeping the global <=60s
            # invariant in the store.
            if float(expiry) < config.pending_ttl_seconds:
                await self.pending.invalidate(PendingHandle(key, config.snapshot_hash, _utc(self.clock())))
                key = await self.pending.create(
                    state=state,
                    cookie=cookie,
                    code_verifier=verifier,
                    config_hash=config.snapshot_hash,
                    ttl_seconds=float(expiry),
                )
            return StartResult(url, cookie, max(1, math.ceil(min(float(expiry), _MAX_TTL_SECONDS))))
        except asyncio.CancelledError:
            await self.pending.invalidate(PendingHandle(key, config.snapshot_hash, _utc(self.clock())))
            raise
        except Exception:
            await self.pending.invalidate(PendingHandle(key, config.snapshot_hash, _utc(self.clock())))
            raise

    async def callback(self, *, state: str, code: str, cookie: str) -> IdentityAssertion:
        if not _TOKEN_RE.fullmatch(state) or not _TOKEN_RE.fullmatch(code) or not _TOKEN_RE.fullmatch(cookie):
            raise AoiTalkAuthPendingError()
        config = self.current_config()
        handle = await self.pending.begin_callback(state=state, cookie=cookie)
        try:
            if handle.config_hash != config.snapshot_hash:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthPendingError("handoff configuration changed", status_code=409)
            raw_assertion = self.provider.exchange_code(
                config,
                code=code,
                state=state,
                code_verifier=handle.code_verifier or "",
            )
            if inspect.isawaitable(raw_assertion):
                raw_assertion = await raw_assertion
            now = _utc(self.clock())
            # Expiry is checked after the potentially slow provider await.
            grant = None
            if config.consumer_exchange_enabled:
                if not isinstance(raw_assertion, Mapping) or set(raw_assertion) != {"ticket", "expires_at", "renewal_proof", "source_expires_at", "identity"}:
                    raise AoiTalkAuthIdentityError()
                assertion = _validate_assertion(raw_assertion["identity"], config, now)
                ticket, proof = raw_assertion["ticket"], raw_assertion["renewal_proof"]
                expires, source = raw_assertion["expires_at"], raw_assertion["source_expires_at"]
                if (not isinstance(ticket, str) or not ticket or len(ticket) > 4096
                    or not isinstance(proof, str) or not proof or len(proof) > 4096
                    or any(ord(c) < 33 or ord(c) == 127 for c in ticket + proof)
                    or type(expires) is not int or type(source) is not int
                    or expires != assertion.exp or expires <= now.timestamp()
                    or expires > now.timestamp() + 60 or source <= now.timestamp() or expires > source):
                    raise AoiTalkAuthIdentityError()
                grant = PrivateConsumerGrant(ticket, expires, proof, source, config.client_id, "73", assertion.sub)
            else:
                assertion = _validate_assertion(raw_assertion, config, now)
            if self.current_config().snapshot_hash != handle.config_hash:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthPendingError("handoff configuration changed", status_code=409)
            if config.principal_for(assertion.iss, assertion.sub) is None:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthIdentityError("handoff identity is not mapped")
            await self.pending.complete_callback(handle, assertion, grant)
            return assertion
        except asyncio.CancelledError:
            await self.pending.callback_failed(handle, invalidate=True)
            raise
        except AoiTalkAuthProviderError:
            # A transport/5xx failure does not prove that the provider code
            # was consumed.  Keep the local request retryable.
            await self.pending.callback_failed(handle, invalidate=config.consumer_exchange_enabled)
            raise
        except AoiTalkAuthReceiverError:
            # Provider exchange consumed its code on success; any assertion
            # validation or mapping failure therefore burns the local row.
            await self.pending.callback_failed(handle, invalidate=True)
            raise
        except Exception as exc:
            # Transport errors leave the local request available for a retry.
            await self.pending.callback_failed(handle, invalidate=config.consumer_exchange_enabled)
            raise AoiTalkAuthProviderError() from exc

    async def complete(
        self,
        *,
        cookie: str,
        issue_credentials: Callable[[str], Any | Awaitable[Any]],
        credential_payload: Callable[[Any], Any | Awaitable[Mapping[str, Any]]],
        revoke_credentials: Callable[[Any], Any | Awaitable[Any]] | None = None,
        save_private_grant: Callable[..., Any] | None = None,
    ) -> Mapping[str, Any]:
        if not _TOKEN_RE.fullmatch(cookie):
            raise AoiTalkAuthPendingError()
        config = self.current_config()
        handle = await self.pending.begin_complete(cookie=cookie)
        credentials: Any | None = None

        async def cleanup_issued() -> None:
            if credentials is None or revoke_credentials is None:
                return
            try:
                result = revoke_credentials(credentials)
                if inspect.isawaitable(result):
                    await result
            except BaseException:  # noqa: BLE001 - cleanup must not replace the original fail-closed result
                # Best effort only: the response is still fail-closed and the
                # one-shot pending claim is already terminally invalidated.
                return

        try:
            if handle.config_hash != config.snapshot_hash or handle.assertion is None:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthPendingError("handoff configuration changed", status_code=409)
            assertion = _validate_assertion(handle.assertion.as_dict(), config, _utc(self.clock()))
            principal = config.principal_for(assertion.iss, assertion.sub)
            if principal is None:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthIdentityError("handoff identity is not mapped")
            issued_result = issue_credentials(principal)
            if inspect.isawaitable(issued_result):
                issued_result = await issued_result
            credentials = issued_result
            if handle.grant is not None:
                grant = handle.grant
                if (save_private_grant is None or grant.client_id != config.client_id
                    or grant.consumer_app != "73" or grant.subject != assertion.sub
                    or grant.source_expires_at <= _utc(self.clock()).timestamp()
                    or grant.expires_at <= _utc(self.clock()).timestamp()
                    or getattr(credentials, "principal_id", None) != principal
                    or not isinstance(getattr(credentials, "session_id", None), str)):
                    raise AoiTalkAuthIdentityError()
                saved = save_private_grant(session_id=credentials.session_id, principal_id=principal, grant=grant)
                if inspect.isawaitable(saved):
                    await saved
            # Both expiry and configuration are rechecked after issue awaits;
            # the canonical lifecycle itself rechecks current membership.
            if _utc(self.clock()) >= handle.expires_at:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthPendingError("handoff state expired")
            if self.current_config().snapshot_hash != handle.config_hash:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthPendingError("handoff configuration changed", status_code=409)
            payload = credential_payload(credentials)
            if inspect.isawaitable(payload):
                payload = await payload
            if _utc(self.clock()) >= handle.expires_at:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthPendingError("handoff state expired")
            if self.current_config().snapshot_hash != handle.config_hash:
                await self.pending.invalidate(handle)
                raise AoiTalkAuthPendingError("handoff configuration changed", status_code=409)
            if not isinstance(payload, Mapping):
                raise AoiTalkAuthProviderError()
            await self.pending.complete_success(handle)
            return payload
        except AoiTalkAuthReceiverError:
            await self.pending.invalidate(handle)
            await cleanup_issued()
            raise
        except asyncio.CancelledError:
            await self.pending.invalidate(handle)
            await cleanup_issued()
            raise
        except Exception as exc:
            await self.pending.invalidate(handle)
            await cleanup_issued()
            raise AoiTalkAuthProviderError() from exc


__all__ = [
    "AoiTalkAuthConfig",
    "AoiTalkAuthIdentityError",
    "AoiTalkAuthPendingError",
    "AoiTalkAuthPendingStore",
    "AoiTalkAuthProviderError",
    "AoiTalkAuthReceiver",
    "AoiTalkAuthReceiverError",
    "AoiTalkProvider",
    "HttpAoiTalkProviderClient",
    "IdentityAssertion",
    "PendingHandle",
    "ProviderAuthorization",
    "StartResult",
]
