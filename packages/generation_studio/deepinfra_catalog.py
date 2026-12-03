"""DeepInfra model catalog discovery and bounded TTL cache.

The catalog is deliberately separate from the prompt transport.  Constructing
the client/cache never performs network I/O; callers explicitly invoke
``get()`` or ``refresh()`` at an API refresh boundary or immediately before a
worker request.  Provider credentials are resolved only for the short-lived
HTTP request and are never retained in a snapshot or error object.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

DEEPINFRA_HOST = "api.deepinfra.com"
DEEPINFRA_MODELS_LIST_URL = "https://api.deepinfra.com/models/list"
DEEPINFRA_V1_MODELS_URL = "https://api.deepinfra.com/v1/models"
DEEPINFRA_CATALOG_DEFAULT_TTL_SECONDS = 300.0
DEEPINFRA_CATALOG_MAX_TTL_SECONDS = 86_400.0
DEEPINFRA_CATALOG_TIMEOUT_SECONDS = 15.0
DEEPINFRA_CATALOG_MAX_RESPONSE_BYTES = 8 * 1024 * 1024

# The current DeepInfra target keeps the historical public ID so saved
# Assistant selections, history rows, and Run manifests remain readable.
DEEPINFRA_TARGET_MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
DEEPINFRA_LEGACY_MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash-0731"
DEEPINFRA_PUBLIC_PROVIDER_ID = "llp_deepinfra_cloud"
DEEPINFRA_PUBLIC_LEGACY_MODEL_ID = "lmd_deepseek_v4_flash_0731"
DEEPINFRA_PUBLIC_TARGET_MODEL_ID = "lmd_deepinfra_deepseek_v41_flash_1017"
_PUBLIC_DYNAMIC_PREFIX = "lmd_deepinfra_"
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}$")


CatalogStatus = Literal["fresh", "stale", "unavailable"]


class DeepInfraCatalogError(RuntimeError):
    """Safe catalog failure carrying only a bounded diagnostic code."""

    _CODES = frozenset(
        {
            "catalog_missing_credentials",
            "catalog_timeout",
            "catalog_redirect_forbidden",
            "catalog_host_forbidden",
            "catalog_http_error",
            "catalog_response_too_large",
            "catalog_invalid_response",
            "catalog_transport_unavailable",
        }
    )

    def __init__(self, code: str) -> None:
        self.code = code if code in self._CODES else "catalog_transport_unavailable"
        # Never interpolate URLs, response bodies, exception text, or keys.
        super().__init__(self.code)


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and 0 < value <= 10_000_000:
        return value
    if isinstance(value, float) and value.is_integer() and 0 < value <= 10_000_000:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        try:
            parsed = int(value.strip(), 10)
        except ValueError:
            return None
        return parsed if 0 < parsed <= 10_000_000 else None
    return None


def _safe_deprecated(value: Any) -> bool | str | None:
    if isinstance(value, bool):
        return value
    # DeepInfra has returned timestamps/strings in deprecated fields. Preserve
    # bounded metadata rather than coercing a provider timestamp to false.
    if value is None:
        return None
    if isinstance(value, str):
        normalized = str(value).strip().lower()
        if normalized in {"false", "0", "no", "null", "none", ""}:
            return False
        if normalized in {"true", "1", "yes"}:
            return True
        return value.strip()[:128] or True
    if isinstance(value, (int, float)):
        return bool(value)
    return True


def _safe_tags(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        values: Sequence[Any] = (value,)
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = value
    else:
        return ()
    return tuple(dict.fromkeys(str(item).strip() for item in values if isinstance(item, str) and item.strip()))[:128]


def _safe_mapping(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        return MappingProxyType({})
    # The API metadata is treated as data.  Copy only JSON-compatible values,
    # recursively, so a provider response cannot mutate a cached record.
    def copy_json(item: Any) -> Any:
        if isinstance(item, Mapping):
            return {str(key): copy_json(child) for key, child in item.items() if isinstance(key, (str, int, float, bool))}
        if isinstance(item, (list, tuple)):
            return [copy_json(child) for child in item]
        if isinstance(item, bool):
            return item
        if isinstance(item, (int, float)):
            try:
                numeric = float(item)
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(numeric) or abs(numeric) > 1_000_000_000_000_000:
                return None
            return item
        if item is None or isinstance(item, str):
            return item
        return None

    return MappingProxyType(copy_json(value))


def _metadata_value(raw: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in raw:
            return raw[key]
    metadata = raw.get("metadata")
    if isinstance(metadata, Mapping):
        for key in keys:
            if key in metadata:
                return metadata[key]
    return None


@dataclass(frozen=True, slots=True)
class DeepInfraModelRecord:
    """One normalized, secret-free model row from a DeepInfra catalog."""

    model_id: str
    label: str = ""
    model_type: str | None = None
    tags: tuple[str, ...] = ()
    max_tokens: int | None = None
    context_length: int | None = None
    deprecated: bool | None = None
    replaced_by: str | None = None
    pricing: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    source: str = "unknown"

    @property
    def is_deprecated(self) -> bool:
        if self.deprecated is True:
            return True
        if isinstance(self.deprecated, str):
            return self.deprecated.strip().lower() not in {"", "false", "0", "no", "null", "none"}
        return bool(self.replaced_by)

    @property
    def supports_structured_output(self) -> bool | None:
        tags = {tag.casefold().replace("_", "-") for tag in self.tags}
        if "structured-output" in tags or "json" in tags:
            return True
        if self.tags:
            return None
        return None

    @property
    def supports_reasoning(self) -> bool | None:
        tags = {tag.casefold() for tag in self.tags}
        if "reasoning" in tags:
            return True
        if self.tags:
            return None
        return None

    @property
    def supports_tools(self) -> bool | None:
        tags = {tag.casefold() for tag in self.tags}
        if "tools" in tags or "tool-use" in tags:
            return True
        if self.tags:
            return None
        return None

    @property
    def public_model_id(self) -> str:
        return deepinfra_public_model_id(self.model_id)

    @classmethod
    def from_payload(cls, raw: Mapping[str, Any], *, source: str) -> DeepInfraModelRecord | None:
        if not isinstance(raw, Mapping):
            return None
        model_id = _metadata_value(raw, "model_name", "id", "name", "model")
        if not isinstance(model_id, str):
            return None
        model_id = model_id.strip()
        if not model_id or not _MODEL_ID_RE.fullmatch(model_id):
            return None
        tags = _safe_tags(_metadata_value(raw, "tags", "capabilities"))
        model_type = _metadata_value(raw, "type", "model_type")
        model_type = model_type.strip() if isinstance(model_type, str) and model_type.strip() else None
        max_tokens = _safe_int(_metadata_value(raw, "max_tokens", "max_output_tokens"))
        context_length = _safe_int(_metadata_value(raw, "context_length", "context_window", "max_context_tokens"))
        # /models/list's max_tokens is the model context limit, while the
        # OpenAI-shaped /v1/models response may expose a separate output cap.
        if source == "models_list":
            context_length = context_length or max_tokens
            max_tokens = None
        deprecated_raw = _metadata_value(raw, "deprecated", "is_deprecated")
        replaced_by_raw = _metadata_value(raw, "replaced_by", "replacement", "replacedBy")
        replaced_by = replaced_by_raw.strip()[:256] if isinstance(replaced_by_raw, str) and replaced_by_raw.strip() else None
        pricing = _safe_mapping(_metadata_value(raw, "pricing", "price"))
        label_raw = _metadata_value(raw, "display_name", "label", "name")
        label = label_raw.strip() if isinstance(label_raw, str) and label_raw.strip() else model_id.rsplit("/", 1)[-1]
        return cls(
            model_id=model_id,
            label=label[:256],
            model_type=model_type,
            tags=tags,
            max_tokens=max_tokens,
            context_length=context_length,
            deprecated=_safe_deprecated(deprecated_raw),
            replaced_by=replaced_by,
            pricing=pricing,
            source=source,
        )

    def merge(self, other: DeepInfraModelRecord) -> DeepInfraModelRecord:
        """Merge list/v1 metadata, preferring non-empty values from ``other``."""

        return DeepInfraModelRecord(
            model_id=self.model_id,
            label=other.label if other.label and other.label != other.model_id.rsplit("/", 1)[-1] else self.label,
            model_type=other.model_type or self.model_type,
            tags=tuple(dict.fromkeys((*self.tags, *other.tags))),
            max_tokens=other.max_tokens if other.max_tokens is not None else self.max_tokens,
            context_length=other.context_length if other.context_length is not None else self.context_length,
            deprecated=other.deprecated if other.deprecated is not None else self.deprecated,
            replaced_by=other.replaced_by or self.replaced_by,
            pricing=other.pricing if other.pricing else self.pricing,
            source="merged" if self.source != other.source else self.source,
        )


def _is_llm_record(record: DeepInfraModelRecord) -> bool:
    if record.model_id in {DEEPINFRA_TARGET_MODEL_ID, DEEPINFRA_LEGACY_MODEL_ID}:
        return True
    model_type = (record.model_type or "").casefold().replace("_", "-")
    if model_type in {"image-generation", "image", "embedding", "rerank", "audio", "speech", "moderation"}:
        return False
    if model_type.startswith(("image-", "embedding-", "rerank-", "audio-")):
        return False
    if model_type in {"text-generation", "text-generation-inference", "chat", "llm", "language-model"}:
        return True
    tags = {tag.casefold().replace("_", "-") for tag in record.tags}
    return bool(tags.intersection({"chat", "text-generation", "reasoning", "structured-output", "tools", "vlm"}))


def _parse_rows(payload: Any, *, source: str) -> tuple[DeepInfraModelRecord, ...]:
    if source == "models_list":
        rows = payload if isinstance(payload, list) else None
    else:
        rows = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        raise DeepInfraCatalogError("catalog_invalid_response")
    parsed: list[DeepInfraModelRecord] = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            continue
        record = DeepInfraModelRecord.from_payload(raw, source=source)
        if record is not None and _is_llm_record(record):
            parsed.append(record)
    return tuple(parsed)


def parse_models_list(payload: Any) -> tuple[DeepInfraModelRecord, ...]:
    """Parse DeepInfra's array-shaped ``/models/list`` response."""

    return _parse_rows(payload, source="models_list")


def parse_v1_models(payload: Any) -> tuple[DeepInfraModelRecord, ...]:
    """Parse OpenAI-shaped ``/v1/models`` response (``{"data": [...]}``)."""

    return _parse_rows(payload, source="v1_models")


def merge_catalog_models(*groups: Sequence[DeepInfraModelRecord]) -> tuple[DeepInfraModelRecord, ...]:
    """Merge rows from both DeepInfra endpoints without losing tombstones."""

    merged: dict[str, DeepInfraModelRecord] = {}
    for group in groups:
        for record in group:
            previous = merged.get(record.model_id)
            merged[record.model_id] = record if previous is None else previous.merge(record)
    return tuple(merged[key] for key in sorted(merged))


def deepinfra_public_model_id(model_id: str) -> str:
    """Return the stable public opaque ID for one provider model ID."""

    if model_id == DEEPINFRA_TARGET_MODEL_ID:
        return DEEPINFRA_PUBLIC_TARGET_MODEL_ID
    if model_id == DEEPINFRA_LEGACY_MODEL_ID:
        return DEEPINFRA_PUBLIC_LEGACY_MODEL_ID
    digest = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:24]
    return _PUBLIC_DYNAMIC_PREFIX + digest


def deepinfra_model_id_from_public(public_model_id: str, records: Sequence[DeepInfraModelRecord]) -> str | None:
    """Resolve a public ID using the current/last-known catalog only."""

    if public_model_id == DEEPINFRA_PUBLIC_TARGET_MODEL_ID:
        return DEEPINFRA_TARGET_MODEL_ID
    if public_model_id == DEEPINFRA_PUBLIC_LEGACY_MODEL_ID:
        return DEEPINFRA_LEGACY_MODEL_ID
    for record in records:
        if record.public_model_id == public_model_id:
            return record.model_id
    return None


@dataclass(frozen=True, slots=True)
class DeepInfraCatalogSnapshot:
    models: tuple[DeepInfraModelRecord, ...]
    status: CatalogStatus
    fetched_at: datetime | None
    expires_at: datetime | None
    error_code: str | None = None
    source: str = "deepinfra"

    @property
    def target(self) -> DeepInfraModelRecord | None:
        return next((row for row in self.models if row.model_id == DEEPINFRA_TARGET_MODEL_ID), None)

    def model(self, model_id: str) -> DeepInfraModelRecord | None:
        return next((row for row in self.models if row.model_id == model_id), None)

    def public(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "status": self.status,
            "fetched_at": self.fetched_at.isoformat() if self.fetched_at else None,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            **({"error_code": self.error_code} if self.error_code else {}),
        }


def _utc_now() -> datetime:
    return datetime.now(UTC)


class DeepInfraCatalogClient:
    """Bounded, redirect-free fetcher for DeepInfra catalog endpoints."""

    def __init__(
        self,
        *,
        api_key_resolver: Callable[[], str | None | Awaitable[str | None]] | None = None,
        timeout_seconds: float = DEEPINFRA_CATALOG_TIMEOUT_SECONDS,
        max_response_bytes: int = DEEPINFRA_CATALOG_MAX_RESPONSE_BYTES,
        transport: Any | None = None,
        endpoints: Sequence[str] = (DEEPINFRA_MODELS_LIST_URL, DEEPINFRA_V1_MODELS_URL),
    ) -> None:
        if timeout_seconds <= 0 or timeout_seconds > 120:
            raise ValueError("catalog timeout is outside the safe range")
        if max_response_bytes < 1 or max_response_bytes > 32 * 1024 * 1024:
            raise ValueError("catalog response limit is outside the safe range")
        normalized: list[str] = []
        for endpoint in endpoints:
            self._validate_endpoint(endpoint)
            if endpoint not in normalized:
                normalized.append(endpoint)
        if not normalized:
            raise ValueError("catalog requires at least one endpoint")
        self._api_key_resolver = api_key_resolver
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.transport = transport
        self.endpoints = tuple(normalized)

    @staticmethod
    def _validate_endpoint(endpoint: str) -> None:
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme.lower() != "https"
            or parsed.hostname != DEEPINFRA_HOST
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.port not in {None, 443}
            or parsed.path not in {"/models/list", "/v1/models"}
        ):
            raise ValueError("catalog endpoint is outside the server-owned allowlist")

    async def _headers(self) -> dict[str, str]:
        key: str | None = None
        try:
            raw = self._api_key_resolver() if self._api_key_resolver is not None else os.environ.get("DEEPINFRA_API_KEY", "")
            if inspect.isawaitable(raw):
                raw = await raw
            if isinstance(raw, str) and raw.strip():
                key = raw.strip()
        except Exception:  # noqa: BLE001 - resolver failures are secret-free unavailable
            # Missing/failed resolution is represented by a fixed code.  Do
            # not let resolver text reach logs or API responses.
            raise DeepInfraCatalogError("catalog_missing_credentials") from None
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @staticmethod
    def _transport_result(result: Any) -> tuple[int, bool, bytes, Any]:
        if isinstance(result, httpx.Response):
            return result.status_code, result.is_redirect, result.content, result
        if isinstance(result, tuple) and len(result) >= 2:
            status = int(result[0])
            body = result[1]
            if isinstance(body, (bytes, bytearray)):
                return status, status in {301, 302, 303, 307, 308}, bytes(body), body
            raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return status, status in {301, 302, 303, 307, 308}, raw, body
        body = result
        if isinstance(body, (bytes, bytearray)):
            return 200, False, bytes(body), body
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return 200, False, raw, body

    async def _get_json(self, endpoint: str, headers: Mapping[str, str]) -> Any:
        if self.transport is not None:
            method: Callable[..., Any] | None = None
            for name in ("get_json", "request_json", "get"):
                candidate = getattr(self.transport, name, None)
                if callable(candidate):
                    method = candidate
                    break
            if method is None and callable(self.transport):
                method = self.transport
            if method is None:
                raise DeepInfraCatalogError("catalog_transport_unavailable")
            try:
                try:
                    result = method(
                        endpoint,
                        headers=dict(headers),
                        timeout=self.timeout_seconds,
                        follow_redirects=False,
                        max_bytes=self.max_response_bytes,
                    )
                except TypeError:
                    try:
                        result = method(endpoint, dict(headers), self.timeout_seconds)
                    except TypeError:
                        result = method(endpoint)
                if inspect.isawaitable(result):
                    result = await asyncio.wait_for(result, timeout=self.timeout_seconds)
            except TimeoutError:
                raise DeepInfraCatalogError("catalog_timeout") from None
            except DeepInfraCatalogError:
                raise
            except Exception:  # noqa: BLE001 - transport failures map to a fixed code
                raise DeepInfraCatalogError("catalog_transport_unavailable") from None
            status, redirected, raw, body = self._transport_result(result)
        else:
            try:
                async with httpx.AsyncClient(
                    follow_redirects=False,
                    timeout=self.timeout_seconds,
                    trust_env=False,
                ) as client, client.stream("GET", endpoint, headers=dict(headers)) as response:
                    if response.is_redirect or response.status_code in {301, 302, 303, 307, 308}:
                        raise DeepInfraCatalogError("catalog_redirect_forbidden")
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > self.max_response_bytes:
                            raise DeepInfraCatalogError("catalog_response_too_large")
                        chunks.append(chunk)
                    raw = b"".join(chunks)
                    status = response.status_code
                    redirected = response.is_redirect
                    body = raw
            except (TimeoutError, httpx.TimeoutException):
                raise DeepInfraCatalogError("catalog_timeout") from None
            except DeepInfraCatalogError:
                raise
            except Exception:  # noqa: BLE001 - HTTP failures map to a fixed code
                raise DeepInfraCatalogError("catalog_transport_unavailable") from None
        if redirected or status in {301, 302, 303, 307, 308}:
            raise DeepInfraCatalogError("catalog_redirect_forbidden")
        if len(raw) > self.max_response_bytes:
            raise DeepInfraCatalogError("catalog_response_too_large")
        if status < 200 or status >= 300:
            raise DeepInfraCatalogError("catalog_http_error")
        if isinstance(body, httpx.Response):
            try:
                return body.json()
            except (ValueError, TypeError, json.JSONDecodeError):
                raise DeepInfraCatalogError("catalog_invalid_response") from None
        if isinstance(body, (bytes, bytearray)):
            try:
                return json.loads(bytes(body).decode("utf-8"))
            except (ValueError, TypeError, UnicodeError, json.JSONDecodeError):
                raise DeepInfraCatalogError("catalog_invalid_response") from None
        if not isinstance(body, (Mapping, list)):
            raise DeepInfraCatalogError("catalog_invalid_response")
        return body

    async def fetch(self) -> tuple[DeepInfraModelRecord, ...]:
        """Fetch and merge both supported endpoint response shapes."""

        headers = await self._headers()
        groups: list[tuple[DeepInfraModelRecord, ...]] = []
        errors: list[DeepInfraCatalogError] = []
        for endpoint in self.endpoints:
            try:
                payload = await self._get_json(endpoint, headers)
                source = "models_list" if endpoint.endswith("/models/list") else "v1_models"
                groups.append(_parse_rows(payload, source=source))
            except DeepInfraCatalogError as exc:
                errors.append(exc)
        if not groups:
            # Prefer a deterministic credential/timeout/etc. code if all
            # endpoints failed; endpoint ordering is server-owned.
            raise errors[0] if errors else DeepInfraCatalogError("catalog_invalid_response")
        merged = merge_catalog_models(*groups)
        return merged


class DeepInfraCatalogCache:
    """Async-safe TTL cache with stale-on-error behavior."""

    def __init__(
        self,
        client: DeepInfraCatalogClient | None = None,
        *,
        ttl_seconds: float = DEEPINFRA_CATALOG_DEFAULT_TTL_SECONDS,
        failure_cooldown_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
        now: Callable[[], datetime] | None = None,
        initial_snapshot: DeepInfraCatalogSnapshot | None = None,
    ) -> None:
        if ttl_seconds <= 0 or ttl_seconds > DEEPINFRA_CATALOG_MAX_TTL_SECONDS:
            raise ValueError("catalog TTL is outside the safe range")
        cooldown = min(ttl_seconds, 30.0) if failure_cooldown_seconds is None else float(failure_cooldown_seconds)
        if cooldown <= 0 or cooldown > DEEPINFRA_CATALOG_MAX_TTL_SECONDS:
            raise ValueError("catalog failure cooldown is outside the safe range")
        self.client = client or DeepInfraCatalogClient()
        self.ttl_seconds = float(ttl_seconds)
        self.failure_cooldown_seconds = cooldown
        self._clock = clock
        self._now = now or _utc_now
        self._snapshot = initial_snapshot
        self._monotonic_fetched: float | None = None
        self._retry_after_monotonic: float | None = None
        self._lock = asyncio.Lock()

    def _monotonic(self) -> float:
        if self._clock is not None:
            return float(self._clock())
        import time

        return time.monotonic()

    def peek(self) -> DeepInfraCatalogSnapshot | None:
        """Return the current snapshot without any network I/O."""

        return self._snapshot

    def _is_fresh(self) -> bool:
        if self._snapshot is None or self._snapshot.status != "fresh" or self._monotonic_fetched is None:
            return False
        return self._monotonic() < self._monotonic_fetched + self.ttl_seconds

    def _in_failure_cooldown(self) -> bool:
        return self._retry_after_monotonic is not None and self._monotonic() < self._retry_after_monotonic

    async def get(self, *, refresh: bool = False) -> DeepInfraCatalogSnapshot:
        """Return a fresh/TTL snapshot, fetching only when needed."""

        if not refresh and self._is_fresh():
            assert self._snapshot is not None
            return self._snapshot
        if not refresh and self._snapshot is not None and self._in_failure_cooldown():
            return self._snapshot
        async with self._lock:
            if not refresh and self._is_fresh():
                assert self._snapshot is not None
                return self._snapshot
            if not refresh and self._snapshot is not None and self._in_failure_cooldown():
                return self._snapshot
            return await self._refresh_locked()

    async def refresh(self) -> DeepInfraCatalogSnapshot:
        return await self.get(refresh=True)

    async def _refresh_locked(self) -> DeepInfraCatalogSnapshot:
        observed = self._now()
        try:
            models = await self.client.fetch()
        except DeepInfraCatalogError as exc:
            self._retry_after_monotonic = self._monotonic() + self.failure_cooldown_seconds
            previous = self._snapshot
            if previous is not None and previous.models:
                snapshot = DeepInfraCatalogSnapshot(
                    models=previous.models,
                    status="stale",
                    fetched_at=previous.fetched_at,
                    expires_at=previous.expires_at,
                    error_code=exc.code,
                )
            else:
                snapshot = DeepInfraCatalogSnapshot(
                    models=(), status="unavailable", fetched_at=None, expires_at=None, error_code=exc.code
                )
            self._snapshot = snapshot
            return snapshot
        except Exception:  # noqa: BLE001 - project failures map to safe stale state
            # Parser/transport implementation failures must never expose raw
            # provider text or turn a capabilities read into a 500.
            exc = DeepInfraCatalogError("catalog_invalid_response")
            self._retry_after_monotonic = self._monotonic() + self.failure_cooldown_seconds
            previous = self._snapshot
            if previous is not None and previous.models:
                snapshot = DeepInfraCatalogSnapshot(
                    models=previous.models,
                    status="stale",
                    fetched_at=previous.fetched_at,
                    expires_at=previous.expires_at,
                    error_code=exc.code,
                )
            else:
                snapshot = DeepInfraCatalogSnapshot(
                    models=(), status="unavailable", fetched_at=None, expires_at=None, error_code=exc.code
                )
            self._snapshot = snapshot
            return snapshot
        expires = observed + timedelta(seconds=self.ttl_seconds)
        snapshot = DeepInfraCatalogSnapshot(
            models=tuple(models), status="fresh", fetched_at=observed, expires_at=expires
        )
        self._snapshot = snapshot
        self._monotonic_fetched = self._monotonic()
        self._retry_after_monotonic = None
        return snapshot

    def resolve_model(self, model_id: str) -> DeepInfraModelRecord | None:
        snapshot = self._snapshot
        return snapshot.model(model_id) if snapshot is not None else None

    def resolve_public_model(self, public_model_id: str) -> str | None:
        snapshot = self._snapshot
        return deepinfra_model_id_from_public(public_model_id, snapshot.models if snapshot else ())


__all__ = [
    "DEEPINFRA_CATALOG_DEFAULT_TTL_SECONDS",
    "DEEPINFRA_CATALOG_MAX_RESPONSE_BYTES",
    "DEEPINFRA_CATALOG_TIMEOUT_SECONDS",
    "DEEPINFRA_HOST",
    "DEEPINFRA_LEGACY_MODEL_ID",
    "DEEPINFRA_MODELS_LIST_URL",
    "DEEPINFRA_PUBLIC_LEGACY_MODEL_ID",
    "DEEPINFRA_PUBLIC_PROVIDER_ID",
    "DEEPINFRA_PUBLIC_TARGET_MODEL_ID",
    "DEEPINFRA_TARGET_MODEL_ID",
    "DEEPINFRA_V1_MODELS_URL",
    "CatalogStatus",
    "DeepInfraCatalogCache",
    "DeepInfraCatalogClient",
    "DeepInfraCatalogError",
    "DeepInfraCatalogSnapshot",
    "DeepInfraModelRecord",
    "deepinfra_model_id_from_public",
    "deepinfra_public_model_id",
    "merge_catalog_models",
    "parse_models_list",
    "parse_v1_models",
]
