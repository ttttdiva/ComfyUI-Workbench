"""Bounded async OpenAI-compatible Chat Completions client.

The client is intentionally small and provider-neutral.  It owns the HTTP
security boundary (host allowlist, HTTPS/loopback policy, no proxy inheritance,
no redirects), response-size bound, retries, cancellation, and safe error
classification.  It does not expose a streaming API; callers receive one
bounded JSON completion result.
"""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from .errors import (
    InvalidResponse,
    ProviderHTTPError,
    ResponseTooLarge,
    TransportCancelled,
    TransportError,
    redact_text,
)
from .schemas import build_json_schema_response_format


_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_ALLOWED_HOSTS = ("api.deepinfra.com",)
_DEFAULT_TIMEOUT_SECONDS = 60.0
_DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_DEFAULT_MAX_ATTEMPTS = 3
_MAX_ERROR_BODY_BYTES = 1200
_MAX_REQUEST_BYTES = 8 * 1024 * 1024
_KNOWN_ALLOWED_HOSTS = frozenset(
    {
        # Server-owned remote OpenAI-compatible providers used by the bridge.
        "api.deepinfra.com",
        "api.openai.com",
        "openrouter.ai",
        "api.moonshot.ai",
        "api.deepseek.com",
        "api.groq.com",
        "generativelanguage.googleapis.com",
        "api.anthropic.com",
        "api.x.ai",
        "ai-gateway.vercel.sh",
        # Explicit loopback is allowed only with the HTTP opt-in below.
        "localhost",
        "127.0.0.1",
        "::1",
    }
)


def _http_diagnostic_kind(body: Any, status: int) -> str:
    """Return the bounded HTTP diagnostic kind without retaining the body."""

    try:
        from packages.generation_studio.llm_refusal import diagnostic_kind_for_http_error
    except ImportError:  # source-tree invocation
        try:
            from generation_studio.llm_refusal import diagnostic_kind_for_http_error
        except ImportError:
            return "http_error"
    return diagnostic_kind_for_http_error(body, status) or "http_error"


def _normalise_hosts(hosts: Iterable[str] | str | None) -> frozenset[str]:
    if hosts is None:
        return frozenset()
    if isinstance(hosts, str):
        hosts = (hosts,)
    result: set[str] = set()
    for value in hosts:
        host = str(value).strip().lower().rstrip(".")
        if not host:
            continue
        # Host allowlists are names or literal IPs, never URL fragments.
        if "://" in host or "/" in host or "@" in host:
            raise ValueError("allowed_hosts must contain host names only")
        result.add(host)
    return frozenset(result)


def _host_allowed(host: str, allowed_hosts: frozenset[str]) -> bool:
    candidate = host.lower().rstrip(".")
    if candidate in allowed_hosts:
        return True
    # Supporting an explicit ``*.example.com`` entry is useful for a gateway,
    # while avoiding implicit suffix matching (``evil-example.com``).
    return any(
        item.startswith("*.") and candidate.endswith(item[1:]) and candidate != item[2:]
        for item in allowed_hosts
    )


def _is_loopback_host(host: str) -> bool:
    value = host.lower().rstrip(".")
    if value == "localhost":
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def _validate_url(
    base_url: str,
    *,
    allowed_hosts: frozenset[str],
    allow_loopback_http: bool,
) -> str:
    value = str(base_url or "").strip().rstrip("/")
    if not value:
        raise ValueError("base_url is required")
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
    except ValueError as exc:
        raise ValueError("base_url is invalid") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise ValueError("base_url must use HTTP(S) and include a host")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain credentials, query, or fragment")
    host = host.lower().rstrip(".")
    if parsed.scheme.lower() == "http":
        if not allow_loopback_http or not _is_loopback_host(host):
            raise ValueError("HTTP is allowed only for an opted-in loopback endpoint")
    elif not _host_allowed(host, allowed_hosts):
        raise ValueError("base_url host is not in the provider allowlist")
    # For HTTP loopback, an explicit host allowlist (when supplied) is still a
    # useful second gate.  Empty allowlists are accepted only for loopback so a
    # local ephemeral test server need not duplicate the host in config.
    if parsed.scheme.lower() == "http" and allowed_hosts and not _host_allowed(host, allowed_hosts):
        raise ValueError("base_url host is not in the provider allowlist")
    return value


def _join_chat_endpoint(base_url: str) -> str:
    path = urlsplit(base_url).path.rstrip("/")
    if path.endswith("/chat/completions"):
        return base_url
    return f"{base_url}/chat/completions"


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Configuration for one server-owned OpenAI-compatible endpoint."""

    base_url: str
    api_key: str | None = field(default=None, repr=False)
    allowed_hosts: Iterable[str] | str = field(default_factory=lambda: _DEFAULT_ALLOWED_HOSTS)
    allow_loopback_http: bool = False
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS
    max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS

    def __post_init__(self) -> None:
        hosts = _normalise_hosts(self.allowed_hosts)
        object.__setattr__(self, "allowed_hosts", hosts)
        value = _validate_url(
            self.base_url,
            allowed_hosts=hosts,
            allow_loopback_http=bool(self.allow_loopback_http),
        )
        object.__setattr__(self, "base_url", value)
        key = None if self.api_key is None else str(self.api_key).strip()
        object.__setattr__(self, "api_key", key or None)
        try:
            timeout = float(self.timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_seconds must be a finite positive number") from exc
        if not math.isfinite(timeout) or timeout <= 0 or timeout > 600:
            raise ValueError("timeout_seconds must be between 0 and 600")
        object.__setattr__(self, "timeout_seconds", timeout)
        try:
            max_bytes = int(self.max_response_bytes)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_response_bytes must be a positive integer") from exc
        if max_bytes < 1 or max_bytes > 64 * 1024 * 1024:
            raise ValueError("max_response_bytes is outside the safety bound")
        object.__setattr__(self, "max_response_bytes", max_bytes)
        try:
            attempts = int(self.max_attempts)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_attempts must be a positive integer") from exc
        if attempts < 1 or attempts > 10:
            raise ValueError("max_attempts is outside the safety bound")
        object.__setattr__(self, "max_attempts", attempts)


@dataclass(frozen=True)
class ChatCompletionsResult:
    """Normalized result returned by :meth:`OpenAICompatibleClient.chat_completions`."""

    content: str
    body: dict[str, Any]
    model: str | None = None
    request_id: str | None = None


# Friendly aliases used by callers that call this operation a chat result.
ChatCompletionResult = ChatCompletionsResult
OpenAICompatibleResult = ChatCompletionsResult


class OpenAICompatibleClient:
    """Async, non-streaming OpenAI-compatible chat client."""

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not isinstance(config, OpenAICompatibleConfig):
            raise TypeError("config must be an OpenAICompatibleConfig")
        self.config = config
        self._transport = transport

    def __repr__(self) -> str:  # pragma: no cover - defensive secret boundary
        return (
            f"{type(self).__name__}(base_url={self.config.base_url!r}, "
            f"allowed_hosts={sorted(self.config.allowed_hosts)!r})"
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _payload(
        self,
        messages: Iterable[Mapping[str, Any]],
        model: str,
        response_schema: Mapping[str, Any] | None,
        schema_name: str,
        extra_body: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if isinstance(messages, (str, bytes)):
            raise TypeError("messages must be an iterable of mappings")
        normalised_messages: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, Mapping):
                raise TypeError("each message must be a mapping")
            normalised_messages.append(dict(message))
        selected_model = str(model or "").strip()
        if not selected_model or len(selected_model) > 512:
            raise ValueError("model must be a non-empty bounded string")
        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": normalised_messages,
            "stream": False,
        }
        if response_schema is not None:
            payload["response_format"] = build_json_schema_response_format(
                response_schema,
                schema_name,
            )
        if extra_body:
            if not isinstance(extra_body, Mapping):
                raise TypeError("extra_body must be a mapping")
            # Preserve server-owned routing fields even if a provider-specific
            # extension accidentally supplies them.
            for key, value in extra_body.items():
                key_text = str(key)
                if key_text in {"model", "messages", "stream"}:
                    continue
                if key_text == "response_format" and response_schema is not None:
                    continue
                payload[key_text] = value
        return payload

    @staticmethod
    async def _await_with_cancel(
        awaitable: Any,
        cancel_event: Any,
        timeout_seconds: float,
    ) -> Any:
        task = asyncio.ensure_future(awaitable)
        cancel_task: asyncio.Task[Any] | None = None
        try:
            if cancel_event is None:
                try:
                    return await asyncio.wait_for(task, timeout=timeout_seconds)
                except asyncio.TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise TransportError("provider request timed out") from None
            is_set = getattr(cancel_event, "is_set", None)
            if callable(is_set) and is_set():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise TransportCancelled
            wait_method = getattr(cancel_event, "wait", None)
            if not callable(wait_method):
                return await asyncio.wait_for(task, timeout=timeout_seconds)
            cancel_wait = wait_method()
            if inspect.isawaitable(cancel_wait):
                cancel_task = asyncio.ensure_future(cancel_wait)
                done, _ = await asyncio.wait(
                    {task, cancel_task},
                    timeout=timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise TransportError("provider request timed out") from None
                if cancel_task in done:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise TransportCancelled
                return await task
            return await asyncio.wait_for(task, timeout=timeout_seconds)
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise TransportCancelled from None
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)

    @staticmethod
    async def _read_response(response: httpx.Response, max_bytes: int) -> bytes:
        data = bytearray()
        try:
            async for chunk in response.aiter_bytes():
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise ResponseTooLarge(max_bytes)
        except ResponseTooLarge:
            raise
        return bytes(data)

    def _request_id(
        self,
        response: httpx.Response,
        body: Mapping[str, Any] | None = None,
        *,
        secret: str | None = None,
    ) -> str | None:
        redaction_secret = secret if secret is not None else self.config.api_key or ""
        for key in ("x-request-id", "request-id", "x-correlation-id"):
            value = response.headers.get(key)
            if value:
                return redact_text(value, redaction_secret, limit=256)
        if body is not None:
            value = body.get("request_id") or body.get("requestId") or body.get("id")
            if isinstance(value, str) and value:
                return redact_text(value, redaction_secret, limit=256)
        return None

    def _parse_result(
        self,
        body: Any,
        response: httpx.Response,
        *,
        require_json_object: bool = False,
        allow_json_object_recovery: bool = False,
        request_secret: str | None = None,
    ) -> ChatCompletionsResult:
        if not isinstance(body, dict):
            raise InvalidResponse("provider response must be a JSON object", diagnostic_kind="typed_validation")
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise InvalidResponse("provider response has no chat choices", diagnostic_kind="typed_validation")
        message = choices[0].get("message")
        if not isinstance(message, Mapping):
            raise InvalidResponse("provider response has no assistant message", diagnostic_kind="typed_validation")
        refusal_text = message.get("refusal")
        if isinstance(refusal_text, str) and refusal_text.strip():
            raise InvalidResponse("provider refused the request", diagnostic_kind="structured_refusal")
        choice_finish_reason = str(choices[0].get("finish_reason") or "").lower()
        if choice_finish_reason in {"content_filter", "content_filter_policy"}:
            raise InvalidResponse("provider refused the request", diagnostic_kind="content_filter")
        content_value = message.get("content")
        if isinstance(content_value, str):
            content = content_value
            try:
                from packages.generation_studio.llm_refusal import looks_like_refusal_text
            except ImportError:  # source-tree invocation
                try:
                    from generation_studio.llm_refusal import looks_like_refusal_text
                except ImportError:
                    looks_like_refusal_text = None
            if callable(looks_like_refusal_text) and looks_like_refusal_text(content_value):
                raise InvalidResponse("provider refused the request", diagnostic_kind="text_refusal")
        elif isinstance(content_value, list):
            chunks: list[str] = []
            for item in content_value:
                if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                    chunks.append(item["text"])
            if not chunks:
                if not (allow_json_object_recovery and isinstance(message.get("reasoning_content"), (str, list))):
                    raise InvalidResponse("provider assistant content is empty", diagnostic_kind="typed_validation")
                content = ""
            else:
                content = "".join(chunks)
        elif (
            choice_finish_reason == "tool_calls"
            and isinstance(message.get("tool_calls"), list)
            and bool(message.get("tool_calls"))
            and not require_json_object
        ):
            # Native function-call turns may have no assistant text. Preserve
            # the complete bounded response body for the server-side executor;
            # typed Canvas schemas are only enforced on the final turn.
            content = ""
        elif allow_json_object_recovery and isinstance(message.get("reasoning_content"), (str, list)):
            # Some llama.cpp templates put the final object only in the
            # reasoning_content channel.  Keep that trace in the bounded body
            # for the local domain parser, but do not expose it as result.content.
            content = ""
        else:
            raise InvalidResponse("provider assistant content is invalid", diagnostic_kind="typed_validation")
        if choice_finish_reason == "length":
            raise InvalidResponse("provider response was truncated", diagnostic_kind="typed_validation")
        if require_json_object and not allow_json_object_recovery:
            try:
                parsed_content = json.loads(content)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise InvalidResponse("provider assistant content is not valid JSON", diagnostic_kind="json_parse") from exc
            if not isinstance(parsed_content, dict):
                raise InvalidResponse("provider assistant content must be a JSON object", diagnostic_kind="typed_validation")
        model = body.get("model")
        model_value = str(model) if isinstance(model, str) and model else None
        return ChatCompletionsResult(
            content=content,
            body=body,
            model=model_value,
            request_id=self._request_id(response, body, secret=request_secret),
        )

    async def chat_completions(
        self,
        messages: Iterable[Mapping[str, Any]],
        model: str,
        response_schema: Mapping[str, Any] | None = None,
        schema_name: str = "response",
        timeout_seconds: float | None = None,
        cancel_event: Any | None = None,
        extra_body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        allow_json_object_recovery: bool = False,
    ) -> ChatCompletionsResult:
        """POST one bounded non-streaming Chat Completion request."""

        payload = self._payload(messages, model, response_schema, schema_name, extra_body)
        try:
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise InvalidResponse("request body is not JSON serializable", diagnostic_kind="json_parse") from exc
        if len(encoded) > _MAX_REQUEST_BYTES:
            raise TransportError("provider request body exceeds the safety limit")
        timeout = self.config.timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0 or timeout > 600:
            raise ValueError("timeout_seconds must be between 0 and 600")
        endpoint = _join_chat_endpoint(self.config.base_url)
        # Re-validate on each call in case a caller mutated a custom mapping
        # before constructing Config (the dataclass itself is frozen).
        _validate_url(
            self.config.base_url,
            allowed_hosts=self.config.allowed_hosts,
            allow_loopback_http=self.config.allow_loopback_http,
        )
        request_headers = self._headers()
        if headers is not None:
            if not isinstance(headers, Mapping):
                raise TypeError("headers must be a mapping")
            # Per-request headers are an ephemeral integration seam.  They are
            # never stored on config/client and therefore cannot enter repr or
            # provenance.  Keep only ordinary HTTP header values.
            for key, value in headers.items():
                key_text = str(key)
                if key_text.lower() == "authorization" or key_text.lower() in {
                    "accept",
                    "content-type",
                }:
                    for existing_key in tuple(request_headers):
                        if existing_key.lower() == key_text.lower():
                            del request_headers[existing_key]
                    canonical_key = "Authorization" if key_text.lower() == "authorization" else key_text
                    request_headers[canonical_key] = str(value)
        # Per-request Authorization may intentionally replace the configured
        # key.  Every response/error redaction must use the effective value,
        # never only the dataclass key.
        effective_secret = _auth_secret(request_headers)
        timeout_config = httpx.Timeout(timeout)
        last_error: TransportError | None = None
        for attempt in range(self.config.max_attempts):
            if cancel_event is not None and callable(getattr(cancel_event, "is_set", None)) and cancel_event.is_set():
                raise TransportCancelled
            try:
                async with httpx.AsyncClient(
                    timeout=timeout_config,
                    follow_redirects=False,
                    trust_env=False,
                    transport=self._transport,
                ) as client:
                    response = await self._await_with_cancel(
                        client.send(
                            client.build_request(
                                "POST", endpoint, headers=request_headers, content=encoded
                            ),
                            stream=True,
                        ),
                        cancel_event,
                        timeout,
                    )
                    # ``_send_handling_auth`` is internal; use a public stream
                    # fallback for transports where it is unavailable.
                    if not isinstance(response, httpx.Response):
                        raise TransportError("provider transport returned an invalid response")
                    try:
                        raw = await self._read_response(response, self.config.max_response_bytes)
                        response._content = raw
                        if response.status_code in _REDIRECT_STATUS or response.is_redirect:
                            raise ProviderHTTPError(
                                response.status_code,
                                "provider redirect is forbidden",
                                request_id=self._request_id(response, secret=effective_secret),
                                diagnostic_kind="http_error",
                            )
                        body_text = raw.decode("utf-8", errors="replace")
                        try:
                            body = json.loads(body_text)
                        except (TypeError, ValueError, json.JSONDecodeError) as exc:
                            if response.status_code >= 400:
                                raise ProviderHTTPError(
                                    response.status_code,
                                    redact_text(body_text, effective_secret),
                                    request_id=self._request_id(response, secret=effective_secret),
                                    diagnostic_kind="http_error",
                                ) from exc
                            raise InvalidResponse("provider response is not valid JSON", diagnostic_kind="json_parse") from exc
                        if response.status_code >= 400:
                            detail = body_text if not isinstance(body, Mapping) else json.dumps(body, ensure_ascii=False)
                            error = ProviderHTTPError(
                                response.status_code,
                                redact_text(detail, effective_secret, limit=_MAX_ERROR_BODY_BYTES),
                                request_id=self._request_id(
                                    response,
                                    body if isinstance(body, Mapping) else None,
                                    secret=effective_secret,
                                ),
                                diagnostic_kind=_http_diagnostic_kind(body, response.status_code),
                            )
                            if response.status_code in _RETRYABLE_STATUS and attempt + 1 < self.config.max_attempts:
                                last_error = error
                                await asyncio.sleep(min(0.1 * (2**attempt), 1.0))
                                continue
                            raise error
                        return self._parse_result(
                            body,
                            response,
                            require_json_object=response_schema is not None,
                            allow_json_object_recovery=allow_json_object_recovery,
                            request_secret=effective_secret,
                        )
                    finally:
                        await response.aclose()
            except TransportCancelled:
                raise
            except ResponseTooLarge:
                raise
            except ProviderHTTPError as exc:
                if exc.status_code in _RETRYABLE_STATUS and attempt + 1 < self.config.max_attempts:
                    last_error = exc
                    await asyncio.sleep(min(0.1 * (2**attempt), 1.0))
                    continue
                raise
            except InvalidResponse:
                raise
            except (httpx.TimeoutException, httpx.TransportError, OSError, asyncio.TimeoutError):
                last_error = TransportUnavailable("provider transport failed")
                if attempt + 1 < self.config.max_attempts:
                    await asyncio.sleep(min(0.1 * (2**attempt), 1.0))
                    continue
                raise last_error from None
            except TransportError:
                raise
            except Exception:
                last_error = TransportUnavailable("provider transport failed")
                if attempt + 1 < self.config.max_attempts:
                    await asyncio.sleep(min(0.1 * (2**attempt), 1.0))
                    continue
                raise last_error from None
        if last_error is not None:
            raise last_error
        raise TransportError("provider request failed")


# Public constants retained as plain values so callers can tune bridge calls
# without importing implementation details.
DEFAULT_TIMEOUT_SECONDS = _DEFAULT_TIMEOUT_SECONDS
DEFAULT_MAX_RESPONSE_BYTES = _DEFAULT_MAX_RESPONSE_BYTES
DEFAULT_MAX_ATTEMPTS = _DEFAULT_MAX_ATTEMPTS
DEFAULT_RETRY_AFTER_MAX_SECONDS = 1.0


class TransportTimeout(TransportError):
    """A request exceeded its timeout."""


class TransportUnavailable(TransportError):
    """A network-level provider failure."""


def validate_json_object(value: Any) -> dict[str, Any]:
    """Validate and return a JSON object response without exposing raw data."""

    if not isinstance(value, dict):
        raise InvalidResponse("provider response must be a JSON object", diagnostic_kind="typed_validation")
    return value


def _generic_endpoint(url: str, allowed_hosts: Iterable[str] | str | None, allow_loopback_http: bool) -> tuple[str, frozenset[str]]:
    try:
        parsed = urlsplit(str(url).strip())
        host = parsed.hostname
    except ValueError as exc:
        raise ValueError("url is invalid") from exc
    if not host:
        raise ValueError("url must include a host")
    hosts = _normalise_hosts(allowed_hosts) if allowed_hosts is not None else _KNOWN_ALLOWED_HOSTS
    _validate_url(
        str(url),
        allowed_hosts=hosts,
        allow_loopback_http=allow_loopback_http,
    )
    return str(url).strip(), hosts


def _auth_secret(headers: Mapping[str, Any]) -> str:
    value = ""
    for key, candidate in headers.items():
        if str(key).lower() == "authorization":
            value = str(candidate or "")
            break
    if value.lower().startswith("bearer "):
        return value[7:].strip()
    return value


async def post_json_async(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    *,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    cancel_event: Any | None = None,
    allowed_hosts: Iterable[str] | str | None = None,
    allow_loopback_http: bool = True,
) -> dict[str, Any]:
    """POST JSON to an explicitly allowlisted endpoint for bridge adapters."""

    endpoint, _ = _generic_endpoint(url, allowed_hosts, allow_loopback_http)
    if not isinstance(headers, Mapping) or not isinstance(payload, Mapping):
        raise TypeError("headers and payload must be mappings")
    try:
        encoded = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        timeout = float(timeout_seconds)
        max_bytes = int(max_response_bytes)
        attempts = int(max_attempts)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid transport options") from exc
    if len(encoded) > _MAX_REQUEST_BYTES:
        raise TransportError("provider request body exceeds the safety limit")
    if not math.isfinite(timeout) or timeout <= 0 or timeout > 600:
        raise ValueError("timeout_seconds must be between 0 and 600")
    if max_bytes < 1 or max_bytes > 64 * 1024 * 1024 or attempts < 1 or attempts > 10:
        raise ValueError("transport bounds are outside the safety range")
    safe_headers: dict[str, str] = {}
    authorization_seen = False
    for key, value in headers.items():
        key_text = str(key)
        if key_text.lower() == "authorization":
            if authorization_seen:
                # Differently-cased duplicate bearer headers can make the
                # HTTP client send two credentials while redaction observes
                # only one.  Reject before network I/O with a secret-free
                # configuration error.
                raise ValueError("duplicate authorization headers")
            authorization_seen = True
            safe_headers["Authorization"] = str(value)
        else:
            safe_headers[key_text] = str(value)
    secret = _auth_secret(safe_headers)
    last: TransportError | None = None
    for attempt in range(attempts):
        if cancel_event is not None and callable(getattr(cancel_event, "is_set", None)) and cancel_event.is_set():
            raise TransportCancelled
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout),
                follow_redirects=False,
                trust_env=False,
            ) as client:
                response = await OpenAICompatibleClient._await_with_cancel(
                    client.send(
                        client.build_request("POST", endpoint, headers=safe_headers, content=encoded),
                        stream=True,
                    ),
                    cancel_event,
                    timeout,
                )
                try:
                    raw = await OpenAICompatibleClient._read_response(response, max_bytes)
                    response._content = raw
                    request_id_value = next(
                        (response.headers.get(k) for k in ("x-request-id", "request-id", "x-correlation-id") if response.headers.get(k)),
                        None,
                    )
                    request_id = redact_text(request_id_value, secret, limit=256) if request_id_value else None
                    if response.is_redirect or response.status_code in _REDIRECT_STATUS:
                        raise ProviderHTTPError(response.status_code, "provider redirect is forbidden", request_id=request_id, diagnostic_kind="http_error")
                    text = raw.decode("utf-8", errors="replace")
                    try:
                        body = json.loads(text)
                    except (TypeError, ValueError, json.JSONDecodeError) as exc:
                        if response.status_code >= 400:
                            raise ProviderHTTPError(response.status_code, redact_text(text, secret), request_id=request_id, diagnostic_kind="http_error") from exc
                        raise InvalidResponse("provider response is not valid JSON", diagnostic_kind="json_parse") from exc
                    if isinstance(body, Mapping) and request_id is None:
                        body_request_id = body.get("request_id") or body.get("requestId") or body.get("id")
                        if isinstance(body_request_id, str) and body_request_id:
                            request_id = redact_text(body_request_id, secret, limit=256)
                    if response.status_code >= 400:
                        detail = text if not isinstance(body, Mapping) else json.dumps(body, ensure_ascii=False)
                        error = ProviderHTTPError(response.status_code, redact_text(detail, secret), request_id=request_id, diagnostic_kind=_http_diagnostic_kind(body, response.status_code))
                        if response.status_code in _RETRYABLE_STATUS and attempt + 1 < attempts:
                            last = error
                            await asyncio.sleep(min(0.1 * (2**attempt), DEFAULT_RETRY_AFTER_MAX_SECONDS))
                            continue
                        raise error
                    return validate_json_object(body)
                finally:
                    await response.aclose()
        except TransportCancelled:
            raise
        except ResponseTooLarge:
            raise
        except ProviderHTTPError as exc:
            if exc.status_code in _RETRYABLE_STATUS and attempt + 1 < attempts:
                last = exc
                await asyncio.sleep(min(0.1 * (2**attempt), DEFAULT_RETRY_AFTER_MAX_SECONDS))
                continue
            raise
        except InvalidResponse:
            raise
        except (httpx.TimeoutException, httpx.TransportError, OSError, asyncio.TimeoutError) as exc:
            last = TransportUnavailable(f"provider transport failed: {redact_text(exc, secret)}")
            if attempt + 1 < attempts:
                await asyncio.sleep(min(0.1 * (2**attempt), DEFAULT_RETRY_AFTER_MAX_SECONDS))
                continue
            raise last from None
    if last is not None:
        raise last
    raise TransportError("provider request failed")


def post_json_sync(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    **kwargs: Any,
) -> dict[str, Any]:
    """Synchronous wrapper around :func:`post_json_async` for legacy bridges."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(post_json_async(url, headers, payload, timeout_seconds, **kwargs))
    raise RuntimeError("post_json_sync cannot run inside an active event loop")


# Legacy mobile bridge invokes ``post_json`` synchronously; the async bridge
# path imports ``post_json_async`` explicitly.  Keep both entry points rather
# than returning an un-awaited coroutine to older callers.
post_json = post_json_sync
