"""fal H3 Max Turbo の単発送信境界と、動画 provider 共通の秘密値を含まない DTO。

DB、課金承認、再送判断は呼出元が所有する。このモジュールは自動再送しない。
送信応答を失った場合は acceptance_unknown=True とし、復旧時の再生成を禁止する。
公式 schema: https://fal.ai/api/openapi/queue/openapi.json?endpoint_id=minimax/h3-max-turbo/text-to-video
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

FAL_PREVIS_PROVIDER_ID = "fal"
FAL_PREVIS_MODEL_ID = "minimax/h3-max-turbo/text-to-video"
FAL_PREVIS_SUBMIT_URL = f"https://queue.fal.run/{FAL_PREVIS_MODEL_ID}"
_JSON_LIMIT = 1024 * 1024
_TOKEN = re.compile(r"^[\x21-\x7e]{8,4096}$")
_ID = re.compile(r"^[A-Za-z0-9_-]{1,256}$")
_CODE = re.compile(r"^[a-z][a-z0-9_]{0,79}$")


class PrevisProviderError(ValueError):
    """固定 code だけを公開する。HTTP 本文・例外・秘密ヘッダは保存しない。"""

    def __init__(self, code: str, *, acceptance_unknown: bool = False,
                 request_id: str | None = None, status_code: int | None = None,
                 retry_after_seconds: float | None = None, diagnostic_id: str | None = None) -> None:
        safe = code if isinstance(code, str) and _CODE.fullmatch(code) else "provider_error"
        super().__init__(safe)
        self.code = safe
        self.acceptance_unknown = acceptance_unknown
        self.request_id = request_id if isinstance(request_id, str) and _ID.fullmatch(request_id) else None
        self.diagnostic_id = (diagnostic_id if isinstance(diagnostic_id, str)
                              and _ID.fullmatch(diagnostic_id) else None)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise PrevisProviderError(code) from None


def _number(value: Any, minimum: float, maximum: float) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and minimum <= value <= maximum)


def _https_url(value: Any, *, hosts: frozenset[str] | None = None,
               allow_query: bool = True) -> str:
    _require(isinstance(value, str) and 0 < len(value) <= 16384, "invalid_provider_url")
    _require(not any(ord(c) < 33 or ord(c) == 127 for c in value), "invalid_provider_url")
    _require("\\" not in value, "invalid_provider_url")
    try:
        parts = urlsplit(value)
        _require(parts.scheme == "https" and bool(parts.hostname) and parts.port in (None, 443)
                 and parts.username is None and parts.password is None
                 and not parts.fragment and (allow_query or not parts.query), "invalid_provider_url")
        host = parts.hostname or ""
        _require(host == host.lower() and not host.endswith("."), "invalid_provider_url")
        _require(host not in {"localhost", "local", "internal"}
                 and not host.endswith((".localhost", ".runtime", ".internal", ".lan", ".home.arpa")),
                 "invalid_provider_url")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        _require(address is None or address.is_global, "invalid_provider_url")
        _require(hosts is None or host in hosts, "provider_host_not_allowed")
    except (TypeError, ValueError) as exc:
        if isinstance(exc, PrevisProviderError):
            raise
        raise PrevisProviderError("invalid_provider_url") from None
    return value


@dataclass(frozen=True, slots=True)
class ProviderQueueHandle:
    provider_id: str
    model_id: str
    request_id: str
    status_url: str
    response_url: str
    cancel_url: str

    def __post_init__(self) -> None:
        _require(isinstance(self.request_id, str) and bool(_ID.fullmatch(self.request_id)),
                 "invalid_request_id")
        if self.provider_id == FAL_PREVIS_PROVIDER_ID and self.model_id == FAL_PREVIS_MODEL_ID:
            origin = "https://queue.fal.run"
            # fal の queue は subpath を除いた app ID を使う。返却 handle のみ受理。
            bases = {f"/{FAL_PREVIS_MODEL_ID}/requests/{self.request_id}",
                     f"/minimax/h3-max-turbo/requests/{self.request_id}"}
        elif self.provider_id == "comfy" and self.model_id == "byteplus/dreamina-seedance-2-0-260128":
            origin = "https://api.comfy.org"
            bases = {f"/v2/models/{self.model_id}/requests/{self.request_id}"}
        else:
            raise PrevisProviderError("unsupported_provider_handle")
        for value, suffix in ((self.status_url, "/status"), (self.response_url, ""),
                              (self.cancel_url, "/cancel")):
            _https_url(value, hosts=frozenset({urlsplit(origin).hostname}), allow_query=False)
            _require(value in {origin + base + suffix for base in bases}, "provider_handle_mismatch")
        _require(self.status_url == self.response_url + "/status"
                 and self.cancel_url == self.response_url + "/cancel", "provider_handle_mismatch")

    def durable_projection(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class ProviderEstimate:
    source: Literal["exact", "estimated", "unknown"]
    currency: str = "USD"
    min_cost_micros: int | None = None
    max_cost_micros: int | None = None
    pricing_as_of: str | None = None
    reason: str | None = None
    price_locked: bool = False

    def durable_projection(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class ProviderSubmission:
    handle: ProviderQueueHandle
    status: str
    request_checksum: str
    replayed: bool = False
    estimate: ProviderEstimate | None = None

    @property
    def request_id(self) -> str:
        return self.handle.request_id


@dataclass(frozen=True, slots=True)
class ProviderStatus:
    handle: ProviderQueueHandle
    state: Literal["queued", "running", "completed", "failed", "cancelled"]
    provider_status: str
    error_code: str | None = None
    retry_after_seconds: float | None = None
    queue_position: int | None = None

    @property
    def terminal(self) -> bool:
        return self.state in {"completed", "failed", "cancelled"}


@dataclass(frozen=True, slots=True)
class ProviderResult:
    handle: ProviderQueueHandle
    state: Literal["pending", "succeeded", "failed", "cancelled"]
    video_url: str | None = field(default=None, repr=False)
    mime_type: str = "video/mp4"
    expanded_prompt: str | None = field(default=None, repr=False)
    error_code: str | None = None
    retry_after_seconds: float | None = None
    actual_cost_micros: int | None = None

    def durable_projection(self) -> dict[str, Any]:
        # 出力URLは署名credentialになり得るため保存対象から必ず除外する。
        return {"request_id": self.handle.request_id, "state": self.state,
                "mime_type": self.mime_type, "error_code": self.error_code,
                "actual_cost_micros": self.actual_cost_micros}


@dataclass(frozen=True, slots=True)
class ProviderCancellation:
    request_id: str
    state: Literal["requested", "already_completed", "not_found"]
    remote_stopped: bool = False
    charge_may_apply: bool = True


@dataclass(frozen=True, slots=True)
class ProviderReadiness:
    ready: bool
    code: str
    credential_configured: bool
    authenticated: bool = False
    simultaneous_image_video: bool = False
    live_generation_verified: bool = False


@dataclass(frozen=True, slots=True)
class FalPrevisRequest:
    prompt: str = field(repr=False)
    duration: float = 5
    resolution: str = "480P"
    aspect_ratio: str = "16:9"
    seed: int | None = None
    prompt_expansion_mode: str = "disabled"

    def __post_init__(self) -> None:
        _require(isinstance(self.prompt, str) and bool(self.prompt.strip())
                 and len(self.prompt) <= 50000, "invalid_prompt")
        _require(_number(self.duration, 0.92, 15), "invalid_duration")
        _require(isinstance(self.resolution, str) and self.resolution in {"480P", "768P", "1080P"}, "invalid_resolution")
        _require(isinstance(self.aspect_ratio, str) and self.aspect_ratio in {"21:9", "16:9", "4:3", "1:1", "3:4", "9:16"},
                 "invalid_aspect_ratio")
        _require(self.seed is None or (isinstance(self.seed, int) and not isinstance(self.seed, bool)),
                 "invalid_seed")
        _require(isinstance(self.prompt_expansion_mode, str) and self.prompt_expansion_mode in {"disabled", "balanced", "quality"},
                 "invalid_prompt_expansion")

    def to_payload(self) -> dict[str, Any]:
        self.__post_init__()
        body = {"prompt": self.prompt, "duration": self.duration, "resolution": self.resolution,
                "aspect_ratio": self.aspect_ratio, "prompt_expansion_mode": self.prompt_expansion_mode,
                "enable_safety_checker": True, "sync_mode": False}
        if self.seed is not None:
            body["seed"] = self.seed
        return body

    @property
    def request_checksum(self) -> str:
        return hashlib.sha256(_json_bytes(self.to_payload())).hexdigest()


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, UnicodeError):
        raise PrevisProviderError("invalid_request_json") from None
    _require(len(data) <= _JSON_LIMIT, "request_too_large")
    return data


def _check_client(client: httpx.AsyncClient) -> None:
    _require(isinstance(client, httpx.AsyncClient) and not client.is_closed, "invalid_http_client")
    _require(client.trust_env is False, "http_client_environment_forbidden")
    _require(client.auth is None and not client.cookies and not client.params,
             "http_client_defaults_forbidden")
    _require(not any(client.event_hooks.values()), "http_client_hooks_forbidden")
    _require(set(client.headers) <= {"accept", "accept-encoding", "connection", "user-agent"},
             "http_client_headers_forbidden")


def _retry_after(headers: httpx.Headers) -> float | None:
    value = headers.get("retry-after", "")
    if value.isascii() and value.isdecimal() and len(value) < 8:
        return min(float(value), 86400.0)
    return None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, "duplicate_response_key")
        result[key] = value
    return result


def _reject_constant(_: str) -> None:
    raise PrevisProviderError("invalid_response_json")


class _ProviderTransport:
    """Secret は各HTTP呼出直前だけ解決。注入clientは retry=0 の信頼済みDI。"""

    __slots__ = ("_client", "_timeout_seconds", "_token_resolver")

    def __init__(self, token_resolver: Callable[[], str | None], *,
                 client: httpx.AsyncClient | None = None, timeout_seconds: float = 60) -> None:
        _require(callable(token_resolver), "invalid_token_resolver")
        _require(_number(timeout_seconds, 1, 600), "invalid_timeout")
        if client is not None:
            _check_client(client)
        self._token_resolver = token_resolver
        self._client = client
        self._timeout_seconds = float(timeout_seconds)

    def __repr__(self) -> str:
        return f"<{type(self).__name__}>"

    def _token(self) -> str:
        try:
            token = self._token_resolver()
        except Exception:  # noqa: BLE001 -- credential resolverの秘密値を固定codeで隠す境界
            raise PrevisProviderError("credential_unavailable") from None
        _require(isinstance(token, str) and bool(_TOKEN.fullmatch(token)), "credential_unavailable")
        return token

    @property
    def configured(self) -> bool:
        try:
            self._token()
            return self._client is None or not self._client.is_closed
        except PrevisProviderError:
            return False

    async def _request(self, method: str, url: str, *, body: bytes | None = None,
                       extra_headers: Mapping[str, str] | None = None,
                       billable_submit: bool = False) -> tuple[int, dict[str, Any], httpx.Headers]:
        provider = "fal" if urlsplit(url).hostname == "queue.fal.run" else "comfy"
        _https_url(url, hosts=frozenset({"queue.fal.run" if provider == "fal" else "api.comfy.org"}),
                   allow_query=False)
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if extra_headers:
            _require(set(extra_headers) <= {"Idempotency-Key"}, "unsupported_request_header")
            headers.update(extra_headers)
        token = self._token()
        headers["Authorization" if provider == "fal" else "X-API-Key"] = (
            f"Key {token}" if provider == "fal" else token)
        timeout = httpx.Timeout(self._timeout_seconds, connect=10, pool=10)
        response_status: int | None = None
        response_headers = httpx.Headers()

        async def read(client: httpx.AsyncClient) -> tuple[int, dict[str, Any], httpx.Headers]:
            nonlocal response_status, response_headers
            _check_client(client)
            async with client.stream(method, url, headers=headers, content=body, auth=None,
                                     follow_redirects=False, timeout=timeout) as response:
                response_status = response.status_code
                # 受信cookieを別hostや次の呼出へ持ち越さない。
                client.cookies.clear()
                response_headers = httpx.Headers({key: response.headers[key] for key in
                    ("retry-after", "idempotent-replayed", "x-comfy-error-type",
                     "x-fal-request-id", "x-comfy-request-id") if key in response.headers})
                _require(not response.is_redirect and not response.history,
                         "provider_redirect_rejected")
                _require(response.headers.get("content-encoding", "identity").lower() in {"", "identity"},
                         "compressed_response_rejected")
                length = response.headers.get("content-length")
                if length is not None:
                    _require(length.isascii() and length.isdecimal() and len(length) < 10
                             and int(length) <= _JSON_LIMIT, "invalid_response_length")
                payload = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    _require(len(payload) + len(chunk) <= _JSON_LIMIT, "response_too_large")
                    payload.extend(chunk)
                if length is not None:
                    _require(len(payload) == int(length), "response_length_mismatch")
                # 認証失敗等の非JSONも本文を保持せず、HTTP statusだけで分類する。
                if not payload or response.headers.get("content-type", "").split(";", 1)[0] != "application/json":
                    _require(response.status_code >= 400, "response_not_json")
                    return response.status_code, {}, response_headers
                result = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object,
                                    parse_constant=_reject_constant)
                _require(isinstance(result, dict), "invalid_response_json")
                return response.status_code, result, response_headers

        async def once() -> tuple[int, dict[str, Any], httpx.Headers]:
            if self._client is not None:
                return await read(self._client)
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=timeout,
                                         transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False)) as client:
                return await read(client)

        try:
            return await asyncio.wait_for(once(), self._timeout_seconds)
        except asyncio.CancelledError:
            # 呼出元は送信前intentを保存する。取消例外でも課金済みとは断定できない。
            raise
        except Exception as exc:  # noqa: BLE001 -- 通信例外の秘密を隠し、課金送信の受理不明を保持
            code = exc.code if isinstance(exc, PrevisProviderError) else "provider_transport_failed"
            raise PrevisProviderError(code, acceptance_unknown=billable_submit,
                                      diagnostic_id=response_headers.get("x-fal-request-id" if provider == "fal"
                                                                      else "x-comfy-request-id")
                                      if billable_submit and response_status is not None
                                      and 200 <= response_status < 300 else None,
                                      status_code=response_status,
                                      retry_after_seconds=_retry_after(response_headers)) from None
        finally:
            headers.clear()
            token = ""

    async def download(self, result: ProviderResult, *, policy: Any, client: httpx.AsyncClient | None = None) -> Any:
        """既存のDNS pinning、MIME/magic、size制限付き downloader を使用。秘密値なし。"""
        from .minimax_h3_v2 import MiniMaxH3V2OutputLocator
        from .remote_video import download_remote_video
        _require(isinstance(result, ProviderResult) and result.state == "succeeded"
                 and result.video_url is not None, "result_not_ready")
        _require(result.handle.provider_id == self.provider_id
                 and result.handle.model_id == self.model_id, "provider_handle_mismatch")
        if client is not None:
            _check_client(client)
        try:
            locator = MiniMaxH3V2OutputLocator.from_url(result.video_url, mime_type=result.mime_type)
            return await download_remote_video(locator, policy=policy, client=client)
        except Exception:  # noqa: BLE001 -- downloader例外に含まれ得る署名URLを公開しない
            raise PrevisProviderError("output_download_failed") from None


def _handle(body: Mapping[str, Any], provider_id: str, model_id: str) -> ProviderQueueHandle:
    return ProviderQueueHandle(provider_id=provider_id, model_id=model_id,
        request_id=body.get("request_id"), status_url=body.get("status_url"),
        response_url=body.get("response_url"), cancel_url=body.get("cancel_url"))


def _http_error(status: int, body: Mapping[str, Any], headers: httpx.Headers,
                *, submitting: bool = False) -> PrevisProviderError:
    raw_code = body.get("error_type", headers.get("x-comfy-error-type"))
    known = {"invalid_input", "content_policy_violation", "provider_error", "provider_timeout",
             "insufficient_credits", "model_not_found", "unauthorized", "forbidden",
             "concurrency_limit_exceeded", "client_disconnected", "internal_error", "deadline_exceeded",
             "not_enabled", "service_unavailable", "rate_limited", "cancelled", "queue_timeout",
             "request_not_found", "queue_backlog_full"}
    code = raw_code if isinstance(raw_code, str) and raw_code in known else {
        401: "unauthorized", 402: "insufficient_credits", 403: "forbidden",
        404: "request_not_found", 410: "result_expired", 429: "rate_limited",
        400: "invalid_input", 413: "invalid_input", 422: "invalid_input",
    }.get(status, "provider_http_error")
    if raw_code is not None and not (isinstance(raw_code, str) and raw_code in known):
        code = "internal_error"
    return PrevisProviderError(code, acceptance_unknown=submitting and (
        status >= 500 or status in {408, 409} or 300 <= status < 400),
        status_code=status, retry_after_seconds=_retry_after(headers))


class FalPrevisProvider(_ProviderTransport):
    __slots__ = ()
    provider_id = FAL_PREVIS_PROVIDER_ID
    model_id = FAL_PREVIS_MODEL_ID

    async def submit(self, request: FalPrevisRequest) -> ProviderSubmission:
        _require(isinstance(request, FalPrevisRequest), "invalid_fal_request")
        payload = _json_bytes(request.to_payload())
        status, body, headers = await self._request("POST", FAL_PREVIS_SUBMIT_URL,
                                                   body=payload, billable_submit=True)
        if not 200 <= status < 300:
            raise _http_error(status, body, headers, submitting=True)
        try:
            handle = _handle(body, self.provider_id, self.model_id)
            _require(isinstance(body.get("status"), str) and body.get("status") in {"IN_QUEUE", "IN_PROGRESS", "COMPLETED"},
                     "invalid_queue_status")
            return ProviderSubmission(handle, body["status"], hashlib.sha256(payload).hexdigest())
        except Exception as exc:  # noqa: BLE001 -- 課金POST成功後の応答不備は再送せず受理不明にする
            code = exc.code if isinstance(exc, PrevisProviderError) else "invalid_submit_response"
            raise PrevisProviderError(code, acceptance_unknown=True,
                                      request_id=body.get("request_id"), status_code=status) from None

    def _check_handle(self, handle: ProviderQueueHandle) -> None:
        _require(isinstance(handle, ProviderQueueHandle) and handle.provider_id == self.provider_id
                 and handle.model_id == self.model_id, "provider_handle_mismatch")
        handle.__post_init__()

    async def query(self, handle: ProviderQueueHandle) -> ProviderStatus:
        self._check_handle(handle)
        status, body, headers = await self._request("GET", handle.status_url)
        if status != 200:
            raise _http_error(status, body, headers)
        _require(body.get("request_id", handle.request_id) == handle.request_id, "provider_handle_mismatch")
        raw = body.get("status")
        _require(isinstance(raw, str) and raw in {"IN_QUEUE", "IN_PROGRESS", "COMPLETED"}, "invalid_queue_status")
        return ProviderStatus(handle, {"IN_QUEUE": "queued", "IN_PROGRESS": "running",
                                       "COMPLETED": "completed"}[raw], raw,
                              retry_after_seconds=_retry_after(headers))

    async def result(self, handle: ProviderQueueHandle) -> ProviderResult:
        self._check_handle(handle)
        status, body, headers = await self._request("GET", handle.response_url)
        if status == 202:
            return ProviderResult(handle, "pending", retry_after_seconds=_retry_after(headers))
        if status != 200:
            raise _http_error(status, body, headers)
        _require(body.get("error") is None, "provider_generation_failed")
        video = body.get("video")
        _require(isinstance(video, dict), "provider_video_missing")
        url = _https_url(video.get("url"))
        mime = video.get("content_type") or "video/mp4"
        _require(isinstance(mime, str) and mime in {"video/mp4", "video/webm", "video/quicktime"}, "unsupported_output_mime")
        expanded = body.get("expanded_prompt")
        _require(expanded is None or isinstance(expanded, str) and len(expanded) <= 100000,
                 "invalid_expanded_prompt")
        return ProviderResult(handle, "succeeded", video_url=url, mime_type=mime, expanded_prompt=expanded)

    async def cancel(self, handle: ProviderQueueHandle) -> ProviderCancellation:
        self._check_handle(handle)
        status, body, headers = await self._request("PUT", handle.cancel_url)
        if status == 202 and body.get("status") == "CANCELLATION_REQUESTED":
            return ProviderCancellation(handle.request_id, "requested")
        if status == 200 and body.get("success") is True:
            return ProviderCancellation(handle.request_id, "requested")
        if status == 400 and body.get("status") == "ALREADY_COMPLETED":
            return ProviderCancellation(handle.request_id, "already_completed")
        if status == 404:
            return ProviderCancellation(handle.request_id, "not_found")
        raise _http_error(status, body, headers)

    @staticmethod
    def estimate(request: FalPrevisRequest) -> ProviderEstimate:
        request.__post_init__()
        # セール価格を予算上限として使わず、通常単価と最大+0.7秒の幅を表示。
        rate = {"480P": Decimal("0.025"), "768P": Decimal("0.04"), "1080P": Decimal("0.08")}[request.resolution]
        seconds = Decimal(str(request.duration))
        def micros(duration: Decimal) -> int:
            return int((rate * duration * 1000000).to_integral_value(rounding=ROUND_CEILING))
        return ProviderEstimate("estimated", min_cost_micros=micros(seconds),
            max_cost_micros=micros(seconds + Decimal("0.7")), pricing_as_of="2026-10-12",
            reason="public_standard_rate_not_price_lock")

    def readiness(self) -> ProviderReadiness:
        return ProviderReadiness(self.configured, "configured_unverified" if self.configured
                                 else "credential_unavailable", self.configured)
