"""既存AoiTalk session transportを注入するMuse Prompt Assistant。

正式な41 remote LLM consumer API（POST + GET）に対応したleaf client。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
import urllib.parse
from collections.abc import Mapping
from typing import Any

import httpx

from .codex_cli_provider import CodexCLIProvider
from .llm import (
    MUSE_REMOTE_MODEL_ID,
    MUSE_REMOTE_PROVIDER_ID,
    MUSE_REMOTE_PUBLIC_MODEL_ID,
    MUSE_REMOTE_PUBLIC_PROVIDER_ID,
    PromptAssetBundle,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderUnavailable,
)


_SAFE_CONSUMER_UNAVAILABLE_CODES = frozenset({
    "consumer_unavailable",
    "muse_canonical_binding_not_configured",
    "muse_session_unavailable",
    "muse_service_unavailable",
    "grok_bot_service_unavailable",
    "provider_unavailable",
})


def _parse_consumer_unavailable_code(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except (ValueError, TypeError):
        return "remote_consumer_error"
    if isinstance(data, Mapping):
        detail = data.get("detail")
        if isinstance(detail, Mapping):
            category = detail.get("category")
            code = detail.get("code")
            if (
                category == "consumer_unavailable"
                and isinstance(code, str)
                and code in _SAFE_CONSUMER_UNAVAILABLE_CODES
            ):
                return code
    return "remote_consumer_error"


def _validate_consumer_base_url(url: Any) -> str:
    if url is None:
        raise ProviderUnavailable("consumer_base_url_not_configured")
    if not isinstance(url, str) or not url.strip():
        raise ProviderUnavailable("consumer_base_url_invalid")
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ProviderUnavailable("consumer_base_url_invalid")
    if not parsed.netloc:
        raise ProviderUnavailable("consumer_base_url_invalid")
    if parsed.username or parsed.password:
        raise ProviderUnavailable("consumer_base_url_invalid")
    if parsed.query or parsed.fragment:
        raise ProviderUnavailable("consumer_base_url_invalid")
    return url.strip().rstrip("/")


def _validate_timing(timeout_seconds: Any, poll_seconds: Any) -> tuple[float, float]:
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool):
        raise ValueError("invalid timeout_seconds")
    if not isinstance(poll_seconds, (int, float)) or isinstance(poll_seconds, bool):
        raise ValueError("invalid poll_seconds")
    if math.isnan(timeout_seconds) or math.isinf(timeout_seconds) or timeout_seconds <= 0 or timeout_seconds > 4294967295:
        raise ValueError("invalid timeout_seconds")
    if math.isnan(poll_seconds) or math.isinf(poll_seconds) or poll_seconds <= 0:
        raise ValueError("invalid poll_seconds")
    return float(timeout_seconds), float(poll_seconds)


async def _sleep_cancellable(seconds: float, cancel: asyncio.Event | None = None) -> None:
    if cancel is not None and cancel.is_set():
        raise asyncio.CancelledError
    delay = max(0.0, seconds)
    if cancel is None:
        await asyncio.sleep(delay)
        return
    sleep_task = asyncio.ensure_future(asyncio.sleep(delay))
    cancel_task = asyncio.ensure_future(cancel.wait())
    try:
        done, _ = await asyncio.wait([sleep_task, cancel_task], return_when=asyncio.FIRST_COMPLETED)
        if cancel_task in done and cancel.is_set():
            sleep_task.cancel()
            raise asyncio.CancelledError
    finally:
        if not sleep_task.done():
            sleep_task.cancel()
        if not cancel_task.done():
            cancel_task.cancel()


async def _run_with_deadline_and_cancel(coro, remaining: float, cancel: asyncio.Event | None = None):
    if cancel is not None and cancel.is_set():
        raise asyncio.CancelledError
    timeout = max(0.0001, remaining)
    task = asyncio.ensure_future(coro)
    if cancel is None:
        try:
            return await asyncio.wait_for(task, timeout=timeout)
        except asyncio.TimeoutError:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            raise
    else:
        cancel_task = asyncio.ensure_future(cancel.wait())
        try:
            done, pending = await asyncio.wait(
                [task, cancel_task],
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and cancel.is_set():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
                raise asyncio.CancelledError
            if task in done:
                return await task
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            raise asyncio.TimeoutError
        finally:
            if not cancel_task.done():
                cancel_task.cancel()
                try:
                    await cancel_task
                except (asyncio.CancelledError, Exception):
                    pass


class AoiRemoteConsumerTransport:
    """認証と接続先が設定済みのclientを借り、資格情報を保持しない。"""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        base_url: str | None = None,
        get_headers: Any = None,
    ):
        self.client = client
        if base_url is not None:
            self.base_url = _validate_consumer_base_url(base_url)
        elif client is not None and str(client.base_url).strip() and str(client.base_url) != "/":
            self.base_url = _validate_consumer_base_url(str(client.base_url))
        else:
            self.base_url = None
        self.get_headers = get_headers

    def has_auth(self) -> bool:
        if self.client is None:
            return False
        if hasattr(self.client, "headers"):
            auth = self.client.headers.get("x-remote-consumer-ticket") or self.client.headers.get("authorization") or self.client.headers.get("cookie")
            if auth and str(auth).strip():
                return True
        if isinstance(self.get_headers, (Mapping, httpx.Headers)):
            norm = {str(k).lower(): str(v) for k, v in self.get_headers.items() if v is not None}
            auth = norm.get("x-remote-consumer-ticket") or norm.get("authorization") or norm.get("cookie")
            return bool(auth and auth.strip())
        if callable(self.get_headers):
            try:
                res = self.get_headers()
                if asyncio.iscoroutine(res):
                    res.close()
                    return True
                if isinstance(res, (Mapping, httpx.Headers)):
                    norm = {str(k).lower(): str(v) for k, v in res.items() if v is not None}
                    auth = norm.get("x-remote-consumer-ticket") or norm.get("authorization") or norm.get("cookie")
                    return bool(auth and auth.strip())
            except Exception:
                return False
        return False

    def is_available(self) -> bool:
        if self.client is None or not self.base_url:
            return False
        return self.has_auth()

    async def _resolve_headers(self) -> dict[str, str]:
        raw_headers: Any = None
        if callable(self.get_headers):
            res = self.get_headers()
            if asyncio.iscoroutine(res):
                res = await res
            raw_headers = res
        elif isinstance(self.get_headers, (Mapping, httpx.Headers)):
            raw_headers = self.get_headers

        merged = httpx.Headers()
        if self.client is not None and hasattr(self.client, "headers"):
            for k, v in self.client.headers.items():
                if v is not None and str(v).strip():
                    merged[str(k)] = str(v)

        if isinstance(raw_headers, (Mapping, httpx.Headers)):
            for k, v in raw_headers.items():
                if v is not None and str(v).strip():
                    merged[str(k)] = str(v)

        auth_val = merged.get("x-remote-consumer-ticket") or merged.get("authorization") or merged.get("cookie")
        if not auth_val or not auth_val.strip():
            raise ProviderUnavailable("consumer_auth_not_configured")

        return dict(merged)

    async def post_turn(
        self,
        *,
        consumer_app: str,
        provider: str,
        operation_id: str,
        system: str,
        user: str,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise ProviderUnavailable("consumer_base_url_not_configured")
        headers = await self._resolve_headers()
        client = self.client
        if client is None:
            raise ProviderUnavailable("consumer_auth_not_configured")
        url = f"{self.base_url}/api/remote-llm-consumers/turns"
        payload = {
            "consumer_app": consumer_app,
            "provider": provider,
            "operation_id": operation_id,
            "system": system,
            "user": user,
        }
        try:
            resp = await client.post(url, json=payload, headers=headers if headers else None, follow_redirects=False)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise exc
        if resp.is_redirect or (300 <= resp.status_code < 400):
            raise ProviderUnavailable("remote_consumer_error")
        if resp.status_code in {401, 403}:
            raise ProviderUnavailable("consumer_auth_not_configured")
        if resp.status_code == 404:
            raise ProviderUnavailable("consumer_operation_not_found")
        if resp.status_code == 503:
            raise ProviderUnavailable(_parse_consumer_unavailable_code(resp))
        if resp.status_code >= 400:
            raise ProviderUnavailable("remote_consumer_error")
        try:
            data = resp.json()
        except Exception:
            raise ProviderUnavailable("remote_consumer_invalid_response")
        if not isinstance(data, dict):
            raise ProviderUnavailable("remote_consumer_invalid_response")
        return data

    async def get_turn(
        self,
        *,
        consumer_app: str,
        provider: str,
        operation_id: str,
        after: str | None = None,
    ) -> dict[str, Any] | None:
        if not self.base_url:
            raise ProviderUnavailable("consumer_base_url_not_configured")
        headers = await self._resolve_headers()
        client = self.client
        if client is None:
            raise ProviderUnavailable("consumer_auth_not_configured")
        url = f"{self.base_url}/api/remote-llm-consumers/turns/{urllib.parse.quote(consumer_app, safe='')}/{urllib.parse.quote(provider, safe='')}/{urllib.parse.quote(operation_id, safe='')}"
        params = {"after": after} if after else None
        try:
            resp = await client.get(url, params=params, headers=headers if headers else None, follow_redirects=False)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise exc
        if resp.is_redirect or (300 <= resp.status_code < 400):
            raise ProviderUnavailable("remote_consumer_error")
        if resp.status_code in {401, 403}:
            raise ProviderUnavailable("consumer_auth_not_configured")
        if resp.status_code == 404:
            return None
        if resp.status_code == 503:
            raise ProviderUnavailable(_parse_consumer_unavailable_code(resp))
        if resp.status_code >= 400:
            raise ProviderUnavailable("remote_consumer_error")
        try:
            data = resp.json()
        except Exception:
            raise ProviderUnavailable("remote_consumer_invalid_response")
        if not isinstance(data, dict):
            raise ProviderUnavailable("remote_consumer_invalid_response")
        return data


AoiCliSessionTransport = AoiRemoteConsumerTransport


def muse_operation_id(scope_namespace: str, idempotency_key: str) -> str:
    if not isinstance(scope_namespace, str) or not scope_namespace.strip():
        raise ProviderUnavailable("consumer_auth_not_configured")
    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValueError("idempotency_key is required")
    raw = json.dumps([scope_namespace, "muse", idempotency_key], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]
    return f"c73-muse-{digest}"


class MuseSessionProvider:
    capability = ProviderCapability(
        provider_id=MUSE_REMOTE_PROVIDER_ID,
        model_id=MUSE_REMOTE_MODEL_ID,
        label="Muse（モデルは接続先管理）",
        provider_label="Muse",
        public_provider_id=MUSE_REMOTE_PUBLIC_PROVIDER_ID,
        public_model_id=MUSE_REMOTE_PUBLIC_MODEL_ID,
        provider_kind="remote_api",
        requires_credential=True,
        requires_external_egress=True,
        status="unavailable",
        media=("image", "improve"),
        local_only=False,
        supports_cancel=False,
        provenance={"connection": "aoitalk_remote_consumer", "model": "server_owned"},
    )

    def __init__(
        self,
        transport: Any = None,
        *,
        scope_namespace: Any = "",
        retry_existing: Any = False,
        base_url: str | None = None,
        get_headers: Any = None,
        timeout_seconds: float = 120.0,
        poll_seconds: float = 1.0,
    ):
        timeout_seconds, poll_seconds = _validate_timing(timeout_seconds, poll_seconds)
        if base_url is not None:
            _validate_consumer_base_url(base_url)
        if transport is None and (base_url is not None or get_headers is not None):
            transport = AoiRemoteConsumerTransport(base_url=base_url, get_headers=get_headers)
        self.transport = transport
        self.scope_namespace = scope_namespace
        self.retry_existing = retry_existing
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds

    def is_available(self) -> bool:
        if not callable(self.scope_namespace) and (not isinstance(self.scope_namespace, str) or not self.scope_namespace.strip()):
            return False
        if self.transport is None:
            return False
        if hasattr(self.transport, "is_available"):
            return bool(self.transport.is_available())
        if hasattr(self.transport, "has_auth"):
            return bool(self.transport.has_auth())
        return True

    async def generate(self, request: PromptRequest, assets: PromptAssetBundle | None = None, cancel: asyncio.Event | None = None) -> PromptOutput:
        if request.provider_id != self.capability.provider_id or request.model_id != self.capability.model_id:
            raise ProviderUnavailable("Muse provider selection is invalid")
        if not request.external_egress_approved:
            raise ProviderUnavailable("Muse requires external egress approval")
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        if not self.is_available():
            raise ProviderUnavailable("consumer_auth_not_configured")

        scope = self.scope_namespace() if callable(self.scope_namespace) else self.scope_namespace
        operation_id = muse_operation_id(scope, request.idempotency_key)
        prompt = CodexCLIProvider._prompt(request, assets) if assets is not None else request.request
        system = (
            "You are the Generation Studio Prompt Assistant. Return exactly one JSON object and nothing else. "
            "The object must have exactly these keys: positive (non-empty string), negative (string), "
            "notes (array of strings), suggestions (array of strings)."
        )
        user = prompt

        deadline = time.monotonic() + self.timeout_seconds

        def check_timeout() -> float:
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderUnavailable("Muse request timed out; accepted run must not be resent")
            return remaining

        result: dict[str, Any] | None = None
        retry_existing = self.retry_existing() if callable(self.retry_existing) else self.retry_existing
        rem = check_timeout()
        try:
            if retry_existing:
                result = await _run_with_deadline_and_cancel(
                    self.transport.get_turn(
                        consumer_app="73", provider="muse", operation_id=operation_id,
                    ), remaining=rem, cancel=cancel,
                )
                if result is None:
                    raise ProviderUnavailable("consumer_operation_not_found")
            else:
                result = await _run_with_deadline_and_cancel(
                    self.transport.post_turn(
                        consumer_app="73", provider="muse", operation_id=operation_id,
                        system=system, user=user,
                    ), remaining=rem, cancel=cancel,
                )
        except asyncio.CancelledError:
            raise
        except ProviderUnavailable:
            raise
        except (httpx.TimeoutException, httpx.NetworkError, asyncio.TimeoutError):
            # 受付済みの可能性があるため GET のみで確認する。
            check_timeout()
            result = None

        if result is not None:
            state = result.get("state")
            if state in {"failed", "error"}:
                raise ProviderUnavailable("Muse turn failed")
            if state in {"cancelled", "canceled"}:
                raise asyncio.CancelledError

        if result is None or result.get("state") != "replied":
            while True:
                check_timeout()
                sleep_sec = min(self.poll_seconds, max(0.001, deadline - time.monotonic()))
                await _sleep_cancellable(sleep_sec, cancel=cancel)
                check_timeout()

                poll_res = None
                try:
                    rem = check_timeout()
                    poll_res = await _run_with_deadline_and_cancel(
                        self.transport.get_turn(
                            consumer_app="73",
                            provider="muse",
                            operation_id=operation_id,
                        ),
                        remaining=rem,
                        cancel=cancel,
                    )
                except asyncio.CancelledError:
                    raise
                except ProviderUnavailable:
                    raise
                except (httpx.TimeoutException, httpx.NetworkError, asyncio.TimeoutError):
                    check_timeout()
                    continue

                if poll_res is None:
                    if result is None:
                        raise ProviderUnavailable("consumer_operation_not_found")
                    continue

                state = poll_res.get("state")
                if state == "replied":
                    result = poll_res
                    break
                if state in {"failed", "error"}:
                    raise ProviderUnavailable("Muse turn failed")
                if state in {"cancelled", "canceled"}:
                    raise asyncio.CancelledError

        text = result.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ProviderUnavailable("Muse returned empty text")
        try:
            value = json.loads(text)
            return PromptOutput.model_validate(value, strict=True)
        except (ValueError, TypeError):
            raise ProviderUnavailable("Muse returned an invalid typed response") from None
