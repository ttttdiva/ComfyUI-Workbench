"""本人scopeに束縛された既存Grok Bot接続をPrompt Assistantへ渡す。

正式な41 remote LLM consumer API（POST + GET）に対応したleaf client。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Mapping

import httpx

from .codex_cli_provider import CodexCLIProvider
from .llm import (
    GROK_BOT_MODEL_ID,
    GROK_BOT_PROVIDER_ID,
    GROK_BOT_PUBLIC_MODEL_ID,
    GROK_BOT_PUBLIC_PROVIDER_ID,
    PromptAssetBundle,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderUnavailable,
)
from .muse_session_provider import (
    AoiRemoteConsumerTransport,
    _run_with_deadline_and_cancel,
    _sleep_cancellable,
    _validate_consumer_base_url,
    _validate_timing,
)


@dataclass(frozen=True)
class GrokBotIdentity:
    owner_id: str
    chat_id: str
    generation: int

    def __post_init__(self) -> None:
        if not self.owner_id or not self.chat_id or isinstance(self.generation, bool) or self.generation < 1:
            raise ValueError("Grok Bot identity is invalid")


def grok_bot_operation_id(identity_or_scope: Any, turn_key: str) -> str:
    """安定かつ1..128文字のoperation_id。"""
    if isinstance(identity_or_scope, GrokBotIdentity):
        body = json.dumps([identity_or_scope.owner_id, identity_or_scope.chat_id, identity_or_scope.generation, turn_key], ensure_ascii=False, separators=(",", ":"))
        return f"aoichat-g{identity_or_scope.generation}-{hashlib.sha256(body.encode('utf-8')).hexdigest()[:40]}"
    scope = str(identity_or_scope) if identity_or_scope is not None else ""
    if not scope.strip() or not turn_key.strip():
        raise ValueError("Grok Bot scope and turn_key are required")
    raw = json.dumps([scope, "grok_bot", turn_key], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]
    return f"c73-grok_bot-{digest}"


class GrokBotTextProvider:
    capability = ProviderCapability(
        provider_id=GROK_BOT_PROVIDER_ID,
        model_id=GROK_BOT_MODEL_ID,
        label="Grok Bot",
        provider_label="Grok Bot",
        public_provider_id=GROK_BOT_PUBLIC_PROVIDER_ID,
        public_model_id=GROK_BOT_PUBLIC_MODEL_ID,
        provider_kind="remote_api",
        requires_credential=True,
        requires_external_egress=True,
        local_only=False,
        status="unavailable",
        supports_cancel=False,
        media=("image", "improve"),
        reasoning_effort=("none",),
        default_reasoning_effort="none",
        provenance={"connection": "aoitalk_grok_bot_chat", "model": "server_owned"},
    )

    def __init__(
        self,
        transport: Any = None,
        identity: Any = None,
        *,
        scope_namespace: Any = None,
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
        self.identity = identity
        self.scope_namespace = scope_namespace or (identity.chat_id if isinstance(identity, GrokBotIdentity) else (str(identity) if identity else None))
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
        if (request.provider_id, request.model_id) != (self.capability.provider_id, self.capability.model_id):
            raise ProviderUnavailable("Grok Bot selection is invalid")
        if not request.external_egress_approved:
            raise ProviderUnavailable("Grok Bot requires external egress approval")
        if request.reasoning_effort not in {None, "none"}:
            raise ProviderUnavailable("Grok Bot does not support reasoning effort")
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        if not self.is_available():
            raise ProviderUnavailable("consumer_auth_not_configured")

        # 既存duck typing transport (lookup / send_once) への後方互換
        if hasattr(self.transport, "lookup") and hasattr(self.transport, "send_once"):
            return await self._legacy_generate(request, assets, cancel)

        scope = self.scope_namespace() if callable(self.scope_namespace) else self.scope_namespace
        operation_id = grok_bot_operation_id(scope, request.idempotency_key)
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
                raise ProviderUnavailable("Grok Bot outcome is uncertain; reconcile without resending")
            return remaining

        result: dict[str, Any] | None = None
        retry_existing = self.retry_existing() if callable(self.retry_existing) else self.retry_existing
        rem = check_timeout()
        try:
            if retry_existing:
                result = await _run_with_deadline_and_cancel(
                    self.transport.get_turn(
                        consumer_app="73", provider="grok_bot", operation_id=operation_id,
                    ), remaining=rem, cancel=cancel,
                )
                if result is None:
                    raise ProviderUnavailable("consumer_operation_not_found")
            else:
                result = await _run_with_deadline_and_cancel(
                    self.transport.post_turn(
                        consumer_app="73", provider="grok_bot", operation_id=operation_id,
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
                raise ProviderUnavailable("Grok Bot turn failed")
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
                            provider="grok_bot",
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
                    raise ProviderUnavailable("Grok Bot turn failed")
                if state in {"cancelled", "canceled"}:
                    raise asyncio.CancelledError

        text = result.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ProviderUnavailable("Grok Bot returned empty text")
        try:
            value = json.loads(text)
            return PromptOutput.model_validate(value, strict=True)
        except (ValueError, TypeError):
            raise ProviderUnavailable("Grok Bot returned an invalid typed response") from None

    async def _legacy_generate(self, request: PromptRequest, assets: PromptAssetBundle | None, cancel: asyncio.Event | None) -> PromptOutput:
        turn_key = request.idempotency_key
        operation_id = grok_bot_operation_id(self.identity, turn_key)
        prompt = CodexCLIProvider._prompt(request, assets) if assets is not None else request.request

        deadline = time.monotonic() + self.timeout_seconds

        def check_timeout() -> float:
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderUnavailable("Grok Bot outcome is uncertain; reconcile without resending")
            return remaining

        async def run() -> PromptOutput:
            rem = check_timeout()
            result = await _run_with_deadline_and_cancel(self.transport.lookup(self.identity, operation_id), remaining=rem, cancel=cancel)
            if result is None:
                rem = check_timeout()
                result = await _run_with_deadline_and_cancel(self.transport.send_once(self.identity, turn_key, prompt), remaining=rem, cancel=cancel)
            if not isinstance(result, Mapping) or result.get("operation_id") != operation_id:
                raise ProviderUnavailable("Grok Bot response correlation failed")
            if result.get("state") != "replied" or result.get("response_truncated"):
                raise ProviderUnavailable("Grok Bot response is pending or incomplete; reconcile without resending")
            text = result.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ProviderUnavailable("Grok Bot returned empty text")
            try:
                return PromptOutput.model_validate(json.loads(text), strict=True)
            except (TypeError, ValueError):
                raise ProviderUnavailable("Grok Bot returned an invalid typed response") from None

        try:
            return await run()
        except asyncio.TimeoutError:
            raise ProviderUnavailable("Grok Bot outcome is uncertain; reconcile without resending") from None
