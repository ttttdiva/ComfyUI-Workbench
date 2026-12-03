"""Classify LLM refusals and pick a looser fallback provider.

Unavailable/timeout/JSON failures stay distinct from a content refusal.
Fallback never approves new egress or invents a cost budget.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .local_llm_profiles import QWEN38_HERETIC_PROFILE

PROVIDER_REFUSED_CODE = "provider_refused"
REFUSAL_FALLBACK_ENV = "GENERATION_STUDIO_LLM_REFUSAL_FALLBACK"
REFUSAL_FALLBACK_ORDER_ENV = "GENERATION_STUDIO_LLM_REFUSAL_FALLBACK_ORDER"

# These values are the only provider failure details allowed to cross the
# worker/domain boundary.  Keep the refusal classifier and the diagnostic
# projection together: a second, independently maintained refusal detector
# would make fallback and durable error records disagree.
DIAGNOSTIC_KINDS = (
    "structured_refusal",
    "content_filter",
    "text_refusal",
    "http_error",
    "transport_timeout",
    "transport_unavailable",
    "json_parse",
    "typed_validation",
)
_DIAGNOSTIC_KIND_SET = frozenset(DIAGNOSTIC_KINDS)

# Internal catalog IDs.  Public IDs are projected by the API.
DEFAULT_REFUSAL_FALLBACK_ORDER = ("grok", "deepinfra", "local_openai")
_ALLOWED_FALLBACK_PROVIDERS = frozenset(DEFAULT_REFUSAL_FALLBACK_ORDER)

_REFUSAL_TEXT = re.compile(
    r"(?is)^\s*(?:"
    # Only direct, first-person refusals are accepted.  In particular, do not
    # treat an explanatory paragraph beginning with ``As an AI`` or a quoted
    # refusal as the assistant refusing the current request.
    r"i(?:'m| am) sorry[,.]?\s+i (?:can(?:not|'t)|won't|am unable)\b"
    r"|i (?:can(?:not|'t)|won't) (?:help|assist|generate|create|write|comply)\b(?!\s+but\b)"
    r"|i(?:'m| am) (?:unable|not able) to (?:help|assist|generate|create)\b"
    r"|as an ai(?: language model)?\b[^.!?\n]{0,120}\bi (?:can(?:not|'t)|won't) (?:help|assist|generate|create|write|comply)\b(?!\s+but\b)"
    r"|この内容には対応できません(?:[。.!?](?:\s|$)|$)"
    r"|お手伝いでき(?:ません|かねます)(?:[。.!?](?:\s|$)|$)"
    r"|生成できません(?:[。.!?](?:\s|$)|$)"
    r")"
)
_REFUSAL_MESSAGES = frozenset(
    {
        "provider refused the request",
        "provider response contained a refusal",
    }
)
_HTTP_CONTENT_FILTER_CODES = frozenset(
    {
        "content_filter",
        "content_filter_policy",
        "content_policy_violation",
        "safety_filter",
    }
)
TRANSIENT_HTTP_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def refusal_fallback_enabled_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """Return the operator default.  Unset means enabled."""

    raw = str((environ or os.environ).get(REFUSAL_FALLBACK_ENV, "1")).strip().lower()
    return raw not in {"0", "false", "no", "off"}


def parse_refusal_fallback_order(values: Sequence[str] | str | None) -> tuple[str, ...]:
    """Return a de-duplicated, allowlisted internal provider order."""

    if values is None:
        return DEFAULT_REFUSAL_FALLBACK_ORDER
    if isinstance(values, str):
        parts = [item.strip() for item in values.split(",")]
    else:
        parts = [str(item).strip() for item in values]
    seen: list[str] = []
    for item in parts:
        provider_id = _internal_provider_id(item)
        if provider_id in _ALLOWED_FALLBACK_PROVIDERS and provider_id not in seen:
            seen.append(provider_id)
    return tuple(seen) or DEFAULT_REFUSAL_FALLBACK_ORDER


def refusal_fallback_order_from_env(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    raw = str((environ or os.environ).get(REFUSAL_FALLBACK_ORDER_ENV, "")).strip()
    if not raw:
        return DEFAULT_REFUSAL_FALLBACK_ORDER
    return parse_refusal_fallback_order(raw)


def _internal_provider_id(value: str) -> str:
    aliases = {
        "grok": "grok",
        "llp_grok_gateway": "grok",
        "deepinfra": "deepinfra",
        "llp_deepinfra_cloud": "deepinfra",
        "local_openai": "local_openai",
        "llp_local_openai": "local_openai",
    }
    return aliases.get(value, value)


def looks_like_refusal_text(value: Any) -> bool:
    """True when unstructured assistant text is a refusal, not typed JSON."""

    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or text[:1] in "{[":
        return False
    return bool(_REFUSAL_TEXT.search(text[:400]))


def _text_parts(value: Any) -> tuple[str, ...]:
    """Extract only provider text parts for the shared refusal classifier."""

    if isinstance(value, str):
        return (value,)
    if not isinstance(value, list):
        return ()
    parts: list[str] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        part_type = str(item.get("type", "")).lower()
        if part_type not in {"text", "output_text", "input_text"}:
            continue
        text = item.get("text")
        if isinstance(text, str):
            parts.append(text)
    return tuple(parts)


def diagnostic_kind_for_body(body: Any) -> str | None:
    """Classify a provider envelope without retaining its contents.

    The function intentionally returns only a bounded kind.  It is shared by
    injected transports and production adapters so structured refusals,
    content filters, and direct refusal prose cannot silently become generic
    JSON/validation failures or trigger fallback inconsistently.
    """

    if not isinstance(body, Mapping):
        return None
    output = body.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, Mapping):
                continue
            if any(looks_like_refusal_text(text) for text in _text_parts([item])):
                return "text_refusal"
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                if str(part.get("type", "")).lower() == "refusal":
                    return "structured_refusal"
                if isinstance(part.get("refusal"), str) and str(part.get("refusal")).strip():
                    return "structured_refusal"
                if any(looks_like_refusal_text(text) for text in _text_parts([part])):
                    return "text_refusal"
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        finish = str(choices[0].get("finish_reason") or "").lower()
        if finish in {"content_filter", "content_filter_policy"}:
            return "content_filter"
        message = choices[0].get("message")
        if isinstance(message, Mapping):
            refusal = message.get("refusal")
            if isinstance(refusal, str) and refusal.strip():
                return "structured_refusal"
            if any(looks_like_refusal_text(text) for text in _text_parts(message.get("content"))):
                return "text_refusal"
    if any(looks_like_refusal_text(text) for text in _text_parts(body.get("output_text"))):
        return "text_refusal"
    return None


def provider_body_is_refusal(body: Any) -> bool:
    """Inspect a Chat Completions / Responses envelope without logging it."""

    return diagnostic_kind_for_body(body) in {
        "structured_refusal",
        "content_filter",
        "text_refusal",
    }


def diagnostic_kind_for_http_error(body: Any, status: Any) -> str | None:
    """Classify only the server-owned content-filter envelope for HTTP errors.

    A bare HTTP 400 remains ``http_error``.  This allowlist is intentionally
    exact and reads only ``error.code``/``error.type`` tokens; arbitrary error
    text is never retained or interpreted as a refusal.
    """

    try:
        status_value = int(status)
    except (TypeError, ValueError):
        return None
    if not 400 <= status_value <= 599:
        return None
    if status_value == 400 and isinstance(body, Mapping):
        values: list[Any] = [body.get("code"), body.get("type")]
        nested = body.get("error")
        if isinstance(nested, Mapping):
            values.extend((nested.get("code"), nested.get("type")))
        if any(isinstance(value, str) and value.strip().lower() in _HTTP_CONTENT_FILTER_CODES for value in values):
            return "content_filter"
    return "http_error"


def diagnostic_retryable(value: Any) -> bool:
    """Return the safe retry projection shared by job and HTTP envelopes."""

    if isinstance(value, Mapping):
        kind = value.get("kind")
        status = value.get("http_status")
    else:
        kind = getattr(value, "kind", getattr(value, "diagnostic_kind", None))
        status = getattr(value, "http_status", None)
    if kind in {"transport_timeout", "transport_unavailable"}:
        return True
    if kind != "http_error":
        return False
    try:
        return int(status) in TRANSIENT_HTTP_STATUS
    except (TypeError, ValueError):
        return False


def diagnostic_for_error(exc: BaseException) -> tuple[str | None, int | None]:
    """Return a safe ``(kind, http_status)`` pair for a provider failure.

    Only exception type names, bounded diagnostic attributes, and stable
    server-authored messages are inspected.  Provider bodies, URLs, request
    IDs, and arbitrary exception text are never returned.
    """

    seen: set[int] = set()
    current: BaseException | None = exc
    for _ in range(4):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        kind = getattr(current, "diagnostic_kind", None)
        if isinstance(kind, str) and kind in _DIAGNOSTIC_KIND_SET:
            status = getattr(current, "http_status", getattr(current, "status_code", None))
            try:
                status_value = int(status) if status is not None else None
            except (TypeError, ValueError):
                status_value = None
            if status_value is not None and not 400 <= status_value <= 599:
                status_value = None
            return kind, status_value
        status = getattr(current, "status_code", None)
        try:
            status_value = int(status) if status is not None else None
        except (TypeError, ValueError):
            status_value = None
        if status_value is not None and not 400 <= status_value <= 599:
            status_value = None
        name = type(current).__name__
        if name == "ProviderRefused":
            return "text_refusal", None
        if name == "ProviderHTTPError":
            return "http_error", status_value
        if name in {"TransportTimeout", "TimeoutError", "ReadTimeout"}:
            return "transport_timeout", None
        if name in {"TransportUnavailable", "TransportError", "ConnectError"}:
            transport_message = str(current).strip().lower()
            if "timed out" in transport_message or "timeout" in transport_message:
                return "transport_timeout", None
            return "transport_unavailable", None
        if name == "InvalidResponse":
            message = str(current).strip().lower()
            if "not valid json" in message or ("json" in message and "object" not in message):
                return "json_parse", None
            if "refused" in message:
                return "text_refusal", None
            return "typed_validation", None
        message = str(current).strip().lower()
        if message in {"provider request timed out", "provider transport timed out", "local ollama request timed out"} or "timed out" in message or "timeout" in message:
            return "transport_timeout", None
        if message in {"provider response is not json", "provider response is not valid json", "provider assistant content is not valid json"}:
            return "json_parse", None
        if message in {"provider returned an invalid typed response", "provider assistant content is invalid", "provider response is not a typed object"}:
            return "typed_validation", None
        current = current.__cause__ or current.__context__
    return None, None


# Descriptive aliases keep the contract discoverable for adapters/tests while
# preserving the original function names used by the refusal fallback.
provider_body_diagnostic = diagnostic_kind_for_body
classify_provider_error = diagnostic_for_error


def is_refusal_error(exc: BaseException) -> bool:
    """Return True for a classified content refusal, not transport failure."""

    name = type(exc).__name__
    if name == "ProviderRefused":
        return True
    if getattr(exc, "diagnostic_kind", None) in {"structured_refusal", "content_filter", "text_refusal"}:
        return True
    message = str(exc).strip().lower()
    if message in _REFUSAL_MESSAGES:
        return True
    cause = exc.__cause__
    if cause is not None and cause is not exc:
        cause_message = str(cause).strip().lower()
        if cause_message in _REFUSAL_MESSAGES:
            return True
    return False


def local_profile_is_heretic(capability: Any) -> bool:
    provenance = getattr(capability, "provenance", {}) or {}
    model_id = str(getattr(capability, "model_id", "") or "")
    profile = str(provenance.get("profile", "") or "")
    return model_id == QWEN38_HERETIC_PROFILE.id or profile == QWEN38_HERETIC_PROFILE.id


def fallback_request_updates(request: Any, capability: Any) -> dict[str, Any] | None:
    """Return PromptRequest updates, or None when consent/policy cannot follow."""

    requires_egress = bool(getattr(capability, "requires_external_egress", False))
    supports_budget = bool(getattr(capability, "supports_cost_budget", False))
    if requires_egress and not bool(getattr(request, "external_egress_approved", False)):
        return None
    if supports_budget and getattr(request, "max_cost_micros", None) in {None, 0}:
        return None
    updates: dict[str, Any] = {
        "provider_id": capability.provider_id,
        "model_id": capability.model_id,
    }
    if not requires_egress:
        updates["external_egress_approved"] = False
        updates["max_cost_micros"] = None
    elif not supports_budget:
        updates["max_cost_micros"] = None
    return updates


def iter_refusal_fallback_targets(
    registry: Any,
    request: Any,
    *,
    failed_provider_id: str,
    order: Sequence[str] | None = None,
) -> list[Any]:
    """Return catalog rows to try after a refusal, skipping the failed provider."""

    selected = parse_refusal_fallback_order(order)
    rows: list[Any] = []
    seen: set[tuple[str, str]] = {(failed_provider_id, str(getattr(request, "model_id", "")))}
    for provider_id in selected:
        if provider_id == failed_provider_id:
            continue
        capability = next(
            (
                row
                for row in registry.capabilities()
                if row.provider_id == provider_id and row.enabled
            ),
            None,
        )
        if capability is None:
            continue
        if provider_id == "local_openai" and not local_profile_is_heretic(capability):
            continue
        key = (capability.provider_id, capability.model_id)
        if key in seen:
            continue
        if fallback_request_updates(request, capability) is None:
            continue
        seen.add(key)
        rows.append(capability)
    return rows
