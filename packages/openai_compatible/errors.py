"""Public exceptions for the bounded OpenAI-compatible transport.

The exception types in this module intentionally contain only bounded,
redacted provider information.  In particular, an API key is never retained
in an exception attribute or included in ``str(exc)``.
"""

from __future__ import annotations

from typing import Any


class TransportError(Exception):
    """A request could not be completed after the configured retry budget."""


class ProviderHTTPError(TransportError):
    """The provider returned an HTTP error response.

    The provider body is deliberately discarded.  A provider may echo bearer
    credentials or user prompts, so callers may inspect only the status code
    and optional opaque request id.
    """

    def __init__(
        self,
        status_code: int,
        body: str = "",
        *,
        request_id: str | None = None,
        diagnostic_kind: str | None = None,
    ) -> None:
        self.status_code = int(status_code)
        # Keep the attribute for compatibility with old adapters, but never
        # retain or expose response text (which may contain a prompt/token).
        self.body = ""
        self.request_id = str(request_id)[:256] if request_id else None
        self.diagnostic_kind = diagnostic_kind if diagnostic_kind in {"http_error", "content_filter"} else "http_error"
        super().__init__(f"provider returned HTTP {self.status_code}")


class ResponseTooLarge(TransportError):
    """The provider response exceeded the configured byte bound."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        super().__init__(f"provider response exceeded {self.limit} bytes")


class TransportCancelled(TransportError):
    """The caller requested cancellation while a request was in flight."""

    def __init__(self) -> None:
        super().__init__("provider request was cancelled")


class InvalidResponse(TransportError):
    """The provider response was not a valid OpenAI chat completion."""

    _SAFE_DIAGNOSTIC_KINDS = frozenset(
        {
            "structured_refusal",
            "content_filter",
            "text_refusal",
            "json_parse",
            "typed_validation",
        }
    )

    def __init__(self, message: str = "provider response is invalid", *, diagnostic_kind: str | None = None) -> None:
        self.diagnostic_kind = diagnostic_kind if diagnostic_kind in self._SAFE_DIAGNOSTIC_KINDS else None
        super().__init__(message)


def redact_text(value: Any, *secrets: str, limit: int = 1200) -> str:
    """Return bounded text with all non-empty secret values replaced.

    ``httpx`` exceptions can include request metadata and provider body text;
    keeping this helper central makes it difficult for a new error path to
    accidentally expose a bearer token.
    """

    text = str(value or "")
    for secret in secrets:
        if secret:
            text = text.replace(str(secret), "[REDACTED]")
    return text[: max(0, int(limit))]
