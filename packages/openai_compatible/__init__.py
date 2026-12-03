"""Shared bounded OpenAI-compatible transport API."""

from .client import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_RETRY_AFTER_MAX_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    ChatCompletionResult,
    ChatCompletionsResult,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
    OpenAICompatibleResult,
    TransportTimeout,
    TransportUnavailable,
    post_json,
    post_json_async,
    post_json_sync,
    validate_json_object,
)
from .errors import (
    InvalidResponse,
    ProviderHTTPError,
    ResponseTooLarge,
    TransportCancelled,
    TransportError,
    redact_text,
)
from .schemas import build_json_schema_response_format

__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_RETRY_AFTER_MAX_SECONDS",
    "DEFAULT_TIMEOUT_SECONDS",
    "ChatCompletionResult",
    "ChatCompletionsResult",
    "InvalidResponse",
    "OpenAICompatibleClient",
    "OpenAICompatibleConfig",
    "OpenAICompatibleResult",
    "ProviderHTTPError",
    "ResponseTooLarge",
    "TransportCancelled",
    "TransportError",
    "TransportTimeout",
    "TransportUnavailable",
    "build_json_schema_response_format",
    "post_json",
    "post_json_async",
    "post_json_sync",
    "redact_text",
    "validate_json_object",
]
