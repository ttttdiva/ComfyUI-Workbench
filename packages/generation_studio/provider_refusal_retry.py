"""Optional local retry when an image or video provider refuses adult content.

The decision is explicit and off unless ``GENERATION_STUDIO_PROVIDER_REFUSAL_RETRY``
is true. Transport failures, HTTP 400 validation, and timeouts are not refusals.
This module only chooses the local target and the lineage note. It does not
submit a second Run.
"""

from __future__ import annotations

import os
import re

_TRUE = {"1", "true", "yes", "on"}
_REFUSAL = re.compile(
    r"(content[_\s-]?policy|moderation|policy violation|content_filter|safety system)",
    re.IGNORECASE,
)
_NOT_REFUSAL = re.compile(r"\b(timeout|timed out|json|unavailable|rate limit|http 400)\b", re.IGNORECASE)

LOCAL_IMAGE_TARGET = "novelai"
LOCAL_VIDEO_TARGET = "local_h3"


def provider_refusal_retry_enabled() -> bool:
    return os.environ.get("GENERATION_STUDIO_PROVIDER_REFUSAL_RETRY", "").strip().lower() in _TRUE


def looks_like_provider_refusal(detail: str) -> bool:
    text = detail or ""
    if _NOT_REFUSAL.search(text):
        return False
    return _REFUSAL.search(text) is not None


def local_retry_target(media: str) -> str:
    return LOCAL_VIDEO_TARGET if media == "video" else LOCAL_IMAGE_TARGET


def lineage_note(media: str, detail: str) -> str | None:
    """Return the history note for a refused provider call, or None to keep the old failure."""

    if not provider_refusal_retry_enabled() or not looks_like_provider_refusal(detail):
        return None
    return f"provider refused; local retry target {local_retry_target(media)}"
