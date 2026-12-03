"""MiniMax H3 V2 remote transport and request contract.

This module is deliberately separate from :mod:`h3_execution`: the latter
validates local ComfyUI frame grids, while this module ports the public
MiniMax-H3 V2 HTTP contract (content roles, 2K resolution, 4--15 second
integer duration, and provider limits).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .security import reject_secret_or_path


VIDEO_V2_MODEL = "MiniMax-H3"
# Stable, server-owned aliases used in Run/Manifest/provider routing.  These
# are intentionally distinct from ``VIDEO_V2_MODEL``, the provider wire value,
# so a browser cannot select an arbitrary vendor model by copying the POST
# body shape.
MINIMAX_H3_V2_PROVIDER_ID = "minimax_api_v2"
MINIMAX_H3_V2_MODEL_ID = "minimax_h3_v2"
MINIMAX_H3_V2_WIRE_MODEL = VIDEO_V2_MODEL
VIDEO_V2_RATIOS = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
VIDEO_V2_IMAGE_ROLES = ("first_frame", "last_frame", "reference_image")
VIDEO_V2_MEDIA_SIZE_LIMITS = {
    "image": 30 * 1024 * 1024,
    "video": 50 * 1024 * 1024,
    "audio": 15 * 1024 * 1024,
}
VIDEO_V2_MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024
VIDEO_V2_GENERATION_PATH = "/v2/video_generation"
VIDEO_V2_QUERY_PATH = "/v2/query/video_generation"
_TASK_ID = re.compile(r"^[A-Za-z0-9_-]{1,256}$")
_URL_SCHEMES = ("http://", "https://", "mm_file://", "data:")
_OUTPUT_FILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}$")
_OUTPUT_MIME_TYPES = frozenset(
    {
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "video/x-matroska",
        "video/ogg",
        "video/mpeg",
    }
)
_SECRET_MARKER = re.compile(
    r"(?:token|secret|password|credential|authorization|cookie|api[_-]?key)",
    re.IGNORECASE,
)


class MiniMaxH3V2TaskStatus(str, Enum):
    """Closed, canonical status vocabulary used by the remote worker.

    MiniMax has returned several casing/wording variants across API versions.
    :meth:`MiniMaxH3V2Task.normalized_status` maps only those known aliases to
    this enum.  A new provider status is deliberately rejected instead of
    being treated as ``processing`` or ``succeeded`` by accident.
    """

    QUEUED = "queued"
    SUBMITTED = "submitted"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_TASK_STATUS_ALIASES: dict[str, MiniMaxH3V2TaskStatus] = {
    # Queue/in-flight aliases seen in provider SDKs and fake transports.
    "pending": MiniMaxH3V2TaskStatus.QUEUED,
    "queued": MiniMaxH3V2TaskStatus.QUEUED,
    "queueing": MiniMaxH3V2TaskStatus.QUEUED,
    "preparing": MiniMaxH3V2TaskStatus.QUEUED,
    "submitted": MiniMaxH3V2TaskStatus.SUBMITTED,
    "processing": MiniMaxH3V2TaskStatus.PROCESSING,
    "running": MiniMaxH3V2TaskStatus.PROCESSING,
    "in_progress": MiniMaxH3V2TaskStatus.PROCESSING,
    # Keep successful spellings narrow and explicit.  Unknown terminal words
    # must not be interpreted as success by a worker.
    "success": MiniMaxH3V2TaskStatus.SUCCEEDED,
    "succeed": MiniMaxH3V2TaskStatus.SUCCEEDED,
    "succeeded": MiniMaxH3V2TaskStatus.SUCCEEDED,
    "complete": MiniMaxH3V2TaskStatus.SUCCEEDED,
    "completed": MiniMaxH3V2TaskStatus.SUCCEEDED,
    "failed": MiniMaxH3V2TaskStatus.FAILED,
    "fail": MiniMaxH3V2TaskStatus.FAILED,
    "failure": MiniMaxH3V2TaskStatus.FAILED,
    "error": MiniMaxH3V2TaskStatus.FAILED,
    "cancelled": MiniMaxH3V2TaskStatus.CANCELLED,
    "canceled": MiniMaxH3V2TaskStatus.CANCELLED,
    "cancel": MiniMaxH3V2TaskStatus.CANCELLED,
}
MINIMAX_H3_V2_TERMINAL_STATUSES = frozenset(
    {
        MiniMaxH3V2TaskStatus.SUCCEEDED,
        MiniMaxH3V2TaskStatus.FAILED,
        MiniMaxH3V2TaskStatus.CANCELLED,
    }
)
MINIMAX_H3_V2_IN_FLIGHT_STATUSES = frozenset(
    {
        MiniMaxH3V2TaskStatus.QUEUED,
        MiniMaxH3V2TaskStatus.SUBMITTED,
        MiniMaxH3V2TaskStatus.PROCESSING,
    }
)


def normalize_minimax_h3_v2_status(value: Any) -> MiniMaxH3V2TaskStatus:
    """Normalize one provider status through the closed task vocabulary."""

    if isinstance(value, MiniMaxH3V2TaskStatus):
        return value
    if not isinstance(value, str):
        raise MiniMaxH3V2TransportError("MiniMax H3 V2 task status is malformed")
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _TASK_STATUS_ALIASES[key]
    except KeyError as exc:
        raise MiniMaxH3V2TransportError("MiniMax H3 V2 task status is unknown") from exc


class MiniMaxH3V2InputError(ValueError):
    """Input violates the server-owned MiniMax H3 V2 contract."""


class MiniMaxH3V2TransportError(RuntimeError):
    """Provider transport or response protocol failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class MiniMaxH3V2URL(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str

    @model_validator(mode="after")
    def validate_url(self) -> "MiniMaxH3V2URL":
        # Data URIs may be tens of megabytes (the provider's body/media limits
        # enforce the meaningful ceiling); do not apply a tiny URL-string cap
        # that would reject otherwise valid base64 inputs.
        if not self.url or len(self.url) > 128 * 1024 * 1024:
            raise MiniMaxH3V2InputError("MiniMax-H3 media URL is empty or too long.")
        if not self.url.startswith(_URL_SCHEMES):
            raise MiniMaxH3V2InputError("MiniMax-H3 media input must be a public URL, data URI, or mm_file URI.")
        if any(char in self.url for char in "\r\n\x00"):
            raise MiniMaxH3V2InputError("MiniMax-H3 media URL contains an invalid character.")
        return self


class MiniMaxH3V2OutputLocator(BaseModel):
    """Typed, ephemeral locator for a provider-generated video.

    The provider's terminal response is intentionally not copied into this
    model wholesale.  A worker may consume only one of the two explicit
    locator forms below and must pass it through a provider adapter before
    storing bytes in CAS.  ``value`` is marked ``repr=False`` and
    :meth:`durable_projection` never returns a raw URL, so accidentally
    serialising the object cannot leak a signed download URL into a Run,
    manifest, event, or log.

    ``url`` is restricted to HTTPS here.  The downloader applies a second,
    deployment-owned host/private-address/redirect policy before fetching it.
    ``file_id`` is an opaque provider identifier and is resolved by the
    worker-owned provider adapter; it is not a filesystem path.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["url", "file_id"]
    value: str = Field(..., repr=False)
    mime_type: str = "video/mp4"

    @model_validator(mode="before")
    @classmethod
    def normalize_locator_aliases(cls, value: Any) -> Any:
        """Accept explicit ``url``/``file_id`` field aliases only.

        The terminal envelope remains closed (``TaskOutput.from_wire`` still
        requires a ``locator`` member); this convenience merely avoids making
        worker fakes repeat ``kind``/``value`` when constructing that typed
        member directly.
        """

        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        if "kind" in data or "value" in data:
            return data
        if set(data) <= {"url", "mime_type"} and isinstance(data.get("url"), str):
            return {"kind": "url", "value": data["url"], "mime_type": data.get("mime_type", "video/mp4")}
        if set(data) <= {"file_id", "mime_type"} and isinstance(data.get("file_id"), str):
            return {"kind": "file_id", "value": data["file_id"], "mime_type": data.get("mime_type", "video/mp4")}
        return data

    @model_validator(mode="after")
    def validate_locator(self) -> "MiniMaxH3V2OutputLocator":
        value = self.value
        if not isinstance(value, str) or not value or len(value) > 16 * 1024:
            raise MiniMaxH3V2InputError("MiniMax H3 V2 output locator is empty or too long.")
        if any(char in value for char in "\r\n\x00"):
            raise MiniMaxH3V2InputError("MiniMax H3 V2 output locator contains an invalid character.")
        if self.kind == "url":
            # Raw HTTP URLs are not a safe durable/output contract.  The
            # provider adapter may still use a signed HTTPS URL ephemerally.
            if not value.lower().startswith("https://"):
                raise MiniMaxH3V2InputError("MiniMax H3 V2 output URL must use HTTPS.")
            # Reject userinfo and obvious path/control smuggling before the
            # stricter URL/host policy in ``remote_video`` gets a chance to
            # download the bytes.
            try:
                parsed = urlsplit(value)
            except ValueError as exc:
                raise MiniMaxH3V2InputError("MiniMax H3 V2 output URL is invalid.") from exc
            if parsed.username is not None or parsed.password is not None or not parsed.hostname:
                raise MiniMaxH3V2InputError("MiniMax H3 V2 output URL userinfo is not permitted.")
        else:
            if not _OUTPUT_FILE_ID.fullmatch(value) or ".." in value or _SECRET_MARKER.search(value):
                raise MiniMaxH3V2InputError("MiniMax H3 V2 output file ID is invalid.")
        mime = self.mime_type.split(";", 1)[0].strip().lower() if isinstance(self.mime_type, str) else ""
        if mime not in _OUTPUT_MIME_TYPES:
            raise MiniMaxH3V2InputError("MiniMax H3 V2 output MIME is not allow-listed.")
        object.__setattr__(self, "mime_type", mime)
        return self

    @classmethod
    def from_url(cls, url: str, *, mime_type: str = "video/mp4") -> "MiniMaxH3V2OutputLocator":
        return cls(kind="url", value=url, mime_type=mime_type)

    @classmethod
    def from_file_id(cls, file_id: str, *, mime_type: str = "video/mp4") -> "MiniMaxH3V2OutputLocator":
        return cls(kind="file_id", value=file_id, mime_type=mime_type)

    @property
    def url(self) -> str | None:
        return self.value if self.kind == "url" else None

    @property
    def file_id(self) -> str | None:
        return self.value if self.kind == "file_id" else None

    @property
    def is_url(self) -> bool:
        return self.kind == "url"

    def durable_projection(self) -> dict[str, str]:
        """Return a secret/raw-URL-free projection for durable state.

        File IDs are opaque provider references and may be persisted.  Signed
        URLs are transient credentials in practice; only a deterministic
        digest is retained for audit/idempotency and reconciliation records.
        """

        if self.kind == "file_id":
            return {"kind": "file_id", "file_id": self.value, "mime_type": self.mime_type}
        return {
            "kind": "url",
            "url_sha256": hashlib.sha256(self.value.encode("utf-8")).hexdigest(),
            "mime_type": self.mime_type,
        }

    # Explicit alias used by repository/worker serializers.  Keeping this
    # spelling separate from Pydantic's ``model_dump`` makes accidental raw
    # URL persistence easy to spot in code review.
    to_durable_projection = durable_projection

    def __repr__(self) -> str:
        return (
            "MiniMaxH3V2OutputLocator("
            f"kind={self.kind!r}, value=<redacted>, mime_type={self.mime_type!r})"
        )


class MiniMaxH3V2TaskOutput(BaseModel):
    """Canonical terminal output envelope understood by the worker.

    This deliberately accepts only ``{"locator": {"kind", "value"}}``
    (plus the locator's MIME field).  The raw MiniMax V2 adapter has one
    narrowly documented exception: a successful H3 generation/video task's
    top-level ``content.url`` is converted into this envelope before the
    model is built.  Other provider ``content`` maps are never promoted.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    locator: MiniMaxH3V2OutputLocator

    @classmethod
    def from_wire(cls, value: Any) -> "MiniMaxH3V2TaskOutput":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise MiniMaxH3V2InputError("MiniMax H3 V2 terminal output must be an object.")
        # Keep the envelope closed.  A raw URL/file_id at the *task* root is
        # intentionally not accepted; callers must map a documented provider
        # response into this explicit schema at the adapter boundary.  For
        # adapters that already selected the ``output`` field, accepting the
        # direct ``{"url": ...}``/``{"file_id": ...}`` locator form is still
        # explicit and typed (it is not a fallback to generic ``content``).
        keys = set(value)
        if keys == {"locator"}:
            locator = value["locator"]
        elif keys <= {"url", "file_id", "mime_type"} and keys & {"url", "file_id"}:
            if "url" in value and "file_id" in value:
                raise MiniMaxH3V2InputError("MiniMax H3 V2 terminal output has an ambiguous locator.")
            locator = value
        else:
            raise MiniMaxH3V2InputError("MiniMax H3 V2 terminal output has an unknown shape.")
        try:
            typed_locator = (
                locator
                if isinstance(locator, MiniMaxH3V2OutputLocator)
                else MiniMaxH3V2OutputLocator.model_validate(locator)
            )
        except Exception as exc:
            raise MiniMaxH3V2InputError("MiniMax H3 V2 terminal output locator is malformed.") from exc
        return cls(locator=typed_locator)


class MiniMaxH3V2Content(BaseModel):
    """One official V2 content item.

    Media URLs are represented as ``{"url": ...}`` in the wire body, while
    accepting a string during validation for ergonomic server-side callers.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["text", "image_url", "video_url", "audio_url"]
    text: str | None = None
    image_url: MiniMaxH3V2URL | None = None
    video_url: MiniMaxH3V2URL | None = None
    audio_url: MiniMaxH3V2URL | None = None
    role: str | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_url_fields(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise MiniMaxH3V2InputError("MiniMax-H3 content item must be an object.")
        item = dict(value)
        for field in ("image_url", "video_url", "audio_url"):
            raw = item.get(field)
            if isinstance(raw, str):
                item[field] = {"url": raw}
        return item

    @model_validator(mode="after")
    def validate_shape(self) -> "MiniMaxH3V2Content":
        fields = {
            "text": self.text,
            "image_url": self.image_url,
            "video_url": self.video_url,
            "audio_url": self.audio_url,
        }
        required = self.type
        if required == "text":
            if self.text is None:
                raise MiniMaxH3V2InputError("MiniMax-H3 text content is missing text.")
            if self.image_url or self.video_url or self.audio_url:
                raise MiniMaxH3V2InputError("MiniMax-H3 text content cannot carry media fields.")
            if self.role is not None:
                raise MiniMaxH3V2InputError("MiniMax-H3 text content cannot carry a role.")
        elif fields[required] is None:
            raise MiniMaxH3V2InputError(f"MiniMax-H3 {required} content is missing its URL.")
        else:
            if self.text is not None or any(fields[name] is not None for name in fields if name != required):
                raise MiniMaxH3V2InputError("MiniMax-H3 content item contains fields for another media type.")
        if self.type == "image_url" and self.role not in {None, *VIDEO_V2_IMAGE_ROLES}:
            raise MiniMaxH3V2InputError(
                "MiniMax-H3 image role must be one of: first_frame, last_frame, reference_image."
            )
        if self.type == "video_url" and self.role != "reference_video":
            raise MiniMaxH3V2InputError("MiniMax-H3 video role must be reference_video.")
        if self.type == "audio_url" and self.role != "reference_audio":
            raise MiniMaxH3V2InputError("MiniMax-H3 audio role must be reference_audio.")
        return self

    @property
    def media_url(self) -> str | None:
        value = self.image_url or self.video_url or self.audio_url
        return value.url if value else None


class MiniMaxH3V2Request(BaseModel):
    """Canonical POST body for ``/v2/video_generation``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = VIDEO_V2_MODEL
    content: tuple[MiniMaxH3V2Content, ...]
    resolution: str = "2K"
    duration: int = 5
    ratio: str | None = None
    callback_url: str | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise MiniMaxH3V2InputError("MiniMax-H3 request must be an object.")
        data = dict(value)
        if "content" not in data:
            if "contents" in data:
                data["content"] = data.pop("contents")
            elif "prompt" in data:
                prompt = data.pop("prompt")
                data["content"] = [{"type": "text", "text": prompt}]
        if "aspect_ratio" in data and "ratio" not in data:
            data["ratio"] = data.pop("aspect_ratio")
        return data

    @model_validator(mode="after")
    def validate_contract(self) -> "MiniMaxH3V2Request":
        validate_video_v2_request(self)
        return self

    def body_bytes(self) -> bytes:
        return json.dumps(self.model_dump(mode="json", exclude_none=True), ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class MiniMaxH3V2Task(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    id: str
    model: str | None = None
    # Keep the raw provider spelling for backwards-compatible response
    # callers.  ``normalized_status`` below is the typed state-machine value
    # consumed by production workers.
    status: str
    error: dict[str, Any] | None = None
    created_at: int | float | None = None
    updated_at: int | float | None = None
    content: dict[str, Any] | None = None
    resolution: str | None = None
    duration: int | float | None = None
    usage: dict[str, Any] | None = None
    ratio: str | None = None
    task_type: str | None = None
    # MiniMax V2 exposes the generation modality separately from the task
    # type.  Keep it explicit so the raw-provider adapter can require the
    # documented ``generation``/``video`` terminal envelope without making
    # the typed internal fakes repeat wire-only fields.
    modality: str | None = None
    # ``output`` is intentionally separate from the provider's generic
    # ``content`` map.  Only this canonical envelope is eligible for worker
    # download/reconcile; unknown content fields remain opaque metadata.
    output: MiniMaxH3V2TaskOutput | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_and_type_protocol(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise MiniMaxH3V2InputError("MiniMax H3 V2 task must be an object.")
        item = dict(value)
        raw_status = item.get("status")
        if not isinstance(raw_status, str):
            raise MiniMaxH3V2InputError("MiniMax H3 V2 task status is missing or malformed.")
        key = raw_status.strip().lower().replace("-", "_").replace(" ", "_")
        try:
            # Validate through the closed vocabulary but retain the provider's
            # original spelling for existing client compatibility.
            _TASK_STATUS_ALIASES[key]
            item["status"] = raw_status
        except KeyError as exc:
            raise MiniMaxH3V2InputError("MiniMax H3 V2 task status is unknown.") from exc
        # Keep a few explicit envelope spellings for adapter ergonomics, but
        # never promote ``content``/arbitrary task fields into an output.  The
        # aliases are removed before Pydantic's ``extra=allow`` model stores
        # the raw provider object, so durable projections cannot accidentally
        # carry duplicate locator material.
        for alias in ("terminal_output", "output_locator"):
            if alias not in item:
                continue
            if "output" in item:
                raise MiniMaxH3V2InputError("MiniMax H3 V2 task has ambiguous output envelopes.")
            item["output"] = item.pop(alias)
            break
        if "output" in item and item["output"] is not None:
            item["output"] = MiniMaxH3V2TaskOutput.from_wire(item["output"])
        return item

    @classmethod
    def from_provider_wire(cls, value: Mapping[str, Any]) -> "MiniMaxH3V2Task":
        """Adapt one raw MiniMax V2 query envelope into the typed task.

        The public V2 terminal shape is deliberately handled at this
        boundary, rather than in :meth:`normalize_and_type_protocol`, so
        server-side fakes that already carry a typed ``output`` remain
        backwards compatible.  Only the documented success envelope is
        promoted: ``content.url`` on a ``MiniMax-H3`` generation/video task.
        Every other URL/file-id shape is rejected instead of guessed.
        """

        if not isinstance(value, Mapping):
            raise MiniMaxH3V2TransportError("MiniMax H3 V2 response task must be an object")
        item = dict(value)
        try:
            normalized_status = normalize_minimax_h3_v2_status(item.get("status"))
        except Exception as exc:
            raise MiniMaxH3V2TransportError("MiniMax H3 V2 response has an invalid task status") from exc

        if normalized_status is MiniMaxH3V2TaskStatus.SUCCEEDED:
            content_present = "content" in item and item.get("content") is not None
            explicit_output_present = any(
                key in item and item.get(key) is not None
                for key in ("output", "terminal_output", "output_locator")
            )

            # The raw provider adapter has one and only one terminal output
            # authority: the official V2 ``succeeded`` wire envelope.  The
            # alternate status aliases and the internal ``output*`` fields
            # remain available only to already-typed fakes constructed via
            # ``model_validate``; accepting them here would let an arbitrary
            # provider response bypass the documented content.url boundary.
            if normalized_status is MiniMaxH3V2TaskStatus.SUCCEEDED and item.get("status") != "succeeded":
                raise MiniMaxH3V2TransportError(
                    "MiniMax H3 V2 successful task status must be the official succeeded value"
                )

            if content_present or explicit_output_present:
                # A raw provider response that claims a terminal output must
                # identify the exact H3 V2 generation/video contract.  Do
                # not accept missing metadata as an implicit default.
                if (
                    item.get("model") != VIDEO_V2_MODEL
                    or item.get("task_type") != "generation"
                    or item.get("modality") != "video"
                ):
                    raise MiniMaxH3V2TransportError(
                        "MiniMax H3 V2 successful task output locator metadata is invalid"
                    )

            # Never retain a second, untyped URL/file-id authority alongside
            # the official content.url.  ``extra=allow`` is useful for benign
            # provider metadata, but output-like root/nested fields would
            # otherwise remain serialisable (and could carry another signed
            # credential) even after the canonical content map is removed.
            if any(key in item for key in ("url", "file_id", "download_url")):
                raise MiniMaxH3V2TransportError(
                    "MiniMax H3 V2 successful task has an unknown output locator shape"
                )
            for container_key in ("result", "data"):
                nested = item.get(container_key)
                if isinstance(nested, Mapping) and any(
                    key in nested for key in ("url", "download_url", "file_id")
                ):
                    raise MiniMaxH3V2TransportError(
                        "MiniMax H3 V2 successful task has an unknown output locator shape"
                    )

            if content_present:
                if explicit_output_present:
                    raise MiniMaxH3V2TransportError(
                        "MiniMax H3 V2 successful task has ambiguous output locator envelopes"
                    )
                content = item.get("content")
                if not isinstance(content, Mapping):
                    raise MiniMaxH3V2TransportError(
                        "MiniMax H3 V2 successful task has an unknown output locator shape"
                    )
                if set(content) != {"url"}:
                    raise MiniMaxH3V2TransportError(
                        "MiniMax H3 V2 successful task has an unknown output locator shape"
                    )
                raw_url = content.get("url")
                # ``download_url``, nested/result URLs, and arbitrary content
                # maps intentionally never reach the locator constructor.
                if not isinstance(raw_url, str) or not raw_url.strip():
                    raise MiniMaxH3V2TransportError(
                        "MiniMax H3 V2 successful task has an unknown output locator shape"
                    )
                try:
                    # Preserve the provider URL exactly; leading/trailing
                    # whitespace is not silently repaired at this trust
                    # boundary and is rejected by the typed locator policy.
                    locator = MiniMaxH3V2OutputLocator.from_url(raw_url)
                except Exception as exc:
                    raise MiniMaxH3V2TransportError(
                        "MiniMax H3 V2 successful task output locator is malformed"
                    ) from exc
                # Do not retain the provider content map (which normally
                # contains a signed URL) on the task object or its repr.
                item.pop("content", None)
                item["output"] = MiniMaxH3V2TaskOutput(locator=locator)
            elif explicit_output_present:
                # Root-level output fields are not part of the documented V2
                # envelope.  The internal output/terminal_output aliases are
                # likewise not accepted from raw provider responses; a
                # provider-specific compatibility adapter must be explicit.
                raise MiniMaxH3V2TransportError(
                    "MiniMax H3 V2 successful task has an unknown output locator shape"
                )
        try:
            return cls.model_validate(item)
        except MiniMaxH3V2TransportError:
            raise
        except Exception as exc:
            raise MiniMaxH3V2TransportError("MiniMax H3 V2 response has an invalid task") from exc

    @model_validator(mode="after")
    def validate_identity(self) -> "MiniMaxH3V2Task":
        if not isinstance(self.id, str) or not _TASK_ID.fullmatch(self.id):
            raise MiniMaxH3V2InputError("MiniMax H3 V2 task ID is invalid.")
        return self

    @property
    def normalized_status(self) -> MiniMaxH3V2TaskStatus:
        """Return the closed status enum used by worker state machines."""

        # The before-validator guarantees this lookup; keep the defensive
        # branch for objects created through unusual ``model_construct`` paths.
        try:
            return normalize_minimax_h3_v2_status(self.status)
        except (KeyError, TypeError) as exc:
            raise MiniMaxH3V2TransportError("MiniMax H3 V2 task status is unknown") from exc

    @property
    def is_terminal(self) -> bool:
        return self.normalized_status in MINIMAX_H3_V2_TERMINAL_STATUSES

    @property
    def output_locator(self) -> MiniMaxH3V2OutputLocator | None:
        """Return a typed output locator, failing closed for success w/o one."""

        if self.normalized_status == MiniMaxH3V2TaskStatus.SUCCEEDED:
            if self.output is None:
                raise MiniMaxH3V2TransportError(
                    "MiniMax H3 V2 successful task has no typed output locator"
                )
            return self.output.locator
        return None

    terminal_output_locator = output_locator

    def durable_projection(self) -> dict[str, Any]:
        """Return safe task observation data without generic content/URLs."""

        projection: dict[str, Any] = {"task_id": self.id, "status": self.normalized_status.value}
        if self.output is not None:
            projection["output"] = self.output.locator.durable_projection()
        return projection

    to_durable_projection = durable_projection

    @property
    def failure_reason(self) -> str | None:
        if not self.error:
            return None
        code = str(self.error.get("code") or "").strip()
        message = str(self.error.get("message") or "").strip()
        if code and message:
            return f"{code}: {message}"
        return message or code or None


class MiniMaxH3V2SubmitResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    task_id: str

    @model_validator(mode="after")
    def validate_task_identity(self) -> "MiniMaxH3V2SubmitResponse":
        if not _TASK_ID.fullmatch(self.task_id):
            raise MiniMaxH3V2InputError("MiniMax H3 V2 response task ID is invalid.")
        return self

    def __getitem__(self, key: str) -> Any:
        return self.model_dump(mode="json")[key]

    @property
    def id(self) -> str:
        return self.task_id


class MiniMaxH3V2QueryResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    task: MiniMaxH3V2Task

    def __getitem__(self, key: str) -> Any:
        return self.model_dump(mode="json")[key]

    @property
    def status(self) -> str:
        return self.task.status

    @property
    def task_id(self) -> str:
        return self.task.id

    @property
    def normalized_status(self) -> MiniMaxH3V2TaskStatus:
        return self.task.normalized_status

    @property
    def is_terminal(self) -> bool:
        return self.task.is_terminal

    @property
    def output_locator(self) -> MiniMaxH3V2OutputLocator | None:
        """Return terminal output only through the typed fail-closed path."""

        return self.task.output_locator

    terminal_output_locator = output_locator


def data_uri_decoded_size(value: str) -> int | None:
    match = re.fullmatch(r"data:[^;,]+;base64,([\s\S]*)", value)
    if not match:
        return None
    encoded = re.sub(r"\s", "", match.group(1))
    try:
        # validate=True catches invalid alphabet while preserving the official
        # size calculation for valid base64 data URIs.
        decoded = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise MiniMaxH3V2InputError("MiniMax-H3 media data URI contains invalid base64.")
    return len(decoded)


def _validate_data_uri_size(content: MiniMaxH3V2Content) -> None:
    if content.type == "text" or content.media_url is None:
        return
    size = data_uri_decoded_size(content.media_url)
    if size is None:
        return
    kind = {"image_url": "image", "video_url": "video", "audio_url": "audio"}[content.type]
    maximum = VIDEO_V2_MEDIA_SIZE_LIMITS[kind]
    if size > maximum:
        raise MiniMaxH3V2InputError(
            f"MiniMax-H3 {kind} input is {size / 1024 / 1024:.1f} MB; the maximum is {maximum / 1024 / 1024:.1f} MB."
        )


def validate_video_v2_request(request: MiniMaxH3V2Request | Mapping[str, Any]) -> None:
    """Validate the exact public MiniMax CLI V2 contract."""

    typed = request if isinstance(request, MiniMaxH3V2Request) else MiniMaxH3V2Request.model_validate(request)
    if typed.model != VIDEO_V2_MODEL:
        raise MiniMaxH3V2InputError(f"Video Generation V2 only supports {VIDEO_V2_MODEL}.")
    text_items = [item for item in typed.content if item.type == "text"]
    if not any(item.text and item.text.strip() for item in text_items):
        raise MiniMaxH3V2InputError("MiniMax-H3 requires a non-empty text content item.")
    if any(item.text is not None and len(item.text) > 7000 for item in text_items):
        raise MiniMaxH3V2InputError("MiniMax-H3 text content must not exceed 7000 characters.")
    for item in text_items:
        try:
            reject_secret_or_path(item.text or "", "MiniMax-H3 text")
        except ValueError as exc:
            raise MiniMaxH3V2InputError("MiniMax-H3 text contains an unsafe path or value.") from exc
    if typed.resolution != "2K":
        raise MiniMaxH3V2InputError("MiniMax-H3 currently only supports 2K resolution.")
    if isinstance(typed.duration, bool) or not isinstance(typed.duration, int) or not 4 <= typed.duration <= 15:
        raise MiniMaxH3V2InputError("MiniMax-H3 duration must be an integer from 4 to 15 seconds.")
    if typed.ratio is not None and typed.ratio not in VIDEO_V2_RATIOS:
        raise MiniMaxH3V2InputError(
            "MiniMax-H3 ratio must be one of: adaptive, 21:9, 16:9, 4:3, 1:1, 3:4, 9:16."
        )
    for item in typed.content:
        _validate_data_uri_size(item)
    images = [item for item in typed.content if item.type == "image_url"]
    videos = [item for item in typed.content if item.type == "video_url"]
    audios = [item for item in typed.content if item.type == "audio_url"]
    first_frames = [item for item in images if item.role in {None, "first_frame"}]
    last_frames = [item for item in images if item.role == "last_frame"]
    reference_images = [item for item in images if item.role == "reference_image"]
    has_frame_input = bool(first_frames or last_frames)
    has_reference_input = bool(reference_images or videos or audios)
    if len(first_frames) > 1 or len(last_frames) > 1:
        raise MiniMaxH3V2InputError("MiniMax-H3 accepts at most one first frame and one last frame.")
    if len(reference_images) > 9 or len(videos) > 3 or len(audios) > 3:
        raise MiniMaxH3V2InputError(
            "MiniMax-H3 accepts up to 9 reference images, 3 reference videos, and 3 reference audios."
        )
    if has_frame_input and has_reference_input:
        raise MiniMaxH3V2InputError("MiniMax-H3 frame inputs and reference inputs cannot be used together.")
    if audios and not reference_images and not videos:
        raise MiniMaxH3V2InputError(
            "MiniMax-H3 reference audio requires at least one reference image or reference video."
        )
    is_text_only = all(item.type == "text" for item in typed.content)
    if is_text_only and (typed.ratio is None or typed.ratio == "adaptive"):
        raise MiniMaxH3V2InputError("MiniMax-H3 text-to-video requires a concrete ratio; adaptive is not supported.")
    if len(typed.body_bytes()) > VIDEO_V2_MAX_REQUEST_BODY_BYTES:
        raise MiniMaxH3V2InputError(
            "MiniMax-H3 request body exceeds the maximum of 64 MiB; use public URLs or mm_file:// file IDs."
        )


def validate_minimax_h3_v2_request(request: MiniMaxH3V2Request | Mapping[str, Any]) -> None:
    return validate_video_v2_request(request)


def build_video_v2_request(
    *,
    prompt: str,
    images: Sequence[Mapping[str, str | None]] = (),
    reference_videos: Sequence[str] = (),
    reference_audios: Sequence[str] = (),
    resolution: str = "2K",
    duration: int = 5,
    ratio: str | None = None,
    callback_url: str | None = None,
) -> MiniMaxH3V2Request:
    """Build the canonical body using the same defaults as MiniMax CLI."""

    if len(images) > 1 and any(not image.get("role") for image in images):
        raise MiniMaxH3V2InputError("Each image must specify a role when multiple images are provided.")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image in images:
        item: dict[str, Any] = {"type": "image_url", "image_url": {"url": image.get("url")}}
        item["role"] = image.get("role") or "first_frame"
        content.append(item)
    content.extend(
        {"type": "video_url", "video_url": {"url": url}, "role": "reference_video"}
        for url in reference_videos
    )
    content.extend(
        {"type": "audio_url", "audio_url": {"url": url}, "role": "reference_audio"}
        for url in reference_audios
    )
    has_frame = any(item.get("type") == "image_url" and item.get("role") in {"first_frame", "last_frame"} for item in content)
    has_ref = any(item.get("type") != "text" and str(item.get("role", "")).startswith("reference_") for item in content)
    selected_ratio = "adaptive" if has_frame else ratio or ("adaptive" if has_ref else "16:9")
    return MiniMaxH3V2Request(
        model=VIDEO_V2_MODEL,
        content=tuple(content),
        resolution=resolution,
        duration=duration,
        ratio=selected_ratio,
        callback_url=callback_url,
    )


build_minimax_h3_v2_request = build_video_v2_request
validate_h3_v2_request = validate_video_v2_request

# Compatibility names mirror the upstream TypeScript source and make the
# server-side port straightforward to consume from existing provider code.
VideoV2InputError = MiniMaxH3V2InputError
VideoV2Request = MiniMaxH3V2Request
VideoV2ContentItem = MiniMaxH3V2Content
MiniMaxH3V2Response = MiniMaxH3V2SubmitResponse
MiniMaxH3V2Output = MiniMaxH3V2TaskOutput
MiniMaxH3V2Status = MiniMaxH3V2TaskStatus
MiniMaxH3V2TaskOutputLocator = MiniMaxH3V2OutputLocator
MiniMaxH3V2TerminalOutput = MiniMaxH3V2TaskOutput


class MiniMaxH3V2Validator:
    """Stateless facade useful at API/worker boundaries."""

    @staticmethod
    def validate(request: MiniMaxH3V2Request | Mapping[str, Any]) -> None:
        validate_video_v2_request(request)

    @staticmethod
    def build(**kwargs: Any) -> MiniMaxH3V2Request:
        return build_video_v2_request(**kwargs)


class MiniMaxH3V2Client:
    """Small async transport; durable worker code owns polling/retries."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not base_url or len(base_url) > 16 * 1024 or any(char in base_url for char in "\r\n\x00"):
            raise ValueError("MiniMax base URL is invalid")
        try:
            parsed_base_url = urlsplit(base_url)
        except ValueError as exc:
            raise ValueError("MiniMax base URL is invalid") from exc
        if parsed_base_url.username is not None or parsed_base_url.password is not None or not parsed_base_url.hostname:
            raise ValueError("MiniMax base URL userinfo/host is invalid")
        if (
            not api_key
            or len(api_key) > 16 * 1024
            or any(char in api_key for char in "\r\n\x00")
        ):
            raise ValueError("MiniMax API key is required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = client
        self.timeout = timeout

    async def _request(self, method: str, path: str, *, json_body: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        client = self._client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            follow_redirects=False,
            trust_env=False,
        )
        try:
            try:
                response = await client.request(
                    method,
                    path if self._client is None else f"{self.base_url}{path}",
                    json=json_body,
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    follow_redirects=False,
                )
            except (httpx.HTTPError, OSError, TimeoutError) as exc:
                # Keep transient DNS/connection/timeouts distinguishable from
                # malformed terminal payloads.  The worker can back off a
                # query without treating it as provider failure or issuing a
                # second paid POST.
                raise MiniMaxH3V2TransportError("MiniMax H3 V2 transport failed", retryable=True) from exc
            if response.is_redirect or response.history or 300 <= response.status_code < 400:
                raise MiniMaxH3V2TransportError("MiniMax H3 V2 redirect is not permitted", status_code=response.status_code)
            if len(response.content) > 8 * 1024 * 1024:
                raise MiniMaxH3V2TransportError("MiniMax H3 V2 response is too large", status_code=response.status_code)
            # Error payloads are intentionally not decoded: provider error
            # bodies can echo request URLs, bearer material, or account data,
            # and a non-JSON 5xx/429 must still be classified retryable for a
            # query reconcile.  The typed status code is sufficient for the
            # worker's bounded backoff policy.
            if response.status_code >= 400:
                raise MiniMaxH3V2TransportError(
                    "MiniMax H3 V2 request failed",
                    status_code=response.status_code,
                    retryable=response.status_code in {408, 425, 429} or response.status_code >= 500,
                )
            try:
                data = response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                raise MiniMaxH3V2TransportError("MiniMax H3 V2 response is not JSON", status_code=response.status_code) from exc
            if not isinstance(data, Mapping):
                raise MiniMaxH3V2TransportError("MiniMax H3 V2 response must be an object", status_code=response.status_code)
            return data
        finally:
            if self._client is None:
                await client.aclose()

    async def submit(self, request: MiniMaxH3V2Request | Mapping[str, Any]) -> MiniMaxH3V2SubmitResponse:
        typed = request if isinstance(request, MiniMaxH3V2Request) else MiniMaxH3V2Request.model_validate(request)
        data = await self._request("POST", VIDEO_V2_GENERATION_PATH, json_body=typed.model_dump(mode="json", exclude_none=True))
        task_id = data.get("task_id")
        if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
            raise MiniMaxH3V2TransportError("MiniMax H3 V2 response has no valid task_id")
        return MiniMaxH3V2SubmitResponse(task_id=task_id)

    async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:
        if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
            raise ValueError("MiniMax task ID is invalid")
        path = f"{VIDEO_V2_QUERY_PATH}/{quote(task_id, safe='')}"
        data = await self._request("GET", path)
        raw_task = data.get("task") if isinstance(data.get("task"), Mapping) else data
        try:
            task = MiniMaxH3V2Task.from_provider_wire(raw_task)
        except MiniMaxH3V2TransportError:
            raise
        except Exception as exc:
            raise MiniMaxH3V2TransportError("MiniMax H3 V2 response has an invalid task") from exc
        return MiniMaxH3V2QueryResponse(task=task)

    submit_video_generation = submit
    query_video_generation = query

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def __aenter__(self) -> "MiniMaxH3V2Client":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()


# Capability projection consumed by h3.py/API workers without importing the
# local Comfy validator.  The domain worker owns the Pydantic capability model.
MINIMAX_H3_V2_CAPABILITIES: dict[str, Any] = {
    "runtime_kind": "minimax_api_v2",
    "duration": {"min_seconds": 4, "max_seconds": 15, "step_seconds": 1, "integer_only": True},
    "resolutions": ("2K",),
    "aspect_ratios": VIDEO_V2_RATIOS,
    "reference_limits": {"first_frame": 1, "last_frame": 1, "reference_images": 9, "reference_videos": 3, "reference_audio": 3},
    "frames_exclusive_with_references": True,
    "audio_requires_visual_reference": True,
    "adaptive_ratio_requires_visual_reference": True,
    "max_prompt_chars": 7000,
    "max_request_bytes": VIDEO_V2_MAX_REQUEST_BODY_BYTES,
}


def minimax_h3_v2_capabilities() -> dict[str, Any]:
    """Return a detached server-owned capability snapshot."""

    return json.loads(json.dumps(MINIMAX_H3_V2_CAPABILITIES))


get_minimax_h3_v2_capabilities = minimax_h3_v2_capabilities


__all__ = [
    "MINIMAX_H3_V2_CAPABILITIES",
    "MINIMAX_H3_V2_IN_FLIGHT_STATUSES",
    "MINIMAX_H3_V2_MODEL_ID",
    "MINIMAX_H3_V2_PROVIDER_ID",
    "MINIMAX_H3_V2_TERMINAL_STATUSES",
    "MINIMAX_H3_V2_WIRE_MODEL",
    "VIDEO_V2_GENERATION_PATH",
    "VIDEO_V2_IMAGE_ROLES",
    "VIDEO_V2_MAX_REQUEST_BODY_BYTES",
    "VIDEO_V2_MEDIA_SIZE_LIMITS",
    "VIDEO_V2_MODEL",
    "VIDEO_V2_QUERY_PATH",
    "VIDEO_V2_RATIOS",
    "MiniMaxH3V2Client",
    "MiniMaxH3V2Content",
    "MiniMaxH3V2InputError",
    "MiniMaxH3V2OutputLocator",
    "MiniMaxH3V2Output",
    "MiniMaxH3V2QueryResponse",
    "MiniMaxH3V2Response",
    "MiniMaxH3V2Request",
    "MiniMaxH3V2SubmitResponse",
    "MiniMaxH3V2Task",
    "MiniMaxH3V2TaskOutput",
    "MiniMaxH3V2TaskOutputLocator",
    "MiniMaxH3V2TaskStatus",
    "MiniMaxH3V2TerminalOutput",
    "MiniMaxH3V2Status",
    "MiniMaxH3V2TransportError",
    "MiniMaxH3V2URL",
    "MiniMaxH3V2Validator",
    "VideoV2ContentItem",
    "VideoV2InputError",
    "VideoV2Request",
    "build_minimax_h3_v2_request",
    "build_video_v2_request",
    "data_uri_decoded_size",
    "get_minimax_h3_v2_capabilities",
    "minimax_h3_v2_capabilities",
    "normalize_minimax_h3_v2_status",
    "validate_h3_v2_request",
    "validate_minimax_h3_v2_request",
    "validate_video_v2_request",
]
