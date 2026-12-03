"""Project-scoped MOSS image-caption jobs and saved-sidecar export.

This module never resolves provider credentials or starts a runtime itself.
Its OpenAI-compatible adapter only uses an injected server-owned client and,
in the worker, the shared local runtime manager. Image-capable model profiles
are server-owned evidence records; the API uses a metadata-only adapter while
the worker owns execution.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import re
import secrets
import time
import unicodedata
import warnings
import zipfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from inspect import isawaitable
from pathlib import Path, PurePath
from typing import Any, Literal, Protocol
from types import MappingProxyType
from urllib.parse import urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
try:
    from packages.openai_compatible import OpenAICompatibleClient, TransportCancelled
except ImportError:  # installed worker package layout
    from openai_compatible import OpenAICompatibleClient, TransportCancelled  # type: ignore[no-redef]

from .domain import AssetState, ScopeContext, ScopeViolation
from .local_llm_profiles import DARK_SCARLETT_PROFILE
from .storage import StorageError

MOSS_CAPTION_SCHEMA = "generation-studio.moss-image-caption"
MOSS_CAPTION_SCHEMA_VERSION = 1
MOSS_CAPTION_PROMPT_REVISION = "moss-caption-v1"
MOSS_CAPTION_MAX_SOURCES = 200
MOSS_CAPTION_MAX_ATTEMPTS = 3
MOSS_CAPTION_MAX_IMAGE_BYTES = 128 * 1024 * 1024
MOSS_CAPTION_MAX_DATA_URL_PAYLOAD_BYTES = 5 * 1024 * 1024
MOSS_CAPTION_MAX_TEXT_CHARS = 20_000
MOSS_CAPTION_MAX_IMAGE_DIMENSION = 8_192
MOSS_CAPTION_MAX_IMAGE_PIXELS = 16_777_216
MOSS_CAPTION_SEPARATOR = "---===---"
MOSS_CAPTION_PROFILE_UNAVAILABLE = "no_verified_image_caption_profile"
MOSS_CAPTION_RUNTIME_PROFILE_ID = DARK_SCARLETT_PROFILE.id
MOSS_CAPTION_LOOPBACK_BASE_URL = "http://127.0.0.1:8091/v1"


def _profile_sha256(value: str | None, artifact_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RuntimeError(f"local caption profile has no valid {artifact_name} SHA-256")
    return value


MOSS_CAPTION_ARTIFACT_SHA256 = _profile_sha256(DARK_SCARLETT_PROFILE.model_sha256, "model")
MOSS_CAPTION_PROJECTOR_SHA256 = _profile_sha256(DARK_SCARLETT_PROFILE.mmproj_sha256, "projector")
MOSS_CAPTION_MODEL_REVISION = (
    f"gguf-sha256-{MOSS_CAPTION_ARTIFACT_SHA256}"
    f"-mmproj-sha256-{MOSS_CAPTION_PROJECTOR_SHA256}"
)
MOSS_CAPTION_LICENSE_EVIDENCE = DARK_SCARLETT_PROFILE.license
MOSS_CAPTION_SMOKE_TEST_EVIDENCE = "caption-vlm-acceptance-20261021"

# Prompt versions are immutable after publication. New wording must add a new
# revision while retaining the old string so queued jobs survive deployments.
MOSS_CAPTION_PROMPT_V1 = """Describe the visible image for an image-training dataset. Return one JSON object only, with exactly these three string keys: long, medium, short. The long caption should be detailed, the medium caption concise, and the short caption a compact tag-like description. Be factual; do not infer hidden context. Transcribe readable text accurately, including Japanese, and preserve meaningful line breaks inside the caption value. Mention visible borders, frames, watermarks, or logos only when actually present. Do not return bounding boxes, coordinates, region maps, or layout JSON."""
MOSS_CAPTION_PROMPT = MOSS_CAPTION_PROMPT_V1
MOSS_CAPTION_PROMPTS: Mapping[str, str] = MappingProxyType(
    {MOSS_CAPTION_PROMPT_REVISION: MOSS_CAPTION_PROMPT_V1}
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ASSET_ID = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
_OUTPUT_VERSION_ID = re.compile(r"^outv_[A-Za-z0-9_-]{8,160}$")
_PROFILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$")
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,511}$")
_IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_SAFE_ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_CAPTION_MARKER_LINE = re.compile(r"^\s*---===---(?:\s|$)", re.MULTILINE)
_MIME_EXTENSION = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
_LOGGER = logging.getLogger(__name__)


def _lease_token(worker_id: str) -> str:
    token = secrets.token_urlsafe(24)
    # A 64-character ID would exceed the existing 96-character column.
    if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", worker_id) and len(worker_id) + 1 + len(token) <= 96:
        return f"{worker_id}.{token}"
    return token


def _job_status(statuses: Sequence[str], cancel_requested: bool) -> str:
    if cancel_requested:
        return "cancel_requested" if "running" in statuses else "cancelled"
    if "running" in statuses:
        return "running"
    if "queued" in statuses:
        return "queued"
    if "failed" in statuses:
        return "partial_failed" if "succeeded" in statuses else "failed"
    if "cancelled" in statuses:
        return "cancelled"
    return "succeeded"


class MossCaptionError(Exception):
    """Safe, transportable error with no provider or storage details."""

    def __init__(self, code: str, status_code: int = 409):
        if not _SAFE_ERROR_CODE.fullmatch(code):
            code = "moss_caption_error"
        self.code = code
        self.status_code = status_code
        super().__init__(code)


class MossCaptionSourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version"]
    source_id: str = Field(min_length=12, max_length=176)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def source_id_matches_kind(self) -> "MossCaptionSourceRequest":
        pattern = _ASSET_ID if self.source_type == "asset" else _OUTPUT_VERSION_ID
        if not pattern.fullmatch(self.source_id):
            raise ValueError("source id does not match source type")
        return self


class MossCaptionCreateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(min_length=1, max_length=160, pattern=_PROFILE_ID.pattern)
    idempotency_key: str = Field(min_length=8, max_length=256, pattern=_IDEMPOTENCY_KEY.pattern)
    sources: tuple[MossCaptionSourceRequest, ...] = Field(min_length=1, max_length=MOSS_CAPTION_MAX_SOURCES)

    @model_validator(mode="after")
    def no_duplicate_sources(self) -> "MossCaptionCreateInput":
        refs = [(row.source_type, row.source_id) for row in self.sources]
        if len(set(refs)) != len(refs):
            raise ValueError("duplicate source reference")
        return self


class MossCaptionTriplet(BaseModel):
    """Validated model result. Internal newlines are intentionally preserved."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)

    long: str = Field(min_length=1, max_length=MOSS_CAPTION_MAX_TEXT_CHARS)
    medium: str = Field(min_length=1, max_length=MOSS_CAPTION_MAX_TEXT_CHARS)
    short: str = Field(min_length=1, max_length=MOSS_CAPTION_MAX_TEXT_CHARS)

    @field_validator("long", "medium", "short")
    @classmethod
    def clean_caption(cls, value: str) -> str:
        normalized = value.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized or "\x00" in normalized or any(ord(ch) < 0x20 and ch not in "\n\t" for ch in normalized):
            raise ValueError("caption must be non-empty safe text")
        if _CAPTION_MARKER_LINE.search(normalized):
            raise ValueError("caption cannot contain an sd-scripts section marker")
        return normalized


class MossCaptionProfile(BaseModel):
    """Server-owned, fully evidenced image-caption runtime profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str = Field(min_length=1, max_length=160, pattern=_PROFILE_ID.pattern)
    label: str = Field(min_length=1, max_length=120)
    model_id: str = Field(min_length=1, max_length=512)
    model_revision: str = Field(min_length=1, max_length=256)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    projector_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_id: str = Field(min_length=1, max_length=160)
    license_evidence: str = Field(min_length=1, max_length=256)
    smoke_test_evidence: str = Field(min_length=1, max_length=256)
    image_input: Literal[True]

    @field_validator("label")
    @classmethod
    def label_is_safe(cls, value: str) -> str:
        value = value.strip()
        if not value or any(char in value for char in "\\/\x00") or "://" in value:
            raise ValueError("profile label must be a safe display name")
        return value

    @field_validator("model_id")
    @classmethod
    def model_id_is_server_identifier(cls, value: str) -> str:
        value = value.strip()
        if not _MODEL_ID.fullmatch(value) or "://" in value:
            raise ValueError("model id must be a server-owned provider identifier")
        return value

    @field_validator("model_revision", "runtime_id", "license_evidence", "smoke_test_evidence")
    @classmethod
    def evidence_is_not_path_or_secret(cls, value: str) -> str:
        value = value.strip()
        if not value or any(char in value for char in "\\/\x00") or "://" in value:
            raise ValueError("profile values must be opaque server-owned identifiers")
        return value


class MossCaptionProfileRegistry:
    """Closed allowlist; browser-supplied profile names never create profiles."""

    def __init__(self, profiles: Sequence[MossCaptionProfile] = ()) -> None:
        self._profiles = {item.profile_id: item for item in profiles}
        if len(self._profiles) != len(tuple(profiles)):
            raise ValueError("duplicate MOSS caption profile id")

    def get(self, profile_id: str) -> MossCaptionProfile | None:
        return self._profiles.get(profile_id)

    def public_capabilities(self) -> list[dict[str, str]]:
        return [
            {"profile_id": profile.profile_id, "label": profile.label, "model_revision": profile.model_revision}
            for profile in sorted(self._profiles.values(), key=lambda row: row.profile_id)
        ]

    @property
    def enabled(self) -> bool:
        return bool(self._profiles)

    @property
    def profiles(self) -> tuple[MossCaptionProfile, ...]:
        return tuple(sorted(self._profiles.values(), key=lambda row: row.profile_id))


MOSS_CAPTION_PROFILE = MossCaptionProfile(
    profile_id=MOSS_CAPTION_RUNTIME_PROFILE_ID,
    label="Dark Scarlett 27B v2.0 image caption",
    model_id=MOSS_CAPTION_RUNTIME_PROFILE_ID,
    model_revision=MOSS_CAPTION_MODEL_REVISION,
    artifact_sha256=MOSS_CAPTION_ARTIFACT_SHA256,
    projector_sha256=MOSS_CAPTION_PROJECTOR_SHA256,
    runtime_id=MOSS_CAPTION_RUNTIME_PROFILE_ID,
    license_evidence=MOSS_CAPTION_LICENSE_EVIDENCE,
    smoke_test_evidence=MOSS_CAPTION_SMOKE_TEST_EVIDENCE,
    image_input=True,
)

# The registry is a server-owned allowlist. ``unknown`` is intentional:
# local metadata did not establish a source/license record for this exact
# artifact, and that fact must remain visible in the profile evidence.
MOSS_CAPTION_PROFILE_REGISTRY = MossCaptionProfileRegistry((MOSS_CAPTION_PROFILE,))


class MossCaptionItemSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: str
    source_type: Literal["asset", "output_version"]
    source_id: str
    asset_id: str
    output_version_id: str | None = None
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: str
    filename_stem: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    result: MossCaptionTriplet | None = None
    error_code: str | None = None
    attempt: int = Field(default=0, ge=0)
    created_at: datetime
    updated_at: datetime


class MossCaptionJobSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    workspace_id: str
    project_id: str
    principal_id: str
    status: Literal["queued", "running", "succeeded", "partial_failed", "failed", "cancel_requested", "cancelled"]
    profile_id: str
    model_id: str
    model_revision: str
    prompt_revision: str
    request_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    idempotency_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    cancel_requested: bool = False
    items: tuple[MossCaptionItemSnapshot, ...]
    created_at: datetime
    updated_at: datetime

    @property
    def counts(self) -> dict[str, int]:
        return {
            "total": len(self.items),
            "queued": sum(item.status == "queued" for item in self.items),
            "running": sum(item.status == "running" for item in self.items),
            "succeeded": sum(item.status == "succeeded" for item in self.items),
            "failed": sum(item.status == "failed" for item in self.items),
            "cancelled": sum(item.status == "cancelled" for item in self.items),
        }


class MossCaptionSourcePin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version"]
    source_id: str
    asset_id: str
    output_version_id: str | None
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: str
    filename_stem: str


class MossCaptionCapability(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    profiles: list[dict[str, str]]
    reason: str | None
    prompt_revision: str
    max_sources: int


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse_moss_caption_response(response: str | Mapping[str, Any]) -> MossCaptionTriplet:
    """Parse exactly the long/medium/short JSON contract, with optional think/fence wrappers."""

    if isinstance(response, Mapping):
        parsed: Any = dict(response)
    elif isinstance(response, str):
        text = response.strip()
        if not text or len(text) > MOSS_CAPTION_MAX_TEXT_CHARS * 4:
            raise MossCaptionError("invalid_caption_response", 422)
        text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        if "<think" in text.lower() or "</think" in text.lower():
            raise MossCaptionError("invalid_caption_response", 422)
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline < 0 or not text.endswith("```"):
                raise MossCaptionError("invalid_caption_response", 422)
            language = text[3:first_newline].strip().lower()
            if language not in {"", "json"}:
                raise MossCaptionError("invalid_caption_response", 422)
            text = text[first_newline + 1 : -3].strip()
        elif "```" in text:
            raise MossCaptionError("invalid_caption_response", 422)
        try:
            parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
        except (ValueError, json.JSONDecodeError) as exc:
            raise MossCaptionError("invalid_caption_response", 422) from exc
    else:
        raise MossCaptionError("invalid_caption_response", 422)

    if not isinstance(parsed, dict) or set(parsed) != {"long", "medium", "short"}:
        raise MossCaptionError("invalid_caption_response", 422)
    try:
        return MossCaptionTriplet.model_validate(parsed)
    except ValidationError as exc:
        raise MossCaptionError("invalid_caption_response", 422) from exc


def _safe_filename_stem(value: str, fallback: str) -> str:
    """Return a path-free, cross-platform stem suitable for a flat ZIP entry."""

    if not isinstance(value, str) or not value or any(ch in value for ch in "\\/\x00") or "://" in value:
        value = fallback
    leaf = PurePath(value).name
    stem = PurePath(leaf).stem if PurePath(leaf).suffix else leaf
    normalized = unicodedata.normalize("NFKC", stem)
    normalized = "".join(ch if ch.isalnum() or ch in " ._-" else "_" for ch in normalized)
    normalized = re.sub(r"\s+", "_", normalized).strip(" ._")[:120]
    if not normalized or normalized in {".", ".."}:
        normalized = fallback
    if normalized.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        normalized = f"image_{normalized}"
    return normalized[:120]


def _sd_scripts_content(captions: MossCaptionTriplet) -> bytes:
    values = (captions.long, captions.medium, captions.short)
    if any(_CAPTION_MARKER_LINE.search(value) for value in values):
        raise MossCaptionError("caption_contains_separator", 409)
    content = (
        f"{MOSS_CAPTION_SEPARATOR} # long\n{captions.long}\n"
        f"{MOSS_CAPTION_SEPARATOR} # medium\n{captions.medium}\n"
        f"{MOSS_CAPTION_SEPARATOR} # short\n{captions.short}\n"
    )
    return content.encode("utf-8")


def _json_sidecar(item: MossCaptionItemSnapshot, job: MossCaptionJobSnapshot) -> bytes:
    if item.result is None or item.status != "succeeded":
        raise MossCaptionError("caption_result_not_saved", 409)
    payload = {
        "schema": MOSS_CAPTION_SCHEMA,
        "schemaVersion": MOSS_CAPTION_SCHEMA_VERSION,
        "source": {"sha256": item.checksum},
        "model": {"profileId": job.profile_id, "modelRevision": job.model_revision},
        "promptRevision": job.prompt_revision,
        "captions": item.result.model_dump(mode="json"),
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def export_moss_caption_sidecars(
    job: MossCaptionJobSnapshot,
    *,
    output_format: Literal["sd_scripts", "json"],
    item_ids: Sequence[str] | None = None,
) -> tuple[str, bytes]:
    """Build a ZIP only from successful saved rows; this function has no provider dependency."""

    selected = [item for item in job.items if item.status == "succeeded" and item.result is not None]
    if any(
        _CAPTION_MARKER_LINE.search(value)
        for item in selected
        for value in (item.result.long, item.result.medium, item.result.short)
    ):
        raise MossCaptionError("caption_contains_separator", 409)
    if item_ids is not None:
        wanted = set(item_ids)
        if len(wanted) != len(item_ids):
            raise MossCaptionError("duplicate_export_item", 422)
        available = {item.item_id for item in selected}
        if wanted - available:
            raise MossCaptionError("export_item_not_succeeded", 422)
        selected = [item for item in selected if item.item_id in wanted]
    if not selected:
        raise MossCaptionError("no_saved_caption_results", 409)

    suffix = ".txt" if output_format == "sd_scripts" else ".json"
    stems: dict[str, list[MossCaptionItemSnapshot]] = {}
    for item in selected:
        stem = _safe_filename_stem(item.filename_stem, _safe_filename_stem(item.asset_id, "image"))
        stems.setdefault(stem.casefold(), []).append(item)

    files: list[tuple[str, bytes]] = []
    used: set[str] = set()
    for collision in stems.values():
        for item in collision:
            stem = _safe_filename_stem(item.filename_stem, _safe_filename_stem(item.asset_id, "image"))
            if len(collision) > 1:
                stem = f"{stem}--{item.checksum[:8]}"
            name = f"{stem}{suffix}"
            if name.casefold() in used:
                item_suffix = hashlib.sha256(item.item_id.encode("utf-8")).hexdigest()[:8]
                stem = f"{stem[:110].rstrip(' ._-')}--{item_suffix}"
                name = f"{stem}{suffix}"
            if name.casefold() in used:
                raise MossCaptionError("export_name_collision", 409)
            used.add(name.casefold())
            data = _sd_scripts_content(item.result) if output_format == "sd_scripts" else _json_sidecar(item, job)
            files.append((name, data))

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files:
            archive.writestr(name, content)
    return (f"moss-caption-{job.job_id}.{output_format}.zip", buffer.getvalue())


async def _await(value: Any) -> Any:
    return await value if isawaitable(value) else value


def _project_scope(scope: ScopeContext, *, write: bool = False) -> tuple[str, str]:
    if scope.project_id is None:
        raise MossCaptionError("project_scope_required", 403)
    if write and not scope.can_write():
        raise MossCaptionError("project_write_scope_required", 403)
    return scope.workspace_id, scope.project_id


def _metadata_value(metadata: Any, name: str, default: Any = None) -> Any:
    if isinstance(metadata, Mapping):
        return metadata.get(name, default)
    return getattr(metadata, name, default)


def _source_filename_stem(metadata: Any, asset_id: str) -> str:
    label = _metadata_value(metadata, "label")
    meta = _metadata_value(metadata, "metadata", {})
    candidates = [label]
    if isinstance(meta, Mapping):
        candidates.extend((meta.get("original_filename"), meta.get("filename")))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip() and not any(ch in candidate for ch in "\\/\x00") and "://" not in candidate:
            return _safe_filename_stem(candidate, asset_id)
    return _safe_filename_stem(asset_id, "image")


async def resolve_moss_caption_source(
    scope: ScopeContext,
    source: MossCaptionSourceRequest,
    *,
    run_store: Any,
    storage: Any,
    include_bytes: bool = False,
) -> tuple[MossCaptionSourcePin, bytes | None]:
    """Resolve a scoped source and verify both the client checksum pin and CAS bytes."""

    _project_scope(scope)
    try:
        if source.source_type == "asset":
            metadata = await _await(run_store.resolve_asset_metadata(scope, source.source_id))
            asset_id, output_version_id = source.source_id, None
        else:
            resolver = getattr(run_store, "resolve_output_version_source", None)
            if not callable(resolver):
                raise MossCaptionError("output_version_resolver_unavailable", 503)
            output = await _await(resolver(scope, source.source_id))
            if not isinstance(output, Mapping) or output.get("output_version_id") != source.source_id:
                raise MossCaptionError("source_scope_or_identity_invalid", 422)
            asset_id = output.get("asset_id")
            if not isinstance(asset_id, str) or not _ASSET_ID.fullmatch(asset_id):
                raise MossCaptionError("source_scope_or_identity_invalid", 422)
            metadata = await _await(run_store.resolve_asset_metadata(scope, asset_id))
            output_version_id = source.source_id
            if output.get("checksum") != _metadata_value(metadata, "checksum"):
                raise MossCaptionError("source_checksum_changed", 409)

        workspace_id = _metadata_value(metadata, "workspace_id")
        project_id = _metadata_value(metadata, "project_id")
        checksum = _metadata_value(metadata, "checksum")
        mime_type = str(_metadata_value(metadata, "mime_type", "")).lower()
        asset_state = _metadata_value(metadata, "state")
        if getattr(asset_state, "value", asset_state) != AssetState.READY.value:
            raise MossCaptionError("source_not_ready", 422)
        if (
            workspace_id != scope.workspace_id
            or project_id != scope.project_id
            or _metadata_value(metadata, "asset_id") != asset_id
            or checksum != source.checksum
            or not isinstance(checksum, str)
            or not _HEX64.fullmatch(checksum)
            or mime_type not in _MIME_EXTENSION
        ):
            raise MossCaptionError("source_scope_checksum_or_media_invalid", 422)

        storage_key = _metadata_value(metadata, "storage_key")
        verify = getattr(storage, "verify", None)
        opener = getattr(storage, "open", None)
        if not isinstance(storage_key, str) or not callable(verify) or not callable(opener):
            raise MossCaptionError("source_cas_unavailable", 503)
        byte_size = _metadata_value(metadata, "byte_size")
        if isinstance(byte_size, bool) or not isinstance(byte_size, int) or byte_size < 1:
            raise MossCaptionError("source_byte_size_invalid", 422)
        if byte_size > MOSS_CAPTION_MAX_IMAGE_BYTES:
            raise MossCaptionError("source_image_too_large", 413)
        if not await asyncio.to_thread(verify, storage_key, checksum):
            raise MossCaptionError("source_cas_checksum_mismatch", 409)

        image_bytes: bytes | None = None
        if include_bytes:
            try:
                with opener(storage_key) as handle:
                    image_bytes = await asyncio.to_thread(handle.read, MOSS_CAPTION_MAX_IMAGE_BYTES + 1)
            except (OSError, StorageError) as exc:
                raise MossCaptionError("source_cas_unavailable", 409) from exc
            if len(image_bytes) > MOSS_CAPTION_MAX_IMAGE_BYTES:
                raise MossCaptionError("source_image_too_large", 413)
            if len(image_bytes) != byte_size or hashlib.sha256(image_bytes).hexdigest() != checksum:
                raise MossCaptionError("source_cas_checksum_mismatch", 409)

        pin = MossCaptionSourcePin(
            source_type=source.source_type,
            source_id=source.source_id,
            asset_id=asset_id,
            output_version_id=output_version_id,
            checksum=checksum,
            mime_type=mime_type,
            filename_stem=_source_filename_stem(metadata, asset_id),
        )
        return pin, image_bytes
    except MossCaptionError:
        raise
    except ScopeViolation as exc:
        raise MossCaptionError("source_outside_project_scope", 404) from exc
    except (OSError, StorageError, ValueError, TypeError) as exc:
        raise MossCaptionError("source_could_not_be_verified", 422) from exc


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_job_id() -> str:
    return f"mcap_{secrets.token_urlsafe(18)}"


def _new_item_id() -> str:
    return f"mcit_{secrets.token_urlsafe(16)}"


def _request_digest(payload: MossCaptionCreateInput, profile: MossCaptionProfile) -> str:
    canonical = {
        "profile_id": profile.profile_id,
        "model_id": profile.model_id,
        "model_revision": profile.model_revision,
        "prompt_revision": MOSS_CAPTION_PROMPT_REVISION,
        "sources": [
            {"source_type": row.source_type, "source_id": row.source_id, "checksum": row.checksum}
            for row in payload.sources
        ],
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _idempotency_digest(key: str) -> str:
    """Persist only a one-way digest; idempotency text may be user-provided."""

    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class MossCaptionStore(Protocol):
    async def find_by_idempotency(self, scope: ScopeContext, key: str) -> MossCaptionJobSnapshot | None: ...
    async def create_job(self, scope: ScopeContext, job: MossCaptionJobSnapshot) -> MossCaptionJobSnapshot: ...
    async def get_job(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot: ...
    async def list_jobs(self, scope: ScopeContext, limit: int) -> list[MossCaptionJobSnapshot]: ...
    async def request_cancel(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot: ...
    async def resume(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot: ...
    async def claim_next(self, scope: ScopeContext, worker_id: str) -> dict[str, Any] | None: ...
    async def release_stale_leases(self, scope: ScopeContext, worker_id: str) -> int: ...
    async def renew_lease(self, scope: ScopeContext, job_id: str, item_id: str, lease_token: str) -> bool: ...
    async def complete_item(self, scope: ScopeContext, job_id: str, item_id: str, lease_token: str, result: MossCaptionTriplet) -> MossCaptionJobSnapshot: ...
    async def fail_item(self, scope: ScopeContext, job_id: str, item_id: str, lease_token: str, error_code: str) -> MossCaptionJobSnapshot: ...


class MossCaptionProvider(Protocol):
    async def caption(self, image_bytes: bytes, mime_type: str, *, prompt: str, model_revision: str) -> str | Mapping[str, Any]: ...


class MossCaptionMetadataProvider:
    """API-only provider marker which can queue work but never executes it.

    The API must be able to advertise a statically configured profile and
    accept a durable job without constructing a runtime manager.  A queued
    job is executed by the worker's runtime-backed provider; calling this
    adapter directly is therefore an explicit worker-boundary error.
    """

    async def caption(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        prompt: str,
        model_revision: str,
    ) -> str:
        del image_bytes, mime_type, prompt, model_revision
        raise MossCaptionError("caption_worker_only", 503)


class OpenAICompatibleMossCaptionProvider:
    """Injectable multimodal adapter; endpoint, model and credentials stay server-owned.

    The passed client is the repository's bounded ``OpenAICompatibleClient``.
    Its transport may be a production transport or an injected mock transport.
    This adapter does not construct a client, resolve secrets, or accept any
    endpoint/model values from request data.
    """

    response_schema = {
        "type": "object",
        "properties": {
            "long": {"type": "string"},
            "medium": {"type": "string"},
            "short": {"type": "string"},
        },
        "required": ["long", "medium", "short"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        client: OpenAICompatibleClient,
        profile: MossCaptionProfile,
        *,
        runtime_manager: Any | None = None,
        runtime_startup_timeout_seconds: float | None = None,
    ) -> None:
        if not isinstance(client, OpenAICompatibleClient):
            raise TypeError("client must be a server-owned OpenAICompatibleClient")
        if not isinstance(profile, MossCaptionProfile):
            raise TypeError("profile must be a server-owned verified caption profile")
        configured_base_url = str(getattr(getattr(client, "config", None), "base_url", "")).rstrip("/")
        try:
            configured_endpoint = urlsplit(configured_base_url)
        except ValueError:
            raise ValueError("MOSS caption client must use a loopback endpoint") from None
        if (
            configured_endpoint.scheme != "http"
            or configured_endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}
            or configured_endpoint.username
            or configured_endpoint.password
            or configured_endpoint.query
            or configured_endpoint.fragment
        ):
            raise ValueError("MOSS caption client must use a loopback endpoint")
        if runtime_manager is not None:
            if configured_base_url != MOSS_CAPTION_LOOPBACK_BASE_URL:
                raise ValueError("MOSS caption runtime client must use the fixed loopback endpoint")
        self._client = client
        self._profile = profile
        self._runtime_manager = runtime_manager
        self._runtime_startup_timeout_seconds = runtime_startup_timeout_seconds

    @staticmethod
    def _prepare_image(image_bytes: bytes, mime_type: str) -> tuple[str, bytes]:
        if not isinstance(image_bytes, bytes) or not image_bytes or len(image_bytes) > MOSS_CAPTION_MAX_IMAGE_BYTES:
            raise MossCaptionError("source_image_invalid", 422)
        if mime_type not in _MIME_EXTENSION:
            raise MossCaptionError("source_image_invalid", 422)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(image_bytes)) as source:
                    width, height = source.size
                    if (
                        width < 1
                        or height < 1
                        or width > MOSS_CAPTION_MAX_IMAGE_DIMENSION
                        or height > MOSS_CAPTION_MAX_IMAGE_DIMENSION
                        or width * height > MOSS_CAPTION_MAX_IMAGE_PIXELS
                    ):
                        raise MossCaptionError("source_image_too_large", 413)
                    image = ImageOps.exif_transpose(source)
                    image.load()
                    if image.width < 1 or image.height < 1:
                        raise MossCaptionError("source_image_invalid", 422)
                    image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                    has_alpha = image.mode in {"RGBA", "LA"} or (
                        image.mode == "P" and "transparency" in image.info
                    )
                    output = io.BytesIO()
                    if has_alpha:
                        image.convert("RGBA").save(output, format="PNG", optimize=True)
                        output_mime = "image/png"
                    else:
                        image.convert("RGB").save(output, format="JPEG", quality=88, optimize=True)
                        output_mime = "image/jpeg"
                    encoded = output.getvalue()
        except MossCaptionError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning, OSError, ValueError, UnidentifiedImageError) as exc:
            raise MossCaptionError("source_image_invalid", 422) from exc
        if len(encoded) > MOSS_CAPTION_MAX_DATA_URL_PAYLOAD_BYTES:
            raise MossCaptionError("source_image_encoding_too_large", 413)
        return output_mime, encoded

    async def caption(
        self,
        image_bytes: bytes,
        mime_type: str,
        *,
        prompt: str,
        model_revision: str,
    ) -> str:
        if model_revision != self._profile.model_revision:
            raise MossCaptionError("caption_profile_revision_mismatch", 409)
        output_mime, encoded = self._prepare_image(image_bytes, mime_type)
        data_url = f"data:{output_mime};base64,{base64.b64encode(encoded).decode('ascii')}"
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Write the long, medium, and short captions for this image."},
                    {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                ],
            },
        ]
        lease_acquired = False
        try:
            if self._runtime_manager is not None:
                ensure_ready = getattr(self._runtime_manager, "ensure_ready", None)
                if not callable(ensure_ready):
                    _LOGGER.warning("caption runtime startup profile=%s error=MissingEnsureReady", self._profile.runtime_id)
                    raise MossCaptionError("caption_runtime_unavailable", 503)
                try:
                    started = time.monotonic()
                    endpoint = ensure_ready(self._profile.runtime_id)
                    if isawaitable(endpoint):
                        timeout = self._runtime_startup_timeout_seconds
                        if timeout is None:
                            try:
                                config = self._runtime_manager.profile_config(self._profile.runtime_id)
                                timeout = float(config.startup_timeout_seconds) + 600
                            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                                timeout = 900
                        endpoint = await asyncio.wait_for(endpoint, timeout=timeout)
                except asyncio.CancelledError:
                    raise
                except TimeoutError as exc:
                    _LOGGER.warning("caption runtime startup profile=%s error=%s elapsed=%.3fs", self._profile.runtime_id, type(exc).__name__, time.monotonic() - started)
                    raise MossCaptionError("caption_runtime_timeout", 504) from None
                except MossCaptionError:
                    raise
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    # Runtime startup details can include host paths and
                    # process output. Persist the stable safe capability code
                    # instead of letting the queue collapse this into the
                    # unrelated generic provider_failed state.
                    _LOGGER.warning("caption runtime startup profile=%s error=%s elapsed=%.3fs", self._profile.runtime_id, type(exc).__name__, time.monotonic() - started)
                    raise MossCaptionError("caption_runtime_unavailable", 503) from None
                lease_acquired = True
                if endpoint is not None and str(endpoint).rstrip("/") != MOSS_CAPTION_LOOPBACK_BASE_URL:
                    _LOGGER.warning("caption runtime startup profile=%s error=InvalidEndpoint", self._profile.runtime_id)
                    raise MossCaptionError("caption_runtime_endpoint_invalid", 503)

            try:
                result = await self._client.chat_completions(
                    messages=messages,
                    model=self._profile.model_id,
                    response_schema=self.response_schema,
                    schema_name="moss_caption_triplet_v1",
                    extra_body={"temperature": 0},
                )
            except TransportCancelled:
                # The shared transport uses a typed cancellation exception;
                # the queue processor treats asyncio cancellation as a lease
                # loss/cancel boundary and must not persist a provider error.
                raise asyncio.CancelledError from None
            return result.content
        finally:
            if lease_acquired:
                release = getattr(self._runtime_manager, "release", None)
                if not callable(release):
                    release = getattr(self._runtime_manager, "release_request", None)
                if callable(release):
                    try:
                        released = release()
                        if isawaitable(released):
                            await released
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        # The worker owns lifecycle bookkeeping; a release
                        # failure must not replace the caption result/error.
                        _LOGGER.warning("caption runtime release profile=%s error=%s", self._profile.runtime_id, type(exc).__name__)


def build_moss_caption_metadata_provider(runtime_config: Any | None) -> MossCaptionMetadataProvider | None:
    """Return an API-only adapter when the VLM profile is statically ready.

    This helper reads only server-owned config and filesystem acceptance
    metadata. It never creates a runtime manager, starts a process, or sends a
    request. ``LocalLLMAcceptanceStatus`` remains the authority for required
    model/projector/binary evidence as that contract evolves.
    """

    if runtime_config is None:
        return None
    for_profile = getattr(runtime_config, "for_profile", None)
    if not callable(for_profile):
        return None
    try:
        profile_config = for_profile(MOSS_CAPTION_RUNTIME_PROFILE_ID)
        from .local_llm_runtime import LocalLLMAcceptanceStatus

        acceptance = LocalLLMAcceptanceStatus.inspect(profile_config)
    except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError):
        return None
    if not bool(getattr(acceptance, "configured", False)):
        return None

    # Keep compatibility with runtime versions that expose the projector path
    # directly while the acceptance inspector remains the source of truth for
    # versions that validate it internally.
    projector_path = next(
        (
            getattr(profile_config, name, None)
            for name in ("projector_path", "mmproj_path", "projector_model_path", "mmproj_model_path")
            if getattr(profile_config, name, None) is not None
        ),
        None,
    )
    if projector_path is not None:
        try:
            if not Path(projector_path).is_file():
                return None
        except (OSError, TypeError, ValueError):
            return None
    return MossCaptionMetadataProvider()


class MossCaptionService:
    """Routes, workers and tests share this service; all provider access is injected."""

    def __init__(
        self,
        store: MossCaptionStore,
        run_store: Any,
        storage: Any,
        *,
        profiles: MossCaptionProfileRegistry = MOSS_CAPTION_PROFILE_REGISTRY,
        providers: Mapping[str, MossCaptionProvider] | None = None,
        worker_project_id: str | None = None,
    ) -> None:
        self.store = store
        self.run_store = run_store
        self.storage = storage
        self.profiles = profiles
        self.providers = dict(providers or {})
        self.worker_project_id = worker_project_id

    def capabilities(self, scope: ScopeContext | None = None) -> MossCaptionCapability:
        ready_profiles = tuple(
            profile
            for profile in self.profiles.profiles
            if callable(getattr(self.providers.get(profile.profile_id), "caption", None))
        )
        enabled = bool(ready_profiles)
        reason = None if enabled else MOSS_CAPTION_PROFILE_UNAVAILABLE
        if enabled and self.worker_project_id is None:
            enabled = False
            reason = "caption_worker_project_unconfigured"
        elif (
            enabled
            and scope is not None
            and self.worker_project_id is not None
            and scope.project_id != self.worker_project_id
        ):
            enabled = False
            reason = "caption_worker_project_unavailable"
        return MossCaptionCapability(
            enabled=enabled,
            profiles=[
                {"profile_id": profile.profile_id, "label": profile.label, "model_revision": profile.model_revision}
                for profile in (ready_profiles if enabled else ())
            ],
            reason=reason,
            prompt_revision=MOSS_CAPTION_PROMPT_REVISION,
            max_sources=MOSS_CAPTION_MAX_SOURCES,
        )

    async def create_job(self, scope: ScopeContext, payload: MossCaptionCreateInput) -> MossCaptionJobSnapshot:
        _project_scope(scope, write=True)
        capability = self.capabilities(scope)
        if not capability.enabled:
            raise MossCaptionError(capability.reason or MOSS_CAPTION_PROFILE_UNAVAILABLE, 409)
        profile = self.profiles.get(payload.profile_id)
        if profile is None or not callable(getattr(self.providers.get(payload.profile_id), "caption", None)):
            # Fail closed before source, persistence, or provider access.
            raise MossCaptionError(MOSS_CAPTION_PROFILE_UNAVAILABLE, 409)

        digest = _request_digest(payload, profile)
        key_digest = _idempotency_digest(payload.idempotency_key)
        existing = await self.store.find_by_idempotency(scope, key_digest)
        if existing is not None:
            if existing.request_digest != digest:
                raise MossCaptionError("idempotency_conflict", 409)
            return existing

        pins: list[MossCaptionSourcePin] = []
        for source in payload.sources:
            pin, _image = await resolve_moss_caption_source(
                scope,
                source,
                run_store=self.run_store,
                storage=self.storage,
            )
            pins.append(pin)
        now = _utcnow()
        job = MossCaptionJobSnapshot(
            job_id=_new_job_id(),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            principal_id=scope.principal_id,
            status="queued",
            profile_id=profile.profile_id,
            model_id=profile.model_id,
            model_revision=profile.model_revision,
            prompt_revision=MOSS_CAPTION_PROMPT_REVISION,
            request_digest=digest,
            idempotency_digest=key_digest,
            items=tuple(
                MossCaptionItemSnapshot(
                    item_id=_new_item_id(),
                    source_type=pin.source_type,
                    source_id=pin.source_id,
                    asset_id=pin.asset_id,
                    output_version_id=pin.output_version_id,
                    checksum=pin.checksum,
                    mime_type=pin.mime_type,
                    filename_stem=pin.filename_stem,
                    status="queued",
                    created_at=now,
                    updated_at=now,
                )
                for pin in pins
            ),
            created_at=now,
            updated_at=now,
        )
        return await self.store.create_job(scope, job)

    async def list_jobs(self, scope: ScopeContext, *, limit: int = 50) -> list[MossCaptionJobSnapshot]:
        _project_scope(scope)
        if isinstance(limit, bool) or limit < 1 or limit > 100:
            raise MossCaptionError("invalid_limit", 422)
        return await self.store.list_jobs(scope, limit)

    async def get_job(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        _project_scope(scope)
        return await self.store.get_job(scope, job_id)

    async def cancel_job(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        _project_scope(scope, write=True)
        return await self.store.request_cancel(scope, job_id)

    async def resume_job(self, scope: ScopeContext, job_id: str) -> MossCaptionJobSnapshot:
        _project_scope(scope, write=True)
        return await self.store.resume(scope, job_id)

    async def export_job(
        self,
        scope: ScopeContext,
        job_id: str,
        *,
        output_format: Literal["sd_scripts", "json"],
        item_ids: Sequence[str] | None = None,
    ) -> tuple[str, bytes]:
        _project_scope(scope)
        job = await self.store.get_job(scope, job_id)
        # Export reads durable results only; it never resolves a profile or provider.
        return export_moss_caption_sidecars(job, output_format=output_format, item_ids=item_ids)


class MossCaptionProcessor:
    """One-item worker adapter for the durable caption queue.

    The application worker polls ``process_next(scope, worker_id)``.  A real
    provider can only be called through an injected, server-owned profile
    registry and adapter.  The checked-in registry has no profiles.
    """

    def __init__(
        self,
        service: MossCaptionService,
        *,
        lease_heartbeat_interval_seconds: float | None = None,
    ) -> None:
        self.service = service
        self._stale_leases_released = False
        self._stale_release_lock = asyncio.Lock()
        configured_lease = getattr(service.store, "lease_seconds", 900)
        default_interval = max(1.0, min(60.0, float(configured_lease) / 3))
        self.lease_heartbeat_interval_seconds = (
            default_interval
            if lease_heartbeat_interval_seconds is None
            else float(lease_heartbeat_interval_seconds)
        )
        if self.lease_heartbeat_interval_seconds <= 0:
            raise ValueError("lease heartbeat interval must be positive")

    async def _caption_with_lease(
        self,
        provider: MossCaptionProvider,
        scope: ScopeContext,
        job_id: str,
        item_id: str,
        lease_token: str,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        model_revision: str,
    ) -> tuple[bool, str | Mapping[str, Any] | None]:
        provider_task = asyncio.create_task(
            provider.caption(
                image_bytes,
                mime_type,
                prompt=prompt,
                model_revision=model_revision,
            )
        )
        lease_lost = asyncio.Event()

        async def renew_until_done() -> None:
            while not provider_task.done():
                await asyncio.sleep(self.lease_heartbeat_interval_seconds)
                if provider_task.done():
                    return
                try:
                    renewed = await self.service.store.renew_lease(
                        scope, job_id, item_id, lease_token
                    )
                except Exception as exc:
                    _LOGGER.warning("caption lease renewal failed error=%s", type(exc).__name__)
                    renewed = False
                if not renewed:
                    lease_lost.set()
                    provider_task.cancel()
                    return

        heartbeat_task = asyncio.create_task(renew_until_done())
        try:
            try:
                return True, await provider_task
            except asyncio.CancelledError:
                if lease_lost.is_set():
                    return False, None
                raise
        finally:
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)

    async def process_next(self, scope: ScopeContext, worker_id: str) -> bool:
        async with self._stale_release_lock:
            if not self._stale_leases_released:
                self._stale_leases_released = True
                try:
                    await self.service.store.release_stale_leases(scope, worker_id)
                except Exception as exc:
                    _LOGGER.warning("caption stale lease release failed error=%s", type(exc).__name__)
        claim = await self.service.store.claim_next(scope, worker_id)
        if claim is None:
            return False
        job: MossCaptionJobSnapshot = claim["job"]
        item: MossCaptionItemSnapshot = claim["item"]
        lease_token: str = claim["lease_token"]
        profile = self.service.profiles.get(job.profile_id)
        provider = self.service.providers.get(job.profile_id)
        if profile is None or provider is None:
            await self.service.store.fail_item(scope, job.job_id, item.item_id, lease_token, "provider_unavailable")
            return True
        if profile.model_id != job.model_id or profile.model_revision != job.model_revision:
            await self.service.store.fail_item(scope, job.job_id, item.item_id, lease_token, "profile_revision_changed")
            return True
        prompt = MOSS_CAPTION_PROMPTS.get(job.prompt_revision)
        if prompt is None:
            await self.service.store.fail_item(
                scope, job.job_id, item.item_id, lease_token, "prompt_revision_unavailable"
            )
            return True
        try:
            source_request = MossCaptionSourceRequest(
                source_type=item.source_type,
                source_id=item.source_id,
                checksum=item.checksum,
            )
            _pin, image_bytes = await resolve_moss_caption_source(
                scope,
                source_request,
                run_store=self.service.run_store,
                storage=self.service.storage,
                include_bytes=True,
            )
            if image_bytes is None:
                raise MossCaptionError("source_cas_unavailable", 503)
            owns_lease, raw = await self._caption_with_lease(
                provider,
                scope,
                job.job_id,
                item.item_id,
                lease_token,
                image_bytes,
                item.mime_type,
                prompt,
                job.model_revision,
            )
            if not owns_lease or raw is None:
                return True
            captions = parse_moss_caption_response(raw)
            await self.service.store.complete_item(scope, job.job_id, item.item_id, lease_token, captions)
        except asyncio.CancelledError:
            # Leave the lease to expire; a later worker can resume safely.
            raise
        except MossCaptionError as exc:
            await self.service.store.fail_item(scope, job.job_id, item.item_id, lease_token, exc.code)
        except Exception as exc:
            # Do not persist exception text, provider payloads, URLs or secrets.
            _LOGGER.warning("caption provider failed profile=%s error=%s", job.profile_id, type(exc).__name__)
            await self.service.store.fail_item(scope, job.job_id, item.item_id, lease_token, "provider_failed")
        return True

    async def run_once(self, scope: ScopeContext, worker_id: str) -> bool:
        """Alias retained for worker composition code that names polls run_once."""

        return await self.process_next(scope, worker_id)


__all__ = [
    "MOSS_CAPTION_ARTIFACT_SHA256",
    "MOSS_CAPTION_LICENSE_EVIDENCE",
    "MOSS_CAPTION_LOOPBACK_BASE_URL",
    "MOSS_CAPTION_MAX_SOURCES",
    "MOSS_CAPTION_MODEL_REVISION",
    "MOSS_CAPTION_PROJECTOR_SHA256",
    "MOSS_CAPTION_PROFILE_REGISTRY",
    "MOSS_CAPTION_PROFILE",
    "MOSS_CAPTION_PROMPT",
    "MOSS_CAPTION_PROMPTS",
    "MOSS_CAPTION_PROMPT_REVISION",
    "MOSS_CAPTION_RUNTIME_PROFILE_ID",
    "MOSS_CAPTION_SCHEMA",
    "MOSS_CAPTION_SCHEMA_VERSION",
    "MossCaptionCapability",
    "MossCaptionCreateInput",
    "MossCaptionError",
    "MossCaptionItemSnapshot",
    "MossCaptionJobSnapshot",
    "MossCaptionMetadataProvider",
    "MossCaptionProfile",
    "MossCaptionProfileRegistry",
    "MossCaptionProcessor",
    "MossCaptionService",
    "MossCaptionSourcePin",
    "MossCaptionSourceRequest",
    "MossCaptionTriplet",
    "OpenAICompatibleMossCaptionProvider",
    "build_moss_caption_metadata_provider",
    "export_moss_caption_sidecars",
    "parse_moss_caption_response",
    "resolve_moss_caption_source",
]
