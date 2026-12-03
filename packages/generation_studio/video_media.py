"""Typed, provider-neutral handling for generated video outputs.

The worker is intentionally the only place that should turn a ComfyUI
history/output reference into a Studio Asset.  This module keeps that boundary
small and deterministic:

* ``VideoOutputReference`` accepts only server-emitted relative references;
* ``VideoProbePolicy`` describes the metadata guarantees required before CAS
  ingest (the default does not pretend that ffprobe is installed);
* ``probe_video_metadata`` validates provider/fixture metadata against the
  bytes received from the adapter;
* ``ingest_video_output`` atomically stores the video and optional poster while
  preserving source lineage; and
* ``fake_video_fixture`` gives tests a stable history, video bytes, and poster
  without importing ffmpeg, ComfyUI, AoiTalk, or a user filesystem path.

The real ComfyUI/ffprobe integration belongs in a later worker adapter.  It
must provide the same declared metadata and then call these pure validation
and ingest helpers.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .comfy import ComfyAdapterError
from .storage import CasObject, CasStorage
from .upload_stream import magic_detected_mime


class VideoMediaError(ValueError):
    """Expected video-reference, metadata, probe, or ingest validation error."""


class VideoReferenceError(VideoMediaError):
    """A provider output reference is not a safe relative Comfy reference."""


class VideoMetadataError(VideoMediaError):
    """A video or poster does not satisfy the configured probe policy."""


_PROMPT_ID = re.compile(r"[A-Za-z0-9._:-]{1,160}")
_NODE_ID = re.compile(r"[A-Za-z0-9._:-]{1,160}")
_CHECKSUM = re.compile(r"[0-9a-f]{64}")
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9._:-]{1,256}")
_SECRET_MARKER = re.compile(
    r"(?:token|secret|password|credential|authorization|cookie|api[_-]?key)",
    re.IGNORECASE,
)

VIDEO_MIME_TYPES = frozenset(
    {
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "video/x-matroska",
        "video/ogg",
        "video/mpeg",
    }
)
POSTER_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


def _normalise_mime(value: Any) -> str:
    if not isinstance(value, str):
        raise VideoMetadataError("MIME type is required")
    mime = value.split(";", 1)[0].strip().lower()
    if not mime or "/" not in mime or any(ord(char) < 32 for char in mime):
        raise VideoMetadataError("invalid MIME type")
    return mime


def _is_video_mime(value: Any) -> bool:
    try:
        mime = _normalise_mime(value)
    except VideoMetadataError:
        return False
    # A provider supplied ``video/*`` value is not itself a capability.  Keep
    # this registry closed so an unknown container cannot bypass the probe
    # policy merely by choosing a plausible MIME string.
    return mime in VIDEO_MIME_TYPES


def _is_poster_mime(value: Any) -> bool:
    try:
        mime = _normalise_mime(value)
    except VideoMetadataError:
        return False
    return mime in POSTER_MIME_TYPES


def _u32_be(value: bytes | bytearray | memoryview, offset: int) -> int:
    return int.from_bytes(value[offset : offset + 4], "big")


def _video_mp4_signature_is_sane(payload: bytes | bytearray | memoryview) -> bool:
    """Check the bounded ISO-BMFF ``ftyp`` box used by MP4/MOV.

    This is deliberately a container sanity check rather than a decoder.  A
    full ffprobe/worker pass is still required for dimensions, codecs, and
    stream-level validity, but a four-byte ``ftyp`` label is not accepted as a
    video output.
    """

    if len(payload) < 16 or bytes(payload[4:8]) != b"ftyp":
        return False
    box_size = _u32_be(payload, 0)
    if box_size == 1:
        if len(payload) < 24:
            return False
        large_size = int.from_bytes(payload[8:16], "big")
        if large_size < 24 or large_size > 2 * 1024 * 1024 * 1024 or large_size > len(payload):
            return False
    elif box_size < 16 or box_size > 16 * 1024 * 1024 or box_size > len(payload):
        return False
    major_brand = bytes(payload[8:12])
    return len(major_brand) == 4 and all(0x20 <= char <= 0x7E for char in major_brand)


def _video_ebml_signature_is_sane(payload: bytes | bytearray | memoryview) -> bool:
    """Check a bounded EBML header for WebM/Matroska output."""

    if len(payload) < 6 or bytes(payload[:4]) != b"\x1a\x45\xdf\xa3":
        return False
    first = int(payload[4])
    if first == 0:
        return False
    mask = 0x80
    width = 1
    while width <= 8 and not first & mask:
        mask >>= 1
        width += 1
    if width > 8 or len(payload) < 4 + width:
        return False
    value = first & (mask - 1)
    for byte in payload[5 : 4 + width]:
        value = (value << 8) | int(byte)
    # Unknown-size VINTs are not a bounded signature.  Require the advertised
    # element payload (capped to a tiny probe) to be present as well.
    return value > 0 and value < (1 << (7 * width)) - 1 and len(payload) >= 4 + width + min(value, 8)


def _video_ogg_signature_is_sane(payload: bytes | bytearray | memoryview) -> bool:
    # Ogg pages carry a version byte and a segment count at a fixed offset.  We
    # do not decode lacing here; that belongs to the trusted media worker.
    if len(payload) < 27 or bytes(payload[:4]) != b"OggS":
        return False
    if payload[4] != 0:
        return False
    segment_count = int(payload[26])
    return segment_count > 0 and len(payload) >= 27 + segment_count


def _video_mpeg_signature_is_sane(payload: bytes | bytearray | memoryview) -> bool:
    if len(payload) < 8 or bytes(payload[:3]) != b"\x00\x00\x01":
        return False
    # Sequence, GOP, pack/system, and common video start codes.  This is a
    # conservative allowlist rather than a claim that the stream is decodable.
    return int(payload[3]) in {0xB3, 0xB8, 0xBA, 0xBB, 0xBD, 0xC0, 0xE0}


def _video_signature_is_sane(mime: str, payload: bytes | bytearray | memoryview) -> bool:
    mime = _normalise_mime(mime)
    if mime in {"video/mp4", "video/quicktime"}:
        return _video_mp4_signature_is_sane(payload)
    if mime in {"video/webm", "video/x-matroska"}:
        return _video_ebml_signature_is_sane(payload)
    if mime == "video/ogg":
        return _video_ogg_signature_is_sane(payload)
    if mime == "video/mpeg":
        return _video_mpeg_signature_is_sane(payload)
    return False


def _poster_signature_is_sane(mime: str, payload: bytes | bytearray | memoryview) -> bool:
    """Require the poster bytes to agree with the declared image MIME."""

    try:
        return magic_detected_mime(payload, allowed=(mime,)) == mime
    except (TypeError, ValueError):
        return False


def _normalise_codec(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise VideoMetadataError(f"{field_name} is invalid")
    codec = value.strip().lower()
    if not codec or len(codec) > 80 or any(ord(char) < 32 for char in codec):
        raise VideoMetadataError(f"{field_name} is invalid")
    # ffprobe and provider adapters use both spellings for H.264/H.265.
    return {
        "h.264": "h264",
        "h-264": "h264",
        "h.265": "h265",
        "h-265": "h265",
    }.get(codec, codec)


def _safe_reference_component(value: str, field_name: str, *, allow_nested: bool = False) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise VideoReferenceError(f"{field_name} must be a non-empty relative value")
    if value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", value):
        raise VideoReferenceError(f"{field_name} must be relative")
    if "\\" in value:
        raise VideoReferenceError(f"{field_name} must use POSIX separators")
    parts = value.split("/")
    if not allow_nested and len(parts) != 1:
        raise VideoReferenceError(f"{field_name} must not contain a nested path")
    if any(part in {"", ".", ".."} for part in parts):
        raise VideoReferenceError(f"{field_name} contains traversal")
    if any(ord(char) < 32 for char in value):
        raise VideoReferenceError(f"{field_name} contains a control character")
    return value


def _safe_prompt_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not _PROMPT_ID.fullmatch(value)
        or ".." in value
        or _SECRET_MARKER.search(value)
    ):
        raise VideoReferenceError("invalid video prompt_id")
    return value


def _safe_node_id(value: str) -> str:
    if not isinstance(value, str) or not _NODE_ID.fullmatch(value) or ".." in value:
        raise VideoReferenceError("invalid video node_id")
    return value


@dataclass(frozen=True, slots=True)
class VideoOutputReference:
    """Opaque output emitted by a video workflow and bound to one prompt.

    A filename alone is never a valid identity.  ``prompt_id`` and ``node_id``
    are retained so the adapter can bind the subsequent ``/view`` request to
    the exact history row.  ``subfolder`` is allowed only as a relative POSIX
    key; callers cannot pass an absolute host path.
    """

    prompt_id: str
    node_id: str
    filename: str
    subfolder: str = ""
    file_type: str = "output"
    mime_type: str = "video/mp4"
    media_kind: Literal["video"] = "video"

    def __post_init__(self) -> None:
        _safe_prompt_id(self.prompt_id)
        _safe_node_id(self.node_id)
        # Comfy's ``filename`` may itself contain a provider-owned relative
        # prefix (for example ``fake/<prompt>-clip.mp4``); it is still checked
        # component-by-component and never treated as a host filesystem path.
        _safe_reference_component(self.filename, "filename", allow_nested=True)
        if self.subfolder:
            _safe_reference_component(self.subfolder, "subfolder", allow_nested=True)
        if not isinstance(self.file_type, str) or not _NODE_ID.fullmatch(self.file_type):
            raise VideoReferenceError("invalid video output type")
        if not _is_video_mime(self.mime_type):
            raise VideoReferenceError("video output MIME type is required")
        if self.media_kind != "video":
            raise VideoReferenceError("reference media_kind must be video")

    def relative_query(self) -> str:
        """Return the only path value permitted in a provider ``/view`` call."""

        return _safe_reference_component(self.filename, "filename", allow_nested=True)

    def query_params(self) -> dict[str, str]:
        """Return safe provider query parameters without exposing a host path."""

        return {
            "filename": self.relative_query(),
            "subfolder": self.subfolder,
            "type": self.file_type,
        }

    @classmethod
    def from_history_entry(
        cls,
        prompt_id: str,
        node_id: str,
        entry: Mapping[str, Any],
    ) -> "VideoOutputReference | None":
        """Create a reference from one Comfy history media entry.

        Comfy video nodes have emitted both ``gifs`` (including MP4/WebM) and
        ``videos`` over time.  The parser accepts either shape but only when a
        video MIME/extension is evident; still-image entries are ignored.
        """

        filename = entry.get("filename")
        if not isinstance(filename, str) or not filename:
            raise VideoReferenceError("video history entry has no filename")
        declared_mime = entry.get("mime_type") or entry.get("media_type") or entry.get("format")
        if not isinstance(declared_mime, str) or "/" not in declared_mime:
            extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
            declared_mime = {
                "mp4": "video/mp4",
                "m4v": "video/mp4",
                "mov": "video/quicktime",
                "webm": "video/webm",
                "mkv": "video/x-matroska",
                "mpeg": "video/mpeg",
                "mpg": "video/mpeg",
                "ogv": "video/ogg",
            }.get(extension)
        if not _is_video_mime(declared_mime):
            return None
        return cls(
            prompt_id=_safe_prompt_id(prompt_id),
            node_id=_safe_node_id(node_id),
            filename=filename,
            subfolder=str(entry.get("subfolder") or ""),
            file_type=str(entry.get("type") or "output"),
            mime_type=_normalise_mime(declared_mime),
        )

    @classmethod
    def from_history(
        cls,
        prompt_id: str,
        history: Mapping[str, Any],
        *,
        node_id: str | None = None,
    ) -> tuple["VideoOutputReference", ...]:
        """Extract all safe video references from one Comfy history response."""

        prompt_id = _safe_prompt_id(prompt_id)
        if not isinstance(history, Mapping):
            raise VideoReferenceError("Comfy history must be an object")
        # HttpComfyAdapter returns the inner row, while direct HTTP callers may
        # hand us the outer ``{prompt_id: row}`` response.
        if prompt_id in history and isinstance(history[prompt_id], Mapping):
            history = history[prompt_id]
        outputs = history.get("outputs", {})
        if not isinstance(outputs, Mapping):
            raise VideoReferenceError("Comfy history outputs must be an object")
        requested_node = _safe_node_id(node_id) if node_id is not None else None
        references: list[VideoOutputReference] = []
        for raw_node_id, raw_output in outputs.items():
            current_node = _safe_node_id(str(raw_node_id))
            if requested_node is not None and current_node != requested_node:
                continue
            if not isinstance(raw_output, Mapping):
                continue
            # ``gifs`` is the historical Comfy video field; ``videos`` is the
            # explicit newer field.  The same entry is de-duplicated below.
            for key in ("videos", "gifs", "video", "images"):
                values = raw_output.get(key, [])
                if isinstance(values, Mapping):
                    values = [values]
                if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
                    continue
                for raw_entry in values:
                    if not isinstance(raw_entry, Mapping):
                        raise VideoReferenceError("video history entry must be an object")
                    reference = cls.from_history_entry(prompt_id, current_node, raw_entry)
                    if reference is not None and reference not in references:
                        references.append(reference)
        return tuple(references)


def _history_row(prompt_id: str, history: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(history, Mapping):
        raise VideoReferenceError("Comfy history must be an object")
    if prompt_id in history and isinstance(history[prompt_id], Mapping):
        history = history[prompt_id]
    return history


def video_history_entry(
    prompt_id: str,
    history: Mapping[str, Any],
    reference: VideoOutputReference,
) -> Mapping[str, Any]:
    """Return the exact history mapping bound to a typed video reference."""

    if reference.prompt_id != _safe_prompt_id(prompt_id):
        raise VideoReferenceError("video reference prompt_id does not match history")
    row = _history_row(prompt_id, history)
    outputs = row.get("outputs", {})
    if isinstance(outputs, Mapping):
        node = outputs.get(reference.node_id)
        if isinstance(node, Mapping):
            for key in ("videos", "gifs", "video", "images"):
                values = node.get(key, [])
                if isinstance(values, Mapping):
                    values = [values]
                if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
                    continue
                for entry in values:
                    if not isinstance(entry, Mapping):
                        continue
                    if (
                        str(entry.get("filename", "")) == reference.filename
                        and str(entry.get("subfolder") or "") == reference.subfolder
                        and str(entry.get("type") or "output") == reference.file_type
                    ):
                        return entry
    raise VideoReferenceError("video reference is not bound to history")


def video_metadata_declaration(
    prompt_id: str,
    history: Mapping[str, Any],
    reference: VideoOutputReference,
) -> dict[str, Any]:
    """Extract trusted server-owned probe facts from a history entry.

    A real worker may replace this mapping through an injected ffprobe/provider
    seam.  Missing dimensions/duration remain a validation failure instead of
    being invented from a filename or client request.
    """

    entry = video_history_entry(prompt_id, history, reference)
    source = entry.get("video_metadata")
    if not isinstance(source, Mapping):
        source = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else entry
    declared = dict(source)
    declared.setdefault("mime_type", entry.get("mime_type") or entry.get("media_type") or entry.get("format") or reference.mime_type)
    return declared


def video_poster_entry(
    prompt_id: str,
    history: Mapping[str, Any],
    reference: VideoOutputReference,
) -> Mapping[str, Any] | None:
    """Return an optional poster reference attached to the video output."""

    entry = video_history_entry(prompt_id, history, reference)
    candidate = entry.get("poster")
    if isinstance(candidate, Mapping):
        return candidate
    posters = entry.get("posters")
    if isinstance(posters, Sequence) and not isinstance(posters, (str, bytes, bytearray)):
        return posters[0] if posters and isinstance(posters[0], Mapping) else None

    # Native Comfy video nodes commonly emit the MP4 and the saved first/last
    # frame as sibling entries on the same output node instead of nesting a
    # ``poster`` field in the MP4 metadata.  Accept only an explicitly named
    # poster/first-frame image so an arbitrary preview frame cannot become the
    # immutable poster asset by accident.
    row = _history_row(prompt_id, history)
    outputs = row.get("outputs", {})
    node = outputs.get(reference.node_id) if isinstance(outputs, Mapping) else None
    if not isinstance(node, Mapping):
        return None
    for key in ("posters", "poster", "images"):
        values = node.get(key, [])
        if isinstance(values, Mapping):
            values = [values]
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
            continue
        for item in values:
            if not isinstance(item, Mapping):
                continue
            filename = str(item.get("filename") or "").lower()
            if not filename or filename == reference.filename.lower():
                continue
            mime = str(item.get("mime_type") or item.get("media_type") or item.get("format") or "").lower()
            is_image = mime.startswith("image/") or filename.endswith((".png", ".jpg", ".jpeg", ".webp"))
            is_first_frame = any(marker in filename for marker in ("first-frame", "first_frame", "firstframe", "poster"))
            if is_image and (key in {"posters", "poster"} or is_first_frame):
                return item
    return None


@dataclass(frozen=True, slots=True)
class AudioTrackMetadata:
    """Optional audio stream facts returned by a trusted probe."""

    codec: str | None = None
    channels: int | None = None
    sample_rate_hz: int | None = None
    duration_ms: int | None = None

    def validate(
        self,
        *,
        allowed_codecs: frozenset[str] | None = None,
        require_codec: bool = False,
    ) -> None:
        if self.codec is None:
            if require_codec:
                raise VideoMetadataError("audio codec is required")
        else:
            codec = _normalise_codec(self.codec, "audio codec")
            if allowed_codecs is not None and codec not in allowed_codecs:
                raise VideoMetadataError("audio codec is not allow-listed")
        for name, value in (
            ("audio channels", self.channels),
            ("audio sample rate", self.sample_rate_hz),
            ("audio duration", self.duration_ms),
        ):
            if value is not None and (type(value) is not int or value <= 0):
                raise VideoMetadataError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class VideoProbePolicy:
    """Provider metadata and safety limits required before CAS ingest."""

    max_bytes: int = 2 * 1024 * 1024 * 1024
    max_duration_ms: int = 60 * 60 * 1000
    max_poster_bytes: int = 32 * 1024 * 1024
    require_duration: bool = True
    require_dimensions: bool = True
    require_poster: bool = False
    require_audio_metadata: bool = True
    # A provider is allowed to omit codec facts only when a deployment chooses
    # to rely on a downstream ffprobe worker.  Strict deployments can turn this
    # on without changing the transport contract.
    require_video_codec: bool = False
    allowed_video_mime_types: frozenset[str] = field(default_factory=lambda: VIDEO_MIME_TYPES)
    allowed_poster_mime_types: frozenset[str] = field(default_factory=lambda: POSTER_MIME_TYPES)
    allowed_video_codecs: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "av1",
                "h264",
                "h265",
                "hevc",
                "mpeg1video",
                "mpeg2video",
                "mpeg4",
                "mjpeg",
                "prores",
                "rawvideo",
                "theora",
                "vp8",
                "vp9",
            }
        )
    )
    allowed_audio_codecs: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "aac",
                "ac3",
                "eac3",
                "flac",
                "mp2",
                "mp3",
                "opus",
                "pcm_s16le",
                "pcm_s24le",
                "pcm_s32le",
                "vorbis",
            }
        )
    )
    allow_user_declared_probe: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.max_bytes) is not int
            or type(self.max_duration_ms) is not int
            or type(self.max_poster_bytes) is not int
            or self.max_bytes <= 0
            or self.max_duration_ms <= 0
            or self.max_poster_bytes <= 0
        ):
            raise ValueError("video probe limits must be positive")
        if not isinstance(self.require_video_codec, bool) or not isinstance(self.allow_user_declared_probe, bool):
            raise ValueError("video probe policy flags must be boolean")
        normalized_video = frozenset(_normalise_mime(item) for item in self.allowed_video_mime_types)
        normalized_poster = frozenset(_normalise_mime(item) for item in self.allowed_poster_mime_types)
        if not normalized_video or not normalized_video.issubset(VIDEO_MIME_TYPES):
            raise ValueError("video MIME policy contains an unsupported type")
        if not normalized_poster or not normalized_poster.issubset(POSTER_MIME_TYPES):
            raise ValueError("poster MIME policy contains an unsupported type")
        object.__setattr__(
            self,
            "allowed_video_mime_types",
            normalized_video,
        )
        object.__setattr__(
            self,
            "allowed_poster_mime_types",
            normalized_poster,
        )
        video_codecs = frozenset(_normalise_codec(item, "video codec") for item in self.allowed_video_codecs)
        audio_codecs = frozenset(_normalise_codec(item, "audio codec") for item in self.allowed_audio_codecs)
        if not video_codecs or not audio_codecs:
            raise ValueError("codec policies must not be empty")
        object.__setattr__(self, "allowed_video_codecs", video_codecs)
        object.__setattr__(self, "allowed_audio_codecs", audio_codecs)


DEFAULT_VIDEO_PROBE_POLICY = VideoProbePolicy()


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Validated media facts stored alongside a video Asset."""

    checksum: str
    byte_size: int
    mime_type: str
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    frame_rate: float | None = None
    video_codec: str | None = None
    has_audio: bool = False
    audio: AudioTrackMetadata | None = None
    poster_checksum: str | None = None
    poster_byte_size: int | None = None
    poster_mime_type: str | None = None
    probe_source: str = "provider"

    def validate(
        self,
        data: bytes,
        *,
        poster_bytes: bytes | None = None,
        policy: VideoProbePolicy = DEFAULT_VIDEO_PROBE_POLICY,
    ) -> "VideoMetadata":
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise VideoMetadataError("video output must be bytes")
        payload = bytes(data)
        actual_checksum = hashlib.sha256(payload).hexdigest()
        if not isinstance(self.checksum, str) or not _CHECKSUM.fullmatch(self.checksum) or self.checksum != actual_checksum:
            raise VideoMetadataError("video checksum does not match output bytes")
        if type(self.byte_size) is not int or self.byte_size != len(payload) or self.byte_size > policy.max_bytes:
            raise VideoMetadataError("video byte_size does not satisfy probe policy")
        mime = _normalise_mime(self.mime_type)
        if mime not in policy.allowed_video_mime_types or not _is_video_mime(mime):
            raise VideoMetadataError("video MIME type is not allow-listed")
        if not _video_signature_is_sane(mime, payload):
            raise VideoMetadataError("video container signature is invalid")
        if policy.require_dimensions and (self.width is None or self.height is None):
            raise VideoMetadataError("video dimensions are required")
        for name, value in (("width", self.width), ("height", self.height)):
            if value is not None and (type(value) is not int or value <= 0):
                raise VideoMetadataError(f"video {name} must be positive")
        if policy.require_duration and self.duration_ms is None:
            raise VideoMetadataError("video duration is required")
        if self.duration_ms is not None and (
            type(self.duration_ms) is not int or self.duration_ms <= 0 or self.duration_ms > policy.max_duration_ms
        ):
            raise VideoMetadataError("video duration is outside the probe policy")
        if self.frame_rate is not None and (
            isinstance(self.frame_rate, bool)
            or not isinstance(self.frame_rate, (int, float))
            or self.frame_rate <= 0
            or self.frame_rate > 1000
        ):
            raise VideoMetadataError("video frame rate is invalid")
        if self.video_codec is None:
            if policy.require_video_codec:
                raise VideoMetadataError("video codec is required")
        else:
            codec = _normalise_codec(self.video_codec, "video codec")
            if codec not in policy.allowed_video_codecs:
                raise VideoMetadataError("video codec is not allow-listed")
        if not isinstance(self.has_audio, bool):
            raise VideoMetadataError("has_audio must be boolean")
        if self.has_audio:
            if policy.require_audio_metadata and self.audio is None:
                raise VideoMetadataError("audio metadata is required when has_audio is true")
            if self.audio is not None:
                self.audio.validate(
                    allowed_codecs=policy.allowed_audio_codecs,
                    require_codec=policy.require_audio_metadata,
                )
        elif self.audio is not None:
            raise VideoMetadataError("audio facts cannot be present when has_audio is false")
        if not isinstance(self.probe_source, str) or self.probe_source not in {
            "provider",
            "fixture",
            "ffprobe",
            "user-declared",
        }:
            raise VideoMetadataError("unsupported video probe source")
        if self.probe_source == "user-declared" and not policy.allow_user_declared_probe:
            raise VideoMetadataError("user-declared video probes are not trusted")
        _validate_poster_metadata(self, poster_bytes, policy)
        return self

    def to_storage_metadata(self) -> dict[str, Any]:
        """Return a path/secret-free JSON-compatible metadata projection."""

        payload: dict[str, Any] = {
            "media_kind": "video",
            "mime_type": self.mime_type,
            "checksum": self.checksum,
            "byte_size": self.byte_size,
            "width": self.width,
            "height": self.height,
            "duration_ms": self.duration_ms,
            "frame_rate": self.frame_rate,
            "has_audio": self.has_audio,
            "probe_source": self.probe_source,
        }
        if self.video_codec is not None:
            payload["video_codec"] = self.video_codec
        if self.audio is not None:
            payload["audio"] = {
                "codec": self.audio.codec,
                "channels": self.audio.channels,
                "sample_rate_hz": self.audio.sample_rate_hz,
                "duration_ms": self.audio.duration_ms,
            }
        if self.poster_checksum is not None:
            payload["poster"] = {
                "checksum": self.poster_checksum,
                "byte_size": self.poster_byte_size,
                "mime_type": self.poster_mime_type,
            }
        return payload


def _validate_poster_metadata(
    metadata: VideoMetadata,
    poster_bytes: bytes | None,
    policy: VideoProbePolicy,
) -> None:
    if poster_bytes is None:
        if policy.require_poster:
            raise VideoMetadataError("poster bytes are required by the probe policy")
        if any(value is not None for value in (metadata.poster_checksum, metadata.poster_byte_size, metadata.poster_mime_type)):
            raise VideoMetadataError("poster metadata requires poster bytes")
        return
    if not isinstance(poster_bytes, (bytes, bytearray, memoryview)):
        raise VideoMetadataError("poster bytes must be bytes")
    payload = poster_bytes if isinstance(poster_bytes, bytes) else bytes(poster_bytes)
    if not payload or len(payload) > policy.max_poster_bytes:
        raise VideoMetadataError("poster size is outside the probe policy")
    if (
        not isinstance(metadata.poster_checksum, str)
        or not metadata.poster_checksum
        or not _CHECKSUM.fullmatch(metadata.poster_checksum)
    ):
        raise VideoMetadataError("poster checksum is required")
    if metadata.poster_checksum != hashlib.sha256(payload).hexdigest():
        raise VideoMetadataError("poster checksum does not match poster bytes")
    if metadata.poster_byte_size != len(payload):
        raise VideoMetadataError("poster byte_size does not match poster bytes")
    poster_mime = _normalise_mime(metadata.poster_mime_type)
    if poster_mime not in policy.allowed_poster_mime_types or not _is_poster_mime(poster_mime):
        raise VideoMetadataError("poster MIME type is not allow-listed")
    if not _poster_signature_is_sane(poster_mime, payload):
        raise VideoMetadataError("poster image signature is invalid")


def probe_video_metadata(
    data: bytes | bytearray | memoryview,
    declared: Mapping[str, Any],
    *,
    policy: VideoProbePolicy = DEFAULT_VIDEO_PROBE_POLICY,
    poster_bytes: bytes | None = None,
    probe_source: str = "provider",
) -> VideoMetadata:
    """Validate provider/fixture facts against bytes and return typed metadata.

    The checksum and byte size are always calculated locally.  A provider may
    declare them as a cross-check, but it cannot cause the worker to trust a
    mismatching value.
    """

    if not isinstance(declared, Mapping):
        raise VideoMetadataError("declared video metadata must be an object")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise VideoMetadataError("video output must be bytes")
    payload = data if isinstance(data, bytes) else bytes(data)
    checksum = hashlib.sha256(payload).hexdigest()
    declared_checksum = declared.get("checksum")
    if declared_checksum is not None and declared_checksum != checksum:
        raise VideoMetadataError("declared video checksum mismatch")
    declared_size = declared.get("byte_size")
    if declared_size is not None and declared_size != len(payload):
        raise VideoMetadataError("declared video byte_size mismatch")
    audio_payload = declared.get("audio")
    audio = None
    if isinstance(audio_payload, AudioTrackMetadata):
        audio = audio_payload
    elif isinstance(audio_payload, Mapping):
        audio = AudioTrackMetadata(
            codec=audio_payload.get("codec"),
            channels=audio_payload.get("channels"),
            sample_rate_hz=audio_payload.get("sample_rate_hz"),
            duration_ms=audio_payload.get("duration_ms"),
        )
    elif audio_payload is not None:
        raise VideoMetadataError("audio metadata must be an object")
    poster_checksum = declared.get("poster_checksum")
    poster_byte_size = declared.get("poster_byte_size")
    poster_mime_type = declared.get("poster_mime_type")
    if isinstance(declared.get("poster"), Mapping):
        poster_payload = declared["poster"]
        poster_checksum = poster_payload.get("checksum", poster_checksum)
        poster_byte_size = poster_payload.get("byte_size", poster_byte_size)
        poster_mime_type = poster_payload.get("mime_type", poster_mime_type)
    video_codec = declared.get("video_codec")
    if video_codec is None:
        video_codec = declared.get("video_codec_name")
    if video_codec is None and isinstance(declared.get("codec"), str):
        video_codec = declared.get("codec")
    metadata = VideoMetadata(
        checksum=checksum,
        byte_size=len(payload),
        mime_type=_normalise_mime(declared.get("mime_type")),
        width=declared.get("width"),
        height=declared.get("height"),
        duration_ms=declared.get("duration_ms"),
        frame_rate=declared.get("frame_rate"),
        video_codec=video_codec,
        has_audio=declared.get("has_audio", audio is not None),
        audio=audio,
        poster_checksum=poster_checksum,
        poster_byte_size=poster_byte_size,
        poster_mime_type=poster_mime_type,
        probe_source=probe_source,
    )
    metadata.validate(payload, poster_bytes=poster_bytes, policy=policy)
    return metadata


def validate_video_output(
    data: bytes | bytearray | memoryview,
    metadata: VideoMetadata,
    *,
    poster_bytes: bytes | None = None,
    policy: VideoProbePolicy = DEFAULT_VIDEO_PROBE_POLICY,
) -> VideoMetadata:
    """Explicit alias used by worker code and contract tests."""

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise VideoMetadataError("video output must be bytes")
    payload = data if isinstance(data, bytes) else bytes(data)
    metadata.validate(payload, poster_bytes=poster_bytes, policy=policy)
    return metadata


def _safe_lineage_value(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or not _SAFE_TOKEN.fullmatch(value)
        or ".." in value
        or _SECRET_MARKER.search(value)
    ):
        raise VideoMediaError(f"{name} must be an opaque safe token")
    return value


def _safe_lineage_ids(value: Any, name: str) -> list[str]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise VideoMediaError(f"{name} must be a sequence of opaque IDs")
    return [_safe_lineage_value(item, name) for item in value]


def _validate_lineage_projection(lineage: Mapping[str, Any]) -> dict[str, Any]:
    """Keep CAS provenance JSON-safe, typed, and free of paths/secrets."""

    if not isinstance(lineage, Mapping):
        raise VideoMediaError("video lineage must be an object")
    allowed = {
        "media_kind",
        "run_id",
        "manifest_id",
        "prompt_id",
        "source_asset_ids",
        "parent_asset_ids",
        "workflow_definition_id",
        "workflow_version_id",
        "attempt",
        "retry_of",
    }
    unknown = set(lineage) - allowed
    if unknown:
        raise VideoMediaError("video lineage contains an unsupported field")
    result: dict[str, Any] = {}
    for key, value in lineage.items():
        if key == "media_kind":
            if value != "video":
                raise VideoMediaError("video lineage media_kind must be video")
            result[key] = "video"
        elif key == "prompt_id":
            result[key] = _safe_prompt_id(value)
        elif key in {"source_asset_ids", "parent_asset_ids"}:
            result[key] = _safe_lineage_ids(value, key)
        elif key == "attempt":
            if type(value) is not int or value < 0:
                raise VideoMediaError("attempt must be non-negative")
            result[key] = value
        else:
            result[key] = _safe_lineage_value(value, key)
    result.setdefault("media_kind", "video")
    return result


def build_video_lineage(
    *,
    run_id: str,
    manifest_id: str,
    prompt_id: str,
    source_asset_ids: Sequence[str] = (),
    parent_asset_ids: Sequence[str] = (),
    workflow_definition_id: str | None = None,
    workflow_version_id: str | None = None,
    attempt: int | None = None,
    retry_of: str | None = None,
) -> dict[str, Any]:
    """Build an immutable, secret/path-free source lineage projection."""

    source_ids = _safe_lineage_ids(source_asset_ids, "source_asset_ids")
    parent_ids = _safe_lineage_ids(parent_asset_ids, "parent_asset_ids")
    lineage: dict[str, Any] = {
        "media_kind": "video",
        "run_id": _safe_lineage_value(run_id, "run_id"),
        "manifest_id": _safe_lineage_value(manifest_id, "manifest_id"),
        "prompt_id": _safe_prompt_id(prompt_id),
        "source_asset_ids": source_ids,
        "parent_asset_ids": parent_ids,
    }
    if workflow_definition_id is not None:
        lineage["workflow_definition_id"] = _safe_lineage_value(workflow_definition_id, "workflow_definition_id")
    if workflow_version_id is not None:
        lineage["workflow_version_id"] = _safe_lineage_value(workflow_version_id, "workflow_version_id")
    if attempt is not None:
        if type(attempt) is not int or attempt < 0:
            raise VideoMediaError("attempt must be non-negative")
        lineage["attempt"] = attempt
    if retry_of is not None:
        lineage["retry_of"] = _safe_lineage_value(retry_of, "retry_of")
    return lineage


# A shorter name is useful in worker code where this helper is shared by image
# and video ingest adapters.
source_lineage = build_video_lineage


@dataclass(frozen=True, slots=True)
class VideoOutputReceipt:
    """CAS objects and validated metadata produced by one output ingest."""

    reference: VideoOutputReference
    metadata: VideoMetadata
    video: CasObject
    poster: CasObject | None
    lineage: dict[str, Any]


def ingest_video_output(
    storage: CasStorage,
    data: bytes | bytearray | memoryview,
    reference: VideoOutputReference,
    metadata: VideoMetadata,
    *,
    poster_bytes: bytes | None = None,
    poster_asset_id: str | None = None,
    asset_id: str | None = None,
    policy: VideoProbePolicy = DEFAULT_VIDEO_PROBE_POLICY,
    lineage: Mapping[str, Any] | None = None,
    orphan_cleanup: Any | None = None,
) -> VideoOutputReceipt:
    """Validate and atomically ingest a video plus optional poster into CAS."""

    if not isinstance(storage, CasStorage):
        raise VideoMediaError("storage must be CasStorage")
    if not isinstance(reference, VideoOutputReference):
        raise VideoReferenceError("video output reference is invalid")
    if _normalise_mime(reference.mime_type) != _normalise_mime(metadata.mime_type):
        raise VideoMetadataError("video reference MIME does not match probe metadata")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise VideoMetadataError("video output must be bytes")
    payload = data if isinstance(data, bytes) else bytes(data)
    poster_payload = None if poster_bytes is None else (
        poster_bytes if isinstance(poster_bytes, bytes) else bytes(poster_bytes)
    )
    metadata.validate(payload, poster_bytes=poster_payload, policy=policy)
    lineage_payload = _validate_lineage_projection(lineage or {})
    if asset_id is not None:
        _safe_lineage_value(asset_id, "asset_id")
    if poster_asset_id is not None:
        _safe_lineage_value(poster_asset_id, "poster_asset_id")
    video_object: CasObject | None = None
    poster_object: CasObject | None = None
    try:
        video_object = storage.ingest(
            payload,
            mime_type=metadata.mime_type,
            width=metadata.width,
            height=metadata.height,
            duration_ms=metadata.duration_ms,
            metadata=metadata.to_storage_metadata(),
            provenance=lineage_payload,
            asset_id=asset_id,
        )
        if poster_payload is not None:
            poster_mime = metadata.poster_mime_type or "image/png"
            poster_object = storage.ingest(
                poster_payload,
                mime_type=poster_mime,
                metadata={
                    "media_kind": "poster",
                    "parent_video_checksum": metadata.checksum,
                    "byte_size": len(poster_payload),
                },
                provenance={**lineage_payload, "derived_from_checksum": metadata.checksum},
                asset_id=poster_asset_id,
            )
    except Exception:
        # CAS is content addressed and may already be referenced by another
        # run, so deletion is never guessed here.  The worker may inject a
        # durable orphan reconciler that knows the Asset transaction outcome;
        # it receives only newly observed CAS objects and no filesystem path.
        if orphan_cleanup is not None:
            orphaned = tuple(item for item in (video_object, poster_object) if item is not None)
            try:
                cleanup_result = orphan_cleanup(orphaned)
                if inspect.isawaitable(cleanup_result):
                    # The ingest API is intentionally synchronous because CAS
                    # writes are synchronous.  When called from an async
                    # worker, schedule the injected durable reconciler on its
                    # running loop; otherwise close a coroutine rather than
                    # leaking an un-awaited object.
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        close = getattr(cleanup_result, "close", None)
                        if close is not None:
                            close()
                    else:
                        async def _finish_cleanup() -> None:
                            try:
                                await cleanup_result
                            except Exception:
                                return

                        loop.create_task(_finish_cleanup())
            except Exception:
                pass
        raise
    assert video_object is not None
    return VideoOutputReceipt(reference, metadata, video_object, poster_object, lineage_payload)


# Stable, tiny fixture bytes.  They are intentionally not parsed as a real
# MP4: tests exercise provider metadata validation and CAS safety, while an
# ffprobe-backed adapter remains an explicit runtime integration gate.
FAKE_VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00fake-video-studio"
FAKE_VIDEO_POSTER_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde\x00\x00\x00\x0cIDAT\x08\xd7c\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff\x89\x99=\x1d"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


@dataclass(frozen=True, slots=True)
class FakeVideoFixture:
    """Deterministic history/output pair used by fake contract tests."""

    prompt_id: str
    reference: VideoOutputReference
    history: dict[str, Any]
    data: bytes
    poster_bytes: bytes
    metadata: VideoMetadata


def fake_video_fixture(
    prompt_id: str = "fake-video-prompt-0001",
    *,
    node_id: str = "1",
    filename: str = "fake-video.mp4",
    duration_ms: int = 1500,
    has_audio: bool = True,
) -> FakeVideoFixture:
    """Return stable video history, output bytes, poster, and typed metadata."""

    prompt_id = _safe_prompt_id(prompt_id)
    reference = VideoOutputReference(
        prompt_id=prompt_id,
        node_id=node_id,
        filename=filename,
        mime_type="video/mp4",
    )
    metadata = probe_video_metadata(
        FAKE_VIDEO_BYTES,
        {
            "mime_type": "video/mp4",
            "width": 640,
            "height": 360,
            "duration_ms": duration_ms,
            "frame_rate": 24.0,
            "video_codec": "h264",
            "has_audio": has_audio,
            "audio": {
                "codec": "aac",
                "channels": 2,
                "sample_rate_hz": 48000,
                "duration_ms": duration_ms,
            }
            if has_audio
            else None,
            "poster": {
                "checksum": hashlib.sha256(FAKE_VIDEO_POSTER_BYTES).hexdigest(),
                "byte_size": len(FAKE_VIDEO_POSTER_BYTES),
                "mime_type": "image/png",
            },
        },
        policy=VideoProbePolicy(require_poster=True),
        poster_bytes=FAKE_VIDEO_POSTER_BYTES,
        probe_source="fixture",
    )
    history = {
        prompt_id: {
            "prompt": {"media": "video", "filename": filename},
            "status": {"status_str": "completed", "completed": True},
            "outputs": {
                node_id: {
                    "gifs": [
                        {
                            "filename": filename,
                            "subfolder": "",
                            "type": "output",
                            "format": "video/mp4",
                        }
                    ]
                }
            },
        }
    }
    return FakeVideoFixture(prompt_id, reference, history, FAKE_VIDEO_BYTES, FAKE_VIDEO_POSTER_BYTES, metadata)


def fake_video_history(prompt_id: str = "fake-video-prompt-0001", **kwargs: Any) -> dict[str, Any]:
    """Compatibility helper returning only the deterministic history payload."""

    return fake_video_fixture(prompt_id, **kwargs).history


def _adapter_error(message: str) -> ComfyAdapterError:
    # Keep adapter callers able to map malformed provider history to their
    # existing Comfy error handling without importing any HTTP implementation.
    return ComfyAdapterError(message)


def extract_video_references(prompt_id: str, history: Mapping[str, Any], *, node_id: str | None = None) -> tuple[VideoOutputReference, ...]:
    """Adapter-facing wrapper that reports malformed history consistently."""

    try:
        return VideoOutputReference.from_history(prompt_id, history, node_id=node_id)
    except VideoMediaError as exc:
        raise _adapter_error(str(exc)) from exc


__all__ = [
    "AudioTrackMetadata",
    "DEFAULT_VIDEO_PROBE_POLICY",
    "FAKE_VIDEO_BYTES",
    "FAKE_VIDEO_POSTER_BYTES",
    "FakeVideoFixture",
    "POSTER_MIME_TYPES",
    "VIDEO_MIME_TYPES",
    "VideoMediaError",
    "VideoMetadata",
    "VideoMetadataError",
    "VideoOutputReceipt",
    "VideoOutputReference",
    "VideoProbePolicy",
    "VideoReferenceError",
    "build_video_lineage",
    "extract_video_references",
    "fake_video_fixture",
    "fake_video_history",
    "ingest_video_output",
    "probe_video_metadata",
    "source_lineage",
    "validate_video_output",
    "video_history_entry",
    "video_metadata_declaration",
    "video_poster_entry",
]
