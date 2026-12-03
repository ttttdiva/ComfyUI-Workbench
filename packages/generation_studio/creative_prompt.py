"""Typed creative prompt and generation-pin contracts.

The assistant/editor surface deliberately keeps the user-facing creative
prompt separate from the provider prompt sent at execution time.  This module
is dependency-light so it can be imported by the API, worker, and contract
tests without pulling in a provider implementation.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,175}$")
_CHECKSUM_RE = re.compile(r"^[0-9a-f]{64}$")
_FIELD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,79}$")
_FORBIDDEN_VALUE_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~-]{16,}|sk-[A-Za-z0-9_-]{16,}|"
    r"(?:api[_-]?key|access[_-]?token|secret|password|credential)\s*[:=]|"
    r"(?:^[A-Za-z]:[\\/]|^/|^\\\\|\.\.[\\/]))",
    re.IGNORECASE,
)
_UNSAFE_VALUE_RE = re.compile(r"(?:Bearer\s+[A-Za-z0-9._~-]{16,}|sk-[A-Za-z0-9_-]{16,}|(?:[A-Za-z]:[\\/]|\\\\|^/|\.\.[\\/]))", re.IGNORECASE)
_MAX_TEXT = 32_000
_MAX_LIST = 64
_MAX_PIN_DEPTH = 8
_MAX_PIN_SETTINGS_CHARS = 64_000


def _safe_text(value: str, field: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if "\x00" in value or _UNSAFE_VALUE_RE.search(value):
        raise ValueError(f"{field} contains a NUL character")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field} must not be empty")
    if len(value) > _MAX_TEXT:
        raise ValueError(f"{field} is too long")
    return value


def _canonical(value: Any) -> Any:
    """Return a JSON-shaped, deterministic value for checksums."""

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    return value


def canonical_checksum(value: Any) -> str:
    payload = json.dumps(_canonical(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reject_forbidden_values(value: Any, field: str = "value", *, depth: int = 0) -> None:
    if depth > _MAX_PIN_DEPTH:
        raise ValueError(f"{field} is nested too deeply")
    if isinstance(value, str):
        if "\x00" in value or len(value) > _MAX_TEXT or _FORBIDDEN_VALUE_RE.search(value):
            raise ValueError(f"{field} contains a forbidden value")
        return
    if isinstance(value, Mapping):
        if len(value) > 128:
            raise ValueError(f"{field} contains too many fields")
        for key, child in value.items():
            key_text = str(key)
            if re.search(r"(?:token|secret|password|credential|authorization|api[_-]?key|path|graph)", key_text, re.IGNORECASE):
                raise ValueError(f"{field}.{key_text} is not accepted")
            _reject_forbidden_values(child, f"{field}.{key_text}", depth=depth + 1)
        return
    if isinstance(value, (list, tuple)):
        if len(value) > 128:
            raise ValueError(f"{field} contains too many items")
        for index, child in enumerate(value):
            _reject_forbidden_values(child, f"{field}[{index}]", depth=depth + 1)
        return
    if value is None or isinstance(value, (bool, int, float)):
        return
    raise ValueError(f"{field} must be JSON serializable")


class _CreativeBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def safe_payload(self):
        # Keep prompt records plain JSON and reject obvious provider/private
        # payloads.  The actual provider token never enters this contract.
        data = self.model_dump(mode="json")
        for key, value in data.items():
            if re.search(r"(?:token|secret|password|credential|authorization|api[_-]?key|path|graph)", key, re.IGNORECASE):
                raise ValueError(f"unsupported creative prompt field: {key}")
            if isinstance(value, str) and ("\x00" in value or len(value) > _MAX_TEXT or _FORBIDDEN_VALUE_RE.search(value)):
                raise ValueError(f"creative prompt field is invalid: {key}")
        return self

    def canonical_dict(self) -> dict[str, Any]:
        return _canonical(self)

    @property
    def checksum(self) -> str:
        return canonical_checksum(self.canonical_dict())


class ImageCreativePrompt(_CreativeBase):
    """Canonical image prompt fields.

    ``positive``/``negative`` are retained for compatibility with the legacy
    PromptOutput DTO.  The semantic fields are independently editable and are
    never replaced merely because an assistant instruction omitted them.
    """

    media: Literal["image"] = "image"
    positive: str = ""
    negative: str = ""
    subject: str = ""
    composition: str = ""
    lighting: str = ""
    constraints: tuple[str, ...] = Field(default=(), max_length=_MAX_LIST)

    @field_validator("positive", "negative", "subject", "composition", "lighting")
    @classmethod
    def text_safe(cls, value: str, info) -> str:
        return _safe_text(value, info.field_name)

    @field_validator("constraints")
    @classmethod
    def constraints_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("image constraints must be unique")
        return tuple(_safe_text(value, "constraints", allow_empty=False) for value in values)

    def compile_provider_prompt(self) -> str:
        parts = [self.positive, self.subject, self.composition, self.lighting]
        parts.extend(value for value in self.constraints if value)
        text = ", ".join(value.strip() for value in parts if value and value.strip())
        if self.negative.strip():
            text = f"{text}\nNegative: {self.negative.strip()}" if text else f"Negative: {self.negative.strip()}"
        return text[:_MAX_TEXT]

    @classmethod
    def from_legacy(cls, positive: str, negative: str = "") -> ImageCreativePrompt:
        return cls(positive=positive, negative=negative)


class VideoCreativePrompt(_CreativeBase):
    """Canonical timeline/camera-oriented video prompt fields."""

    media: Literal["video"] = "video"
    scene: str = ""
    subject_action: str = ""
    timeline: str = ""
    camera: str = ""
    motion: str = ""
    audio_dialogue: str = ""
    constraints: tuple[str, ...] = Field(default=(), max_length=_MAX_LIST)
    reference_alignment: str = ""

    @field_validator("scene", "subject_action", "timeline", "camera", "motion", "audio_dialogue", "reference_alignment")
    @classmethod
    def text_safe(cls, value: str, info) -> str:
        return _safe_text(value, info.field_name)

    @field_validator("constraints")
    @classmethod
    def constraints_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("video constraints must be unique")
        return tuple(_safe_text(value, "constraints", allow_empty=False) for value in values)

    def compile_provider_prompt(self) -> str:
        labels = (
            ("Scene", self.scene),
            ("Subject action", self.subject_action),
            ("Timeline", self.timeline),
            ("Camera", self.camera),
            ("Motion", self.motion),
            ("Audio/dialogue", self.audio_dialogue),
            ("Reference alignment", self.reference_alignment),
        )
        lines = [f"{label}: {value.strip()}" for label, value in labels if value and value.strip()]
        if self.constraints:
            lines.append("Constraints: " + "; ".join(self.constraints))
        return "\n".join(lines)[:_MAX_TEXT]

    @classmethod
    def from_legacy(cls, prompt: str) -> VideoCreativePrompt:
        return cls(scene=prompt)


CreativePrompt: TypeAlias = ImageCreativePrompt | VideoCreativePrompt


def parse_creative_prompt(media: Literal["image", "video"] | str, value: Any) -> CreativePrompt:
    if isinstance(value, (ImageCreativePrompt, VideoCreativePrompt)):
        if value.media != media:
            raise ValueError("creative prompt media does not match artifact media")
        return value
    if not isinstance(value, Mapping):
        raise TypeError("creative prompt must be an object")
    if media == "image":
        return ImageCreativePrompt.model_validate(value)
    if media == "video":
        return VideoCreativePrompt.model_validate(value)
    raise ValueError("unsupported creative prompt media")


class GenerationReferencePin(BaseModel):
    """Immutable reference binding captured by a Generate operation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_id: str
    checksum: str = Field(pattern=_CHECKSUM_RE.pattern)
    role: str = "reference"
    source_type: Literal["asset", "output_version", "identity_version", "pattern_version", "external"] = "asset"

    @model_validator(mode="before")
    @classmethod
    def accept_source_id_alias(cls, value: Any) -> Any:
        """Normalize the Assistant contract's ``source_id`` spelling."""

        if isinstance(value, Mapping) and "reference_id" not in value and "source_id" in value:
            value = dict(value)
            value["reference_id"] = value.pop("source_id")
        return value

    @field_validator("reference_id")
    @classmethod
    def id_safe(cls, value: str) -> str:
        if not _ID_RE.fullmatch(value):
            raise ValueError("reference_id must be an opaque identifier")
        return value

    @field_validator("role")
    @classmethod
    def role_safe(cls, value: str) -> str:
        if not _FIELD_RE.fullmatch(value):
            raise ValueError("reference role is invalid")
        return value

    @property
    def source_id(self) -> str:
        return self.reference_id


class GenerationPromptPin(BaseModel):
    """Generate-time pin of creative revision and compiled provider input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["assistant_revision", "h3_revision"] = "assistant_revision"
    artifact_id: str | None = None
    revision_id: str
    revision_checksum: str = Field(pattern=_CHECKSUM_RE.pattern)
    media: Literal["image", "video", "h3"]
    canonical_prompt: Any
    compiled_prompt: str = Field(min_length=1, max_length=100_000)
    compiled_negative_prompt: str = Field(default="", max_length=100_000)
    compiled_prompt_checksum: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    settings_checksum: str | None = None
    references: tuple[GenerationReferencePin, ...] = Field(default=(), max_length=64)
    references_checksum: str | None = None
    pinned_at: str | None = None

    @model_validator(mode="before")
    @classmethod
    def parse_typed_prompt(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            payload = dict(value)
            media = payload.get("media")
            canonical = payload.get("canonical_prompt")
            if media == "image" and isinstance(canonical, Mapping):
                payload["canonical_prompt"] = ImageCreativePrompt.model_validate(canonical)
            elif media == "video" and isinstance(canonical, Mapping):
                payload["canonical_prompt"] = VideoCreativePrompt.model_validate(canonical)
            return payload
        return value

    @field_validator("revision_id")
    @classmethod
    def revision_safe(cls, value: str) -> str:
        if not _ID_RE.fullmatch(value):
            raise ValueError("revision_id must be an opaque identifier")
        return value

    @field_validator("settings")
    @classmethod
    def settings_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        # Settings are semantic controls only; provider credentials/graphs are
        # explicitly rejected and values remain JSON-shaped.
        for key in value:
            if not _FIELD_RE.fullmatch(str(key)) or re.search(r"(?:token|secret|password|credential|authorization|api[_-]?key|filesystem|absolute[_-]?path|path|graph)", str(key), re.IGNORECASE):
                raise ValueError("generation settings contain an unsupported field")
        _reject_forbidden_values(value, "generation.settings")
        try:
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("generation settings must be JSON serializable") from exc
        if len(encoded) > _MAX_PIN_SETTINGS_CHARS:
            raise ValueError("generation settings exceed the safety bound")
        return dict(value)

    @model_validator(mode="after")
    def media_and_checksum(self) -> GenerationPromptPin:
        if self.media == "h3" and self.source != "h3_revision":
            raise ValueError("H3 prompt pins require h3_revision source")
        if self.media in {"image", "video"} and self.source != "assistant_revision":
            raise ValueError("image/video prompt pins require assistant_revision source")
        if self.artifact_id is not None and not _ID_RE.fullmatch(self.artifact_id):
            raise ValueError("prompt pin artifact_id must be opaque")
        if self.media in {"image", "video"}:
            if not isinstance(self.canonical_prompt, (ImageCreativePrompt, VideoCreativePrompt)):
                raise ValueError("prompt pin media does not match canonical prompt")
            if self.canonical_prompt.media != self.media:
                raise ValueError("prompt pin media does not match canonical prompt")
        elif not isinstance(self.canonical_prompt, Mapping):
            raise ValueError("H3 prompt pin canonical content must be an object")
        else:
            # H3 keeps its own typed Base/Reference schema. Validate the
            # mapping here so a forged pin cannot smuggle a raw graph or
            # provider-private payload into an immutable manifest.
            from .h3 import H3BaseContent, H3ReferenceContent
            kind = self.canonical_prompt.get("kind")
            h3_model = H3BaseContent if kind == "h3_base" else H3ReferenceContent if kind == "h3_reference" else None
            if h3_model is None:
                raise ValueError("H3 prompt pin canonical content kind is invalid")
            typed_h3 = h3_model.model_validate(self.canonical_prompt)
            h3_payload = typed_h3.model_dump(mode="json")
            _reject_forbidden_values(h3_payload, "prompt_pin.h3")
            object.__setattr__(self, "canonical_prompt", h3_payload)
        # ``revision_checksum`` covers the complete immutable revision
        # envelope (references/settings included), while
        # ``canonical_prompt.checksum`` covers only the media prompt fields.
        # They are intentionally distinct pins.
        if not self.compiled_prompt.strip():
            raise ValueError("compiled provider prompt must not be empty")
        if _FORBIDDEN_VALUE_RE.search(self.compiled_prompt) or _FORBIDDEN_VALUE_RE.search(self.compiled_negative_prompt):
            raise ValueError("compiled provider prompt contains a forbidden value")
        compiled_checksum = canonical_checksum({
            "prompt": self.compiled_prompt,
            "negative_prompt": self.compiled_negative_prompt,
        })
        if self.compiled_prompt_checksum is None:
            object.__setattr__(self, "compiled_prompt_checksum", compiled_checksum)
        elif self.compiled_prompt_checksum != compiled_checksum:
            raise ValueError("compiled provider prompt checksum does not match content")
        settings_checksum = canonical_checksum(self.settings)
        if self.settings_checksum is None:
            object.__setattr__(self, "settings_checksum", settings_checksum)
        elif self.settings_checksum != settings_checksum:
            raise ValueError("generation settings checksum does not match content")
        references_checksum = canonical_checksum([
            item.model_dump(mode="json") for item in self.references
        ])
        if self.references_checksum is None:
            object.__setattr__(self, "references_checksum", references_checksum)
        elif self.references_checksum != references_checksum:
            raise ValueError("generation references checksum does not match content")
        return self

    @property
    def prompt_checksum(self) -> str:
        return canonical_checksum(self.canonical_prompt)


def legacy_prompt_fields(prompt: CreativePrompt) -> dict[str, Any]:
    """Compatibility facade for existing image/video DTOs."""

    if isinstance(prompt, ImageCreativePrompt):
        return {
            "positive": prompt.positive,
            "negative": prompt.negative,
            "subject": prompt.subject,
            "composition": prompt.composition,
            "lighting": prompt.lighting,
            "constraints": list(prompt.constraints),
        }
    return {
        "prompt": prompt.compile_provider_prompt(),
        "scene": prompt.scene,
        "subject_action": prompt.subject_action,
        "timeline": prompt.timeline,
        "camera": prompt.camera,
        "motion": prompt.motion,
        "audio_dialogue": prompt.audio_dialogue,
        "constraints": list(prompt.constraints),
        "reference_alignment": prompt.reference_alignment,
    }


__all__ = [
    "CreativePrompt",
    "GenerationPromptPin",
    "GenerationReferencePin",
    "ImageCreativePrompt",
    "VideoCreativePrompt",
    "canonical_checksum",
    "legacy_prompt_fields",
    "parse_creative_prompt",
]
