"""Server-owned image model/LoRA recommendation resolution.

Recommendations are catalog metadata, never a second execution settings
store.  A resolver receives the immutable recommendation definitions from a
Preset revision and the current server catalog, then returns the effective
settings and prompts together with an audit trace.  The execution projection
intentionally omits public source URLs; the audit projection retains them.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, Literal
from urllib.parse import parse_qsl, urlparse

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

RECOMMENDATION_KIND = "catalog_recommendation"
_RESOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_MODEL_RESOURCE_ID_RE = re.compile(r"^(?:ims|imd|ien|gmd|lmd)_[A-Za-z0-9_-]{8,160}$")
_LORA_RESOURCE_ID_RE = re.compile(r"^wad_[A-Za-z0-9_-]{8,160}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,95}$")
_SECRET_KEY_RE = re.compile(r"(?:token|secret|password|cookie|authorization|api[_-]?key|credential)", re.IGNORECASE)
_SECRET_QUERY_KEY_RE = re.compile(
    r"(?:token|secret|password|cookie|authorization|api[_-]?key|access[_-]?token|private[_-]?key|session|(?:^|[_-])key$|(?:^|[_-])auth(?:entication)?$)",
    re.IGNORECASE,
)
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_PATH_RE = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[/\\])\.\.(?:[/\\]|$))")
_CONTROL_ALIASES = {
    "cfg_scale": "cfg",
    "cfgscale": "cfg",
    "guidance_scale": "cfg",
    "guidance": "cfg",
    "sampler": "sampler_name",
    "samplername": "sampler_name",
    "sampler_name": "sampler_name",
    "scheduler_name": "scheduler",
    "schedulername": "scheduler",
}


class RecommendationValidationError(ValueError):
    """A malformed or unresolvable recommendation request."""

    code = "recommendation_invalid"
    status_code = 422


class RecommendationResourceError(RecommendationValidationError):
    """A resource is absent from, or incompatible with, the server catalog."""

    code = "recommendation_resource_unknown"
    status_code = 422


class RecommendationResourceMismatch(RecommendationResourceError):
    """A preset recommendation points at a different catalog resource."""

    code = "recommendation_resource_mismatch"


class RecommendationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=500)
    setting: str | None = Field(default=None, max_length=96)


class ImageRecommendationProjection(BaseModel):
    """Safe catalog projection for one model or LoRA recommendation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    available: bool = False
    base_model_label: str | None = Field(default=None, max_length=120)
    source_ref: str | None = Field(default=None, max_length=1000)
    resource_id: str | None = Field(default=None, max_length=200)
    revision: str | None = Field(default=None, max_length=200)
    settings: Mapping[str, Any] = Field(default_factory=dict)
    positive_prompt: str = Field(default="", max_length=32_000)
    negative_prompt: str = Field(default="", max_length=32_000)
    default_settings_enabled: bool = False
    default_prompt_enabled: bool = False
    issues: tuple[RecommendationIssue, ...] = ()

    @property
    def recommendation_available(self) -> bool:
        return self.available

    @field_validator("source_ref")
    @classmethod
    def source_ref_safe(cls, value: str | None) -> str | None:
        return _validate_source_ref(value)

    @field_validator("revision", mode="before")
    @classmethod
    def revision_safe(cls, value: Any) -> str | None:
        return _validate_revision(value)

    @field_validator("settings")
    @classmethod
    def settings_safe(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return _copy_json_mapping(value, "recommendation.settings")


class CatalogRecommendationDefinition(BaseModel):
    """One immutable definition stored in Preset metadata.

    ``source_ref`` is deliberately a scalar.  The existing Preset semantic
    validator permits this public page reference while rejecting a nested
    ``url`` transport field.  Source references are carried in audit data,
    never in the worker execution projection.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    kind: Literal["catalog_recommendation"] = RECOMMENDATION_KIND
    resource_kind: Literal["model", "lora"]
    resource_id: str = Field(min_length=1, max_length=200)
    source_ref: str | None = Field(default=None, max_length=1000)
    revision: str | None = Field(
        default=None,
        max_length=200,
        validation_alias=AliasChoices("revision", "recommendation_revision", "source_revision"),
    )
    settings: Mapping[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("settings", "recommend_settings", "recommendation_settings"),
    )
    positive_prompt: str = Field(
        default="",
        max_length=32_000,
        validation_alias=AliasChoices("positive_prompt", "positivePrompt", "prompt"),
    )
    negative_prompt: str = Field(
        default="",
        max_length=32_000,
        validation_alias=AliasChoices("negative_prompt", "negativePrompt"),
    )
    base_model_label: str | None = Field(default=None, max_length=120)
    default_settings_enabled: bool = False
    default_prompt_enabled: bool = False

    @model_validator(mode="before")
    @classmethod
    def reject_alias_conflicts(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        _reject_alias_conflicts(
            value,
            (
                ("revision", ("revision", "recommendation_revision", "source_revision")),
                ("settings", ("settings", "recommend_settings", "recommendation_settings")),
                ("positive_prompt", ("positive_prompt", "positivePrompt", "prompt")),
                ("negative_prompt", ("negative_prompt", "negativePrompt")),
            ),
            "recommendation definition",
        )
        return value

    @field_validator("resource_id")
    @classmethod
    def resource_id_safe(cls, value: str) -> str:
        if not _RESOURCE_ID_RE.fullmatch(value) or _PATH_RE.search(value):
            raise ValueError("recommendation resource_id is invalid")
        return value

    @field_validator("source_ref")
    @classmethod
    def source_ref_safe(cls, value: str | None) -> str | None:
        return _validate_source_ref(value)

    @field_validator("revision", mode="before")
    @classmethod
    def revision_safe(cls, value: Any) -> str | None:
        return _validate_revision(value)

    @field_validator("settings")
    @classmethod
    def settings_safe(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return _copy_json_mapping(value, "recommendation.settings")

    @field_validator("positive_prompt", "negative_prompt")
    @classmethod
    def prompt_safe(cls, value: str) -> str:
        if "\x00" in value or _PATH_RE.search(value):
            raise ValueError("recommendation prompt contains an unsafe value")
        return value

    @model_validator(mode="after")
    def has_recommendation_content(self) -> CatalogRecommendationDefinition:
        if not (self.settings or self.positive_prompt or self.negative_prompt):
            # A source-only row is useful for the browser provenance card but
            # is not an enabled recommendation.
            return self
        return self

    @model_validator(mode="after")
    def resource_kind_matches_id(self) -> CatalogRecommendationDefinition:
        pattern = _MODEL_RESOURCE_ID_RE if self.resource_kind == "model" else _LORA_RESOURCE_ID_RE
        if not pattern.fullmatch(self.resource_id):
            raise ValueError("recommendation resource_id does not match resource_kind")
        return self


class RecommendationResourceRequest(BaseModel):
    """Opaque model/LoRA selection plus independent nullable switches."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    resource_id: str | None = Field(default=None, max_length=200)
    adapter_id: str | None = Field(default=None, max_length=200)
    settings_enabled: bool | None = None
    prompt_enabled: bool | None = None

    @field_validator("resource_id", "adapter_id")
    @classmethod
    def resource_id_safe(cls, value: str | None) -> str | None:
        if value is not None and (not _RESOURCE_ID_RE.fullmatch(value) or _PATH_RE.search(value)):
            raise ValueError("recommendation resource id is invalid")
        return value

    @model_validator(mode="after")
    def require_resource_id(self) -> RecommendationResourceRequest:
        if not self.resource_id and not self.adapter_id:
            raise ValueError("recommendation resource_id is required")
        if self.resource_id and self.adapter_id and self.resource_id != self.adapter_id:
            raise ValueError("resource_id and adapter_id disagree")
        return self

    @property
    def resolved_resource_id(self) -> str:
        return self.resource_id or self.adapter_id or ""


class RecommendationPresetReference(BaseModel):
    """Pinned reference to a recommendation-only Preset revision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_id: str = Field(pattern=r"^pst_[A-Za-z0-9_-]{8,160}$")
    preset_revision: int | None = Field(default=None, ge=1, validation_alias=AliasChoices("preset_revision", "revision"))
    preset_revision_id: str | None = Field(default=None, pattern=r"^psr_[A-Za-z0-9_-]{8,160}$", validation_alias=AliasChoices("preset_revision_id", "revision_id"))
    checksum: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="before")
    @classmethod
    def reject_alias_conflicts(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        _reject_alias_conflicts(
            value,
            (
                ("preset_revision", ("preset_revision", "revision")),
                ("preset_revision_id", ("preset_revision_id", "revision_id")),
            ),
            "recommendation preset reference",
        )
        return value

    @model_validator(mode="after")
    def revision_pin_is_consistent(self) -> RecommendationPresetReference:
        return self


class RecommendationSwitch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    settings_enabled: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("settings_enabled", "settingsEnabled"),
    )
    prompt_enabled: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("prompt_enabled", "promptEnabled"),
    )

    @model_validator(mode="before")
    @classmethod
    def reject_alias_conflicts(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        _reject_alias_conflicts(
            value,
            (
                ("settings_enabled", ("settings_enabled", "settingsEnabled")),
                ("prompt_enabled", ("prompt_enabled", "promptEnabled")),
            ),
            "recommendation switch",
        )
        return value


class RecommendationSwitches(BaseModel):
    """First-class model/LoRA switch envelope for normal generation."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    model: RecommendationSwitch = Field(default_factory=RecommendationSwitch)
    loras: Mapping[str, RecommendationSwitch] = Field(default_factory=dict)

    @field_validator("loras")
    @classmethod
    def loras_safe(cls, value: Mapping[str, RecommendationSwitch]) -> Mapping[str, RecommendationSwitch]:
        if len(value) > 4:
            raise ValueError("recommendation LoRA switches exceed the image limit")
        if any(not re.fullmatch(r"^wad_[A-Za-z0-9_-]{8,160}$", str(resource_id)) for resource_id in value):
            raise ValueError("recommendation LoRA switch resource id is invalid")
        return dict(value)


class RecommendationIgnoredSetting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=96)
    value: Any = None
    code: str = Field(min_length=1, max_length=80)
    reason: str = Field(min_length=1, max_length=500)


class RecommendationTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    order: int = Field(ge=0)
    resource_kind: Literal["model", "lora"]
    resource_id: str
    revision: str | None = None
    source_ref: str | None = None
    settings_enabled: bool | None = None
    prompt_enabled: bool | None = None
    effective_settings_enabled: bool = False
    effective_prompt_enabled: bool = False
    settings_applied: Mapping[str, Any] = Field(default_factory=dict)
    positive_overlay: str = ""
    negative_overlay: str = ""
    ignored_settings: tuple[RecommendationIgnoredSetting, ...] = ()
    ignored_reasons: tuple[str, ...] = ()

    @field_validator("resource_id")
    @classmethod
    def resource_id_safe(cls, value: str) -> str:
        if not _RESOURCE_ID_RE.fullmatch(value) or _PATH_RE.search(value):
            raise ValueError("recommendation trace resource id is invalid")
        return value

    @field_validator("source_ref")
    @classmethod
    def source_ref_safe(cls, value: str | None) -> str | None:
        return _validate_source_ref(value)

    @field_validator("revision", mode="before")
    @classmethod
    def revision_safe(cls, value: Any) -> str | None:
        return _validate_revision(value)


class RecommendationConflict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=96)
    previous_resource_kind: Literal["model", "lora"]
    previous_resource_id: str
    previous_value: Any = None
    winner_resource_kind: Literal["model", "lora"]
    winner_resource_id: str
    winner_value: Any = None
    reason: str = "later recommendation wins"


class ResolvedImageRecommendations(BaseModel):
    """Effective values plus audit information for one generation request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    actual_settings: Mapping[str, Any] = Field(default_factory=dict)
    positive_prompt: str = ""
    negative_prompt: str = ""
    draft_positive_prompt: str = ""
    draft_negative_prompt: str = ""
    model_switch: RecommendationSwitch = Field(default_factory=RecommendationSwitch)
    lora_switches: tuple[RecommendationResourceRequest, ...] = ()
    trace: tuple[RecommendationTrace, ...] = ()
    conflicts: tuple[RecommendationConflict, ...] = ()

    @property
    def effective_settings(self) -> Mapping[str, Any]:
        return self.actual_settings

    @property
    def generation_settings(self) -> Mapping[str, Any]:
        return self.actual_settings

    @property
    def actual_positive_prompt(self) -> str:
        return self.positive_prompt

    @property
    def actual_negative_prompt(self) -> str:
        return self.negative_prompt

    def audit_payload(self) -> dict[str, Any]:
        """Return a JSON-safe projection retaining recommendation provenance."""

        return self.model_dump(mode="json")

    def execution_payload(self) -> dict[str, Any]:
        """Return the worker-safe projection with no public source URL."""

        payload = {
            "model_id": self.model_id,
            "generation_settings": deepcopy(dict(self.actual_settings)),
            "positive_prompt": self.positive_prompt,
            "negative_prompt": self.negative_prompt,
            "recommendation_switches": {
                "model": self.model_switch.model_dump(mode="json"),
                "loras": [item.model_dump(mode="json") for item in self.lora_switches],
            },
            "recommendation_trace": [
                {
                    "resource_kind": item.resource_kind,
                    "resource_id": item.resource_id,
                    "revision": item.revision,
                    "settings_enabled": item.settings_enabled,
                    "prompt_enabled": item.prompt_enabled,
                    "effective_settings_enabled": item.effective_settings_enabled,
                    "effective_prompt_enabled": item.effective_prompt_enabled,
                    "settings_applied": dict(item.settings_applied),
                    "ignored_reasons": list(item.ignored_reasons),
                }
                for item in self.trace
            ],
        }
        return payload


class ImageRecommendationResolveRequest(BaseModel):
    """HTTP input. Recommendation values cannot be supplied by this DTO."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    preset_id: str | None = Field(default=None, pattern=r"^pst_[A-Za-z0-9_-]{8,160}$")
    preset_revision: int | None = Field(default=None, ge=1, validation_alias=AliasChoices("preset_revision", "revision"))
    preset_revision_id: str | None = Field(default=None, pattern=r"^psr_[A-Za-z0-9_-]{8,160}$", validation_alias=AliasChoices("preset_revision_id", "revision_id"))
    recommendation_preset_refs: tuple[RecommendationPresetReference, ...] = Field(default=(), max_length=64)
    model_id: str | None = Field(default=None, max_length=200)
    image_model_selection_id: str | None = Field(default=None, max_length=200)
    model_settings_enabled: bool | None = None
    model_prompt_enabled: bool | None = None
    loras: tuple[RecommendationResourceRequest, ...] = Field(default=(), max_length=4)
    generation_settings: Mapping[str, Any] | None = Field(default=None, validation_alias=AliasChoices("generation_settings", "settings"))
    positive_prompt: str | None = Field(default=None, validation_alias=AliasChoices("positive_prompt", "prompt"), max_length=32_000)
    negative_prompt: str | None = Field(default=None, max_length=32_000)

    @model_validator(mode="before")
    @classmethod
    def reject_alias_conflicts(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        _reject_alias_conflicts(
            value,
            (
                ("preset_revision", ("preset_revision", "revision")),
                ("preset_revision_id", ("preset_revision_id", "revision_id")),
                ("generation_settings", ("generation_settings", "settings")),
                ("positive_prompt", ("positive_prompt", "prompt")),
            ),
            "image recommendation request",
        )
        return value

    @model_validator(mode="after")
    def pin_is_consistent(self) -> ImageRecommendationResolveRequest:
        if self.preset_revision is not None and self.preset_revision_id is not None:
            raise ValueError("preset_revision and preset_revision_id are mutually exclusive")
        if self.model_id and self.image_model_selection_id and self.model_id != self.image_model_selection_id:
            raise ValueError("model_id and image_model_selection_id disagree")
        if self.preset_id is None and (self.preset_revision is not None or self.preset_revision_id is not None):
            raise ValueError("base preset revision requires preset_id")
        if self.preset_id is None and not self.recommendation_preset_refs and self.selected_model_id is None:
            raise ValueError("an image model or Preset is required")
        return self

    @field_validator("model_id", "image_model_selection_id")
    @classmethod
    def model_id_safe(cls, value: str | None) -> str | None:
        if value is not None and (not _RESOURCE_ID_RE.fullmatch(value) or _PATH_RE.search(value)):
            raise ValueError("image model id is invalid")
        return value

    @field_validator("generation_settings")
    @classmethod
    def settings_safe(cls, value: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
        return None if value is None else _copy_json_mapping(value, "generation_settings")

    @field_validator("positive_prompt", "negative_prompt")
    @classmethod
    def prompt_safe(cls, value: str | None) -> str | None:
        if value is not None and ("\x00" in value or _PATH_RE.search(value)):
            raise ValueError("prompt contains an unsafe value")
        return value

    @property
    def selected_model_id(self) -> str | None:
        return self.model_id or self.image_model_selection_id


def _validate_revision(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("recommendation revision is invalid")
    text = str(value).strip()
    if not text or not _REVISION_RE.fullmatch(text) or _PATH_RE.search(text) or _SECRET_KEY_RE.search(text):
        raise ValueError("recommendation revision is unsafe")
    return text


def _reject_alias_conflicts(
    value: Mapping[str, Any],
    groups: Sequence[tuple[str, Sequence[str]]],
    context: str,
) -> None:
    """Reject duplicate wire aliases before Pydantic silently picks one."""

    for canonical, aliases in groups:
        present = [key for key in aliases if key in value]
        if len(present) > 1:
            raise ValueError(f"{context} contains conflicting aliases for {canonical}")


def _validate_source_ref(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 1000 or "\x00" in value:
        raise ValueError("recommendation source_ref is invalid")
    parsed = urlparse(value)
    if parsed.scheme.casefold() not in {"http", "https"} or not parsed.netloc:
        raise ValueError("recommendation source_ref must be a public HTTP URL")
    try:
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("recommendation source_ref must not contain credentials")
        hostname = parsed.hostname
        if not hostname or hostname.casefold() in {"localhost", "localhost.localdomain"}:
            raise ValueError("recommendation source_ref host is not public")
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            address = None
        if address is not None and (address.is_private or address.is_loopback or address.is_link_local or address.is_reserved or address.is_multicast):
            raise ValueError("recommendation source_ref host is not public")
        # Accessing ``port`` validates malformed numeric ports while keeping
        # ordinary public HTTP(S) ports, including explicit :443, legal.
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("recommendation source_ref URL is invalid") from exc
    if any(_SECRET_QUERY_KEY_RE.search(key) for key, _ in parse_qsl(parsed.query, keep_blank_values=True)) or any(_SECRET_QUERY_KEY_RE.search(key) for key, _ in parse_qsl(parsed.fragment, keep_blank_values=True)):
        raise ValueError("recommendation source_ref query contains a credential")
    return value.strip()


def _copy_json_value(value: Any, path: str, *, depth: int = 0) -> Any:
    if depth > 8:
        raise ValueError(f"{path} is too deeply nested")
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and ("\x00" in value or _PATH_RE.search(value)):
            raise ValueError(f"{path} contains an unsafe path")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        return value
    if isinstance(value, Mapping):
        if len(value) > 128:
            raise ValueError(f"{path} has too many keys")
        output: dict[str, Any] = {}
        for raw_key, child in value.items():
            key = str(raw_key)
            if not _SAFE_KEY_RE.fullmatch(key) or _SECRET_KEY_RE.search(key):
                raise ValueError(f"{path} has an unsafe key")
            output[key] = _copy_json_value(child, f"{path}.{key}", depth=depth + 1)
        return output
    if isinstance(value, (list, tuple)):
        if len(value) > 256:
            raise ValueError(f"{path} has too many values")
        return [_copy_json_value(child, f"{path}[]", depth=depth + 1) for child in value]
    raise ValueError(f"{path} must be JSON data")


def _copy_json_mapping(value: Mapping[str, Any], path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be an object")
    copied = _copy_json_value(value, path)
    if not isinstance(copied, dict):  # pragma: no cover - guarded above
        raise TypeError(f"{path} must be an object")
    return copied


def _normalise_definition(raw: CatalogRecommendationDefinition | Mapping[str, Any]) -> CatalogRecommendationDefinition:
    if isinstance(raw, CatalogRecommendationDefinition):
        return raw
    if not isinstance(raw, Mapping):
        raise RecommendationValidationError("recommendation definition must be an object")
    data = dict(raw)
    try:
        _reject_alias_conflicts(
            data,
            (
                ("resource_id", ("resource_id", "resourceId", "adapter_id", "model_id")),
                ("resource_kind", ("resource_kind", "resourceKind")),
            ),
            "recommendation definition",
        )
    except ValueError as exc:
        raise RecommendationValidationError("recommendation definition contains conflicting aliases") from exc
    # Sidecar and persisted metadata use both camelCase and snake_case.  The
    # typed definition remains the one canonical internal shape.
    if "kind" not in data:
        data["kind"] = RECOMMENDATION_KIND
    if "resource_id" not in data:
        data["resource_id"] = data.get("resourceId") or data.get("adapter_id") or data.get("model_id")
    if "resource_kind" not in data:
        data["resource_kind"] = data.get("resourceKind")
    try:
        return CatalogRecommendationDefinition.model_validate(data)
    except Exception as exc:
        raise RecommendationValidationError("recommendation definition is invalid") from exc


def recommendation_definitions_from_metadata(metadata: Mapping[str, Any] | None) -> tuple[CatalogRecommendationDefinition, ...]:
    """Extract catalog definitions from the existing Preset metadata field."""

    if not isinstance(metadata, Mapping):
        return ()
    candidates: Any = None
    if metadata.get("kind") == RECOMMENDATION_KIND and metadata.get("resource_kind"):
        candidates = (metadata,)
    else:
        for key in ("catalog_recommendations", "catalogRecommendations", "recommendations"):
            if key in metadata:
                candidates = metadata[key]
                break
    if candidates is None:
        return ()
    if isinstance(candidates, Mapping):
        # A keyed map is accepted for migration-friendly metadata, while a
        # single definition is still recognized by its required fields.
        if "resource_kind" in candidates or "resourceKind" in candidates:
            candidates = (candidates,)
        else:
            candidates = tuple(candidates.values())
    if isinstance(candidates, (str, bytes, bytearray)) or not isinstance(candidates, Sequence):
        raise RecommendationValidationError("catalog recommendations must be an array")
    output: list[CatalogRecommendationDefinition] = []
    seen: set[tuple[str, str]] = set()
    for raw in candidates:
        definition = _normalise_definition(raw)
        key = (definition.resource_kind, definition.resource_id)
        if key in seen:
            raise RecommendationValidationError("duplicate catalog recommendation resource")
        seen.add(key)
        output.append(definition)
    return tuple(output)


def recommendation_projection(
    definition: CatalogRecommendationDefinition | Mapping[str, Any] | None,
    *,
    base_model_label: str | None = None,
) -> ImageRecommendationProjection:
    """Build a safe catalog projection without exposing local metadata paths."""

    if definition is None:
        return ImageRecommendationProjection(base_model_label=base_model_label)
    typed = _normalise_definition(definition)
    available = bool(typed.settings or typed.positive_prompt or typed.negative_prompt)
    return ImageRecommendationProjection(
        available=available,
        base_model_label=typed.base_model_label or base_model_label,
        source_ref=typed.source_ref,
        resource_id=typed.resource_id,
        revision=typed.revision,
        settings=dict(typed.settings),
        positive_prompt=typed.positive_prompt,
        negative_prompt=typed.negative_prompt,
        default_settings_enabled=typed.default_settings_enabled,
        default_prompt_enabled=typed.default_prompt_enabled,
    )


def _mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    return value if isinstance(value, Mapping) else None


def _catalog_snapshot(catalog: Any) -> Any:
    if catalog is None:
        return None
    snapshot = getattr(catalog, "snapshot", None)
    if callable(snapshot):
        return snapshot()
    return catalog


def _catalog_rows(catalog: Any, key: str) -> tuple[Any, ...]:
    snapshot = _catalog_snapshot(catalog)
    if snapshot is None:
        return ()
    if isinstance(snapshot, Mapping):
        raw = snapshot.get(key, ())
    else:
        raw = getattr(snapshot, key, ())
    return tuple(raw or ())


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, BaseModel):
        return getattr(row, key, default)
    if isinstance(row, Mapping):
        return row.get(key, default)
    return default


def _find_model_row(catalog: Any, model_id: str) -> Any | None:
    rows = (*_catalog_rows(catalog, "selections"), *_catalog_rows(catalog, "models"))
    for row in rows:
        if model_id in {
            str(_row_value(row, "image_model_selection_id", "")),
            str(_row_value(row, "selection_id", "")),
            str(_row_value(row, "model_id", "")),
        }:
            return row
    return None


def _find_lora_option(row: Any, adapter_id: str) -> Any | None:
    for option in _row_value(row, "lora_options", ()) or ():
        if adapter_id == str(_row_value(option, "adapter_id", "")):
            return option
    return None


def canonical_catalog_resource_id(catalog: Any, resource_kind: str, resource_id: str) -> str:
    """Return the catalog canonical identity used for multi-Preset dedupe."""

    if resource_kind != "model":
        return resource_id
    row = _find_model_row(catalog, resource_id)
    if row is None:
        return resource_id
    return str(_row_value(row, "model_id", resource_id))


def _catalog_controls(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    controls = _row_value(row, "controls", None)
    if controls is None:
        return {}
    output: dict[str, Any] = {}
    for control in controls or ():
        key = str(_row_value(control, "control_id", _row_value(control, "key", "")))
        if key:
            output[key] = control
    return output


def _control_option(control: Any, value: Any) -> tuple[bool, Any]:
    if _row_value(control, "available", True) is False or _row_value(control, "enabled", True) is False:
        return False, value
    control_type = str(_row_value(control, "control_type", _row_value(control, "kind", "")))
    if control_type != "select":
        if control_type in {"number", "range"}:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                return False, value
            minimum = _row_value(control, "minimum", _row_value(control, "min", None))
            maximum = _row_value(control, "maximum", _row_value(control, "max", None))
            step = _row_value(control, "step", None)
            try:
                if minimum is not None and float(value) < float(minimum):
                    return False, value
                if maximum is not None and float(value) > float(maximum):
                    return False, value
                step_float = float(step) if step is not None else None
            except (TypeError, ValueError):
                return False, value
            if step_float is not None and step_float > 0:
                origin = float(minimum or 0)
                if not math.isclose((float(value) - origin) / step_float, round((float(value) - origin) / step_float), rel_tol=0, abs_tol=1e-7):
                    return False, value
            if control_type == "integer" and type(value) is not int:
                return False, value
            return True, value
        if control_type == "integer":
            if type(value) is not int:
                return False, value
            minimum = _row_value(control, "minimum", _row_value(control, "min", None))
            maximum = _row_value(control, "maximum", _row_value(control, "max", None))
            step = _row_value(control, "step", None)
            try:
                valid = (minimum is None or value >= minimum) and (maximum is None or value <= maximum)
                step_float = float(step) if step is not None else None
            except (TypeError, ValueError):
                return False, value
            if valid and step_float is not None and step_float > 0:
                origin = int(minimum or 0)
                valid = (value - origin) % int(step_float) == 0 if step_float.is_integer() else math.isclose((value - origin) / step_float, round((value - origin) / step_float), rel_tol=0, abs_tol=1e-7)
            return valid, value
        if control_type == "boolean":
            return isinstance(value, bool), value
        if control_type in {"text", "textarea", "asset"}:
            return isinstance(value, str), value
        return False, value
    options = _row_value(control, "options", ()) or ()
    for option in options:
        option_id = _row_value(option, "option_id", _row_value(option, "id", None))
        label = _row_value(option, "label", option_id)
        if _row_value(option, "available", True) is False or _row_value(option, "enabled", True) is False:
            continue
        if value == option_id or value == label:
            # Generation settings use semantic labels (the same shape as the
            # catalog defaults), not opaque option IDs.
            return True, label
    return False, value


def _setting_key(raw_key: str) -> str:
    return _CONTROL_ALIASES.get(raw_key, raw_key)


def _append_overlay(base: str, overlay: str) -> str:
    if not overlay:
        return base
    if not base:
        return overlay
    return f"{base}\n{overlay}"


def _switch_enabled(requested: bool | None, definition: CatalogRecommendationDefinition, *, channel: Literal["settings", "prompt"]) -> bool:
    if requested is not None:
        return requested
    # Preserve historical model defaults when a catalog explicitly carries
    # such a flag. New LoRA recommendations remain opt-in when omitted.
    if definition.resource_kind == "model":
        return definition.default_settings_enabled if channel == "settings" else definition.default_prompt_enabled
    return False


def _resource_request(value: RecommendationResourceRequest | Mapping[str, Any] | str) -> RecommendationResourceRequest:
    if isinstance(value, RecommendationResourceRequest):
        return value
    if isinstance(value, str):
        return RecommendationResourceRequest(resource_id=value)
    try:
        return RecommendationResourceRequest.model_validate(value)
    except Exception as exc:
        raise RecommendationValidationError("recommendation resource selection is invalid") from exc


def resolve_image_recommendations(
    *,
    model_id: str | None = None,
    image_model_selection_id: str | None = None,
    selected_loras: Sequence[RecommendationResourceRequest | Mapping[str, Any] | str] = (),
    loras: Sequence[RecommendationResourceRequest | Mapping[str, Any] | str] | None = None,
    generation_settings: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
    positive_prompt: str = "",
    negative_prompt: str = "",
    model_settings_enabled: bool | None = None,
    model_prompt_enabled: bool | None = None,
    recommendations: Sequence[CatalogRecommendationDefinition | Mapping[str, Any]] = (),
    catalog: Any = None,
) -> ResolvedImageRecommendations:
    """Resolve model then selected-LoRA recommendations in order.

    The function has no persistence or provider side effects. It rejects
    unknown/mismatched catalog resources, applies only controls declared by
    the selected catalog row, and reports ignored controls in the trace.
    """

    selected_model_id = model_id or image_model_selection_id
    if not selected_model_id:
        raise RecommendationValidationError("image model selection is required")
    if model_id and image_model_selection_id and model_id != image_model_selection_id:
        raise RecommendationResourceMismatch("model_id and image_model_selection_id disagree")
    lora_values = loras if loras is not None else selected_loras
    lora_requests = tuple(_resource_request(item) for item in lora_values)
    actual = _copy_json_mapping(generation_settings if generation_settings is not None else settings or {}, "generation_settings")
    draft_positive = positive_prompt
    draft_negative = negative_prompt
    if not isinstance(draft_positive, str) or not isinstance(draft_negative, str):
        raise RecommendationValidationError("prompts must be strings")

    definitions = tuple(_normalise_definition(item) for item in recommendations)
    if definitions and catalog is None:
        raise RecommendationResourceError("server image catalog is required to resolve recommendations")

    model_row = _find_model_row(catalog, selected_model_id) if catalog is not None else None
    if catalog is not None and model_row is None:
        raise RecommendationResourceError("image model selection is not in the server catalog")
    if catalog is not None:
        for request in lora_requests:
            if _find_lora_option(model_row, request.resolved_resource_id) is None:
                raise RecommendationResourceMismatch("LoRA is not compatible with the selected image model")

    model_aliases = {selected_model_id}
    if model_row is not None:
        model_aliases.update(
            str(_row_value(model_row, key, ""))
            for key in ("image_model_selection_id", "selection_id", "model_id")
            if _row_value(model_row, key, None)
        )
    model_definitions = [item for item in definitions if item.resource_kind == "model"]
    # A model definition for another resource is an explicit mismatch rather
    # than a silent fallback to a different catalog entry.
    if any(item.resource_id not in model_aliases for item in model_definitions):
        raise RecommendationResourceMismatch("preset model recommendation does not match selected model")
    model_definition = model_definitions[0] if model_definitions else None
    if len(model_definitions) > 1:
        comparable = [item.model_dump(mode="python", exclude={"resource_id"}) for item in model_definitions]
        if any(item != comparable[0] for item in comparable[1:]):
            raise RecommendationResourceMismatch("multiple model recommendations disagree for the selected model")

    trace: list[RecommendationTrace] = []
    conflicts: list[RecommendationConflict] = []
    previous_recommendations: dict[str, tuple[str, str, Any]] = {}

    def apply_resource(
        definition: CatalogRecommendationDefinition | None,
        *,
        request: RecommendationResourceRequest,
        resource_kind: Literal["model", "lora"],
        resource_id: str,
        row: Any,
        order: int,
    ) -> None:
        nonlocal actual, positive_prompt, negative_prompt
        if definition is None:
            trace.append(
                RecommendationTrace(
                    order=order,
                    resource_kind=resource_kind,
                    resource_id=resource_id,
                    settings_enabled=request.settings_enabled,
                    prompt_enabled=request.prompt_enabled,
                    effective_settings_enabled=False,
                    effective_prompt_enabled=False,
                    ignored_reasons=("recommendation_unavailable",),
                )
            )
            return
        settings_enabled = _switch_enabled(request.settings_enabled, definition, channel="settings")
        prompt_enabled = _switch_enabled(request.prompt_enabled, definition, channel="prompt")
        controls = _catalog_controls(row)
        applied: dict[str, Any] = {}
        ignored: list[RecommendationIgnoredSetting] = []
        reasons: list[str] = []
        if settings_enabled:
            for raw_key, raw_value in definition.settings.items():
                raw_key_text = str(raw_key)
                if resource_kind == "lora" and raw_key_text in {"strength", "lora_strength"}:
                    key = f"lora_{order}_strength"
                    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)) or not math.isfinite(float(raw_value)) or not -2 <= float(raw_value) <= 2:
                        ignored.append(RecommendationIgnoredSetting(key=key, value=raw_value, code="unsupported_setting", reason="LoRA strength is outside the supported -2..2 range"))
                        reasons.append(f"unsupported_setting:{key}")
                        continue
                    actual[key] = deepcopy(raw_value)
                    applied[key] = deepcopy(raw_value)
                    previous_recommendations[key] = (resource_kind, resource_id, deepcopy(raw_value))
                    continue
                key = _setting_key(raw_key_text)
                control = controls.get(key) if controls is not None else None
                if controls is not None and control is None:
                    ignored.append(RecommendationIgnoredSetting(key=key, value=raw_value, code="unsupported_setting", reason="catalog control is not declared for the selected model"))
                    reasons.append(f"unsupported_setting:{key}")
                    continue
                accepted, value = _control_option(control, raw_value) if control is not None else (True, raw_value)
                if not accepted:
                    ignored.append(RecommendationIgnoredSetting(key=key, value=raw_value, code="unsupported_option", reason="catalog control does not expose this option"))
                    reasons.append(f"unsupported_option:{key}")
                    continue
                previous = previous_recommendations.get(key)
                if previous is not None and previous[2] != value:
                    conflicts.append(
                        RecommendationConflict(
                            key=key,
                            previous_resource_kind=previous[0],
                            previous_resource_id=previous[1],
                            previous_value=previous[2],
                            winner_resource_kind=resource_kind,
                            winner_resource_id=resource_id,
                            winner_value=value,
                        )
                    )
                actual[key] = deepcopy(value)
                applied[key] = deepcopy(value)
                previous_recommendations[key] = (resource_kind, resource_id, deepcopy(value))
        elif definition.settings:
            reasons.append("settings_disabled")
        if prompt_enabled:
            if definition.positive_prompt:
                positive_prompt = _append_overlay(positive_prompt, definition.positive_prompt)
            if definition.negative_prompt:
                negative_prompt = _append_overlay(negative_prompt, definition.negative_prompt)
        elif definition.positive_prompt or definition.negative_prompt:
            reasons.append("prompt_disabled")
        trace.append(
            RecommendationTrace(
                order=order,
                resource_kind=resource_kind,
                resource_id=resource_id,
                revision=definition.revision,
                source_ref=definition.source_ref,
                settings_enabled=request.settings_enabled,
                prompt_enabled=request.prompt_enabled,
                effective_settings_enabled=settings_enabled,
                effective_prompt_enabled=prompt_enabled,
                settings_applied=applied,
                positive_overlay=definition.positive_prompt if prompt_enabled else "",
                negative_overlay=definition.negative_prompt if prompt_enabled else "",
                ignored_settings=tuple(ignored),
                ignored_reasons=tuple(dict.fromkeys(reasons)),
            )
        )

    model_request = RecommendationResourceRequest(
        resource_id=selected_model_id,
        settings_enabled=model_settings_enabled,
        prompt_enabled=model_prompt_enabled,
    )
    apply_resource(
        model_definition,
        request=model_request,
        resource_kind="model",
        resource_id=selected_model_id,
        row=model_row,
        order=0,
    )

    for index, request in enumerate(lora_requests, start=1):
        resource_id = request.resolved_resource_id
        definition = next(
            (item for item in definitions if item.resource_kind == "lora" and item.resource_id == resource_id),
            None,
        )
        lora_definition_ids = {
            item.resource_id
            for item in definitions
            if item.resource_kind == "lora"
        }
        if catalog is None and lora_definition_ids and resource_id not in lora_definition_ids:
            raise RecommendationResourceMismatch("preset LoRA recommendation does not match selected LoRA")
        apply_resource(
            definition,
            request=request,
            resource_kind="lora",
            resource_id=resource_id,
            row=model_row,
            order=index,
        )

    selected_lora_ids = {request.resolved_resource_id for request in lora_requests}
    mismatched_lora_definitions = {
        item.resource_id
        for item in definitions
        if item.resource_kind == "lora" and item.resource_id not in selected_lora_ids
    }
    if selected_lora_ids and mismatched_lora_definitions:
        raise RecommendationResourceMismatch("preset LoRA recommendation does not match selected LoRA")

    return ResolvedImageRecommendations(
        model_id=selected_model_id,
        actual_settings=actual,
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        draft_positive_prompt=draft_positive,
        draft_negative_prompt=draft_negative,
        model_switch=RecommendationSwitch(
            settings_enabled=model_settings_enabled,
            prompt_enabled=model_prompt_enabled,
        ),
        lora_switches=lora_requests,
        trace=tuple(trace),
        conflicts=tuple(conflicts),
    )


# Short aliases make the pure contract convenient for worker adapters and
# preserve a stable name if callers call this feature simply "resolve".
resolve_recommendations = resolve_image_recommendations
RecommendationDefinition = CatalogRecommendationDefinition
RecommendationResolution = ResolvedImageRecommendations


__all__ = [
    "RECOMMENDATION_KIND",
    "CatalogRecommendationDefinition",
    "ImageRecommendationProjection",
    "ImageRecommendationResolveRequest",
    "RecommendationConflict",
    "RecommendationDefinition",
    "RecommendationIgnoredSetting",
    "RecommendationIssue",
    "RecommendationPresetReference",
    "RecommendationResolution",
    "RecommendationResourceError",
    "RecommendationResourceMismatch",
    "RecommendationResourceRequest",
    "RecommendationSwitch",
    "RecommendationSwitches",
    "RecommendationTrace",
    "RecommendationValidationError",
    "ResolvedImageRecommendations",
    "canonical_catalog_resource_id",
    "recommendation_definitions_from_metadata",
    "recommendation_projection",
    "resolve_image_recommendations",
    "resolve_recommendations",
]
