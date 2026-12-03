"""Generic user-owned Preset domain.

A preset is a small, provider-neutral layer over the existing Generation
Studio execution contract. It never owns a run, asset, or CAS blob: prompt,
image/generation controls, and attachment references are captured as an
immutable revision and are resolved only when a caller submits a
Scenario/Run.

The pure in-memory service is useful to fake HTTP tests and local clients.
Production code can provide a durable adapter with the same protocol without
duplicating merge and ACL rules.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain import DomainError, MembershipRole, ScopeContext, ScopeViolation, opaque_id


PRESET_ID_RE = re.compile(r"^pst_[A-Za-z0-9_-]{8,160}$")
PRESET_REVISION_ID_RE = re.compile(r"^psr_[A-Za-z0-9_-]{8,160}$")
ASSET_ID_RE = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
OUTPUT_VERSION_ID_RE = re.compile(r"^outv_[A-Za-z0-9_-]{8,160}$")
MAX_PRESET_NAME = 160
MAX_PROMPT_BYTES = 100_000
MAX_SETTINGS_KEYS = 128
MAX_ATTACHMENTS = 128
MAX_STACK_LAYERS = 64

_SECRET_KEY_RE = re.compile(r"(?:token|secret|password|cookie|authorization|api[_-]?key|credential)", re.I)
# Presets are semantic user settings, never provider/workflow transport.
# Keep model/model_family and ordinary sampler/size keys valid while rejecting
# raw graph payloads, runtime commands, endpoints, and filesystem references
# even when a non-browser client calls the API directly.
_FORBIDDEN_SEMANTIC_KEY_RE = re.compile(
    r"(?:^|[_-])(?:raw|graph|workflow|checkpoint|ckpt|filesystem|runtime|executable|command|endpoint|url|host|path)(?:$|[_-])|provider[_-]?(?:payload|request|response|config)|(?:^|[_-])provider(?:$|[_-])",
    re.I,
)
_PATH_RE = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$))")
_MODEL_KEY_RE = re.compile(
    r"(?:^|[_-])(?:model|model_id|modelId|image_model|image_model_id|image_model_selection_id|selection_id)(?:$|[_-])",
    re.I,
)


class PresetError(DomainError):
    """Base class for expected Preset failures."""


class PresetNotFound(PresetError):
    """The preset is absent or outside the caller's scope."""


class PresetAccessDenied(PresetError):
    """The principal may not read or mutate the preset."""


class PresetRevisionConflict(PresetError):
    """An optimistic-concurrency revision pin is stale."""


class PresetModelConflict(PresetError):
    """A stack contains incompatible model selections; resolution fails closed."""

    fail_closed = True


class PresetValidationError(PresetError, ValueError):
    """Preset payload or patch is malformed or unsafe."""


class PresetAttachment(BaseModel):
    """Reference to an existing Asset or OutputVersion.

    Binary bytes are not accepted. Uploads continue through the existing CAS
    route and only its opaque id/checksum is stored in a preset revision.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str | None = None
    output_version_id: str | None = None
    checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    role: str | None = Field(default=None, max_length=80)
    label: str | None = Field(default=None, max_length=160)
    kind: str | None = Field(default=None, max_length=32)
    weight: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_source(self) -> "PresetAttachment":
        if self.asset_id is None and self.output_version_id is None and self.checksum is None:
            raise ValueError("attachment requires asset_id, output_version_id, or checksum")
        if self.asset_id is not None and not ASSET_ID_RE.fullmatch(self.asset_id):
            raise ValueError("attachment asset_id is not an opaque Asset id")
        if self.output_version_id is not None and not OUTPUT_VERSION_ID_RE.fullmatch(self.output_version_id):
            raise ValueError("attachment output_version_id is not an opaque OutputVersion id")
        for key, value in self.model_dump(mode="python").items():
            if isinstance(value, str) and (_PATH_RE.search(value) or "\x00" in value):
                raise ValueError(f"attachment {key} is unsafe")
        return self

    @property
    def identity(self) -> str:
        """Stable dedupe key, preferring the strongest server-issued ref."""

        return self.asset_id or self.output_version_id or f"sha256:{self.checksum}"


class PresetCreate(BaseModel):
    """Validated creation payload."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=MAX_PRESET_NAME)
    description: str = Field(default="", max_length=500)
    prompt: Any = ""
    image_settings: dict[str, Any] = Field(default_factory=dict, max_length=MAX_SETTINGS_KEYS)
    generation_settings: dict[str, Any] = Field(default_factory=dict, max_length=MAX_SETTINGS_KEYS)
    attachments: list[PresetAttachment | str] = Field(default_factory=list, max_length=MAX_ATTACHMENTS)
    model_id: str | None = Field(default=None, max_length=160)
    model_family: str | None = Field(default=None, max_length=160)
    metadata: dict[str, Any] = Field(default_factory=dict, max_length=MAX_SETTINGS_KEYS)

    @field_validator("name", "description")
    @classmethod
    def trim_text(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_payload(self) -> "PresetCreate":
        if not self.name:
            raise ValueError("preset name cannot be empty")
        _validate_safe_payload(self.model_dump(mode="python"), "preset")
        _validate_setting_tree(self.image_settings, "image_settings")
        _validate_setting_tree(self.generation_settings, "generation_settings")
        _validate_setting_tree(self.metadata, "metadata")
        _validate_recommendation_metadata(self.metadata)
        object.__setattr__(self, "attachments", _dedupe_attachments(self.attachments))
        return self


class PresetPatch(BaseModel):
    """Sparse update. Omitted fields remain unchanged."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=MAX_PRESET_NAME)
    description: str | None = Field(default=None, max_length=500)
    prompt: Any = None
    image_settings: dict[str, Any] | None = Field(default=None, max_length=MAX_SETTINGS_KEYS)
    generation_settings: dict[str, Any] | None = Field(default=None, max_length=MAX_SETTINGS_KEYS)
    attachments: Any = None
    model_id: str | None = Field(default=None, max_length=160)
    model_family: str | None = Field(default=None, max_length=160)
    metadata: dict[str, Any] | None = Field(default=None, max_length=MAX_SETTINGS_KEYS)

    @field_validator("name", "description")
    @classmethod
    def trim_optional_text(cls, value: str | None) -> str | None:
        return None if value is None else value.strip()

    def supplied(self, field: str) -> bool:
        return field in self.model_fields_set

    @model_validator(mode="after")
    def validate_patch_payload(self) -> "PresetPatch":
        raw = self.model_dump(mode="python", exclude_unset=True)
        if self.supplied("name") and not self.name:
            raise ValueError("preset name cannot be empty")
        _validate_safe_payload(raw, "preset.patch")
        for field in ("image_settings", "generation_settings", "metadata"):
            value = getattr(self, field)
            if value is not None:
                _validate_setting_tree(value, field)
        if self.metadata is not None:
            _validate_recommendation_metadata(self.metadata)
        if self.supplied("attachments") and self.attachments is not None:
            _validate_attachment_patch(self.attachments)
        return self


class PresetRevision(BaseModel):
    """Immutable semantic snapshot retained in revision history."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    revision_id: str
    preset_id: str
    revision: int = Field(ge=1)
    workspace_id: str
    project_id: str
    owner_principal_id: str
    name: str
    description: str = ""
    prompt: Any = ""
    image_settings: dict[str, Any] = Field(default_factory=dict)
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    attachments: tuple[PresetAttachment, ...] = ()
    model_id: str | None = None
    model_family: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    def as_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"revision_id", "preset_id", "revision", "checksum", "created_at"})


class PresetLayerRevision(BaseModel):
    """Immutable revision pin for one layer in a resolved preset stack."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_id: str = Field(pattern=PRESET_ID_RE.pattern)
    revision_id: str = Field(pattern=PRESET_REVISION_ID_RE.pattern)
    revision: int = Field(ge=1)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    stack_order: int = Field(ge=0, le=MAX_STACK_LAYERS - 1)


class PresetStack(BaseModel):
    """Ordered stack of layers and an optional local override."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_ids: tuple[str, ...] = Field(default=(), max_length=MAX_STACK_LAYERS)
    local_override: dict[str, Any] = Field(default_factory=dict, max_length=MAX_SETTINGS_KEYS)

    @field_validator("preset_ids")
    @classmethod
    def validate_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            if not PRESET_ID_RE.fullmatch(value):
                raise ValueError("preset stack contains an invalid preset id")
        return values

    @model_validator(mode="after")
    def validate_override(self) -> "PresetStack":
        _validate_safe_payload(self.local_override, "preset.stack.local_override")
        return self


class ResolvedPreset(BaseModel):
    """Effective values after ordered stack merge."""

    model_config = ConfigDict(extra="allow", frozen=True)

    prompt: Any = ""
    image_settings: dict[str, Any] = Field(default_factory=dict)
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    attachments: tuple[PresetAttachment, ...] = ()
    model_id: str | None = None
    model_family: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    layers: tuple[str, ...] = ()
    layer_revisions: tuple[PresetLayerRevision, ...] = ()
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")

    def as_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"checksum", "layers"})


class PresetList(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    items: tuple[PresetRevision, ...]
    total: int = Field(ge=0)


class PresetServiceProtocol(Protocol):
    def create(self, scope: ScopeContext, payload: PresetCreate | Mapping[str, Any]) -> Any: ...
    def get(self, scope: ScopeContext, preset_id: str) -> Any: ...
    def list(self, scope: ScopeContext) -> Any: ...
    def patch(self, scope: ScopeContext, preset_id: str, patch: PresetPatch | Mapping[str, Any], *, expected_revision: int | None = None) -> Any: ...
    def delete(self, scope: ScopeContext, preset_id: str) -> Any: ...
    def resolve_stack(self, scope: ScopeContext, preset_ids: Sequence[str], *, local_override: Mapping[str, Any] | None = None) -> Any: ...


def _scope(value: ScopeContext | Mapping[str, Any]) -> ScopeContext:
    if isinstance(value, ScopeContext):
        return value
    try:
        return ScopeContext.model_validate(value)
    except Exception as exc:
        raise ScopeViolation("invalid preset scope") from exc


def _require_project(scope: ScopeContext) -> None:
    if scope.project_id is None:
        raise ScopeViolation("Preset requires a project scope")


def _is_admin(scope: ScopeContext) -> bool:
    return scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}


def _validate_setting_tree(value: Any, path: str, *, depth: int = 0) -> None:
    if depth > 12:
        raise PresetValidationError(f"{path} is too deeply nested")
    if isinstance(value, Mapping):
        if len(value) > MAX_SETTINGS_KEYS:
            raise PresetValidationError(f"{path} has too many keys")
        for key, child in value.items():
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,95}", key):
                raise PresetValidationError(f"{path} has an invalid key")
            if _SECRET_KEY_RE.search(key) or _FORBIDDEN_SEMANTIC_KEY_RE.search(key):
                raise PresetValidationError(f"runtime/provider field is not accepted: {path}/{key}")
            _validate_setting_tree(child, f"{path}/{key}", depth=depth + 1)
    elif isinstance(value, (list, tuple)):
        if len(value) > 256:
            raise PresetValidationError(f"{path} has too many values")
        for index, child in enumerate(value):
            _validate_setting_tree(child, f"{path}/{index}", depth=depth + 1)
    elif isinstance(value, str):
        if "\x00" in value or _PATH_RE.search(value):
            raise PresetValidationError(f"{path} contains an unsafe path")
    elif value is not None and not isinstance(value, (bool, int, float)):
        raise PresetValidationError(f"{path} must be JSON data")


def _validate_recommendation_metadata(value: Any) -> None:
    """Validate only the server-owned recommendation metadata shape.

    Preset metadata remains a generic extension point.  When the explicit
    catalog recommendation container is present, however, source/revision/
    prompt/settings fields must pass the same typed safety boundary used at
    resolution time before an immutable Preset revision is persisted.
    """

    if not isinstance(value, Mapping):
        return
    candidate: Mapping[str, Any] | None = None
    if value.get("kind") == "catalog_recommendation" and value.get("resource_kind"):
        candidate = value
    else:
        for key in ("catalog_recommendations", "catalogRecommendations"):
            if key in value:
                candidate = {key: value[key]}
                break
        if candidate is None:
            raw = value.get("recommendations")
            if isinstance(raw, (list, tuple)) and any(
                isinstance(item, Mapping)
                and item.get("kind", "catalog_recommendation") == "catalog_recommendation"
                and (item.get("resource_kind") or item.get("resourceKind"))
                for item in raw
            ):
                candidate = {"recommendations": raw}
    if candidate is None:
        return
    try:
        from .image_recommendations import recommendation_definitions_from_metadata

        recommendation_definitions_from_metadata(candidate)
    except Exception as exc:
        raise PresetValidationError("catalog recommendation metadata is invalid") from exc


def _validate_safe_payload(value: Any, path: str) -> None:
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PresetValidationError(f"{path} is not JSON serializable") from exc
    if len(encoded) > MAX_PROMPT_BYTES:
        raise PresetValidationError(f"{path} is too large")
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            if _SECRET_KEY_RE.search(key_text) or _FORBIDDEN_SEMANTIC_KEY_RE.search(key_text):
                raise PresetValidationError(f"runtime/provider field is not accepted: {path}/{key_text}")
            _validate_safe_payload(child, f"{path}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_safe_payload(child, f"{path}/{index}")
    elif isinstance(value, str) and ("\x00" in value or _PATH_RE.search(value)):
        raise PresetValidationError(f"{path} contains an unsafe path")


def _attachment(value: Any) -> PresetAttachment:
    if isinstance(value, PresetAttachment):
        return value
    if isinstance(value, str):
        if value.startswith("ast_"):
            return PresetAttachment(asset_id=value)
        if value.startswith("outv_"):
            return PresetAttachment(output_version_id=value)
        raise PresetValidationError("attachment id is invalid")
    if not isinstance(value, Mapping):
        raise PresetValidationError("attachment must be an object")
    try:
        return PresetAttachment.model_validate(value)
    except Exception as exc:
        raise PresetValidationError("attachment is invalid") from exc


def _dedupe_attachments(values: Iterable[PresetAttachment | Mapping[str, Any]]) -> list[PresetAttachment]:
    result: list[PresetAttachment] = []
    positions: dict[str, int] = {}
    for raw in values:
        item = _attachment(raw)
        key = item.identity
        if key in positions:
            index = positions[key]
            merged = result[index].model_dump(mode="python")
            for field, child in item.model_dump(mode="python").items():
                if child is not None:
                    merged[field] = child
            result[index] = PresetAttachment.model_validate(merged)
        else:
            positions[key] = len(result)
            result.append(item)
        if len(result) > MAX_ATTACHMENTS:
            raise PresetValidationError("too many attachments")
    return result


def _validate_attachment_patch(value: Any) -> None:
    if isinstance(value, Mapping):
        if set(value).difference({"add", "remove"}):
            raise PresetValidationError("attachment patch only accepts add/remove")
        for item in value.get("add", ()):
            _attachment(item)
        for item in value.get("remove", ()):
            if not isinstance(item, str) or not item or _PATH_RE.search(item):
                raise PresetValidationError("attachment remove ids are invalid")
        return
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise PresetValidationError("attachments must be a list or add/remove object")
    for item in value:
        _attachment(item)


def _sparse_merge(base: Any, patch: Any) -> Any:
    if isinstance(base, Mapping) and isinstance(patch, Mapping):
        merged = deepcopy(dict(base))
        for key, value in patch.items():
            merged[key] = _sparse_merge(merged[key], value) if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping) else deepcopy(value)
        return merged
    return deepcopy(patch)


def _canonical_checksum(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _revision_payload(data: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("preset_id", "revision", "workspace_id", "project_id", "owner_principal_id", "name", "description", "prompt", "image_settings", "generation_settings", "attachments", "model_id", "model_family", "metadata")
    value = {key: data.get(key) for key in keys}
    value["attachments"] = [item.model_dump(mode="json") if isinstance(item, PresetAttachment) else _attachment(item).model_dump(mode="json") for item in value.get("attachments") or ()]
    return value


def _model_refs(layer: Any) -> tuple[str | None, str | None]:
    if isinstance(layer, PresetRevision):
        model_id, family = layer.model_id, layer.model_family
        settings: list[Any] = [layer.image_settings, layer.generation_settings]
    elif isinstance(layer, Mapping):
        model_id = next((layer.get(key) for key in ("model_id", "image_model_id", "image_model_selection_id", "model") if layer.get(key) not in (None, "")), None)
        family = next((layer.get(key) for key in ("model_family", "family_id", "model_family_id") if layer.get(key) not in (None, "")), None)
        settings = [layer.get("image_settings", {}), layer.get("generation_settings", {}), layer]
    else:
        return None, None
    for settings_value in settings:
        if not isinstance(settings_value, Mapping):
            continue
        for key, value in settings_value.items():
            if value in (None, "") or not isinstance(value, (str, int, float)):
                continue
            key_text = str(key).casefold()
            if not model_id and (key_text in {"model", "model_id", "image_model_id", "image_model_selection_id"} or _MODEL_KEY_RE.search(str(key))):
                model_id = str(value)
            elif not family and key_text in {"model_family", "family_id", "model_family_id"}:
                family = str(value)
    return (str(model_id) if model_id not in (None, "") else None, str(family) if family not in (None, "") else None)


def _merge_models(current_id: str | None, current_family: str | None, candidate_id: str | None, candidate_family: str | None, compatibility: Callable[[str, str], bool] | None = None) -> tuple[str | None, str | None]:
    if candidate_id and current_id and candidate_id != current_id:
        if not compatibility or not compatibility(current_id, candidate_id):
            raise PresetModelConflict("preset stack contains incompatible model selections")
    if candidate_family and current_family and candidate_family != current_family:
        if not compatibility or not compatibility(current_family, candidate_family):
            raise PresetModelConflict("preset stack contains incompatible model families")
    return candidate_id or current_id, candidate_family or current_family


def _apply_attachment_ops(current: Sequence[PresetAttachment], operations: Mapping[str, Any]) -> list[PresetAttachment]:
    remove_keys = {str(item) for item in operations.get("remove", ())}
    retained = [item for item in current if item.identity not in remove_keys and (item.asset_id or "") not in remove_keys and (item.output_version_id or "") not in remove_keys]
    return _dedupe_attachments([*retained, *operations.get("add", ())])


class InMemoryPresetStore:
    """Scope-aware reference implementation used by fake/dev HTTP tests."""

    is_fake = True

    def __init__(self, *, model_compatibility: Callable[[str, str], bool] | None = None, attachment_validator: Callable[[ScopeContext, Sequence[PresetAttachment]], None] | None = None) -> None:
        self._active: dict[tuple[str, str, str], dict[str, PresetRevision]] = {}
        self._history: dict[tuple[str, str, str, str], list[PresetRevision]] = {}
        self._deleted: set[tuple[str, str, str, str]] = set()
        self.model_compatibility = model_compatibility
        # Fake/dev callers may inject the same scoped Asset resolver used by
        # their test application.  With no resolver, opaque refs remain
        # intentionally unresolved in the explicit in-memory profile; the
        # production PostgreSQL adapter always verifies them against durable
        # Asset/OutputVersion rows.
        self.attachment_validator = attachment_validator

    def _validate_attachments(self, scope: ScopeContext, attachments: Sequence[PresetAttachment]) -> None:
        if self.attachment_validator is not None:
            self.attachment_validator(scope, attachments)

    def _find(self, scope: ScopeContext, preset_id: str, *, write: bool = False) -> PresetRevision:
        if not PRESET_ID_RE.fullmatch(preset_id):
            raise PresetValidationError("preset_id is invalid")
        _require_project(scope)
        for records in self._active.values():
            revision = records.get(preset_id)
            if revision is None or revision.workspace_id != scope.workspace_id or revision.project_id != scope.project_id:
                continue
            visible = revision.owner_principal_id == scope.principal_id or _is_admin(scope)
            mutable = scope.can_write() and (revision.owner_principal_id == scope.principal_id or scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN})
            if not visible:
                continue
            if write and not mutable:
                raise PresetAccessDenied("preset mutation requires owner/editor access")
            return deepcopy(revision)
        raise PresetNotFound("preset not found")

    def create(self, scope: ScopeContext | Mapping[str, Any], payload: PresetCreate | Mapping[str, Any]) -> PresetRevision:
        scope = _scope(scope)
        _require_project(scope)
        if not scope.can_write():
            raise PresetAccessDenied("preset creation requires editor access")
        typed = payload if isinstance(payload, PresetCreate) else PresetCreate.model_validate(payload)
        now = datetime.now(timezone.utc)
        data = typed.model_dump(mode="python")
        data.update(workspace_id=scope.workspace_id, project_id=scope.project_id, owner_principal_id=scope.principal_id, preset_id=opaque_id("pst"), revision_id=opaque_id("psr"), revision=1, created_at=now)
        data["attachments"] = tuple(_dedupe_attachments(data.get("attachments", [])))
        self._validate_attachments(scope, data["attachments"])
        data["checksum"] = _canonical_checksum(_revision_payload(data))
        revision = PresetRevision.model_validate(data)
        key = (scope.workspace_id, scope.project_id or "", scope.principal_id)
        self._active.setdefault(key, {})[revision.preset_id] = revision
        self._history[(*key, revision.preset_id)] = [revision]
        return deepcopy(revision)

    def get(self, scope: ScopeContext | Mapping[str, Any], preset_id: str) -> PresetRevision:
        return self._find(_scope(scope), preset_id)

    def list(self, scope: ScopeContext | Mapping[str, Any], *, include_deleted: bool = False) -> PresetList:
        scope = _scope(scope)
        _require_project(scope)
        rows = [deepcopy(revision) for records in self._active.values() for revision in records.values() if revision.workspace_id == scope.workspace_id and revision.project_id == scope.project_id and (revision.owner_principal_id == scope.principal_id or _is_admin(scope))]
        rows.sort(key=lambda item: (item.name.casefold(), item.preset_id))
        return PresetList(items=tuple(rows), total=len(rows))

    def patch(self, scope: ScopeContext | Mapping[str, Any], preset_id: str, patch: PresetPatch | Mapping[str, Any], *, expected_revision: int | None = None) -> PresetRevision:
        scope = _scope(scope)
        current = self._find(scope, preset_id, write=True)
        if expected_revision is not None and expected_revision != current.revision:
            raise PresetRevisionConflict("preset revision is stale")
        typed = patch if isinstance(patch, PresetPatch) else PresetPatch.model_validate(patch)
        data = current.model_dump(mode="python")
        for field in ("name", "description", "prompt", "model_id", "model_family", "metadata"):
            if typed.supplied(field):
                data[field] = deepcopy(getattr(typed, field))
        for field in ("image_settings", "generation_settings"):
            if typed.supplied(field):
                value = getattr(typed, field)
                data[field] = {} if value is None else _sparse_merge(data[field], value)
        if typed.supplied("attachments"):
            value = typed.attachments
            if value is None:
                data["attachments"] = ()
            elif isinstance(value, Mapping):
                data["attachments"] = tuple(_apply_attachment_ops(data.get("attachments", ()), value))
            else:
                data["attachments"] = tuple(_dedupe_attachments(value))
        _validate_safe_payload(data, "preset")
        data["revision"] = current.revision + 1
        data["revision_id"] = opaque_id("psr")
        data["created_at"] = datetime.now(timezone.utc)
        data["attachments"] = tuple(_dedupe_attachments(data.get("attachments", ())))
        self._validate_attachments(scope, data["attachments"])
        data["checksum"] = _canonical_checksum(_revision_payload(data))
        revision = PresetRevision.model_validate(data)
        key = (current.workspace_id, current.project_id, current.owner_principal_id)
        self._active[key][preset_id] = revision
        self._history.setdefault((*key, preset_id), []).append(revision)
        return deepcopy(revision)

    def delete(self, scope: ScopeContext | Mapping[str, Any], preset_id: str) -> dict[str, Any]:
        scope = _scope(scope)
        current = self._find(scope, preset_id, write=True)
        key = (current.workspace_id, current.project_id, current.owner_principal_id)
        self._active.get(key, {}).pop(preset_id, None)
        self._deleted.add((*key, preset_id))
        return {"preset_id": preset_id, "deleted": True, "revision": current.revision}

    def get_revision(self, scope: ScopeContext | Mapping[str, Any], preset_id: str, revision: int) -> PresetRevision:
        current = self._find(_scope(scope), preset_id)
        for item in self._history.get((current.workspace_id, current.project_id, current.owner_principal_id, preset_id), ()):
            if item.revision == revision:
                return deepcopy(item)
        raise PresetNotFound("preset revision not found")

    def get_revision_by_id(self, scope: ScopeContext | Mapping[str, Any], preset_id: str, revision_id: str) -> PresetRevision:
        current = self._find(_scope(scope), preset_id)
        if not PRESET_REVISION_ID_RE.fullmatch(revision_id):
            raise PresetNotFound("preset revision not found")
        for item in self._history.get((current.workspace_id, current.project_id, current.owner_principal_id, preset_id), ()):
            if item.revision_id == revision_id:
                return deepcopy(item)
        raise PresetNotFound("preset revision not found")

    def resolve_stack(self, scope: ScopeContext | Mapping[str, Any], preset_ids: Sequence[str] | PresetStack, *, local_override: Mapping[str, Any] | None = None, model_compatibility: Callable[[str, str], bool] | None = None) -> ResolvedPreset:
        scope = _scope(scope)
        _require_project(scope)
        stack = preset_ids if isinstance(preset_ids, PresetStack) else PresetStack(preset_ids=tuple(preset_ids), local_override=dict(local_override or {}))
        override = _sparse_merge(stack.local_override, local_override or {})
        _validate_safe_payload(override, "preset.stack.local_override")
        layers = [self._find(scope, preset_id) for preset_id in stack.preset_ids]
        prompt: Any = ""
        image: dict[str, Any] = {}
        generation: dict[str, Any] = {}
        metadata: dict[str, Any] = {}
        attachments: list[PresetAttachment] = []
        model_id: str | None = None
        model_family: str | None = None
        for layer in layers:
            candidate_id, candidate_family = _model_refs(layer)
            model_id, model_family = _merge_models(model_id, model_family, candidate_id, candidate_family, self.model_compatibility or model_compatibility)
            if layer.prompt not in (None, "", {}):
                prompt = _sparse_merge(prompt, layer.prompt) if isinstance(prompt, Mapping) and isinstance(layer.prompt, Mapping) else deepcopy(layer.prompt)
            image = _sparse_merge(image, layer.image_settings)
            generation = _sparse_merge(generation, layer.generation_settings)
            metadata = _sparse_merge(metadata, layer.metadata)
            attachments = _dedupe_attachments([*attachments, *layer.attachments])
        if override:
            candidate_id, candidate_family = _model_refs(override)
            model_id, model_family = _merge_models(model_id, model_family, candidate_id, candidate_family, self.model_compatibility or model_compatibility)
            if "prompt" in override:
                prompt = _sparse_merge(prompt, override["prompt"]) if isinstance(prompt, Mapping) and isinstance(override["prompt"], Mapping) else deepcopy(override["prompt"])
            if isinstance(override.get("image_settings"), Mapping):
                image = _sparse_merge(image, override["image_settings"])
            if isinstance(override.get("generation_settings"), Mapping):
                generation = _sparse_merge(generation, override["generation_settings"])
            if isinstance(override.get("metadata"), Mapping):
                metadata = _sparse_merge(metadata, override["metadata"])
            if "attachments" in override:
                value = override["attachments"]
                attachments = [] if value is None else _apply_attachment_ops(attachments, value) if isinstance(value, Mapping) else _dedupe_attachments(value)
        self._validate_attachments(scope, attachments)
        layer_revisions = tuple(
            PresetLayerRevision(
                preset_id=layer.preset_id,
                revision_id=layer.revision_id,
                revision=layer.revision,
                checksum=layer.checksum,
                stack_order=index,
            )
            for index, layer in enumerate(layers)
        )
        payload = {
            "prompt": prompt,
            "image_settings": image,
            "generation_settings": generation,
            "attachments": tuple(attachments),
            "model_id": model_id,
            "model_family": model_family,
            "metadata": metadata,
            "layers": tuple(stack.preset_ids),
            "layer_revisions": tuple(item.model_dump(mode="json") for item in layer_revisions),
        }
        payload["checksum"] = _canonical_checksum(payload)
        return ResolvedPreset.model_validate(payload)

    @staticmethod
    def remove_layer(stack: PresetStack | Sequence[str], preset_id: str, *, occurrence: int = 0) -> PresetStack:
        source = stack if isinstance(stack, PresetStack) else PresetStack(preset_ids=tuple(stack))
        if occurrence < 0:
            raise ValueError("occurrence must be non-negative")
        values = list(source.preset_ids)
        seen = 0
        for index, value in enumerate(values):
            if value == preset_id:
                if seen == occurrence:
                    values.pop(index)
                    break
                seen += 1
        return PresetStack(preset_ids=tuple(values), local_override=deepcopy(source.local_override))

__all__ = [
    "InMemoryPresetStore", "PresetAccessDenied", "PresetAttachment",
    "PresetCreate", "PresetError", "PresetList", "PresetModelConflict", "PresetNotFound", "PresetPatch",
    "PresetLayerRevision", "PresetRevision", "PresetRevisionConflict", "PresetServiceProtocol", "PresetStack",
    "PresetValidationError", "ResolvedPreset", "MAX_STACK_LAYERS", "PRESET_ID_RE", "OUTPUT_VERSION_ID_RE",
]
