"""Safe, data-only importer for the Variation V2 component library.

The importer is deliberately a boundary object.  Source files are read while
building an import plan; rendering/evaluation never consults the source tree.
An injected Prompt Program store is the only persistence/runtime integration.
The module does not import the executable or data directory of any external
prompt builder and accepts only the small clean-room legacy shape documented by
the V2 specification.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import tomllib
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

try:  # PyYAML is an optional dependency during early repository bootstrap.
    import yaml
except ImportError:  # pragma: no cover - exercised only before dependency install
    yaml = None  # type: ignore[assignment]


class VariationImportError(ValueError):
    """A source file or import request violates the importer contract."""


class VariationImportSyntaxError(VariationImportError):
    """A source file cannot be decoded safely."""


class VariationImportDuplicateError(VariationImportError):
    """Two source entries claim the same immutable namespace."""


class VariationImportStoreError(RuntimeError):
    """An apply operation was requested without a usable store."""


ROLE_CHARACTER = "character"
ROLE_OUTFIT = "outfit"
ROLE_POSE = "pose"
ROLE_EXPRESSION = "expression"
ROLE_SITUATION = "situation"
ROLE_COMPOSITION = "composition"
ROLE_BACKGROUND = "background"
ROLE_CAMERA = "camera"
ROLE_LIGHTING = "lighting"

_ROLE_NAMES = frozenset(
    {
        ROLE_CHARACTER,
        ROLE_OUTFIT,
        ROLE_POSE,
        ROLE_EXPRESSION,
        ROLE_SITUATION,
        ROLE_COMPOSITION,
        ROLE_BACKGROUND,
        ROLE_CAMERA,
        ROLE_LIGHTING,
    }
)
_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*$")
_IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_ROLE_DIRS = {
    "characters": ROLE_CHARACTER,
    "character": ROLE_CHARACTER,
    "outfits": ROLE_OUTFIT,
    "outfit": ROLE_OUTFIT,
    "poses": ROLE_POSE,
    "pose": ROLE_POSE,
    "expressions": ROLE_EXPRESSION,
    "expression": ROLE_EXPRESSION,
    "situations": ROLE_SITUATION,
    "situation": ROLE_SITUATION,
    "compositions": ROLE_COMPOSITION,
    "composition": ROLE_COMPOSITION,
    "backgrounds": ROLE_BACKGROUND,
    "background": ROLE_BACKGROUND,
    "cameras": ROLE_CAMERA,
    "camera": ROLE_CAMERA,
    "lightings": ROLE_LIGHTING,
    "lighting": ROLE_LIGHTING,
}
# Component roles are canonical domain category IDs.  Import sources may use
# directory/group names (for example ``characters``), but those names must not
# leak into the immutable Prompt Schema category order.
_SCHEMA_ROLE_ORDER = (
    ROLE_POSE,
    ROLE_CHARACTER,
    ROLE_OUTFIT,
    ROLE_EXPRESSION,
    ROLE_SITUATION,
    ROLE_COMPOSITION,
    ROLE_BACKGROUND,
    ROLE_CAMERA,
    ROLE_LIGHTING,
)
_SCHEMA_ROLE_ANCHORS = {
    ROLE_CHARACTER: ("character_name", "character_count"),
    ROLE_EXPRESSION: ("facial_expression",),
}
_SUPPORTED_SUFFIXES = frozenset({".toml", ".yaml", ".yml", ".json", ".txt"})
_SECRET_RE = re.compile(
    r"(?:access[_-]?token|api[_-]?key|authorization|cookie|credential|password|secret|token)\s*[:=]",
    re.IGNORECASE,
)


def _jsonable(value: Any) -> Any:
    """Convert enums/models/tuples into deterministic JSON-compatible data."""

    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump(mode="json"))
        except TypeError:
            return _jsonable(value.model_dump())
    if hasattr(value, "value") and not isinstance(value, (str, bytes, bytearray)):
        return _jsonable(value.value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_jsonable(item) for item in value]
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _safe_idempotency_key(value: str | None, digest: str) -> str:
    if value is None:
        return f"variation-import-{digest[:24]}"
    if not isinstance(value, str) or not _IDEMPOTENCY_RE.fullmatch(value):
        raise VariationImportError("idempotency_key must match [A-Za-z0-9][A-Za-z0-9._:-]{7,255}")
    if _SECRET_RE.search(value):
        raise VariationImportError("idempotency_key contains secret-like material")
    return value


def _normalize_schema_category_order(order: Iterable[Any], component_roles: Iterable[str | None]) -> tuple[str, ...]:
    """Add present component role categories without changing source order.

    Role IDs are part of the V2 domain contract and must be represented by the
    schema whenever a source bundle contains that role.  Existing source tag
    categories retain their order; a missing role is inserted next to its
    semantic tag family (or before the next canonical role as a fallback).
    """

    values = list(dict.fromkeys(str(item).strip() for item in order if str(item).strip()))
    present_roles = {str(role).strip() for role in component_roles if role and str(role).strip()}
    for role in _SCHEMA_ROLE_ORDER:
        if role not in present_roles or role in values:
            continue
        anchor = next((candidate for candidate in _SCHEMA_ROLE_ANCHORS.get(role, ()) if candidate in values), None)
        if anchor is not None:
            values.insert(values.index(anchor) + 1, role)
            continue
        role_index = _SCHEMA_ROLE_ORDER.index(role)
        later = next((candidate for candidate in _SCHEMA_ROLE_ORDER[role_index + 1 :] if candidate in values), None)
        if later is not None:
            values.insert(values.index(later), role)
        else:
            values.append(role)
    return tuple(values)


def normalize_namespace_path(value: str) -> str:
    """Return the canonical, workspace-relative namespace path.

    Namespace paths are identifiers, not filesystem paths.  Backslashes,
    absolute paths, dot segments, control characters and traversal are rejected
    before they can reach a store.
    """

    if not isinstance(value, str):
        raise VariationImportError("namespace_path must be a string")
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    if not normalized or len(normalized) > 512:
        raise VariationImportError("namespace_path is empty or too long")
    if "\\" in normalized or "\x00" in normalized or normalized.startswith("/"):
        raise VariationImportError("namespace_path must be a relative slash-separated identifier")
    pieces = normalized.split("/")
    if any(piece in {"", ".", ".."} for piece in pieces):
        raise VariationImportError("namespace_path contains an invalid segment")
    if not _NAMESPACE_RE.fullmatch(normalized):
        raise VariationImportError("namespace_path has invalid characters")
    return normalized


def _slug(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip().casefold()
    value = re.sub(r"[^a-z0-9_.-]+", "-", value)
    value = value.strip("-._")
    return value or "entry"


def _role_from_path(parts: Sequence[str]) -> str | None:
    for part in parts:
        role = _ROLE_DIRS.get(part.casefold())
        if role:
            return role
    return None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _clean_labels(value: Any) -> tuple[str, ...]:
    result: list[str] = []
    for item in _as_list(value):
        if not isinstance(item, str):
            raise VariationImportError("compatibility labels must be strings")
        label = unicodedata.normalize("NFKC", item).strip().casefold()
        if not label or "\x00" in label or "\\" in label or ".." in label:
            raise VariationImportError("compatibility label is invalid")
        result.append(label)
    return tuple(dict.fromkeys(result))


def _safe_source_text(value: Any, field_name: str = "template_source") -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise VariationImportError(f"{field_name} must be a string")
    if "\x00" in value or _SECRET_RE.search(value):
        raise VariationImportError(f"{field_name} contains unsafe material")
    if len(value) > 100_000:
        raise VariationImportError(f"{field_name} is too long")
    return value


def _inline_node(node: Mapping[str, Any], *, category: str) -> dict[str, Any]:
    """Convert a canonical schema-tag node from an import source."""

    tag_id = node.get("tag_id")
    if not isinstance(tag_id, str) or not tag_id.strip():
        raise VariationImportError("schema-tag node is missing tag_id")
    result: dict[str, Any] = {
        "kind": "schema_tag",
        "tag_id": _slug(tag_id),
        "weight": float(node.get("weight", 1.0)),
    }
    # ``category`` is intentionally only carried when a caller needs a text
    # segment.  Schema-tag AST nodes resolve their category from the schema.
    if category and node.get("prompt"):
        result["prompt"] = _safe_source_text(node["prompt"], "node.prompt")
    return result


def _legacy_metadata(data: Mapping[str, Any], role: str | None) -> dict[str, Any]:
    """Map the clean-room ``[definition]`` shape to generic role metadata."""

    definition = data.get("definition")
    if not isinstance(definition, Mapping):
        kind = role if role in {ROLE_CHARACTER, ROLE_OUTFIT, ROLE_POSE} else "generic"
        if kind == ROLE_CHARACTER:
            return {"kind": "character", "allow_duplicate_in_scene": False}
        if kind == ROLE_OUTFIT:
            return {"kind": "outfit", "wearables": {}}
        if kind == ROLE_POSE:
            return {"kind": "pose", "party_size": 1}
        return {"kind": "generic"}

    kind = str(definition.get("kind", role or "generic")).casefold()
    if kind == ROLE_CHARACTER:
        return {
            "kind": "character",
            "allow_duplicate_in_scene": bool(definition.get("allow_duplicate_in_scene", False)),
            **({"identity_version_id": definition["identity_version_id"]} if definition.get("identity_version_id") else {}),
        }
    if kind == ROLE_POSE:
        party_size = definition.get("party_size", 1)
        try:
            party_size = int(party_size)
        except (TypeError, ValueError) as exc:
            raise VariationImportError("pose party_size must be an integer") from exc
        if party_size < 1 or party_size > 8:
            raise VariationImportError("pose party_size must be between 1 and 8")
        return {"kind": "pose", "party_size": party_size}
    if kind == ROLE_OUTFIT:
        wearables: dict[str, Any] = {}
        wear = definition.get("wear", {})
        if isinstance(wear, Mapping):
            for wearable_name, wearable_value in wear.items():
                if not isinstance(wearable_value, Mapping):
                    raise VariationImportError("outfit wearable definition must be an object")
                nodes = tuple(
                    _inline_node(item, category=ROLE_OUTFIT)
                    for item in _as_list(wearable_value.get("nodes"))
                    if isinstance(item, Mapping)
                )
                states: dict[str, Any] = {}
                raw_states = wearable_value.get("states", {})
                if isinstance(raw_states, Mapping):
                    for state_name, state_value in raw_states.items():
                        if not isinstance(state_value, Mapping):
                            raise VariationImportError("outfit wearable state must be an object")
                        add_nodes = tuple(
                            _inline_node(item, category=ROLE_OUTFIT)
                            for item in _as_list(state_value.get("add_nodes"))
                            if isinstance(item, Mapping)
                        )
                        states[_slug(str(state_name))] = {
                            "add_nodes": add_nodes,
                            "suppress_atom_keys": tuple(
                                _slug(str(item)) for item in _as_list(state_value.get("suppress_atom_keys"))
                            ),
                        }
                wearables[_slug(str(wearable_name))] = {
                    "nodes": nodes,
                    "regions": tuple(_slug(str(item)) for item in _as_list(wearable_value.get("regions"))),
                    "states": states,
                }
        return {"kind": "outfit", "wearables": wearables}
    return {"kind": "generic"}


def _legacy_compatibility(data: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    return {
        "provides": _clean_labels(data.get("provides_labels", data.get("provides"))),
        "requires_all": _clean_labels(data.get("requires_all_labels", data.get("requires_all"))),
        "requires_any": _clean_labels(data.get("requires_any_labels", data.get("requires_any"))),
        "excludes": _clean_labels(data.get("excludes_labels", data.get("excludes"))),
    }


def _fragment_choice(values: Sequence[Any]) -> str:
    options: list[str] = []
    for value in values:
        if isinstance(value, str):
            text = _safe_source_text(value)
        elif isinstance(value, (int, float, bool)):
            text = str(value).lower() if isinstance(value, bool) else str(value)
        else:
            raise VariationImportError("fragment list values must be scalar strings")
        if text:
            options.append(text)
    if not options:
        raise VariationImportError("fragment list is empty")
    if len(options) == 1:
        return options[0]
    # Dynamic Prompt's basic choice syntax is deliberately the only AST syntax
    # emitted by the importer.  It is parsed later by the safe evaluator.
    return "{" + "|".join(options) + "}"


@dataclass(frozen=True)
class PromptComponentImport:
    component_kind: str
    role_id: str | None
    namespace_path: str
    label: str
    template_source: str = ""
    default_category: str | None = None
    positive_segments: tuple[Mapping[str, Any], ...] = ()
    negative_template_source: str = ""
    natural_text: str | None = None
    compatibility: Mapping[str, Sequence[str]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=lambda: {"kind": "generic"})
    base_weight: float = 1.0
    quality_score: float = 0.5
    source_kind: str = "generic"

    def payload(self) -> dict[str, Any]:
        compatibility = {
            key: tuple(value)
            for key, value in {
                "provides": self.compatibility.get("provides", ()),
                "requires_all": self.compatibility.get("requires_all", ()),
                "requires_any": self.compatibility.get("requires_any", ()),
                "excludes": self.compatibility.get("excludes", ()),
            }.items()
        }
        return {
            "component_kind": self.component_kind,
            "role_id": self.role_id,
            "namespace_path": self.namespace_path,
            "label": self.label,
            "template_source": self.template_source,
            "default_category": self.default_category,
            "positive_segments": tuple(dict(item) for item in self.positive_segments),
            "negative_template_source": self.negative_template_source,
            "natural_text": self.natural_text,
            "compatibility": compatibility,
            "metadata": _jsonable(self.metadata),
            "base_weight": self.base_weight,
            "quality_score": self.quality_score,
        }


@dataclass(frozen=True)
class PromptProgramImport:
    program_key: str
    label: str
    payload_data: Mapping[str, Any]
    source_kind: str = "generic"

    def payload(self) -> dict[str, Any]:
        return {"program_key": self.program_key, "label": self.label, **_jsonable(self.payload_data)}


@dataclass(frozen=True)
class PromptSchemaImport:
    schema_key: str
    label: str
    payload_data: Mapping[str, Any]
    source_kind: str = "generic"

    def payload(self) -> dict[str, Any]:
        return {"schema_key": self.schema_key, "label": self.label, **_jsonable(self.payload_data)}


@dataclass(frozen=True)
class ImportPlan:
    components: tuple[PromptComponentImport, ...] = ()
    programs: tuple[PromptProgramImport, ...] = ()
    schemas: tuple[PromptSchemaImport, ...] = ()
    source_kind: str = "generic"
    source_digest: str = ""
    syntax_errors: tuple[str, ...] = ()
    compatibility_errors: tuple[str, ...] = ()
    unresolved_refs: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        if self.source_digest:
            return self.source_digest
        return _digest(
            {
                "components": [item.payload() for item in self.components],
                "programs": [item.payload() for item in self.programs],
                "schemas": [item.payload() for item in self.schemas],
            }
        )


@dataclass
class ImportReport:
    """Sanitized import receipt summary.

    This object intentionally contains counts and opaque IDs only.  In
    particular, no source path, label, template body, or credential is copied
    into a report or persisted receipt.
    """

    receipt_id: str
    source_kind: str
    source_digest: str
    idempotency_key: str
    applied: bool
    replayed: bool = False
    component_created: int = 0
    component_revised: int = 0
    component_archived: int = 0
    program_created: int = 0
    program_revised: int = 0
    schema_created: int = 0
    schema_revised: int = 0
    fragment_count: int = 0
    role_counts: dict[str, int] = field(default_factory=dict)
    unresolved_refs: int = 0
    syntax_errors: int = 0
    compatibility_errors: int = 0

    def to_dict(self) -> dict[str, Any]:
        # Keep this explicit rather than ``asdict`` so adding an internal
        # diagnostic field cannot accidentally expose source material.
        return {
            "receipt_id": self.receipt_id,
            "source_kind": self.source_kind,
            "source_digest": self.source_digest,
            "idempotency_key": self.idempotency_key,
            "applied": self.applied,
            "replayed": self.replayed,
            "component_created": self.component_created,
            "component_revised": self.component_revised,
            "component_archived": self.component_archived,
            "program_created": self.program_created,
            "program_revised": self.program_revised,
            "schema_created": self.schema_created,
            "schema_revised": self.schema_revised,
            "fragment_count": self.fragment_count,
            "role_counts": dict(sorted(self.role_counts.items())),
            "unresolved_refs": self.unresolved_refs,
            "syntax_errors": self.syntax_errors,
            "compatibility_errors": self.compatibility_errors,
        }

    model_dump = to_dict


class PromptProgramImportStore(Protocol):
    async def create_component(self, scope: Any, payload: Mapping[str, Any], *, idempotency_key: str) -> Any: ...


def _relative_path(root: Path, path: Path) -> PurePosixPath:
    if root.is_file() and path.resolve() == root.resolve():
        return PurePosixPath(path.name)
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise VariationImportError("source path escapes import root") from exc
    return PurePosixPath(*relative.parts)


class VariationLibraryImporter:
    """Plan and apply a clean-room Generic/legacy library import."""

    def __init__(
        self,
        root: str | Path,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        principal_id: str | None = None,
        scope: Any | None = None,
        store: Any | None = None,
        format: str = "auto",
        strict: bool = False,
        idempotency_key: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.workspace_id = workspace_id
        self.project_id = project_id
        self.principal_id = principal_id
        self.scope = scope
        self.store = store
        self.format = format
        self.strict = strict
        self.requested_idempotency_key = idempotency_key
        if format not in {"auto", "generic", "legacy-toml"}:
            raise VariationImportError("format must be auto, generic, or legacy-toml")
        if not self.root.exists():
            raise VariationImportError("import root does not exist")

    def _scope(self) -> Any:
        if self.scope is not None:
            return self.scope
        # Keep production wiring explicit.  A mapping is accepted by the
        # Postgres store and by test fakes; no synthetic scope is persisted.
        return {
            "workspace_id": self.workspace_id or "",
            "project_id": self.project_id or "",
            "principal_id": self.principal_id or "",
            # The standalone importer is an explicit operator/admin action;
            # API callers should inject an authenticated ScopeContext instead
            # of relying on this CLI default.
            "role": "owner",
        }

    def _files(self) -> list[Path]:
        if self.root.is_file():
            if self.root.suffix.casefold() not in _SUPPORTED_SUFFIXES:
                raise VariationImportError("unsupported import file suffix")
            return [self.root]
        result: list[Path] = []
        for path in self.root.rglob("*"):
            if path.is_file() and path.suffix.casefold() in _SUPPORTED_SUFFIXES:
                # Source discovery is bounded to this root.  Symlinks resolving
                # outside it are rejected by _relative_path before parsing.
                _relative_path(self.root, path)
                result.append(path)
        return sorted(result, key=lambda item: _relative_path(self.root, item).as_posix())

    def _detect_format(self, files: Sequence[Path]) -> str:
        if self.format != "auto":
            return self.format
        relative = {_relative_path(self.root, path).as_posix() for path in files}
        if any(item.startswith("scene/") for item in relative) or any(item.startswith("dynamic/") for item in relative):
            return "legacy-toml"
        return "generic"

    def _read(self, path: Path) -> Any:
        suffix = path.suffix.casefold()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise VariationImportSyntaxError("source file could not be read") from exc
        if suffix == ".txt":
            return text
        try:
            if suffix == ".toml":
                return tomllib.loads(text)
            if suffix == ".json":
                return json.loads(text)
            if suffix in {".yaml", ".yml"}:
                if yaml is None:
                    raise VariationImportSyntaxError("PyYAML is required for YAML imports")
                # safe_load is intentional; FullLoader/unsafe constructors are
                # not permitted.  PyYAML raises for custom tags.
                return yaml.safe_load(text)
        except VariationImportError:
            raise
        except Exception as exc:  # tomllib/json/yaml all use distinct errors
            raise VariationImportSyntaxError("source file syntax is invalid") from exc
        raise VariationImportSyntaxError("unsupported source suffix")

    def _default_component_namespace(self, relative: PurePosixPath, role: str | None) -> str:
        parts = list(relative.parts)
        if "components" in parts:
            parts = parts[parts.index("components") + 1 :]
        if not parts:
            raise VariationImportError("component path has no namespace")
        parts[-1] = Path(parts[-1]).stem
        # Legacy scene/components/characters/foo.toml is intentionally mapped
        # to role/foo.  Generic components preserve the full hierarchy.
        if relative.as_posix().startswith("scene/components/") and role:
            return normalize_namespace_path(f"{role}/{_slug(parts[-1])}")
        return normalize_namespace_path("/".join(_slug(part) for part in parts))

    def _component_from_mapping(
        self,
        data: Mapping[str, Any],
        *,
        relative: PurePosixPath,
        source_kind: str,
        namespace_hint: str | None = None,
        role_hint: str | None = None,
    ) -> PromptComponentImport:
        role_raw = data.get("role_id", data.get("collection_key", role_hint))
        role = str(role_raw).strip().casefold() if role_raw is not None else None
        if role in _ROLE_DIRS:
            role = _ROLE_DIRS[role]
        if role and not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", role):
            raise VariationImportError("role_id is invalid")
        component_kind = str(data.get("component_kind", "selectable" if role else "fragment")).casefold()
        if component_kind not in {"selectable", "fragment"}:
            raise VariationImportError("component_kind must be selectable or fragment")
        if component_kind == "selectable" and not role:
            raise VariationImportError("selectable components require role_id")
        if component_kind == "fragment":
            role = None
        explicit = data.get("namespace_path")
        namespace = normalize_namespace_path(str(explicit)) if explicit is not None else namespace_hint
        if namespace is None:
            namespace = self._default_component_namespace(relative, role)
        if explicit is not None and namespace_hint is not None and namespace != namespace_hint:
            raise VariationImportError("explicit namespace_path does not match source path")
        label = str(data.get("label", Path(relative.name).stem)).strip()
        if not label or len(label) > 160:
            raise VariationImportError("component label is empty or too long")
        template = data.get("template_source", data.get("template", ""))
        template = _safe_source_text(template)
        negative = _safe_source_text(data.get("negative_template_source", data.get("negative_template", "")), "negative_template_source")
        natural_text = _safe_source_text(data["natural_text"], "natural_text") if data.get("natural_text") is not None else None
        default_category = data.get("default_category")
        if default_category is not None:
            default_category = str(default_category).strip()
        elif template:
            # Legacy clean-room entries predate explicit Prompt Schema
            # categories.  Derive a stable role category at import time;
            # runtime compilation still validates it against the pinned
            # schema category order.
            default_category = role or "default"
        positive_segments: list[Mapping[str, Any]] = []
        for segment in _as_list(data.get("positive_segments")):
            if not isinstance(segment, Mapping):
                raise VariationImportError("positive_segments entries must be objects")
            positive_segments.append(dict(segment))
        compatibility = _legacy_compatibility(data)
        # Pose source nodes are preserved as generic compatibility labels so
        # the solver can apply pose/slot requirements without parsing rendered
        # prompt text.
        definition = data.get("definition")
        if isinstance(definition, Mapping) and isinstance(definition.get("nodes"), (list, tuple)):
            tag_labels = []
            for node in definition.get("nodes", ()):
                if isinstance(node, Mapping) and node.get("tag_id"):
                    tag_id = _slug(str(node["tag_id"]))
                    tag_labels.extend((tag_id, f"tag:{tag_id}"))
            compatibility["provides"] = tuple(dict.fromkeys((*compatibility.get("provides", ()), *tag_labels)))
        raw_compat = data.get("compatibility")
        if isinstance(raw_compat, Mapping):
            compatibility = {
                key: _clean_labels(raw_compat.get(key))
                for key in ("provides", "requires_all", "requires_any", "excludes")
            }
        metadata = data.get("metadata")
        if not isinstance(metadata, Mapping):
            metadata = _legacy_metadata(data, role)
        else:
            metadata = dict(metadata)
        if "kind" not in metadata:
            metadata = {"kind": role if role in {ROLE_CHARACTER, ROLE_OUTFIT, ROLE_POSE} else "generic", **metadata}
        # Legacy definition metadata is authoritative for the role-specific
        # shape; generic metadata is left untouched.
        if source_kind.startswith("legacy") and isinstance(data.get("definition"), Mapping):
            metadata = _legacy_metadata(data, role)
        try:
            weight = float(data.get("base_weight", 1.0))
            quality = float(data.get("quality_score", 0.5))
        except (TypeError, ValueError) as exc:
            raise VariationImportError("component weights must be numbers") from exc
        if weight <= 0 or quality < 0 or quality > 1:
            raise VariationImportError("component weights are outside allowed bounds")
        if not template and not positive_segments and not negative:
            raise VariationImportError("component has no template or segments")
        return PromptComponentImport(
            component_kind=component_kind,
            role_id=role,
            namespace_path=namespace,
            label=label,
            template_source=template,
            default_category=default_category,
            positive_segments=tuple(positive_segments),
            negative_template_source=negative,
            natural_text=natural_text,
            compatibility=compatibility,
            metadata=metadata,
            base_weight=weight,
            quality_score=quality,
            source_kind=source_kind,
        )

    def _flatten_fragment_mapping(
        self,
        value: Any,
        path: list[str],
        output: list[PromptComponentImport],
        *,
        source_kind: str,
    ) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if not isinstance(key, str) or not key.strip():
                    raise VariationImportError("fragment mapping keys must be non-empty strings")
                self._flatten_fragment_mapping(child, path + [_slug(key)], output, source_kind=source_kind)
            return
        if isinstance(value, (list, tuple)):
            template = _fragment_choice(value)
        elif isinstance(value, (str, int, float, bool)):
            template = _safe_source_text(str(value).lower() if isinstance(value, bool) else str(value))
        else:
            raise VariationImportError("fragment leaf must be a scalar or list")
        if not path:
            raise VariationImportError("fragment leaf has no namespace")
        namespace = normalize_namespace_path("/".join(path))
        output.append(
            PromptComponentImport(
                component_kind="fragment",
                role_id=None,
                namespace_path=namespace,
                label=path[-1],
                template_source=template,
                default_category="prompt",
                metadata={"kind": "generic"},
                source_kind=source_kind,
            )
        )

    def _parse_generic(self, files: Sequence[Path]) -> ImportPlan:
        components: list[PromptComponentImport] = []
        programs: list[PromptProgramImport] = []
        schemas: list[PromptSchemaImport] = []
        errors: list[str] = []
        relative_files = [(path, _relative_path(self.root, path)) for path in files]
        for path, relative in relative_files:
            rel = relative.as_posix()
            if rel == "manifest.toml":
                continue
            try:
                data = self._read(path)
                if self.root.is_file() or rel.startswith("components/"):
                    if path.suffix.casefold() == ".txt":
                        lines = [line.strip() for line in str(data).splitlines() if line.strip() and not line.lstrip().startswith("#")]
                        if not lines:
                            raise VariationImportError("fragment list is empty")
                        data = {"template_source": _fragment_choice(lines)}
                    if not isinstance(data, Mapping):
                        raise VariationImportError("component source must be an object")
                    role_hint = data.get("role_id", data.get("collection_key"))
                    expected_namespace = None
                    if not self.root.is_file():
                        expected_namespace = self._default_component_namespace(
                            relative,
                            str(role_hint).casefold() if role_hint is not None else None,
                        )
                    components.append(
                        self._component_from_mapping(
                            data,
                            relative=relative,
                            source_kind="generic",
                            namespace_hint=expected_namespace,
                        )
                    )
                elif rel.startswith("programs/"):
                    if not isinstance(data, Mapping):
                        raise VariationImportError("program source must be an object")
                    key = normalize_namespace_path(f"program/{_slug(Path(relative.name).stem)}")
                    programs.append(PromptProgramImport(key, str(data.get("label", key)), dict(data), "generic"))
                elif rel.startswith("schemas/"):
                    if not isinstance(data, Mapping):
                        raise VariationImportError("schema source must be an object")
                    key = normalize_namespace_path(f"schema/{_slug(Path(relative.name).stem)}")
                    schemas.append(PromptSchemaImport(key, str(data.get("label", key)), dict(data), "generic"))
                elif path.suffix.casefold() in {".yaml", ".yml"} and rel.startswith("fragments/"):
                    base = "/".join(
                        [_slug(item) for item in relative.parts[:-1]]
                        + [_slug(Path(relative.name).stem)]
                    )
                    root_value = data
                    if isinstance(data, Mapping) and len(data) == 1:
                        key, child = next(iter(data.items()))
                        # Do not duplicate a root key already represented by the
                        # file path (fragments/colors.yaml -> colors/*).
                        if _slug(str(key)) == _slug(Path(relative.name).stem):
                            root_value = child
                    self._flatten_fragment_mapping(root_value, [base] if base else [], components, source_kind="generic-fragment")
            except VariationImportError as exc:
                errors.append(f"{rel}: {type(exc).__name__}")
        return self._finalize_plan(components, programs, schemas, "generic", errors)

    def _legacy_program_from_template(self, path: Path, relative: PurePosixPath, source: str, data: Mapping[str, Any] | None = None) -> PromptProgramImport:
        key = normalize_namespace_path(f"program/{_slug(Path(relative.name).stem)}")
        payload = dict(data or {})
        payload["template_source"] = _safe_source_text(source, "template_source")
        return PromptProgramImport(key, str(payload.get("label", Path(relative.name).stem)), payload, "legacy-template")

    def _parse_legacy(self, files: Sequence[Path]) -> ImportPlan:
        components: list[PromptComponentImport] = []
        programs: list[PromptProgramImport] = []
        schemas: list[PromptSchemaImport] = []
        errors: list[str] = []
        parsed: dict[str, Any] = {}
        for path in files:
            rel = _relative_path(self.root, path)
            rel_text = rel.as_posix()
            try:
                data = self._read(path)
                parsed[rel_text] = data
                if rel_text.startswith("scene/components/") and path.suffix.casefold() in {".toml", ".yaml", ".yml", ".json"}:
                    if not isinstance(data, Mapping):
                        raise VariationImportError("legacy component source must be an object")
                    components.append(self._component_from_mapping(data, relative=rel, source_kind="legacy-toml"))
                elif rel_text.startswith("dynamic/wildcards/") and path.suffix.casefold() in {".yaml", ".yml", ".json", ".toml"}:
                    if not isinstance(data, Mapping):
                        raise VariationImportError("wildcard source must be an object")
                    base = _slug(Path(rel.name).stem)
                    # Root collection key is part of the namespace, not an
                    # extra duplicate segment.
                    root_value: Any = data
                    root_key: str | None = None
                    if len(data) == 1:
                        root_key, root_value = next(iter(data.items()))
                        base = _slug(str(root_key))
                    self._flatten_fragment_mapping(root_value, [base], components, source_kind="legacy-wildcard")
                elif rel_text.startswith("dynamic/programs/") and path.suffix.casefold() in {".json", ".toml"}:
                    if not isinstance(data, Mapping):
                        raise VariationImportError("dynamic program source must be an object")
                    source = ""
                    template_file = data.get("template_file")
                    if isinstance(template_file, str):
                        candidate = (path.parent / template_file).resolve()
                        try:
                            candidate.relative_to(self.root.resolve())
                        except ValueError as exc:
                            raise VariationImportError("template_file escapes import root") from exc
                        source = candidate.read_text(encoding="utf-8")
                    programs.append(self._legacy_program_from_template(path, rel, source, data))
                elif rel_text.startswith("dynamic/templates/") and path.suffix.casefold() == ".txt":
                    # A matching dynamic/programs JSON is the canonical owner;
                    # standalone templates remain importable as programs.
                    if not any(Path(item.program_key).stem == Path(rel.name).stem for item in programs):
                        programs.append(self._legacy_program_from_template(path, rel, str(data)))
                elif rel_text == "scene/profile.json" and isinstance(data, Mapping):
                    # The clean-room profile is an observation/config shape;
                    # normalize it into the immutable generic stage DAG at
                    # import time.  Character entries never appear in this
                    # definition, so adding one later cannot revise it.
                    profile = dict(data)
                    profile.update({
                        "program_kind": "character_scene",
                        "stages": [
                            {"stage_id": "pose", "kind": "select_one", "role_id": "pose", "provides_party_size": True, "required": True, "render_order": 100},
                            {"stage_id": "character", "kind": "for_each_slot_select_one", "role_id": "character", "slot_count_source_stage_id": "pose", "required": True, "render_order": 200},
                            {"stage_id": "outfit", "kind": "for_each_slot_select_one", "role_id": "outfit", "depends_on": ["character"], "slot_count_source_stage_id": "pose", "required": True, "render_order": 300},
                            {"stage_id": "expression", "kind": "for_each_slot_select_one", "role_id": "expression", "depends_on": ["character"], "slot_count_source_stage_id": "pose", "required": True, "render_order": 400},
                            {"stage_id": "background", "kind": "select_one", "role_id": "background", "depends_on": ["pose"], "required": True, "render_order": 500},
                            {"stage_id": "camera", "kind": "select_optional", "role_id": "camera", "depends_on": ["pose"], "required": False, "render_order": 600},
                            {"stage_id": "lighting", "kind": "select_optional", "role_id": "lighting", "depends_on": ["background"], "required": False, "render_order": 700},
                        ],
                        "required_role_ids": ["pose", "character", "outfit", "expression", "background"],
                        "max_party_size": int(data.get("max_party_size", 3) or 3),
                    })
                    programs.append(PromptProgramImport("program/character-scene-v1", str(data.get("profile_key", "Character Scene")), profile, "legacy-profile"))
                elif rel_text.startswith("scene/tags/") and isinstance(data, Mapping):
                    tags = dict(data)
                    tags.setdefault("prompt_dialect", "plain")
                    tags.setdefault("compiler_version", "prompt-program-v2")
                    raw_tags = tags.get("tags")
                    if isinstance(raw_tags, list):
                        tags["reusable_tags"] = [
                            {
                                "tag_id": str(item.get("id", "")),
                                "prompt": str(item.get("prompt", "")),
                                "category": str(item.get("category", "")),
                                "emits_text": bool(item.get("emits_text", True)),
                            }
                            for item in raw_tags
                            if isinstance(item, Mapping) and item.get("id")
                        ]
                    # Keep the reusable tag catalog generic; Character-specific
                    # atoms remain inline in component revisions.  Merge with
                    # a visibility schema encountered earlier in lexical file
                    # order instead of creating duplicate stable identities.
                    existing = next((item for item in schemas if item.schema_key == "schema/scene-tags"), None)
                    if existing is not None:
                        merged = dict(existing.payload_data)
                        merged.update(tags)
                        existing.payload_data.clear()
                        existing.payload_data.update(merged)
                    else:
                        schemas.append(PromptSchemaImport("schema/scene-tags", "Scene tags", tags, "legacy-tags"))
                elif rel_text.startswith("scene/rules/") and isinstance(data, Mapping):
                    rules = dict(data)
                    # Visibility sources already use the typed transform-rule
                    # fields consumed by the compiler.
                    raw_rules = rules.get("rules")
                    if isinstance(raw_rules, list):
                        rules["transform_rules"] = [
                            {
                                "rule_id": str(item.get("rule_id", "rule")),
                                "priority": int(item.get("priority", 0) or 0),
                                "scope": str(item.get("scope", "each_slot")),
                                "when_all_labels": list(item.get("when_all_labels", ()) or ()),
                                "when_any_labels": list(item.get("when_any_labels", ()) or ()),
                                "suppress_atom_keys": list(item.get("suppress_atom_keys", ()) or ()),
                                "reason": str(item.get("reason", "typed transform rule")),
                            }
                            for item in raw_rules
                            if isinstance(item, Mapping)
                        ]
                    rules.setdefault("prompt_dialect", "plain")
                    rules.setdefault("category_order", ("count", "character", "outfit", "expression", "pose", "camera", "lighting", "background"))
                    existing = next((item for item in schemas if item.schema_key == "schema/scene-tags"), None)
                    if existing is not None:
                        merged = dict(existing.payload_data)
                        merged["transform_rules"] = list(merged.get("transform_rules", ())) + list(rules.get("transform_rules", ()))
                        existing.payload_data.clear()
                        existing.payload_data.update(merged)
                    else:
                        schemas.append(PromptSchemaImport("schema/scene-tags", "Scene tags", rules, "legacy-rules"))
            except (VariationImportError, OSError, UnicodeError) as exc:
                errors.append(f"{rel_text}: {type(exc).__name__}")
        return self._finalize_plan(components, programs, schemas, "legacy-toml", errors)

    def _finalize_plan(
        self,
        components: Iterable[PromptComponentImport],
        programs: Iterable[PromptProgramImport],
        schemas: Iterable[PromptSchemaImport],
        source_kind: str,
        errors: Sequence[str],
    ) -> ImportPlan:
        component_list = list(components)
        seen: set[str] = set()
        duplicate: list[str] = []
        for item in component_list:
            if item.namespace_path in seen:
                duplicate.append("duplicate namespace")
            seen.add(item.namespace_path)
        if duplicate:
            raise VariationImportDuplicateError("duplicate component namespace")
        if errors and self.strict:
            raise VariationImportSyntaxError("import source contains invalid entries")
        component_roles = tuple(item.role_id for item in component_list)
        normalized_schemas = tuple(
            PromptSchemaImport(
                item.schema_key,
                item.label,
                {
                    **dict(item.payload_data),
                    "category_order": _normalize_schema_category_order(
                        item.payload_data.get("category_order", ()),
                        component_roles,
                    ),
                },
                item.source_kind,
            )
            for item in schemas
        )
        # Resolve only references that can be statically checked.  Runtime
        # references are database-backed and are not globbed from this root.
        known_paths = {item.namespace_path for item in component_list}
        unresolved: list[str] = []
        for program in programs:
            source = str(program.payload_data.get("template_source", ""))
            for ref in re.findall(r"__([a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*)", source.casefold()):
                # The permissive identifier character class includes the
                # closing ``__`` delimiters; trim only those delimiter
                # underscores before checking the database-backed namespace.
                ref = ref.rstrip("_")
                if ref not in known_paths and not any(path.startswith(ref + "/") for path in known_paths):
                    unresolved.append("reference")
        plan_payload = {
            "components": [item.payload() for item in component_list],
            "programs": [item.payload() for item in programs],
            "schemas": [item.payload() for item in normalized_schemas],
            "source_kind": source_kind,
        }
        return ImportPlan(
            components=tuple(component_list),
            programs=tuple(programs),
            schemas=normalized_schemas,
            source_kind=source_kind,
            source_digest=_digest(plan_payload),
            syntax_errors=tuple(errors),
            unresolved_refs=tuple(unresolved),
        )

    def plan(self) -> ImportPlan:
        files = self._files()
        source_kind = self._detect_format(files)
        if source_kind == "legacy-toml":
            return self._parse_legacy(files)
        return self._parse_generic(files)

    def dry_run(self, plan: ImportPlan | None = None) -> ImportReport:
        plan = plan or self.plan()
        digest = plan.digest
        key = _safe_idempotency_key(self.requested_idempotency_key, digest)
        return ImportReport(
            receipt_id=f"vimp_{digest[:32]}",
            source_kind=plan.source_kind,
            source_digest=digest,
            idempotency_key=key,
            applied=False,
            component_created=len(plan.components),
            program_created=len(plan.programs),
            schema_created=len(plan.schemas),
            fragment_count=sum(item.component_kind == "fragment" for item in plan.components),
            role_counts=dict(Counter(item.role_id for item in plan.components if item.role_id)),
            unresolved_refs=len(plan.unresolved_refs),
            syntax_errors=len(plan.syntax_errors),
            compatibility_errors=len(plan.compatibility_errors),
        )

    @staticmethod
    def _get_value(value: Any, key: str, default: Any = None) -> Any:
        if isinstance(value, Mapping):
            return value.get(key, default)
        return getattr(value, key, default)

    async def _call(self, method: Any, variants: Sequence[tuple[tuple[Any, ...], dict[str, Any]]]) -> Any:
        last_error: Exception | None = None
        for args, kwargs in variants:
            try:
                result = method(*args, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
                return result
            except TypeError as exc:
                # Fakes and the Postgres store use slightly different call
                # shapes.  Only signature mismatches are retried; a database
                # TypeError from inside a coroutine is still surfaced because
                # it occurs after the await above.
                last_error = exc
        if last_error:
            raise last_error
        raise VariationImportStoreError("store method has no supported call shape")

    async def _create_component(self, item: PromptComponentImport, key: str) -> tuple[str, bool]:
        if self.store is None:
            raise VariationImportStoreError("--apply requires an injected database-backed store")
        method = getattr(self.store, "create_component", None)
        if method is None:
            method = getattr(self.store, "upsert_component", None)
        if method is None:
            raise VariationImportStoreError("store does not implement create_component")
        payload = item.payload()
        result = await self._call(
            method,
            (
                ((self._scope(), payload), {"idempotency_key": key}),
                ((payload,), {"scope": self._scope(), "idempotency_key": key}),
                ((payload,), {"idempotency_key": key}),
            ),
        )
        created = bool(self._get_value(result, "created", True))
        component_id = str(self._get_value(result, "component_id", self._get_value(result, "id", "")))
        return component_id, created

    async def _create_revision(self, item: PromptComponentImport, component_id: str, key: str, latest_id: str | None = None) -> bool:
        method = getattr(self.store, "append_component_revision", None) or getattr(self.store, "create_component_revision", None)
        if method is None:
            raise VariationImportStoreError("store does not implement component revision creation")
        payload = item.payload()
        variants = [
            ((self._scope(), component_id, payload), {"idempotency_key": key}),
            ((self._scope(), component_id, payload), {"expected_latest_revision_id": latest_id, "idempotency_key": key}),
            ((component_id, payload), {"scope": self._scope(), "idempotency_key": key}),
        ]
        result = await self._call(method, variants)
        return bool(self._get_value(result, "created", True))

    async def _create_named(self, kind: str, item: PromptProgramImport | PromptSchemaImport, key: str) -> bool:
        if self.store is None:
            raise VariationImportStoreError("--apply requires an injected database-backed store")
        method = getattr(self.store, f"create_{kind}", None) or getattr(self.store, f"upsert_{kind}", None)
        if method is None:
            raise VariationImportStoreError(f"store does not implement create_{kind}")
        payload = item.payload()
        if kind == "program" and not payload.get("stages"):
            # Template-mode Dynamic Prompt programs are still immutable
            # programs.  Give the persistence contract a single generic
            # template stage while retaining template_source for the dynamic
            # evaluator; the built-in Character Scene uses its full DAG.
            payload.setdefault("program_kind", "template")
            payload["stages"] = [{"stage_id": "template", "kind": "select_one", "role_id": "template", "required": True, "render_order": 100}]
        result = await self._call(
            method,
            (
                ((self._scope(), payload), {"idempotency_key": key}),
                ((payload,), {"scope": self._scope(), "idempotency_key": key}),
                ((payload,), {"idempotency_key": key}),
            ),
        )
        return bool(self._get_value(result, "created", True))

    async def apply_plan(self, plan: ImportPlan | None = None) -> ImportReport:
        plan = plan or self.plan()
        if self.store is None:
            raise VariationImportStoreError("--apply requires an injected database-backed store")
        digest = plan.digest
        key = _safe_idempotency_key(self.requested_idempotency_key, digest)
        report = ImportReport(
            receipt_id=f"vimp_{digest[:32]}",
            source_kind=plan.source_kind,
            source_digest=digest,
            idempotency_key=key,
            applied=True,
            syntax_errors=len(plan.syntax_errors),
            unresolved_refs=len(plan.unresolved_refs),
            compatibility_errors=len(plan.compatibility_errors),
        )
        for index, item in enumerate(plan.components):
            op_key = f"{key}:component:{index}"
            _component_id, created = await self._create_component(item, op_key)
            if created:
                report.component_created += 1
            else:
                report.component_revised += 1
            report.fragment_count += item.component_kind == "fragment"
            if item.role_id:
                report.role_counts[item.role_id] = report.role_counts.get(item.role_id, 0) + 1
        for index, item in enumerate(plan.programs):
            if await self._create_named("program", item, f"{key}:program:{index}"):
                report.program_created += 1
            else:
                report.program_revised += 1
        for index, item in enumerate(plan.schemas):
            if await self._create_named("schema", item, f"{key}:schema:{index}"):
                report.schema_created += 1
            else:
                report.schema_revised += 1
        receipt_method = getattr(self.store, "record_import_receipt", None)
        if receipt_method is not None:
            summary = report.to_dict()
            # No source body/path is passed to persistence.
            await self._call(
                receipt_method,
                (
                    ((self._scope(), {"source_kind": report.source_kind, "source_digest": digest, "idempotency_key": key, "summary": summary, "applied": True}), {}),
                    (({**summary, "applied": True},), {}),
                ),
            )
        return report


def plan_variation_import(root: str | Path, **kwargs: Any) -> ImportPlan:
    """Synchronous convenience wrapper used by tests and API preview routes."""

    return VariationLibraryImporter(root, **kwargs).plan()


async def import_variation_library(
    root: str | Path,
    *,
    apply: bool = False,
    **kwargs: Any,
) -> ImportReport:
    """Build a sanitized dry-run report or apply through an injected store."""

    importer = VariationLibraryImporter(root, **kwargs)
    plan = importer.plan()
    return await importer.apply_plan(plan) if apply else importer.dry_run(plan)


__all__ = [
    "ImportPlan",
    "ImportReport",
    "PromptComponentImport",
    "PromptProgramImport",
    "PromptSchemaImport",
    "VariationImportDuplicateError",
    "VariationImportError",
    "VariationImportStoreError",
    "VariationImportSyntaxError",
    "VariationLibraryImporter",
    "import_variation_library",
    "normalize_namespace_path",
    "plan_variation_import",
]
