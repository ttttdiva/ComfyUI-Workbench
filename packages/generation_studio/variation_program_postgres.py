"""Persistence adapters for the generic Prompt Program Variation V2 domain.

The compiler/solver deliberately lives in :mod:`variation_program`; this
module only owns durable identity, immutable revisions and preview snapshots.
The in-memory adapter is an explicit fake-runtime implementation used by unit
tests.  Production wiring must choose :class:`PostgresPromptProgramStore`
when a session factory is configured and must not silently fall back to the
fake adapter.

The module is intentionally tolerant of small domain-model revisions.  The
V2 domain was introduced independently from the V1 repository, therefore all
public methods accept either Pydantic models or JSON-shaped mappings and return
the corresponding domain projection when one is available.  SQLAlchemy model
imports are lazy so migration tooling can import this module while upgrading
from V1.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Literal

from sqlalchemy import desc, select, text

from .domain import DomainError, IdempotencyConflict, ScopeContext, ScopeViolation, body_digest, opaque_id, utc_now


_IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*$")
_ROLE_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DECISION_SCORE: dict[str, float] = {
    "Winner": 1.0,
    "Favorite": 0.8,
    "Good": 0.5,
    "Maybe": 0.1,
    "Needs Revision": -0.4,
    "Reject": -1.0,
}


def _decision_score(value: Any) -> float:
    return float(_DECISION_SCORE.get(str(getattr(value, "value", value)), 0.0))


class PromptProgramStoreError(DomainError):
    """Base exception raised by the V2 persistence adapters."""


class PromptProgramNotFound(PromptProgramStoreError, LookupError):
    code = "variation_program_not_found"


class PromptProgramConflict(PromptProgramStoreError):
    code = "variation_program_conflict"


class PromptProgramIdempotencyConflict(PromptProgramConflict, IdempotencyConflict):
    code = "variation_program_idempotency_conflict"


class PromptProgramRevisionConflict(PromptProgramConflict):
    code = "variation_program_revision_conflict"


class PromptProgramStoreUnavailable(PromptProgramStoreError):
    code = "variation_program_not_configured"


# The public contract calls this StoreUnavailable, as does the V1 variation
# domain.  Keep a local alias so importing this module does not require V1.
StoreUnavailable = PromptProgramStoreUnavailable


def _value(value: Any) -> Any:
    """Return a JSON-safe copy without leaking arbitrary object internals."""

    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()
    if isinstance(value, Mapping):
        return {str(key): _value(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_value(child) for child in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "value") and not isinstance(value, (str, bytes, bytearray)):
        return _value(value.value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _digest(value: Any) -> str:
    return body_digest(_value(value))


def _now(value: Any = None) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return utc_now()


def _scope(scope: ScopeContext | Mapping[str, Any] | Any) -> tuple[str, str, str, str]:
    def get(name: str, default: Any = None) -> Any:
        if isinstance(scope, Mapping):
            return scope.get(name, default)
        return getattr(scope, name, default)

    workspace_id = str(get("workspace_id") or "")
    project_id = str(get("project_id") or "")
    principal_id = str(get("principal_id") or "")
    role = get("role", "")
    role = str(getattr(role, "value", role) or "")
    if not workspace_id or not project_id or not principal_id:
        raise ScopeViolation("Prompt Program operations require a project scope")
    return workspace_id, project_id, principal_id, role


def _write_scope(scope: ScopeContext | Mapping[str, Any] | Any) -> tuple[str, str, str, str]:
    parts = _scope(scope)
    # Worker writes are restricted to the binding bridge.  Domain callers use
    # owner/admin/editor; accepting the worker role here keeps restart/replay
    # paths usable without weakening read-only viewer access.
    if parts[3] not in {"owner", "admin", "editor", "worker"}:
        raise ScopeViolation("Prompt Program mutation requires editor access")
    return parts


def _idempotency(value: str) -> str:
    if not isinstance(value, str) or not _IDEMPOTENCY_RE.fullmatch(value):
        raise PromptProgramStoreError("invalid Prompt Program idempotency key")
    return value


def _namespace(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("namespace_path must be a string")
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    if len(normalized) > 512 or not _NAMESPACE_RE.fullmatch(normalized):
        raise ValueError("invalid namespace_path")
    if any(part in {".", ".."} for part in normalized.split("/")) or "\\" in normalized:
        raise ValueError("invalid namespace_path")
    return normalized


def _as_map(value: Any) -> dict[str, Any]:
    payload = _value(value)
    if not isinstance(payload, Mapping):
        raise TypeError("Prompt Program payload must be an object")
    return copy.deepcopy(dict(payload))


def _get(payload: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in payload:
            return payload[name]
    return default


def _domain_class(*names: str) -> Any:
    try:
        from . import variation_program as domain
    except Exception:
        return None
    for name in names:
        cls = getattr(domain, name, None)
        if cls is not None:
            return cls
    return None


def _domain_model(payload: Mapping[str, Any], *names: str) -> Any:
    """Project a mapping into the first available V2 domain model.

    A failed projection is not allowed to drop persisted fields: the mapping
    is returned as a defensive copy, which is useful while an API and domain
    package are rolling out in separate processes.
    """

    cls = _domain_class(*names)
    if cls is None:
        return copy.deepcopy(dict(payload))
    try:
        return cls.model_validate(dict(payload)) if hasattr(cls, "model_validate") else cls(**dict(payload))
    except Exception:
        fields = getattr(cls, "model_fields", {}) or {}
        if fields:
            narrowed = {key: value for key, value in payload.items() if key in fields}
            try:
                return cls.model_validate(narrowed) if hasattr(cls, "model_validate") else cls(**narrowed)
            except Exception:
                pass
        return copy.deepcopy(dict(payload))


def _material_fields(source: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize only component metadata supplied by the caller."""
    result = {}
    if "material_category" in source:
        category = source["material_category"]
        if category is not None and category not in {"character", "style", "prop", "background", "outfit"}:
            raise ValueError("invalid material category")
        result["material_category"] = category
    if "handle" in source:
        from .variation_program import normalize_material_handle
        result["handle"] = normalize_material_handle(source["handle"])
    if "aliases" in source or "aliases_json" in source:
        aliases = source.get("aliases", source.get("aliases_json"))
        if not isinstance(aliases, (list, tuple)) or any(not isinstance(item, str) for item in aliases):
            raise ValueError("aliases must be an array of strings")
        result["aliases_json"] = list(aliases)
    return result


async def _validate_reference_assets(core_store: Any, scope: Any, source: Mapping[str, Any]) -> None:
    nested = source.get("revision", source.get("revision_input"))
    assets = source.get("reference_assets", nested.get("reference_assets", []) if isinstance(nested, Mapping) else [])
    if not assets:
        return
    resolver = getattr(core_store, "get_asset", None)
    if resolver is None:
        raise PromptProgramStoreUnavailable("Asset resolver is not configured")
    for item in assets:
        value = _as_map(item)
        asset = await resolver(scope, value.get("asset_id"))
        if not asset or _as_map(asset).get("checksum") != value.get("checksum"):
            raise ValueError("reference asset is missing or its checksum does not match")


def _stable_component_payload(row: Mapping[str, Any], revisions: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    def public_revision(item: Mapping[str, Any]) -> dict[str, Any]:
        value = dict(item)
        value.setdefault("material_category", row.get("material_category"))
        value.setdefault("component_revision_id", value.get("id"))
        value.setdefault("positive_segments", value.get("positive_segments_json", ()))
        value.setdefault("positive_segment_asts", value.get("positive_segments_ast_json", ()))
        value.setdefault("negative_template_ast", value.get("negative_template_ast_json"))
        if value.get("negative_template_ast") == {}:
            value["negative_template_ast"] = None
        for json_key, public_key in (("parameters_json", "parameters"), ("exports_json", "exports"), ("compatibility_json", "compatibility"), ("metadata_json", "metadata"), ("reference_assets_json", "reference_assets"), ("provenance_json", "provenance")):
            value.setdefault(public_key, value.get(json_key, {}))
        value.pop("id", None)
        for key in ("positive_segments_json", "positive_segments_ast_json", "negative_template_ast_json", "parameters_json", "exports_json", "compatibility_json", "metadata_json", "reference_assets_json", "provenance_json"):
            value.pop(key, None)
        return value

    public_revisions = tuple(public_revision(item) for item in revisions)
    latest_id = row.get("latest_revision_id")
    latest = next((item for item in public_revisions if item.get("component_revision_id") == latest_id), None)
    stable = dict(row)
    stable.setdefault("aliases", stable.get("aliases_json", []))
    stable.pop("aliases_json", None)
    stable.setdefault("id", stable.get("component_id"))
    stable.setdefault("component_id", stable.get("id"))
    stable["revisions"] = tuple(copy.deepcopy(item) for item in public_revisions)
    stable["latest_revision"] = copy.deepcopy(latest) if latest is not None else None
    # Both shapes are useful: API routes commonly project ``component`` while
    # domain callers use the ergonomic top-level fields.
    stable.setdefault("component", {key: value for key, value in stable.items() if key not in {"revisions", "latest_revision", "component"}})
    return stable

def _stable_program_payload(row: Mapping[str, Any], revisions: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    latest_id = row.get("latest_revision_id")
    latest = next((item for item in revisions if item.get("program_revision_id", item.get("id")) == latest_id), None)
    result = dict(row)
    result.setdefault("id", result.get("program_id"))
    result.setdefault("program_id", result.get("id"))
    result.setdefault("prompt_program_id", result.get("program_id"))
    result["revisions"] = tuple(copy.deepcopy(item) for item in revisions)
    result["latest_revision"] = copy.deepcopy(latest) if latest is not None else None
    result.setdefault("program", {key: value for key, value in row.items() if key not in {"revisions", "latest_revision"}})
    return result


def _stable_schema_payload(row: Mapping[str, Any], revisions: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    latest_id = row.get("latest_revision_id")
    latest = next((item for item in revisions if item.get("schema_revision_id", item.get("id")) == latest_id), None)
    result = dict(row)
    result.setdefault("id", result.get("schema_id"))
    result.setdefault("schema_id", result.get("id"))
    result.setdefault("prompt_schema_id", result.get("schema_id"))
    result["revisions"] = tuple(copy.deepcopy(item) for item in revisions)
    result["latest_revision"] = copy.deepcopy(latest) if latest is not None else None
    result.setdefault("schema", {key: value for key, value in row.items() if key not in {"revisions", "latest_revision"}})
    return result


def _component_projection(payload: Mapping[str, Any]) -> Any:
    value = _domain_model(payload, "PromptComponentDetail", "PromptComponentView", "PromptComponentSnapshot")
    if isinstance(value, Mapping):
        return _AggregateProjection(payload)
    # The first domain rollout exposed only PromptComponent and
    # PromptComponentRevision.  Preserve the aggregate fields expected by
    # repository callers rather than discarding revisions while projecting.
    if value.__class__.__name__ == "PromptComponent":
        return _AggregateProjection(payload, projection=value)
    return value


def _program_projection(payload: Mapping[str, Any]) -> Any:
    value = _domain_model(payload, "PromptProgramDetail", "PromptProgramView", "PromptProgramSnapshot")
    if isinstance(value, Mapping):
        return _AggregateProjection(payload)
    if value.__class__.__name__ == "PromptProgram":
        return _AggregateProjection(payload, projection=value)
    return value


def _schema_projection(payload: Mapping[str, Any]) -> Any:
    value = _domain_model(payload, "PromptSchemaDetail", "PromptSchemaView", "PromptSchemaSnapshot")
    if isinstance(value, Mapping):
        return _AggregateProjection(payload)
    if value.__class__.__name__ == "PromptSchema":
        return _AggregateProjection(payload, projection=value)
    return value


class _AggregateProjection(dict[str, Any]):
    """Mapping/attribute hybrid for stable object + immutable revisions.

    The domain models intentionally keep stable identity and revision payloads
    separate.  Repository APIs historically returned a detail aggregate,
    though, so this tiny projection supports both ``result["latest_revision"]``
    and ``result.latest_revision`` without introducing a second domain model.
    """

    def __init__(self, payload: Mapping[str, Any], *, projection: Any = None) -> None:
        super().__init__(copy.deepcopy(dict(payload)))
        self._projection = projection

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        try:
            projection = object.__getattribute__(self, "_projection")
        except AttributeError:
            projection = None
        if projection is not None and hasattr(projection, name):
            return getattr(projection, name)
        latest = self.get("latest_revision")
        if isinstance(latest, Mapping) and name in latest:
            return latest[name]
        component = self.get("component")
        if isinstance(component, Mapping) and name in component:
            return component[name]
        raise AttributeError(name)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return copy.deepcopy(dict(self))


def _revision_input(payload: Mapping[str, Any], *, revision_id: str, parent_id: str, workspace_id: str, project_id: str, principal_id: str, revision: int, material_category: str | None = None) -> dict[str, Any]:
    """Normalize a component revision while preserving compiled AST fields."""

    source = _as_map(payload)
    nested = _get(source, "revision", "revision_input", default=None)
    if isinstance(nested, Mapping):
        merged = dict(nested)
        # top-level values are metadata for the stable identity and do not
        # override explicit revision fields.
        merged.update({key: value for key, value in source.items() if key not in {"revision", "revision_input"}})
        source = merged
    source.pop("component_revision_id", None)
    source.pop("candidate_revision_id", None)
    source.pop("id", None)
    source.pop("component_id", None)
    source.pop("workspace_id", None)
    source.pop("project_id", None)
    source.pop("revision", None)
    source.pop("created_by_principal_id", None)
    source.pop("created_at", None)
    source.setdefault("label", source.get("name") or parent_id)
    source.setdefault("template_source", "")
    source.setdefault("default_category", None)
    source.setdefault("positive_segments", ())
    source.setdefault("negative_template_source", "")
    source.setdefault("parameters", {})
    source.setdefault("exports", {})
    source.setdefault("compatibility", {})
    source.setdefault("metadata", {"kind": "generic"})
    source.setdefault("base_weight", 1.0)
    source.setdefault("quality_score", 0.5)
    if source.get("template_source") and not source.get("positive_segments"):
        source["positive_segments"] = ({"segment_key": "default", "category": source.get("default_category") or "default", "template_source": source["template_source"], "weight": 1.0},)
    # Store the immutable AST alongside source text when the parser module is
    # available.  Parsing remains a domain responsibility; this best-effort
    # projection merely keeps restart snapshots self-contained.
    try:
        from .variation_dynamic_prompt import parse_prompt_template

        if not source.get("positive_segments_ast_json") and source.get("positive_segments"):
            source["positive_segments_ast_json"] = tuple(_value(parse_prompt_template(item["template_source"] if isinstance(item, Mapping) else getattr(item, "template_source", "")).ast) for item in source["positive_segments"])
        if source.get("negative_template_source") and not source.get("negative_template_ast_json"):
            source["negative_template_ast_json"] = _value(parse_prompt_template(source["negative_template_source"]).ast)
    except Exception:
        # The parser is optional during migration startup.  Invalid templates
        # are rejected by the domain/API before reaching production storage.
        pass
    source["component_revision_id"] = revision_id
    source["id"] = revision_id
    source["component_id"] = parent_id
    source["workspace_id"] = workspace_id
    source["project_id"] = project_id
    source["revision"] = revision
    source["immutable"] = True
    source["created_by_principal_id"] = principal_id
    source["created_at"] = _now()
    if not source.get("checksum") or not _HEX64_RE.fullmatch(str(source.get("checksum"))):
        semantic = {
            key: source.get(key)
            for key in (
                "label",
                "template_source",
                "default_category",
                "positive_segments",
                "negative_template_source",
                "positive_segment_asts",
                "positive_segments_ast_json",
                "negative_template_ast",
                "negative_template_ast_json",
                "parameters",
                "exports",
                "compatibility",
                "metadata",
                "base_weight",
                "quality_score",
            )
        }
        if source.get("natural_text"):
            semantic["natural_text"] = source["natural_text"]
        source["checksum"] = _digest(semantic)
    else:
        source["checksum"] = str(source["checksum"])
    # Persistence names used by the migration; domain projections use the
    # public positive_segment_asts/negative_template_ast aliases.
    source.setdefault("positive_segments_ast_json", source.get("positive_segment_asts", ()))
    source.setdefault("negative_template_ast_json", source.get("negative_template_ast", {}))
    source.setdefault("positive_segments_json", source.get("positive_segments", ()))
    source.setdefault("parameters_json", source.get("parameters", {}))
    source.setdefault("exports_json", source.get("exports", {}))
    source.setdefault("compatibility_json", source.get("compatibility", {}))
    source.setdefault("metadata_json", source.get("metadata", {}))
    # Re-run the public domain input validator when available.  This keeps
    # direct store callers subject to the same safe-template/weight/metadata
    # contract as HTTP callers while allowing persistence-only aliases above.
    input_cls = _domain_class("PromptComponentRevisionInput")
    if input_cls is not None:
        fields = getattr(input_cls, "model_fields", {}) or {}
        input_payload = {key: value for key, value in source.items() if key in fields}
        try:
            normalized = input_cls.model_validate(input_payload, context={"material_category": material_category})
            normalized_payload = normalized.model_dump(mode="json") if hasattr(normalized, "model_dump") else dict(normalized)
            source.update(normalized_payload)
            source["reference_assets_json"] = normalized_payload.get("reference_assets", [])
            source["provenance_json"] = normalized_payload.get("provenance", {})
            source["material_category"] = material_category
            checksum_fn = _domain_class("compute_prompt_component_revision_checksum")
            if callable(checksum_fn):
                source["checksum"] = str(checksum_fn(normalized))
        except Exception as exc:
            raise ValueError(f"invalid Prompt Component revision: {exc}") from exc
    return source


def _program_revision_input(payload: Mapping[str, Any], *, revision_id: str, parent_id: str, workspace_id: str, project_id: str, principal_id: str, revision: int) -> dict[str, Any]:
    source = _as_map(payload)
    nested = _get(source, "revision", "revision_input", "definition", default=None)
    if isinstance(nested, Mapping):
        merged = dict(nested)
        merged.update({key: value for key, value in source.items() if key not in {"revision", "revision_input", "definition"}})
        source = merged
    source.pop("id", None)
    source.pop("program_revision_id", None)
    source.pop("program_id", None)
    source.pop("workspace_id", None)
    source.pop("project_id", None)
    source.pop("revision", None)
    source.pop("created_by_principal_id", None)
    source.pop("created_at", None)
    source.setdefault("label", source.get("name") or parent_id)
    source.setdefault("program_kind", "generic")
    source.setdefault("stages", ())
    source.setdefault("required_role_ids", ())
    source.setdefault("max_party_size", 3)
    source.setdefault("compiler_version", "prompt-program-v2")
    definition = source.get("definition_json") or source.get("definition")
    if not isinstance(definition, Mapping):
        definition = {
            key: source.get(key)
            for key in ("label", "program_kind", "stages", "required_role_ids", "max_party_size", "compiler_version")
        }
    source["definition_json"] = _value(definition)
    source["program_revision_id"] = revision_id
    source["prompt_program_revision_id"] = revision_id
    source["id"] = revision_id
    source["program_id"] = parent_id
    source["prompt_program_id"] = parent_id
    source["workspace_id"] = workspace_id
    source["project_id"] = project_id
    source["revision"] = revision
    source["immutable"] = True
    source["created_by_principal_id"] = principal_id
    source["created_at"] = _now()
    source["checksum"] = str(source.get("checksum") or _digest({"definition": source["definition_json"], "label": source["label"]}))
    input_cls = _domain_class("PromptProgramRevisionInput")
    if input_cls is not None:
        fields = getattr(input_cls, "model_fields", {}) or {}
        try:
            normalized = input_cls.model_validate({key: value for key, value in source.items() if key in fields})
            source.update(normalized.model_dump(mode="json") if hasattr(normalized, "model_dump") else dict(normalized))
        except Exception as exc:
            raise ValueError(f"invalid Prompt Program revision: {exc}") from exc
    return source


def _schema_revision_input(payload: Mapping[str, Any], *, revision_id: str, parent_id: str, workspace_id: str, project_id: str, principal_id: str, revision: int) -> dict[str, Any]:
    source = _as_map(payload)
    nested = _get(source, "revision", "revision_input", "definition", default=None)
    if isinstance(nested, Mapping):
        merged = dict(nested)
        merged.update({key: value for key, value in source.items() if key not in {"revision", "revision_input", "definition"}})
        source = merged
    for key in ("id", "schema_revision_id", "schema_id", "workspace_id", "project_id", "revision", "created_by_principal_id", "created_at"):
        source.pop(key, None)
    source.setdefault("label", source.get("name") or parent_id)
    source.setdefault("prompt_dialect", "plain")
    source.setdefault("category_order", ("subject", "style", "quality"))
    source.setdefault("reusable_tags", ())
    source.setdefault("transform_rules", ())
    source.setdefault("compiler_version", "prompt-program-v2")
    source["definition_json"] = {
        key: _value(source.get(key))
        for key in ("label", "prompt_dialect", "category_order", "reusable_tags", "transform_rules", "compiler_version")
    }
    source["schema_revision_id"] = revision_id
    source["prompt_schema_revision_id"] = revision_id
    source["id"] = revision_id
    source["schema_id"] = parent_id
    source["prompt_schema_id"] = parent_id
    source["workspace_id"] = workspace_id
    source["project_id"] = project_id
    source["revision"] = revision
    source["immutable"] = True
    source["created_by_principal_id"] = principal_id
    source["created_at"] = _now()
    source["checksum"] = str(source.get("checksum") or _digest(source["definition_json"]))
    input_cls = _domain_class("PromptSchemaRevisionInput")
    if input_cls is not None:
        fields = getattr(input_cls, "model_fields", {}) or {}
        try:
            normalized = input_cls.model_validate({key: value for key, value in source.items() if key in fields})
            source.update(normalized.model_dump(mode="json") if hasattr(normalized, "model_dump") else dict(normalized))
        except Exception as exc:
            raise ValueError(f"invalid Prompt Schema revision: {exc}") from exc
    return source


class InMemoryPromptProgramStore:
    """Explicit fake-runtime store with append-only revision semantics."""

    is_fake = True

    def __init__(self, *, core_store: Any | None = None, run_store: Any | None = None) -> None:
        self._lock = RLock()
        self.core_store = core_store
        self.run_store = run_store
        self._components: dict[str, dict[str, Any]] = {}
        self._component_revisions: dict[str, dict[str, Any]] = {}
        self._component_revision_ids: dict[str, list[str]] = defaultdict(list)
        self._programs: dict[str, dict[str, Any]] = {}
        self._program_revisions: dict[str, dict[str, Any]] = {}
        self._program_revision_ids: dict[str, list[str]] = defaultdict(list)
        self._schemas: dict[str, dict[str, Any]] = {}
        self._schema_revisions: dict[str, dict[str, Any]] = {}
        self._schema_revision_ids: dict[str, list[str]] = defaultdict(list)
        self._previews: dict[str, dict[str, Any]] = {}
        self._combinations: dict[str, dict[str, Any]] = {}
        self._preview_snapshots: list[dict[str, Any]] = []
        self._combination_members: list[dict[str, Any]] = []
        self._fragment_pins: list[dict[str, Any]] = []
        self._bindings: dict[str, dict[str, Any]] = {}
        self._binding_by_operation: dict[tuple[str, str, str, str, str], str] = {}
        self._submit_operations: dict[tuple[str, str, str, str], tuple[str, ...]] = {}
        self._idempotency: dict[tuple[str, str, str, str], tuple[str, Any]] = {}
        self._import_receipts: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    # ---- generic identity/revision helpers ---------------------------------
    def _idem_get(self, parts: tuple[str, str, str, str], purpose: str, key: str, digest: str) -> Any:
        prior = self._idempotency.get((parts[0], parts[1], parts[2], f"{purpose}:{key}"))
        if prior is None:
            return None
        if prior[0] != digest:
            raise PromptProgramIdempotencyConflict("idempotency key was reused for another request")
        return copy.deepcopy(prior[1])

    def _idem_put(self, parts: tuple[str, str, str, str], purpose: str, key: str, digest: str, value: Any) -> None:
        self._idempotency[(parts[0], parts[1], parts[2], f"{purpose}:{key}")] = (digest, copy.deepcopy(value))

    @staticmethod
    def _in_scope(row: Mapping[str, Any], parts: tuple[str, str, str, str]) -> bool:
        return row.get("workspace_id") == parts[0] and row.get("project_id") == parts[1]

    def _component_revision_rows(self, component_id: str, parts: tuple[str, str, str, str] | None = None) -> list[dict[str, Any]]:
        rows = [self._component_revisions[item] for item in self._component_revision_ids.get(component_id, ())]
        if parts is not None:
            rows = [row for row in rows if self._in_scope(row, parts)]
        return sorted((copy.deepcopy(row) for row in rows), key=lambda row: (int(row.get("revision", 0)), str(row.get("id", ""))))

    def _component_view(self, component_id: str, parts: tuple[str, str, str, str]) -> Any:
        row = self._components.get(component_id)
        if row is None or not self._in_scope(row, parts):
            raise PromptProgramNotFound("Prompt Component not found")
        return _component_projection(_stable_component_payload(row, self._component_revision_rows(component_id, parts)))

    def _program_revisions_for(self, program_id: str, parts: tuple[str, str, str, str]) -> list[dict[str, Any]]:
        return sorted(
            (copy.deepcopy(self._program_revisions[item]) for item in self._program_revision_ids.get(program_id, ()) if self._in_scope(self._program_revisions[item], parts)),
            key=lambda row: (int(row.get("revision", 0)), str(row.get("id", ""))),
        )

    def _program_view(self, program_id: str, parts: tuple[str, str, str, str]) -> Any:
        row = self._programs.get(program_id)
        if row is None or not self._in_scope(row, parts):
            raise PromptProgramNotFound("Prompt Program not found")
        return _program_projection(_stable_program_payload(row, self._program_revisions_for(program_id, parts)))

    def _schema_revisions_for(self, schema_id: str, parts: tuple[str, str, str, str]) -> list[dict[str, Any]]:
        return sorted(
            (copy.deepcopy(self._schema_revisions[item]) for item in self._schema_revision_ids.get(schema_id, ()) if self._in_scope(self._schema_revisions[item], parts)),
            key=lambda row: (int(row.get("revision", 0)), str(row.get("id", ""))),
        )

    def _schema_view(self, schema_id: str, parts: tuple[str, str, str, str]) -> Any:
        row = self._schemas.get(schema_id)
        if row is None or not self._in_scope(row, parts):
            raise PromptProgramNotFound("Prompt Schema not found")
        return _schema_projection(_stable_schema_payload(row, self._schema_revisions_for(schema_id, parts)))

    # ---- Components ---------------------------------------------------------
    async def bulk_create_components(self, scope: Any, payloads: Sequence[Any], *, idempotency_key: str) -> Sequence[Any]:
        """Create canonical components atomically under one idempotency key."""

        parts = _write_scope(scope)
        source_items = tuple(_as_map(item) for item in payloads)
        if not 1 <= len(source_items) <= 200:
            raise ValueError("bulk component count must be between 1 and 200")
        key = _idempotency(idempotency_key)
        digest = _digest({"components": source_items})
        namespaces = tuple(_namespace(str(_get(item, "namespace_path", "path", default=""))) for item in source_items)
        if len(namespaces) != len(set(namespaces)):
            raise PromptProgramConflict("bulk component namespaces must be unique")
        with self._lock:
            replay = self._idem_get(parts, "component-bulk-create", key, digest)
            if replay is not None:
                return replay
            if any(
                row.get("workspace_id") == parts[0]
                and row.get("project_id") == parts[1]
                and row.get("namespace_path") in namespaces
                for row in self._components.values()
            ):
                raise PromptProgramConflict("component namespace already exists")
            snapshot = (
                copy.deepcopy(self._components),
                copy.deepcopy(self._component_revisions),
                copy.deepcopy(self._component_revision_ids),
            )
            try:
                results_list = []
                for item in source_items:
                    results_list.append(await self.create_component(scope, item))
                results = tuple(results_list)
            except Exception:
                self._components, self._component_revisions, self._component_revision_ids = snapshot
                raise
            self._idem_put(parts, "component-bulk-create", key, digest, results)
            return results

    async def create_component(self, scope: Any, payload: Any, *, idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        await _validate_reference_assets(self.core_store, scope, source)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({key: value for key, value in source.items() if key not in {"id", "component_id", "created_at"}})
        with self._lock:
            if key:
                replay = self._idem_get(parts, "component-create", key, digest)
                if replay is not None:
                    return replay
            namespace = _namespace(str(_get(source, "namespace_path", "path", default="")))
            kind = str(_get(source, "component_kind", "kind", default="selectable"))
            if kind not in {"selectable", "fragment"}:
                raise PromptProgramStoreError("invalid component kind")
            role_id = _get(source, "role_id", "role", default=None)
            role_id = unicodedata.normalize("NFKC", str(role_id)).strip().casefold() if role_id is not None else None
            if role_id is not None and not _ROLE_ID_RE.fullmatch(role_id):
                raise ValueError("invalid component role_id")
            if (kind == "selectable") != bool(role_id):
                raise PromptProgramStoreError("selectable components require role_id; fragments do not accept role_id")
            if any(row.get("workspace_id") == parts[0] and row.get("project_id") == parts[1] and row.get("namespace_path") == namespace for row in self._components.values()):
                raise PromptProgramConflict("component namespace already exists")
            material = _material_fields(source)
            handle = material.get("handle")
            if handle is not None and any(row.get("workspace_id") == parts[0] and row.get("project_id") == parts[1] and row.get("handle") is not None and row["handle"].casefold() == handle.casefold() for row in self._components.values()):
                raise PromptProgramConflict("component handle already exists")
            component_id = opaque_id("vpc")
            revision_id = opaque_id("vpcr")
            now = utc_now()
            revision_payload = _revision_input(source, revision_id=revision_id, parent_id=component_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=1, material_category=material.get("material_category"))
            row = {
                **material,
                "component_id": component_id,
                "id": component_id,
                "workspace_id": parts[0],
                "project_id": parts[1],
                "component_kind": kind,
                "role_id": role_id,
                "namespace_path": namespace,
                "status": "active",
                "latest_revision_id": revision_id,
                "created_by_principal_id": parts[2],
                "created_at": now,
                "updated_at": now,
            }
            self._components[component_id] = row
            self._component_revisions[revision_id] = revision_payload
            self._component_revision_ids[component_id].append(revision_id)
            result = self._component_view(component_id, parts)
            if key:
                self._idem_put(parts, "component-create", key, digest, result)
            return result

    async def append_component_revision(self, scope: Any, component_id: str, payload: Any, *, expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        await _validate_reference_assets(self.core_store, scope, source)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({"component_id": component_id, "expected_latest_revision_id": expected_latest_revision_id, "payload": source})
        with self._lock:
            if key:
                replay = self._idem_get(parts, "component-revision", key, digest)
                if replay is not None:
                    return replay
            row = self._components.get(component_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Component not found")
            if expected_latest_revision_id is not None and row.get("latest_revision_id") != expected_latest_revision_id:
                raise PromptProgramRevisionConflict("latest component revision is stale")
            revision_number = len(self._component_revision_ids.get(component_id, ())) + 1
            revision_id = opaque_id("vpcr")
            revision_payload = _revision_input(source, revision_id=revision_id, parent_id=component_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=revision_number, material_category=row.get("material_category"))
            self._component_revisions[revision_id] = revision_payload
            self._component_revision_ids[component_id].append(revision_id)
            row["latest_revision_id"] = revision_id
            row["updated_at"] = utc_now()
            result = self._component_view(component_id, parts)
            if key:
                self._idem_put(parts, "component-revision", key, digest, result)
            return result

    create_component_revision = append_component_revision

    async def update_component(self, scope: Any, component_id: str, payload: Any) -> Any:
        parts = _write_scope(scope)
        material = _material_fields(_as_map(payload))
        with self._lock:
            row = self._components.get(component_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Component not found")
            handle = material.get("handle")
            if handle is not None and any(other.get("component_id") != component_id and other.get("workspace_id") == parts[0] and other.get("project_id") == parts[1] and other.get("handle") is not None and other["handle"].casefold() == handle.casefold() for other in self._components.values()):
                raise PromptProgramConflict("component handle already exists")
            row.update(material)
            row["updated_at"] = utc_now()
            return self._component_view(component_id, parts)

    async def list_component_catalog(self, scope: Any) -> Sequence[dict[str, Any]]:
        """本文を参照せず、最新リビジョンの表示用識別情報だけを返す。"""
        parts = _scope(scope)
        with self._lock:
            result = []
            for row in self._components.values():
                if not self._in_scope(row, parts):
                    continue
                revision = self._component_revisions.get(row["latest_revision_id"])
                if revision is None:
                    continue
                result.append({"component_id": row["component_id"], "latest_revision_id": row["latest_revision_id"],
                               "namespace_path": row["namespace_path"], "component_kind": row["component_kind"],
                               "role_id": row.get("role_id"), "status": row["status"], "label": revision["label"]})
            return tuple(sorted(result, key=lambda item: (item["namespace_path"], item["component_id"])))

    async def list_material_mentions(self, scope: Any, *, material_category: str | None = None) -> Sequence[dict[str, Any]]:
        """Postgres 版と同じ形で、handle 付き素材の最新 revision 表示情報を返す。"""
        result = []
        for component in await self.list_components(scope, material_category=material_category, include_revisions=True):
            row = _as_map(component)
            if not _get(row, "handle", default=None):
                continue
            latest = _as_map(_get(row, "latest_revision", default={}) or {})
            result.append({
                "component_id": _get(row, "component_id", "id"),
                "latest_revision_id": _get(row, "latest_revision_id"),
                "handle": _get(row, "handle"),
                "aliases_json": list(_get(row, "aliases", "aliases_json", default=[]) or []),
                "material_category": _get(row, "material_category", default=None),
                "status": _get(row, "status", default="active"),
                "label": _get(latest, "label", default=""),
                "checksum": _get(latest, "checksum", default=""),
                "reference_assets_json": list(_get(latest, "reference_assets", "reference_assets_json", default=[]) or []),
            })
        return tuple(sorted(result, key=lambda item: (str(item["handle"]), str(item["component_id"]))))

    async def list_components(self, scope: Any, *, role_id: str | None = None, status: str | None = None, namespace_prefix: str | None = None, component_kind: str | None = None, material_category: str | None = None, include_revisions: bool = True) -> Sequence[Any]:
        parts = _scope(scope)
        with self._lock:
            rows = [row for row in self._components.values() if self._in_scope(row, parts)]
            if role_id is not None:
                rows = [row for row in rows if row.get("role_id") == role_id]
            if status is not None:
                rows = [row for row in rows if row.get("status") == status]
            if component_kind is not None:
                rows = [row for row in rows if row.get("component_kind") == component_kind]
            if material_category is not None:
                rows = [row for row in rows if row.get("material_category") == material_category]
            if namespace_prefix is not None:
                prefix = _namespace(namespace_prefix)
                rows = [row for row in rows if row.get("namespace_path", "") == prefix or row.get("namespace_path", "").startswith(prefix + "/")]
            rows.sort(key=lambda row: (str(row.get("namespace_path", "")), str(row.get("component_id", ""))))
            if include_revisions:
                return tuple(self._component_view(row["component_id"], parts) for row in rows)
            return tuple(_domain_model({**row, "aliases": row.get("aliases_json", [])}, "PromptComponent") for row in rows)

    async def get_component(self, scope: Any, component_id: str, *, include_revisions: bool = True) -> Any:
        parts = _scope(scope)
        with self._lock:
            if include_revisions:
                return self._component_view(component_id, parts)
            row = self._components.get(component_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Component not found")
            return _domain_model({**row, "aliases": row.get("aliases_json", [])}, "PromptComponent")

    async def get_component_revision(self, scope: Any, revision_id: str) -> Any:
        parts = _scope(scope)
        with self._lock:
            row = self._component_revisions.get(revision_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Component revision not found")
            return _domain_model(row, "PromptComponentRevision")

    async def get_latest_component_revision(self, scope: Any, component_id: str) -> Any:
        component = await self.get_component(scope, component_id, include_revisions=True)
        latest = _get(_as_map(component), "latest_revision", default=None)
        if latest is None:
            raise PromptProgramNotFound("Prompt Component revision not found")
        return _domain_model(_as_map(latest), "PromptComponentRevision")

    async def validate_template(self, scope: Any, payload: Any) -> Any:
        """Validate/compile a template without mutating component state."""
        _write_scope(scope)
        source = _as_map(payload)
        text = str(_get(source, "template_source", "source", default=""))
        try:
            from .variation_dynamic_prompt import parse_prompt_template

            parsed = parse_prompt_template(text)
            return _value(parsed)
        except ImportError as exc:
            raise PromptProgramStoreUnavailable("Prompt template parser is not configured") from exc

    async def archive_component(self, scope: Any, component_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_component_status(scope, component_id, "archived", expected_latest_revision_id)

    async def restore_component(self, scope: Any, component_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_component_status(scope, component_id, "active", expected_latest_revision_id)

    async def _set_component_status(self, scope: Any, component_id: str, status: str, expected_latest_revision_id: str | None) -> Any:
        parts = _write_scope(scope)
        with self._lock:
            row = self._components.get(component_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Component not found")
            if expected_latest_revision_id is not None and row.get("latest_revision_id") != expected_latest_revision_id:
                raise PromptProgramRevisionConflict("latest component revision is stale")
            row["status"] = status
            row["updated_at"] = utc_now()
            return self._component_view(component_id, parts)

    # ---- Program / Schema --------------------------------------------------
    async def _create_stable(self, scope: Any, payload: Any, *, kind: Literal["program", "schema"], idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({key_: val for key_, val in source.items() if key_ not in {"id", f"{kind}_id", "created_at"}})
        with self._lock:
            purpose = f"{kind}-create"
            if key:
                replay = self._idem_get(parts, purpose, key, digest)
                if replay is not None:
                    return replay
            stable_id = opaque_id("vpg" if kind == "program" else "vps")
            revision_id = opaque_id("vpgr" if kind == "program" else "vpsr")
            now = utc_now()
            if kind == "program":
                revisions = self._program_revisions
                revision_ids = self._program_revision_ids
                stable = {"program_id": stable_id, "id": stable_id, "workspace_id": parts[0], "project_id": parts[1], "label": str(_get(source, "label", "name", default=stable_id)), "status": "active", "latest_revision_id": revision_id, "created_by_principal_id": parts[2], "created_at": now, "updated_at": now}
                revision = _program_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=1)
                self._programs[stable_id] = stable
                revisions[revision_id] = revision
                revision_ids[stable_id].append(revision_id)
                result = self._program_view(stable_id, parts)
            else:
                revisions = self._schema_revisions
                revision_ids = self._schema_revision_ids
                stable = {"schema_id": stable_id, "id": stable_id, "workspace_id": parts[0], "project_id": parts[1], "label": str(_get(source, "label", "name", default=stable_id)), "status": "active", "latest_revision_id": revision_id, "created_by_principal_id": parts[2], "created_at": now, "updated_at": now}
                revision = _schema_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=1)
                self._schemas[stable_id] = stable
                revisions[revision_id] = revision
                revision_ids[stable_id].append(revision_id)
                result = self._schema_view(stable_id, parts)
            if key:
                self._idem_put(parts, purpose, key, digest, result)
            return result

    async def create_program(self, scope: Any, payload: Any, *, idempotency_key: str | None = None) -> Any:
        return await self._create_stable(scope, payload, kind="program", idempotency_key=idempotency_key)

    async def create_schema(self, scope: Any, payload: Any, *, idempotency_key: str | None = None) -> Any:
        return await self._create_stable(scope, payload, kind="schema", idempotency_key=idempotency_key)

    async def _append_stable_revision(self, scope: Any, stable_id: str, payload: Any, *, kind: Literal["program", "schema"], expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({"stable_id": stable_id, "expected_latest_revision_id": expected_latest_revision_id, "payload": source})
        with self._lock:
            purpose = f"{kind}-revision"
            if key:
                replay = self._idem_get(parts, purpose, key, digest)
                if replay is not None:
                    return replay
            if kind == "program":
                stable = self._programs.get(stable_id)
                if stable is None or not self._in_scope(stable, parts):
                    raise PromptProgramNotFound("Prompt Program not found")
                if expected_latest_revision_id is not None and stable.get("latest_revision_id") != expected_latest_revision_id:
                    raise PromptProgramRevisionConflict("latest Prompt Program revision is stale")
                revs = self._program_revision_ids[stable_id]
                revision_id = opaque_id("vpgr")
                revision = _program_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=len(revs) + 1)
                self._program_revisions[revision_id] = revision
                revs.append(revision_id)
                stable["latest_revision_id"] = revision_id
                stable["updated_at"] = utc_now()
                result = self._program_view(stable_id, parts)
            else:
                stable = self._schemas.get(stable_id)
                if stable is None or not self._in_scope(stable, parts):
                    raise PromptProgramNotFound("Prompt Schema not found")
                if expected_latest_revision_id is not None and stable.get("latest_revision_id") != expected_latest_revision_id:
                    raise PromptProgramRevisionConflict("latest Prompt Schema revision is stale")
                revs = self._schema_revision_ids[stable_id]
                revision_id = opaque_id("vpsr")
                revision = _schema_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=len(revs) + 1)
                self._schema_revisions[revision_id] = revision
                revs.append(revision_id)
                stable["latest_revision_id"] = revision_id
                stable["updated_at"] = utc_now()
                result = self._schema_view(stable_id, parts)
            if key:
                self._idem_put(parts, purpose, key, digest, result)
            return result

    async def append_program_revision(self, scope: Any, program_id: str, payload: Any, *, expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        return await self._append_stable_revision(scope, program_id, payload, kind="program", expected_latest_revision_id=expected_latest_revision_id, idempotency_key=idempotency_key)

    create_program_revision = append_program_revision

    async def append_schema_revision(self, scope: Any, schema_id: str, payload: Any, *, expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        return await self._append_stable_revision(scope, schema_id, payload, kind="schema", expected_latest_revision_id=expected_latest_revision_id, idempotency_key=idempotency_key)

    create_schema_revision = append_schema_revision

    async def list_programs(self, scope: Any, *, status: str | None = None) -> Sequence[Any]:
        parts = _scope(scope)
        with self._lock:
            rows = [row for row in self._programs.values() if self._in_scope(row, parts) and (status is None or row.get("status") == status)]
            rows.sort(key=lambda row: (str(row.get("label", "")), str(row.get("program_id", ""))))
            return tuple(self._program_view(row["program_id"], parts) for row in rows)

    async def list_schemas(self, scope: Any, *, status: str | None = None) -> Sequence[Any]:
        parts = _scope(scope)
        with self._lock:
            rows = [row for row in self._schemas.values() if self._in_scope(row, parts) and (status is None or row.get("status") == status)]
            rows.sort(key=lambda row: (str(row.get("label", "")), str(row.get("schema_id", ""))))
            return tuple(self._schema_view(row["schema_id"], parts) for row in rows)

    async def get_program(self, scope: Any, program_id: str, *, include_revisions: bool = True) -> Any:
        parts = _scope(scope)
        with self._lock:
            row = self._programs.get(program_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Program not found")
            return self._program_view(program_id, parts) if include_revisions else _domain_model(row, "PromptProgram")

    async def get_schema(self, scope: Any, schema_id: str, *, include_revisions: bool = True) -> Any:
        parts = _scope(scope)
        with self._lock:
            row = self._schemas.get(schema_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Schema not found")
            return self._schema_view(schema_id, parts) if include_revisions else _domain_model(row, "PromptSchema")

    async def get_program_revision(self, scope: Any, revision_id: str) -> Any:
        parts = _scope(scope)
        with self._lock:
            row = self._program_revisions.get(revision_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Program revision not found")
            return _domain_model(row, "PromptProgramRevision")

    async def get_latest_program_revision(self, scope: Any, program_id: str) -> Any:
        program = await self.get_program(scope, program_id, include_revisions=True)
        latest = _get(_as_map(program), "latest_revision", default=None)
        if latest is None:
            raise PromptProgramNotFound("Prompt Program revision not found")
        return _domain_model(_as_map(latest), "PromptProgramRevision")

    async def get_schema_revision(self, scope: Any, revision_id: str) -> Any:
        parts = _scope(scope)
        with self._lock:
            row = self._schema_revisions.get(revision_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Schema revision not found")
            return _domain_model(row, "PromptSchemaRevision")

    async def get_latest_schema_revision(self, scope: Any, schema_id: str) -> Any:
        schema = await self.get_schema(scope, schema_id, include_revisions=True)
        latest = _get(_as_map(schema), "latest_revision", default=None)
        if latest is None:
            raise PromptProgramNotFound("Prompt Schema revision not found")
        return _domain_model(_as_map(latest), "PromptSchemaRevision")

    async def archive_program(self, scope: Any, program_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status(scope, program_id, "program", "archived", expected_latest_revision_id)

    async def restore_program(self, scope: Any, program_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status(scope, program_id, "program", "active", expected_latest_revision_id)

    async def archive_schema(self, scope: Any, schema_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status(scope, schema_id, "schema", "archived", expected_latest_revision_id)

    async def restore_schema(self, scope: Any, schema_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status(scope, schema_id, "schema", "active", expected_latest_revision_id)

    async def _set_stable_status(self, scope: Any, stable_id: str, kind: Literal["program", "schema"], status: str, expected_latest_revision_id: str | None) -> Any:
        parts = _write_scope(scope)
        with self._lock:
            rows = self._programs if kind == "program" else self._schemas
            row = rows.get(stable_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound(f"Prompt {kind.title()} not found")
            if expected_latest_revision_id is not None and row.get("latest_revision_id") != expected_latest_revision_id:
                raise PromptProgramRevisionConflict(f"latest Prompt {kind.title()} revision is stale")
            row["status"] = status
            row["updated_at"] = utc_now()
            return self._program_view(stable_id, parts) if kind == "program" else self._schema_view(stable_id, parts)

    # ---- Preview/combination snapshots -------------------------------------
    async def save_preview(self, scope: Any, preview: Any = None, *, request: Any = None, idempotency_key: str | None = None, **kwargs: Any) -> Any:
        parts = _write_scope(scope)
        source = _as_map(preview if preview is not None else request if request is not None else kwargs)
        source.update({key: _value(value) for key, value in kwargs.items() if key not in source})
        if source.get("program_revision_id") and not source.get("prompt_program_revision_id"):
            source["prompt_program_revision_id"] = source["program_revision_id"]
        # V2 immutable Preview rows must satisfy the 0023 check constraint
        # even when callers pass the compact public request shape.
        source["schema_version"] = source.get("schema_version") or "2.0"
        source["compiler_version"] = source.get("compiler_version") or "prompt-program-v2"
        preview_id = str(_get(source, "preview_id", "id", default="") or opaque_id("vpre"))
        key = _get(source, "idempotency_key", default=idempotency_key)
        key = _idempotency(key) if key else None
        digest = str(_get(source, "request_digest", default="") or _digest({key_: value for key_, value in source.items() if key_ not in {"preview_id", "id", "created_at"}}))
        with self._lock:
            if key:
                replay = self._idem_get(parts, "preview-create", key, digest)
                if replay is not None:
                    return replay
            existing = self._previews.get(preview_id)
            if existing is not None:
                if not self._in_scope(existing, parts):
                    raise PromptProgramNotFound("Prompt Preview not found")
                if existing.get("request_digest") != digest:
                    raise PromptProgramIdempotencyConflict("preview id was reused for another request")
                return copy.deepcopy(existing)
            source.update({"preview_id": preview_id, "id": preview_id, "workspace_id": parts[0], "project_id": parts[1], "principal_id": parts[2], "request_digest": digest, "created_at": _now(source.get("created_at"))})
            source.setdefault("schema_version", "2.0")
            source.setdefault("compiler_version", "prompt-program-v2")
            source.setdefault("combinations", ())
            source.setdefault("component_snapshots", source.get("preview_component_snapshots", ()))
            source.setdefault("fragment_revisions", source.get("pinned_fragment_revisions", ()))
            self._previews[preview_id] = copy.deepcopy(source)
            self._persist_preview_children(source, parts)
            for item in source.get("combinations", ()) or ():
                item_map = _as_map(item)
                combination_id = str(_get(item_map, "combination_id", "id", default=opaque_id("vcom")))
                item_map.update({"combination_id": combination_id, "id": combination_id, "preview_id": preview_id, "workspace_id": parts[0], "project_id": parts[1]})
                self._combinations[combination_id] = copy.deepcopy(item_map)
                self._persist_combination_children(item_map, parts)
            result = copy.deepcopy(self._previews[preview_id])
            if key:
                self._idem_put(parts, "preview-create", key, digest, result)
            return result

    create_preview = save_preview
    create_preview_snapshot = save_preview
    save_preview_snapshot = save_preview
    persist_preview = save_preview

    def _persist_preview_children(self, source: Mapping[str, Any], parts: tuple[str, str, str, str]) -> None:
        preview_id = str(_get(source, "preview_id", "id"))
        snapshots = _get(source, "component_snapshots", "preview_component_snapshots", default=()) or ()
        for item in snapshots:
            row = _as_map(item)
            row.update({"preview_id": preview_id, "workspace_id": parts[0], "project_id": parts[1], "created_at": _now(row.get("created_at"))})
            self._preview_snapshots.append(copy.deepcopy(row))
        pins = list(_get(source, "fragment_revisions", "pinned_fragment_revisions", "preview_fragment_revisions", default=()) or ())
        pins.extend(_get(source, "prompt_fragment_provenance", default=()) or ())
        if not _get(source, "prompt_fragment_provenance", default=None):
            for combination in _get(source, "combinations", default=()) or ():
                pins.extend(_get(combination, "prompt_fragment_provenance", default=()) or ())
        seen_paths: set[str] = set()
        for item in pins:
            row = _as_map(item)
            namespace = str(row.get("namespace_path") or row.get("namespace") or "")
            if not namespace or namespace in seen_paths:
                continue
            seen_paths.add(namespace)
            row.setdefault("namespace_path", namespace)
            if "component_checksum" not in row and row.get("checksum"):
                row["component_checksum"] = row["checksum"]
            row.update({"preview_id": preview_id, "workspace_id": parts[0], "project_id": parts[1], "created_at": _now(row.get("created_at"))})
            self._fragment_pins.append(copy.deepcopy(row))

    def _persist_combination_children(self, source: Mapping[str, Any], parts: tuple[str, str, str, str]) -> None:
        combination_id = str(_get(source, "combination_id", "id"))
        members = _get(source, "members", "component_members", "combination_component_members", default=()) or ()
        for item in members:
            row = _as_map(item)
            row.update({"combination_id": combination_id, "workspace_id": parts[0], "project_id": parts[1], "created_at": _now(row.get("created_at"))})
            self._combination_members.append(copy.deepcopy(row))

    async def get_preview(self, scope: Any, preview_id: str) -> Any:
        parts = _scope(scope)
        with self._lock:
            row = self._previews.get(preview_id)
            if row is None or not self._in_scope(row, parts):
                raise PromptProgramNotFound("Prompt Preview not found")
            result = copy.deepcopy(row)
            combinations = [copy.deepcopy(item) for item in self._combinations.values() if item.get("preview_id") == preview_id and self._in_scope(item, parts)]
            combinations.sort(key=lambda item: (int(item.get("ordinal", 0)), str(item.get("combination_id", item.get("id", "")))))
            if combinations:
                result["combinations"] = tuple(combinations)
            result["component_snapshots"] = tuple(copy.deepcopy(item) for item in self._preview_snapshots if item.get("preview_id") == preview_id and self._in_scope(item, parts))
            result["fragment_revisions"] = tuple(copy.deepcopy(item) for item in self._fragment_pins if item.get("preview_id") == preview_id and self._in_scope(item, parts))
            return _domain_model(result, "PromptProgramPreview", "VariationProgramPreview", "PromptPreview")

    async def list_previews(self, scope: Any, *, limit: int = 20) -> Sequence[Any]:
        parts = _scope(scope)
        if limit < 1:
            raise PromptProgramStoreError("preview limit must be positive")
        with self._lock:
            rows = [row for row in self._previews.values() if self._in_scope(row, parts) and row.get("principal_id") == parts[2]]
            rows.sort(key=lambda row: (str(row.get("created_at", "")), str(row.get("preview_id", row.get("id", "")))), reverse=True)
            return tuple(copy.deepcopy(row) for row in rows[:limit])

    async def get_combination(self, scope: Any, preview_id: str, combination_id: str) -> Any:
        parts = _scope(scope)
        with self._lock:
            preview = self._previews.get(preview_id)
            row = self._combinations.get(combination_id)
            if preview is None or row is None or row.get("preview_id") != preview_id or not self._in_scope(preview, parts):
                raise PromptProgramNotFound("Prompt combination not found")
            result = copy.deepcopy(row)
            result["members"] = tuple(copy.deepcopy(item) for item in self._combination_members if item.get("combination_id") == combination_id and self._in_scope(item, parts))
            return _domain_model(result, "PromptProgramCombination", "VariationProgramCombination", "PromptCombination")

    async def list_preview_component_snapshots(self, scope: Any, preview_id: str) -> tuple[dict[str, Any], ...]:
        parts = _scope(scope)
        with self._lock:
            if preview_id not in self._previews or not self._in_scope(self._previews[preview_id], parts):
                raise PromptProgramNotFound("Prompt Preview not found")
            return tuple(copy.deepcopy(item) for item in self._preview_snapshots if item.get("preview_id") == preview_id and self._in_scope(item, parts))

    get_preview_component_snapshots = list_preview_component_snapshots

    async def list_preview_fragment_revisions(self, scope: Any, preview_id: str) -> tuple[dict[str, Any], ...]:
        parts = _scope(scope)
        with self._lock:
            if preview_id not in self._previews or not self._in_scope(self._previews[preview_id], parts):
                raise PromptProgramNotFound("Prompt Preview not found")
            return tuple(copy.deepcopy(item) for item in self._fragment_pins if item.get("preview_id") == preview_id and self._in_scope(item, parts))

    get_preview_fragment_revisions = list_preview_fragment_revisions

    async def list_combination_component_members(self, scope: Any, combination_id: str) -> tuple[dict[str, Any], ...]:
        parts = _scope(scope)
        with self._lock:
            if combination_id not in self._combinations or not self._in_scope(self._combinations[combination_id], parts):
                raise PromptProgramNotFound("Prompt combination not found")
            return tuple(copy.deepcopy(item) for item in self._combination_members if item.get("combination_id") == combination_id and self._in_scope(item, parts))

    get_combination_component_members = list_combination_component_members

    async def reroll_preview(self, scope: Any, preview_id: str, request: Any, *, max_prompt_length: int = 100_000) -> Any:
        """Persist a child Preview while retaining the parent snapshot pins.

        Candidate solving is domain-owned; this adapter accepts a solver
        supplied ``combinations`` payload when present and otherwise clones
        the source combination set as a safe persistence fallback.
        """
        parts = _write_scope(scope)
        source_request = _as_map(request)
        with self._lock:
            parent = self._previews.get(preview_id)
            if parent is None or not self._in_scope(parent, parts):
                raise PromptProgramNotFound("Prompt Preview not found")
            source_combination_id = str(_get(source_request, "source_combination_id", default=""))
            if source_combination_id and (source_combination_id not in self._combinations or self._combinations[source_combination_id].get("preview_id") != preview_id):
                raise PromptProgramNotFound("source Prompt combination not found")
            child = copy.deepcopy(parent)
            child.pop("preview_id", None)
            child.pop("id", None)
            child["parent_preview_id"] = preview_id
            child["source_combination_id"] = source_combination_id or None
            child["idempotency_key"] = _get(source_request, "idempotency_key", default=None)
            child["master_seed"] = int(_get(source_request, "master_seed", default=child.get("master_seed", 0)) or 0)
            supplied = _get(source_request, "combinations", default=None)
            source_combinations = supplied if supplied is not None else [item for item in self._combinations.values() if item.get("preview_id") == preview_id]
            child["combinations"] = []
            for item in source_combinations or ():
                combination = copy.deepcopy(_as_map(item))
                combination.pop("combination_id", None)
                combination.pop("id", None)
                combination["preview_id"] = None
                child["combinations"].append(combination)
            return await self.save_preview(scope, child, idempotency_key=child.get("idempotency_key"), max_prompt_length=max_prompt_length)

    async def save_combination(self, scope: Any, combination: Any, *, preview_id: str | None = None) -> Any:
        """Persist one immutable combination under an existing preview.

        Solver callers commonly persist combinations separately from the
        preview header.  Keep this path idempotent by combination ID and make
        the preview relationship explicit rather than aliasing ``save_preview``.
        """
        parts = _write_scope(scope)
        source = _as_map(combination)
        with self._lock:
            combination_id = str(_get(source, "combination_id", "id", default=opaque_id("vcom")))
            parent_id = str(_get(source, "preview_id", default=preview_id or ""))
            if not parent_id or parent_id not in self._previews or not self._in_scope(self._previews[parent_id], parts):
                raise PromptProgramNotFound("Prompt Preview not found")
            existing = self._combinations.get(combination_id)
            if existing is not None:
                if existing.get("preview_id") != parent_id or not self._in_scope(existing, parts):
                    raise PromptProgramConflict("combination ID is already used in another scope")
                return copy.deepcopy(existing)
            source.update({"combination_id": combination_id, "id": combination_id, "preview_id": parent_id, "workspace_id": parts[0], "project_id": parts[1], "created_at": _now(source.get("created_at"))})
            self._combinations[combination_id] = copy.deepcopy(source)
            self._persist_combination_children(source, parts)
            return copy.deepcopy(source)

    # ---- submit/run bridge --------------------------------------------------
    async def list_run_bindings_for_operation(self, scope: Any, *, operation_idempotency_key: str) -> tuple[Any, ...]:
        parts = _scope(scope)
        key = _idempotency(operation_idempotency_key)
        with self._lock:
            rows = [row for row in self._bindings.values() if (row.get("workspace_id"), row.get("project_id"), row.get("principal_id"), row.get("operation_idempotency_key")) == (parts[0], parts[1], parts[2], key)]
            rows.sort(key=lambda row: (str(row.get("created_at", "")), str(row.get("binding_id", row.get("id", "")))))
            return tuple(copy.deepcopy(row) for row in rows)

    async def claim_submit_operation(self, scope: Any, *, preview_id: str, combination_ids: Sequence[str], operation_idempotency_key: str) -> tuple[str, ...]:
        parts = _write_scope(scope)
        key = _idempotency(operation_idempotency_key)
        canonical = tuple(sorted(str(value) for value in combination_ids))
        if not canonical or len(canonical) != len(tuple(combination_ids)):
            raise PromptProgramStoreError("submit Combination IDs must be unique")
        with self._lock:
            preview = self._previews.get(preview_id)
            if preview is None or not self._in_scope(preview, parts):
                raise PromptProgramNotFound("Prompt Preview not found")
            if any(item not in self._combinations or self._combinations[item].get("preview_id") != preview_id for item in canonical):
                raise PromptProgramNotFound("Prompt combination not found")
            op = (parts[0], parts[1], parts[2], key)
            prior = self._submit_operations.get(op)
            if prior is not None and prior != canonical:
                raise PromptProgramIdempotencyConflict("submit idempotency key was reused for another Combination set")
            self._submit_operations[op] = canonical
            return canonical

    async def bind_run(self, scope: Any, *, preview_id: str, combination_id: str, run_id: str, operation_idempotency_key: str, derived_run_idempotency_key: str) -> Any:
        parts = _write_scope(scope)
        operation_key = _idempotency(operation_idempotency_key)
        if not derived_run_idempotency_key:
            raise PromptProgramStoreError("derived run idempotency key is required")
        with self._lock:
            preview = self._previews.get(preview_id)
            combination = self._combinations.get(combination_id)
            if preview is None or combination is None or combination.get("preview_id") != preview_id or not self._in_scope(preview, parts):
                raise PromptProgramNotFound("Prompt Preview or combination not found")
            op = (parts[0], parts[1], parts[2], operation_key)
            claimed = self._submit_operations.get(op)
            if claimed is not None and combination_id not in claimed:
                raise PromptProgramConflict("operation idempotency key was reused for another combination")
            index = (*op, combination_id)
            existing = self._binding_by_operation.get(index)
            if existing:
                return copy.deepcopy(self._bindings[existing])
            for row in self._bindings.values():
                if (row.get("workspace_id"), row.get("project_id"), row.get("run_id")) == (parts[0], parts[1], run_id):
                    return copy.deepcopy(row)
            binding_id = opaque_id("vbind")
            row = {"binding_id": binding_id, "id": binding_id, "workspace_id": parts[0], "project_id": parts[1], "principal_id": parts[2], "preview_id": preview_id, "combination_id": combination_id, "run_id": run_id, "operation_idempotency_key": operation_key, "derived_run_idempotency_key": derived_run_idempotency_key, "created_at": utc_now()}
            self._bindings[binding_id] = row
            self._binding_by_operation[index] = binding_id
            return copy.deepcopy(row)

    async def get_run_binding(self, scope: Any, *, combination_id: str, operation_idempotency_key: str) -> Any | None:
        rows = await self.list_run_bindings_for_operation(scope, operation_idempotency_key=operation_idempotency_key)
        return next((row for row in rows if row.get("combination_id") == combination_id), None)

    async def component_stats(self, scope: Any, component_ids: Sequence[str] | None = None, *, recent_window: int = 20) -> dict[str, dict[str, float | int]]:
        """Return V2 usage and Evaluation-backed feedback statistics."""
        parts = _scope(scope)
        wanted = {str(item) for item in component_ids} if component_ids is not None else set(self._components)
        with self._lock:
            bindings = [row for row in self._bindings.values() if self._in_scope(row, parts) and row.get("principal_id") == parts[2]]
            bindings.sort(key=lambda row: (str(row.get("created_at", "")), str(row.get("binding_id", row.get("id", "")))), reverse=True)
            output_versions = getattr(self.run_store, "_output_versions", {})
            evaluations = getattr(self.core_store, "evaluations", {})
            if not isinstance(output_versions, Mapping):
                output_versions = {}
            if isinstance(evaluations, Mapping):
                evaluation_rows = tuple(evaluations.values())
            else:
                evaluation_rows = ()
            result: dict[str, dict[str, float | int]] = {item: {"use_count": 0, "recent_count": 0, "feedback_mean": 0.0} for item in wanted}
            for index, binding in enumerate(bindings):
                members = [item for item in self._combination_members if item.get("combination_id") == binding.get("combination_id") and self._in_scope(item, parts)]
                component_ids_for_run = {str(item.get("component_id", "")) for item in members}
                component_ids_for_run.discard("")
                run_id = str(binding.get("run_id", ""))
                output_ids = {
                    str(getattr(output, "output_version_id", getattr(output, "id", "")))
                    for output in output_versions.values()
                    if str(getattr(output, "run_id", "")) == run_id
                    and getattr(output, "workspace_id", None) == parts[0]
                    and getattr(output, "project_id", None) == parts[1]
                }
                matching = [
                    evaluation
                    for evaluation in evaluation_rows
                    if str(getattr(getattr(evaluation, "source_type", ""), "value", getattr(evaluation, "source_type", ""))) == "output_version"
                    and str(getattr(evaluation, "source_id", "")) in output_ids
                    and getattr(evaluation, "workspace_id", None) == parts[0]
                    and getattr(evaluation, "project_id", None) == parts[1]
                    and getattr(evaluation, "evaluator_principal_id", None) == parts[2]
                ]
                latest = max(matching, key=lambda item: (str(getattr(item, "created_at", "")), str(getattr(item, "evaluation_id", getattr(item, "id", ""))))) if matching else None
                for component_id in component_ids_for_run & wanted:
                    bucket = result.setdefault(component_id, {"use_count": 0, "recent_count": 0, "feedback_mean": 0.0})
                    bucket["use_count"] = int(bucket["use_count"]) + 1
                    if index < recent_window:
                        bucket["recent_count"] = int(bucket["recent_count"]) + 1
                    if latest is not None:
                        bucket["feedback_mean"] = _decision_score(getattr(latest, "decision", ""))
            return result

    get_component_stats = component_stats

    async def create_import_receipt(self, scope: Any, *, source_kind: str, source_digest: str, idempotency_key: str, summary: Mapping[str, Any], applied: bool = False) -> Any:
        parts = _write_scope(scope)
        key = _idempotency(idempotency_key)
        if not _HEX64_RE.fullmatch(source_digest):
            raise PromptProgramStoreError("source_digest must be SHA-256")
        index = (parts[0], parts[1], parts[2], key)
        with self._lock:
            prior = self._import_receipts.get(index)
            digest = _digest({"source_kind": source_kind, "source_digest": source_digest, "summary": summary, "applied": applied})
            if prior is not None:
                if prior.get("operation_digest") != digest:
                    raise PromptProgramIdempotencyConflict("import idempotency key was reused for another source")
                return copy.deepcopy(prior)
            receipt_id = opaque_id("vimp")
            receipt = {"import_receipt_id": receipt_id, "id": receipt_id, "workspace_id": parts[0], "project_id": parts[1], "principal_id": parts[2], "source_kind": source_kind, "source_digest": source_digest, "idempotency_key": key, "summary_json": _value(summary), "applied": bool(applied), "operation_digest": digest, "created_at": utc_now()}
            self._import_receipts[index] = receipt
            return copy.deepcopy(receipt)

    save_import_receipt = create_import_receipt

    async def record_import_receipt(self, scope: Any, payload: Any = None, **kwargs: Any) -> Any:
        source = _as_map(payload or kwargs)
        return await self.create_import_receipt(
            scope,
            source_kind=str(_get(source, "source_kind", default="variation_library")),
            source_digest=str(_get(source, "source_digest", default="")),
            idempotency_key=str(_get(source, "idempotency_key", default="")),
            summary=_get(source, "summary", "summary_json", default={}) or {},
            applied=bool(_get(source, "applied", default=False)),
        )

    # Explicit route/integration aliases retained for early V2 callers.
    create_prompt_component = create_component
    get_prompt_component = get_component
    list_prompt_components = list_components
    create_prompt_program = create_program
    get_prompt_program = get_program
    list_prompt_programs = list_programs
    create_prompt_schema = create_schema
    get_prompt_schema = get_schema
    list_prompt_schemas = list_schemas
    get_program_preview = get_preview
    create_program_preview = create_preview


class PostgresPromptProgramStore:
    """Durable PostgreSQL adapter mirroring :class:`InMemoryPromptProgramStore`."""

    is_fake = False

    def __init__(self, session_factory: Any, *args: Any, session: Any = None, **kwargs: Any) -> None:
        del args
        self.core_store = kwargs.pop("core_store", None)
        if session_factory is None and session is None:
            raise PromptProgramStoreUnavailable("PostgreSQL Prompt Program store is not configured")
        self.session_factory = session_factory
        self._session = session

    def _sessions(self) -> Any:
        if self._session is not None:
            return self._session
        return self.session_factory() if callable(self.session_factory) else self.session_factory

    async def ensure_builtin_prompt_resources(self, scope: Any) -> dict[str, Any]:
        """Idempotently provision project-scoped server-owned builtins.

        Production normally supplies an async_sessionmaker. The injected
        single-session constructor remains a test-only compatibility path and
        is intentionally not used for lazy provisioning because the provisioner
        owns its transaction/context lifecycle.
        """

        if self.session_factory is None:
            raise PromptProgramStoreUnavailable(
                "Prompt Program builtin provisioning requires a session factory"
            )
        from .variation_program_provisioning import provision_builtin_prompt_programs

        return await provision_builtin_prompt_programs(
            self.session_factory,
            scope=scope,
        )

    ensure_server_owned_prompt_resources = ensure_builtin_prompt_resources

    async def _new_session(self) -> Any:
        return self._sessions()

    @staticmethod
    def _record(name: str, table_name: str | None = None) -> Any:
        try:
            from . import models
            cls = getattr(models, name, None)
            if cls is not None:
                return cls
            if table_name and table_name in models.Base.metadata.tables:
                return models.Base.metadata.tables[table_name]
        except Exception:
            return None
        return None

    @classmethod
    def _table_columns(cls, record: Any) -> set[str]:
        try:
            return {column.name for column in record.__table__.columns}
        except Exception:
            try:
                return {column.name for column in record.columns}
            except Exception:
                return set()

    @classmethod
    def _row(cls, record: Any, values: Mapping[str, Any]) -> Any:
        columns = cls._table_columns(record)
        def db_value(value: Any) -> Any:
            if isinstance(value, datetime):
                return value
            if isinstance(value, (Mapping, list, tuple, set, frozenset)) or hasattr(value, "model_dump"):
                return _value(value)
            if hasattr(value, "value") and not isinstance(value, (str, bytes, bytearray)):
                return value.value
            return value

        filtered = {key: db_value(value) for key, value in values.items() if key in columns}
        if hasattr(record, "__table__"):
            return record(**filtered)
        return filtered

    @staticmethod
    def _column(record: Any, name: str) -> Any:
        return getattr(record, name, None)

    async def _scalar(self, session: Any, record: Any, *predicates: Any, lock: bool = False) -> Any:
        query = select(record).where(*predicates)
        if lock and hasattr(query, "with_for_update"):
            query = query.with_for_update()
        return await session.scalar(query)

    async def _all(self, session: Any, record: Any, *predicates: Any, order_by: Any = None) -> list[Any]:
        query = select(record).where(*predicates)
        if order_by is not None:
            query = query.order_by(order_by)
        result = await session.scalars(query)
        return list(result)

    @staticmethod
    def _row_map(row: Any) -> dict[str, Any]:
        if isinstance(row, Mapping):
            return copy.deepcopy(dict(row))
        try:
            return {column.name: getattr(row, column.name) for column in row.__table__.columns}
        except Exception:
            return dict(getattr(row, "__dict__", {}))

    @classmethod
    def _combination_member_payload(cls, row: Any) -> dict[str, Any]:
        """保存済みmemberのDB表現を共通の実行・表示表現へ戻す。"""

        value = cls._row_map(row)
        # scene memberのNULL相当値とsnapshot列を復元する。現在のComponent
        # revisionを再参照せず、Preview保存時の不変pinと表示名を使う。
        if value.get("slot_index") == -1:
            value["slot_index"] = None
        value["namespace_path"] = value.get("namespace_path_snapshot", value.get("namespace_path", ""))
        value["label"] = value.get("label_snapshot", value.get("label", value["namespace_path"]))
        value["mode"] = value.get("selection_mode", value.get("mode", "random"))
        value["locked"] = value["mode"] == "fixed"
        score = value.get("score_json", value.get("score", {}))
        value["score"] = copy.deepcopy(score["score"] if isinstance(score, Mapping) and set(score) == {"score"} else score)
        return value

    @classmethod
    def _combination_members_payload(cls, combination: Mapping[str, Any], rows: Sequence[Any]) -> tuple[dict[str, Any], ...]:
        """SQL取得順に依存せず、保存済みcompiled planのmember順を維持する。"""

        plan = combination.get("compiled_plan_json") or {}
        saved_members = plan.get("members", ()) if isinstance(plan, Mapping) else ()
        positions = {
            (member.get("stage_id"), member.get("slot_index")): index
            for index, member in enumerate(saved_members)
            if isinstance(member, Mapping)
        }
        values = [cls._combination_member_payload(row) for row in rows]
        values.sort(key=lambda item: (
            positions.get((item.get("stage_id"), item.get("slot_index")), len(positions)),
            str(item.get("stage_id", "")),
            -1 if item.get("slot_index") is None else item["slot_index"],
        ))
        return tuple(values)

    async def _idempotency(self, session: Any, parts: tuple[str, str, str, str], purpose: str, key: str, digest: str) -> Any | None:
        record = self._record("IdempotencyKey", "idempotency_keys")
        if record is None or not hasattr(record, "purpose"):
            return None
        row = await self._scalar(session, record, record.principal_id == parts[2], record.workspace_id == parts[0], record.project_id == parts[1], record.key == f"variation-program:{purpose}:{key}")
        if row is not None and getattr(row, "request_digest", None) != digest:
            raise PromptProgramIdempotencyConflict("idempotency key was reused for another request")
        return row

    async def _save_idempotency(self, session: Any, parts: tuple[str, str, str, str], purpose: str, key: str, digest: str, response: Mapping[str, Any]) -> None:
        record = self._record("IdempotencyKey", "idempotency_keys")
        if record is None or not hasattr(record, "purpose"):
            return
        values = {"id": opaque_id("idem"), "principal_id": parts[2], "workspace_id": parts[0], "project_id": parts[1], "key": f"variation-program:{purpose}:{key}", "purpose": "variation_program", "request_digest": digest, "response_json": _value(response)}
        try:
            session.add(self._row(record, values))
        except Exception:
            return

    async def _component_rows(self, session: Any, parts: tuple[str, str, str, str], component_id: str, *, lock: bool = False) -> tuple[Any, list[Any]]:
        stable = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        revisions = self._record("VariationPromptComponentRevisionRecord", "variation_prompt_component_revisions")
        if stable is None or revisions is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component tables are not available")
        row = await self._scalar(session, stable, stable.id == component_id, stable.workspace_id == parts[0], stable.project_id == parts[1], lock=lock)
        if row is None:
            raise PromptProgramNotFound("Prompt Component not found")
        rows = await self._all(session, revisions, revisions.component_id == component_id, revisions.workspace_id == parts[0], revisions.project_id == parts[1], order_by=(revisions.revision if hasattr(revisions, "revision") else None))
        return row, rows

    async def _component_projection(self, session: Any, parts: tuple[str, str, str, str], row: Any, revisions: Sequence[Any]) -> Any:
        stable = self._row_map(row)
        stable["component_id"] = stable.get("id", stable.get("component_id"))
        stable["latest_revision_id"] = stable.get("latest_revision_id")
        revisions_payload = []
        for item in revisions:
            value = self._row_map(item)
            value["component_revision_id"] = value.get("id", value.get("component_revision_id"))
            value.setdefault("id", value.get("component_revision_id"))
            if "positive_segments_ast_json" in value:
                value.setdefault("positive_segment_asts", value.get("positive_segments_ast_json"))
            if "positive_segments_json" in value:
                value.setdefault("positive_segments", value.get("positive_segments_json"))
            if "negative_template_ast_json" in value:
                value.setdefault("negative_template_ast", value.get("negative_template_ast_json"))
            if "parameters_json" in value:
                value.setdefault("parameters", value.get("parameters_json"))
            if "exports_json" in value:
                value.setdefault("exports", value.get("exports_json"))
            if "compatibility_json" in value:
                value.setdefault("compatibility", value.get("compatibility_json"))
            if "metadata_json" in value:
                value.setdefault("metadata", value.get("metadata_json"))
            revisions_payload.append(value)
        stable["revisions"] = tuple(revisions_payload)
        stable["latest_revision"] = next((item for item in revisions_payload if item.get("id") == stable.get("latest_revision_id")), None)
        return _component_projection(_stable_component_payload(stable, revisions_payload))

    async def list_components_in_session(
        self,
        scope: Any,
        *,
        role_id: str | None = None,
        status: str | None = None,
        namespace_prefix: str | None = None,
        component_kind: str | None = None,
        material_category: str | None = None,
        include_revisions: bool = True,
        session: Any,
    ) -> Sequence[Any]:
        """List components through a caller-owned transaction."""

        parts = _scope(scope)
        stable = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        revisions = self._record("VariationPromptComponentRevisionRecord", "variation_prompt_component_revisions")
        if stable is None or revisions is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component tables are not available")
        predicates = [stable.workspace_id == parts[0], stable.project_id == parts[1]]
        if role_id is not None:
            predicates.append(stable.role_id == role_id)
        if status is not None:
            predicates.append(stable.status == status)
        if component_kind is not None:
            predicates.append(stable.component_kind == component_kind)
        if material_category is not None:
            predicates.append(stable.material_category == material_category)
        if namespace_prefix is not None:
            prefix = _namespace(namespace_prefix)
            predicates.append(stable.namespace_path.like(prefix + "%"))
        rows = await self._all(session, stable, *predicates, order_by=stable.namespace_path)
        if not include_revisions:
            return tuple(_domain_model({**self._row_map(row), "aliases": getattr(row, "aliases_json", [])}, "PromptComponent") for row in rows)
        result = []
        for row in rows:
            _row, revs = await self._component_rows(session, parts, row.id)
            result.append(await self._component_projection(session, parts, row, revs))
        return tuple(result)

    async def list_component_catalog(self, scope: Any) -> Sequence[dict[str, Any]]:
        """SQL 投影で本文列を取得せずに最新の表示情報を返す。"""
        parts = _scope(scope)
        stable = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        revision = self._record("VariationPromptComponentRevisionRecord", "variation_prompt_component_revisions")
        if stable is None or revision is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component tables are not available")
        statement = (select(stable.id.label("component_id"), stable.latest_revision_id,
                            stable.namespace_path, stable.component_kind, stable.role_id,
                            stable.status, revision.label)
            .join(revision, (revision.id == stable.latest_revision_id)
                  & (revision.component_id == stable.id)
                  & (revision.workspace_id == stable.workspace_id)
                  & (revision.project_id == stable.project_id))
            .where(stable.workspace_id == parts[0], stable.project_id == parts[1])
            .order_by(stable.namespace_path, stable.id))
        async with self._sessions() as session:
            rows = (await session.execute(statement)).mappings().all()
            return tuple(dict(row) for row in rows)

    async def list_material_mentions(self, scope: Any, *, material_category: str | None = None) -> Sequence[dict[str, Any]]:
        """`@` 候補用に handle 付き素材と最新 revision の表示情報だけを 1 回の SQL で返す。

        全 Prompt Component と全 revision を hydrate すると件数に比例して遅くなる
        （1,000 件超で 30〜50 秒）。本文列や revision 履歴は読まない。
        """
        parts = _scope(scope)
        stable = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        revision = self._record("VariationPromptComponentRevisionRecord", "variation_prompt_component_revisions")
        if stable is None or revision is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component tables are not available")
        predicates = [stable.workspace_id == parts[0], stable.project_id == parts[1], stable.handle.is_not(None)]
        if material_category is not None:
            predicates.append(stable.material_category == material_category)
        statement = (select(stable.id.label("component_id"), stable.latest_revision_id, stable.handle,
                            stable.aliases_json, stable.material_category, stable.status,
                            revision.label, revision.checksum, revision.reference_assets_json)
            .join(revision, (revision.id == stable.latest_revision_id)
                  & (revision.component_id == stable.id)
                  & (revision.workspace_id == stable.workspace_id)
                  & (revision.project_id == stable.project_id))
            .where(*predicates)
            .order_by(stable.handle, stable.id))
        async with self._sessions() as session:
            rows = (await session.execute(statement)).mappings().all()
            return tuple(dict(row) for row in rows)

    async def list_components(self, scope: Any, *, role_id: str | None = None, status: str | None = None, namespace_prefix: str | None = None, component_kind: str | None = None, material_category: str | None = None, include_revisions: bool = True) -> Sequence[Any]:
        async with self._sessions() as session:
            return await self.list_components_in_session(
                scope,
                role_id=role_id,
                status=status,
                namespace_prefix=namespace_prefix,
                component_kind=component_kind,
                material_category=material_category,
                include_revisions=include_revisions,
                session=session,
            )

    async def get_component(self, scope: Any, component_id: str, *, include_revisions: bool = True) -> Any:
        parts = _scope(scope)
        async with self._sessions() as session:
            row, revisions = await self._component_rows(session, parts, component_id)
            if not include_revisions:
                return _domain_model({**self._row_map(row), "aliases": getattr(row, "aliases_json", [])}, "PromptComponent")
            return await self._component_projection(session, parts, row, revisions)

    async def get_component_revision(self, scope: Any, revision_id: str) -> Any:
        parts = _scope(scope)
        record = self._record("VariationPromptComponentRevisionRecord", "variation_prompt_component_revisions")
        if record is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component revision table is not available")
        async with self._sessions() as session:
            row = await self._scalar(session, record, record.id == revision_id, record.workspace_id == parts[0], record.project_id == parts[1])
            if row is None:
                raise PromptProgramNotFound("Prompt Component revision not found")
            value = self._row_map(row)
            value["component_revision_id"] = value.get("id", revision_id)
            stable_record = self._record("VariationPromptComponentRecord", "variation_prompt_components")
            component = await self._scalar(session, stable_record, stable_record.id == value.get("component_id"), stable_record.workspace_id == parts[0], stable_record.project_id == parts[1])
            value["material_category"] = getattr(component, "material_category", None)
            if "positive_segments_json" in value:
                value.setdefault("positive_segments", value.get("positive_segments_json"))
            if "positive_segments_ast_json" in value:
                value.setdefault("positive_segment_asts", value.get("positive_segments_ast_json"))
            if "negative_template_ast_json" in value:
                value.setdefault("negative_template_ast", value.get("negative_template_ast_json"))
            for json_key, public_key in (("parameters_json", "parameters"), ("exports_json", "exports"), ("compatibility_json", "compatibility"), ("metadata_json", "metadata"), ("reference_assets_json", "reference_assets"), ("provenance_json", "provenance")):
                if json_key in value:
                    value.setdefault(public_key, value.get(json_key))
            if value.get("negative_template_ast") == {}:
                value["negative_template_ast"] = None
            value.pop("id", None)
            for key in ("positive_segments_json", "positive_segments_ast_json", "negative_template_ast_json", "parameters_json", "exports_json", "compatibility_json", "metadata_json", "reference_assets_json", "provenance_json"):
                value.pop(key, None)
            return _domain_model(value, "PromptComponentRevision")

    async def get_latest_component_revision(self, scope: Any, component_id: str) -> Any:
        component = await self.get_component(scope, component_id, include_revisions=True)
        stable = self._row_map(component) if not isinstance(component, Mapping) else dict(component)
        latest = stable.get("latest_revision")
        if latest is None:
            raise PromptProgramNotFound("Prompt Component revision not found")
        return _domain_model(latest, "PromptComponentRevision")

    async def validate_template(self, scope: Any, payload: Any) -> Any:
        _write_scope(scope)
        source = _as_map(payload)
        text = str(_get(source, "template_source", "source", default=""))
        try:
            from .variation_dynamic_prompt import parse_prompt_template

            return _value(parse_prompt_template(text))
        except ImportError as exc:
            raise PromptProgramStoreUnavailable("Prompt template parser is not configured") from exc

    async def _lock_component_namespace(
        self, session: Any, parts: tuple[str, str, str, str], namespace: str
    ) -> None:
        """Lock one natural namespace for the lifetime of the transaction."""

        try:
            dialect_name = str(getattr(getattr(session.get_bind(), "dialect", None), "name", ""))
        except Exception:
            dialect_name = ""
        if dialect_name == "postgresql":
            await session.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                {
                    "lock_key": f"generation-studio:variation-component:{parts[0]}:{parts[1]}:{namespace}"
                },
            )

    async def _assert_handle_available(self, session: Any, parts: tuple[str, str, str, str], handle: str | None, *, exclude_id: str | None = None) -> None:
        if handle is None:
            return
        await self._lock_component_namespace(session, parts, "@material-handles")
        stable = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        rows = await self._all(session, stable, stable.workspace_id == parts[0], stable.project_id == parts[1])
        if any(getattr(row, "id", None) != exclude_id and getattr(row, "handle", None) is not None and row.handle.casefold() == handle.casefold() for row in rows):
            raise PromptProgramConflict("component handle already exists")

    async def update_component(self, scope: Any, component_id: str, payload: Any) -> Any:
        parts = _write_scope(scope)
        material = _material_fields(_as_map(payload))
        async with self._sessions() as session:
            async with session.begin():
                # Take the project-wide handle lock before the component row lock.
                await self._assert_handle_available(session, parts, material.get("handle"), exclude_id=component_id)
                row, revisions = await self._component_rows(session, parts, component_id, lock=True)
                for key, value in material.items():
                    setattr(row, key, value)
                row.updated_at = utc_now()
                await session.flush()
                return await self._component_projection(session, parts, row, revisions)

    async def _create_component_in_session(self, session: Any, parts: tuple[str, str, str, str], source: Mapping[str, Any]) -> Any:
        stable_record = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        revision_record = self._record("VariationPromptComponentRevisionRecord", "variation_prompt_component_revisions")
        if stable_record is None or revision_record is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component tables are not available")
        namespace = _namespace(str(_get(source, "namespace_path", "path", default="")))
        kind = str(_get(source, "component_kind", "kind", default="selectable"))
        role_id = _get(source, "role_id", "role", default=None)
        role_id = unicodedata.normalize("NFKC", str(role_id)).strip().casefold() if role_id is not None else None
        if role_id is not None and not _ROLE_ID_RE.fullmatch(role_id):
            raise ValueError("invalid component role_id")
        if kind not in {"selectable", "fragment"} or ((kind == "selectable") != bool(role_id)):
            raise PromptProgramStoreError("invalid Prompt Component kind/role")
        # Namespace is the natural identity.  Serialize its empty-scope
        # check inside this transaction so a concurrent Apply cannot both see
        # no row and then race into a unique-constraint failure.  This keeps
        # the active transaction usable for the surrounding Sequence CAS.
        await self._lock_component_namespace(session, parts, namespace)
        existing = await self._scalar(
            session,
            stable_record,
            stable_record.workspace_id == parts[0],
            stable_record.project_id == parts[1],
            stable_record.namespace_path == namespace,
        )
        if existing is not None:
            raise PromptProgramConflict("component namespace already exists")
        material = _material_fields(source)
        await self._assert_handle_available(session, parts, material.get("handle"))
        component_id = opaque_id("vpc")
        revision_id = opaque_id("vpcr")
        now = utc_now()
        revision = _revision_input(
            source,
            revision_id=revision_id,
            parent_id=component_id,
            workspace_id=parts[0],
            project_id=parts[1],
            principal_id=parts[2],
            revision=1,
            material_category=material.get("material_category"),
        )
        stable_values = {
            **material,
            "id": component_id,
            "workspace_id": parts[0],
            "project_id": parts[1],
            "component_kind": kind,
            "role_id": role_id,
            "namespace_path": namespace,
            "status": "active",
            "latest_revision_id": revision_id,
            "created_by_principal_id": parts[2],
            "created_at": now,
            "updated_at": now,
        }
        revision_values = {
            "id": revision_id,
            "workspace_id": parts[0],
            "project_id": parts[1],
            "component_id": component_id,
            "revision": 1,
            **revision,
        }
        session.add(self._row(stable_record, stable_values))
        session.add(self._row(revision_record, revision_values))
        await session.flush()
        row, revs = await self._component_rows(session, parts, component_id)
        return await self._component_projection(session, parts, row, revs)

    async def bulk_create_components(self, scope: Any, payloads: Sequence[Any], *, idempotency_key: str) -> Sequence[Any]:
        """Create canonical components atomically under one idempotency key."""

        parts = _write_scope(scope)
        source_items = tuple(_as_map(item) for item in payloads)
        for item in source_items:
            await _validate_reference_assets(self.core_store, scope, item)
        if not 1 <= len(source_items) <= 200:
            raise ValueError("bulk component count must be between 1 and 200")
        key = _idempotency(idempotency_key)
        digest = _digest({"components": source_items})
        namespaces = tuple(_namespace(str(_get(item, "namespace_path", "path", default=""))) for item in source_items)
        if len(namespaces) != len(set(namespaces)):
            raise PromptProgramConflict("bulk component namespaces must be unique")
        async with self._sessions() as session:
            async with session.begin():
                # Serialize only the same scope/key so a concurrent replay
                # cannot create the batch twice before its receipt commits.
                await session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                    {"lock_key": f"generation-studio:variation-component-bulk:{parts[0]}:{parts[1]}:{parts[2]}:{key}"},
                )
                existing_idem = await self._idempotency(session, parts, "component-bulk-create", key, digest)
                if existing_idem is not None:
                    response = getattr(existing_idem, "response_json", None) or {}
                    items = response.get("items", ()) if isinstance(response, Mapping) else ()
                    return tuple(items)
                # Bulk callers may submit the same namespaces in opposite
                # orders.  Acquire all natural-key locks canonically before
                # creating any row so two transactions cannot deadlock while
                # each holds the other's first namespace.
                for namespace in sorted(namespaces):
                    await self._lock_component_namespace(session, parts, namespace)
                results = []
                for source in source_items:
                    results.append(await self._create_component_in_session(session, parts, source))
                serialized = tuple(_value(item) for item in results)
                await self._save_idempotency(session, parts, "component-bulk-create", key, digest, {"items": list(serialized)})
            return tuple(results)

    async def create_component_in_session(
        self,
        scope: Any,
        payload: Any,
        *,
        idempotency_key: str | None = None,
        session: Any,
    ) -> Any:
        """Create/reuse one component without opening a nested transaction.

        Storyboard Apply passes its catalog/Prompt Component session here so a
        Sequence CAS conflict rolls back every identity write together.
        """

        parts = _write_scope(scope)
        source = _as_map(payload)
        await _validate_reference_assets(self.core_store, scope, source)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest(
            {key_: value for key_, value in source.items() if key_ not in {"id", "component_id", "created_at"}}
        )
        if key:
            try:
                dialect_name = str(getattr(getattr(session.get_bind(), "dialect", None), "name", ""))
            except Exception:
                dialect_name = ""
            if dialect_name == "postgresql":
                await session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                    {
                        "lock_key": f"generation-studio:variation-component-key:{parts[0]}:{parts[1]}:{parts[2]}:{key}"
                    },
                )
            existing_idem = await self._idempotency(session, parts, "component-create", key, digest)
            if existing_idem is not None:
                response = getattr(existing_idem, "response_json", None) or {}
                return _component_projection(response)
        result = await self._create_component_in_session(session, parts, source)
        if key:
            await self._save_idempotency(session, parts, "component-create", key, digest, _value(result))
        return result

    async def create_component(self, scope: Any, payload: Any, *, idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        await _validate_reference_assets(self.core_store, scope, source)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({key_: value for key_, value in source.items() if key_ not in {"id", "component_id", "created_at"}})
        async with self._sessions() as session:
            async with session.begin():
                if key:
                    existing_idem = await self._idempotency(session, parts, "component-create", key, digest)
                    if existing_idem is not None:
                        response = getattr(existing_idem, "response_json", None) or {}
                        return _component_projection(response)
                result = await self._create_component_in_session(session, parts, source)
                if key:
                    await self._save_idempotency(session, parts, "component-create", key, digest, _value(result))
            return result

    async def append_component_revision(self, scope: Any, component_id: str, payload: Any, *, expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        await _validate_reference_assets(self.core_store, scope, source)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({"component_id": component_id, "expected_latest_revision_id": expected_latest_revision_id, "payload": source})
        stable_record = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        revision_record = self._record("VariationPromptComponentRevisionRecord", "variation_prompt_component_revisions")
        if stable_record is None or revision_record is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component tables are not available")
        async with self._sessions() as session:
            async with session.begin():
                if key:
                    existing_idem = await self._idempotency(session, parts, "component-revision", key, digest)
                    if existing_idem is not None:
                        response = getattr(existing_idem, "response_json", None) or {}
                        return _component_projection(response)
                row, revisions = await self._component_rows(session, parts, component_id, lock=True)
                latest_id = getattr(row, "latest_revision_id", None)
                if expected_latest_revision_id is not None and latest_id != expected_latest_revision_id:
                    raise PromptProgramRevisionConflict("latest component revision is stale")
                revision_number = max((int(getattr(item, "revision", 0)) for item in revisions), default=0) + 1
                revision_id = opaque_id("vpcr")
                revision = _revision_input(source, revision_id=revision_id, parent_id=component_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=revision_number, material_category=getattr(row, "material_category", None))
                values = {"id": revision_id, "workspace_id": parts[0], "project_id": parts[1], "component_id": component_id, "revision": revision_number, **revision}
                session.add(self._row(revision_record, values))
                row.latest_revision_id = revision_id
                row.updated_at = utc_now()
                await session.flush()
                row, revisions = await self._component_rows(session, parts, component_id)
                result = await self._component_projection(session, parts, row, revisions)
                if key:
                    await self._save_idempotency(session, parts, "component-revision", key, digest, _value(result))
            return result

    create_component_revision = append_component_revision

    async def _set_component_status(self, scope: Any, component_id: str, status: str, expected_latest_revision_id: str | None = None) -> Any:
        parts = _write_scope(scope)
        record = self._record("VariationPromptComponentRecord", "variation_prompt_components")
        if record is None:
            raise PromptProgramStoreUnavailable("0023 Prompt Component table is not available")
        async with self._sessions() as session:
            async with session.begin():
                row, revisions = await self._component_rows(session, parts, component_id, lock=True)
                if expected_latest_revision_id is not None and row.latest_revision_id != expected_latest_revision_id:
                    raise PromptProgramRevisionConflict("latest component revision is stale")
                row.status = status
                row.updated_at = utc_now()
                await session.flush()
                return await self._component_projection(session, parts, row, revisions)

    async def archive_component(self, scope: Any, component_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_component_status(scope, component_id, "archived", expected_latest_revision_id)

    async def restore_component(self, scope: Any, component_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_component_status(scope, component_id, "active", expected_latest_revision_id)

    # The remaining SQL adapters intentionally use a compact JSON definition
    # projection.  Their shape mirrors component methods and keeps all
    # immutable revision semantics in one place.
    async def _stable_sql(self, scope: Any, payload: Any, *, kind: Literal["program", "schema"], idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({key_: value for key_, value in source.items() if key_ not in {"id", f"{kind}_id", "created_at"}})
        stable_record = self._record("VariationPromptProgramRecord" if kind == "program" else "VariationPromptSchemaRecord", "variation_prompt_programs" if kind == "program" else "variation_prompt_schemas")
        revision_record = self._record("VariationPromptProgramRevisionRecord" if kind == "program" else "VariationPromptSchemaRevisionRecord", "variation_prompt_program_revisions" if kind == "program" else "variation_prompt_schema_revisions")
        if stable_record is None or revision_record is None:
            raise PromptProgramStoreUnavailable(f"0023 Prompt {kind} tables are not available")
        async with self._sessions() as session:
            async with session.begin():
                if key:
                    existing = await self._idempotency(session, parts, f"{kind}-create", key, digest)
                    if existing is not None:
                        response = getattr(existing, "response_json", None) or {}
                        return _program_projection(response) if kind == "program" else _schema_projection(response)
                stable_id = opaque_id("vpg" if kind == "program" else "vps")
                revision_id = opaque_id("vpgr" if kind == "program" else "vpsr")
                now = utc_now()
                if kind == "program":
                    revision = _program_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=1)
                else:
                    revision = _schema_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=1)
                stable_values = {"id": stable_id, "workspace_id": parts[0], "project_id": parts[1], "label": str(_get(source, "label", "name", default=stable_id)), "status": "active", "latest_revision_id": revision_id, "created_by_principal_id": parts[2], "created_at": now, "updated_at": now}
                stable_values["program_kind" if kind == "program" else "prompt_dialect"] = _get(source, "program_kind", default="generic") if kind == "program" else _get(source, "prompt_dialect", default="plain")
                revision_values = {"id": revision_id, "workspace_id": parts[0], "project_id": parts[1], f"{kind}_id": stable_id, "revision": 1, **revision}
                session.add(self._row(stable_record, stable_values))
                session.add(self._row(revision_record, revision_values))
                await session.flush()
                result = await self._get_stable_sql(session, parts, stable_id, kind=kind, include_revisions=True)
                if key:
                    await self._save_idempotency(session, parts, f"{kind}-create", key, digest, _value(result))
            return result

    async def _get_stable_sql(self, session: Any, parts: tuple[str, str, str, str], stable_id: str, *, kind: Literal["program", "schema"], include_revisions: bool = True) -> Any:
        stable_record = self._record("VariationPromptProgramRecord" if kind == "program" else "VariationPromptSchemaRecord", "variation_prompt_programs" if kind == "program" else "variation_prompt_schemas")
        revision_record = self._record("VariationPromptProgramRevisionRecord" if kind == "program" else "VariationPromptSchemaRevisionRecord", "variation_prompt_program_revisions" if kind == "program" else "variation_prompt_schema_revisions")
        id_col = stable_record.id
        row = await self._scalar(session, stable_record, id_col == stable_id, stable_record.workspace_id == parts[0], stable_record.project_id == parts[1])
        if row is None:
            raise PromptProgramNotFound(f"Prompt {kind.title()} not found")
        if not include_revisions:
            return _domain_model(self._row_map(row), "PromptProgram" if kind == "program" else "PromptSchema")
        foreign_col = revision_record.program_id if kind == "program" else revision_record.schema_id
        revisions = await self._all(session, revision_record, foreign_col == stable_id, revision_record.workspace_id == parts[0], revision_record.project_id == parts[1], order_by=revision_record.revision)
        stable_payload = self._row_map(row)
        stable_payload["program_id" if kind == "program" else "schema_id"] = stable_payload.get("id")
        revision_payloads: list[dict[str, Any]] = []
        for item in revisions:
            revision_value = self._row_map(item)
            definition = revision_value.get("definition_json")
            if isinstance(definition, Mapping):
                for key, child in definition.items():
                    revision_value.setdefault(key, child)
            revision_value[f"{kind}_revision_id"] = revision_value.get("id")
            revision_value["prompt_program_revision_id" if kind == "program" else "prompt_schema_revision_id"] = revision_value.get("id")
            revision_value["prompt_program_id" if kind == "program" else "prompt_schema_id"] = revision_value.get(f"{kind}_id")
            revision_payloads.append(revision_value)
        stable_payload["revisions"] = tuple(revision_payloads)
        stable_payload["latest_revision"] = next((item for item in stable_payload["revisions"] if item.get("id") == stable_payload.get("latest_revision_id")), None)
        return _program_projection(_stable_program_payload(stable_payload, stable_payload["revisions"])) if kind == "program" else _schema_projection(_stable_schema_payload(stable_payload, stable_payload["revisions"]))

    async def create_program(self, scope: Any, payload: Any, *, idempotency_key: str | None = None) -> Any:
        return await self._stable_sql(scope, payload, kind="program", idempotency_key=idempotency_key)

    async def create_schema(self, scope: Any, payload: Any, *, idempotency_key: str | None = None) -> Any:
        return await self._stable_sql(scope, payload, kind="schema", idempotency_key=idempotency_key)

    async def get_program(self, scope: Any, program_id: str, *, include_revisions: bool = True) -> Any:
        parts = _scope(scope)
        async with self._sessions() as session:
            return await self._get_stable_sql(session, parts, program_id, kind="program", include_revisions=include_revisions)

    async def get_schema(self, scope: Any, schema_id: str, *, include_revisions: bool = True) -> Any:
        parts = _scope(scope)
        async with self._sessions() as session:
            return await self._get_stable_sql(session, parts, schema_id, kind="schema", include_revisions=include_revisions)

    async def _list_stable_sql(self, scope: Any, *, kind: Literal["program", "schema"], status: str | None = None) -> Sequence[Any]:
        parts = _scope(scope)
        stable_record = self._record("VariationPromptProgramRecord" if kind == "program" else "VariationPromptSchemaRecord", "variation_prompt_programs" if kind == "program" else "variation_prompt_schemas")
        if stable_record is None:
            raise PromptProgramStoreUnavailable(f"0023 Prompt {kind} tables are not available")
        async with self._sessions() as session:
            predicates = [stable_record.workspace_id == parts[0], stable_record.project_id == parts[1]]
            if status is not None:
                predicates.append(stable_record.status == status)
            rows = await self._all(session, stable_record, *predicates, order_by=stable_record.label)
            values = [await self._get_stable_sql(session, parts, row.id, kind=kind) for row in rows]
            return tuple(values)

    async def list_programs(self, scope: Any, *, status: str | None = None) -> Sequence[Any]:
        return await self._list_stable_sql(scope, kind="program", status=status)

    async def list_schemas(self, scope: Any, *, status: str | None = None) -> Sequence[Any]:
        return await self._list_stable_sql(scope, kind="schema", status=status)

    async def _append_stable_sql(self, scope: Any, stable_id: str, payload: Any, *, kind: Literal["program", "schema"], expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(payload)
        key = _idempotency(idempotency_key) if idempotency_key else None
        digest = _digest({"stable_id": stable_id, "expected_latest_revision_id": expected_latest_revision_id, "payload": source})
        stable_record = self._record("VariationPromptProgramRecord" if kind == "program" else "VariationPromptSchemaRecord", "variation_prompt_programs" if kind == "program" else "variation_prompt_schemas")
        revision_record = self._record("VariationPromptProgramRevisionRecord" if kind == "program" else "VariationPromptSchemaRevisionRecord", "variation_prompt_program_revisions" if kind == "program" else "variation_prompt_schema_revisions")
        if stable_record is None or revision_record is None:
            raise PromptProgramStoreUnavailable(f"0023 Prompt {kind} tables are not available")
        async with self._sessions() as session:
            async with session.begin():
                if key:
                    existing = await self._idempotency(session, parts, f"{kind}-revision", key, digest)
                    if existing is not None:
                        response = getattr(existing, "response_json", None) or {}
                        return _program_projection(response) if kind == "program" else _schema_projection(response)
                row = await self._scalar(session, stable_record, stable_record.id == stable_id, stable_record.workspace_id == parts[0], stable_record.project_id == parts[1], lock=True)
                if row is None:
                    raise PromptProgramNotFound(f"Prompt {kind.title()} not found")
                if expected_latest_revision_id is not None and row.latest_revision_id != expected_latest_revision_id:
                    raise PromptProgramRevisionConflict(f"latest Prompt {kind.title()} revision is stale")
                foreign_col = revision_record.program_id if kind == "program" else revision_record.schema_id
                revisions = await self._all(session, revision_record, foreign_col == stable_id, revision_record.workspace_id == parts[0], revision_record.project_id == parts[1])
                revision_number = max((int(item.revision) for item in revisions), default=0) + 1
                revision_id = opaque_id("vpgr" if kind == "program" else "vpsr")
                revision = _program_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=revision_number) if kind == "program" else _schema_revision_input(source, revision_id=revision_id, parent_id=stable_id, workspace_id=parts[0], project_id=parts[1], principal_id=parts[2], revision=revision_number)
                values = {"id": revision_id, "workspace_id": parts[0], "project_id": parts[1], f"{kind}_id": stable_id, "revision": revision_number, **revision}
                session.add(self._row(revision_record, values))
                row.latest_revision_id = revision_id
                row.updated_at = utc_now()
                await session.flush()
                result = await self._get_stable_sql(session, parts, stable_id, kind=kind)
                if key:
                    await self._save_idempotency(session, parts, f"{kind}-revision", key, digest, _value(result))
            return result

    async def append_program_revision(self, scope: Any, program_id: str, payload: Any, *, expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        return await self._append_stable_sql(scope, program_id, payload, kind="program", expected_latest_revision_id=expected_latest_revision_id, idempotency_key=idempotency_key)

    create_program_revision = append_program_revision

    async def append_schema_revision(self, scope: Any, schema_id: str, payload: Any, *, expected_latest_revision_id: str | None = None, idempotency_key: str | None = None) -> Any:
        return await self._append_stable_sql(scope, schema_id, payload, kind="schema", expected_latest_revision_id=expected_latest_revision_id, idempotency_key=idempotency_key)

    create_schema_revision = append_schema_revision

    async def get_program_revision(self, scope: Any, revision_id: str) -> Any:
        return await self._get_stable_revision_sql(scope, revision_id, kind="program")

    async def get_latest_program_revision(self, scope: Any, program_id: str) -> Any:
        program = await self.get_program(scope, program_id, include_revisions=True)
        latest = _get(dict(program), "latest_revision", default=None)
        if latest is None:
            raise PromptProgramNotFound("Prompt Program revision not found")
        return _domain_model(latest, "PromptProgramRevision")

    async def get_schema_revision(self, scope: Any, revision_id: str) -> Any:
        return await self._get_stable_revision_sql(scope, revision_id, kind="schema")

    async def get_latest_schema_revision(self, scope: Any, schema_id: str) -> Any:
        schema = await self.get_schema(scope, schema_id, include_revisions=True)
        latest = _get(dict(schema), "latest_revision", default=None)
        if latest is None:
            raise PromptProgramNotFound("Prompt Schema revision not found")
        return _domain_model(latest, "PromptSchemaRevision")

    async def _get_stable_revision_sql(self, scope: Any, revision_id: str, *, kind: Literal["program", "schema"]) -> Any:
        parts = _scope(scope)
        record = self._record("VariationPromptProgramRevisionRecord" if kind == "program" else "VariationPromptSchemaRevisionRecord", "variation_prompt_program_revisions" if kind == "program" else "variation_prompt_schema_revisions")
        if record is None:
            raise PromptProgramStoreUnavailable(f"0023 Prompt {kind} revision table is not available")
        async with self._sessions() as session:
            row = await self._scalar(session, record, record.id == revision_id, record.workspace_id == parts[0], record.project_id == parts[1])
            if row is None:
                raise PromptProgramNotFound(f"Prompt {kind.title()} revision not found")
            value = self._row_map(row)
            definition = value.get("definition_json")
            if isinstance(definition, Mapping):
                # Program/Schema revisions are stored as canonical JSON in
                # 0023.  Expand the immutable definition for domain models
                # while retaining the persistence field for diagnostics.
                for key, child in definition.items():
                    value.setdefault(key, child)
            value[f"{kind}_revision_id"] = value.get("id", revision_id)
            value["prompt_program_revision_id" if kind == "program" else "prompt_schema_revision_id"] = value.get("id", revision_id)
            value[f"{kind}_id"] = value.get(f"{kind}_id")
            value["prompt_program_id" if kind == "program" else "prompt_schema_id"] = value.get(f"{kind}_id")
            return _domain_model(value, "PromptProgramRevision" if kind == "program" else "PromptSchemaRevision")

    async def _set_stable_status_sql(self, scope: Any, stable_id: str, *, kind: Literal["program", "schema"], status: str, expected_latest_revision_id: str | None = None) -> Any:
        parts = _write_scope(scope)
        record = self._record("VariationPromptProgramRecord" if kind == "program" else "VariationPromptSchemaRecord", "variation_prompt_programs" if kind == "program" else "variation_prompt_schemas")
        if record is None:
            raise PromptProgramStoreUnavailable(f"0023 Prompt {kind} table is not available")
        async with self._sessions() as session:
            async with session.begin():
                row = await self._scalar(session, record, record.id == stable_id, record.workspace_id == parts[0], record.project_id == parts[1], lock=True)
                if row is None:
                    raise PromptProgramNotFound(f"Prompt {kind.title()} not found")
                if expected_latest_revision_id is not None and row.latest_revision_id != expected_latest_revision_id:
                    raise PromptProgramRevisionConflict(f"latest Prompt {kind.title()} revision is stale")
                row.status = status
                row.updated_at = utc_now()
                await session.flush()
                return await self._get_stable_sql(session, parts, stable_id, kind=kind)

    async def archive_program(self, scope: Any, program_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status_sql(scope, program_id, kind="program", status="archived", expected_latest_revision_id=expected_latest_revision_id)

    async def restore_program(self, scope: Any, program_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status_sql(scope, program_id, kind="program", status="active", expected_latest_revision_id=expected_latest_revision_id)

    async def archive_schema(self, scope: Any, schema_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status_sql(scope, schema_id, kind="schema", status="archived", expected_latest_revision_id=expected_latest_revision_id)

    async def restore_schema(self, scope: Any, schema_id: str, *, expected_latest_revision_id: str | None = None) -> Any:
        return await self._set_stable_status_sql(scope, schema_id, kind="schema", status="active", expected_latest_revision_id=expected_latest_revision_id)

    # Preview persistence uses the explicit table columns where available and
    # stores the full compiled plan in JSON.  It is intentionally isolated from
    # the V1 PostgresVariationStore so V1 rows remain untouched.
    async def save_preview(self, scope: Any, preview: Any = None, *, request: Any = None, idempotency_key: str | None = None, **kwargs: Any) -> Any:
        parts = _write_scope(scope)
        source = _as_map(preview if preview is not None else request if request is not None else kwargs)
        source.update({key: _value(value) for key, value in kwargs.items() if key not in source})
        if source.get("program_revision_id") and not source.get("prompt_program_revision_id"):
            source["prompt_program_revision_id"] = source["program_revision_id"]
        source["schema_version"] = source.get("schema_version") or "2.0"
        source["compiler_version"] = source.get("compiler_version") or "prompt-program-v2"
        preview_id = str(_get(source, "preview_id", "id", default="") or opaque_id("vpre"))
        key = _get(source, "idempotency_key", default=idempotency_key)
        key = _idempotency(key) if key else None
        digest = str(_get(source, "request_digest", default="") or _digest({key_: value for key_, value in source.items() if key_ not in {"preview_id", "id", "created_at"}}))
        record = self._record("VariationPreviewRecord", "variation_previews")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_previews table is not available")
        async with self._sessions() as session:
            async with session.begin():
                if key:
                    existing = await self._idempotency(session, parts, "preview-create", key, digest)
                    if existing is not None:
                        response = getattr(existing, "response_json", None) or {}
                        return _domain_model(response, "PromptProgramPreview", "VariationProgramPreview", "PromptPreview")
                existing = await self._scalar(session, record, record.id == preview_id, record.workspace_id == parts[0], record.project_id == parts[1])
                if existing is not None:
                    if getattr(existing, "request_digest", None) != digest:
                        raise PromptProgramIdempotencyConflict("preview id was reused for another request")
                    return await self.get_preview(scope, preview_id)
                values = {"id": preview_id, "principal_id": parts[2], "workspace_id": parts[0], "project_id": parts[1], "parent_preview_id": _get(source, "parent_preview_id"), "source_combination_id": _get(source, "source_combination_id"), "request_json": _get(source, "request_json", "public_image_request", default={}) or {}, "canonical_image_request_json": _get(source, "canonical_image_request_json", "canonical_image_request", default={}) or {}, "request_digest": digest, "master_seed": int(_get(source, "master_seed", default=0) or 0), "requested_count": int(_get(source, "requested_count", "sample_count", default=len(_get(source, "combinations", default=()) or ()) or 1)), "scoring_version": _get(source, "scoring_version", default="1.0"), "scoring_json": _get(source, "scoring_json", "scoring", default={}) or {}, "idempotency_key": key or f"v2-{preview_id}"}
                # 0023 columns are optional while rolling out; filter via the
                # model/table metadata so V1-compatible databases fail closed
                # instead of silently writing V2 fields to the wrong column.
                for field in ("schema_version", "prompt_program_revision_id", "prompt_schema_revision_id", "compiler_version"):
                    if field in source:
                        values[field] = source[field]
                session.add(self._row(record, values))
                await session.flush()
                await self._save_preview_children_sql(session, parts, preview_id, source)
                for item in _get(source, "combinations", default=()) or ():
                    await self._save_combination_sql(session, parts, preview_id, item)
                if key:
                    # Response is persisted after commit below; writing an
                    # idempotency row now would require opening a second
                    # session to materialize the complete child snapshot.
                    pass
            result = await self.get_preview(scope, preview_id)
            if key:
                async with self._sessions() as receipt_session:
                    async with receipt_session.begin():
                        await self._save_idempotency(receipt_session, parts, "preview-create", key, digest, _value(result))
            return result

    create_preview = save_preview
    create_preview_snapshot = save_preview
    save_preview_snapshot = save_preview
    persist_preview = save_preview

    async def _save_preview_children_sql(self, session: Any, parts: tuple[str, str, str, str], preview_id: str, source: Mapping[str, Any]) -> None:
        record = self._record("VariationPreviewComponentSnapshotRecord", "variation_preview_component_snapshots")
        if record is not None:
            for item in _get(source, "component_snapshots", "preview_component_snapshots", default=()) or ():
                value = _as_map(item)
                value.update({"workspace_id": parts[0], "project_id": parts[1], "preview_id": preview_id, "created_at": _now(value.get("created_at"))})
                session.add(self._row(record, value))
        record = self._record("VariationPreviewFragmentRevisionRecord", "variation_preview_fragment_revisions")
        if record is not None:
            fragment_items = list(_get(source, "fragment_revisions", "pinned_fragment_revisions", default=()) or ())
            # User-selected Prompt Library snippets carry a compact
            # provenance projection rather than the compiler's native
            # ``namespace_path/component_checksum`` field names.  Normalize
            # the projection at the persistence boundary and keep the two
            # lineage sources additive.
            fragment_items.extend(_get(source, "prompt_fragment_provenance", default=()) or ())
            if not _get(source, "prompt_fragment_provenance", default=None):
                for combination in _get(source, "combinations", default=()) or ():
                    fragment_items.extend(_get(combination, "prompt_fragment_provenance", default=()) or ())
            seen_paths: set[str] = set()
            for item in fragment_items:
                value = _as_map(item)
                namespace = str(value.get("namespace_path") or value.get("namespace") or "")
                if not namespace or namespace in seen_paths:
                    continue
                seen_paths.add(namespace)
                value.setdefault("namespace_path", namespace)
                if "component_checksum" not in value and value.get("checksum"):
                    value["component_checksum"] = value["checksum"]
                value.update({"workspace_id": parts[0], "project_id": parts[1], "preview_id": preview_id, "created_at": _now(value.get("created_at"))})
                session.add(self._row(record, value))

    async def _save_combination_sql(self, session: Any, parts: tuple[str, str, str, str], preview_id: str, combination: Any) -> Any:
        source = _as_map(combination)
        record = self._record("VariationCombinationRecord", "variation_combinations")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_combinations table is not available")
        combination_id = str(_get(source, "combination_id", "id", default=opaque_id("vcom")))
        values = {"id": combination_id, "workspace_id": parts[0], "project_id": parts[1], "preview_id": preview_id, "ordinal": int(_get(source, "ordinal", default=0)), "positive_prompt": str(_get(source, "positive_prompt", default="")), "negative_prompt": str(_get(source, "negative_prompt", default="")), "sample_seed": int(_get(source, "sample_seed", default=0) or 0), "combination_checksum": str(_get(source, "combination_checksum", default=_digest(source))), "score_json": _get(source, "score_json", default={}) or {}}
        for field in ("party_size", "pose_frame_index", "compiled_plan_json", "compiled_plan_checksum"):
            if field in source:
                values[field] = source[field]
        session.add(self._row(record, values))
        # The child table has a scoped FK to the combination row.  There are
        # no ORM relationships between these additive records, so force the
        # parent INSERT before adding member rows.
        await session.flush()
        member_record = self._record("VariationCombinationComponentMemberRecord", "variation_combination_component_members")
        if member_record is not None:
            for item in _get(source, "members", "component_members", default=()) or ():
                value = _as_map(item)
                slot = value.get("slot_index")
                slot_index = -1 if slot is None else int(slot)
                component_checksum = value.get("component_checksum") or value.get("checksum")
                if not isinstance(component_checksum, str) or not _HEX64_RE.fullmatch(component_checksum):
                    component_checksum = _digest({"component_id": value.get("component_id"), "component_revision_id": value.get("component_revision_id")})
                score = value.get("score_json", value.get("score", {}))
                if not isinstance(score, Mapping):
                    score = {"score": score}
                value = {
                    "stage_id": str(value.get("stage_id", "stage")),
                    "role_id": str(value.get("role_id", "component")),
                    "scope_kind": "scene" if slot is None else "slot",
                    "slot_index": slot_index,
                    "component_id": str(value.get("component_id", "")),
                    "component_revision_id": str(value.get("component_revision_id", "")),
                    "component_checksum": component_checksum,
                    "namespace_path_snapshot": str(value.get("namespace_path_snapshot", value.get("namespace_path", ""))),
                    "label_snapshot": str(value.get("label_snapshot", value.get("label", value.get("namespace_path", "component")))),
                    "selection_mode": str(value.get("selection_mode", value.get("mode", "fixed" if value.get("locked") else "random"))),
                    "score_json": score,
                }
                value.update({"workspace_id": parts[0], "project_id": parts[1], "combination_id": combination_id, "created_at": _now(value.get("created_at"))})
                session.add(self._row(member_record, value))
        return combination_id

    async def save_combination(self, scope: Any, combination: Any, *, preview_id: str | None = None) -> Any:
        parts = _write_scope(scope)
        source = _as_map(combination)
        parent_id = str(_get(source, "preview_id", default=preview_id or ""))
        if not parent_id:
            raise PromptProgramStoreError("preview_id is required for a combination")
        preview_record = self._record("VariationPreviewRecord", "variation_previews")
        combination_record = self._record("VariationCombinationRecord", "variation_combinations")
        if preview_record is None or combination_record is None:
            raise PromptProgramStoreUnavailable("variation preview/combination tables are not available")
        async with self._sessions() as session:
            async with session.begin():
                preview = await self._scalar(session, preview_record, preview_record.id == parent_id, preview_record.workspace_id == parts[0], preview_record.project_id == parts[1])
                if preview is None:
                    raise PromptProgramNotFound("Prompt Preview not found")
                combination_id = str(_get(source, "combination_id", "id", default=opaque_id("vcom")))
                existing = await self._scalar(session, combination_record, combination_record.id == combination_id, combination_record.workspace_id == parts[0], combination_record.project_id == parts[1])
                if existing is not None:
                    return self._row_map(existing)
                await self._save_combination_sql(session, parts, parent_id, source)
                await session.flush()
                row = await self._scalar(session, combination_record, combination_record.id == combination_id, combination_record.workspace_id == parts[0], combination_record.project_id == parts[1])
                return self._row_map(row)

    async def get_preview(self, scope: Any, preview_id: str) -> Any:
        parts = _scope(scope)
        record = self._record("VariationPreviewRecord", "variation_previews")
        combination_record = self._record("VariationCombinationRecord", "variation_combinations")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_previews table is not available")
        async with self._sessions() as session:
            row = await self._scalar(session, record, record.id == preview_id, record.workspace_id == parts[0], record.project_id == parts[1])
            if row is None:
                raise PromptProgramNotFound("Prompt Preview not found")
            result = self._row_map(row)
            result["preview_id"] = result.get("id", preview_id)
            if result.get("prompt_program_revision_id") and not result.get("program_revision_id"):
                result["program_revision_id"] = result["prompt_program_revision_id"]
            result.setdefault("public_image_request", result.get("request_json", {}))
            result.setdefault("canonical_image_request", result.get("canonical_image_request_json", {}))
            if combination_record is not None:
                combinations = await self._all(session, combination_record, combination_record.preview_id == preview_id, combination_record.workspace_id == parts[0], combination_record.project_id == parts[1], order_by=combination_record.ordinal)
                member_rows_by_combination: dict[str, list[Any]] = defaultdict(list)
                if combinations:
                    member_record = self._record("VariationCombinationComponentMemberRecord", "variation_combination_component_members")
                    if member_record is None:
                        raise PromptProgramStoreUnavailable("variation_combination_component_members table is not available")
                    # 同じPreviewに属するIDとworkspace/projectをすべて条件に含め、
                    # 別projectのmemberを混ぜずに子行を一括hydrateする。
                    member_rows = await self._all(
                        session, member_record,
                        member_record.combination_id.in_([item.id for item in combinations]),
                        member_record.workspace_id == parts[0],
                        member_record.project_id == parts[1],
                    )
                    for member in member_rows:
                        member_rows_by_combination[member.combination_id].append(member)
                combination_values = []
                for item in combinations:
                    value = self._row_map(item)
                    value["combination_id"] = value.get("id")
                    value["members"] = self._combination_members_payload(value, member_rows_by_combination.get(item.id, ()))
                    combination_values.append(value)
                result["combinations"] = tuple(combination_values)
            snapshots = self._record("VariationPreviewComponentSnapshotRecord", "variation_preview_component_snapshots")
            if snapshots is not None:
                rows = await self._all(session, snapshots, snapshots.preview_id == preview_id, snapshots.workspace_id == parts[0], snapshots.project_id == parts[1])
                result["component_snapshots"] = tuple(self._row_map(item) for item in rows)
            pins = self._record("VariationPreviewFragmentRevisionRecord", "variation_preview_fragment_revisions")
            if pins is not None:
                rows = await self._all(session, pins, pins.preview_id == preview_id, pins.workspace_id == parts[0], pins.project_id == parts[1])
                result["fragment_revisions"] = tuple(self._row_map(item) for item in rows)
            return _domain_model(result, "PromptProgramPreview", "VariationProgramPreview", "PromptPreview")

    async def list_previews(self, scope: Any, *, limit: int = 20) -> Sequence[Any]:
        parts = _scope(scope)
        if limit < 1:
            raise PromptProgramStoreError("preview limit must be positive")
        record = self._record("VariationPreviewRecord", "variation_previews")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_previews table is not available")
        async with self._sessions() as session:
            rows = await self._all(session, record, record.principal_id == parts[2], record.workspace_id == parts[0], record.project_id == parts[1], order_by=desc(record.created_at))
            selected_rows = rows[:limit]
            values = [self._row_map(row) for row in selected_rows]

            # Preview list rows store immutable revision pins, not denormalized
            # display labels.  Hydrate all program/schema references in bulk so
            # the API list route does not perform one database query per row.
            program_revision_record = self._record("VariationPromptProgramRevisionRecord", "variation_prompt_program_revisions")
            schema_revision_record = self._record("VariationPromptSchemaRevisionRecord", "variation_prompt_schema_revisions")
            program_record = self._record("VariationPromptProgramRecord", "variation_prompt_programs")
            schema_record = self._record("VariationPromptSchemaRecord", "variation_prompt_schemas")
            program_revision_ids = {str(value) for value in (item.get("prompt_program_revision_id") for item in values) if value}
            schema_revision_ids = {str(value) for value in (item.get("prompt_schema_revision_id") for item in values) if value}
            program_revisions: dict[str, dict[str, Any]] = {}
            schema_revisions: dict[str, dict[str, Any]] = {}
            program_labels: dict[str, str] = {}
            schema_labels: dict[str, str] = {}
            if program_revision_record is not None and program_revision_ids:
                revision_rows = await self._all(session, program_revision_record, program_revision_record.id.in_(program_revision_ids), program_revision_record.workspace_id == parts[0], program_revision_record.project_id == parts[1])
                program_revisions = {str(item.get("id")): item for item in (self._row_map(row) for row in revision_rows)}
            if schema_revision_record is not None and schema_revision_ids:
                revision_rows = await self._all(session, schema_revision_record, schema_revision_record.id.in_(schema_revision_ids), schema_revision_record.workspace_id == parts[0], schema_revision_record.project_id == parts[1])
                schema_revisions = {str(item.get("id")): item for item in (self._row_map(row) for row in revision_rows)}
            program_ids = {str(item.get("program_id")) for item in program_revisions.values() if item.get("program_id")}
            schema_ids = {str(item.get("schema_id")) for item in schema_revisions.values() if item.get("schema_id")}
            if program_record is not None and program_ids:
                stable_rows = await self._all(session, program_record, program_record.id.in_(program_ids), program_record.workspace_id == parts[0], program_record.project_id == parts[1])
                program_labels = {str(item.get("id")): str(item.get("label", "")) for item in (self._row_map(row) for row in stable_rows)}
            if schema_record is not None and schema_ids:
                stable_rows = await self._all(session, schema_record, schema_record.id.in_(schema_ids), schema_record.workspace_id == parts[0], schema_record.project_id == parts[1])
                schema_labels = {str(item.get("id")): str(item.get("label", "")) for item in (self._row_map(row) for row in stable_rows)}

            for value in values:
                program_revision_id = str(value.get("prompt_program_revision_id") or "")
                program_revision = program_revisions.get(program_revision_id)
                if program_revision is not None:
                    program_id = str(program_revision.get("program_id") or "")
                    definition = program_revision.get("definition_json") if isinstance(program_revision.get("definition_json"), Mapping) else {}
                    value["program"] = {
                        "id": program_id or None,
                        "revision_id": program_revision_id,
                        "label": str(definition.get("label") or program_labels.get(program_id, "")),
                        "checksum": program_revision.get("checksum"),
                    }
                schema_revision_id = str(value.get("prompt_schema_revision_id") or "")
                schema_revision = schema_revisions.get(schema_revision_id)
                if schema_revision is not None:
                    schema_id = str(schema_revision.get("schema_id") or "")
                    definition = schema_revision.get("definition_json") if isinstance(schema_revision.get("definition_json"), Mapping) else {}
                    value["prompt_schema"] = {
                        "id": schema_id or None,
                        "revision_id": schema_revision_id,
                        "label": str(definition.get("label") or schema_labels.get(schema_id, "")),
                        "checksum": schema_revision.get("checksum"),
                    }
                value.setdefault("combination_count", value.get("requested_count", 0))
            return tuple(values)

    async def get_combination(self, scope: Any, preview_id: str, combination_id: str) -> Any:
        parts = _scope(scope)
        record = self._record("VariationCombinationRecord", "variation_combinations")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_combinations table is not available")
        async with self._sessions() as session:
            preview = await self._scalar(session, self._record("VariationPreviewRecord", "variation_previews"), self._record("VariationPreviewRecord", "variation_previews").id == preview_id, self._record("VariationPreviewRecord", "variation_previews").workspace_id == parts[0], self._record("VariationPreviewRecord", "variation_previews").project_id == parts[1])
            row = await self._scalar(session, record, record.id == combination_id, record.preview_id == preview_id, record.workspace_id == parts[0], record.project_id == parts[1])
            if preview is None or row is None:
                raise PromptProgramNotFound("Prompt combination not found")
            result = self._row_map(row)
            result["combination_id"] = result.get("id", combination_id)
            members = self._record("VariationCombinationComponentMemberRecord", "variation_combination_component_members")
            if members is not None:
                member_rows = await self._all(session, members, members.combination_id == combination_id, members.workspace_id == parts[0], members.project_id == parts[1])
                result["members"] = self._combination_members_payload(result, member_rows)
            return _domain_model(result, "PromptProgramCombination", "VariationProgramCombination", "PromptCombination")

    async def list_preview_component_snapshots(self, scope: Any, preview_id: str) -> tuple[dict[str, Any], ...]:
        parts = _scope(scope)
        record = self._record("VariationPreviewComponentSnapshotRecord", "variation_preview_component_snapshots")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_preview_component_snapshots table is not available")
        async with self._sessions() as session:
            preview_record = self._record("VariationPreviewRecord", "variation_previews")
            if preview_record is not None and await self._scalar(session, preview_record, preview_record.id == preview_id, preview_record.workspace_id == parts[0], preview_record.project_id == parts[1]) is None:
                raise PromptProgramNotFound("Prompt Preview not found")
            rows = await self._all(session, record, record.preview_id == preview_id, record.workspace_id == parts[0], record.project_id == parts[1])
            return tuple(self._row_map(row) for row in rows)

    get_preview_component_snapshots = list_preview_component_snapshots

    async def list_preview_fragment_revisions(self, scope: Any, preview_id: str) -> tuple[dict[str, Any], ...]:
        parts = _scope(scope)
        record = self._record("VariationPreviewFragmentRevisionRecord", "variation_preview_fragment_revisions")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_preview_fragment_revisions table is not available")
        async with self._sessions() as session:
            preview_record = self._record("VariationPreviewRecord", "variation_previews")
            if preview_record is not None and await self._scalar(session, preview_record, preview_record.id == preview_id, preview_record.workspace_id == parts[0], preview_record.project_id == parts[1]) is None:
                raise PromptProgramNotFound("Prompt Preview not found")
            rows = await self._all(session, record, record.preview_id == preview_id, record.workspace_id == parts[0], record.project_id == parts[1])
            return tuple(self._row_map(row) for row in rows)

    get_preview_fragment_revisions = list_preview_fragment_revisions

    async def list_combination_component_members(self, scope: Any, combination_id: str) -> tuple[dict[str, Any], ...]:
        parts = _scope(scope)
        record = self._record("VariationCombinationComponentMemberRecord", "variation_combination_component_members")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_combination_component_members table is not available")
        async with self._sessions() as session:
            combination_record = self._record("VariationCombinationRecord", "variation_combinations")
            if combination_record is None:
                raise PromptProgramStoreUnavailable("variation_combinations table is not available")
            combination = await self._scalar(session, combination_record, combination_record.id == combination_id, combination_record.workspace_id == parts[0], combination_record.project_id == parts[1])
            if combination is None:
                raise PromptProgramNotFound("Prompt combination not found")
            rows = await self._all(session, record, record.combination_id == combination_id, record.workspace_id == parts[0], record.project_id == parts[1])
            return self._combination_members_payload(self._row_map(combination), rows)

    get_combination_component_members = list_combination_component_members

    async def reroll_preview(self, scope: Any, preview_id: str, request: Any, *, max_prompt_length: int = 100_000) -> Any:
        parts = _write_scope(scope)
        source_request = _as_map(request)
        parent = await self.get_preview(scope, preview_id)
        child = _as_map(parent)
        child.pop("preview_id", None)
        child.pop("id", None)
        source_combination_id = str(_get(source_request, "source_combination_id", default=""))
        child["parent_preview_id"] = preview_id
        child["source_combination_id"] = source_combination_id or None
        child["idempotency_key"] = _get(source_request, "idempotency_key", default=None)
        child["master_seed"] = int(_get(source_request, "master_seed", default=child.get("master_seed", 0)) or 0)
        supplied = _get(source_request, "combinations", default=None)
        source_combinations = supplied if supplied is not None else child.get("combinations", ())
        child["combinations"] = []
        for item in source_combinations or ():
            combination = copy.deepcopy(_as_map(item))
            combination.pop("combination_id", None)
            combination.pop("id", None)
            child["combinations"].append(combination)
        return await self.save_preview(scope, child, idempotency_key=child.get("idempotency_key"), max_prompt_length=max_prompt_length)

    async def claim_submit_operation(self, scope: Any, *, preview_id: str, combination_ids: Sequence[str], operation_idempotency_key: str) -> tuple[str, ...]:
        # Durable outer idempotency is represented by variation_run_bindings;
        # reserve the set in a transaction before queueing a canonical Run.
        parts = _write_scope(scope)
        key = _idempotency(operation_idempotency_key)
        canonical = tuple(sorted(str(value) for value in combination_ids))
        if not canonical or len(canonical) != len(tuple(combination_ids)):
            raise PromptProgramStoreError("submit Combination IDs must be unique")
        record = self._record("VariationRunBindingRecord", "variation_run_bindings")
        combination_record = self._record("VariationCombinationRecord", "variation_combinations")
        if record is None or combination_record is None:
            raise PromptProgramStoreUnavailable("variation binding tables are not available")
        digest = _digest({"preview_id": preview_id, "combination_ids": canonical})
        async with self._sessions() as session:
            existing_receipt = await self._idempotency(session, parts, "submit", key, digest)
            if existing_receipt is not None:
                response = getattr(existing_receipt, "response_json", None) or {}
                prior = tuple(sorted(str(item) for item in response.get("combination_ids", ())))
                if prior != canonical:
                    raise PromptProgramIdempotencyConflict("submit idempotency key was reused for another Combination set")
                return canonical
            existing = await self._all(session, record, record.principal_id == parts[2], record.workspace_id == parts[0], record.project_id == parts[1], record.operation_idempotency_key == key)
            prior = tuple(sorted(str(item.combination_id) for item in existing))
            if prior and prior != canonical:
                raise PromptProgramIdempotencyConflict("submit idempotency key was reused for another Combination set")
            rows = await self._all(session, combination_record, combination_record.preview_id == preview_id, combination_record.workspace_id == parts[0], combination_record.project_id == parts[1])
            found = {str(item.id) for item in rows}
            if any(item not in found for item in canonical):
                raise PromptProgramNotFound("Prompt combination not found")
            await self._save_idempotency(session, parts, "submit", key, digest, {"preview_id": preview_id, "combination_ids": list(canonical)})
            await session.commit()
            return canonical

    async def bind_run(self, scope: Any, *, preview_id: str, combination_id: str, run_id: str, operation_idempotency_key: str, derived_run_idempotency_key: str) -> Any:
        parts = _write_scope(scope)
        key = _idempotency(operation_idempotency_key)
        if not derived_run_idempotency_key:
            raise PromptProgramStoreError("derived run idempotency key is required")
        record = self._record("VariationRunBindingRecord", "variation_run_bindings")
        if record is None:
            raise PromptProgramStoreUnavailable("variation binding table is not available")
        async with self._sessions() as session:
            async with session.begin():
                preview_record = self._record("VariationPreviewRecord", "variation_previews")
                combination_record = self._record("VariationCombinationRecord", "variation_combinations")
                if preview_record is not None and await self._scalar(session, preview_record, preview_record.id == preview_id, preview_record.workspace_id == parts[0], preview_record.project_id == parts[1]) is None:
                    raise PromptProgramNotFound("Prompt Preview not found")
                if combination_record is not None and await self._scalar(session, combination_record, combination_record.id == combination_id, combination_record.preview_id == preview_id, combination_record.workspace_id == parts[0], combination_record.project_id == parts[1]) is None:
                    raise PromptProgramNotFound("Prompt combination not found")
                existing = await self._scalar(session, record, record.principal_id == parts[2], record.workspace_id == parts[0], record.project_id == parts[1], record.operation_idempotency_key == key, record.combination_id == combination_id)
                if existing is not None:
                    return self._row_map(existing)
                existing_run = await self._scalar(session, record, record.workspace_id == parts[0], record.project_id == parts[1], record.run_id == run_id)
                if existing_run is not None:
                    return self._row_map(existing_run)
                values = {"id": opaque_id("vbind"), "principal_id": parts[2], "workspace_id": parts[0], "project_id": parts[1], "preview_id": preview_id, "combination_id": combination_id, "run_id": run_id, "operation_idempotency_key": key, "derived_run_idempotency_key": derived_run_idempotency_key, "created_at": utc_now()}
                session.add(self._row(record, values))
                await session.flush()
                return values

    async def get_run_binding(self, scope: Any, *, combination_id: str, operation_idempotency_key: str) -> Any | None:
        parts = _scope(scope)
        record = self._record("VariationRunBindingRecord", "variation_run_bindings")
        if record is None:
            raise PromptProgramStoreUnavailable("variation binding table is not available")
        key = _idempotency(operation_idempotency_key)
        async with self._sessions() as session:
            row = await self._scalar(session, record, record.principal_id == parts[2], record.workspace_id == parts[0], record.project_id == parts[1], record.combination_id == combination_id, record.operation_idempotency_key == key)
            return self._row_map(row) if row is not None else None

    async def component_stats(self, scope: Any, component_ids: Sequence[str] | None = None, *, recent_window: int = 20) -> dict[str, dict[str, float | int]]:
        """Project stable-ID usage from persisted V2 combination members.

        Evaluation/Gallery remains the canonical feedback authority; this
        adapter only exposes the durable use counts needed by the solver.  A
        missing Evaluation projection therefore yields a neutral score.
        """
        parts = _scope(scope)
        member_record = self._record("VariationCombinationComponentMemberRecord", "variation_combination_component_members")
        binding_record = self._record("VariationRunBindingRecord", "variation_run_bindings")
        output_record = self._record("OutputVersion", "output_versions")
        evaluation_record = self._record("EvaluationRecord", "evaluations")
        wanted = {str(item) for item in component_ids} if component_ids is not None else None
        if member_record is None or binding_record is None:
            raise PromptProgramStoreUnavailable("V2 statistics tables are not available")
        async with self._sessions() as session:
            bindings = await self._all(session, binding_record, binding_record.principal_id == parts[2], binding_record.workspace_id == parts[0], binding_record.project_id == parts[1], order_by=desc(binding_record.created_at))
            result: dict[str, dict[str, float | int]] = {item: {"use_count": 0, "recent_count": 0, "feedback_mean": 0.0} for item in wanted or ()}
            for index, binding in enumerate(bindings):
                members = await self._all(session, member_record, member_record.combination_id == binding.combination_id, member_record.workspace_id == parts[0], member_record.project_id == parts[1])
                latest_decision: Any | None = None
                if output_record is not None and evaluation_record is not None:
                    output_versions = await self._all(
                        session,
                        output_record,
                        output_record.run_id == binding.run_id,
                        output_record.workspace_id == parts[0],
                        output_record.project_id == parts[1],
                    )
                    output_ids = tuple(str(item.id) for item in output_versions)
                    if output_ids:
                        evaluations = await self._all(
                            session,
                            evaluation_record,
                            evaluation_record.source_type == "output_version",
                            evaluation_record.source_id.in_(output_ids),
                            evaluation_record.workspace_id == parts[0],
                            evaluation_record.project_id == parts[1],
                            evaluation_record.evaluator_principal_id == binding.principal_id,
                        )
                        if evaluations:
                            latest_decision = max(
                                evaluations,
                                key=lambda row: (
                                    getattr(row, "created_at", None),
                                    str(getattr(row, "id", "")),
                                ),
                            ).decision
                seen: set[str] = set()
                for member in members:
                    component_id = str(member.component_id)
                    if wanted is not None and component_id not in wanted:
                        continue
                    if component_id in seen:
                        continue
                    seen.add(component_id)
                    bucket = result.setdefault(component_id, {"use_count": 0, "recent_count": 0, "feedback_mean": 0.0})
                    bucket["use_count"] = int(bucket["use_count"]) + 1
                    if index < recent_window:
                        bucket["recent_count"] = int(bucket["recent_count"]) + 1
                    if latest_decision is not None:
                        bucket["feedback_mean"] = _decision_score(latest_decision)
            return result

    get_component_stats = component_stats

    async def list_run_bindings_for_operation(self, scope: Any, *, operation_idempotency_key: str) -> tuple[Any, ...]:
        parts = _scope(scope)
        record = self._record("VariationRunBindingRecord", "variation_run_bindings")
        if record is None:
            raise PromptProgramStoreUnavailable("variation binding table is not available")
        key = _idempotency(operation_idempotency_key)
        async with self._sessions() as session:
            rows = await self._all(session, record, record.principal_id == parts[2], record.workspace_id == parts[0], record.project_id == parts[1], record.operation_idempotency_key == key, order_by=record.created_at)
            return tuple(self._row_map(row) for row in rows)

    async def create_import_receipt(self, scope: Any, *, source_kind: str, source_digest: str, idempotency_key: str, summary: Mapping[str, Any], applied: bool = False) -> Any:
        parts = _write_scope(scope)
        key = _idempotency(idempotency_key)
        if not _HEX64_RE.fullmatch(str(source_digest)):
            raise PromptProgramStoreError("source_digest must be SHA-256")
        record = self._record("VariationImportReceiptRecord", "variation_import_receipts")
        if record is None:
            raise PromptProgramStoreUnavailable("variation_import_receipts table is not available")
        async with self._sessions() as session:
            async with session.begin():
                existing = await self._scalar(session, record, record.workspace_id == parts[0], record.project_id == parts[1], record.principal_id == parts[2], record.idempotency_key == key)
                if existing is not None:
                    prior = self._row_map(existing)
                    if prior.get("source_digest") != source_digest:
                        raise PromptProgramIdempotencyConflict("import idempotency key was reused for another source")
                    return prior
                values = {"id": opaque_id("vimp"), "workspace_id": parts[0], "project_id": parts[1], "principal_id": parts[2], "source_kind": source_kind, "source_digest": source_digest, "idempotency_key": key, "summary_json": _value(summary), "applied": bool(applied), "created_at": utc_now()}
                session.add(self._row(record, values))
                await session.flush()
                return values

    save_import_receipt = create_import_receipt

    async def record_import_receipt(self, scope: Any, payload: Any = None, **kwargs: Any) -> Any:
        source = _as_map(payload or kwargs)
        return await self.create_import_receipt(
            scope,
            source_kind=str(_get(source, "source_kind", default="variation_library")),
            source_digest=str(_get(source, "source_digest", default="")),
            idempotency_key=str(_get(source, "idempotency_key", default="")),
            summary=_get(source, "summary", "summary_json", default={}) or {},
            applied=bool(_get(source, "applied", default=False)),
        )

    create_prompt_component = create_component
    get_prompt_component = get_component
    list_prompt_components = list_components
    create_prompt_program = create_program
    get_prompt_program = get_program
    list_prompt_programs = list_programs
    create_prompt_schema = create_schema
    get_prompt_schema = get_schema
    list_prompt_schemas = list_schemas
    get_program_preview = get_preview
    create_program_preview = create_preview


PostgresPromptProgramRepository = PostgresPromptProgramStore
PromptProgramPostgresStore = PostgresPromptProgramStore


def production_prompt_program_store(session_factory: Any = None, *, fake_runtime: bool = False) -> InMemoryPromptProgramStore | PostgresPromptProgramStore:
    """Construct an explicit runtime store; never silently use an in-memory DB."""

    if fake_runtime:
        return InMemoryPromptProgramStore()
    if session_factory is None:
        raise PromptProgramStoreUnavailable("PostgreSQL Prompt Program store is not configured")
    return PostgresPromptProgramStore(session_factory)


__all__ = [
    "InMemoryPromptProgramStore",
    "PostgresPromptProgramStore",
    "PostgresPromptProgramRepository",
    "PromptProgramPostgresStore",
    "PromptProgramStoreError",
    "PromptProgramNotFound",
    "PromptProgramConflict",
    "PromptProgramIdempotencyConflict",
    "PromptProgramRevisionConflict",
    "PromptProgramStoreUnavailable",
    "StoreUnavailable",
    "production_prompt_program_store",
]
