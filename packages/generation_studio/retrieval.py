"""Deterministic in-memory retrieval and analytics projection.

This module deliberately contains no database, embedding, or ComfyUI code.  It
is the fake/reference implementation for the Retrieval/Learning vertical
slice.  The projection is built from injected evaluation, output, manifest,
workflow, pattern, and identity records and exposes only a small, typed
public summary.  A future PostgreSQL adapter can implement the same query
semantics without changing callers.

The service is intentionally *projection based*: source records are read at
``rebuild`` time, stale/deleted records are not copied to the public index,
and a deterministic hash identifies the resulting projection.  This makes a
restart/export/import test meaningful while keeping source payloads (prompts,
paths, credentials, and graph data) out of the snapshot.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timezone
from enum import Enum
from math import isfinite
from typing import Any, Callable, Literal, TypeAlias


SCHEMA_VERSION = "1.0"
PROJECTION_VERSION = "retrieval-projection.v1"
ANALYTICS_DEFINITION_VERSION = "analytics.v1"
# Keep this list in one place so the in-memory reference projection and the
# durable/API adapters cannot silently drift in accepted analytics dimensions.
# ``stage`` and ``decision`` are canonical names; the historical aliases are
# normalized before a report is built and are never emitted in a rollup.
ANALYTICS_GROUPS = (
    "overall",
    "workflow",
    "model",
    "tag",
    "dimension",
    "parameter",
    "stage",
    "decision",
)
_ANALYTICS_GROUP_ALIASES = {
    "workflow_key": "workflow",
    "model_checksum": "model",
    "parameters": "parameter",
}
ACCEPTED_DENOMINATOR_DEFINITION = (
    "distinct evaluated cases whose status is not failed, cancelled, or "
    "quarantined; one denominator unit per case id"
)

_PATH_RE = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$))")
_SECRET_RE = re.compile(
    r"(?:access[_-]?token|api[_-]?key|authorization|cookie|credential|password|secret|refresh[_-]?token|token)\s*[:=]",
    re.I,
)
_SENSITIVE_PARAMETER_KEY_RE = re.compile(
    r"(?:^|[_\.\-])(?:access[_-]?token|api[_-]?key|authorization|cookie|credential|password|secret|refresh[_-]?token|token|path|filepath|filename)(?:$|[_\.\-])",
    re.I,
)
_TOKEN_RE = re.compile(r"\b(?:sk|key|tok|sec)_[A-Za-z0-9_-]{12,}\b", re.I)
_OPAQUE_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{4,160}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class RetrievalError(ValueError):
    """Base class for retrieval projection failures."""


class CursorError(RetrievalError):
    """Raised when a keyset cursor is malformed or stale for the query."""


class ScopeError(RetrievalError):
    """Raised when a query has no complete workspace/project scope."""


class SnapshotError(RetrievalError):
    """Raised for an unsupported or unsafe restart snapshot."""


class RebuildAuthorizationError(RetrievalError):
    """Raised when a rebuild is not authorized for the requested scope."""


def _value(record: Any, *names: str, default: Any = None) -> Any:
    """Read a field from a mapping, Pydantic model, or plain object.

    Retrieval is a boundary adapter, so accepting all three shapes keeps the
    fake useful with domain models and lightweight test doubles.  No arbitrary
    method is called and no private attribute is traversed.
    """

    if record is None:
        return default
    for name in names:
        if isinstance(record, Mapping):
            if name in record:
                return record[name]
            continue
        try:
            value = getattr(record, name)
        except (AttributeError, TypeError):
            continue
        if callable(value):
            continue
        return value
    return default


def _nested(record: Any, *names: str) -> Any:
    """Read an arbitrary metadata/provenance mapping without leaking it."""

    value = _value(record, *names)
    return value if isinstance(value, Mapping) else {}


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, str | bytes):
        return (value,)
    if isinstance(value, Mapping):
        return tuple(value.keys())
    try:
        return tuple(value)
    except TypeError:
        return (value,)


def _text(value: Any) -> str:
    value = _enum_value(value)
    if value is None:
        return ""
    return str(value)


def _parse_datetime(value: Any, *, default: datetime | None = None) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day)
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return default
    else:
        return default
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _safe_text(value: Any, *, max_length: int = 1000) -> str | None:
    """Return text safe for the public DTO, redacting secrets and paths."""

    if value is None:
        return None
    text = " ".join(str(value).split())
    if not text:
        return None
    # Do not return path-like text at all.  This is intentionally conservative:
    # source paths are not useful in a retrieval card and may reveal a host.
    if _PATH_RE.search(text) or _SECRET_RE.search(text) or _TOKEN_RE.search(text):
        return "[redacted]"
    return text[:max_length]


def _safe_scalar(value: Any) -> str | int | float | bool | None:
    if isinstance(value, bool | int | float):
        if isinstance(value, float) and not isfinite(value):
            return None
        return value
    if isinstance(value, str):
        return _safe_text(value, max_length=200)
    return None


def _safe_id(value: Any) -> str | None:
    text = _text(value)
    if not text or _PATH_RE.search(text) or _SECRET_RE.search(text) or _TOKEN_RE.search(text):
        return None
    return text[:192]


def _safe_parameter_key(value: Any, *, max_length: int = 120) -> str | None:
    """Return a non-sensitive parameter key, or ``None`` when unsafe.

    Parameter keys are user-visible and are included in query digests.  Unlike
    free-form values, replacing an unsafe key with ``[redacted]`` would make
    unrelated records collide and would expose a misleading public label.  We
    therefore drop unsafe source keys and reject unsafe query/snapshot keys.
    """

    text = " ".join(_text(value).split())
    if not text or len(text) > max_length:
        return None
    if (
        _PATH_RE.search(text)
        or _SECRET_RE.search(text)
        or _TOKEN_RE.search(text)
        or _SENSITIVE_PARAMETER_KEY_RE.search(text)
    ):
        return None
    # Control characters and NUL are never valid UI parameter labels.
    if any(ord(char) < 0x20 for char in text):
        return None
    return text


def _parameter_map(value: Any, *, reject_unsafe_keys: bool) -> dict[str, Any]:
    """Normalize a parameter mapping while keeping unsafe keys out of DTOs."""

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise RetrievalError("parameters must be an object")
    result: dict[str, Any] = {}
    for key, child in value.items():
        safe_key = _safe_parameter_key(key)
        if safe_key is None:
            if reject_unsafe_keys:
                raise RetrievalError("parameter keys cannot contain paths or secrets")
            continue
        result[safe_key] = child
    return result


def _truthy_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.casefold() not in {"", "0", "false", "no", "none", "null"}
    return bool(value)


def _canonical(value: Any) -> Any:
    """Convert arbitrary values to a stable, JSON-safe representation."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return _parse_datetime(value).isoformat()  # type: ignore[union-attr]
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    if hasattr(value, "model_dump"):
        try:
            return _canonical(value.model_dump(mode="json"))
        except Exception:  # pragma: no cover - defensive adapter boundary
            return _safe_text(value)
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return _canonical({key: child for key, child in vars(value).items() if not key.startswith("_")})
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return _safe_text(value)


def _digest(value: Any) -> str:
    encoded = json.dumps(_canonical(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _cursor_encode(
    created_at: datetime,
    row_id: str,
    query_digest: str,
    projection_hash: str,
    read_point: datetime,
) -> str:
    payload = {
        "v": SCHEMA_VERSION,
        "created_at": created_at.astimezone(timezone.utc).isoformat(),
        "id": row_id,
        "query_digest": query_digest,
        # Cursors are read-point tokens, not just offsets.  A rebuild may
        # remove/reorder rows while retaining the same lexical filters, so a
        # cursor must be rejected unless it belongs to this exact projection
        # and read point.
        "projection_hash": projection_hash,
        "read_point": read_point.astimezone(timezone.utc).isoformat(),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(encoded).decode().rstrip("=")


def _cursor_decode(
    value: str,
    query_digest: str,
    projection_hash: str,
    read_point: datetime,
) -> tuple[datetime, str]:
    if not isinstance(value, str) or not value:
        raise CursorError("cursor must be a non-empty string")
    try:
        padded = value + "=" * (-len(value) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
        created_at = _parse_datetime(payload["created_at"])
        row_id = str(payload["id"])
        cursor_read_point = _parse_datetime(payload["read_point"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeError) as exc:
        raise CursorError("cursor is malformed") from exc
    if (
        payload.get("v") != SCHEMA_VERSION
        or payload.get("query_digest") != query_digest
        or payload.get("projection_hash") != projection_hash
        or created_at is None
        or cursor_read_point is None
        or cursor_read_point != read_point
    ):
        raise CursorError("cursor does not belong to this query")
    return created_at, row_id


@dataclass(frozen=True)
class RetrievalScope:
    """The minimum tenant scope required for every retrieval query."""

    workspace_id: str
    project_id: str

    @classmethod
    def from_value(cls, value: Any) -> "RetrievalScope":
        if isinstance(value, cls):
            scope = value
        else:
            workspace_id = _value(value, "workspace_id", default=None)
            project_id = _value(value, "project_id", default=None)
            if workspace_id is None and isinstance(value, Mapping):
                workspace_id = value.get("workspace")
            if project_id is None and isinstance(value, Mapping):
                project_id = value.get("project")
            scope = cls(str(workspace_id or ""), str(project_id or ""))
        if not scope.workspace_id or not scope.project_id:
            raise ScopeError("workspace_id and project_id are required")
        if _PATH_RE.search(scope.workspace_id) or _PATH_RE.search(scope.project_id):
            raise ScopeError("scope identifiers cannot contain paths")
        return scope


@dataclass(frozen=True)
class RetrievalQuery:
    """Normalized lexical retrieval filters.

    ``from_value`` accepts the aliases used by the API plan (``q``,
    ``min_score``, ``date_from``, ``workflow``, and ``model``) so adapters can
    pass an incoming mapping without duplicating filter semantics.
    """

    text: str | None = None
    decision: str | tuple[str, ...] | None = None
    score_min: float | None = None
    score_max: float | None = None
    reason: str | None = None
    tags: tuple[str, ...] = ()
    tag_mode: Literal["any", "all"] = "any"
    dimensions: Mapping[str, Any] = field(default_factory=dict)
    workflow_key: str | None = None
    workflow_version: str | None = None
    model_checksums: tuple[str, ...] = ()
    seed: int | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None
    stage: str | None = None
    pattern_id: str | None = None
    identity_id: str | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    include_quarantined: bool = False
    limit: int = 50
    cursor: str | None = None
    order: Literal["asc", "desc"] = "desc"

    @classmethod
    def from_value(cls, value: "RetrievalQuery | Mapping[str, Any] | None", **overrides: Any) -> "RetrievalQuery":
        if isinstance(value, cls):
            data = asdict(value)
        elif value is None:
            data = {}
        elif isinstance(value, Mapping):
            data = dict(value)
        else:
            raise RetrievalError("query must be RetrievalQuery or a mapping")
        data.update({key: val for key, val in overrides.items() if val is not None})
        aliases = {
            "q": "text",
            "query": "text",
            "min_score": "score_min",
            "max_score": "score_max",
            "score_from": "score_min",
            "score_to": "score_max",
            "date_from": "created_after",
            "date_to": "created_before",
            "workflow": "workflow_key",
            "workflow_id": "workflow_key",
            "model": "model_checksums",
            "models": "model_checksums",
            "dimension": "dimensions",
            "parameter": "parameters",
            "params": "parameters",
            "page_size": "limit",
        }
        for source, target in aliases.items():
            if source in data and target not in data:
                data[target] = data.pop(source)
        if "decision" in data and isinstance(data["decision"], list):
            data["decision"] = tuple(str(item) for item in data["decision"])
        if isinstance(data.get("tags"), str):
            data["tags"] = (data["tags"],)
        elif data.get("tags") is not None:
            data["tags"] = tuple(data["tags"])
        if isinstance(data.get("model_checksums"), str):
            data["model_checksums"] = (data["model_checksums"],)
        elif data.get("model_checksums") is not None:
            data["model_checksums"] = tuple(data["model_checksums"])
        data["created_after"] = _parse_datetime(data.get("created_after"))
        data["created_before"] = _parse_datetime(data.get("created_before"))
        dimensions = data.get("dimensions") or {}
        if not isinstance(dimensions, Mapping):
            raise RetrievalError("dimensions must be an object")
        data["dimensions"] = dict(dimensions)
        # Query parameters are part of the public input boundary.  Rejecting
        # unsafe keys here prevents a path/secret from entering the digest or
        # being used as a side-channel filter; source projection parameters are
        # sanitized independently by ``_parameters``.
        data["parameters"] = _parameter_map(data.get("parameters"), reject_unsafe_keys=True)
        limit = int(data.get("limit", 50))
        if limit < 1 or limit > 200:
            raise RetrievalError("limit must be between 1 and 200")
        data["limit"] = limit
        if data.get("score_min") is not None:
            data["score_min"] = float(data["score_min"])
        if data.get("score_max") is not None:
            data["score_max"] = float(data["score_max"])
        if data.get("order", "desc") not in {"asc", "desc"}:
            raise RetrievalError("order must be asc or desc")
        if data.get("tag_mode", "any") not in {"any", "all"}:
            raise RetrievalError("tag_mode must be any or all")
        return cls(**{key: data[key] for key in cls.__dataclass_fields__ if key in data})

    def digest(self, scope: RetrievalScope) -> str:
        data = asdict(self)
        data.pop("cursor", None)
        return _digest({"scope": asdict(scope), "query": data})


@dataclass(frozen=True)
class CaseSummary:
    """Secret/path-safe public card returned by lexical search."""

    case_id: str
    workspace_id: str
    project_id: str
    evaluation_id: str | None
    output_version_id: str | None
    output_id: str | None
    asset_id: str | None
    run_id: str | None
    manifest_id: str | None
    decision: str | None
    score: float | None
    reason: str | None
    dimensions: Mapping[str, float]
    tags: tuple[str, ...]
    workflow_key: str | None
    workflow_version: str | None
    model_checksums: tuple[str, ...]
    seed: int | None
    stage: str | None
    pattern_id: str | None
    identity_id: str | None
    parameters: Mapping[str, str | int | float | bool | None]
    status: str
    created_at: datetime

    def to_public_dict(self) -> dict[str, Any]:
        """Return JSON-safe data; never include prompt, graph, path, or secret."""

        return {
            "case_id": self.case_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "evaluation_id": self.evaluation_id,
            "output_version_id": self.output_version_id,
            "output_id": self.output_id,
            "asset_id": self.asset_id,
            "run_id": self.run_id,
            "manifest_id": self.manifest_id,
            "decision": self.decision,
            "score": self.score,
            "reason": self.reason,
            "dimensions": dict(self.dimensions),
            "tags": list(self.tags),
            "workflow_key": self.workflow_key,
            "workflow_version": self.workflow_version,
            "model_checksums": list(self.model_checksums),
            "seed": self.seed,
            "stage": self.stage,
            "pattern_id": self.pattern_id,
            "identity_id": self.identity_id,
            "parameters": dict(self.parameters),
            "status": self.status,
            "created_at": self.created_at.isoformat(),
        }

    model_dump = to_public_dict


@dataclass(frozen=True)
class SearchPage:
    items: tuple[CaseSummary, ...]
    next_cursor: str | None
    query_digest: str
    total: int
    # Snapshot timestamp for deterministic pagination/analytics.  The API
    # contract treats this as the projection's read point rather than the
    # current wall clock, so callers can safely compare pages after reload.
    as_of: datetime

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_public_dict() for item in self.items],
            "next_cursor": self.next_cursor,
            "query_digest": self.query_digest,
            "total": self.total,
            "as_of": self.as_of.isoformat(),
        }

    model_dump = to_public_dict


@dataclass(frozen=True)
class AnalyticsRollup:
    group_by: str
    key: str
    case_count: int
    success_count: int
    failure_count: int
    cancelled_count: int
    quarantined_count: int
    accepted_count: int
    accepted_denominator: int
    acceptance_rate: float | None
    average_score: float | None
    decision_counts: Mapping[str, int]

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "group_by": self.group_by,
            "key": self.key,
            "case_count": self.case_count,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "cancelled_count": self.cancelled_count,
            "quarantined_count": self.quarantined_count,
            "accepted_count": self.accepted_count,
            "accepted_denominator": self.accepted_denominator,
            "acceptance_rate": self.acceptance_rate,
            "average_score": self.average_score,
            "decision_counts": dict(self.decision_counts),
        }

    model_dump = to_public_dict


@dataclass(frozen=True)
class AnalyticsReport:
    definition_version: str
    accepted_denominator_definition: str
    query_digest: str
    as_of: datetime
    sample_size: int
    status_buckets: Mapping[str, int]
    rollups: tuple[AnalyticsRollup, ...]

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "definition_version": self.definition_version,
            "accepted_denominator_definition": self.accepted_denominator_definition,
            "query_digest": self.query_digest,
            "as_of": self.as_of.isoformat(),
            "sample_size": self.sample_size,
            "status_buckets": dict(self.status_buckets),
            "rollups": [item.to_public_dict() for item in self.rollups],
        }

    model_dump = to_public_dict


@dataclass(frozen=True)
class RebuildReceipt:
    schema_version: str
    projection_version: str
    projection_hash: str
    record_count: int
    ignored_stale_or_deleted: int
    rebuilt: bool

    def to_public_dict(self) -> dict[str, Any]:
        return asdict(self)

    model_dump = to_public_dict


@dataclass(frozen=True)
class _Case:
    case_id: str
    workspace_id: str
    project_id: str
    evaluation_id: str | None
    output_version_id: str | None
    output_id: str | None
    asset_id: str | None
    run_id: str | None
    manifest_id: str | None
    decision: str | None
    score: float | None
    reason: str | None
    dimensions: Mapping[str, float]
    tags: tuple[str, ...]
    workflow_key: str | None
    workflow_version: str | None
    model_checksums: tuple[str, ...]
    seed: int | None
    stage: str | None
    pattern_id: str | None
    identity_id: str | None
    parameters: Mapping[str, str | int | float | bool | None]
    status: str
    created_at: datetime
    stale: bool = False
    deleted: bool = False

    def public(self) -> CaseSummary:
        return CaseSummary(
            case_id=self.case_id,
            workspace_id=self.workspace_id,
            project_id=self.project_id,
            evaluation_id=self.evaluation_id,
            output_version_id=self.output_version_id,
            output_id=self.output_id,
            asset_id=self.asset_id,
            run_id=self.run_id,
            manifest_id=self.manifest_id,
            decision=self.decision,
            score=self.score,
            reason=self.reason,
            dimensions=dict(self.dimensions),
            tags=self.tags,
            workflow_key=self.workflow_key,
            workflow_version=self.workflow_version,
            model_checksums=self.model_checksums,
            seed=self.seed,
            stage=self.stage,
            pattern_id=self.pattern_id,
            identity_id=self.identity_id,
            parameters=self.parameters,
            status=self.status,
            created_at=self.created_at,
        )

    def canonical(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "evaluation_id": self.evaluation_id,
            "output_version_id": self.output_version_id,
            "output_id": self.output_id,
            "asset_id": self.asset_id,
            "run_id": self.run_id,
            "manifest_id": self.manifest_id,
            "decision": self.decision,
            "score": self.score,
            "reason": self.reason,
            "dimensions": dict(sorted(self.dimensions.items())),
            "tags": list(self.tags),
            "workflow_key": self.workflow_key,
            "workflow_version": self.workflow_version,
            "model_checksums": list(self.model_checksums),
            "seed": self.seed,
            "stage": self.stage,
            "pattern_id": self.pattern_id,
            "identity_id": self.identity_id,
            "parameters": dict(sorted(self.parameters.items())),
            "status": self.status,
            "created_at": self.created_at.isoformat(),
        }


Record: TypeAlias = Any


def _ids(record: Any, *names: str) -> tuple[str, ...]:
    values: list[str] = []
    for name in names:
        value = _value(record, name)
        for child in _as_tuple(value):
            child_id = _safe_id(child)
            if child_id:
                values.append(child_id)
    return tuple(dict.fromkeys(values))


def _merge_metadata(*records: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for record in records:
        for name in ("provenance_json", "provenance", "metadata", "parameters", "params", "extra"):
            child = _nested(record, name)
            for key, value in child.items():
                if key not in merged:
                    merged[str(key)] = value
    return merged


def _scope_from_records(*records: Any) -> tuple[str, str]:
    for record in records:
        workspace = _value(record, "workspace_id", "workspace", default=None)
        project = _value(record, "project_id", "project", default=None)
        nested_scope = _value(record, "scope", default=None)
        if nested_scope is not None:
            workspace = workspace or _value(nested_scope, "workspace_id", default=None)
            project = project or _value(nested_scope, "project_id", default=None)
        if workspace and project:
            return str(workspace), str(project)
    return "", ""


def _record_deleted(record: Any) -> tuple[bool, bool]:
    values = [
        _value(record, "deleted", "is_deleted", "deleted_at", "trashed", default=False),
        _value(record, "stale", "is_stale", "stale_at", default=False),
        _value(record, "status", "state", default=""),
    ]
    deleted = _truthy_flag(values[0]) or _text(values[2]).casefold() in {"deleted", "trashed"}
    stale = _truthy_flag(values[1]) or _text(values[2]).casefold() in {"stale", "superseded"}
    return stale, deleted


def _float_score(value: Any) -> float | None:
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if isfinite(score) else None


def _dimensions(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, float] = {}
    for key, raw in value.items():
        score = _float_score(raw)
        if score is not None:
            safe_key = _safe_text(key, max_length=120)
            if safe_key:
                result[safe_key] = score
    return result


def _parameters(*records: Any) -> dict[str, str | int | float | bool | None]:
    result: dict[str, str | int | float | bool | None] = {}
    for record in records:
        raw = _value(record, "parameters", "params", default=None)
        for key, value in _parameter_map(raw, reject_unsafe_keys=False).items():
            safe = _safe_scalar(value)
            if safe is not None or value is None:
                result[key] = safe
    return result


def _status(*records: Any) -> str:
    for record in records:
        value = _value(record, "status", "state", "run_status", default=None)
        if value is not None and _text(value):
            return _text(value).casefold()
    # Evaluation without an explicit run status is an evaluated/success-like
    # case; output records are immutable and therefore are not implicitly
    # considered successful unless they have not been marked otherwise.
    return "succeeded"


def _record_id(record: Any, *names: str) -> str | None:
    return _safe_id(_value(record, *names, default=None))


def _lookup(index: Mapping[str, Any], *keys: Any) -> Any:
    for key in keys:
        if key is None:
            continue
        text = _text(key)
        if text in index:
            return index[text]
    return None


class RetrievalProjection:
    """Typed-ish in-memory projection and query service.

    ``is_fake`` is intentionally true and is useful to prevent production
    wiring from treating this class as a database implementation.
    """

    is_fake = True
    schema_version = SCHEMA_VERSION
    projection_version = PROJECTION_VERSION
    analytics_definition_version = ANALYTICS_DEFINITION_VERSION

    def __init__(
        self,
        evaluations: Iterable[Record] = (),
        outputs: Iterable[Record] = (),
        manifests: Iterable[Record] = (),
        workflows: Iterable[Record] = (),
        patterns: Iterable[Record] = (),
        identities: Iterable[Record] = (),
        rebuild_policy: Callable[[RetrievalScope, Any | None], bool] | None = None,
    ) -> None:
        self._source = {
            "evaluations": tuple(evaluations),
            "outputs": tuple(outputs),
            "manifests": tuple(manifests),
            "workflows": tuple(workflows),
            "patterns": tuple(patterns),
            "identities": tuple(identities),
        }
        self._cases: dict[str, _Case] = {}
        self._ignored_stale_or_deleted = 0
        self._projection_hash = _digest([])
        self._as_of = datetime.now(timezone.utc)
        # Optional policy seam for the API/durable adapter.  The fake remains
        # usable without auth, while a production owner can require an
        # admin-scoped callback before allowing this write operation.
        self._rebuild_policy = rebuild_policy
        # A policy-protected instance starts empty; its owner must explicitly
        # authorize the first projection build with a scope/actor pair.
        if self._rebuild_policy is None:
            self.rebuild()

    @property
    def projection_hash(self) -> str:
        return self._projection_hash

    @property
    def cases(self) -> tuple[CaseSummary, ...]:
        return tuple(case.public() for case in self._cases.values())

    def rebuild(
        self,
        *,
        evaluations: Iterable[Record] | None = None,
        outputs: Iterable[Record] | None = None,
        manifests: Iterable[Record] | None = None,
        workflows: Iterable[Record] | None = None,
        patterns: Iterable[Record] | None = None,
        identities: Iterable[Record] | None = None,
        scope: RetrievalScope | Mapping[str, Any] | Any | None = None,
        actor: Any | None = None,
    ) -> RebuildReceipt:
        """Replace the projection from injected records idempotently.

        ``rebuild`` is a write operation.  The in-memory fake intentionally
        permits it when no policy is configured, but production/API wiring can
        inject ``rebuild_policy`` and must pass a complete tenant scope plus
        actor context.  The policy is the authorization seam; this projection
        does not inspect roles or session tokens itself.
        """

        self.authorize_rebuild(scope, actor)

        if evaluations is not None:
            self._source["evaluations"] = tuple(evaluations)
        if outputs is not None:
            self._source["outputs"] = tuple(outputs)
        if manifests is not None:
            self._source["manifests"] = tuple(manifests)
        if workflows is not None:
            self._source["workflows"] = tuple(workflows)
        if patterns is not None:
            self._source["patterns"] = tuple(patterns)
        if identities is not None:
            self._source["identities"] = tuple(identities)

        output_index: dict[str, Any] = {}
        manifest_index: dict[str, Any] = {}
        workflow_index: dict[str, Any] = {}
        pattern_index: dict[str, Any] = {}
        identity_index: dict[str, Any] = {}
        for record in self._source["outputs"]:
            for key in _ids(record, "output_version_id", "output_id", "asset_id", "run_id"):
                output_index[key] = record
        for record in self._source["manifests"]:
            for key in _ids(record, "manifest_id", "run_id", "workflow_version_id"):
                manifest_index[key] = record
        for record in self._source["workflows"]:
            for key in _ids(record, "workflow_id", "workflow_definition_id", "workflow_version_id", "selector_id", "key", "workflow_key"):
                workflow_index[key] = record
        for record in self._source["patterns"]:
            for key in _ids(record, "pattern_id", "pattern_version_id", "version_id"):
                pattern_index[key] = record
        for record in self._source["identities"]:
            for key in _ids(record, "identity_id", "identity_version_id", "version_id", "pack_id"):
                identity_index[key] = record

        stale_count = 0
        rebuilt: dict[str, _Case] = {}
        seen_source_ids: set[str] = set()
        evaluations = self._source["evaluations"]
        for evaluation in evaluations:
            evaluation_id = _record_id(evaluation, "evaluation_id", "id") or _record_id(evaluation, "source_id", "source")
            source_id = _record_id(evaluation, "source_id", "source_id", "output_version_id", "output_id", "asset_id", "run_id", "stage_id")
            output = _lookup(output_index, source_id, _record_id(evaluation, "output_version_id", "output_id", "asset_id", "run_id"))
            manifest = _lookup(
                manifest_index,
                _record_id(evaluation, "manifest_id"),
                _record_id(output, "manifest_id", "execution_manifest_id"),
                _record_id(evaluation, "run_id"),
                _record_id(output, "run_id"),
            )
            metadata = _merge_metadata(evaluation, output, manifest)
            workflow = _lookup(
                workflow_index,
                _record_id(evaluation, "workflow_version_id", "workflow_id", "workflow_definition_id"),
                _record_id(output, "workflow_version_id", "workflow_id", "workflow_definition_id"),
                _record_id(manifest, "workflow_version_id", "workflow_id", "workflow_definition_id"),
                metadata.get("workflow_version_id"),
                metadata.get("workflow_id"),
            )
            pattern = _lookup(
                pattern_index,
                _record_id(evaluation, "pattern_version_id", "pattern_id"),
                _record_id(output, "pattern_version_id", "pattern_id"),
                metadata.get("pattern_version_id"),
                metadata.get("pattern_id"),
            )
            identity = _lookup(
                identity_index,
                _record_id(evaluation, "identity_version_id", "identity_id"),
                _record_id(output, "identity_version_id", "identity_id"),
                metadata.get("identity_version_id"),
                metadata.get("identity_id"),
            )
            case = self._make_case(evaluation, output, manifest, workflow, pattern, identity, evaluation_id=evaluation_id, source_id=source_id)
            if case is None:
                stale_count += 1
                continue
            rebuilt[case.case_id] = case
            if source_id:
                seen_source_ids.add(source_id)

        # Include immutable outputs with no evaluation so successful runs are
        # still discoverable.  A synthetic evaluation is never exposed.
        for output in self._source["outputs"]:
            output_id = _record_id(output, "output_version_id", "output_id", "asset_id", "run_id")
            if not output_id or output_id in seen_source_ids or output_id in rebuilt:
                continue
            stale, deleted = _record_deleted(output)
            if stale or deleted:
                stale_count += 1
                continue
            manifest = _lookup(manifest_index, _record_id(output, "manifest_id"), _record_id(output, "run_id"))
            metadata = _merge_metadata(output, manifest)
            workflow = _lookup(workflow_index, _record_id(output, "workflow_version_id", "workflow_id"), _record_id(manifest, "workflow_version_id", "workflow_id"), metadata.get("workflow_id"))
            pattern = _lookup(pattern_index, _record_id(output, "pattern_version_id", "pattern_id"), metadata.get("pattern_id"))
            identity = _lookup(identity_index, _record_id(output, "identity_version_id", "identity_id"), metadata.get("identity_id"))
            case = self._make_case(None, output, manifest, workflow, pattern, identity, evaluation_id=None, source_id=output_id)
            if case is not None:
                rebuilt[case.case_id] = case

        canonical_rows = [rebuilt[key].canonical() for key in sorted(rebuilt)]
        new_hash = _digest(canonical_rows)
        changed = new_hash != self._projection_hash
        self._cases = rebuilt
        self._ignored_stale_or_deleted = stale_count
        self._projection_hash = new_hash
        # The projection is an immutable read model between rebuilds.  Use the
        # newest source record as its deterministic read point; for an empty
        # projection retain a valid wall-clock timestamp so the wire DTO still
        # satisfies the date-time contract.
        self._as_of = max((row.created_at for row in rebuilt.values()), default=datetime.now(timezone.utc))
        return RebuildReceipt(SCHEMA_VERSION, PROJECTION_VERSION, new_hash, len(rebuilt), stale_count, changed)

    def authorize_rebuild(
        self,
        scope: RetrievalScope | Mapping[str, Any] | Any | None,
        actor: Any | None = None,
    ) -> None:
        """Run the optional admin/scoped rebuild policy before mutating state."""

        if self._rebuild_policy is None:
            return
        if scope is None:
            raise RebuildAuthorizationError("rebuild requires an explicit scope")
        resolved_scope = RetrievalScope.from_value(scope)
        try:
            allowed = self._rebuild_policy(resolved_scope, actor)
        except RetrievalError:
            raise
        except Exception as exc:  # pragma: no cover - adapter boundary
            raise RebuildAuthorizationError("rebuild policy evaluation failed") from exc
        if allowed is not True:
            raise RebuildAuthorizationError("rebuild is not authorized for this scope")

    def _make_case(
        self,
        evaluation: Any,
        output: Any,
        manifest: Any,
        workflow: Any,
        pattern: Any,
        identity: Any,
        *,
        evaluation_id: str | None,
        source_id: str | None,
    ) -> _Case | None:
        records = (evaluation, output, manifest, workflow, pattern, identity)
        stale = False
        deleted = False
        for record in records:
            record_stale, record_deleted = _record_deleted(record)
            stale = stale or record_stale
            deleted = deleted or record_deleted
        if stale or deleted:
            return None
        workspace, project = _scope_from_records(*records)
        if not workspace or not project:
            return None
        # A join must never mix records from different tenants.  Records with
        # no scope (for example a workflow registry projection) inherit the
        # evaluation/output scope, but every explicit scope is checked.
        explicit_scopes = {
            (str(ws), str(pr))
            for record in records
            for ws, pr in [_scope_from_records(record)]
            if ws and pr
        }
        if any(pair != (workspace, project) for pair in explicit_scopes):
            return None
        output_version_id = _record_id(output, "output_version_id")
        output_id = _record_id(output, "output_id")
        asset_id = _record_id(output, "asset_id")
        run_id = _record_id(output, "run_id") or _record_id(manifest, "run_id") or _record_id(evaluation, "run_id")
        manifest_id = _record_id(output, "manifest_id") or _record_id(manifest, "manifest_id") or _record_id(evaluation, "manifest_id")
        case_id = evaluation_id or output_version_id or output_id or asset_id or source_id
        if not case_id:
            return None
        metadata = _merge_metadata(evaluation, output, manifest, workflow, pattern, identity)
        decision = _text(_value(evaluation, "decision", default=None) or _value(output, "decision", default=None)) or None
        score = _float_score(_value(evaluation, "score", default=None))
        reason = _safe_text(_value(evaluation, "reason", "notes", default=None))
        dims = _dimensions(_value(evaluation, "dimensions", default=None))
        tags = tuple(dict.fromkeys(_safe_text(tag, max_length=100) for tag in _as_tuple(_value(evaluation, "tags", default=None)) if _safe_text(tag, max_length=100)))
        tags += tuple(tag for tag in (_safe_text(tag, max_length=100) for tag in _as_tuple(metadata.get("tags"))) if tag and tag not in tags)
        workflow_key = _safe_text(_value(workflow, "workflow_key", "key", "name", "workflow_definition_id", default=None), max_length=160)
        workflow_key = workflow_key or _safe_text(_value(manifest, "workflow_key", "workflow_definition_id", default=None), max_length=160) or _safe_text(metadata.get("workflow_key"), max_length=160)
        workflow_version = _safe_text(_value(workflow, "workflow_version", "version", "version_id", "workflow_version_id", default=None), max_length=160)
        workflow_version = workflow_version or _safe_text(_value(manifest, "workflow_version_id", "version_id", default=None), max_length=160) or _safe_text(metadata.get("workflow_version"), max_length=160)
        model_checksums = _ids(manifest, "model_checksums", "models", "model_checksums") + _ids(workflow, "model_checksums", "models", "model_checksums")
        model_checksums += _ids(output, "model_checksums", "models")
        model_checksums += _ids(metadata, "model_checksums", "models")
        model_checksums = tuple(dict.fromkeys(model_checksums))
        seed = _value(evaluation, "seed", default=None)
        if seed is None:
            seed = _value(output, "seed", default=None)
        if seed is None:
            seed = _value(manifest, "seed", default=None)
        try:
            seed = int(seed) if seed is not None else None
        except (TypeError, ValueError):
            seed = None
        stage = _safe_text(_value(evaluation, "stage", "stage_id", default=None), max_length=120)
        stage = stage or _safe_text(_value(manifest, "stage", "stage_id", default=None), max_length=120) or _safe_text(metadata.get("stage"), max_length=120)
        # Public Retrieval cards expose the parent Pattern/Identity IDs
        # (``pat_``/``idp_``), not their immutable version IDs.  Prefer the
        # server-projected parent fields when both are present; version IDs
        # remain lookup keys for source joins but must not leak into these
        # wire fields.
        pattern_id = _record_id(pattern, "pattern_id", "pattern_version_id", "version_id") or _record_id(evaluation, "pattern_id", "pattern_version_id") or _safe_id(metadata.get("pattern_id"))
        identity_id = _record_id(identity, "identity_id", "pack_id", "identity_version_id", "version_id") or _record_id(evaluation, "identity_id", "identity_version_id") or _safe_id(metadata.get("identity_id"))
        params = _parameters(evaluation, output, manifest)
        params.update(_parameters(metadata))
        created_at = _parse_datetime(_value(evaluation, "created_at", default=None)) or _parse_datetime(_value(output, "created_at", default=None)) or _parse_datetime(_value(manifest, "created_at", default=None)) or datetime(1970, 1, 1, tzinfo=timezone.utc)
        return _Case(
            case_id=case_id,
            workspace_id=workspace,
            project_id=project,
            evaluation_id=evaluation_id,
            output_version_id=output_version_id,
            output_id=output_id,
            asset_id=asset_id,
            run_id=run_id,
            manifest_id=manifest_id,
            decision=decision,
            score=score,
            reason=reason,
            dimensions=dims,
            tags=tags,
            workflow_key=workflow_key,
            workflow_version=workflow_version,
            model_checksums=model_checksums,
            seed=seed,
            stage=stage,
            pattern_id=pattern_id,
            identity_id=identity_id,
            parameters=params,
            status=_status(output, manifest, evaluation),
            created_at=created_at,
            stale=stale,
            deleted=deleted,
        )

    def _query_digest(self, scope: RetrievalScope, query: RetrievalQuery) -> str:
        return query.digest(scope)

    def _matches(self, case: _Case, query: RetrievalQuery) -> bool:
        if case.stale or case.deleted:
            return False
        if case.status in {"quarantined", "deleted", "trashed"} and not query.include_quarantined:
            return False
        if query.text:
            haystack = " ".join([case.reason or "", *case.tags, *case.dimensions.keys(), case.workflow_key or "", case.workflow_version or "", case.stage or "", *case.parameters.keys()]).casefold()
            if any(term.casefold() not in haystack for term in query.text.split()):
                return False
        if query.decision is not None:
            choices = {query.decision} if isinstance(query.decision, str) else set(query.decision)
            if case.decision not in choices:
                return False
        if query.score_min is not None and (case.score is None or case.score < query.score_min):
            return False
        if query.score_max is not None and (case.score is None or case.score > query.score_max):
            return False
        if query.reason and (case.reason is None or query.reason.casefold() not in case.reason.casefold()):
            return False
        if query.tags:
            haystack = {tag.casefold() for tag in case.tags}
            wanted = {tag.casefold() for tag in query.tags}
            if (wanted <= haystack) is False and query.tag_mode == "all":
                return False
            if not wanted & haystack and query.tag_mode == "any":
                return False
        for key, wanted in query.dimensions.items():
            actual = case.dimensions.get(str(key))
            if actual is None:
                return False
            if isinstance(wanted, Sequence) and not isinstance(wanted, str):
                values = tuple(wanted)
                if len(values) == 2 and not (float(values[0]) <= actual <= float(values[1])):
                    return False
            elif isinstance(wanted, Mapping):
                if "min" in wanted and actual < float(wanted["min"]):
                    return False
                if "max" in wanted and actual > float(wanted["max"]):
                    return False
            elif actual != float(wanted):
                return False
        if query.workflow_key and query.workflow_key.casefold() not in (case.workflow_key or "").casefold():
            return False
        if query.workflow_version and query.workflow_version != case.workflow_version:
            return False
        if query.model_checksums and not set(query.model_checksums).issubset(set(case.model_checksums)):
            return False
        if query.seed is not None and case.seed != query.seed:
            return False
        if query.created_after and case.created_at <= query.created_after:
            return False
        if query.created_before and case.created_at >= query.created_before:
            return False
        if query.stage and query.stage.casefold() != (case.stage or "").casefold():
            return False
        if query.pattern_id and query.pattern_id != case.pattern_id:
            return False
        if query.identity_id and query.identity_id != case.identity_id:
            return False
        for key, wanted in query.parameters.items():
            if case.parameters.get(str(key)) != _safe_scalar(wanted):
                return False
        return True

    def search(
        self,
        scope: RetrievalScope | Mapping[str, Any] | Any,
        query: RetrievalQuery | Mapping[str, Any] | None = None,
        **filters: Any,
    ) -> SearchPage:
        resolved_scope = RetrievalScope.from_value(scope)
        normalized = RetrievalQuery.from_value(query, **filters)
        digest = self._query_digest(resolved_scope, normalized)
        cursor_key = (
            _cursor_decode(normalized.cursor, digest, self._projection_hash, self._as_of)
            if normalized.cursor
            else None
        )
        rows = [case for case in self._cases.values() if case.workspace_id == resolved_scope.workspace_id and case.project_id == resolved_scope.project_id and self._matches(case, normalized)]
        rows.sort(key=lambda case: (case.created_at, case.case_id), reverse=normalized.order == "desc")
        total = len(rows)
        if cursor_key:
            if normalized.order == "desc":
                rows = [case for case in rows if (case.created_at, case.case_id) < cursor_key]
            else:
                rows = [case for case in rows if (case.created_at, case.case_id) > cursor_key]
        page_rows = rows[: normalized.limit]
        next_cursor = None
        if len(rows) > normalized.limit and page_rows:
            tail = page_rows[-1]
            next_cursor = _cursor_encode(tail.created_at, tail.case_id, digest, self._projection_hash, self._as_of)
        return SearchPage(tuple(case.public() for case in page_rows), next_cursor, digest, total, self._as_of)

    search_cases = search
    query_cases = search

    def analytics(
        self,
        scope: RetrievalScope | Mapping[str, Any] | Any,
        query: RetrievalQuery | Mapping[str, Any] | None = None,
        *,
        group_by: Sequence[str] = ANALYTICS_GROUPS,
        **filters: Any,
    ) -> AnalyticsReport:
        resolved_scope = RetrievalScope.from_value(scope)
        normalized = RetrievalQuery.from_value(query, **filters)
        digest = self._query_digest(resolved_scope, normalized)
        requested_groups = (group_by,) if isinstance(group_by, str) else tuple(group_by)
        canonical_groups: list[str] = []
        for group in requested_groups:
            canonical = _ANALYTICS_GROUP_ALIASES.get(str(group), str(group))
            if canonical not in ANALYTICS_GROUPS:
                raise RetrievalError(f"unsupported analytics group: {group}")
            if canonical not in canonical_groups:
                canonical_groups.append(canonical)
        # Analytics keeps quarantined rows in the population so the report can
        # distinguish them from failed/cancelled runs.  Search cards remain
        # quarantine-hidden by default.
        analytics_query = replace(normalized, include_quarantined=True)
        rows = [case for case in self._cases.values() if case.workspace_id == resolved_scope.workspace_id and case.project_id == resolved_scope.project_id and not case.stale and not case.deleted and self._matches(case, analytics_query)]
        groups: dict[tuple[str, str], list[_Case]] = {("overall", "all"): rows}
        for group in canonical_groups:
            if group == "overall":
                # Overall is always present as the report baseline; accepting
                # it in group_by must not duplicate that rollup.
                continue
            for case in rows:
                keys: tuple[str, ...]
                if group in {"workflow", "workflow_key"}:
                    keys = (case.workflow_key or "unknown",)
                elif group in {"model", "model_checksum"}:
                    keys = case.model_checksums or ("unknown",)
                elif group == "tag":
                    keys = case.tags or ("untagged",)
                elif group == "dimension":
                    keys = tuple(sorted(case.dimensions)) or ("none",)
                elif group in {"parameter", "parameters"}:
                    keys = tuple(sorted(case.parameters)) or ("none",)
                elif group == "stage":
                    keys = (case.stage or "unknown",)
                elif group == "decision":
                    keys = (case.decision or "unknown",)
                else:
                    # The canonical group list above makes this unreachable;
                    # retain the guard for future adapter extensions.
                    raise RetrievalError(f"unsupported analytics group: {group}")
                for key in keys:
                    groups.setdefault((group, key), []).append(case)
        rollups = tuple(self._rollup(group, key, values) for (group, key), values in sorted(groups.items()))
        status_buckets = {
            "succeeded": sum(1 for row in rows if row.status in {"succeeded", "success", "completed", "output_pending"}),
            "failed": sum(1 for row in rows if row.status == "failed"),
            "cancelled": sum(1 for row in rows if row.status == "cancelled"),
            "quarantined": sum(1 for row in rows if row.status == "quarantined"),
        }
        return AnalyticsReport(
            ANALYTICS_DEFINITION_VERSION,
            ACCEPTED_DENOMINATOR_DEFINITION,
            digest,
            self._as_of,
            len(rows),
            status_buckets,
            rollups,
        )

    analytics_rollup = analytics

    @staticmethod
    def _rollup(group: str, key: str, rows: Sequence[_Case]) -> AnalyticsRollup:
        distinct: dict[str, _Case] = {}
        for row in rows:
            # A duplicate evaluation of one output/run must not inflate status
            # counts or acceptance denominator.
            distinct.setdefault(row.output_version_id or row.output_id or row.case_id, row)
        unique_rows = tuple(distinct.values())
        failure = {row.case_id for row in unique_rows if row.status == "failed"}
        cancelled = {row.case_id for row in unique_rows if row.status == "cancelled"}
        quarantined = {row.case_id for row in unique_rows if row.status == "quarantined"}
        success = {row.case_id for row in unique_rows if row.status in {"succeeded", "success", "completed", "output_pending"}}
        eligible = [row for row in unique_rows if row.case_id not in failure | cancelled | quarantined]
        # Acceptance is a derived metric, not a synthetic decision enum.  Keep
        # the decision taxonomy in parity with the contract and expose the
        # accepted count/rate only in their dedicated fields.
        accepted = {row.case_id for row in eligible if row.decision in {"Good", "Favorite", "Winner"}}
        decisions: dict[str, int] = defaultdict(int)
        for row in unique_rows:
            if row.decision in {"Good", "Maybe", "Needs Revision", "Reject", "Favorite", "Winner"}:
                decisions[row.decision] += 1
        denominator = len(eligible)
        scores = [row.score for row in unique_rows if row.score is not None]
        average_score = sum(scores) / len(scores) if scores else None
        return AnalyticsRollup(
            group,
            key,
            len(unique_rows),
            len(success),
            len(failure),
            len(cancelled),
            len(quarantined),
            len(accepted),
            denominator,
            len(accepted) / denominator if denominator else None,
            average_score,
            dict(sorted(decisions.items())),
        )

    def export_state(self) -> dict[str, Any]:
        """Return a safe restart snapshot containing projection rows only."""

        rows = [self._cases[key].canonical() for key in sorted(self._cases)]
        return {
            "schema_version": SCHEMA_VERSION,
            "projection_version": PROJECTION_VERSION,
            "projection_hash": self._projection_hash,
            "ignored_stale_or_deleted": self._ignored_stale_or_deleted,
            "as_of": self._as_of.isoformat(),
            "cases": copy.deepcopy(rows),
        }

    snapshot = export_state

    def serialize_state(self) -> str:
        return json.dumps(self.export_state(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def restore_state(self, state: Mapping[str, Any] | str) -> None:
        try:
            payload = json.loads(state) if isinstance(state, str) else copy.deepcopy(dict(state))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SnapshotError("retrieval snapshot is not valid JSON/object") from exc
        if not isinstance(payload, Mapping):
            raise SnapshotError("retrieval snapshot must be an object")
        expected_payload_keys = {
            "schema_version",
            "projection_version",
            "projection_hash",
            "ignored_stale_or_deleted",
            "as_of",
            "cases",
        }
        if set(payload) != expected_payload_keys:
            raise SnapshotError("retrieval snapshot envelope is invalid")
        if payload.get("schema_version") != SCHEMA_VERSION or payload.get("projection_version") != PROJECTION_VERSION:
            raise SnapshotError("unsupported retrieval snapshot version")
        rows = payload.get("cases")
        projection_hash = payload.get("projection_hash")
        if not isinstance(rows, list) or not isinstance(projection_hash, str) or not _HEX64_RE.fullmatch(projection_hash):
            raise SnapshotError("retrieval snapshot checksum is invalid")
        # Validate the supplied digest before parsing rows, then validate the
        # canonical row representation below.  This prevents a caller from
        # recomputing a checksum over a path/secret payload and relying on our
        # sanitizer to silently change the imported projection.
        if projection_hash != _digest(rows):
            raise SnapshotError("retrieval snapshot checksum is invalid")
        ignored = payload.get("ignored_stale_or_deleted")
        if isinstance(ignored, bool) or not isinstance(ignored, int) or ignored < 0:
            raise SnapshotError("retrieval snapshot stale count is invalid")
        restored: dict[str, _Case] = {}
        seen_evaluation_ids: set[str] = set()
        previous_case_id: str | None = None
        expected_row_keys = {
            "case_id",
            "workspace_id",
            "project_id",
            "evaluation_id",
            "output_version_id",
            "output_id",
            "asset_id",
            "run_id",
            "manifest_id",
            "decision",
            "score",
            "reason",
            "dimensions",
            "tags",
            "workflow_key",
            "workflow_version",
            "model_checksums",
            "seed",
            "stage",
            "pattern_id",
            "identity_id",
            "parameters",
            "status",
            "created_at",
        }
        for raw in rows:
            if not isinstance(raw, Mapping) or set(raw) != expected_row_keys:
                raise SnapshotError("retrieval snapshot row is invalid")
            try:
                created_at = _parse_datetime(raw["created_at"])
                if created_at is None:
                    raise ValueError("created_at")
                case_id = _safe_id(raw["case_id"])
                workspace_id = _safe_id(raw["workspace_id"])
                project_id = _safe_id(raw["project_id"])
                if not case_id or not workspace_id or not project_id:
                    raise ValueError("unsafe identifier")
                refs = {
                    name: (_safe_id(raw[name]) if raw[name] is not None else None)
                    for name in (
                        "evaluation_id",
                        "output_version_id",
                        "output_id",
                        "asset_id",
                        "run_id",
                        "manifest_id",
                        "pattern_id",
                        "identity_id",
                    )
                }
                if any(raw[name] is not None and refs[name] is None for name in refs):
                    raise ValueError("unsafe reference")
                if not isinstance(raw["tags"], list) or not isinstance(raw["model_checksums"], list):
                    raise TypeError("list field")
                if not isinstance(raw["parameters"], Mapping):
                    raise TypeError("parameters")
                if raw["seed"] is not None and (isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int)):
                    raise TypeError("seed")
                tags = tuple(_safe_text(tag, max_length=100) for tag in raw["tags"])
                model_checksums = tuple(_safe_id(item) for item in raw["model_checksums"])
                if any(item is None for item in tags) or len(set(tags)) != len(tags):
                    raise ValueError("unsafe or duplicate tags")
                if any(item is None for item in model_checksums) or len(set(model_checksums)) != len(model_checksums):
                    raise ValueError("unsafe or duplicate model checksums")
                safe_tags = tuple(item for item in tags if item is not None)
                safe_model_checksums = tuple(item for item in model_checksums if item is not None)
                parameter_values: dict[str, str | int | float | bool | None] = {}
                for key, value in _parameter_map(raw["parameters"], reject_unsafe_keys=True).items():
                    safe_value = _safe_scalar(value)
                    if value is not None and safe_value is None:
                        raise ValueError("unsafe parameter value")
                    parameter_values[key] = safe_value
                case = _Case(
                    case_id=case_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    evaluation_id=refs["evaluation_id"],
                    output_version_id=refs["output_version_id"],
                    output_id=refs["output_id"],
                    asset_id=refs["asset_id"],
                    run_id=refs["run_id"],
                    manifest_id=refs["manifest_id"],
                    decision=_safe_text(raw["decision"]),
                    score=_float_score(raw["score"]),
                    reason=_safe_text(raw["reason"]),
                    dimensions=_dimensions(raw["dimensions"]),
                    tags=safe_tags,
                    workflow_key=_safe_text(raw["workflow_key"], max_length=160),
                    workflow_version=_safe_text(raw["workflow_version"], max_length=160),
                    model_checksums=safe_model_checksums,
                    seed=raw["seed"],
                    stage=_safe_text(raw["stage"], max_length=120),
                    pattern_id=refs["pattern_id"],
                    identity_id=refs["identity_id"],
                    parameters=parameter_values,
                    status=_text(raw["status"]).casefold(),
                    created_at=created_at,
                )
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise SnapshotError("retrieval snapshot row is invalid") from exc
            # Canonical equality catches normalization, extra precision, unsafe
            # values, and key/order ambiguity after parsing.
            if dict(raw) != case.canonical():
                raise SnapshotError("retrieval snapshot row is not canonical")
            if case.case_id in restored:
                raise SnapshotError("retrieval snapshot contains duplicate case ids")
            if previous_case_id is not None and case.case_id <= previous_case_id:
                raise SnapshotError("retrieval snapshot rows are not canonically ordered")
            previous_case_id = case.case_id
            if case.evaluation_id and case.evaluation_id in seen_evaluation_ids:
                raise SnapshotError("retrieval snapshot contains duplicate evaluation refs")
            if case.evaluation_id:
                seen_evaluation_ids.add(case.evaluation_id)
            if case.case_id not in {
                case.evaluation_id,
                case.output_version_id,
                case.output_id,
                case.asset_id,
                case.run_id,
            }:
                raise SnapshotError("retrieval snapshot case/ref identity is inconsistent")
            restored[case.case_id] = case
        restored_as_of = _parse_datetime(payload.get("as_of"))
        if restored_as_of is None:
            raise SnapshotError("retrieval snapshot read point is invalid")
        newest = max((row.created_at for row in restored.values()), default=restored_as_of)
        if restored and restored_as_of < newest:
            raise SnapshotError("retrieval snapshot read point predates a case")
        self._cases = restored
        self._projection_hash = projection_hash
        self._ignored_stale_or_deleted = ignored
        self._as_of = restored_as_of
        # Source records are intentionally not restored.  A subsequent rebuild
        # must receive an explicit source set; otherwise imported state remains
        # stable and queryable.
        self._source = {key: tuple() for key in self._source}

    @classmethod
    def from_state(cls, state: Mapping[str, Any] | str) -> "RetrievalProjection":
        service = cls()
        service.restore_state(state)
        return service


# Naming aliases make the integration boundary discoverable without coupling
# API code to an implementation-specific class name.
InMemoryRetrievalService = RetrievalProjection
RetrievalQueryService = RetrievalProjection


__all__ = [
    "ACCEPTED_DENOMINATOR_DEFINITION",
    "ANALYTICS_GROUPS",
    "ANALYTICS_DEFINITION_VERSION",
    "AnalyticsReport",
    "AnalyticsRollup",
    "CaseSummary",
    "CursorError",
    "InMemoryRetrievalService",
    "PROJECTION_VERSION",
    "RebuildReceipt",
    "RebuildAuthorizationError",
    "RetrievalError",
    "RetrievalProjection",
    "RetrievalQuery",
    "RetrievalQueryService",
    "RetrievalScope",
    "ScopeError",
    "SCHEMA_VERSION",
    "SearchPage",
    "SnapshotError",
]
