"""Durable, media-aware assistant editing service.

This module is intentionally independent from provider adapters and Run
creation.  An assistant turn can produce an immutable proposal; only an
explicit apply changes the current creative revision, and only a later
``prepare_generate`` call creates the provider prompt pin used by a Run.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from .local_edit import masked_edit_issue
from .llm import MaterialBinding, MaterialBindingConflict, ReferencePlanItem

from .creative_prompt import (
    CreativePrompt,
    GenerationPromptPin,
    GenerationReferencePin,
    ImageCreativePrompt,
    VideoCreativePrompt,
    canonical_checksum,
    parse_creative_prompt,
)
from .domain import (
    AssetMediaMismatch,
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    body_digest,
    opaque_id,
)

_FORBIDDEN_KEY_RE = re.compile(r"(?:token|secret|password|credential|authorization|api[_-]?key|filesystem|absolute[_-]?path|graph)", re.IGNORECASE)
_FORBIDDEN_VALUE_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~-]{16,}|sk-[A-Za-z0-9_-]{16,}|"
    r"(?:api[_-]?key|access[_-]?token|secret|password|credential)\s*[:=]|"
    r"(?:[A-Za-z]:[\\/]|\\\\|^/|\.\.[\\/]))",
    re.IGNORECASE,
)
# Recommendation edits are keyed by the resource kind and the server-owned
# catalog ID in the image Create state.  Keep this exception narrow: ordinary
# semantic settings retain the existing identifier grammar, while only the
# two known image resource namespaces may carry the ``kind:id`` separator.
_IMAGE_RECOMMENDATION_RESOURCE_KEY_RE = re.compile(
    r"^(?:model:(?:ims|imd|ien|gmd|lmd)_[A-Za-z0-9_-]{8,160}|lora:wad_[A-Za-z0-9_-]{8,160})$"
)
_IMAGE_RECOMMENDATION_EDIT_FIELDS = frozenset({
    "revision.settings.recommendation_edits",
    "artifact.settings.recommendation_edits",
    "patch.settings.recommendation_edits",
    "context.settings.recommendation_edits",
})
_IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_MAX_INSTRUCTION = 16_000

# Provider-facing assistant messages are a semantic projection, not a dump of
# the durable editing envelope.  Keep this matcher broad enough to cover every
# server-issued opaque namespace (including the LLM catalog/version tokens),
# while retaining a conservative fallback for future namespaces.  An opaque
# identifier/checksum, a source/reference binding, or a raw
# graph/path/credential-shaped key is useful for server reconciliation but is
# not useful to the model and must never leave the server boundary.
_MODEL_OPAQUE_PREFIXES = (
    # Assistant/Canvas and prompt assets.
    "aev", "anr", "aps", "arl", "arv", "art", "ast", "att", "atu", "bst", "cap", "cag", "cbe", "cik", "cimp", "cip", "cmd", "cmp", "cvl",
    "crec", "crv", "cts", "cva", "cvb", "cve", "cve2", "cvg", "cvn", "cvr", "cvs", "gen", "idem",
    "ifm", "igcap", "imp", "lmd", "llp", "lpm", "ofv", "pdr", "pgg", "pgj", "pgr", "pkp", "pkr", "pip", "pmt", "prj", "prm", "prn",
    "prv", "psr", "pst", "ref", "req", "rev", "siv", "fsv", "ses",
    # Catalog, workflow, and generation lineage.
    "brp", "bti", "bat", "bun", "eva", "evt", "gal", "gmd", "h3a", "h3c", "h3d", "h3g", "h3j", "h3p", "h3r",
    "h3v", "hpr", "hrec", "idp", "idv", "isa", "isp", "ims", "imd", "ien", "lease", "man", "obx", "out", "op", "outv", "pat", "ppl",
    "pts", "ptv", "prun", "rbr", "rec", "rpf", "rrc", "rtf", "run", "sam", "sch", "seq", "sgr", "sqi", "sqt", "skd", "skv", "sta", "str", "tmp", "txt", "upl",
    "vapp", "vbind", "vcan", "vcap", "vcom", "vimp", "vjob", "vout", "vpc", "vpcr", "vpf", "vpg", "vpgr",
    "vpl", "vpre", "vps", "vpsr", "vpv", "vreq", "vrev", "vid", "vws", "wad", "wfc", "wfd", "wfp", "wfv", "wsl",
    "wsp", "wrk",
    # Legacy/semantic fields that have historically carried opaque values.
    "job", "model", "provider", "canvas", "plan", "proposal", "session", "turn", "prompt", "revision", "source",
    "ref", "src",
)
_MODEL_OPAQUE_PREFIX_PATTERN = "|".join(sorted(set(_MODEL_OPAQUE_PREFIXES), key=len, reverse=True))
_MODEL_OPAQUE_TOKEN_RE = re.compile(
    rf"(?:\b(?:{_MODEL_OPAQUE_PREFIX_PATTERN})_[A-Za-z0-9][A-Za-z0-9_-]{{7,160}}\b|"
    # Unknown namespaces are only treated as opaque when their suffix carries
    # a digit.  This future-proofs the projection without redacting ordinary
    # prose such as ``warm_lighting``.
    rf"\b[a-z][a-z0-9_]{{1,31}}_(?=[A-Za-z0-9_-]{{8,160}}\b)(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{{8,160}}\b|"
    r"\b[0-9a-f]{64}\b)",
    re.IGNORECASE,
)
_MODEL_HIDDEN_KEY_RE = re.compile(
    r"(?:^(?:id|ids|checksum|checksums|source|sources|ref|refs)$|"
    r"(?:^|_)[a-z][a-z0-9]*_ids?(?:$|_)|"
    r"(?:_|^)(?:revision_id|artifact_id|workspace_id|project_id|parent_revision_id|"
    r"reference_id|source_id|binding_id|run_id|model_id|provider_id|"
    r"checksum|checksums|ids?|refs?)(?:$|_)|"
    r"(?:^|_)(?:raw|graph|path|filepath|filename|token|secret|password|credential|authorization|api[_-]?key)(?:$|_))",
    re.IGNORECASE,
)


def _model_policy_key(value: Any) -> str:
    """Normalize a field name before applying the provider privacy policy.

    Durable DTOs are snake_case, but browser-facing payloads and older stored
    envelopes may use camelCase or PascalCase (for example ``modelId`` or
    ``ParentRevisionID``).  The normalized form is used *only* for policy
    matching; the durable payload and semantic keys are never rewritten.
    """

    text = str(value).replace("-", "_")
    # Split acronym-to-word boundaries first (``HTTPServer`` ->
    # ``HTTP_Server``), then ordinary lower/digit-to-upper boundaries
    # (``modelId`` -> ``model_Id``).
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    return text.lower()


def _model_hidden_key(value: Any) -> bool:
    """Return whether a key is infrastructure-only in model projections."""

    return bool(_MODEL_HIDDEN_KEY_RE.search(_model_policy_key(value)))


_MODEL_PROMPT_FIELDS: dict[str, tuple[str, ...]] = {
    "image": ("media", "positive", "negative", "subject", "composition", "lighting", "constraints"),
    "video": ("media", "scene", "subject_action", "timeline", "camera", "motion", "audio_dialogue", "constraints", "reference_alignment"),
}


class AssistantEditingError(Exception):
    """Base error for assistant editing failures."""


class RevisionConflict(AssistantEditingError):
    """The proposal was based on a revision that is no longer current."""


class StaleProposal(RevisionConflict):
    """An immutable proposal can no longer be applied."""


class InvalidPatch(AssistantEditingError):
    """Provider output failed media/changed-field validation."""


class AssistantProviderUnavailable(AssistantEditingError):
    """No explicitly authorized Assistant provider can serve this edit.

    ``diagnostic`` is an optional bounded PromptDiagnostic projection.  The
    exception deliberately accepts only that projection so API boundaries can
    expose a useful recovery kind without leaking provider bodies or URLs.
    """

    def __init__(self, message: str = "assistant provider is unavailable", *, diagnostic: Any = None) -> None:
        self.diagnostic: dict[str, Any] | None = None
        if diagnostic is not None:
            try:
                from .llm import PromptDiagnostic

                if isinstance(diagnostic, PromptDiagnostic):
                    self.diagnostic = diagnostic.model_dump(mode="json")
                elif isinstance(diagnostic, Mapping):
                    self.diagnostic = PromptDiagnostic.model_validate(diagnostic).model_dump(mode="json")
            except (ImportError, TypeError, ValueError):
                self.diagnostic = None
        super().__init__(message)


class AssistantNotFound(AssistantEditingError):
    """A scoped assistant resource does not exist."""


class CompositeReferenceResolver:
    """Resolve immutable reference checksums across the existing stores.

    Prompt revisions can reference Core identity/pattern versions as well as
    Run assets/output versions.  Keeping this adapter read-only avoids copying
    either domain into Assistant state while making the Generate pin boundary
    fail closed when a scoped checksum cannot be resolved.
    """

    def __init__(self, *resolvers: Any) -> None:
        self.resolvers = tuple(item for item in resolvers if item is not None)

    async def _resolve(
        self,
        names: tuple[str, ...],
        scope: ScopeContext,
        source_id: str,
    ) -> Any | None:
        for resolver in self.resolvers:
            for name in names:
                method = getattr(resolver, name, None)
                if not callable(method):
                    continue
                try:
                    value = method(scope, source_id)
                    if inspect.isawaitable(value):
                        value = await value
                    if value is not None:
                        return value
                except (AssistantNotFound, KeyError, ScopeViolation):
                    continue
                except AssetMediaMismatch:
                    continue
        return None

    async def resolve_asset_metadata(self, scope: ScopeContext, source_id: str) -> Any | None:
        return await self._resolve(
            ("resolve_asset_metadata", "get_asset"),
            scope,
            source_id,
        )

    async def resolve_output_version_source(self, scope: ScopeContext, source_id: str) -> Any | None:
        return await self._resolve(("resolve_output_version_reference", "resolve_output_version_source", "get_output_version"), scope, source_id)

    async def resolve_identity_version(self, scope: ScopeContext, source_id: str) -> Any | None:
        return await self._resolve(("resolve_identity_version", "get_identity_version"), scope, source_id)

    async def resolve_pattern_version(self, scope: ScopeContext, source_id: str) -> Any | None:
        value = await self._resolve(("resolve_pattern_version", "get_pattern_version"), scope, source_id)
        if isinstance(value, BaseModel) and not hasattr(value, "checksum"):
            payload = value.model_dump(mode="json")
            payload["checksum"] = canonical_checksum(payload)
            return payload
        return value


def _now() -> datetime:
    return datetime.now(UTC)


def _copy(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_copy(deep=True)
    return copy.deepcopy(value)


def _safe_json(value: Any, *, field: str = "value") -> Any:
    """Validate a secret-free JSON-shaped semantic value."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            key_text = str(key)
            if _FORBIDDEN_KEY_RE.search(key_text):
                raise ValueError(f"{field}.{key_text} is not accepted")
            # The browser keeps per-resource recommendation edits in a map
            # keyed as ``model:<opaque-id>`` / ``lora:<opaque-id>``.  Permit
            # that exact shape only below the dedicated recommendation_edits
            # field; arbitrary colon keys must remain rejected.
            recommendation_resource_key = (
                field in _IMAGE_RECOMMENDATION_EDIT_FIELDS
                and _IMAGE_RECOMMENDATION_RESOURCE_KEY_RE.fullmatch(key_text) is not None
            )
            if not recommendation_resource_key and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,79}", key_text):
                raise ValueError(f"{field}.{key_text} has an invalid name")
            result[key_text] = _safe_json(child, field=f"{field}.{key_text}")
        return result
    if isinstance(value, (list, tuple)):
        return [_safe_json(child, field=f"{field}[]") for child in value]
    if isinstance(value, str):
        if "\x00" in value or len(value) > _MAX_INSTRUCTION or _FORBIDDEN_VALUE_RE.search(value):
            raise ValueError(f"{field} contains invalid text")
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise ValueError(f"{field} must be JSON serializable")


def validate_creation_settings(value: Mapping[str, Any], *, field: str = "artifact.settings") -> dict[str, Any]:
    """Validate the image/video Creation settings before store mutation.

    The HTTP Create/Save boundary uses this same validator as the immutable
    Assistant projection.  Keeping the preflight here prevents a malformed
    canonical settings map from being persisted and only failing later while
    the response is projected.  Provider/source URLs remain rejected by the
    existing semantic value guard; public recommendation provenance belongs
    to Preset metadata and is rehydrated separately by the image UI.
    """

    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    validated = _safe_json(value, field=field)
    if not isinstance(validated, dict):  # pragma: no cover - guarded above
        raise ValueError(f"{field} must be an object")
    if "material_bindings" in validated:
        bindings = validated["material_bindings"]
        if not isinstance(bindings, list) or len(bindings) > 8:
            raise ValueError(f"{field}.material_bindings must be a list of at most 8 bindings")
        required = {"handle", "component_id", "component_revision_id", "checksum"}
        for binding in bindings:
            if not isinstance(binding, dict) or set(binding) != required:
                raise ValueError(f"{field}.material_bindings must contain exactly the four binding fields")
            MaterialBinding.model_validate(binding)
    return validated


def _legacy_creation_settings_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    """Project legacy recommendation provenance out of execution settings.

    Older Creation rows may contain a public catalog ``sourceRef`` inside
    ``recommendation_edits`` because that field predates the Preset metadata
    boundary.  Validate it with the existing B03 source-ref policy, then omit
    both valid and invalid source fields from the read projection.  The raw
    canonical JSON and its checksum stay untouched; the URL never reaches a
    GenerationPromptPin or the public Creation settings DTO.
    """

    projected = copy.deepcopy(dict(value))
    try:
        from .image_recommendations import _validate_source_ref
    except ImportError:  # pragma: no cover - installed package layout
        _validate_source_ref = None
    for edits_key in ("recommendation_edits", "recommendationEdits"):
        edits = projected.get(edits_key)
        if not isinstance(edits, Mapping):
            continue
        projected_edits: dict[Any, Any] = {}
        for resource_key, raw_edit in edits.items():
            if not isinstance(raw_edit, Mapping):
                projected_edits[resource_key] = raw_edit
                continue
            edit = dict(raw_edit)
            for source_key in ("source_ref", "sourceRef"):
                source_ref = edit.pop(source_key, None)
                if source_ref in (None, "") or _validate_source_ref is None:
                    continue
                try:
                    _validate_source_ref(source_ref)
                except (TypeError, ValueError):
                    # Legacy unsafe provenance is quarantined from the read
                    # projection without mutating or deleting its source row.
                    continue
            projected_edits[resource_key] = edit
        projected[edits_key] = projected_edits
    return projected


def _scope_key(scope: Any) -> tuple[str, str, str]:
    workspace = getattr(scope, "workspace_id", None)
    project = getattr(scope, "project_id", None)
    principal = getattr(scope, "principal_id", None)
    if not workspace or not project or not principal:
        raise ScopeViolation("assistant editing requires a project scope")
    return str(principal), str(workspace), str(project)


def _deterministic_session_id(scope: ScopeContext, idempotency_key: str) -> str:
    """Derive a durable session id for a retried New Chat request.

    Session rows intentionally do not carry a second idempotency table.  A
    scope-bound deterministic id lets PostgreSQL's existing primary key act as
    the replay gate across API restarts while still preventing the same caller
    key from being reused for another project or principal.
    """

    principal, workspace, project = _scope_key(scope)
    material = "\x00".join((principal, workspace, project, idempotency_key)).encode("utf-8")
    return "ses_" + hashlib.sha256(material).hexdigest()[:32]


class CreativeRevision(BaseModel):
    """Immutable current creative revision owned by an artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    revision_id: str = Field(default_factory=lambda: opaque_id("crv"))
    artifact_id: str
    workspace_id: str
    project_id: str
    media: Literal["image", "video"]
    canonical_prompt: CreativePrompt
    reference_plan: tuple[ReferencePlanItem, ...] = Field(default=(), max_length=8, exclude_if=lambda value: not value)
    references: tuple[GenerationReferencePin, ...] = Field(default=(), max_length=64)
    settings: dict[str, Any] = Field(default_factory=dict)
    revision: int = Field(default=1, ge=1)
    parent_revision_id: str | None = None
    source: Literal["baseline", "assistant", "start_over", "manual"] = "baseline"
    # Canonical stores may expose a stronger checksum (H3 plan checksum or a
    # PromptRevision canonical checksum) than this projection's envelope.  A
    # projection can carry that checksum without creating a second source of
    # truth; standalone test artifacts leave it unset.
    checksum_override: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    created_at: datetime = Field(default_factory=_now)

    @field_validator("revision_id", "artifact_id", "workspace_id", "project_id", "parent_revision_id")
    @classmethod
    def id_safe(cls, value: str | None) -> str | None:
        if value is not None and (not value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,175}", value)):
            raise ValueError("revision identifiers must be opaque")
        return value

    @field_validator("settings")
    @classmethod
    def settings_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _safe_json(value, field="revision.settings")

    @model_validator(mode="after")
    def media_match(self) -> CreativeRevision:
        if self.canonical_prompt.media != self.media:
            raise ValueError("revision media does not match canonical prompt")
        return self

    @property
    def checksum(self) -> str:
        if self.checksum_override is not None:
            return self.checksum_override
        return canonical_checksum(
            {
                "media": self.media,
                "canonical_prompt": self.canonical_prompt,
                "references": self.references,
                "settings": self.settings,
            }
        )


class ArtifactSnapshot(BaseModel):
    """Project-scoped editing root and its current revision projection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: str
    workspace_id: str
    project_id: str
    media: Literal["image", "video"]
    current_revision_id: str
    current_revision_checksum: str
    current_revision: CreativeRevision
    revisions: tuple[CreativeRevision, ...] = ()
    references: tuple[GenerationReferencePin, ...] = ()
    settings: dict[str, Any] = Field(default_factory=dict)
    output_ids: tuple[str, ...] = ()
    parent_artifact_id: str | None = None
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def coherent(self) -> ArtifactSnapshot:
        if self.current_revision.artifact_id != self.artifact_id:
            raise ValueError("current revision belongs to another artifact")
        if self.current_revision_id != self.current_revision.revision_id:
            raise ValueError("current revision ID is inconsistent")
        if self.current_revision_checksum != self.current_revision.checksum:
            raise ValueError("current revision checksum is inconsistent")
        if self.current_revision.media != self.media:
            raise ValueError("artifact media is inconsistent")
        return self


class AssistantSession(BaseModel):
    """Durable conversation scoped to one project and editing artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Reuse the platform SessionId namespace so Assistant sessions can be
    # referenced by existing auth/session projections without a parallel ID
    # type.  The artifact binding remains the PromptDraft/Plan/H3 ID.
    session_id: str = Field(default_factory=lambda: opaque_id("ses"))
    workspace_id: str
    project_id: str
    principal_id: str
    artifact_id: str
    started_revision_id: str
    started_revision_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    summary: str = ""
    summary_revision: int = Field(default=0, ge=0)
    context_compaction: dict[str, Any] = Field(default_factory=dict)
    status: Literal["active", "archived"] = "active"
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @field_validator("summary")
    @classmethod
    def summary_safe(cls, value: str) -> str:
        if "\x00" in value or len(value) > 32_000 or _FORBIDDEN_VALUE_RE.search(value):
            raise ValueError("session summary is invalid")
        return value

    @model_validator(mode="after")
    def identity_safe(self) -> "AssistantSession":
        if not re.fullmatch(r"^ses_[A-Za-z0-9_-]{8,160}$", self.session_id):
            raise ValueError("assistant session id is invalid")
        # Canvas Agent sessions are bound to the durable ``Canvas`` semantic
        # document just like image/video/H3 sessions are bound to their
        # canonical artifact.  Keep this allow-list explicit so a session
        # cannot be attached to an arbitrary database identifier.
        if not re.fullmatch(r"^(?:art|pdr|vpl|h3p|cvs)_[A-Za-z0-9_-]{8,160}$", self.artifact_id):
            raise ValueError("assistant session artifact id is invalid")
        return self

    @field_validator("context_compaction")
    @classmethod
    def context_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _safe_json(value, field="session.context_compaction")


class AssistantTurn(BaseModel):
    """Persisted user/assistant turn with secret-free content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_id: str = Field(default_factory=lambda: opaque_id("atu"))
    session_id: str
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=32_000)
    changed_fields: tuple[str, ...] = ()
    preserved_fields: tuple[str, ...] = ()
    token_count: int | None = Field(default=None, ge=0, le=1_000_000)
    created_at: datetime = Field(default_factory=_now)

    @field_validator("content")
    @classmethod
    def content_safe(cls, value: str) -> str:
        if "\x00" in value or _FORBIDDEN_VALUE_RE.search(value) or re.search(r"(?:api[_-]?key|access[_-]?token|authorization|secret|password)\s*[:=]", value, re.IGNORECASE):
            # Secret-like text is not needed for durable editing context.  A
            # provider response containing it must fail closed rather than be
            # written to the transcript.
            raise ValueError("assistant turn contains a forbidden value")
        return value

    @field_validator("changed_fields", "preserved_fields")
    @classmethod
    def fields_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("turn fields must be unique")
        for value in values:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,127}", value):
                raise ValueError("turn field is invalid")
        return values


def _turn_identity_matches(existing: AssistantTurn, incoming: AssistantTurn) -> bool:
    """Compare the immutable turn payload used by the idempotency fence.

    ``created_at`` is deliberately excluded.  It is assigned by the winner
    and therefore cannot be part of a retry request's identity.  Every field
    that can affect the transcript/context projection is compared exactly;
    callers must never receive a losing payload merely because its turn ID
    happened to collide.
    """

    return (
        existing.session_id,
        existing.role,
        existing.content,
        existing.changed_fields,
        existing.preserved_fields,
        existing.token_count,
    ) == (
        incoming.session_id,
        incoming.role,
        incoming.content,
        incoming.changed_fields,
        incoming.preserved_fields,
        incoming.token_count,
    )


def _canvas_apply_key_matches_proposal(proposal: "CanvasAgentProposal", apply_idempotency_key: str) -> bool:
    """Validate the canonical deterministic receipt key before reconciliation.

    ``CanvasStore.find_canvas_agent_action_result`` performs the full receipt
    verification.  This narrower guard prevents callers from directly moving
    an already-discarded proposal to ``applied`` with an arbitrary key.
    """

    plan_id = proposal.plan.get("plan_id") if isinstance(proposal.plan, Mapping) else None
    if not isinstance(plan_id, str):
        return False
    prefix = "canvas-agent-apply:"
    if not apply_idempotency_key.startswith(prefix):
        return False
    parts = apply_idempotency_key.split(":")
    if len(parts) != 3:
        return False
    if parts[1] != hashlib.sha256(plan_id.encode("utf-8")).hexdigest() or not parts[2].startswith("prn_"):
        return False
    return proposal.principal_id == parts[2]


class AssistantPatch(BaseModel):
    """Validated media-specific patch returned by an assistant provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_revision_id: str
    base_revision_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    media: Literal["image", "video"]
    changes: dict[str, Any] = Field(default_factory=dict)
    changed_fields: tuple[str, ...] = ()
    preserved_fields: tuple[str, ...] = ()
    reference_bindings: tuple[GenerationReferencePin, ...] | None = None
    settings: dict[str, Any] | None = None
    # H3 keeps its typed Base/Reference content in the existing H3 schema;
    # this optional envelope lets the shared proposal/Apply lifecycle carry
    # that content without flattening it into VideoCreativePrompt fields.
    typed_content: dict[str, Any] | None = None
    rationale: str = ""
    reference_plan: tuple[ReferencePlanItem, ...] = Field(default=(), max_length=8, exclude_if=lambda value: not value)
    # Provider provenance is carried with the immutable proposal rather than
    # inferred from the current catalog after the fact.  The values are
    # server-issued opaque IDs (or a compatibility fixture ID); they never
    # contain endpoints, paths, credentials, or raw provider output.
    provider_id: str | None = Field(default=None, max_length=160)
    model_id: str | None = Field(default=None, max_length=160)
    prompt_job_id: str | None = Field(default=None, max_length=160)

    @field_validator("changes")
    @classmethod
    def changes_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _safe_json(value, field="patch.changes")

    @field_validator("settings")
    @classmethod
    def patch_settings_safe(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if value is None else _safe_json(value, field="patch.settings")

    @field_validator("typed_content")
    @classmethod
    def typed_content_safe(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if value is None else _safe_json(value, field="patch.typed_content")

    @field_validator("changed_fields", "preserved_fields")
    @classmethod
    def patch_fields_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("patch fields must be unique")
        for value in values:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,127}", value):
                raise ValueError("patch field is invalid")
        return values

    @field_validator("rationale")
    @classmethod
    def rationale_safe(cls, value: str) -> str:
        if len(value) > 4_000 or _FORBIDDEN_VALUE_RE.search(value):
            raise ValueError("patch rationale contains a forbidden value")
        return value

    @field_validator("provider_id", "model_id", "prompt_job_id")
    @classmethod
    def provenance_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", value) or _FORBIDDEN_VALUE_RE.search(value):
            raise ValueError("patch provider provenance is invalid")
        return value


class AssistantProposal(BaseModel):
    """Immutable proposed revision awaiting explicit Apply/Discard."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str = Field(default_factory=lambda: opaque_id("aps"))
    session_id: str
    artifact_id: str
    workspace_id: str
    project_id: str
    principal_id: str | None = None
    base_revision_id: str
    base_revision_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_revision_number: int | None = Field(default=None, ge=1)
    proposed_revision: CreativeRevision
    patch: AssistantPatch
    status: Literal["proposed", "applied", "discarded"] = "proposed"
    proposal_checksum: str = ""
    idempotency_key: str | None = None
    request_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    apply_idempotency_key: str | None = None
    created_at: datetime = Field(default_factory=_now)
    applied_revision_id: str | None = None
    applied_at: datetime | None = None

    @model_validator(mode="after")
    def coherent(self) -> AssistantProposal:
        if self.proposed_revision.artifact_id != self.artifact_id:
            raise ValueError("proposal revision belongs to another artifact")
        if self.proposed_revision.workspace_id != self.workspace_id or self.proposed_revision.project_id != self.project_id:
            raise ValueError("proposal revision belongs to another scope")
        if self.patch.base_revision_id != self.base_revision_id or self.patch.base_revision_checksum != self.base_revision_checksum:
            raise ValueError("patch base does not match proposal base")
        if self.proposed_revision.parent_revision_id != self.base_revision_id:
            raise ValueError("proposal revision parent does not match base revision")
        if self.base_revision_number is not None and self.proposed_revision.revision != self.base_revision_number + 1:
            raise ValueError("proposal revision number is not the next immutable revision")
        if self.patch.media != self.proposed_revision.media:
            raise ValueError("patch media does not match proposal revision")
        expected = canonical_checksum(
            {
                "proposal_id": self.proposal_id,
                "session_id": self.session_id,
                "artifact_id": self.artifact_id,
                "base_revision_id": self.base_revision_id,
                "base_revision_checksum": self.base_revision_checksum,
                "proposed_revision": self.proposed_revision,
                "patch": self.patch,
            }
        )
        if self.proposal_checksum and self.proposal_checksum != expected:
            raise ValueError("proposal checksum is invalid")
        if not self.proposal_checksum:
            object.__setattr__(self, "proposal_checksum", expected)
        if self.status == "applied" and not self.applied_revision_id:
            raise ValueError("applied proposal requires an applied revision")
        return self


class CanvasAgentProposal(BaseModel):
    """Durable proposal envelope for a typed Canvas Agent plan.

    Canvas plans are not creative image/video revisions.  They therefore use
    the existing ``assistant_edit_proposals`` JSON columns through this small
    typed adapter instead of trying to coerce a graph action into
    :class:`CreativeRevision`.  ``plan`` is normalised with the semantic
    ``CanvasAgentPlan`` validator on every construction/read; the database
    stores only the resulting secret-free JSON snapshot.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str = Field(default_factory=lambda: opaque_id("aps"))
    session_id: str
    artifact_id: str
    workspace_id: str
    project_id: str
    principal_id: str | None = None
    base_revision_id: str
    base_revision_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_revision_number: int | None = Field(default=None, ge=1)
    plan: dict[str, Any]
    prompt_revision_id: str
    # ``applying`` is the durable two-phase Apply reservation.  It is not a
    # public mutable state transition: callers must use the dedicated store
    # reservation/reconciliation seams below so a crash between the Canvas
    # action receipt and proposal update can be recovered safely.
    status: Literal["proposed", "applying", "applied", "discarded"] = "proposed"
    proposal_checksum: str = ""
    idempotency_key: str | None = None
    request_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    apply_idempotency_key: str | None = None
    created_at: datetime = Field(default_factory=_now)
    applied_revision_id: str | None = None
    applied_at: datetime | None = None

    @model_validator(mode="after")
    def coherent(self) -> "CanvasAgentProposal":
        if not re.fullmatch(r"^aps_[A-Za-z0-9_-]{8,160}$", self.proposal_id):
            raise ValueError("Canvas Agent proposal id is invalid")
        if not re.fullmatch(r"^ses_[A-Za-z0-9_-]{8,160}$", self.session_id):
            raise ValueError("Canvas Agent proposal session id is invalid")
        if not re.fullmatch(r"^cvs_[A-Za-z0-9_-]{8,160}$", self.artifact_id):
            raise ValueError("Canvas Agent proposal artifact id is invalid")
        if not re.fullmatch(r"^wsp_[A-Za-z0-9_-]{8,160}$", self.workspace_id):
            raise ValueError("Canvas Agent proposal workspace id is invalid")
        if not re.fullmatch(r"^prj_[A-Za-z0-9_-]{8,160}$", self.project_id):
            raise ValueError("Canvas Agent proposal project id is invalid")
        if self.principal_id is not None and not re.fullmatch(r"^prn_[A-Za-z0-9_-]{8,160}$", self.principal_id):
            raise ValueError("Canvas Agent proposal principal id is invalid")
        if not re.fullmatch(r"^cvr_[A-Za-z0-9_-]{8,160}$", self.base_revision_id):
            raise ValueError("Canvas Agent proposal base revision id is invalid")
        if not re.fullmatch(r"^prv_[A-Za-z0-9_-]{8,160}$", self.prompt_revision_id):
            raise ValueError("Canvas Agent proposal prompt revision id is invalid")
        if self.applied_revision_id is not None and not re.fullmatch(r"^cvr_[A-Za-z0-9_-]{8,160}$", self.applied_revision_id):
            raise ValueError("Canvas Agent proposal applied revision id is invalid")
        if self.idempotency_key is not None and not _IDEMPOTENCY_RE.fullmatch(self.idempotency_key):
            raise ValueError("invalid Canvas Agent proposal idempotency key")
        if self.apply_idempotency_key is not None and not _IDEMPOTENCY_RE.fullmatch(self.apply_idempotency_key):
            raise ValueError("invalid Canvas Agent apply idempotency key")

        # Import lazily to keep assistant_editing independent of the Canvas
        # module's optional runtime import path and avoid duplicate package
        # model classes in source-tree tests.
        try:
            try:
                from generation_studio.canvas import CanvasAgentPlan  # type: ignore[import-not-found]
            except ModuleNotFoundError:
                from generation_studio.canvas import CanvasAgentPlan  # type: ignore[import-not-found]
            typed = CanvasAgentPlan.model_validate(self.plan)
        except (ImportError, TypeError, ValueError) as exc:
            raise ValueError("Canvas Agent proposal plan is invalid") from exc
        if typed.canvas_id != self.artifact_id:
            raise ValueError("Canvas Agent proposal plan targets another Canvas")
        if typed.base_canvas_revision_id != self.base_revision_id or typed.base_canvas_checksum != self.base_revision_checksum:
            raise ValueError("Canvas Agent proposal base does not match plan")
        if typed.plan_id != self.plan.get("plan_id"):
            raise ValueError("Canvas Agent proposal plan identity is invalid")
        _safe_json(self.plan, field="canvas_agent_proposal.plan")
        expected = body_digest({
            "proposal_id": self.proposal_id,
            "session_id": self.session_id,
            "artifact_id": self.artifact_id,
            "base_revision_id": self.base_revision_id,
            "base_revision_checksum": self.base_revision_checksum,
            "prompt_revision_id": self.prompt_revision_id,
            "plan": self.plan,
        })
        if self.proposal_checksum and self.proposal_checksum != expected:
            raise ValueError("Canvas Agent proposal checksum is invalid")
        if not self.proposal_checksum:
            object.__setattr__(self, "proposal_checksum", expected)
        if self.status == "applying" and not self.apply_idempotency_key:
            raise ValueError("applying Canvas Agent proposal requires an apply idempotency key")
        if self.status == "applied" and not self.applied_revision_id:
            raise ValueError("applied Canvas Agent proposal requires an applied revision")
        return self

    @property
    def plan_id(self) -> str:
        return str(self.plan.get("plan_id"))


class CompiledAssistantContext(BaseModel):
    """Bounded provider context; full transcript remains in the store."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    project_constraints: tuple[str, ...] = ()
    current_revision: dict[str, Any]
    references: tuple[dict[str, Any], ...] = ()
    settings: dict[str, Any] = Field(default_factory=dict)
    session_summary: str = ""
    recent_turns: tuple[dict[str, str], ...] = ()
    instruction: str
    truncated: bool = False

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def as_payload(self) -> dict[str, Any]:
        """Return the complete server-side context envelope.

        This method intentionally retains revision/checksum/reference lineage
        for idempotency digests, durable audit, and CAS validation.  Provider
        adapters must use :meth:`model_payload` instead; keeping the two
        projections separate prevents a future adapter from accidentally
        serialising server-owned identifiers into a model message.
        """

        return self.model_dump(mode="json")

    @staticmethod
    def _scrub_text(value: Any) -> str:
        """Remove opaque lineage tokens from text sent to the provider."""

        text = str(value)
        if _FORBIDDEN_VALUE_RE.search(text):
            return "[sensitive content omitted]"
        return _MODEL_OPAQUE_TOKEN_RE.sub("[internal reference omitted]", text)

    @classmethod
    def _semantic_tree(cls, value: Any) -> Any:
        """Project an already validated value without infrastructure keys.

        ``settings`` and conversational fields are validated by the durable
        assistant models before reaching this class.  They can still contain
        future/legacy fields, so the provider projection is allow-by-default
        for semantic values while filtering ID, lineage, raw graph/path, and
        credential-shaped keys recursively.
        """

        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        if isinstance(value, Mapping):
            projected: dict[str, Any] = {}
            for key, child in value.items():
                key_text = str(key)
                if _model_hidden_key(key_text):
                    continue
                projected[key_text] = cls._semantic_tree(child)
            return projected
        if isinstance(value, (list, tuple)):
            return [cls._semantic_tree(child) for child in value]
        if isinstance(value, str):
            return cls._scrub_text(value)
        return value

    def model_payload(self) -> dict[str, Any]:
        """Return the explicit semantic projection used in model messages.

        The durable payload and its digest keep all opaque revision/source
        references, while this projection exposes only the media prompt,
        reference *kind/role*, bounded settings, and conversation text.  No
        revision IDs, checksums, source/reference IDs, raw graphs/paths, or
        credential-shaped values are emitted here.
        """

        current = self.current_revision if isinstance(self.current_revision, Mapping) else {}
        media = current.get("media")
        media_key = media if isinstance(media, str) and media in _MODEL_PROMPT_FIELDS else None
        canonical = current.get("canonical_prompt")
        if isinstance(canonical, Mapping):
            fields = _MODEL_PROMPT_FIELDS.get(media_key or "", ("media",))
            semantic_prompt = {
                field: self._semantic_tree(canonical[field])
                for field in fields
                if field in canonical and not _model_hidden_key(field)
            }
        else:
            semantic_prompt = {}

        references: list[dict[str, Any]] = []
        for reference in self.references:
            if not isinstance(reference, Mapping):
                continue
            # Reference identity/checksum is server-only.  The model only
            # needs the semantic role and source kind to reason about intent.
            projected = {
                field: self._semantic_tree(reference[field])
                for field in ("role", "source_type")
                if field in reference
            }
            if projected:
                references.append(projected)

        recent_turns: list[dict[str, str]] = []
        for turn in self.recent_turns:
            if not isinstance(turn, Mapping):
                continue
            role = turn.get("role")
            content = turn.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                continue
            recent_turns.append({"role": self._scrub_text(role), "content": self._scrub_text(content)})

        constraints = [self._scrub_text(item) for item in self.project_constraints if str(item).strip()]
        return {
            "current_revision": {
                "media": self._scrub_text(media) if isinstance(media, str) else media,
                "canonical_prompt": semantic_prompt,
            },
            "references": references,
            "settings": self._semantic_tree(self.settings),
            "project_constraints": constraints,
            "session_summary": self._scrub_text(self.session_summary),
            "recent_turns": recent_turns,
            "instruction": self._scrub_text(self.instruction),
            "truncated": self.truncated,
        }


class ContextCompiler:
    """Deterministic context compaction with pinned constraints and limits."""

    def __init__(self, *, recent_turn_limit: int = 8, max_context_chars: int = 48_000, max_turn_chars: int = 6_000, max_summary_chars: int = 8_000):
        if recent_turn_limit < 0 or max_context_chars < 512 or max_turn_chars < 128 or max_summary_chars < 128:
            raise ValueError("invalid context compiler limits")
        self.recent_turn_limit = recent_turn_limit
        self.max_context_chars = max_context_chars
        self.max_turn_chars = max_turn_chars
        self.max_summary_chars = max_summary_chars

    @staticmethod
    def _trim(value: str, limit: int) -> tuple[str, bool]:
        if len(value) <= limit:
            return value, False
        return value[: max(0, limit - 1)] + "…", True

    def compile(
        self,
        artifact: ArtifactSnapshot,
        session: AssistantSession,
        turns: list[AssistantTurn] | tuple[AssistantTurn, ...],
        instruction: str,
        *,
        project_constraints: list[str] | tuple[str, ...] = (),
    ) -> CompiledAssistantContext:
        instruction = str(instruction)
        if not instruction.strip() or len(instruction) > _MAX_INSTRUCTION or _FORBIDDEN_VALUE_RE.search(instruction):
            raise ValueError("assistant instruction is invalid")
        normalized_constraints: list[str] = []
        for item in project_constraints:
            value = str(item).strip()
            if not value:
                continue
            if len(value) > 2_000 or _FORBIDDEN_VALUE_RE.search(value):
                raise ValueError("assistant project constraint is invalid")
            normalized_constraints.append(value)
        constraints = tuple(dict.fromkeys(normalized_constraints[:64]))
        summary, truncated = self._trim(session.summary, self.max_summary_chars)
        selected = list(turns)[-self.recent_turn_limit :] if self.recent_turn_limit else []
        recent: list[dict[str, str]] = []
        for turn in selected:
            content, was_trimmed = self._trim(turn.content, self.max_turn_chars)
            truncated = truncated or was_trimmed
            recent.append({"role": turn.role, "content": content})
        current = {
            "revision_id": artifact.current_revision.revision_id,
            "checksum": artifact.current_revision.checksum,
            "media": artifact.media,
            "canonical_prompt": artifact.current_revision.canonical_prompt.model_dump(mode="json"),
        }
        # PromptDraft/VideoPlan projections keep reference/settings lineage on
        # the artifact envelope while the legacy PromptRevision payload may
        # not have typed fields. Prefer the revision when present and fall
        # back to the artifact-level projection instead of silently dropping
        # provider-relevant context.
        source_refs = artifact.current_revision.references or artifact.references
        refs = tuple(ref.model_dump(mode="json") for ref in source_refs)
        source_settings = artifact.current_revision.settings or artifact.settings
        settings = _safe_json(source_settings, field="context.settings")
        result = CompiledAssistantContext(
            project_constraints=constraints,
            current_revision=current,
            references=refs,
            settings=settings,
            session_summary=summary,
            recent_turns=tuple(recent),
            instruction=instruction,
            truncated=truncated,
        )
        # Bound the complete payload deterministically.  Truncate least
        # important recent turns first while retaining the instruction/current
        # revision and pinned constraints.
        encoded = json.dumps(result.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        while len(encoded) > self.max_context_chars and recent:
            recent.pop(0)
            truncated = True
            result = result.model_copy(update={"recent_turns": tuple(recent), "truncated": truncated})
            encoded = json.dumps(result.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if len(encoded) > self.max_context_chars:
            # Never drop current canonical fields or the current instruction;
            # reduce the summary only as a final deterministic step.
            available = max(0, self.max_context_chars // 3)
            result = result.model_copy(update={"session_summary": summary[:available] + ("…" if len(summary) > available else ""), "truncated": True})
            encoded = json.dumps(result.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if len(encoded) > self.max_context_chars:
            # Canonical revision/instruction are safety-critical and cannot be
            # silently dropped.  Fail closed rather than exceeding the
            # provider context limit or invoking an unbounded fallback.
            raise ValueError("assistant context exceeds configured bound")
        return result

    compile_context = compile


class PatchGenerator(Protocol):
    async def generate_patch(self, context: CompiledAssistantContext, instruction: str, current: CreativeRevision) -> AssistantPatch | Mapping[str, Any]: ...


class ExistingLLMAssistantPatchGenerator:
    """Adapter for an existing provider without exposing private responses."""

    def __init__(self, provider: Any | None = None, *, allow_fallback: bool = False):
        self.provider = provider
        self.allow_fallback = allow_fallback

    async def generate_patch(self, context: CompiledAssistantContext, instruction: str, current: CreativeRevision) -> AssistantPatch:
        result: Any = None
        provider = self.provider
        if provider is not None:
            method = getattr(provider, "generate_patch", None)
            if method is None and callable(provider):
                method = provider
            if method is not None:
                # Provider adapters receive only the explicit semantic
                # projection.  ``as_payload`` remains available to the server
                # for request digests/audit but must never cross this seam.
                model_payload = context.model_payload()
                # ``context`` may have been compiled before a caller retries
                # or replaces the instruction.  The method argument is the
                # explicit instruction for this invocation and must win over
                # the stale context field; otherwise a provider silently edits
                # using the previous turn.  Apply the same bounded validation
                # as ``ContextCompiler`` before projecting it to the model.
                explicit_instruction = str(instruction)
                if (
                    not explicit_instruction.strip()
                    or len(explicit_instruction) > _MAX_INSTRUCTION
                    or _FORBIDDEN_VALUE_RE.search(explicit_instruction)
                ):
                    raise InvalidPatch("assistant instruction is invalid")
                model_payload["instruction"] = context._scrub_text(explicit_instruction)
                # Keep the legacy third positional argument for adapters that
                # consume the canonical prompt directly, but project it from
                # the same model-safe envelope.  The durable ``current``
                # object remains server-side for validation/apply and must not
                # be serialised across this provider boundary.
                result = method(
                    model_payload,
                    model_payload["instruction"],
                    model_payload["current_revision"]["canonical_prompt"],
                )
                if inspect.isawaitable(result):
                    result = await result
        if result is None:
            if not self.allow_fallback:
                # Production must never turn an unavailable provider into a
                # synthetic edit.  Explicit fake/dev fixtures opt in below.
                raise InvalidPatch("assistant provider is not configured")
            # Explicit fake/dev behavior: append the instruction to the
            # current semantic subject/scene rather than treating the
            # instruction as a replacement full prompt.
            if current.media == "image":
                prompt = current.canonical_prompt
                assert isinstance(prompt, ImageCreativePrompt)
                text = instruction.strip()
                subject = f"{prompt.subject}, {text}" if prompt.subject else text
                changes: dict[str, Any] = {"subject": subject}
            else:
                prompt = current.canonical_prompt
                assert isinstance(prompt, VideoCreativePrompt)
                text = instruction.strip()
                action = f"{prompt.subject_action}, {text}" if prompt.subject_action else text
                changes = {"subject_action": action}
            changed = tuple(changes)
            preserved = tuple(name for name in _revision_field_names(current.media) if name not in changed)
            return AssistantPatch(
                base_revision_id=current.revision_id,
                base_revision_checksum=current.checksum,
                media=current.media,
                changes=changes,
                changed_fields=changed,
                preserved_fields=preserved,
            )
        if isinstance(result, AssistantPatch):
            return result
        if not isinstance(result, Mapping):
            raise InvalidPatch("assistant provider returned an invalid patch")
        payload = dict(result)
        payload.setdefault("base_revision_id", current.revision_id)
        payload.setdefault("base_revision_checksum", current.checksum)
        payload.setdefault("media", current.media)
        return AssistantPatch.model_validate(payload)


class PromptStoreAssistantPatchGenerator:
    """Run assistant edits through the existing versioned PromptStore.

    The adapter deliberately reuses PromptStore's provider catalog, egress
    policy, asset loader, and typed ``PromptOutput`` validation. Production
    PostgreSQL stores enqueue a durable PromptGenerationJob for the worker;
    explicit in-memory fixtures may still invoke their provider directly.
    The resulting typed output is reduced to a media-specific
    ``AssistantPatch`` by the shared revision service.
    """

    def __init__(
        self,
        prompt_store: Any,
        *,
        provider_id: str | None = None,
        model_id: str | None = None,
        external_egress_approved: bool = False,
        max_cost_micros: int | None = None,
        durable_wait_seconds: float = 180.0,
        durable_poll_seconds: float = 0.25,
    ) -> None:
        self.prompt_store = prompt_store
        self.provider_id = provider_id
        self.model_id = model_id
        self.external_egress_approved = bool(external_egress_approved)
        self.max_cost_micros = max_cost_micros
        if durable_wait_seconds <= 0 or durable_wait_seconds > 900:
            raise ValueError("durable assistant wait is outside the safe range")
        if durable_poll_seconds <= 0 or durable_poll_seconds > 5:
            raise ValueError("durable assistant poll is outside the safe range")
        self.durable_wait_seconds = float(durable_wait_seconds)
        self.durable_poll_seconds = float(durable_poll_seconds)

    def _uses_durable_prompt_queue(self) -> bool:
        """Return whether provider execution is owned by the worker queue.

        ``PostgresPromptStore`` is the production boundary and exposes a
        session factory.  In-memory stores are deliberately kept synchronous
        for contract fixtures so they do not require a background worker or a
        real llama.cpp process.
        """

        has_worker_entrypoint = any(
            callable(getattr(self.prompt_store, name, None))
            for name in ("process_next", "process_job")
        )
        return getattr(self.prompt_store, "session_factory", None) is not None and has_worker_entrypoint and all(
            callable(getattr(self.prompt_store, name, None))
            for name in ("create_job", "get_job", "get_draft")
        )

    async def _cancel_durable_job_best_effort(self, scope: ScopeContext, job_id: str | None) -> None:
        """Fence a timed-out/cancelled worker job without masking the cause."""

        if not job_id:
            return
        cancel = getattr(self.prompt_store, "cancel_job", None)
        if not callable(cancel):
            return
        try:
            result = cancel(scope, job_id)
            if inspect.isawaitable(result):
                await result
        except Exception:
            # The durable row or worker may have reached a terminal state
            # concurrently.  The caller's timeout/cancellation remains the
            # authoritative outcome for this request.
            pass

    async def _wait_for_durable_output(self, scope: ScopeContext, job: Any) -> tuple[Any, Any]:
        """Wait for the worker-owned PromptJob and load its typed revision."""

        getter = getattr(self.prompt_store, "get_job", None)
        draft_getter = getattr(self.prompt_store, "get_draft", None)
        if not callable(getter) or not callable(draft_getter):
            raise AssistantProviderUnavailable("assistant provider queue is unavailable")
        deadline = asyncio.get_running_loop().time() + self.durable_wait_seconds
        current = job
        try:
            while getattr(current, "status", None) in {"queued", "running", "recovering"}:
                if asyncio.get_running_loop().time() >= deadline:
                    await self._cancel_durable_job_best_effort(scope, getattr(current, "job_id", None))
                    raise AssistantProviderUnavailable(
                        "assistant provider queue timed out",
                        diagnostic={"kind": "transport_timeout"},
                    )
                await asyncio.sleep(self.durable_poll_seconds)
                current = getter(scope, current.job_id)
                if inspect.isawaitable(current):
                    current = await current
            status = getattr(current, "status", None)
            if status != "succeeded" or not isinstance(getattr(current, "draft_id", None), str):
                if status in {"failed", "cancelled"}:
                    raise AssistantProviderUnavailable(
                        "assistant provider/model is unavailable",
                        diagnostic=getattr(current, "diagnostic", None),
                    )
                raise InvalidPatch("assistant provider queue returned an invalid job")
            draft = draft_getter(scope, current.draft_id)
            if inspect.isawaitable(draft):
                draft = await draft
        except asyncio.CancelledError:
            await self._cancel_durable_job_best_effort(scope, getattr(current, "job_id", None))
            raise
        revisions = tuple(getattr(draft, "revisions", ()) or ())
        revision = next((item for item in revisions if getattr(item, "revision_id", None) == getattr(draft, "current_revision_id", None)), None)
        if revision is None:
            raise InvalidPatch("assistant provider queue returned no typed revision")
        return current, revision

    @staticmethod
    def _aliases(row: Any, field: str) -> set[str]:
        values = {getattr(row, field, None)}
        if field == "provider_id":
            values.add(getattr(row, "public_provider_id", None))
        else:
            values.add(getattr(row, "public_model_id", None))
        return {str(value) for value in values if isinstance(value, str) and value}

    async def _warm_provider_catalog(self) -> None:
        """遅延取得の provider catalog（DeepInfra）が未取得なら取得してから選択する。

        registry の ``capabilities()`` は I/O をせず取得済み snapshot だけを投影するため、
        API 起動直後は DeepInfra のモデルが候補に現れず、選択が必ず失敗していた。
        取得に失敗しても既存の選択ロジックの判断（unavailable）に任せる。
        """

        registry = getattr(self.prompt_store, "providers", None)
        catalog = getattr(registry, "deepinfra_catalog", None)
        getter = getattr(catalog, "get", None)
        if not callable(getter) or not getattr(registry, "deepinfra_catalog_auto_fetch", True):
            return
        peek = getattr(catalog, "peek", None)
        if callable(peek) and peek() is not None:
            return
        try:
            await getter()
        except Exception:
            return

    def _select_provider(
        self,
        media: str,
        *,
        provider_id: str | None = None,
        model_id: str | None = None,
        external_egress_approved: bool | None = None,
    ) -> tuple[str, str]:
        registry = getattr(self.prompt_store, "providers", None)
        capabilities = getattr(registry, "capabilities", None)
        resolve = getattr(registry, "resolve", None)
        if not callable(capabilities) or not callable(resolve):
            raise AssistantProviderUnavailable("assistant provider catalog is unavailable")
        try:
            rows = list(capabilities())
        except Exception as exc:
            raise AssistantProviderUnavailable("assistant provider catalog is unavailable") from exc

        requested = []
        requested_provider = provider_id if provider_id is not None else self.provider_id
        requested_model = model_id if model_id is not None else self.model_id
        if requested_provider and requested_model:
            requested.append((requested_provider, requested_model))
        elif requested_provider or requested_model:
            raise InvalidPatch("assistant provider and model must be selected together")
        egress_approved = self.external_egress_approved if external_egress_approved is None else bool(external_egress_approved)
        # Prefer the configured/default local model.  Remote providers are only
        # considered when explicitly selected and consented below.
        candidates = []
        for row in rows:
            if getattr(row, "enabled", True) is not True or media not in tuple(getattr(row, "media", ())):
                continue
            provider = str(getattr(row, "provider_id", ""))
            model = str(getattr(row, "model_id", ""))
            if requested and (requested[0][0] not in self._aliases(row, "provider_id") or requested[0][1] not in self._aliases(row, "model_id")):
                continue
            rank = (0 if getattr(row, "provider_kind", "") == "local_openai" else 1, 0 if getattr(row, "default", False) else 1, provider, model)
            candidates.append((rank, provider, model, row))
        for _, provider, model, row in sorted(candidates, key=lambda item: item[:3]):
            requires_egress = bool(getattr(row, "requires_external_egress", False))
            if requires_egress and not egress_approved:
                continue
            try:
                resolve(provider, model)
            except Exception:
                continue
            return provider, model
        raise AssistantProviderUnavailable("assistant provider/model is unavailable")

    @staticmethod
    def _request_text(context: CompiledAssistantContext, instruction: str) -> str:
        """Encode semantic context into the legacy PromptRequest text bound."""

        # Keep the full context in the server-side digest below, but send only
        # the model projection to the provider-facing PromptRequest text.
        payload = context.model_payload()
        payload["instruction"] = context._scrub_text(instruction)
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if len(encoded) <= 15_500:
            return encoded
        # PromptRequest is capped at 16k while the shared compiler can be
        # configured higher.  Drop only conversational context first; current
        # revision, constraints, references/settings, and instruction remain.
        compact = dict(payload)
        compact["recent_turns"] = []
        compact["session_summary"] = str(payload["session_summary"])[:2_000]
        encoded = json.dumps(compact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if len(encoded) > 15_500:
            compact["session_summary"] = ""
            compact["references"] = list(payload["references"])[:16]
            compact["settings"] = dict(list(payload["settings"].items())[:32])
            encoded = json.dumps(compact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if len(encoded) > 16_000:
            raise InvalidPatch("assistant provider context exceeds the request bound")
        return encoded

    async def generate_patch(
        self,
        context: CompiledAssistantContext,
        instruction: str,
        current: CreativeRevision,
        *,
        scope: ScopeContext | None = None,
        provider_id: str | None = None,
        model_id: str | None = None,
        external_egress_approved: bool | None = None,
        max_cost_micros: int | None = None,
        instruction_profile: str = "general",
        target_prompt_profile_id: str | None = None,
        material_bindings: tuple[MaterialBinding, ...] = (),
        active_reference_modes: tuple[str, ...] = (),
    ) -> AssistantPatch:
        from .llm import PromptRequest, ProviderUnavailable, prompt_diagnostic_from_error
        from .prompt_profiles import PROMPT_PROFILES

        if scope is None:
            raise InvalidPatch("assistant provider requires a resolved project scope")
        await self._warm_provider_catalog()
        provider_id, model_id = self._select_provider(
            current.media,
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=external_egress_approved,
        )
        egress_approved = self.external_egress_approved if external_egress_approved is None else bool(external_egress_approved)
        cost_budget = self.max_cost_micros if max_cost_micros is None else max_cost_micros
        purpose = "image_prompt" if current.media == "image" else "video_prompt"
        if target_prompt_profile_id is not None:
            profile = PROMPT_PROFILES.get(target_prompt_profile_id)
            if profile is None or profile.media != current.media:
                raise InvalidPatch("target prompt profile does not match the artifact media")
        patch_identity: dict[str, Any] = {"base": current.revision_id, "checksum": current.checksum, "instruction": instruction, "context": context.as_payload(), "instruction_profile": instruction_profile}
        if target_prompt_profile_id is not None:
            patch_identity["target_prompt_profile_id"] = target_prompt_profile_id
        if material_bindings:
            patch_identity["material_bindings"] = [item.model_dump(mode="json") for item in material_bindings]
        if active_reference_modes:
            patch_identity["active_reference_modes"] = active_reference_modes
        request = PromptRequest(
            material_bindings=material_bindings,
            active_reference_modes=active_reference_modes,
            media=current.media,
            purpose=purpose,
            request=self._request_text(context, instruction),
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=egress_approved,
            max_cost_micros=cost_budget,
            system_instruction_version=2 if instruction_profile == "nsfw" else 1,
            idempotency_key="assistant-patch-" + body_digest(patch_identity),
            target_prompt_profile_id=target_prompt_profile_id,
        )
        try:
            registry = self.prompt_store.providers
            capability = registry.validate_request(request)
            prompt_job = None
            if self._uses_durable_prompt_queue():
                prompt_job = await self.prompt_store.create_job(scope, request)
                prompt_job, prompt_revision = await self._wait_for_durable_output(scope, prompt_job)
                output = prompt_revision.output
            else:
                provider = registry.resolve(provider_id, model_id)
                assets_loader = getattr(self.prompt_store, "assets", None)
                if assets_loader is None or not callable(getattr(assets_loader, "load", None)):
                    raise InvalidPatch("assistant provider assets are unavailable")
                assets = assets_loader.load(
                    "image" if current.media == "image" else "video",
                    purpose=purpose,
                    system_version=2 if instruction_profile == "nsfw" else 1,
                    few_shot_version=1,
                    output_version=1,
                )
                if material_bindings:
                    resolver = getattr(self.prompt_store, "_resolve_material_bindings", None)
                    if not callable(resolver):
                        raise AssistantProviderUnavailable("material revision resolver is unavailable")
                    contexts = await resolver(scope, request, capability)
                    object.__setattr__(request, "_material_contexts", contexts)
                output = await provider.generate(request, assets)
                from .llm import PromptOutput
                output = output if isinstance(output, PromptOutput) else PromptOutput.model_validate(output)
        except (AssistantProviderUnavailable, InvalidPatch, MaterialBindingConflict):
            raise
        except ProviderUnavailable as exc:
            diagnostic = prompt_diagnostic_from_error(exc)
            raise AssistantProviderUnavailable(
                "assistant provider/model is unavailable",
                diagnostic=diagnostic,
            ) from exc
        except Exception as exc:
            raise InvalidPatch("assistant provider request failed") from exc

        if current.media == "image":
            assert isinstance(current.canonical_prompt, ImageCreativePrompt)
            changes: dict[str, Any] = {"positive": output.positive}
            if output.negative.strip() != current.canonical_prompt.negative.strip():
                changes["negative"] = output.negative
            changed = tuple(changes)
        else:
            changes = {"scene": output.positive}
            changed = ("scene",)
        preserved = tuple(name for name in _revision_field_names(current.media) if name not in changes)
        rationale = "; ".join([*getattr(output, "notes", ()), *getattr(output, "suggestions", ())])[:4_000]
        # 実行は内部モデル名を使い、公開提案にはcatalogのopaque IDを記録する。
        return AssistantPatch(
            base_revision_id=current.revision_id,
            base_revision_checksum=current.checksum,
            media=current.media,
            changes=changes,
            changed_fields=changed,
            preserved_fields=preserved,
            rationale=rationale,
            reference_plan=tuple(output.reference_plan),
            provider_id=getattr(capability, "public_provider_id", None) or provider_id,
            model_id=getattr(capability, "public_model_id", None) or model_id,
            prompt_job_id=getattr(prompt_job, "job_id", None),
        )


def _prompt_field_names(media: str) -> tuple[str, ...]:
    if media == "image":
        return ("positive", "negative", "subject", "composition", "lighting", "constraints")
    return ("scene", "subject_action", "timeline", "camera", "motion", "audio_dialogue", "constraints", "reference_alignment")


def _revision_field_names(media: str) -> tuple[str, ...]:
    return (*_prompt_field_names(media), "references", "settings")


class AssistantStore(Protocol):
    async def get_artifact(self, scope: ScopeContext, artifact_id: str) -> ArtifactSnapshot: ...


class InMemoryAssistantStore:
    """Concurrency-safe fake store used by contract tests and dev fixtures."""

    def __init__(self):
        self.artifacts: dict[str, ArtifactSnapshot] = {}
        self.sessions: dict[str, AssistantSession] = {}
        self.turns: dict[str, list[AssistantTurn]] = {}
        self.proposals: dict[str, AssistantProposal] = {}
        # Canvas Agent proposals use the same durable ``EditProposal`` table
        # in PostgreSQL but a dedicated in-memory projection so image/video
        # proposal code never attempts to coerce a Canvas plan into a
        # ``CreativeRevision``.
        self.canvas_proposals: dict[str, CanvasAgentProposal] = {}
        self._idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        self._apply_idempotency: dict[tuple[str, str, str], str] = {}
        self._start_over_idempotency: dict[tuple[Any, ...], str] = {}
        self._start_over_lock = asyncio.Lock()
        self.events: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    @staticmethod
    def _check_scope(scope: Any, workspace_id: str, project_id: str) -> None:
        _, workspace, project = _scope_key(scope)
        if workspace != workspace_id or project != project_id:
            raise ScopeViolation("assistant resource is outside current scope")

    @staticmethod
    def _check_principal(scope: Any, principal_id: str | None) -> None:
        if principal_id is None:
            return
        role = getattr(scope, "role", None)
        if role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            return
        if getattr(scope, "principal_id", None) != principal_id:
            raise ScopeViolation("assistant resource is outside the current principal scope")

    async def create_artifact(self, scope: ScopeContext, media: Literal["image", "video"], prompt: CreativePrompt | Mapping[str, Any], *, references: tuple[GenerationReferencePin, ...] = (), settings: Mapping[str, Any] | None = None, artifact_id: str | None = None, parent_artifact_id: str | None = None) -> ArtifactSnapshot:
        principal, workspace, project = _scope_key(scope)
        del principal
        canonical = parse_creative_prompt(media, prompt)
        revision_id = opaque_id("crv")
        artifact_id = artifact_id or opaque_id("art")
        normalized_refs = tuple(references)
        normalized_settings = _safe_json(dict(settings or {}), field="artifact.settings")
        revision = CreativeRevision(
            revision_id=revision_id,
            artifact_id=artifact_id,
            workspace_id=workspace,
            project_id=project,
            media=media,
            canonical_prompt=canonical,
            references=normalized_refs,
            settings=normalized_settings,
            revision=1,
            source="baseline",
        )
        artifact = ArtifactSnapshot(
            artifact_id=artifact_id,
            workspace_id=workspace,
            project_id=project,
            media=media,
            current_revision_id=revision.revision_id,
            current_revision_checksum=revision.checksum,
            current_revision=revision,
            revisions=(revision,),
            references=normalized_refs,
            settings=normalized_settings,
            parent_artifact_id=parent_artifact_id,
        )
        async with self._lock:
            if artifact_id in self.artifacts:
                raise IdempotencyConflict("artifact_id already exists")
            self.artifacts[artifact_id] = artifact
        return _copy(artifact)

    async def get_artifact(self, scope: ScopeContext, artifact_id: str) -> ArtifactSnapshot:
        if artifact_id.startswith("cvs_"):
            raise AssistantNotFound("assistant artifact not found")
        artifact = self.artifacts.get(artifact_id)
        if artifact is None:
            raise AssistantNotFound("assistant artifact not found")
        self._check_scope(scope, artifact.workspace_id, artifact.project_id)
        return _copy(artifact)

    async def save_artifact(self, scope: ScopeContext, artifact: ArtifactSnapshot) -> ArtifactSnapshot:
        if artifact.artifact_id.startswith("cvs_"):
            raise AssistantNotFound("assistant artifact not found")
        self._check_scope(scope, artifact.workspace_id, artifact.project_id)
        async with self._lock:
            self.artifacts[artifact.artifact_id] = _copy(artifact)
        return _copy(artifact)

    async def apply_artifact_cas(self, scope: ScopeContext, artifact_id: str, *, base_revision_id: str, base_revision_checksum: str, updated: ArtifactSnapshot) -> ArtifactSnapshot:
        """Atomically advance an in-memory current pointer."""

        if artifact_id.startswith("cvs_") or updated.artifact_id.startswith("cvs_"):
            raise AssistantNotFound("assistant artifact not found")
        self._check_scope(scope, updated.workspace_id, updated.project_id)
        async with self._lock:
            current = self.artifacts.get(artifact_id)
            if current is None:
                raise AssistantNotFound("assistant artifact not found")
            if current.current_revision_id != base_revision_id or current.current_revision_checksum != base_revision_checksum:
                raise RevisionConflict("assistant artifact current revision changed")
            self.artifacts[artifact_id] = _copy(updated)
            return _copy(updated)

    async def create_session(self, scope: ScopeContext, session: AssistantSession) -> AssistantSession:
        _, workspace, project = _scope_key(scope)
        if (session.workspace_id, session.project_id) != (workspace, project):
            raise ScopeViolation("assistant session is outside current scope")
        self._check_principal(scope, session.principal_id)
        async with self._lock:
            existing = self.sessions.get(session.session_id)
            if existing is not None:
                # Deterministic Canvas sessions intentionally reuse the
                # primary-key identity across API restarts and concurrent
                # first requests.  Return the durable winner only when its
                # immutable scope/artifact/start-revision binding matches;
                # never overwrite it with a losing body.
                immutable_existing = (
                    existing.session_id,
                    existing.workspace_id,
                    existing.project_id,
                    existing.principal_id,
                    existing.artifact_id,
                    existing.started_revision_id,
                    existing.started_revision_checksum,
                )
                immutable_incoming = (
                    session.session_id,
                    session.workspace_id,
                    session.project_id,
                    session.principal_id,
                    session.artifact_id,
                    session.started_revision_id,
                    session.started_revision_checksum,
                )
                if immutable_existing != immutable_incoming:
                    raise IdempotencyConflict("assistant session id was reused for another scope or artifact")
                self.turns.setdefault(session.session_id, [])
                return _copy(existing)
            self.sessions[session.session_id] = _copy(session)
            self.turns[session.session_id] = []
        return _copy(session)

    async def get_session(self, scope: ScopeContext, session_id: str) -> AssistantSession:
        row = self.sessions.get(session_id)
        if row is None:
            raise AssistantNotFound("assistant session not found")
        self._check_scope(scope, row.workspace_id, row.project_id)
        self._check_principal(scope, row.principal_id)
        return _copy(row)

    async def latest_session_id(self, scope: ScopeContext, artifact_id: str) -> str | None:
        principal, workspace, project = _scope_key(scope)
        rows = [row for row in self.sessions.values() if
                (row.principal_id, row.workspace_id, row.project_id, row.artifact_id) ==
                (principal, workspace, project, artifact_id)]
        latest = max((row for row in rows if row.status == "active"), key=lambda row: (row.updated_at, row.session_id), default=None)
        return latest.session_id if latest else None

    async def save_session(self, scope: ScopeContext, session: AssistantSession) -> AssistantSession:
        self._check_scope(scope, session.workspace_id, session.project_id)
        self._check_principal(scope, session.principal_id)
        async with self._lock:
            self.sessions[session.session_id] = _copy(session)
        return _copy(session)

    async def list_turns(self, scope: ScopeContext, session_id: str, *, limit: int | None = None) -> list[AssistantTurn]:
        await self.get_session(scope, session_id)
        rows = self.turns.get(session_id, [])
        if limit is not None:
            if limit < 1:
                return []
            rows = rows[-limit:]
        return [_copy(item) for item in rows]

    async def append_turn(self, scope: ScopeContext, turn: AssistantTurn) -> AssistantTurn:
        session = await self.get_session(scope, turn.session_id)
        async with self._lock:
            # The durable PostgreSQL table uses the opaque turn ID as its
            # primary key.  Mirror that fence in the fake instead of relying
            # on a process-local ``session_id -> list`` lookup: concurrent
            # retries can otherwise append duplicate transcript entries, and
            # a reused ID in another session would go unnoticed.
            existing = next(
                (
                    item
                    for rows in self.turns.values()
                    for item in rows
                    if item.turn_id == turn.turn_id
                ),
                None,
            )
            if existing is not None:
                if not _turn_identity_matches(existing, turn):
                    raise IdempotencyConflict("assistant turn id was reused with different content")
                return _copy(existing)
            self.turns.setdefault(turn.session_id, []).append(_copy(turn))
            self.sessions[turn.session_id] = session.model_copy(update={"updated_at": _now()})
        return _copy(turn)

    async def save_proposal(self, scope: ScopeContext, proposal: AssistantProposal) -> AssistantProposal:
        self._check_scope(scope, proposal.workspace_id, proposal.project_id)
        self._check_principal(scope, proposal.principal_id)
        async with self._lock:
            self.proposals[proposal.proposal_id] = _copy(proposal)
        return _copy(proposal)

    async def save_canvas_proposal(self, scope: ScopeContext, proposal: CanvasAgentProposal) -> CanvasAgentProposal:
        """Save a typed Canvas Agent proposal in the shared assistant envelope."""

        self._check_scope(scope, proposal.workspace_id, proposal.project_id)
        self._check_principal(scope, proposal.principal_id)
        # Proposal creation is the only operation allowed through this
        # generic save seam.  Apply/discard transitions are deliberately
        # owned by the reservation lifecycle methods below; accepting a
        # caller-provided ``status`` here would let a request skip the
        # durable ``applying`` reservation and receipt reconciliation.
        if proposal.status != "proposed":
            raise StaleProposal("Canvas Agent proposal status is managed by its lifecycle")
        async with self._lock:
            if proposal.idempotency_key:
                for existing in self.canvas_proposals.values():
                    if (
                        existing.workspace_id == proposal.workspace_id
                        and existing.project_id == proposal.project_id
                        and existing.session_id == proposal.session_id
                        and existing.idempotency_key == proposal.idempotency_key
                        and existing.proposal_id != proposal.proposal_id
                    ):
                        if existing.request_digest != proposal.request_digest:
                            raise IdempotencyConflict("Canvas Agent proposal idempotency key was reused with different input")
                        return _copy(existing)
            current = self.canvas_proposals.get(proposal.proposal_id)
            if current is not None:
                # Proposal IDs are deterministic per durable PromptJob.  A
                # retry may resend mutable status/apply metadata, but the
                # immutable review payload must be byte-for-byte equivalent;
                # otherwise this process would overwrite the winner and make
                # a later Apply operate on an unreviewed plan.
                immutable_fields = (
                    "proposal_id",
                    "session_id",
                    "artifact_id",
                    "workspace_id",
                    "project_id",
                    "principal_id",
                    "base_revision_id",
                    "base_revision_checksum",
                    "base_revision_number",
                    "plan",
                    "prompt_revision_id",
                    "proposal_checksum",
                    "idempotency_key",
                    "request_digest",
                    "created_at",
                )
                if any(getattr(current, field) != getattr(proposal, field) for field in immutable_fields if field != "created_at"):
                    raise IdempotencyConflict("Canvas Agent proposal payload conflicts with the durable winner")
                # Created timestamps are assigned locally and are not part of
                # proposal_checksum; preserve the first winner's timestamp.
                if current.created_at != proposal.created_at:
                    proposal = proposal.model_copy(update={"created_at": current.created_at})
                # Exact create/replay of an existing winner is read-only.  In
                # particular, never let this generic save path rewrite a
                # reservation/applied/discarded status or apply metadata;
                # those transitions are serialized by their dedicated seams.
                return _copy(current)
            self.canvas_proposals[proposal.proposal_id] = _copy(proposal)
        return _copy(proposal)

    async def get_canvas_proposal(self, scope: ScopeContext, proposal_id: str) -> CanvasAgentProposal:
        row = self.canvas_proposals.get(proposal_id)
        if row is None:
            raise AssistantNotFound("Canvas Agent proposal not found")
        self._check_scope(scope, row.workspace_id, row.project_id)
        self._check_principal(scope, row.principal_id)
        return _copy(row)

    async def get_canvas_proposal_by_plan(self, scope: ScopeContext, canvas_id: str, plan_id: str) -> CanvasAgentProposal:
        _, workspace, project = _scope_key(scope)
        for row in self.canvas_proposals.values():
            if row.workspace_id == workspace and row.project_id == project and row.artifact_id == canvas_id and row.plan_id == plan_id:
                self._check_principal(scope, row.principal_id)
                return _copy(row)
        raise AssistantNotFound("Canvas Agent proposal not found")

    async def find_canvas_proposal_by_idempotency(self, scope: ScopeContext, session_id: str, idempotency_key: str) -> CanvasAgentProposal | None:
        _, workspace, project = _scope_key(scope)
        for row in self.canvas_proposals.values():
            if row.workspace_id == workspace and row.project_id == project and row.session_id == session_id and row.idempotency_key == idempotency_key:
                self._check_principal(scope, row.principal_id)
                return _copy(row)
        return None

    async def update_canvas_proposal(self, scope: ScopeContext, proposal: CanvasAgentProposal) -> CanvasAgentProposal:
        # ``update`` remains as a compatibility read/create facade, but it is
        # intentionally not a status authority.  Existing rows are returned
        # unchanged; callers must use reserve/reconcile/release/discard.
        return await self.save_canvas_proposal(scope, proposal)

    async def reserve_canvas_proposal_apply(
        self,
        scope: ScopeContext,
        proposal_id: str,
        *,
        apply_idempotency_key: str,
    ) -> CanvasAgentProposal:
        """Reserve one Canvas Agent proposal for a two-phase Apply.

        The in-memory implementation mirrors the PostgreSQL row-lock state
        machine.  A reservation is idempotent for the same apply key, while a
        different key can never steal an in-flight or completed Apply.
        """

        if not _IDEMPOTENCY_RE.fullmatch(apply_idempotency_key):
            raise ValueError("invalid Canvas Agent apply idempotency key")
        async with self._lock:
            proposal = self.canvas_proposals.get(proposal_id)
            if proposal is None:
                raise AssistantNotFound("Canvas Agent proposal not found")
            self._check_scope(scope, proposal.workspace_id, proposal.project_id)
            self._check_principal(scope, proposal.principal_id)
            if proposal.status == "applying":
                if proposal.apply_idempotency_key != apply_idempotency_key:
                    raise StaleProposal("Canvas Agent proposal is already reserved for another Apply")
                return _copy(proposal)
            if proposal.status == "applied":
                if proposal.apply_idempotency_key == apply_idempotency_key:
                    return _copy(proposal)
                raise StaleProposal("Canvas Agent proposal has already been applied")
            if proposal.status == "discarded":
                raise StaleProposal("discarded Canvas Agent proposal cannot be applied")
            reserved = proposal.model_copy(update={
                "status": "applying",
                "apply_idempotency_key": apply_idempotency_key,
                "applied_revision_id": None,
                "applied_at": None,
            })
            # Re-run the strict model validators after model_copy (Pydantic
            # skips them for frozen models).
            reserved = CanvasAgentProposal.model_validate(reserved.model_dump(mode="json"))
            self.canvas_proposals[proposal_id] = reserved
            return _copy(reserved)

    async def reconcile_canvas_proposal_applied(
        self,
        scope: ScopeContext,
        proposal_id: str,
        *,
        apply_idempotency_key: str,
        applied_revision_id: str,
        applied_at: datetime | None = None,
    ) -> CanvasAgentProposal:
        """Reconcile a committed Canvas action receipt into ``applied``."""

        if not _IDEMPOTENCY_RE.fullmatch(apply_idempotency_key):
            raise ValueError("invalid Canvas Agent apply idempotency key")
        if not re.fullmatch(r"^cvr_[A-Za-z0-9_-]{8,160}$", applied_revision_id):
            raise ValueError("invalid applied Canvas revision id")
        timestamp = applied_at or _now()
        async with self._lock:
            proposal = self.canvas_proposals.get(proposal_id)
            if proposal is None:
                raise AssistantNotFound("Canvas Agent proposal not found")
            self._check_scope(scope, proposal.workspace_id, proposal.project_id)
            self._check_principal(scope, proposal.principal_id)
            if proposal.status == "applied":
                if proposal.apply_idempotency_key != apply_idempotency_key or proposal.applied_revision_id != applied_revision_id:
                    raise StaleProposal("Canvas Agent proposal has already been reconciled with another receipt")
                return _copy(proposal)
            if proposal.status != "applying":
                if proposal.status not in {"proposed", "discarded"} or not _canvas_apply_key_matches_proposal(proposal, apply_idempotency_key):
                    raise StaleProposal("Canvas Agent proposal must be reserved before reconciliation")
            elif proposal.apply_idempotency_key != apply_idempotency_key:
                raise StaleProposal("Canvas Agent apply reservation belongs to another request")
            applied = proposal.model_copy(update={
                "status": "applied",
                "apply_idempotency_key": apply_idempotency_key,
                "applied_revision_id": applied_revision_id,
                "applied_at": timestamp,
            })
            applied = CanvasAgentProposal.model_validate(applied.model_dump(mode="json"))
            self.canvas_proposals[proposal_id] = applied
            return _copy(applied)

    async def release_canvas_proposal_apply(
        self,
        scope: ScopeContext,
        proposal_id: str,
        *,
        apply_idempotency_key: str,
    ) -> CanvasAgentProposal:
        """Release an in-flight Apply reservation after a safe failure."""

        if not _IDEMPOTENCY_RE.fullmatch(apply_idempotency_key):
            raise ValueError("invalid Canvas Agent apply idempotency key")
        async with self._lock:
            proposal = self.canvas_proposals.get(proposal_id)
            if proposal is None:
                raise AssistantNotFound("Canvas Agent proposal not found")
            self._check_scope(scope, proposal.workspace_id, proposal.project_id)
            self._check_principal(scope, proposal.principal_id)
            if proposal.status == "applying":
                if proposal.apply_idempotency_key != apply_idempotency_key:
                    raise StaleProposal("Canvas Agent apply reservation belongs to another request")
                released = proposal.model_copy(update={
                    "status": "proposed",
                    "apply_idempotency_key": None,
                    "applied_revision_id": None,
                    "applied_at": None,
                })
                released = CanvasAgentProposal.model_validate(released.model_dump(mode="json"))
                self.canvas_proposals[proposal_id] = released
                return _copy(released)
            if proposal.status == "proposed":
                # A duplicate release after a transaction rollback is a
                # harmless idempotent no-op.  Any stale metadata is cleared so
                # a subsequent reservation cannot be mistaken for the old
                # attempt.
                if proposal.apply_idempotency_key is not None and proposal.apply_idempotency_key != apply_idempotency_key:
                    raise StaleProposal("Canvas Agent proposal is reserved for another Apply")
                if proposal.apply_idempotency_key is not None:
                    released = proposal.model_copy(update={"apply_idempotency_key": None, "applied_revision_id": None, "applied_at": None})
                    released = CanvasAgentProposal.model_validate(released.model_dump(mode="json"))
                    self.canvas_proposals[proposal_id] = released
                    return _copy(released)
                return _copy(proposal)
            if proposal.status == "applied":
                if proposal.apply_idempotency_key == apply_idempotency_key:
                    return _copy(proposal)
                raise StaleProposal("Canvas Agent proposal has already been applied")
            raise StaleProposal("discarded Canvas Agent proposal cannot be released")

    async def discard_canvas_proposal(self, scope: ScopeContext, proposal_id: str) -> CanvasAgentProposal:
        """Discard a still-proposed Canvas Agent plan, exactly once."""

        async with self._lock:
            proposal = self.canvas_proposals.get(proposal_id)
            if proposal is None:
                raise AssistantNotFound("Canvas Agent proposal not found")
            self._check_scope(scope, proposal.workspace_id, proposal.project_id)
            self._check_principal(scope, proposal.principal_id)
            if proposal.status == "discarded":
                return _copy(proposal)
            if proposal.status == "applied":
                raise StaleProposal("Canvas Agent proposal has already been applied and cannot be discarded")
            if proposal.status == "applying":
                raise StaleProposal("Canvas Agent proposal is currently applying")
            discarded = proposal.model_copy(update={
                "status": "discarded",
                "apply_idempotency_key": None,
                "applied_revision_id": None,
                "applied_at": None,
            })
            discarded = CanvasAgentProposal.model_validate(discarded.model_dump(mode="json"))
            self.canvas_proposals[proposal_id] = discarded
            return _copy(discarded)

    async def get_proposal(self, scope: ScopeContext, proposal_id: str) -> AssistantProposal:
        row = self.proposals.get(proposal_id)
        if row is None:
            raise AssistantNotFound("assistant proposal not found")
        self._check_scope(scope, row.workspace_id, row.project_id)
        self._check_principal(scope, row.principal_id)
        return _copy(row)

    async def list_proposals(self, scope: ScopeContext, *, session_id: str | None = None, artifact_id: str | None = None) -> list[AssistantProposal]:
        _, workspace, project = _scope_key(scope)
        rows = [row for row in self.proposals.values() if row.workspace_id == workspace and row.project_id == project and (getattr(scope, "role", None) in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} or row.principal_id in {None, getattr(scope, "principal_id", None)})]
        if session_id is not None:
            rows = [row for row in rows if row.session_id == session_id]
        if artifact_id is not None:
            rows = [row for row in rows if row.artifact_id == artifact_id]
        return [_copy(row) for row in sorted(rows, key=lambda item: (item.created_at, item.proposal_id))]

    async def find_proposal_by_idempotency(self, scope: ScopeContext, session_id: str, idempotency_key: str) -> AssistantProposal | None:
        _, workspace, project = _scope_key(scope)
        for row in self.proposals.values():
            if row.workspace_id == workspace and row.project_id == project and row.session_id == session_id and row.idempotency_key == idempotency_key:
                self._check_principal(scope, row.principal_id)
                return _copy(row)
        return None

    async def update_proposal(self, scope: ScopeContext, proposal: AssistantProposal) -> AssistantProposal:
        self._check_scope(scope, proposal.workspace_id, proposal.project_id)
        self._check_principal(scope, proposal.principal_id)
        async with self._lock:
            current = self.proposals.get(proposal.proposal_id)
            if current is None:
                raise AssistantNotFound("assistant proposal not found")
            if current.status == "applied" and proposal.status != "applied":
                raise StaleProposal("applied proposal cannot transition backward")
            if current.status == "discarded" and proposal.status == "applied":
                raise StaleProposal("discarded proposal cannot be applied")
            self.proposals[proposal.proposal_id] = _copy(proposal)
        return _copy(proposal)

    async def record_event(self, scope: ScopeContext, event_type: str, payload: Mapping[str, Any]) -> None:
        _, workspace, project = _scope_key(scope)
        self.events.append({"event_id": opaque_id("aev"), "workspace_id": workspace, "project_id": project, "event_type": event_type, "payload": _safe_json(dict(payload), field="event.payload"), "created_at": _now()})


class PostgresAssistantStore(InMemoryAssistantStore):
    """Durable PostgreSQL adapter with the same service contract as the fake."""

    def __init__(self, session_factory: Any):
        super().__init__()
        self.session_factory = session_factory

    @staticmethod
    def _is_canvas_agent_proposal_row(row: Any) -> bool:
        """Identify typed Canvas Agent rows before generic DTO/ACL handling."""

        payload = getattr(row, "proposed_json", None)
        return isinstance(payload, Mapping) and payload.get("kind") == "canvas_agent_plan"

    async def _commit(self, callback: Callable[[Any], Awaitable[Any]]) -> Any:
        async with self.session_factory() as session:
            try:
                result = await callback(session)
                await session.commit()
                return result
            except Exception:
                await session.rollback()
                raise

    async def create_artifact(self, scope: ScopeContext, *args: Any, **kwargs: Any) -> ArtifactSnapshot:
        raise AssistantEditingError(
            "PostgreSQL assistant artifacts are owned by PromptDraft/VideoPlan/H3 stores"
        )

    async def get_artifact(self, scope: ScopeContext, artifact_id: str) -> ArtifactSnapshot:
        return await super().get_artifact(scope, artifact_id)

    async def save_artifact(self, scope: ScopeContext, artifact: ArtifactSnapshot) -> ArtifactSnapshot:
        raise AssistantEditingError(
            "PostgreSQL assistant artifacts must be updated by their canonical store"
        )

    async def _persist_session(self, session_value: AssistantSession) -> None:
        from .models import AssistantSessionRecord

        async def write(session):
            row = await session.get(AssistantSessionRecord, session_value.session_id)
            if row is None:
                row = AssistantSessionRecord(
                    id=session_value.session_id,
                    workspace_id=session_value.workspace_id,
                    project_id=session_value.project_id,
                    principal_id=session_value.principal_id,
                    artifact_id=session_value.artifact_id,
                    started_revision_id=session_value.started_revision_id,
                    started_revision_checksum=session_value.started_revision_checksum,
                    summary=session_value.summary,
                    summary_revision=session_value.summary_revision,
                    context_compaction_json=session_value.context_compaction,
                    status=session_value.status,
                )
                session.add(row)
            else:
                if (
                    row.workspace_id != session_value.workspace_id
                    or row.project_id != session_value.project_id
                    or row.principal_id != session_value.principal_id
                    or row.artifact_id != session_value.artifact_id
                    or row.started_revision_id != session_value.started_revision_id
                    or row.started_revision_checksum != session_value.started_revision_checksum
                ):
                    raise IdempotencyConflict("assistant session id already belongs to another scope or artifact")
                row.summary = session_value.summary
                row.summary_revision = session_value.summary_revision
                row.context_compaction_json = session_value.context_compaction
                row.status = session_value.status
            row.updated_at = session_value.updated_at
            await session.flush()

        await self._commit(write)

    async def create_session(self, scope: ScopeContext, session: AssistantSession) -> AssistantSession:
        # Idempotent replay after a process restart must return the durable
        # winner rather than replacing its summary/context with a fresh
        # in-memory object.
        from sqlalchemy import select
        from .models import AssistantSessionRecord
        try:
            async with self.session_factory() as db:
                existing = await db.scalar(select(AssistantSessionRecord).where(AssistantSessionRecord.id == session.session_id))
            if existing is not None:
                if (
                    existing.workspace_id != session.workspace_id
                    or existing.project_id != session.project_id
                    or existing.principal_id != session.principal_id
                    or existing.artifact_id != session.artifact_id
                    or existing.started_revision_id != session.started_revision_id
                    or existing.started_revision_checksum != session.started_revision_checksum
                ):
                    raise IdempotencyConflict("assistant session id already belongs to another scope or artifact")
                self._check_principal(scope, existing.principal_id)
                return await self.get_session(scope, session.session_id)
        except ScopeViolation:
            raise
        except IdempotencyConflict:
            raise
        except Exception:
            raise
        result = await super().create_session(scope, session)
        try:
            await self._persist_session(result)
        except Exception as exc:
            from sqlalchemy.exc import IntegrityError
            if not isinstance(exc, IntegrityError):
                self.sessions.pop(result.session_id, None)
                self.turns.pop(result.session_id, None)
                raise
            # Another API process won the same explicit session ID. Hydrate
            # and return it only when the immutable binding matches.
            try:
                winner = await self.get_session(scope, session.session_id)
            except Exception:
                self.sessions.pop(result.session_id, None)
                self.turns.pop(result.session_id, None)
                raise
            if winner.artifact_id != session.artifact_id or winner.started_revision_id != session.started_revision_id or winner.started_revision_checksum != session.started_revision_checksum:
                self.sessions.pop(result.session_id, None)
                self.turns.pop(result.session_id, None)
                raise IdempotencyConflict("assistant session id was reused for another artifact") from exc
            return winner
        return result

    async def save_session(self, scope: ScopeContext, session: AssistantSession) -> AssistantSession:
        self._check_scope(scope, session.workspace_id, session.project_id)
        self._check_principal(scope, session.principal_id)
        await self._persist_session(session)
        async with self._lock:
            self.sessions[session.session_id] = _copy(session)
            self.turns.setdefault(session.session_id, [])
        return _copy(session)

    async def get_session(self, scope: ScopeContext, session_id: str) -> AssistantSession:
        from sqlalchemy import select
        from .models import AssistantSessionRecord

        _, workspace, project = _scope_key(scope)
        try:
            async with self.session_factory() as db:
                row = await db.scalar(select(AssistantSessionRecord).where(AssistantSessionRecord.id == session_id, AssistantSessionRecord.workspace_id == workspace, AssistantSessionRecord.project_id == project))
            if row is not None:
                self._check_principal(scope, row.principal_id)
                value = AssistantSession(session_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, principal_id=row.principal_id, artifact_id=row.artifact_id, started_revision_id=row.started_revision_id, started_revision_checksum=row.started_revision_checksum, summary=row.summary, summary_revision=row.summary_revision, context_compaction=row.context_compaction_json or {}, status=row.status, created_at=row.created_at, updated_at=getattr(row, "updated_at", row.created_at))
                self.sessions[value.session_id] = value
                self.turns.setdefault(value.session_id, [])
                return _copy(value)
        except ScopeViolation:
            raise
        except Exception:
            raise
        raise AssistantNotFound("assistant session not found")

    async def latest_session_id(self, scope: ScopeContext, artifact_id: str) -> str | None:
        from sqlalchemy import select
        from .models import AssistantSessionRecord

        principal, workspace, project = _scope_key(scope)
        async with self.session_factory() as db:
            return await db.scalar(select(AssistantSessionRecord.id).where(
                AssistantSessionRecord.principal_id == principal,
                AssistantSessionRecord.workspace_id == workspace,
                AssistantSessionRecord.project_id == project,
                AssistantSessionRecord.artifact_id == artifact_id,
                AssistantSessionRecord.status == "active",
            ).order_by(AssistantSessionRecord.updated_at.desc(), AssistantSessionRecord.id.desc()).limit(1))

    async def append_turn(self, scope: ScopeContext, turn: AssistantTurn) -> AssistantTurn:
        """Append one transcript turn behind the durable turn-ID fence.

        ``assistant_turns.id`` is the only idempotency index for turns.  The
        first read handles ordinary replay; the insert/flush handles two
        processes racing before either can observe the row.  A losing
        ``IntegrityError`` is rolled back and the committed primary-key
        winner is read from a fresh transaction before its payload is
        compared.  Process-local projections are updated *only after* that
        durable decision.
        """

        session_value = await self.get_session(scope, turn.session_id)
        from sqlalchemy import select
        from sqlalchemy.exc import IntegrityError

        from .models import AssistantSessionRecord, AssistantTurnRecord

        workspace_id, project_id = _scope_key(scope)[1:]

        def row_to_turn(row: Any) -> AssistantTurn:
            return AssistantTurn(
                turn_id=row.id,
                session_id=row.session_id,
                role=row.role,
                content=row.content,
                changed_fields=tuple(row.changed_fields_json or ()),
                preserved_fields=tuple(row.preserved_fields_json or ()),
                token_count=row.token_count,
                created_at=getattr(row, "created_at", None) or _now(),
            )

        def row_in_scope(row: Any) -> bool:
            return (
                getattr(row, "workspace_id", None) == workspace_id
                and getattr(row, "project_id", None) == project_id
            )

        async def read_pk_winner() -> AssistantTurn | None:
            """Read the committed primary-key winner in a fresh session."""

            async with self.session_factory() as winner_db:
                winner_row = await winner_db.scalar(
                    select(AssistantTurnRecord).where(
                        AssistantTurnRecord.id == turn.turn_id,
                    )
                )
            if winner_row is None:
                return None
            # Do not disclose another tenant's transcript when a globally
            # unique opaque ID is accidentally reused across scopes.
            if not row_in_scope(winner_row):
                raise IdempotencyConflict("assistant turn id was reused outside the current scope")
            winner = row_to_turn(winner_row)
            if not _turn_identity_matches(winner, turn):
                raise IdempotencyConflict("assistant turn id was reused with different content")
            return winner

        winner: AssistantTurn | None = None
        inserted = False
        db: Any | None = None
        try:
            async with self.session_factory() as db:
                existing = await db.scalar(
                    select(AssistantTurnRecord).where(
                        AssistantTurnRecord.id == turn.turn_id,
                    )
                )
                if existing is not None:
                    if not row_in_scope(existing):
                        await db.rollback()
                        raise IdempotencyConflict("assistant turn id was reused outside the current scope")
                    winner = row_to_turn(existing)
                    if not _turn_identity_matches(winner, turn):
                        await db.rollback()
                        raise IdempotencyConflict("assistant turn id was reused with different content")
                    # No mutation is needed for an exact replay.  Explicitly
                    # roll back the read transaction so a fake session can
                    # assert that no projection is published before commit.
                    await db.rollback()
                else:
                    db.add(
                        AssistantTurnRecord(
                            id=turn.turn_id,
                            workspace_id=workspace_id,
                            project_id=project_id,
                            session_id=turn.session_id,
                            role=turn.role,
                            content=turn.content,
                            changed_fields_json=list(turn.changed_fields),
                            preserved_fields_json=list(turn.preserved_fields),
                            token_count=turn.token_count,
                        )
                    )
                    session_row = await db.scalar(
                        select(AssistantSessionRecord)
                        .where(
                            AssistantSessionRecord.id == turn.session_id,
                            AssistantSessionRecord.workspace_id == workspace_id,
                            AssistantSessionRecord.project_id == project_id,
                        )
                        .with_for_update()
                    )
                    if session_row is None:
                        raise AssistantNotFound("assistant session not found")
                    session_row.updated_at = _now()
                    # Flush first so a concurrent same-ID insert raises here;
                    # commit is the durable boundary for the new turn.
                    await db.flush()
                    await db.commit()
                    inserted = True
        except IntegrityError:
            # Roll back explicitly before resolving the committed winner.  The
            # async-session context manager also closes the transaction, but
            # an explicit rollback is required for lightweight test doubles
            # and makes the race ordering unambiguous.
            if db is not None:
                await db.rollback()
            # The losing transaction is deliberately not projected into
            # ``self.turns``.  Read the committed PK winner and compare every
            # immutable field.
            winner = await read_pk_winner()
            if winner is None:
                raise

        if inserted:
            # Rehydrate only after the writing session has been closed.  This
            # avoids holding a pooled connection while opening the fresh
            # winner-read transaction below.
            winner = await read_pk_winner()
            if winner is None:  # pragma: no cover - committed row cannot disappear
                raise AssistantEditingError("assistant turn commit could not be rehydrated")

        if winner is None:  # pragma: no cover - defensive invariant
            raise AssistantEditingError("assistant turn persistence produced no winner")
        async with self._lock:
            rows = self.turns.setdefault(winner.session_id, [])
            if not any(item.turn_id == winner.turn_id for item in rows):
                rows.append(_copy(winner))
            # Keep a durable replay's original timestamp/payload; only the
            # session's updated projection is advanced after commit.
            self.sessions[winner.session_id] = session_value.model_copy(update={"updated_at": _now()})
        return _copy(winner)

    async def list_turns(self, scope: ScopeContext, session_id: str, *, limit: int | None = None) -> list[AssistantTurn]:
        from sqlalchemy import select

        from .models import AssistantTurnRecord

        _, workspace, project = _scope_key(scope)
        await self.get_session(scope, session_id)
        try:
            async with self.session_factory() as db:
                query = select(AssistantTurnRecord).where(AssistantTurnRecord.session_id == session_id, AssistantTurnRecord.workspace_id == workspace, AssistantTurnRecord.project_id == project).order_by(AssistantTurnRecord.created_at.desc(), AssistantTurnRecord.id.desc())
                if limit is not None:
                    if limit < 1:
                        return []
                    query = query.limit(limit)
                db_rows = list((await db.scalars(query)).all())
                db_rows.reverse()
            values = [AssistantTurn(turn_id=row.id, session_id=row.session_id, role=row.role, content=row.content, changed_fields=tuple(row.changed_fields_json or ()), preserved_fields=tuple(row.preserved_fields_json or ()), token_count=row.token_count, created_at=row.created_at) for row in db_rows]
            self.turns[session_id] = values
            return [_copy(value) for value in values]
        except ScopeViolation:
            raise
        except Exception:
            raise

    async def save_proposal(self, scope: ScopeContext, proposal: AssistantProposal) -> AssistantProposal:
        self._check_scope(scope, proposal.workspace_id, proposal.project_id)
        self._check_principal(scope, proposal.principal_id)
        from .models import EditProposalRecord

        async def write(session):
            from sqlalchemy import select
            if proposal.idempotency_key:
                winner = await session.scalar(
                    select(EditProposalRecord).where(
                        EditProposalRecord.principal_id == _scope_key(scope)[0],
                        EditProposalRecord.workspace_id == proposal.workspace_id,
                        EditProposalRecord.project_id == proposal.project_id,
                        EditProposalRecord.session_id == proposal.session_id,
                        EditProposalRecord.idempotency_key == proposal.idempotency_key,
                        EditProposalRecord.id != proposal.proposal_id,
                    ).with_for_update()
                )
                if winner is not None:
                    if winner.request_digest != proposal.request_digest:
                        raise IdempotencyConflict("assistant proposal idempotency key was reused with different input")
                    raise IdempotencyConflict("assistant proposal idempotency winner already exists")
            row = await session.scalar(
                select(EditProposalRecord)
                .where(EditProposalRecord.id == proposal.proposal_id)
                .with_for_update()
            )
            payload = proposal.model_dump(mode="json")
            if row is None:
                session.add(EditProposalRecord(id=proposal.proposal_id, workspace_id=proposal.workspace_id, project_id=proposal.project_id, principal_id=_scope_key(scope)[0], session_id=proposal.session_id, artifact_id=proposal.artifact_id, base_revision_id=proposal.base_revision_id, base_checksum=proposal.base_revision_checksum, base_revision_number=proposal.base_revision_number, proposed_json=payload["proposed_revision"], patch_json=payload["patch"], proposal_checksum=proposal.proposal_checksum, idempotency_key=proposal.idempotency_key, request_digest=proposal.request_digest, apply_idempotency_key=proposal.apply_idempotency_key, status=proposal.status, applied_revision_id=proposal.applied_revision_id, applied_at=proposal.applied_at))
            else:
                if row.status == "applied" and proposal.status == "applied":
                    if row.applied_revision_id != proposal.applied_revision_id or row.apply_idempotency_key != proposal.apply_idempotency_key:
                        raise StaleProposal("proposal has already been applied with another idempotency key")
                if row.status == "applied" and proposal.status == "discarded":
                    raise StaleProposal("applied proposal cannot be discarded")
                if row.status == "discarded" and proposal.status == "applied":
                    raise StaleProposal("discarded proposal cannot be applied")
                row.status = proposal.status
                row.applied_revision_id = proposal.applied_revision_id
                row.applied_at = proposal.applied_at
                row.apply_idempotency_key = proposal.apply_idempotency_key
            await session.flush()

        await self._commit(write)
        async with self._lock:
            self.proposals[proposal.proposal_id] = _copy(proposal)
            if proposal.idempotency_key and proposal.request_digest:
                self._idempotency[(_scope_key(scope)[0], proposal.session_id, proposal.idempotency_key, proposal.base_revision_checksum)] = (proposal.proposal_id, proposal.request_digest)
            if proposal.status == "applied" and proposal.apply_idempotency_key:
                self._apply_idempotency[(_scope_key(scope)[0], proposal.proposal_id, proposal.apply_idempotency_key)] = proposal.applied_revision_id or proposal.proposed_revision.revision_id
        return _copy(proposal)

    async def update_proposal(self, scope: ScopeContext, proposal: AssistantProposal) -> AssistantProposal:
        # Keep the public transition API durable.  PostgreSQL takes the row
        # lock in ``save_proposal`` before checking applied/discarded status.
        await self.get_proposal(scope, proposal.proposal_id)
        return await self.save_proposal(scope, proposal)

    @staticmethod
    def _canvas_proposal_from_row(row: Any) -> CanvasAgentProposal:
        """Decode one shared EditProposal row as a Canvas Agent proposal."""

        proposed = getattr(row, "proposed_json", None) or {}
        if isinstance(proposed, str):
            try:
                proposed = json.loads(proposed)
            except (TypeError, ValueError):
                proposed = {}
        if not isinstance(proposed, Mapping) or proposed.get("kind") != "canvas_agent_plan":
            raise AssistantNotFound("Canvas Agent proposal not found")
        plan = proposed.get("plan")
        if not isinstance(plan, Mapping):
            raise AssistantNotFound("Canvas Agent proposal plan is missing")
        patch = getattr(row, "patch_json", None) or {}
        if isinstance(patch, str):
            try:
                patch = json.loads(patch)
            except (TypeError, ValueError):
                patch = {}
        return CanvasAgentProposal.model_validate({
            "proposal_id": row.id,
            "session_id": row.session_id,
            "artifact_id": row.artifact_id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "principal_id": row.principal_id,
            "base_revision_id": row.base_revision_id,
            "base_revision_checksum": row.base_checksum,
            "base_revision_number": row.base_revision_number,
            "plan": dict(plan),
            "prompt_revision_id": proposed.get("prompt_revision_id") or patch.get("prompt_revision_id"),
            "status": row.status,
            "proposal_checksum": row.proposal_checksum,
            "idempotency_key": row.idempotency_key,
            "request_digest": row.request_digest,
            "apply_idempotency_key": row.apply_idempotency_key,
            "created_at": getattr(row, "created_at", None) or _now(),
            "applied_revision_id": row.applied_revision_id,
            "applied_at": row.applied_at,
        })

    async def save_canvas_proposal(self, scope: ScopeContext, proposal: CanvasAgentProposal) -> CanvasAgentProposal:
        """Persist a Canvas Agent proposal in ``assistant_edit_proposals``."""

        self._check_scope(scope, proposal.workspace_id, proposal.project_id)
        self._check_principal(scope, proposal.principal_id)
        # Creation/replay only.  The mutable status column is intentionally
        # controlled by reserve/reconcile/release/discard below, each of
        # which takes a row lock.  A generic save must never skip the
        # ``applying`` reservation state.
        if proposal.status != "proposed":
            raise StaleProposal("Canvas Agent proposal status is managed by its lifecycle")
        from .models import EditProposalRecord
        from sqlalchemy import select

        async def write(session):
            if proposal.idempotency_key:
                winner = await session.scalar(
                    select(EditProposalRecord).where(
                        EditProposalRecord.principal_id == _scope_key(scope)[0],
                        EditProposalRecord.workspace_id == proposal.workspace_id,
                        EditProposalRecord.project_id == proposal.project_id,
                        EditProposalRecord.session_id == proposal.session_id,
                        EditProposalRecord.idempotency_key == proposal.idempotency_key,
                        EditProposalRecord.id != proposal.proposal_id,
                    ).with_for_update()
                )
                if winner is not None:
                    if winner.request_digest != proposal.request_digest:
                        raise IdempotencyConflict("Canvas Agent proposal idempotency key was reused with different input")
                    return self._canvas_proposal_from_row(winner)
            row = await session.scalar(select(EditProposalRecord).where(EditProposalRecord.id == proposal.proposal_id).with_for_update())
            payload = proposal.model_dump(mode="json")
            proposed_json = {
                "kind": "canvas_agent_plan",
                "plan": payload["plan"],
                "prompt_revision_id": proposal.prompt_revision_id,
            }
            patch_json = {
                "kind": "canvas_agent_plan",
                "plan_id": proposal.plan_id,
                "base_revision_id": proposal.base_revision_id,
                "base_revision_checksum": proposal.base_revision_checksum,
                "base_canvas_revision_id": proposal.base_revision_id,
                "base_canvas_checksum": proposal.base_revision_checksum,
                "prompt_revision_id": proposal.prompt_revision_id,
            }
            if row is None:
                session.add(EditProposalRecord(
                    id=proposal.proposal_id,
                    workspace_id=proposal.workspace_id,
                    project_id=proposal.project_id,
                    principal_id=_scope_key(scope)[0],
                    session_id=proposal.session_id,
                    artifact_id=proposal.artifact_id,
                    base_revision_id=proposal.base_revision_id,
                    base_checksum=proposal.base_revision_checksum,
                    base_revision_number=proposal.base_revision_number,
                    proposed_json=proposed_json,
                    patch_json=patch_json,
                    proposal_checksum=proposal.proposal_checksum,
                    idempotency_key=proposal.idempotency_key,
                    request_digest=proposal.request_digest,
                    apply_idempotency_key=proposal.apply_idempotency_key,
                    status=proposal.status,
                    applied_revision_id=proposal.applied_revision_id,
                    applied_at=proposal.applied_at,
                ))
                # The row is not queryable through the ORM until flushed;
                # return the validated request projection after the commit.
                result = proposal
            else:
                existing = self._canvas_proposal_from_row(row)
                if existing.proposal_checksum != proposal.proposal_checksum:
                    raise IdempotencyConflict("Canvas Agent proposal payload changed")
                # Existing rows are immutable through this facade.  In
                # particular, do not overwrite status/apply metadata from a
                # losing request after another process has reserved or
                # reconciled the proposal.
                result = existing
            await session.flush()
            return result

        try:
            durable = await self._commit(write)
        except Exception as exc:
            # Two API workers can both pass the read-before-insert check.  The
            # shared proposal unique key is the cross-process winner gate;
            # hydrate that winner instead of leaking the losing APS object.
            from sqlalchemy.exc import IntegrityError
            if not isinstance(exc, IntegrityError) or not proposal.idempotency_key:
                raise
            winner = await self.find_canvas_proposal_by_idempotency(
                scope,
                proposal.session_id,
                proposal.idempotency_key,
            )
            if winner is None:
                raise
            if winner.request_digest != proposal.request_digest:
                raise IdempotencyConflict("Canvas Agent proposal idempotency key was reused with different input")
            return winner
        # ``write`` returns the durable winner (rather than the caller's
        # mutable candidate) for both a create and an exact replay.  Keep the
        # process projection in sync only after the transaction commits.
        if not isinstance(durable, CanvasAgentProposal):
            durable = proposal
        async with self._lock:
            self.canvas_proposals[durable.proposal_id] = _copy(durable)
        return _copy(durable)

    async def get_canvas_proposal(self, scope: ScopeContext, proposal_id: str) -> CanvasAgentProposal:
        from sqlalchemy import select
        from .models import EditProposalRecord

        _, workspace, project = _scope_key(scope)
        async with self.session_factory() as db:
            row = await db.scalar(select(EditProposalRecord).where(
                EditProposalRecord.id == proposal_id,
                EditProposalRecord.workspace_id == workspace,
                EditProposalRecord.project_id == project,
            ))
        if row is None:
            raise AssistantNotFound("Canvas Agent proposal not found")
        self._check_principal(scope, row.principal_id)
        value = self._canvas_proposal_from_row(row)
        self.canvas_proposals[value.proposal_id] = value
        return _copy(value)

    async def get_canvas_proposal_by_plan(self, scope: ScopeContext, canvas_id: str, plan_id: str) -> CanvasAgentProposal:
        from sqlalchemy import select
        from .models import EditProposalRecord

        _, workspace, project = _scope_key(scope)
        conditions = [
            EditProposalRecord.workspace_id == workspace,
            EditProposalRecord.project_id == project,
            EditProposalRecord.artifact_id == canvas_id,
        ]
        if getattr(scope, "role", None) not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            conditions.append(EditProposalRecord.principal_id == _scope_key(scope)[0])
        async with self.session_factory() as db:
            rows = (await db.scalars(select(EditProposalRecord).where(*conditions).order_by(EditProposalRecord.created_at, EditProposalRecord.id))).all()
        for row in rows:
            try:
                value = self._canvas_proposal_from_row(row)
            except AssistantNotFound:
                continue
            if value.plan_id == plan_id:
                self._check_principal(scope, value.principal_id)
                self.canvas_proposals[value.proposal_id] = value
                return _copy(value)
        raise AssistantNotFound("Canvas Agent proposal not found")

    async def find_canvas_proposal_by_idempotency(self, scope: ScopeContext, session_id: str, idempotency_key: str) -> CanvasAgentProposal | None:
        from sqlalchemy import select
        from .models import EditProposalRecord

        _, workspace, project = _scope_key(scope)
        async with self.session_factory() as db:
            rows = (await db.scalars(select(EditProposalRecord).where(
                EditProposalRecord.workspace_id == workspace,
                EditProposalRecord.project_id == project,
                EditProposalRecord.session_id == session_id,
                EditProposalRecord.idempotency_key == idempotency_key,
                EditProposalRecord.principal_id == _scope_key(scope)[0],
            ))).all()
        for row in rows:
            try:
                value = self._canvas_proposal_from_row(row)
            except AssistantNotFound:
                continue
            self.canvas_proposals[value.proposal_id] = value
            return _copy(value)
        return None

    async def update_canvas_proposal(self, scope: ScopeContext, proposal: CanvasAgentProposal) -> CanvasAgentProposal:
        # Compatibility facade only; status transitions are serialized by the
        # dedicated lifecycle methods and cannot be smuggled through update.
        await self.get_canvas_proposal(scope, proposal.proposal_id)
        return await self.save_canvas_proposal(scope, proposal)

    async def _lock_canvas_proposal_row(self, session: Any, scope: ScopeContext, proposal_id: str) -> Any:
        """Fetch one Canvas Agent proposal under a PostgreSQL row lock."""

        from sqlalchemy import select
        from .models import EditProposalRecord

        _, workspace, project = _scope_key(scope)
        row = await session.scalar(
            select(EditProposalRecord)
            .where(
                EditProposalRecord.id == proposal_id,
                EditProposalRecord.workspace_id == workspace,
                EditProposalRecord.project_id == project,
            )
            .with_for_update()
        )
        if row is None:
            raise AssistantNotFound("Canvas Agent proposal not found")
        self._check_principal(scope, row.principal_id)
        # Do not let an ordinary assistant proposal row enter the Canvas
        # Agent lifecycle merely because an attacker knows its opaque ID.
        self._canvas_proposal_from_row(row)
        return row

    async def reserve_canvas_proposal_apply(
        self,
        scope: ScopeContext,
        proposal_id: str,
        *,
        apply_idempotency_key: str,
    ) -> CanvasAgentProposal:
        """Atomically reserve a Canvas Agent proposal for Apply."""

        if not _IDEMPOTENCY_RE.fullmatch(apply_idempotency_key):
            raise ValueError("invalid Canvas Agent apply idempotency key")
        value: CanvasAgentProposal
        async with self.session_factory() as session:
            try:
                row = await self._lock_canvas_proposal_row(session, scope, proposal_id)
                current = self._canvas_proposal_from_row(row)
                if current.status == "applying":
                    if current.apply_idempotency_key != apply_idempotency_key:
                        raise StaleProposal("Canvas Agent proposal is already reserved for another Apply")
                    value = current
                elif current.status == "applied":
                    if current.apply_idempotency_key == apply_idempotency_key:
                        value = current
                    else:
                        raise StaleProposal("Canvas Agent proposal has already been applied")
                elif current.status == "discarded":
                    raise StaleProposal("discarded Canvas Agent proposal cannot be applied")
                else:
                    row.status = "applying"
                    row.apply_idempotency_key = apply_idempotency_key
                    row.applied_revision_id = None
                    row.applied_at = None
                    await session.flush()
                    value = self._canvas_proposal_from_row(row)
                await session.commit()
            except BaseException:
                # Keep the original lifecycle exception (e.g. reservation
                # key conflict) while reliably rolling back the PG
                # transaction.  PostgresAssistantStore has no ``_rollback``
                # helper; calling the session directly also works with the
                # lightweight async-session fakes used by contract tests.
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await rollback()
                raise
        async with self._lock:
            self.canvas_proposals[value.proposal_id] = _copy(value)
        return _copy(value)

    async def reconcile_canvas_proposal_applied(
        self,
        scope: ScopeContext,
        proposal_id: str,
        *,
        apply_idempotency_key: str,
        applied_revision_id: str,
        applied_at: datetime | None = None,
    ) -> CanvasAgentProposal:
        """Reconcile one committed Canvas action into ``applied`` state."""

        if not _IDEMPOTENCY_RE.fullmatch(apply_idempotency_key):
            raise ValueError("invalid Canvas Agent apply idempotency key")
        if not re.fullmatch(r"^cvr_[A-Za-z0-9_-]{8,160}$", applied_revision_id):
            raise ValueError("invalid applied Canvas revision id")
        timestamp = applied_at or _now()
        value: CanvasAgentProposal
        async with self.session_factory() as session:
            try:
                row = await self._lock_canvas_proposal_row(session, scope, proposal_id)
                current = self._canvas_proposal_from_row(row)
                if current.status == "applied":
                    if current.apply_idempotency_key != apply_idempotency_key or current.applied_revision_id != applied_revision_id:
                        raise StaleProposal("Canvas Agent proposal has already been reconciled with another receipt")
                    value = current
                elif current.status != "applying":
                    if current.status not in {"proposed", "discarded"} or not _canvas_apply_key_matches_proposal(current, apply_idempotency_key):
                        raise StaleProposal("Canvas Agent proposal must be reserved before reconciliation")
                    # A legacy action may have committed before reservation
                    # (or before the proposal was discarded).  The verified
                    # receipt caller is allowed to repair either projection
                    # to applied; retain the receipt key/revision as outcome.
                    row.status = "applied"
                    row.applied_revision_id = applied_revision_id
                    row.applied_at = timestamp
                    row.apply_idempotency_key = apply_idempotency_key
                    await session.flush()
                    value = self._canvas_proposal_from_row(row)
                elif current.apply_idempotency_key != apply_idempotency_key:
                    raise StaleProposal("Canvas Agent apply reservation belongs to another request")
                else:
                    row.status = "applied"
                    row.applied_revision_id = applied_revision_id
                    row.applied_at = timestamp
                    # Keep the reservation key as the durable replay token.
                    row.apply_idempotency_key = apply_idempotency_key
                    await session.flush()
                    value = self._canvas_proposal_from_row(row)
                await session.commit()
            except BaseException:
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await rollback()
                raise
        async with self._lock:
            self.canvas_proposals[value.proposal_id] = _copy(value)
        return _copy(value)

    async def release_canvas_proposal_apply(
        self,
        scope: ScopeContext,
        proposal_id: str,
        *,
        apply_idempotency_key: str,
    ) -> CanvasAgentProposal:
        """Release an in-flight Apply reservation without changing the plan."""

        if not _IDEMPOTENCY_RE.fullmatch(apply_idempotency_key):
            raise ValueError("invalid Canvas Agent apply idempotency key")
        value: CanvasAgentProposal
        async with self.session_factory() as session:
            try:
                row = await self._lock_canvas_proposal_row(session, scope, proposal_id)
                current = self._canvas_proposal_from_row(row)
                if current.status == "applying":
                    if current.apply_idempotency_key != apply_idempotency_key:
                        raise StaleProposal("Canvas Agent apply reservation belongs to another request")
                    row.status = "proposed"
                    row.apply_idempotency_key = None
                    row.applied_revision_id = None
                    row.applied_at = None
                    await session.flush()
                    value = self._canvas_proposal_from_row(row)
                elif current.status == "proposed":
                    if current.apply_idempotency_key not in {None, apply_idempotency_key}:
                        raise StaleProposal("Canvas Agent proposal is reserved for another Apply")
                    if current.apply_idempotency_key is not None:
                        row.apply_idempotency_key = None
                        row.applied_revision_id = None
                        row.applied_at = None
                        await session.flush()
                        value = self._canvas_proposal_from_row(row)
                    else:
                        value = current
                elif current.status == "applied":
                    if current.apply_idempotency_key == apply_idempotency_key:
                        value = current
                    else:
                        raise StaleProposal("Canvas Agent proposal has already been applied")
                else:
                    raise StaleProposal("discarded Canvas Agent proposal cannot be released")
                await session.commit()
            except BaseException:
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await rollback()
                raise
        async with self._lock:
            self.canvas_proposals[value.proposal_id] = _copy(value)
        return _copy(value)

    async def discard_canvas_proposal(self, scope: ScopeContext, proposal_id: str) -> CanvasAgentProposal:
        """Discard one proposal while preserving its immutable plan snapshot."""

        value: CanvasAgentProposal
        async with self.session_factory() as session:
            try:
                row = await self._lock_canvas_proposal_row(session, scope, proposal_id)
                current = self._canvas_proposal_from_row(row)
                if current.status == "discarded":
                    value = current
                elif current.status == "applied":
                    raise StaleProposal("Canvas Agent proposal has already been applied and cannot be discarded")
                elif current.status == "applying":
                    raise StaleProposal("Canvas Agent proposal is currently applying")
                else:
                    row.status = "discarded"
                    row.apply_idempotency_key = None
                    row.applied_revision_id = None
                    row.applied_at = None
                    await session.flush()
                    value = self._canvas_proposal_from_row(row)
                await session.commit()
            except BaseException:
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await rollback()
                raise
        async with self._lock:
            self.canvas_proposals[value.proposal_id] = _copy(value)
        return _copy(value)

    async def get_proposal(self, scope: ScopeContext, proposal_id: str) -> AssistantProposal:
        from sqlalchemy import select
        from .models import EditProposalRecord

        _, workspace, project = _scope_key(scope)
        try:
            async with self.session_factory() as db:
                row = await db.scalar(select(EditProposalRecord).where(EditProposalRecord.id == proposal_id, EditProposalRecord.workspace_id == workspace, EditProposalRecord.project_id == project))
        except Exception:
            raise
        if row is not None:
            # Generic AssistantProposal reads must not parse or principal-check
            # a Canvas Agent row.  Reject it first so a foreign principal gets
            # the same not-found result and no row/projection mutation occurs.
            if self._is_canvas_agent_proposal_row(row):
                raise AssistantNotFound("assistant proposal not found")
            self._check_principal(scope, row.principal_id)
            value = AssistantProposal.model_validate({
                "proposal_id": row.id,
                "session_id": row.session_id,
                "artifact_id": row.artifact_id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "principal_id": row.principal_id,
                "base_revision_id": row.base_revision_id,
                "base_revision_checksum": row.base_checksum,
                "base_revision_number": row.base_revision_number,
                "proposed_revision": row.proposed_json,
                "patch": row.patch_json,
                "status": row.status,
                "proposal_checksum": row.proposal_checksum,
                "idempotency_key": row.idempotency_key,
                "request_digest": row.request_digest,
                "apply_idempotency_key": row.apply_idempotency_key,
                "created_at": row.created_at,
                "applied_revision_id": row.applied_revision_id,
                "applied_at": row.applied_at,
            })
            self.proposals[value.proposal_id] = value
            if value.idempotency_key and value.request_digest:
                self._idempotency[(_scope_key(scope)[0], value.session_id, value.idempotency_key, value.base_revision_checksum)] = (value.proposal_id, value.request_digest)
            if value.status == "applied" and value.apply_idempotency_key:
                self._apply_idempotency[(_scope_key(scope)[0], value.proposal_id, value.apply_idempotency_key)] = value.applied_revision_id or value.proposed_revision.revision_id
            return _copy(value)
        raise AssistantNotFound("assistant proposal not found")

    async def list_proposals(self, scope: ScopeContext, *, session_id: str | None = None, artifact_id: str | None = None) -> list[AssistantProposal]:
        from sqlalchemy import select

        from .models import EditProposalRecord

        _, workspace, project = _scope_key(scope)
        conditions = [EditProposalRecord.workspace_id == workspace, EditProposalRecord.project_id == project]
        if getattr(scope, "role", None) not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            conditions.append(EditProposalRecord.principal_id == _scope_key(scope)[0])
        if session_id is not None:
            conditions.append(EditProposalRecord.session_id == session_id)
        if artifact_id is not None:
            conditions.append(EditProposalRecord.artifact_id == artifact_id)
        async with self.session_factory() as db:
            rows = (await db.scalars(select(EditProposalRecord).where(*conditions).order_by(EditProposalRecord.created_at, EditProposalRecord.id))).all()
        values: list[AssistantProposal] = []
        for row in rows:
            if self._is_canvas_agent_proposal_row(row):
                continue
            values.append(AssistantProposal.model_validate({"proposal_id": row.id, "session_id": row.session_id, "artifact_id": row.artifact_id, "workspace_id": row.workspace_id, "project_id": row.project_id, "principal_id": row.principal_id, "base_revision_id": row.base_revision_id, "base_revision_checksum": row.base_checksum, "base_revision_number": row.base_revision_number, "proposed_revision": row.proposed_json, "patch": row.patch_json, "status": row.status, "proposal_checksum": row.proposal_checksum, "idempotency_key": row.idempotency_key, "request_digest": row.request_digest, "apply_idempotency_key": row.apply_idempotency_key, "created_at": row.created_at, "applied_revision_id": row.applied_revision_id, "applied_at": row.applied_at}))
        self.proposals.update({value.proposal_id: value for value in values})
        return [_copy(value) for value in values]

    async def find_proposal_by_idempotency(self, scope: ScopeContext, session_id: str, idempotency_key: str) -> AssistantProposal | None:
        from sqlalchemy import select
        from .models import EditProposalRecord

        _, workspace, project = _scope_key(scope)
        conditions = [EditProposalRecord.workspace_id == workspace, EditProposalRecord.project_id == project, EditProposalRecord.session_id == session_id, EditProposalRecord.idempotency_key == idempotency_key, EditProposalRecord.principal_id == _scope_key(scope)[0]]
        async with self.session_factory() as db:
            row = await db.scalar(select(EditProposalRecord).where(*conditions).with_for_update())
        if row is None:
            return None
        if self._is_canvas_agent_proposal_row(row):
            return None
        return await self.get_proposal(scope, row.id)


class AssistantEditingService:
    """Coordinates sessions, proposals, CAS apply, and Generate pinning."""

    def __init__(self, store: InMemoryAssistantStore | PostgresAssistantStore, *, patch_generator: PatchGenerator | None = None, context_compiler: ContextCompiler | None = None, prompt_store: Any | None = None, h3_store: Any | None = None, video_store: Any | None = None, reference_resolver: Any | None = None, allow_provider_fallback: bool = False):
        self.store = store
        self.patch_generator = patch_generator or ExistingLLMAssistantPatchGenerator(
            allow_fallback=(allow_provider_fallback or (type(store) is InMemoryAssistantStore and prompt_store is None))
        )
        self.context_compiler = context_compiler or ContextCompiler()
        # Existing PromptDraft/H3/Video stores remain the semantic source of
        # truth.  The assistant store holds only the conversation/proposal
        # envelope and a projection for new artifacts during migration.
        self.prompt_store = prompt_store
        self.h3_store = h3_store
        self.video_store = video_store
        self.reference_resolver = reference_resolver

    async def create_artifact(self, scope: ScopeContext, media: Literal["image", "video"], prompt: CreativePrompt | Mapping[str, Any], *, references: tuple[GenerationReferencePin, ...] = (), settings: Mapping[str, Any] | None = None, artifact_id: str | None = None, parent_artifact_id: str | None = None) -> ArtifactSnapshot:
        if any(value is not None for value in (self.prompt_store, self.video_store, self.h3_store)):
            raise AssistantEditingError(
                "new assistant artifacts must be created by the canonical PromptDraft/VideoPlan/H3 store"
            )
        return await self.store.create_artifact(scope, media, prompt, references=references, settings=settings, artifact_id=artifact_id, parent_artifact_id=parent_artifact_id)

    async def create_canvas_session(
        self,
        scope: ScopeContext,
        canvas_id: str,
        *,
        revision_id: str,
        revision_checksum: str,
        session_id: str | None = None,
    ) -> AssistantSession:
        """Create/reuse the one durable Assistant session for a Canvas.

        Canvas has its own semantic revision store, so the generic
        ``create_session`` path (which projects image/video PromptDrafts)
        cannot be used.  This adapter binds the shared AssistantSession row
        directly to the Canvas ``cvs_*`` artifact and records the revision
        token used when the conversation started.
        """

        _, workspace, project = _scope_key(scope)
        if not re.fullmatch(r"^cvs_[A-Za-z0-9_-]{8,160}$", canvas_id):
            raise ValueError("Canvas id is invalid")
        if not re.fullmatch(r"^cvr_[A-Za-z0-9_-]{8,160}$", revision_id):
            raise ValueError("Canvas revision id is invalid")
        if not re.fullmatch(r"^[0-9a-f]{64}$", revision_checksum):
            raise ValueError("Canvas revision checksum is invalid")
        if session_id is not None and not re.fullmatch(r"^ses_[A-Za-z0-9_-]{8,160}$", session_id):
            raise ValueError("assistant session id is invalid")
        principal = _scope_key(scope)[0]
        resolved_session_id = session_id or _deterministic_session_id(scope, f"canvas:{canvas_id}")
        # A Canvas owns one conversation over its lifetime.  Re-opening the
        # Canvas after a semantic revision advances must reuse the original
        # session's immutable start token rather than attempting to rewrite
        # it to the latest revision.
        try:
            existing = await self.store.get_session(scope, resolved_session_id)
        except AssistantNotFound:
            existing = None
        if existing is not None:
            if existing.artifact_id != canvas_id:
                raise IdempotencyConflict("assistant session id was reused for another Canvas")
            return existing
        session = AssistantSession(
            session_id=resolved_session_id,
            workspace_id=workspace,
            project_id=project,
            principal_id=principal,
            artifact_id=canvas_id,
            started_revision_id=revision_id,
            started_revision_checksum=revision_checksum,
        )
        return await self.store.create_session(scope, session)

    async def create_session(self, scope: ScopeContext, artifact_id: str, *, session_id: str | None = None, media: Literal["image", "video", "h3"] | None = None, idempotency_key: str | None = None) -> AssistantSession:
        if idempotency_key is not None and not _IDEMPOTENCY_RE.fullmatch(idempotency_key):
            raise ValueError("invalid assistant session idempotency key")
        if artifact_id.startswith("cvs_"):
            raise AssistantNotFound("assistant artifact not found")
        if session_id is None and idempotency_key is not None:
            session_id = _deterministic_session_id(scope, idempotency_key)
        if session_id is not None:
            try:
                existing = await self.store.get_session(scope, session_id)
            except AssistantNotFound:
                existing = None
            if existing is not None:
                await self._ensure_generic_artifact(scope, existing.artifact_id)
                if existing.artifact_id != artifact_id:
                    raise IdempotencyConflict("assistant session id was reused for another artifact")
                if media is not None:
                    artifact = await self.get_artifact(scope, artifact_id)
                    if (media == "h3" and not artifact_id.startswith("h3p_")) or (media in {"image", "video"} and artifact_id.startswith("h3p_")) or (media in {"image", "video"} and media != artifact.media):
                        raise ValueError("assistant session media does not match artifact")
                return existing
        artifact = await self.get_artifact(scope, artifact_id)
        if media is not None and ((media == "h3" and not artifact_id.startswith("h3p_")) or (media in {"image", "video"} and artifact_id.startswith("h3p_")) or (media == "image" and artifact.media != "image") or (media == "video" and artifact.media != "video")):
            raise ValueError("assistant session media does not match artifact")
        principal, workspace, project = _scope_key(scope)
        session = AssistantSession(session_id=session_id or opaque_id("ses"), workspace_id=workspace, project_id=project, principal_id=principal, artifact_id=artifact.artifact_id, started_revision_id=artifact.current_revision_id, started_revision_checksum=artifact.current_revision_checksum)
        return await self.store.create_session(scope, session)

    new_chat = create_session

    async def get_latest_session(self, scope: ScopeContext, artifact_id: str) -> AssistantSession | None:
        await self.get_artifact(scope, artifact_id)
        finder = getattr(self.store, "latest_session_id", None)
        session_id = await finder(scope, artifact_id) if callable(finder) else None
        return await self.get_session(scope, session_id) if session_id else None

    async def get_session(self, scope: ScopeContext, session_id: str) -> AssistantSession:
        session = await self.store.get_session(scope, session_id)
        await self._ensure_generic_artifact(scope, session.artifact_id)
        return session

    async def _ensure_generic_artifact(self, scope: ScopeContext, artifact_id: str) -> None:
        """Reject Canvas artifacts before generic idempotency replay paths."""

        if artifact_id.startswith("cvs_"):
            raise AssistantNotFound("assistant artifact not found")
        if artifact_id.startswith("pdr_") and self.prompt_store is not None:
            getter = getattr(self.prompt_store, "get_draft", None)
            if callable(getter):
                try:
                    draft = await getter(scope, artifact_id)
                except (KeyError, AssistantNotFound):
                    draft = None
                if draft is not None and getattr(getattr(draft, "input", None), "media", None) == "canvas":
                    raise AssistantNotFound("assistant artifact not found")

    async def list_turns(self, scope: ScopeContext, session_id: str, *, limit: int | None = None) -> list[AssistantTurn]:
        return await self.store.list_turns(scope, session_id, limit=limit)

    async def _repair_transcript(self, scope: ScopeContext, session: AssistantSession, proposal: AssistantProposal, instruction: str) -> None:
        """Repair a proposal/turn split-brain after an interrupted request."""
        turns = await self.store.list_turns(scope, session.session_id)
        if not any(turn.role == "user" and turn.content == instruction for turn in turns):
            await self.store.append_turn(scope, AssistantTurn(session_id=session.session_id, role="user", content=instruction))
        if not any(turn.role == "assistant" and proposal.proposal_id in turn.content for turn in turns):
            await self.store.append_turn(scope, AssistantTurn(session_id=session.session_id, role="assistant", content=json.dumps({"proposal_id": proposal.proposal_id, "changed_fields": list(proposal.patch.changed_fields), "preserved_fields": list(proposal.patch.preserved_fields)}, ensure_ascii=False, sort_keys=True), changed_fields=proposal.patch.changed_fields, preserved_fields=proposal.patch.preserved_fields))
        summary_line = "Last proposal changed: " + ", ".join(proposal.patch.changed_fields) + "; preserved: " + ", ".join(proposal.patch.preserved_fields)
        if summary_line not in session.summary:
            combined_summary = (session.summary + "\n" if session.summary else "") + summary_line
            updated = session.model_copy(update={
                "summary": combined_summary[: min(self.context_compiler.max_summary_chars, 32_000)],
                "summary_revision": session.summary_revision + 1,
                "context_compaction": {
                    "recent_turn_limit": self.context_compiler.recent_turn_limit,
                    "max_context_chars": self.context_compiler.max_context_chars,
                },
                "updated_at": _now(),
            })
            await self.store.save_session(scope, updated)

    @staticmethod
    def _validate_patch(current: CreativeRevision, patch: AssistantPatch) -> None:
        if patch.base_revision_id != current.revision_id or patch.base_revision_checksum != current.checksum:
            raise RevisionConflict("assistant proposal base revision is stale")
        if patch.media != current.media:
            raise InvalidPatch("assistant patch media does not match current revision")
        names = set(_revision_field_names(current.media))
        changed = set(patch.changed_fields)
        preserved = set(patch.preserved_fields)
        # Providers may emit the historical prompt-only partition.  Treat
        # omitted references/settings as preserved; explicit metadata edits
        # still require the full partition and value payload.
        prompt_names = set(_prompt_field_names(current.media))
        if changed | preserved == prompt_names:
            preserved |= {"references", "settings"}
        if changed & preserved or changed | preserved != names:
            raise InvalidPatch("changed_fields and preserved_fields must partition canonical fields")
        prompt_changed = changed - {"references", "settings"}
        if set(patch.changes) != prompt_changed:
            raise InvalidPatch("changed_fields must exactly match patch changes")
        if "references" in changed and patch.reference_bindings is None:
            raise InvalidPatch("references must be supplied when changed")
        if "references" in preserved and patch.reference_bindings is not None:
            raise InvalidPatch("preserved references must not be supplied")
        if "settings" in changed and patch.settings is None:
            raise InvalidPatch("settings must be supplied when changed")
        if "settings" in preserved and patch.settings is not None:
            raise InvalidPatch("preserved settings must not be supplied")

    @staticmethod
    def _merge_prompt(current: CreativeRevision, patch: AssistantPatch) -> CreativePrompt:
        values = current.canonical_prompt.model_dump(mode="python")
        for key, value in patch.changes.items():
            if key not in _prompt_field_names(current.media):
                raise InvalidPatch(f"unsupported canonical field: {key}")
            values[key] = value
        return parse_creative_prompt(current.media, values)

    async def _validate_references(self, scope: ScopeContext, references: tuple[GenerationReferencePin, ...]) -> None:
        seen: set[tuple[str, str]] = set()
        for reference in references:
            key = (reference.source_type, reference.reference_id)
            if key in seen:
                raise InvalidPatch("duplicate reference binding")
            seen.add(key)
            if reference.source_type == "external":
                raise InvalidPatch("external references are not accepted")
            if self.reference_resolver is None:
                continue
            if reference.source_type == "asset":
                resolver = getattr(self.reference_resolver, "resolve_asset_metadata", None)
            elif reference.source_type == "output_version":
                resolver = getattr(self.reference_resolver, "resolve_output_version_source", None)
            elif reference.source_type == "identity_version":
                resolver = getattr(self.reference_resolver, "resolve_identity_version", None)
            elif reference.source_type == "pattern_version":
                resolver = getattr(self.reference_resolver, "resolve_pattern_version", None)
            else:
                resolver = None
            if not callable(resolver):
                raise InvalidPatch("reference resolver is not configured for this source type")
            try:
                metadata = resolver(scope, reference.reference_id)
                if inspect.isawaitable(metadata):
                    metadata = await metadata
            except Exception as exc:
                raise InvalidPatch("reference is outside the current scope or unavailable") from exc
            actual_checksum = getattr(metadata, "checksum", None)
            if actual_checksum is None and isinstance(metadata, Mapping):
                actual_checksum = metadata.get("checksum")
            if actual_checksum is None and isinstance(metadata, BaseModel):
                actual_checksum = canonical_checksum(metadata.model_dump(mode="json"))
            if actual_checksum != reference.checksum:
                raise InvalidPatch("reference checksum does not match the current asset")

    async def propose_edit(
        self,
        scope: ScopeContext,
        session_id: str,
        instruction: str,
        *,
        base_revision_id: str,
        base_revision_checksum: str,
        idempotency_key: str,
        project_constraints: tuple[str, ...] = (),
        provider_id: str | None = None,
        model_id: str | None = None,
        external_egress_approved: bool = False,
        max_cost_micros: int | None = None,
        instruction_profile: str = "general",
        target_prompt_profile_id: str | None = None,
        material_bindings: tuple[MaterialBinding, ...] | None = None,
        active_reference_modes: tuple[str, ...] = (),
    ) -> AssistantProposal:
        if not _IDEMPOTENCY_RE.fullmatch(idempotency_key):
            raise ValueError("invalid assistant proposal idempotency key")
        if bool(provider_id) != bool(model_id):
            raise ValueError("assistant provider and model must be selected together")
        if max_cost_micros is not None and not (1 <= max_cost_micros <= 1_000_000_000):
            raise ValueError("assistant cost budget is outside the safe range")
        session = await self.store.get_session(scope, session_id)
        # Check the artifact before reading idempotency maps or replaying an
        # existing proposal.  Otherwise a legacy ``pdr_*`` Canvas projection
        # (or a direct ``cvs_*`` session) could be returned through this
        # generic Assistant proposal endpoint without a fresh artifact read.
        await self._ensure_generic_artifact(scope, session.artifact_id)
        if session.artifact_id.startswith("h3p_") and self.h3_store is not None:
            if material_bindings or active_reference_modes:
                raise InvalidPatch("material bindings are supported only for image proposals")
            return await self._propose_h3_edit(scope, session, instruction, base_revision_id=base_revision_id, base_revision_checksum=base_revision_checksum, idempotency_key=idempotency_key, project_constraints=project_constraints)
        artifact = await self.get_artifact(scope, session.artifact_id)
        if material_bindings is None:
            saved_bindings = artifact.current_revision.settings.get("material_bindings", [])
            material_bindings = tuple(MaterialBinding.model_validate(item) for item in saved_bindings)
        key = (_scope_key(scope)[0], session_id, idempotency_key, base_revision_checksum)
        digest_body: dict[str, Any] = {
            "instruction": instruction,
            "base_revision_id": base_revision_id,
            "base_revision_checksum": base_revision_checksum,
            "constraints": list(project_constraints),
            "provider_id": provider_id,
            "model_id": model_id,
            "external_egress_approved": bool(external_egress_approved),
            "max_cost_micros": max_cost_micros,
            "instruction_profile": instruction_profile if instruction_profile in {"general", "nsfw"} else "general",
        }
        # 未指定時は鍵を足さず、既存proposalのidempotency digestを保つ。
        if target_prompt_profile_id is not None:
            digest_body["target_prompt_profile_id"] = target_prompt_profile_id
        if material_bindings:
            digest_body["material_bindings"] = [item.model_dump(mode="json") for item in material_bindings]
        if active_reference_modes:
            digest_body["active_reference_modes"] = list(active_reference_modes)
        digest = body_digest(digest_body)
        previous = self.store._idempotency.get(key)
        if previous is None:
            finder = getattr(self.store, "find_proposal_by_idempotency", None)
            if callable(finder):
                existing = await finder(scope, session.session_id, idempotency_key)
                if existing is not None:
                    if existing.request_digest != digest:
                        raise IdempotencyConflict("assistant proposal idempotency key was reused with different input")
                    self.store._idempotency[key] = (existing.proposal_id, digest)
                    await self._repair_transcript(scope, session, existing, instruction)
                    return existing
        if previous is not None:
            if previous[1] != digest:
                raise IdempotencyConflict("assistant proposal idempotency key was reused with different input")
            existing = await self.store.get_proposal(scope, previous[0])
            await self._repair_transcript(scope, session, existing, instruction)
            return existing
        await self._validate_references(scope, artifact.current_revision.references or artifact.references)
        if artifact.current_revision_id != base_revision_id or artifact.current_revision_checksum != base_revision_checksum:
            raise RevisionConflict("assistant edit base revision is stale")
        if artifact.media == "image":
            issue = masked_edit_issue(artifact.settings, artifact.references, instruction)
            if issue:
                raise InvalidPatch(issue)
        turns = await self.store.list_turns(scope, session_id, limit=max(32, self.context_compiler.recent_turn_limit * 2))
        context = self.context_compiler.compile(artifact, session, turns, instruction, project_constraints=project_constraints)
        user_turn = AssistantTurn(session_id=session_id, role="user", content=instruction)
        generate_patch = self.patch_generator.generate_patch
        try:
            parameters = inspect.signature(generate_patch).parameters
        except (TypeError, ValueError):
            parameters = {}
        provider_kwargs: dict[str, Any] = {}
        for name, value in (
            ("scope", scope),
            ("material_bindings", material_bindings),
            ("active_reference_modes", active_reference_modes),
            ("provider_id", provider_id),
            ("model_id", model_id),
            ("external_egress_approved", bool(external_egress_approved)),
            ("max_cost_micros", max_cost_micros),
            ("instruction_profile", instruction_profile if instruction_profile in {"general", "nsfw"} else "general"),
        ):
            if name in parameters:
                provider_kwargs[name] = value
        if target_prompt_profile_id is not None and "target_prompt_profile_id" in parameters:
            provider_kwargs["target_prompt_profile_id"] = target_prompt_profile_id
        raw_patch = await generate_patch(context, instruction, artifact.current_revision, **provider_kwargs)
        patch = raw_patch if isinstance(raw_patch, AssistantPatch) else AssistantPatch.model_validate(raw_patch)
        self._validate_patch(artifact.current_revision, patch)
        if patch.reference_bindings is not None or patch.settings is not None:
            raise InvalidPatch("reference and settings edits require their canonical media store")
        prompt = self._merge_prompt(artifact.current_revision, patch)
        references = patch.reference_bindings if patch.reference_bindings is not None else (artifact.current_revision.references or artifact.references)
        settings = patch.settings if patch.settings is not None else (artifact.current_revision.settings or artifact.settings)
        await self._validate_references(scope, tuple(references))
        changed = set(patch.changed_fields)
        if patch.reference_bindings is not None:
            changed.add("references")
        if patch.settings is not None:
            changed.add("settings")
        # References/settings are part of the full revision contract.  The
        # generator may omit both (the normal path), in which case they are
        # explicitly recorded as preserved rather than silently dropped.
        preserved = set(_revision_field_names(artifact.media)) - changed
        revision = CreativeRevision(
            artifact_id=artifact.artifact_id,
            workspace_id=artifact.workspace_id,
            project_id=artifact.project_id,
            media=artifact.media,
            canonical_prompt=prompt,
            reference_plan=patch.reference_plan,
            references=tuple(references),
            settings=settings,
            revision=artifact.current_revision.revision + 1,
            parent_revision_id=artifact.current_revision.revision_id,
            source="assistant",
        )
        patch = patch.model_copy(update={"changed_fields": tuple(sorted(changed)), "preserved_fields": tuple(sorted(preserved))})
        proposal = AssistantProposal(session_id=session_id, artifact_id=artifact.artifact_id, workspace_id=artifact.workspace_id, project_id=artifact.project_id, principal_id=_scope_key(scope)[0], base_revision_id=base_revision_id, base_revision_checksum=base_revision_checksum, base_revision_number=artifact.current_revision.revision, proposed_revision=revision, patch=patch, idempotency_key=idempotency_key, request_digest=digest)
        # Re-check under the store lock so two concurrent requests with the
        # same idempotency key cannot both become durable proposals.
        async with self.store._lock:
            existing_pair = self.store._idempotency.get(key)
            if existing_pair is not None:
                existing_row = self.store.proposals.get(existing_pair[0])
                if existing_row is not None:
                    return _copy(existing_row)
            self.store.proposals[proposal.proposal_id] = _copy(proposal)
            self.store._idempotency[key] = (proposal.proposal_id, digest)
        # Persist outside the in-memory lock; Postgres uses its unique scope /
        # idempotency constraint as the cross-process winner gate.
        try:
            await self.store.save_proposal(scope, proposal)
        except asyncio.CancelledError:
            # 保存結果はDBのfinderが次回解決する。未確定cacheを成功扱いしない。
            # 同じkeyの別winnerを消さないよう、予約したentryだけを解除する。
            if self.store._idempotency.get(key) == (proposal.proposal_id, digest):
                self.store._idempotency.pop(key, None)
            self.store.proposals.pop(proposal.proposal_id, None)
            raise
        except Exception as save_exc:
            # PostgreSQL's unique idempotency constraint is the cross-process
            # winner.  Hydrate the winner and replay it when another request
            # committed between our read and insert.
            finder = getattr(self.store, "find_proposal_by_idempotency", None)
            try:
                existing = await finder(scope, session_id, idempotency_key) if callable(finder) else None
            except Exception:
                existing = None
            if existing is None or existing.request_digest != digest:
                self.store.proposals.pop(proposal.proposal_id, None)
                self.store._idempotency.pop(key, None)
                raise save_exc
            # This process may have cached a losing proposal before the
            # durable unique-key winner committed. Never let that ghost be
            # returned on a subsequent request.
            self.store.proposals.pop(proposal.proposal_id, None)
            self.store._idempotency.pop(key, None)
            return existing
        await self.store.append_turn(scope, user_turn)
        assistant_content = json.dumps({
            "proposal_id": proposal.proposal_id,
            "changed_fields": list(patch.changed_fields),
            "preserved_fields": list(patch.preserved_fields),
            "provider_id": patch.provider_id,
            "model_id": patch.model_id,
        }, ensure_ascii=False, sort_keys=True)
        await self.store.append_turn(scope, AssistantTurn(session_id=session_id, role="assistant", content=assistant_content, changed_fields=patch.changed_fields, preserved_fields=patch.preserved_fields))
        # Deterministic bounded summary metadata is durable and provider
        # agnostic.  The full turns remain available through list_turns; the
        # compiler only uses this compact summary plus a fixed recent window.
        summary = (
            "Last proposal changed: "
            + ", ".join(patch.changed_fields)
            + "; preserved: "
            + ", ".join(patch.preserved_fields)
        )[: self.context_compiler.max_summary_chars]
        updated_session = session.model_copy(
            update={
                "summary": summary,
                "summary_revision": session.summary_revision + 1,
                "context_compaction": {
                    "recent_turn_limit": self.context_compiler.recent_turn_limit,
                    "max_context_chars": self.context_compiler.max_context_chars,
                    "truncated": context.truncated,
                },
                "updated_at": _now(),
            }
        )
        await self.store.save_session(scope, updated_session)
        await self.store.record_event(scope, "assistant.proposal.created", {"session_id": session_id, "artifact_id": artifact.artifact_id, "proposal_id": proposal.proposal_id, "base_revision_id": base_revision_id})
        return _copy(proposal)

    create_proposal = propose_edit

    async def _propose_h3_edit(self, scope: ScopeContext, session: AssistantSession, instruction: str, *, base_revision_id: str, base_revision_checksum: str, idempotency_key: str, project_constraints: tuple[str, ...]) -> AssistantProposal:
        """Create an H3 typed proposal without creating an H3 Application/Run."""

        key = (_scope_key(scope)[0], session.session_id, idempotency_key, base_revision_checksum)
        digest = body_digest({"instruction": instruction, "base_revision_id": base_revision_id, "base_revision_checksum": base_revision_checksum, "constraints": list(project_constraints)})
        previous = self.store._idempotency.get(key)
        if previous is None:
            finder = getattr(self.store, "find_proposal_by_idempotency", None)
            if callable(finder):
                existing = await finder(scope, session.session_id, idempotency_key)
                if existing is not None:
                    if existing.request_digest != digest:
                        raise IdempotencyConflict("assistant proposal idempotency key was reused with different input")
                    self.store._idempotency[key] = (existing.proposal_id, digest)
                    await self._repair_transcript(scope, session, existing, instruction)
                    return existing
        if previous is not None:
            if previous[1] != digest:
                raise IdempotencyConflict("assistant proposal idempotency key was reused with different input")
            existing = await self.store.get_proposal(scope, previous[0])
            await self._repair_transcript(scope, session, existing, instruction)
            return existing
        artifact = await self.get_artifact(scope, session.artifact_id)
        await self._validate_references(scope, artifact.current_revision.references or artifact.references)
        if artifact.current_revision_id != base_revision_id or artifact.current_revision_checksum != base_revision_checksum:
            raise RevisionConflict("H3 plan revision is stale")
        turns = await self.store.list_turns(scope, session.session_id, limit=max(32, self.context_compiler.recent_turn_limit * 2))
        context = self.context_compiler.compile(artifact, session, turns, instruction, project_constraints=project_constraints)
        user_turn = AssistantTurn(session_id=session.session_id, role="user", content=instruction)
        from .h3 import H3BaseContent, H3ReferenceContent, _edit_h3_content

        plan = await self.h3_store.get_plan(scope, session.artifact_id)
        if plan.content is None:
            raise InvalidPatch("H3 plan has no typed content")
        edited_content, change_summary = _edit_h3_content(plan.content, instruction)
        typed = H3BaseContent.model_validate(edited_content.model_dump(mode="json")) if plan.kind == "base" else H3ReferenceContent.model_validate(edited_content.model_dump(mode="json"))
        patch = AssistantPatch(base_revision_id=base_revision_id, base_revision_checksum=base_revision_checksum, media="video", changes={}, changed_fields=("h3_content",), preserved_fields=("references", "settings"), typed_content=typed.model_dump(mode="json"), rationale="; ".join(change_summary))
        # The shared proposal envelope still needs its own immutable identity;
        # the H3 typed content is carried in ``patch.typed_content`` and is
        # materialized as an ``h3r_`` revision only during explicit Apply.
        raw_typed = typed.model_dump(mode="json")
        proposed_prompt = VideoCreativePrompt(
            scene=str(raw_typed.get("integrated_multimodal_description") or raw_typed.get("detailed_description") or plan.natural_request or ""),
            subject_action=str(raw_typed.get("subject_definitions") or raw_typed.get("subject_description") or ""),
            audio_dialogue=" ".join(str(raw_typed.get(key) or "") for key in ("overall_soundscape", "non_diegetic_music") if raw_typed.get(key)),
            reference_alignment="H3 typed reference alignment",
        )
        proposed_revision = artifact.current_revision.model_copy(update={
            "revision_id": opaque_id("crv"),
            "canonical_prompt": proposed_prompt,
            "revision": artifact.current_revision.revision + 1,
            "parent_revision_id": artifact.current_revision.revision_id,
            "source": "assistant",
            "checksum_override": canonical_checksum({"h3_content": raw_typed, "parent_revision_id": artifact.current_revision.revision_id}),
        })
        proposal = AssistantProposal(session_id=session.session_id, artifact_id=artifact.artifact_id, workspace_id=artifact.workspace_id, project_id=artifact.project_id, principal_id=_scope_key(scope)[0], base_revision_id=base_revision_id, base_revision_checksum=base_revision_checksum, base_revision_number=artifact.current_revision.revision, proposed_revision=proposed_revision, patch=patch, idempotency_key=idempotency_key, request_digest=digest)
        async with self.store._lock:
            existing_pair = self.store._idempotency.get(key)
            if existing_pair is not None and existing_pair[0] in self.store.proposals:
                return _copy(self.store.proposals[existing_pair[0]])
            self.store.proposals[proposal.proposal_id] = _copy(proposal)
            self.store._idempotency[key] = (proposal.proposal_id, digest)
        try:
            await self.store.save_proposal(scope, proposal)
        except asyncio.CancelledError:
            if self.store._idempotency.get(key) == (proposal.proposal_id, digest):
                self.store._idempotency.pop(key, None)
            self.store.proposals.pop(proposal.proposal_id, None)
            raise
        except Exception as save_exc:
            finder = getattr(self.store, "find_proposal_by_idempotency", None)
            try:
                existing = await finder(scope, session.session_id, idempotency_key) if callable(finder) else None
            except Exception:
                existing = None
            if existing is None or existing.request_digest != digest:
                self.store.proposals.pop(proposal.proposal_id, None)
                self.store._idempotency.pop(key, None)
                raise save_exc
            self.store.proposals.pop(proposal.proposal_id, None)
            self.store._idempotency.pop(key, None)
            return existing
        await self.store.append_turn(scope, user_turn)
        await self.store.append_turn(scope, AssistantTurn(session_id=session.session_id, role="assistant", content=json.dumps({"proposal_id": proposal.proposal_id, "changed_fields": ["h3_content"], "preserved_fields": ["references", "settings"]}, ensure_ascii=False, sort_keys=True), changed_fields=("h3_content",), preserved_fields=("references", "settings")))
        updated_session = session.model_copy(update={"summary": "Last H3 proposal: " + "; ".join(change_summary), "summary_revision": session.summary_revision + 1, "context_compaction": {"recent_turn_limit": self.context_compiler.recent_turn_limit, "max_context_chars": self.context_compiler.max_context_chars, "truncated": context.truncated}, "updated_at": _now()})
        await self.store.save_session(scope, updated_session)
        await self.store.record_event(scope, "assistant.proposal.created", {"session_id": session.session_id, "artifact_id": artifact.artifact_id, "proposal_id": proposal.proposal_id, "base_revision_id": base_revision_id})
        return _copy(proposal)

    async def get_proposal(self, scope: ScopeContext, proposal_id: str) -> AssistantProposal:
        proposal = await self.store.get_proposal(scope, proposal_id)
        await self._ensure_generic_artifact(scope, proposal.artifact_id)
        return proposal

    async def apply_proposal(self, scope: ScopeContext, proposal_id: str, *, expected_base_revision_id: str | None = None, expected_base_revision_checksum: str | None = None, idempotency_key: str | None = None) -> AssistantProposal:
        proposal = await self.store.get_proposal(scope, proposal_id)
        await self._ensure_generic_artifact(scope, proposal.artifact_id)
        apply_key = idempotency_key or f"apply:{proposal_id}"
        key = (_scope_key(scope)[0], proposal_id, apply_key)
        if key in self.store._apply_idempotency:
            return await self.store.get_proposal(scope, proposal_id)
        if proposal.status == "applied":
            # A second request is idempotent only when it reuses the exact
            # apply key that won the CAS.  A fresh key is a stale proposal,
            # preventing callers from interpreting a historical apply as a
            # new mutation.
            if apply_key != proposal.apply_idempotency_key:
                raise StaleProposal("proposal has already been applied")
            return proposal
        if proposal.status != "proposed":
            raise StaleProposal("proposal is no longer applicable")
        if expected_base_revision_id is not None and expected_base_revision_id != proposal.base_revision_id:
            raise StaleProposal("proposal base revision ID does not match")
        if expected_base_revision_checksum is not None and expected_base_revision_checksum != proposal.base_revision_checksum:
            raise StaleProposal("proposal base checksum does not match")
        # Reconcile a PromptRevision committed immediately before a process
        # crash.  The durable assistant_proposal_id is the recovery marker;
        # do this lookup before rejecting the now-advanced current pointer.
        if proposal.artifact_id.startswith("pdr_") and self.prompt_store is not None:
            finder = getattr(self.prompt_store, "find_revision_by_idempotency", None)
            if callable(finder):
                recovered_revision = await finder(scope, proposal.artifact_id, proposal.proposal_id)
                if recovered_revision is not None:
                    recovered_draft = await self.prompt_store.get_draft(scope, proposal.artifact_id)
                    if recovered_draft.current_revision_id != recovered_revision.revision_id or recovered_revision.parent_revision_id != proposal.base_revision_id:
                        raise StaleProposal("a newer PromptRevision superseded this proposal")
                    applied = proposal.model_copy(update={"status": "applied", "applied_revision_id": recovered_revision.revision_id, "applied_at": _now(), "apply_idempotency_key": apply_key})
                    await self.store.update_proposal(scope, applied)
                    self.store._apply_idempotency[key] = recovered_revision.revision_id
                    return _copy(applied)
        if proposal.artifact_id.startswith("vpl_") and self.video_store is not None:
            # Reconcile a crash between the durable PromptDraft child and the
            # VideoPlan pointer update. The proposal ID tags the child
            # revision, so replay can safely finish the pointer CAS.
            try:
                plan = await self.video_store.get_plan(scope, proposal.artifact_id)
                provenance = getattr(plan, "prompt_provenance", None)
                draft_id = getattr(provenance, "prompt_draft_id", None) if provenance is not None else None
                if draft_id and self.prompt_store is not None:
                    finder = getattr(self.prompt_store, "find_revision_by_idempotency", None)
                    recovered_revision = await finder(scope, draft_id, proposal.proposal_id) if callable(finder) else None
                    if recovered_revision is not None:
                        current_plan_revision = getattr(provenance, "prompt_revision_id", None)
                        if current_plan_revision != recovered_revision.revision_id:
                            if current_plan_revision != proposal.base_revision_id or getattr(recovered_revision, "parent_revision_id", None) != proposal.base_revision_id:
                                raise StaleProposal("video plan advanced beyond this proposal")
                            await self.video_store.apply_prompt_revision(
                                scope,
                                proposal.artifact_id,
                                prompt=recovered_revision.output.positive,
                                prompt_revision_id=recovered_revision.revision_id,
                                expected_plan_checksum=plan.plan_checksum,
                            )
                        applied = proposal.model_copy(update={"status": "applied", "applied_revision_id": recovered_revision.revision_id, "applied_at": _now(), "apply_idempotency_key": apply_key})
                        await self.store.update_proposal(scope, applied)
                        self.store._apply_idempotency[key] = recovered_revision.revision_id
                        return _copy(applied)
            except (AssistantEditingError, IdempotencyConflict):
                raise
        if proposal.artifact_id.startswith("h3p_") and self.h3_store is not None:
            finder = getattr(self.h3_store, "find_revision_by_idempotency", None)
            h3_revision_key = f"assistant-h3-apply:{proposal_id}"
            if callable(finder):
                recovered_revision = await finder(scope, proposal.artifact_id, h3_revision_key)
                if recovered_revision is not None:
                    recovered_plan = await self.h3_store.get_plan(scope, proposal.artifact_id)
                    if getattr(recovered_plan, "current_revision_id", None) != recovered_revision.revision_id or getattr(recovered_revision, "parent_revision_id", None) != proposal.base_revision_id:
                        raise StaleProposal("a newer H3 revision superseded this proposal")
                    applied = proposal.model_copy(update={"status": "applied", "applied_revision_id": recovered_revision.revision_id, "applied_at": _now(), "apply_idempotency_key": apply_key})
                    await self.store.update_proposal(scope, applied)
                    self.store._apply_idempotency[key] = recovered_revision.revision_id
                    return _copy(applied)
        artifact = await self.get_artifact(scope, proposal.artifact_id)
        if artifact.current_revision_id != proposal.base_revision_id or artifact.current_revision_checksum != proposal.base_revision_checksum:
            raise StaleProposal("current revision changed since proposal")
        # PromptDraft-backed artifacts delegate Apply to the existing
        # immutable PromptRevision repository.  This keeps the current
        # PromptDraft pointer, H3/Video lineage, and restart hydration intact
        # while enforcing the new assistant CAS gate above it.
        applied_revision_id = proposal.proposed_revision.revision_id
        if proposal.artifact_id.startswith("h3p_") and self.h3_store is not None:
            typed_content = proposal.patch.typed_content
            if not typed_content:
                raise InvalidPatch("H3 proposal has no typed content")
            plan = await self.h3_store.get_plan(scope, proposal.artifact_id)
            current_plan_revision = getattr(plan, "current_revision_id", None) or plan.plan_id
            if current_plan_revision != proposal.base_revision_id:
                raise StaleProposal("H3 plan changed since proposal creation")
            persisted = await self.h3_store.create_revision(
                scope,
                proposal.artifact_id,
                typed_content,
                idempotency_key=h3_revision_key,
                expected_plan_checksum=plan.plan_checksum,
            )
            applied_revision_id = persisted.revision_id
        elif proposal.artifact_id.startswith("vpl_") and self.video_store is not None and self.prompt_store is not None:
            plan = await self.video_store.get_plan(scope, proposal.artifact_id)
            provenance = getattr(plan, "prompt_provenance", None)
            draft_id = getattr(provenance, "prompt_draft_id", None) if provenance is not None else None
            source_revision_id = getattr(provenance, "prompt_revision_id", None) if provenance is not None else None
            if not draft_id or not source_revision_id:
                raise StaleProposal("video plan has no canonical PromptDraft lineage")
            from .llm import PromptOutput

            canonical = proposal.proposed_revision.canonical_prompt
            output = PromptOutput(positive=canonical.compile_provider_prompt(), negative="")
            source_revision = await self.prompt_store.get_revision(scope, source_revision_id)
            source_checksum = source_revision.canonical_checksum or canonical_checksum(source_revision.canonical_json or {"positive": source_revision.output.positive, "negative": source_revision.output.negative})
            cas_editor = getattr(self.prompt_store, "edit_draft_if_current", None)
            if callable(cas_editor):
                try:
                    persisted = await cas_editor(scope, draft_id, output, expected_revision_id=source_revision_id, expected_checksum=source_checksum, idempotency_key=idempotency_key or f"assistant-apply:{proposal_id}", canonical_json=canonical.model_dump(mode="json"), assistant_proposal_id=proposal.proposal_id)
                except IdempotencyConflict as exc:
                    finder = getattr(self.prompt_store, "find_revision_by_idempotency", None)
                    persisted = await finder(scope, draft_id, proposal.proposal_id) if callable(finder) else None
                    if persisted is None:
                        raise StaleProposal("video PromptDraft changed while applying proposal") from exc
            else:
                persisted = await self.prompt_store.edit_draft(scope, draft_id, output, idempotency_key=idempotency_key or f"assistant-apply:{proposal_id}", canonical_json=canonical.model_dump(mode="json"), assistant_proposal_id=proposal.proposal_id)
            try:
                await self.video_store.apply_prompt_revision(scope, proposal.artifact_id, prompt=canonical.compile_provider_prompt(), prompt_revision_id=persisted.revision_id, expected_plan_checksum=plan.plan_checksum)
            except IdempotencyConflict:
                winner_plan = await self.video_store.get_plan(scope, proposal.artifact_id)
                winner_provenance = getattr(winner_plan, "prompt_provenance", None)
                if getattr(winner_provenance, "prompt_revision_id", None) != persisted.revision_id:
                    raise
            applied_revision_id = persisted.revision_id
        elif proposal.artifact_id.startswith("pdr_") and self.prompt_store is not None:
            from .llm import PromptOutput

            canonical = proposal.proposed_revision.canonical_prompt
            if isinstance(canonical, ImageCreativePrompt):
                output = PromptOutput(positive=canonical.positive or canonical.subject or canonical.compile_provider_prompt(), negative=canonical.negative, reference_plan=list(proposal.patch.reference_plan))
            else:
                output = PromptOutput(positive=canonical.compile_provider_prompt(), negative="")
            canonical_json = {
                **canonical.model_dump(mode="json"),
                "settings": proposal.proposed_revision.settings,
            }
            cas_editor = getattr(self.prompt_store, "edit_draft_if_current", None)
            try:
                if callable(cas_editor):
                    persisted = await cas_editor(scope, proposal.artifact_id, output, expected_revision_id=proposal.base_revision_id, expected_checksum=proposal.base_revision_checksum, idempotency_key=idempotency_key or f"assistant-apply:{proposal_id}", canonical_json=canonical_json, assistant_proposal_id=proposal.proposal_id)
                else:
                    persisted = await self.prompt_store.edit_draft(scope, proposal.artifact_id, output, idempotency_key=idempotency_key or f"assistant-apply:{proposal_id}", canonical_json=canonical_json, assistant_proposal_id=proposal.proposal_id)
            except IdempotencyConflict as exc:
                # Crash recovery: a PromptRevision may have committed before
                # proposal status was updated.  Replay the durable revision
                # by proposal ID instead of allocating a second revision.
                finder = getattr(self.prompt_store, "find_revision_by_idempotency", None)
                persisted = await finder(scope, proposal.artifact_id, proposal.proposal_id) if callable(finder) else None
                if persisted is None:
                    raise StaleProposal("prompt draft changed while applying proposal") from exc
            applied_revision_id = persisted.revision_id
        else:
            updated = artifact.model_copy(update={"current_revision_id": proposal.proposed_revision.revision_id, "current_revision_checksum": proposal.proposed_revision.checksum, "current_revision": proposal.proposed_revision, "revisions": (*artifact.revisions, proposal.proposed_revision), "references": proposal.proposed_revision.references, "settings": proposal.proposed_revision.settings})
            cas_updater = getattr(self.store, "apply_artifact_cas", None)
            if callable(cas_updater):
                await cas_updater(scope, proposal.artifact_id, base_revision_id=proposal.base_revision_id, base_revision_checksum=proposal.base_revision_checksum, updated=updated)
            else:
                await self.store.save_artifact(scope, updated)
        applied = proposal.model_copy(update={"status": "applied", "applied_revision_id": applied_revision_id, "applied_at": _now(), "apply_idempotency_key": apply_key})
        await self.store.update_proposal(scope, applied)
        self.store._apply_idempotency[key] = applied_revision_id
        await self.store.record_event(scope, "assistant.proposal.applied", {"proposal_id": proposal.proposal_id, "artifact_id": proposal.artifact_id, "revision_id": proposal.proposed_revision.revision_id})
        return _copy(applied)

    apply = apply_proposal

    async def discard_proposal(self, scope: ScopeContext, proposal_id: str) -> AssistantProposal:
        proposal = await self.store.get_proposal(scope, proposal_id)
        await self._ensure_generic_artifact(scope, proposal.artifact_id)
        if proposal.status == "applied":
            raise StaleProposal("applied proposal cannot be discarded")
        if proposal.status == "discarded":
            return proposal
        discarded = proposal.model_copy(update={"status": "discarded"})
        await self.store.update_proposal(scope, discarded)
        async with self.store._lock:
            self.store.proposals[proposal_id] = _copy(discarded)
        await self.store.record_event(scope, "assistant.proposal.discarded", {"proposal_id": proposal.proposal_id})
        return discarded

    discard = discard_proposal

    async def start_over(self, scope: ScopeContext, artifact_id: str, *, expected_revision_id: str, expected_revision_checksum: str, prompt: CreativePrompt | Mapping[str, Any] | None = None, references: tuple[GenerationReferencePin, ...] | None = None, settings: Mapping[str, Any] | None = None, idempotency_key: str | None = None) -> ArtifactSnapshot:
        if idempotency_key is not None and not _IDEMPOTENCY_RE.fullmatch(idempotency_key):
            raise ValueError("invalid assistant Start Over idempotency key")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,175}", expected_revision_id) or not re.fullmatch(r"[0-9a-f]{64}", expected_revision_checksum):
            raise ValueError("invalid expected Start Over revision")
        old = await self.get_artifact(scope, artifact_id)
        new_prompt = prompt if prompt is not None else (ImageCreativePrompt() if old.media == "image" else VideoCreativePrompt())
        if artifact_id.startswith("h3p_") and self.h3_store is not None:
            if references is not None or settings is not None:
                raise InvalidPatch("H3 references/settings are immutable during Start Over")
            plan = await self.h3_store.get_plan(scope, artifact_id)
            from .h3 import H3BaseContent, H3ReferenceContent
            model = H3ReferenceContent if plan.kind == "reference" else H3BaseContent
            # H3 Start Over is an explicit typed baseline revision on the
            # existing plan; history and asset bindings remain intact.
            if not isinstance(prompt, Mapping):
                raise InvalidPatch("H3 Start Over requires typed baseline content")
            typed_baseline = model.model_validate(prompt)
            revision_key = f"assistant-start-over:{idempotency_key or canonical_checksum(typed_baseline.model_dump(mode='json'))}"
            finder = getattr(self.h3_store, "find_revision_by_idempotency", None)
            if callable(finder):
                existing = await finder(scope, artifact_id, revision_key)
                if existing is not None:
                    if existing.content.model_dump(mode="json") != typed_baseline.model_dump(mode="json"):
                        raise IdempotencyConflict("H3 Start Over idempotency key was reused with a different baseline")
                    return await self.get_artifact(scope, artifact_id)
            if old.current_revision_id != expected_revision_id or old.current_revision_checksum != expected_revision_checksum:
                raise RevisionConflict("current H3 revision changed since it was read")
            await self.h3_store.create_revision(
                scope,
                artifact_id,
                typed_baseline.model_dump(mode="json"),
                idempotency_key=revision_key,
                expected_plan_checksum=plan.plan_checksum,
            )
            return await self.get_artifact(scope, artifact_id)
        if artifact_id.startswith("pdr_") and self.prompt_store is not None:
            if references is not None and tuple(references) != old.references:
                raise InvalidPatch("PromptDraft references are immutable during Start Over")
            if settings is not None and dict(settings) != old.settings:
                raise InvalidPatch("PromptDraft settings are immutable during Start Over")
            from .llm import PromptOutput
            draft = await self.prompt_store.get_draft(scope, artifact_id)
            current = await self.prompt_store.get_revision(scope, draft.current_revision_id)
            typed = parse_creative_prompt(old.media, new_prompt)
            operation_digest = body_digest({"artifact_id": artifact_id, "prompt": typed.model_dump(mode="json"), "references": [item.model_dump(mode="json") for item in (references or ())], "settings": dict(settings or {})})
            operation_token = idempotency_key or opaque_id("op")
            operation_id = "aps_" + hashlib.sha256(
                f"{_scope_key(scope)[0]}:{artifact_id}:{operation_token}:{operation_digest}".encode("utf-8")
            ).hexdigest()[:32]
            finder = getattr(self.prompt_store, "find_revision_by_idempotency", None)
            if idempotency_key and callable(finder):
                existing = await finder(scope, artifact_id, operation_id)
                if existing is not None:
                    existing_data = dict(getattr(existing, "canonical_json", {}) or {})
                    expected_data = typed.model_dump(mode="json")
                    if {key: existing_data.get(key) for key in expected_data} != expected_data:
                        raise IdempotencyConflict("Start Over idempotency key was reused with a different baseline")
                    return await self.get_artifact(scope, artifact_id)
            if old.current_revision_id != expected_revision_id or old.current_revision_checksum != expected_revision_checksum:
                raise RevisionConflict("current PromptRevision changed since it was read")
            output = PromptOutput(
                positive=(typed.positive if isinstance(typed, ImageCreativePrompt) else typed.compile_provider_prompt()),
                negative=(typed.negative if isinstance(typed, ImageCreativePrompt) else ""),
            )
            checksum = current.canonical_checksum or canonical_checksum(current.canonical_json or {"positive": current.output.positive, "negative": current.output.negative})
            cas_editor = getattr(self.prompt_store, "edit_draft_if_current", None)
            if not callable(cas_editor):
                raise InvalidPatch("PromptDraft CAS is unavailable")
            await cas_editor(
                scope,
                artifact_id,
                output,
                expected_revision_id=current.revision_id,
                expected_checksum=checksum,
                idempotency_key=f"assistant-start-over:{operation_token}",
                canonical_json=typed.model_dump(mode="json"),
                assistant_proposal_id=operation_id,
            )
            return await self.get_artifact(scope, artifact_id)
        if artifact_id.startswith("vpl_") and self.video_store is not None:
            if references is not None or settings is not None:
                raise InvalidPatch("VideoPlan references/settings are immutable during Start Over")
            plan = await self.video_store.get_plan(scope, artifact_id)
            provenance = getattr(plan, "prompt_provenance", None)
            draft_id = getattr(provenance, "prompt_draft_id", None) if provenance is not None else None
            revision_id = getattr(provenance, "prompt_revision_id", None) if provenance is not None else None
            if draft_id and revision_id and self.prompt_store is not None:
                typed = parse_creative_prompt("video", new_prompt)
                operation_digest = body_digest({"artifact_id": artifact_id, "prompt": typed.model_dump(mode="json"), "references": [item.model_dump(mode="json") for item in (references or ())], "settings": dict(settings or {})})
                operation_token = idempotency_key or opaque_id("op")
                operation_id = "aps_" + hashlib.sha256(
                    f"{_scope_key(scope)[0]}:{artifact_id}:{operation_token}:{operation_digest}".encode("utf-8")
                ).hexdigest()[:32]
                finder = getattr(self.prompt_store, "find_revision_by_idempotency", None)
                if idempotency_key and callable(finder):
                    existing = await finder(scope, draft_id, operation_id)
                    if existing is not None:
                        existing_data = dict(getattr(existing, "canonical_json", {}) or {})
                        expected_data = typed.model_dump(mode="json")
                        if {key: existing_data.get(key) for key in expected_data} != expected_data:
                            raise IdempotencyConflict("Start Over idempotency key was reused with a different baseline")
                        existing_plan = await self.video_store.get_plan(scope, artifact_id)
                        existing_provenance = getattr(existing_plan, "prompt_provenance", None)
                        current_ptr = getattr(existing_provenance, "prompt_revision_id", None)
                        if current_ptr == existing.revision_id:
                            return await self.get_artifact(scope, artifact_id)
                        if current_ptr != revision_id:
                            raise IdempotencyConflict("VideoPlan advanced beyond this Start Over operation")
                if old.current_revision_id != expected_revision_id or old.current_revision_checksum != expected_revision_checksum:
                    raise RevisionConflict("current VideoPlan revision changed since it was read")
                from .llm import PromptOutput
                source = await self.prompt_store.get_revision(scope, revision_id)
                source_checksum = source.canonical_checksum or canonical_checksum(source.canonical_json or {"positive": source.output.positive, "negative": source.output.negative})
                child = await self.prompt_store.edit_draft_if_current(
                    scope,
                    draft_id,
                    PromptOutput(positive=typed.compile_provider_prompt(), negative=""),
                    expected_revision_id=revision_id,
                    expected_checksum=source_checksum,
                    idempotency_key=f"assistant-start-over:{operation_token}",
                    canonical_json=typed.model_dump(mode="json"),
                    assistant_proposal_id=operation_id,
                )
                if getattr(provenance, "prompt_revision_id", None) != child.revision_id:
                    await self.video_store.apply_prompt_revision(
                        scope,
                        artifact_id,
                        prompt=child.output.positive,
                        prompt_revision_id=child.revision_id,
                        expected_plan_checksum=plan.plan_checksum,
                    )
                return await self.get_artifact(scope, artifact_id)
        new = None
        if idempotency_key is not None:
            start_key = (
                _scope_key(scope)[0],
                artifact_id,
                idempotency_key,
                canonical_checksum(new_prompt),
                canonical_checksum(old.references if references is None else references),
                canonical_checksum(old.settings if settings is None else settings),
            )
            async with self.store._start_over_lock:
                existing_id = self.store._start_over_idempotency.get(start_key)
                if existing_id is not None:
                    return await self.store.get_artifact(scope, existing_id)
                if old.current_revision_id != expected_revision_id or old.current_revision_checksum != expected_revision_checksum:
                    raise RevisionConflict("current assistant revision changed since it was read")
                new = await self.store.create_artifact(scope, old.media, new_prompt, references=old.references if references is None else references, settings=old.settings if settings is None else settings, parent_artifact_id=old.artifact_id)
                self.store._start_over_idempotency[start_key] = new.artifact_id
        else:
            if old.current_revision_id != expected_revision_id or old.current_revision_checksum != expected_revision_checksum:
                raise RevisionConflict("current assistant revision changed since it was read")
            new = await self.store.create_artifact(scope, old.media, new_prompt, references=old.references if references is None else references, settings=old.settings if settings is None else settings, parent_artifact_id=old.artifact_id)
        await self.store.record_event(scope, "assistant.artifact.started_over", {"old_artifact_id": old.artifact_id, "new_artifact_id": new.artifact_id})
        return new

    async def prepare_generate(self, scope: ScopeContext, artifact_id: str, *, provider_id: str | None = None, model_id: str | None = None) -> GenerationPromptPin:
        artifact = await self.get_artifact(scope, artifact_id)
        await self._validate_references(scope, artifact.current_revision.references or artifact.references)
        if artifact.media == "image":
            issue = masked_edit_issue(artifact.settings, artifact.references)
            if issue:
                raise InvalidPatch(issue)
        if artifact_id.startswith("h3p_") and self.h3_store is not None:
            plan = await self.h3_store.get_plan(scope, artifact_id)
            revision_id = getattr(plan, "current_revision_id", None)
            if not revision_id:
                raise RevisionConflict("H3 plan has no current revision")
            revision = await self.h3_store.get_revision(scope, revision_id)
            from .h3 import character_swap_prompt_request, character_swap_requested, render_h3_plain
            compiled_h3 = render_h3_plain(revision.content)
            # The H3 revision is the immutable server-owned semantic contract.
            # Character Swap's natural request is deliberately compiled only
            # at this execution boundary, so editing/review history and its
            # exact_output/checksum never drift.  Keep the explicit target at
            # the end of the provider prompt: the fixed source/no-add
            # contract immediately precedes it, and Comfy receives the user's
            # exact intent as the final instruction.
            compiled_prompt = compiled_h3
            if character_swap_requested(plan.workflow_controls):
                swap_request = character_swap_prompt_request(plan.natural_request)
                target, separator, contract = swap_request.partition("\n\n")
                if not separator:
                    # character_swap_prompt_request always returns this
                    # envelope, but fail closed if its shape ever changes.
                    raise InvalidPatch("Character Swap execution prompt contract is invalid")
                compiled_prompt = f"{compiled_h3}\n\n{contract}\n\n{target}"
            return GenerationPromptPin(
                source="h3_revision",
                artifact_id=artifact_id,
                revision_id=revision.revision_id,
                revision_checksum=revision.plan_checksum,
                media="h3",
                canonical_prompt=revision.content.model_dump(mode="json"),
                compiled_prompt=compiled_prompt,
                compiled_negative_prompt="",
                settings=artifact.settings,
                references=artifact.references,
                pinned_at=_now().isoformat(),
            )
        prompt = artifact.current_revision.canonical_prompt
        compiled = prompt.compile_provider_prompt()
        if not compiled.strip():
            raise InvalidPatch("cannot generate an empty creative prompt")
        pin = GenerationPromptPin(source="assistant_revision", artifact_id=artifact_id, revision_id=artifact.current_revision.revision_id, revision_checksum=artifact.current_revision.checksum, media=artifact.media, canonical_prompt=prompt, compiled_prompt=compiled, compiled_negative_prompt=getattr(prompt, "negative", "") or "", settings=(artifact.current_revision.settings or artifact.settings), references=(artifact.current_revision.references or artifact.references), pinned_at=_now().isoformat())
        # Provider/model are intentionally not part of the creative pin: they
        # are selected and validated by the existing Generate boundary.
        del provider_id, model_id
        return pin

    generate_pin = prepare_generate

    async def get_artifact(self, scope: ScopeContext, artifact_id: str) -> ArtifactSnapshot:
        if artifact_id.startswith("cvs_"):
            raise AssistantNotFound("assistant artifact not found")
        # PromptDraft/PromptRevision is the canonical image/improve source.
        if artifact_id.startswith("pdr_") and self.prompt_store is not None:
            return await self._prompt_draft_projection(scope, artifact_id)
        # VideoPlan is the canonical video source.  Keep this adapter
        # read-only; video Apply/Generate continue through VideoStore's
        # verified workflow/application boundary.
        if artifact_id.startswith("vpl_") and self.video_store is not None:
            return await self._video_plan_projection(scope, artifact_id)
        if artifact_id.startswith("h3p_") and self.h3_store is not None:
            return await self._h3_plan_projection(scope, artifact_id)
        return await self.store.get_artifact(scope, artifact_id)

    async def project_prompt_draft(self, scope: ScopeContext, draft: Any) -> ArtifactSnapshot:
        return await self._prompt_draft_projection(scope, draft.draft_id, draft=draft)

    async def _prompt_draft_projection(self, scope: ScopeContext, draft_id: str, revision_id: str | None = None, *, draft: Any | None = None) -> ArtifactSnapshot:
        if draft is None:
            draft = await self.prompt_store.get_draft(scope, draft_id)
        elif draft.draft_id != draft_id:
            raise AssistantNotFound("assistant artifact not found")
        if getattr(getattr(draft, "input", None), "media", None) == "canvas":
            raise AssistantNotFound("assistant artifact not found")
        target_revision_id = revision_id or draft.current_revision_id
        current = next((item for item in draft.revisions if item.revision_id == target_revision_id), None) if target_revision_id else None
        if current is None:
            raise AssistantNotFound("prompt draft has no current revision")
        media = "video" if draft.input.media == "video" else "image"
        canonical_data = dict(getattr(current, "canonical_json", None) or {})
        if media == "image":
            canonical = ImageCreativePrompt.model_validate({"positive": canonical_data.get("positive", current.output.positive), "negative": canonical_data.get("negative", current.output.negative), "subject": canonical_data.get("subject", ""), "composition": canonical_data.get("composition", ""), "lighting": canonical_data.get("lighting", ""), "constraints": canonical_data.get("constraints", ())})
        else:
            canonical = VideoCreativePrompt.model_validate({"scene": canonical_data.get("scene", current.output.positive), "subject_action": canonical_data.get("subject_action", ""), "timeline": canonical_data.get("timeline", ""), "camera": canonical_data.get("camera", ""), "motion": canonical_data.get("motion", ""), "audio_dialogue": canonical_data.get("audio_dialogue", ""), "constraints": canonical_data.get("constraints", ()), "reference_alignment": canonical_data.get("reference_alignment", "")})
        projected_refs: list[GenerationReferencePin] = []
        for raw_ref in tuple(getattr(current, "context_refs", ()) or ()) + tuple(getattr(draft, "context_refs", ()) or ()):
            if not isinstance(raw_ref, Mapping):
                continue
            raw_ref = dict(raw_ref)
            if raw_ref.get("checksum") is None:
                source_type = str(raw_ref.get("source_type", ""))
                source_id = str(raw_ref.get("source_id", ""))
                resolver_name = {
                    "asset": "resolve_asset_metadata",
                    "output_version": "resolve_output_version_source",
                    "identity_version": "resolve_identity_version",
                    "pattern_version": "resolve_pattern_version",
                }.get(source_type)
                resolver = getattr(self.reference_resolver, resolver_name, None) if resolver_name else None
                if callable(resolver):
                    resolved = resolver(scope, source_id)
                    if inspect.isawaitable(resolved):
                        resolved = await resolved
                    if isinstance(resolved, Mapping):
                        raw_ref["checksum"] = resolved.get("checksum")
                    else:
                        raw_ref["checksum"] = getattr(resolved, "checksum", None)
            if raw_ref.get("checksum") is None:
                raise InvalidPatch("PromptDraft reference checksum is unavailable")
            try:
                projected_refs.append(GenerationReferencePin.model_validate(raw_ref))
            except (TypeError, ValueError):
                continue
        unique_refs = tuple({
            (item.reference_id, item.checksum, item.role, item.source_type): item
            for item in projected_refs
        }.values())
        settings = {
            "provider_id": current.provider_id,
            "model_id": current.model_id,
            "workflow_version_id": getattr(draft.input, "workflow_version_id", None),
            "render_profile_id": getattr(draft.input, "render_profile_id", None),
            "seed": getattr(draft.input, "seed", None),
            "strength": getattr(draft.input, "strength", None),
            "denoise": getattr(draft.input, "denoise", None),
            "variation": getattr(draft.input, "variation", None),
            "reasoning_effort": getattr(draft.input, "reasoning_effort", None),
            "external_egress_approved": getattr(draft.input, "external_egress_approved", False),
            "max_cost_micros": getattr(draft.input, "max_cost_micros", None),
        }
        # Manual Create drafts may carry semantic controls that are not part of
        # the historical PromptRequest envelope.  Keep those controls in the
        # canonical revision projection so a reload does not discard the
        # server-owned Current Creation state.
        canonical_settings = canonical_data.get("settings")
        # 旧Assistant Applyはpromptだけを保存した。設定編集を受け付けない
        # Assistant revisionに限り、immutableな親から保存済み設定を回収する。
        # 明示settings={}や通常の手編集を越えて継承しない。
        ancestor = current
        visited: set[str] = set()
        while canonical_settings is None and getattr(ancestor, "assistant_proposal_id", None):
            parent_id = getattr(ancestor, "parent_revision_id", None)
            if not parent_id or parent_id in visited:
                break
            visited.add(parent_id)
            parent = next((item for item in draft.revisions if item.revision_id == parent_id), None)
            if parent is None:
                break
            canonical_settings = dict(getattr(parent, "canonical_json", None) or {}).get("settings")
            ancestor = parent
        if isinstance(canonical_settings, Mapping):
            settings.update(_legacy_creation_settings_projection(canonical_settings))
        explicit_null_seed = (
            isinstance(canonical_settings, Mapping)
            and "seed" in canonical_settings
            and canonical_settings["seed"] is None
        )
        settings = {
            key: value
            for key, value in settings.items()
            if value is not None or (key == "seed" and explicit_null_seed)
        }
        revision_checksum = current.canonical_checksum or canonical_checksum(canonical)
        revision = CreativeRevision(revision_id=current.revision_id, artifact_id=draft.draft_id, workspace_id=draft.workspace_id, project_id=draft.project_id, media=media, canonical_prompt=canonical, reference_plan=tuple(current.output.reference_plan), references=unique_refs, settings=settings, revision=current.revision, parent_revision_id=current.parent_revision_id, source="assistant", checksum_override=revision_checksum)
        # Older PromptRevision rows may not have a typed canonical checksum;
        # the projection uses the deterministic CreativeRevision checksum.
        revisions: list[CreativeRevision] = []
        for item in draft.revisions:
            if item.revision_id == current.revision_id:
                revisions.append(revision)
            else:
                old_data = dict(getattr(item, "canonical_json", None) or {})
                old_prompt = (ImageCreativePrompt.model_validate({"positive": old_data.get("positive", item.output.positive), "negative": old_data.get("negative", item.output.negative), "subject": old_data.get("subject", ""), "composition": old_data.get("composition", ""), "lighting": old_data.get("lighting", ""), "constraints": old_data.get("constraints", ())}) if media == "image" else VideoCreativePrompt.from_legacy(old_data.get("scene", item.output.positive)))
                revisions.append(CreativeRevision(revision_id=item.revision_id, artifact_id=draft.draft_id, workspace_id=draft.workspace_id, project_id=draft.project_id, media=media, canonical_prompt=old_prompt, reference_plan=tuple(item.output.reference_plan), references=unique_refs if item.revision_id == current.revision_id else (), revision=item.revision, parent_revision_id=item.parent_revision_id, source="assistant"))
        return ArtifactSnapshot(artifact_id=draft.draft_id, workspace_id=draft.workspace_id, project_id=draft.project_id, media=media, current_revision_id=revision.revision_id, current_revision_checksum=revision.checksum, current_revision=revision, revisions=tuple(revisions), references=unique_refs, settings=settings)

    async def _video_plan_projection(self, scope: ScopeContext, plan_id: str) -> ArtifactSnapshot:
        plan = await self.video_store.get_plan(scope, plan_id)
        provenance = getattr(plan, "prompt_provenance", None)
        prompt_draft_id = getattr(provenance, "prompt_draft_id", None) if provenance is not None else None
        if prompt_draft_id and self.prompt_store is not None:
            draft_artifact = await self._prompt_draft_projection(scope, prompt_draft_id, getattr(provenance, "prompt_revision_id", None))
            plan_refs = tuple(
                GenerationReferencePin(
                    reference_id=item.source_id,
                    checksum=item.source_checksum,
                    role=item.role,
                    source_type=item.source_type,
                )
                for item in getattr(plan, "asset_bindings", ())
            )
            plan_settings = plan.media_settings.model_dump(mode="json")
            # Keep the PromptRevision identity/checksum as the editing base,
            # while carrying the VideoPlan's immutable bindings/settings in
            # the projection envelope used by the bounded context compiler.
            current = draft_artifact.current_revision.model_copy(
                update={
                    "artifact_id": plan.video_plan_id,
                    "references": plan_refs,
                    "settings": plan_settings,
                    "checksum_override": plan.plan_checksum,
                }
            )
            history = tuple(
                item.model_copy(
                    update={
                        "artifact_id": plan.video_plan_id,
                        "references": plan_refs,
                        "settings": plan_settings,
                    }
                )
                for item in draft_artifact.revisions
                if item.revision_id != current.revision_id
            )
            return ArtifactSnapshot(
                artifact_id=plan.video_plan_id,
                workspace_id=plan.workspace_id,
                project_id=plan.project_id,
                media="video",
                current_revision_id=current.revision_id,
                current_revision_checksum=current.checksum,
                current_revision=current,
                revisions=(*history, current),
                references=plan_refs,
                settings=plan_settings,
            )
        canonical = VideoCreativePrompt.from_legacy(plan.prompt)
        refs: list[GenerationReferencePin] = []
        for binding in getattr(plan, "asset_bindings", ()):
            refs.append(GenerationReferencePin(reference_id=binding.source_id, checksum=binding.source_checksum, role=binding.role, source_type=binding.source_type))
        revision = CreativeRevision(revision_id=plan.video_plan_id, artifact_id=plan.video_plan_id, workspace_id=plan.workspace_id, project_id=plan.project_id, media="video", canonical_prompt=canonical, references=tuple(refs), settings=plan.media_settings.model_dump(mode="json"), source="baseline", checksum_override=plan.plan_checksum)
        return ArtifactSnapshot(artifact_id=plan.video_plan_id, workspace_id=plan.workspace_id, project_id=plan.project_id, media="video", current_revision_id=revision.revision_id, current_revision_checksum=revision.checksum, current_revision=revision, revisions=(revision,), references=tuple(refs), settings=revision.settings)

    async def _h3_plan_projection(self, scope: ScopeContext, plan_id: str) -> ArtifactSnapshot:
        """Read-only H3 projection for session/context compatibility.

        H3 revisions retain their own typed Base/Reference schema and Apply
        contract; this adapter deliberately does not flatten or mutate them.
        """

        plan = await self.h3_store.get_plan(scope, plan_id)
        current_h3 = None
        if getattr(plan, "current_revision_id", None):
            try:
                current_h3 = await self.h3_store.get_revision(scope, plan.current_revision_id)
            except Exception:
                current_h3 = None
        content = getattr(current_h3, "content", None) or getattr(plan, "content", None)
        raw = content.model_dump(mode="json") if isinstance(content, BaseModel) else dict(content or {})
        canonical = VideoCreativePrompt(
            scene=str(raw.get("integrated_multimodal_description") or raw.get("detailed_description") or plan.natural_request or ""),
            subject_action=str(raw.get("subject_definitions") or raw.get("subject_description") or ""),
            audio_dialogue=" ".join(str(raw.get(key) or "") for key in ("overall_soundscape", "non_diegetic_music") if raw.get(key)),
            reference_alignment="H3 typed reference alignment",
        )
        refs: list[GenerationReferencePin] = []
        for binding in getattr(plan, "asset_bindings", ()):
            source_id = getattr(binding, "source_id", None) or getattr(binding, "asset_id", None)
            checksum = getattr(binding, "source_checksum", None) or getattr(binding, "checksum", None)
            if isinstance(source_id, str) and isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum):
                refs.append(GenerationReferencePin(reference_id=source_id, checksum=checksum, role=str(getattr(binding, "role", "reference")), source_type=str(getattr(binding, "source_type", "asset"))))
        revision_id = getattr(current_h3, "revision_id", None) or getattr(plan, "current_revision_id", None) or plan.plan_id
        revision_number = getattr(current_h3, "revision", None) or 1
        controls = getattr(plan, "workflow_controls", None)
        settings = controls.model_dump(mode="json") if isinstance(controls, BaseModel) else dict(controls or {})
        revision = CreativeRevision(revision_id=revision_id, artifact_id=plan.plan_id, workspace_id=plan.workspace_id, project_id=plan.project_id, media="video", canonical_prompt=canonical, references=tuple(refs), settings=settings, revision=revision_number, source="baseline", checksum_override=(getattr(current_h3, "plan_checksum", None) or getattr(plan, "plan_checksum", None)))
        return ArtifactSnapshot(artifact_id=plan.plan_id, workspace_id=plan.workspace_id, project_id=plan.project_id, media="video", current_revision_id=revision.revision_id, current_revision_checksum=revision.checksum, current_revision=revision, revisions=(revision,), references=tuple(refs), settings=revision.settings)


async def persist_canvas_agent_plan(
    prompt_store: Any,
    scope: ScopeContext,
    job: Any,
    plan: Any,
    *,
    proposal_id: str | None = None,
) -> tuple[Any, Any, Any]:
    """Build typed Canvas prompt rows and delegate persistence to PromptStore.

    Canvas Agent plans are represented by the existing PromptJob/Draft/
    Revision substrate.  This facade owns only semantic DTO construction:
    validation, deterministic IDs, and the secret-free structured output.
    The PromptStore owns the transaction, PK/idempotency race handling,
    durable-winner hydration, and process projection.  In particular, this
    function must never mutate ``jobs``/``drafts``/``revisions`` directly on a
    PostgreSQL-backed store before the durable method returns.
    """

    try:
        from .canvas import CanvasAgentPlan
        from .llm import PromptDraft, PromptOutput, PromptRevision, canvas_agent_prompt_ids
    except ImportError:  # pragma: no cover - installed package layout
        from generation_studio.canvas import CanvasAgentPlan
        from generation_studio.llm import (
            PromptDraft,
            PromptOutput,
            PromptRevision,
            canvas_agent_prompt_ids,
        )

    typed_plan = plan if isinstance(plan, CanvasAgentPlan) else CanvasAgentPlan.model_validate(plan)
    assets_loader = getattr(prompt_store, "assets", None)
    if assets_loader is None or not callable(getattr(assets_loader, "load", None)):
        raise AssistantEditingError("Canvas Agent prompt assets are unavailable")
    assets = assets_loader.load(
        "canvas",
        purpose="canvas_plan",
        system_version=getattr(job.request, "system_instruction_version", 1),
        few_shot_version=getattr(job.request, "few_shot_version", 1),
        output_version=getattr(job.request, "output_format_version", 1),
    )
    structured = {"kind": "canvas_agent_plan", **typed_plan.model_dump(mode="json")}
    output = PromptOutput(
        positive=(typed_plan.summary.strip() or "Canvas Agent plan")[:16_000],
        negative="",
        structured_content=structured,
    )
    # The PromptStore owns this identity algorithm so API/worker restarts and
    # any future purpose-qualified namespace cannot drift between call sites.
    draft_id, revision_id = canvas_agent_prompt_ids(job.job_id)
    request = job.request
    revision = PromptRevision(
        revision_id=revision_id,
        draft_id=draft_id,
        revision=1,
        output=output,
        canonical_json=structured,
        provider_id=job.provider_id,
        model_id=job.model_id,
        system_instruction_version=assets.system_instruction_version,
        few_shot_version=assets.few_shot_version,
        output_format_version=assets.output_format_version,
        system_instruction_version_id=assets.system_instruction_id,
        few_shot_set_version_id=assets.few_shot_set_id,
        output_format_version_id=assets.output_format_id,
        asset_checksums=assets.checksums,
        input_checksum=job.request_digest,
        context_refs=(),
        edited=False,
        assistant_proposal_id=proposal_id,
    )
    draft = PromptDraft(
        draft_id=draft_id,
        label=(typed_plan.summary.strip() or "Canvas Agent plan")[:160],
        job_id=job.job_id,
        workspace_id=job.workspace_id,
        project_id=job.project_id,
        input=request,
        current_revision_id=revision_id,
        status="preview",
        revisions=(revision,),
        context_refs=(),
        input_checksum=job.request_digest,
    )
    updated_job = job.model_copy(update={"draft_id": draft_id})
    persist = getattr(prompt_store, "persist_canvas_agent_plan", None)
    if not callable(persist):
        raise AssistantEditingError("PromptStore Canvas Agent persistence is unavailable")
    # The explicit keyword DTO contract is intentional.  It prevents a
    # generic persistence path from silently replacing a typed Canvas plan
    # with a normal image/video provider output.  Durable errors (including an
    # idempotency conflict) remain typed and are handled by the API boundary.
    return await persist(scope, job=updated_job, draft=draft, revision=revision)


__all__ = [
    "ArtifactSnapshot",
    "AssistantEditingError",
    "AssistantEditingService",
    "AssistantNotFound",
    "AssistantPatch",
    "AssistantProposal",
    "AssistantProviderUnavailable",
    "AssistantSession",
    "AssistantStore",
    "AssistantTurn",
    "CanvasAgentProposal",
    "CompiledAssistantContext",
    "ContextCompiler",
    "CreativeRevision",
    "ExistingLLMAssistantPatchGenerator",
    "InMemoryAssistantStore",
    "InvalidPatch",
    "PostgresAssistantStore",
    "PromptStoreAssistantPatchGenerator",
    "RevisionConflict",
    "StaleProposal",
    "persist_canvas_agent_plan",
    "validate_creation_settings",
]
